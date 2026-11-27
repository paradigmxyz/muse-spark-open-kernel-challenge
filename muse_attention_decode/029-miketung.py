# Copyright (c) 2026 team miketung. Open Kernel Challenge submission.
"""[zAP STK2n: k6c6 F16S K6H=8] [zAS ZA1: K6+SW page-table prefetch hints] [zAS SPXN: swf SPEC loop-carried speculation (c1), swf PF off] [xFa bet C variant F16V from STB_c0 1c694b71: F16S diet in cf (c9/c11), r2_vr (c7), vr (c8), vr2 (c10); FIRST BUILD, NOT GATED]"""
# okc: problem=muse_attention_decode
AV_TAG = 'C1LK'  # aT STB = ST1c (c7) + ST2w (c10) + PFW1g (c1)  # aV: vr_kernel coop arrival = self-wrapping atom.inc ticket (cA r3a port)
# ==== BEGIN THIRD-PARTY NOTICE (the only third-party attribution in this file) ====
# The section between "BEGIN embedded Apache-2.0 attention module" and "END embedded Apache-2.0 attention module" below is
# muse_attention_decode.py from https://github.com/vjeux/okc-2026 (commit f35a41e), Copyright vjeux, licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified by team miketung: top-level names
# prefixed _alt_ / ALT_, its two imports and its header comment line removed, -fvisibility=hidden on its extension build.
# The same notice covers this file's kernels derived from that source: the vr / vr2 / r2_vr per-request q_len-8 kernels,
# the fv / cf flat q_len-8 kernels, and the in-kernel split merges (vA amerge, vAb ticket merge) of the swf / swg / swd paths.
# ==== END THIRD-PARTY NOTICE ====
"""[kF k609: c6 k6c6 one 16-CTA cluster per (KV head, token half) (m64 FP8 wgmma QK, fp16 wgmma PV, DSMEM merge)] [kD k410: cj06 (c6) QS: splits 0-6 warps 4-7 skip the unused Q fragments] [aC2 PF wf] [aC2 tail DGHOP] [aT a17: svt merge-2 ticket fence after the barrier; a13: vr bf16 merge partials; a11: f16x2 softmax exps in swd/svq; a9: swd cluster merge fp16 partials; a8: svq (2 tokens per cluster, sliding verify, fp16 DSMEM partials); a6: swd/svt cold loads as cp.async staging at entry; last split: new K/V and Q fragments on different warps] [vA fv fc600] Gated attention decode, one fused CUDA split-KV kernel + one CUDA combine kernel.
1) attention kernel, grid (split, request, KV-head pair):
   - QK-norm (+RoPE) of the queries straight into MMA fragments (rounded to bf16 as the reference);
   - the CTA owning the newest keys also norms/ropes/quantizes the block's new K/V, writes them to
     the paged FP8 cache and patches them into its own smem tile (nobody else reads those rows);
   - cp.async gathers of whole 128-byte cache rows (both KV heads of a pair) into a 4-stage ring,
     GQA-packed m16n8k16 fp16 MMAs (FP8 -> fp16 is exact), exact FP32 online softmax over every
     key of the window / context, splits aligned to the newest key.
2) combine kernel (PDL-overlapped): log-sum-exp merge of the splits, rmsnorm(attn) * sigmoid(gate).
   (vA: full-layer decode (swf / swg) merges in-kernel instead: fp32 red.add of the partials rescaled to a fixed reference,
   last CTA finishes;
   vAb: the same merge for sliding-window decode with 8 splits per group (swd merge 2, 17..48 groups), and the
   ticket as one acq_rel atomic after the CTA barrier (no fence.sc);
   vAc: q_len-8 verify, full layer one request and sliding windows with many requests: a per-request FP8-wgmma
   split-KV kernel with a cooperative finalize.)"""

from typing import TypedDict

import torch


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


LOG2E = 1.4426950408889634
_INV_FREQ = {}
_NUM_SMS = {}
_MOD = []
_OCC = {}
_CNT = {}
_WSA = {}
_VRW = {}
OVERRIDE = {}
SVDP = 1
SVT = 1
SVQ = 1   # aT a7: sliding verify, few requests: two block tokens per 16-CTA cluster (svq_kernel)

_CUDA_SRC = r"""
#define V2_HAND 0
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#define VFEX(x) (VF_NOEX2 ? fmaf((x), 0.0625f, 0.5f) : ex2(x))
#define VF_DBG 0
#define VF_LONLY 0
#define VF_CONLY 0
#define VF_NOEX2 0
#define VF_NOMMA 0
#define VF_NOCONV 0
#define VF_IDR 1
#define VF_PLAIN 1
#define VF_QKPF 0
#define VF_PPX 0
#define VF_VT2 1
#define VF_EARLYVF 0
#define VF_VT3 1
#define VF_DECV 0
#define VF_ALSKIP 0
__device__ __forceinline__ unsigned long long vf_gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long vf_clk() { long long t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return t; }
#define VF_CTA (((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x))
#if VF_DBG
#define VF_T0() const long long _vt = vf_clk()
#define VF_ACC(a) a += vf_clk() - _vt
#define VF_WEND() do { if ((threadIdx.x & 31) == 0) { unsigned long long* _R = g_vf + VF_CTA * 128; const int _w = threadIdx.x >> 5; \
  _R[16 + _w] = vf_clk(); _R[32 + _w] = vf_wa; _R[48 + _w] = vf_wb; _R[64 + _w] = vf_wc; _R[80 + _w] = vf_gt(); _R[96 + _w] = vf_first; } } while (0)
#else
#define VF_T0() do {} while (0)
#define VF_ACC(a) do {} while (0)
#define VF_WEND() do {} while (0)
#endif

#include <type_traits>

#define BN 64
#ifndef SMALLC
#define SMALLC 1
#endif
#define USE_WG 1
#define NST 4
#define NTHR 128
#define RING (2 * NST * BN * 128)
// cluster receive buffers (decode): outside the K/V ring, which other CTAs' pushes must never touch
#define CL_RECV (RING + 2048)
#define CL_RLSE (CL_RECV + 4096)
#define ASMEM (CL_RLSE + 256)

struct P {
  const __nv_bfloat16* qkv; const long long* cloc; const float* invf;
  uint8_t* kc; uint8_t* vc; const int* pt; const int* kvlen;
  const float* ks; const float* vs; float* op; float* lp;
  int pt_stride, HQ, HKV, page, window, nsplit, L; float sl2, qsf;
  int ws;
};
struct SP { __nv_bfloat16* out; unsigned* cnt; };   // only the sliding-window kernels take these (P stays as the other kernels compiled it)


__device__ __forceinline__ float ex2c(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cl_map(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ float4 cl_ld4(uint32_t a) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float cl_ld1(uint32_t a) {
  float v; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ void cl_st4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void cl_st1(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
// owner-side merge: senders st.async their partial into the owner's smem, signalling the owner's transaction mbarrier; the owner
// waits on its own barrier only (no cluster-wide barrier on the tail). The barrier is initialised at entry and published with a
// split cluster barrier (arrive at entry, wait right before the first push).
__device__ __forceinline__ void st_async4(uint32_t ra, float4 v, uint32_t rmb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rmb) : "memory");
}
__device__ __forceinline__ void st_async2u(uint32_t ra, uint32_t x, uint32_t y, uint32_t rmb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" :: "r"(ra), "r"(x), "r"(y), "r"(rmb) : "memory");
}
__device__ __forceinline__ void st_async1(uint32_t ra, float v, uint32_t rmb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "f"(v), "r"(rmb) : "memory");
}
__device__ __forceinline__ void mbar_init1(uint32_t a) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait0(uint32_t a) {
  asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0, 1000000;\n @!p bra LAB_WAIT;\n}" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait0h(uint32_t a) {   // aC2 H: no suspend-time hint (one polling warp)
  asm volatile("{\n .reg .pred p;\n LAB_WAITH:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra LAB_WAITH;\n}" :: "r"(a) : "memory");
}
__device__ __forceinline__ void cl_arrive_rel() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
// the gate of the row this thread finishes (one cluster per (b, pair)); loaded at kernel start
__device__ __forceinline__ uint2 cl_gate(const P& p, int b, int hp, int sid, int t) {
  const int CS = p.ws, rank = sid % CS, M = 8 * p.L, R = 2 * M;
  const int nmy = (R - rank + CS - 1) / CS, s = t >> 4, d4 = t & 15;
  uint2 g = make_uint2(0, 0);
  if (p.nsplit == CS && s < nmy && s < 8) {
    const int row = rank + s * CS, h = row / M, m = row - h * M, j = m >> 3, hq = (hp * 2 + h) * 8 + (m & 7);
    const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
    g = *reinterpret_cast<const uint2*>(p.qkv + (long)(b * p.L + j) * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4);
  }
  return g;
}
// after cl_sync: every CTA holds, for each of its rows (rank, rank + CS, ...), the CS partials pushed to it
// (normalized O at recv[src][slot][64], log2-sum-exp at rlse[src][slot]); one 16-thread group per row merges
// all CS of them, then finishes the row (rmsnorm * sigmoid(gate), sig = precomputed sigmoid) or, with several
// clusters per (b, pair), leaves one partial per cluster for combine.
__device__ __forceinline__ void cluster_finish(const P& p, int b, int hp, int sid, int t, const float* recv, const float* rlse, float4 sig) {
  const int CS = p.ws, rank = sid % CS, clu = sid / CS, ncl = p.nsplit / CS;
  const int M = 8 * p.L, R = 2 * M, HKV = p.HKV, RPR = (R + CS - 1) / CS;
  const int s = t >> 4, d4 = t & 15;
  const int nmy = (R - rank + CS - 1) / CS;
  if (s >= nmy) return;
  float l[16];
  float4 o[16];
#pragma unroll
  for (int src = 0; src < 16; src++) {
    if (src < CS) {
      l[src] = rlse[src * RPR + s];
      o[src] = *reinterpret_cast<const float4*>(recv + (src * RPR + s) * 64 + 4 * d4);
    } else { l[src] = -INFINITY; o[src] = make_float4(0.f, 0.f, 0.f, 0.f); }
  }
  float mm = l[0];
#pragma unroll
  for (int src = 1; src < 16; src++) mm = fmaxf(mm, l[src]);
  float wt = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int src = 0; src < 16; src++) {
    const float w = l[src] > -INFINITY ? ex2c(l[src] - mm) : 0.f;
    wt += w; a0 = fmaf(w, o[src].x, a0); a1 = fmaf(w, o[src].y, a1); a2 = fmaf(w, o[src].z, a2); a3 = fmaf(w, o[src].w, a3);
  }
  const float iw = wt > 0.f ? __fdividef(1.f, wt) : 0.f;
  a0 *= iw; a1 *= iw; a2 *= iw; a3 *= iw;
  const int row = rank + s * CS, h = row / M, m = row - h * M;
  if (ncl == 1) {
    const int j = m >> 3, hq = (hp * 2 + h) * 8 + (m & 7), tok = b * p.L + j;
    float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    const unsigned msk = (t & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(msk, ss, k);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rr * sig.x, a1 * rr * sig.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rr * sig.z, a3 * rr * sig.w);
    uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.op) + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
  } else {
    const long base = ((long)(b * HKV + hp * 2 + h) * ncl + clu) * M + m;
    *reinterpret_cast<float4*>(p.op + base * 64 + 4 * d4) = make_float4(a0, a1, a2, a3);
    if (d4 == 0) p.lp[base] = wt > 0.f ? mm + __log2f(wt) : -INFINITY;
  }
}
__device__ __forceinline__ float4 gate_sig(uint2 g) {
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[1]);
  return make_float4(__fdividef(1.f, 1.f + __expf(-g0.x)), __fdividef(1.f, 1.f + __expf(-g0.y)),
                     __fdividef(1.f, 1.f + __expf(-g1.x)), __fdividef(1.f, 1.f + __expf(-g1.y)));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
// no src-size operand: the zero-fill form issues markedly slower, so interior tiles use this one
__device__ __forceinline__ void cp16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ float2 ex2h2f(float a, float b) {   // aT a11: 2 exponentials per MUFU op, results exactly fp16
  uint32_t x = pack2(a, b), y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return __half22float2(*reinterpret_cast<const __half2*>(&y));
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void bf8(uint4 u, float* x) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
}
__device__ __forceinline__ float rnd16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// K smem row: 128B (both heads). phys chunk = chunk ^ ((key&1)<<2)
// V smem row: phys chunk = chunk ^ (((key>>1)&3)<<1)
__device__ __forceinline__ int koff(int key, int chunk) { return key * 128 + ((chunk ^ ((key & 1) << 2)) << 4); }
__device__ __forceinline__ int voff(int key, int chunk) { return key * 128 + ((chunk ^ (((key >> 1) & 3) << 1)) << 4); }

template <bool DEC, bool ROPE, bool PG1>
__global__ void __launch_bounds__(NTHR, DEC ? 3 : 2) attn_kernel(P p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sk = smem;
  uint8_t* sv = smem + NST * BN * 128;
  float* tab = reinterpret_cast<float*>(smem + RING);  // [L][32][cos, sin]
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  const uint2 cgate = (DEC && p.ws > 1) ? cl_gate(p, b, hp, sid, tid) : make_uint2(0, 0);
  const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
  const int QS = (2 * p.HQ + 2 * HKV) * 64;
  const int M = L * 8;
  const int kvl = p.kvlen[b];
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
  const bool last = blockIdx.x == p.nsplit - 1;
  // ---- raw loads that don't depend on the lengths: queries, the block's new K/V
  constexpr int NMT = 2;
  int mt_head[NMT], mt_idx[NMT];
  if (DEC) { mt_head[0] = 0; mt_head[1] = 1; mt_idx[0] = 0; mt_idx[1] = 0; }
  else { mt_head[0] = mt_head[1] = warp >> 1; mt_idx[0] = 2 * (warp & 1); mt_idx[1] = 2 * (warp & 1) + 1; }
  uint4 qraw[NMT][2][2];
#pragma unroll
  for (int t = 0; t < NMT; t++)
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int m = mt_idx[t] * 16 + r + 8 * hh;
      const int j = m >> 3, g = m & 7;
      if (m < M && !(DEC && hh == 1)) {
        const uint4* src = reinterpret_cast<const uint4*>(p.qkv + (long)(b * L + j) * QS + ((hp * 2 + mt_head[t]) * 8 + g) * 64 + 16 * c);
        qraw[t][hh][0] = src[0]; qraw[t][hh][1] = src[1];
      } else {
        qraw[t][hh][0] = qraw[t][hh][1] = make_uint4(0, 0, 0, 0);
      }
    }
  const int nrow = tid >> 3, npart = tid & 7, nj = nrow >> 1, nh = nrow & 1;
  const bool hasnew = last && nrow < 2 * L;
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    const long tb = (long)(b * L + nj) * QS;
    const int kvh = hp * 2 + nh;
    kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
    vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
    nloc = p.cloc[b * L + nj];
  }
  const int seq = kvl - L;
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int n = kvl - lo;
  int chunk = (n + p.nsplit - 1) / p.nsplit; chunk = (chunk + BN - 1) / BN * BN;
  // splits (and tiles inside a split) are aligned to the newest key; sliding layers (RoPE) deal the tiles
  // evenly (split q from the newest gets [ceil(q T / ns), ceil((q + 1) T / ns))), full layers keep whole chunks
  const int Tt_ = (n + BN - 1) / BN, q_ = p.nsplit - 1 - sid;
  const int k0_ = (int)(((long long)q_ * Tt_ + p.nsplit - 1) / p.nsplit), k1_ = (int)(((long long)(q_ + 1) * Tt_ + p.nsplit - 1) / p.nsplit);  // ceil: the newest tile is always the last split's
  const int end = ROPE ? kvl - k0_ * BN : kvl - q_ * chunk;
  const int start = ROPE ? max(lo, kvl - k1_ * BN) : max(lo, end - chunk);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
  const int tile0 = end - ntiles * BN;
  const int ldend = min(end, seq);  // the block's own keys come from registers, not the cache
  const float scale = p.sl2 * ksc;
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const uint8_t* kbase = p.kc + hp * 128;
  const uint8_t* vbase = p.vc + hp * 128;
  const int lkey = tid >> 3, lch = tid & 7;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  const uint32_t sk_s = (uint32_t)__cvta_generic_to_shared(sk), sv_s = (uint32_t)__cvta_generic_to_shared(sv);

  constexpr int PD = 3;
  int rowr[PD][4];
  auto load_rows = [&](int tile, int* rows) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int pos = tile0 + tile * BN + lkey + 16 * i;
      int rw = -1;
      if (tile < ntiles && pos >= start && pos < ldend) {
        if (PG1) rw = __ldg(ptb + pos);
        else rw = __ldg(ptb + (pos >> pshift)) * p.page + (pos & pmask);
      }
      rows[i] = rw;
    }
  };
  auto issue = [&](int tile, const int* rows) {
    if (ROPE ? tile >= ntiles : false) return;  // never read
    int st = tile % NST;
    const int tp = tile0 + tile * BN;
    if (ROPE ? (p.window > 0 && tp >= start && tp + BN <= ldend) : false) {  // sliding layers (RoPE); full layers keep one form
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int key = lkey + 16 * i;
        long ro = (long)rows[i] * ROWB + lch * 16;
        cp16f(sk_s + st * BN * 128 + koff(key, lch), kbase + ro);
        cp16f(sv_s + st * BN * 128 + voff(key, lch), vbase + ro);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int key = lkey + 16 * i;
        int rw = rows[i];
        int bytes = rw >= 0 ? 16 : 0;
        long ro = (long)(rw >= 0 ? rw : 0) * ROWB + lch * 16;
        cp16(sk_s + st * BN * 128 + koff(key, lch), kbase + ro, bytes);
        cp16(sv_s + st * BN * 128 + voff(key, lch), vbase + ro, bytes);
      }
    }
  };

  // prologue loads first: their latency hides the query / new-key math below
#pragma unroll
  for (int s = 0; s < PD; s++) load_rows(s, rowr[s]);
#pragma unroll
  for (int s = 0; s < NST - 1; s++) {
    issue(s, rowr[0]); asm volatile("cp.async.commit_group;");
#pragma unroll
    for (int k = 0; k < PD - 1; k++)
#pragma unroll
      for (int i = 0; i < 4; i++) rowr[k][i] = rowr[k + 1][i];
    load_rows(s + PD, rowr[PD - 1]);
  }

  if (ROPE) {
    for (int e = tid; e < L * 32; e += NTHR) {
      int j = e >> 5;
      float ang = (float)(seq + j) * invf_t;
      float sn, cs; sincosf(ang, &sn, &cs);
      tab[2 * e] = cs; tab[2 * e + 1] = sn;
    }
    __syncthreads();
  }

  // ---- the block's new keys / values (CTA owning the newest keys only)
  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (last) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] *= rinv;
    if (ROPE && hasnew) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int e = nj * 32 + npart * 4 + k;
        const float cs = tab[2 * e], sn = tab[2 * e + 1];
        const float a = x[2 * k], bb = x[2 * k + 1];
        x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
      }
    }
    if (hasnew) {
      const float ik = 1.f / ksc, iv = 1.f / vsc;
      nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
      nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
      const long off = (long)nloc * ROWB + (hp * 2 + nh) * 64 + 8 * npart;
      *reinterpret_cast<uint2*>(p.kc + off) = nk;
      *reinterpret_cast<uint2*>(p.vc + off) = nv;
    }
  }

  // ---- Q fragments: rmsnorm * qsf (+RoPE), rounded to bf16 (the reference's query precision)
  uint32_t qa[NMT][4][4];
  int jrow[NMT][2];
  bool mt_on[NMT];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
    mt_on[t] = mt_idx[t] * 16 < M;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int m = mt_idx[t] * 16 + r + 8 * hh;
      const int j = m >> 3;
      jrow[t][hh] = j;
      float x[16];
      const bool on = m < M && !(DEC && hh == 1);
      bf8(qraw[t][hh][0], x); bf8(qraw[t][hh][1], x + 8);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 16; i++) x[i] = x[i] * rinv * p.qsf;
      if (ROPE && on) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const int e = j * 32 + c * 8 + k;
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[2 * k], bb = x[2 * k + 1];
          x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
        }
      }
      uint32_t w[8];
#pragma unroll
      for (int i = 0; i < 8; i++) w[i] = pack2(rnd16(x[2 * i]), rnd16(x[2 * i + 1]));
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { qa[t][ks][hh] = w[2 * ks]; qa[t][ks][2 + hh] = w[2 * ks + 1]; }
    }
  }

  float acc[NMT][8][4];
  float accl[NMT][4];
  float mrow[NMT][2];
#pragma unroll
  for (int t = 0; t < NMT; t++) {
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[t][i][0] = acc[t][i][1] = acc[t][i][2] = acc[t][i][3] = 0.f; }
    mrow[t][0] = mrow[t][1] = -1e30f; accl[t][0] = accl[t][1] = accl[t][2] = accl[t][3] = 0.f;
  }

  constexpr int NNT = DEC ? 2 : 8;     // QK n-tiles of 8 keys per warp
  const int kw = DEC ? warp * 16 : 0;  // warp's first key in the tile

  for (int it = 0; it < ntiles; it++) {
    asm volatile("cp.async.wait_group %0;" :: "n"(NST - 2));
    __syncthreads();
    issue(it + NST - 1, rowr[0]);
    asm volatile("cp.async.commit_group;");
#pragma unroll
    for (int k = 0; k < PD - 1; k++)
#pragma unroll
      for (int i = 0; i < 4; i++) rowr[k][i] = rowr[k + 1][i];
    load_rows(it + NST - 1 + PD, rowr[PD - 1]);
    const int st = it % NST;
    uint8_t* K = sk + st * BN * 128;
    uint8_t* V = sv + st * BN * 128;
    if (last && it == ntiles - 1) {
      if (hasnew) {
        const int key = BN - L + nj, ch = nh * 4 + (npart >> 1), sub = (npart & 1) * 8;
        *reinterpret_cast<uint2*>(K + koff(key, ch) + sub) = nk;
        *reinterpret_cast<uint2*>(V + voff(key, ch) + sub) = nv;
      }
      __syncthreads();
    }
    const int tstart = tile0 + it * BN;
    const int tbase = tstart + kw;

    float s[NMT][NNT][4];
#pragma unroll
    for (int t = 0; t < NMT; t++)
#pragma unroll
      for (int nt = 0; nt < NNT; nt++) s[t][nt][0] = s[t][nt][1] = s[t][nt][2] = s[t][nt][3] = 0.f;

    if (DEC) {
#pragma unroll
      for (int nt = 0; nt < NNT; nt++) {
        int key = kw + nt * 8 + r;
#pragma unroll
        for (int t = 0; t < NMT; t++) {
          uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, mt_head[t] * 4 + c));
          uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
          for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[t][nt], qa[t][ks], b0, b1); }
        }
      }
    } else {
      const int h = mt_head[0];
#pragma unroll
      for (int nt = 0; nt < NNT; nt++) {
        int key = nt * 8 + r;
        uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
        uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
          uint32_t b0, b1; cvt4(kw4[ks], b0, b1);
          mma16816(s[0][nt], qa[0][ks], b0, b1);
          mma16816(s[1][nt], qa[1][ks], b0, b1);
        }
      }
    }

    // mask + online softmax (scores scaled to log2 units inside the exponent)
    const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
                          (p.window <= 0 || tstart > seq + L - 1 - p.window);
#pragma unroll
    for (int t = 0; t < NMT; t++) {
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        float mx = -1e30f;
        if (interior) {
#pragma unroll
          for (int nt = 0; nt < NNT; nt++) mx = fmaxf(mx, fmaxf(s[t][nt][2 * hh], s[t][nt][2 * hh + 1]));
        } else {
          const int qpos = seq + jrow[t][hh];
#pragma unroll
          for (int nt = 0; nt < NNT; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              int pos = tbase + nt * 8 + 2 * c + e;
              bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
              float v = vis ? s[t][nt][2 * hh + e] : -INFINITY;
              s[t][nt][2 * hh + e] = v;
              mx = fmaxf(mx, v);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        float mn = fmaxf(mrow[t][hh], mx * scale);
        float al = ex2(mrow[t][hh] - mn);
        mrow[t][hh] = mn;
#pragma unroll
        for (int nt = 0; nt < NNT; nt++)
#pragma unroll
          for (int e = 0; e < 2; e++) s[t][nt][2 * hh + e] = ex2(fmaf(s[t][nt][2 * hh + e], scale, -mn));
        accl[t][2 * hh] *= al; accl[t][2 * hh + 1] *= al;
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[t][i][2 * hh] *= al; acc[t][i][2 * hh + 1] *= al; }
      }
    }

    // P @ V
#pragma unroll
    for (int kst = 0; kst < NNT / 2; kst++) {
      const int kb = kw + kst * 16;
      const int k0 = kb + 2 * c, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
#pragma unroll
      for (int t = 0; t < NMT; t++) {
        if (!DEC && t == 1) break;  // verify: both m-tiles share one head -> handled inside
        const int h = mt_head[t];
        const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
        uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(k0, ch) + sub);
        uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(k1, ch) + sub);
        uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(k2, ch) + sub);
        uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(k3, ch) + sub);
        uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
        uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
        uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
        uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
        uint32_t bA[8], bB[8];
        cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
        cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
        const int t_end = DEC ? t + 1 : NMT;
#pragma unroll
        for (int tt = t; tt < t_end; tt++) {
          uint32_t a[4];
          a[0] = pack2(s[tt][2 * kst][0], s[tt][2 * kst][1]);
          a[1] = pack2(s[tt][2 * kst][2], s[tt][2 * kst][3]);
          a[2] = pack2(s[tt][2 * kst + 1][0], s[tt][2 * kst + 1][1]);
          a[3] = pack2(s[tt][2 * kst + 1][2], s[tt][2 * kst + 1][3]);
#pragma unroll
          for (int nd = 0; nd < 8; nd++) mma16816(acc[tt][nd], a, bA[nd], bB[nd]);
          mma16816(accl[tt], a, 0x3C003C00u, 0x3C003C00u);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;");
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();

  float lrow[NMT][2];
#pragma unroll
  for (int t = 0; t < NMT; t++) { lrow[t][0] = accl[t][0]; lrow[t][1] = accl[t][2]; }

  if (DEC) {
    float* sm_o = reinterpret_cast<float*>(smem);            // [4 warps][2 heads][8 rows][72] (mma column order, padded)
    float* sm_m = sm_o + 4 * 2 * 8 * 72;                      // [4][2][8]
    float* sm_l = sm_m + 4 * 2 * 8;
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      float* o = sm_o + ((warp * 2 + t) * 8 + r) * 72 + 2 * c;
#pragma unroll
      for (int nd = 0; nd < 8; nd++) *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[t][nd][0], acc[t][nd][1]);
      if (c == 0) { sm_m[(warp * 2 + t) * 8 + r] = mrow[t][0]; sm_l[(warp * 2 + t) * 8 + r] = lrow[t][0]; }
    }
    __syncthreads();
    const int row = tid >> 3, part = tid & 7;
    const int h = row >> 3, g = row & 7;
    float mm = -1e30f;
#pragma unroll
    for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(w * 2 + h) * 8 + g]);
    float wt[4], lsum = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(w * 2 + h) * 8 + g] - mm); lsum += wt[w] * sm_l[(w * 2 + h) * 8 + g]; }
    const int kvh = hp * 2 + h;
    const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + g;
    float inv = lsum > 0.f ? vsc / lsum : 0.f;
    float4 o0 = make_float4(0, 0, 0, 0), o1 = o0;
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const float* src = sm_o + ((w * 2 + h) * 8 + g) * 72 + part;
      const float4 a0 = make_float4(src[0], src[8], src[16], src[24]), a1 = make_float4(src[32], src[40], src[48], src[56]);
      o0.x += wt[w] * a0.x; o0.y += wt[w] * a0.y; o0.z += wt[w] * a0.z; o0.w += wt[w] * a0.w;
      o1.x += wt[w] * a1.x; o1.y += wt[w] * a1.y; o1.z += wt[w] * a1.z; o1.w += wt[w] * a1.w;
    }
    o0.x *= inv; o0.y *= inv; o0.z *= inv; o0.w *= inv; o1.x *= inv; o1.y *= inv; o1.z *= inv; o1.w *= inv;
    if (p.ws > 1) {
      // push this partial row to the CTA that finishes it
      const int CS = p.ws, myr = sid % CS, RPR = (2 * M + CS - 1) / CS, dr = row % CS, slot = row / CS;
      const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
      const uint32_t ra = cl_map(sb + CL_RECV + ((myr * RPR + slot) * 64 + part * 8) * 4, dr);
      cl_st4(ra, o0); cl_st4(ra + 16, o1);
      if (part == 0) cl_st1(cl_map(sb + CL_RLSE + (myr * RPR + slot) * 4, dr), lsum > 0.f ? mm + __log2f(lsum) : -INFINITY);
    } else {
      float4* dst = reinterpret_cast<float4*>(p.op + base * 64 + part * 8);
      dst[0] = o0; dst[1] = o1;
      if (part == 0) p.lp[base] = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
    }
  } else {
#pragma unroll
    for (int t = 0; t < NMT; t++) {
      if (!mt_on[t]) continue;
      const int kvh = hp * 2 + mt_head[t];
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        int m = mt_idx[t] * 16 + r + 8 * hh;
        if (m >= M) continue;
        const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
        float l = lrow[t][hh];
        float inv = l > 0.f ? vsc / l : 0.f;
        float* o = p.op + base * 64;
#pragma unroll
        for (int nd = 0; nd < 8; nd++) { o[8 * (2 * c) + nd] = acc[t][nd][2 * hh] * inv; o[8 * (2 * c + 1) + nd] = acc[t][nd][2 * hh + 1] * inv; }
        if (c == 0) p.lp[base] = l > 0.f ? mrow[t][hh] + __log2f(l) : -INFINITY;
      }
    }
  }
  if (DEC && p.ws > 1) {
    const float4 sig = gate_sig(cgate);
    cl_sync();
    cluster_finish(p, b, hp, sid, tid, reinterpret_cast<const float*>(smem + CL_RECV), reinterpret_cast<const float*>(smem + CL_RLSE), sig);
  }
}


__device__ __forceinline__ void mma16832(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void wg_qk(float* d, const uint32_t* a, uint64_t desc, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ void wg_pv(float* d, const uint32_t* a, uint64_t desc, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}

// ---- xFa F16S helpers: f16-accumulated QK (16 x f16x2 registers) and the f16x2 P pack / row max ----
__device__ __forceinline__ void xfa_qks16(uint32_t* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void xfa_fence16(uint32_t* d) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t xfa_h2(float x) { uint32_t v; asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(v) : "f"(x)); return v; }
__device__ __forceinline__ uint32_t xfa_hmax2(uint32_t a, uint32_t b) { uint32_t v; asm("max.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ float xfa_hmaxlh(uint32_t v) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v)); return fmaxf(f.x, f.y); }
// e4m3 bits of 2^(s A8/8 + C8) in bytes 0 / 2 (vr_sx2nc form: no clamp); s = f16x2 raw scores
__device__ __forceinline__ uint32_t xfa_sx16nc(uint32_t s, uint32_t A8, uint32_t C8) {
  uint32_t v; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(s), "r"(A8), "r"(C8));
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
  return v;
}
// fv_sx2m form: no clamp, max tracked on the +1024 grid
__device__ __forceinline__ uint32_t xfa_sx16m(uint32_t s, uint32_t A8, uint32_t C8, uint32_t& mx) {
  uint32_t v; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(s), "r"(A8), "r"(C8));
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
  asm("max.f16x2 %0, %0, %1;" : "+r"(mx) : "r"(v));
  return v;
}
__device__ __forceinline__ void wg_qks(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ uint64_t mkdesc64(uint32_t saddr) {  // SW64 K-major, SBO 512
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wg_pv72(float* d, const uint32_t* a, uint64_t desc, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ void wg_pv72f8(float* d, const uint32_t* a, uint64_t desc, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  uint32_t r; __half2 h = __floats2half2_rn(lo, hi);
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(*reinterpret_cast<uint32_t*>(&h))); return r;
}
__device__ __forceinline__ void fence36(float* d) {
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
// MN-major SW128 descriptor: LBO = stride between 64-column atoms, SBO = 1024 B between 8-row groups
__device__ __forceinline__ uint64_t mkdesc_mn2(uint32_t saddr, uint32_t lbo) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void fence32(float* d) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// SW128 smem matrix descriptor (LBO unused, SBO = 1024 B between 8-row groups)
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t mkdesc_mn(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint2 ld8(const __nv_bfloat16* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void bf4(uint2 u, float* x) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
  float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]); x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
}
__device__ __forceinline__ int swz(int key, int chunk) { return key * 128 + ((chunk ^ (key & 7)) << 4); }

#define WST 4
#define WT 256
#define VONES 16384
#define WSMEM (2 * WST * 8192 + 16384 + 8192 + 8192 + 2048 + 2048)
#define PTR 8
// Verify blocks (q_len 2..8) with wgmma: warpgroup h = KV head h of the pair, M = 64 query rows
// (8 tokens x 8 heads). S = Q K^T: FP8 E4M3 wgmma, Q (FP8 as FA3) from registers, K straight from the
// 128B-swizzled cache tile. O += P V: fp16 wgmma, P (fp16) from registers, V converted once per tile.
template <bool ROPE, bool PG1>
__global__ void __launch_bounds__(WT, 2) wg_kernel(P p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  if ((__cvta_generic_to_shared(smem) & 1023) != 0) __trap();
  uint8_t* sk = smem;
  uint8_t* sv = smem + WST * 8192;
  uint8_t* vh = smem + 2 * WST * 8192;                       // 2 x [2 heads][64 keys][128 B] fp16 V
  uint8_t* qs = smem + 2 * WST * 8192 + 16384 + 8192;         // after the ones block
  float* tab = reinterpret_cast<float*>(smem + 2 * WST * 8192 + 16384 + 16384);
  int* ptr = reinterpret_cast<int*>(smem + 2 * WST * 8192 + 16384 + 16384 + 2048);  // [PTR][64] page ids per key
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  const int h = warp >> 2, mt = warp & 3;
  const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
  const int QS = (2 * p.HQ + 2 * HKV) * 64;
  const int M = L * 8;
  const int kvl = p.kvlen[b];
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
  const bool last = sid == p.nsplit - 1;
  // raw queries: rows 16 mt + r (+8) = token 2 mt (+1), head r; dims {4c, 16+4c, 32+4c, 48+4c} + 0..3
  uint2 qraw[2][4];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int j = 2 * mt + hh;
    const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + ((hp * 2 + h) * 8 + r) * 64 + 4 * c;
#pragma unroll
    for (int q = 0; q < 4; q++) qraw[hh][q] = j < L ? ld8(src + 16 * q) : make_uint2(0, 0);
  }
  const int nrow = tid >> 3, npart = tid & 7, nj = nrow >> 1, nh = nrow & 1;
  const bool hasnew = last && nrow < 2 * L;
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    const long tb = (long)(b * L + nj) * QS;
    const int kvh = hp * 2 + nh;
    kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
    vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
    nloc = p.cloc[b * L + nj];
  }
  // ones block (fp16 1.0) after the two fp16 V heads: PV columns 64..71 = row sums of P
  for (int i = tid; i < 2048; i += WT) reinterpret_cast<uint32_t*>(smem + 2 * WST * 8192 + VONES)[i] = 0x3C003C00u;
  const int seq = kvl - L;
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int n = kvl - lo;
  int chunk = (n + p.nsplit - 1) / p.nsplit; chunk = (chunk + BN - 1) / BN * BN;
  const int end = kvl - (p.nsplit - 1 - sid) * chunk;
  const int start = max(lo, end - chunk);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
  const int tile0 = end - ntiles * BN;
  const int ldend = min(end, seq);
  const float scale = p.sl2 * p.qsf * ksc;
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const uint8_t* kbase = p.kc + hp * 128 + (tid & 7) * 16;
  const uint8_t* vbase = p.vc + hp * 128 + (tid & 7) * 16;
  const int swzl[2] = {swz(tid >> 3, tid & 7), swz((tid >> 3) + 32, tid & 7)};
  const int lkey = tid >> 3, lch = tid & 7;
  const uint32_t sk_s = (uint32_t)__cvta_generic_to_shared(sk), sv_s = (uint32_t)__cvta_generic_to_shared(sv);
  const uint32_t vh_s = (uint32_t)__cvta_generic_to_shared(vh);

  const uint32_t ptr_s = (uint32_t)__cvta_generic_to_shared(ptr);
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  // page id of every key of a tile -> smem ring (cp.async, several tiles ahead of its use)
  auto fetch_pt = [&](int tile) {
    if (tid < BN) {
      const int pos = tile0 + tile * BN + tid;
      const bool ok = tile < ntiles && pos >= start && pos < ldend;
      cp4(ptr_s + ((tile % PTR) * BN + tid) * 4, ptb + (ok ? (PG1 ? pos : (pos >> pshift)) : 0), ok ? 4 : 0);
    }
  };
  auto issue = [&](int tile, bool direct) {
    const int st = tile % WST;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int key = lkey + 32 * i;
      const int pos = tile0 + tile * BN + key;
      const bool ok = tile < ntiles && pos >= start && pos < ldend;
      int pid = 0;
      if (ok) pid = direct ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : ptr[(tile % PTR) * BN + key];
      // !ok: pid 0 keeps the (unread) address inside the cache
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + (pos & pmask));
      const size_t ro = (size_t)rowi * (unsigned)ROWB;
      const int bytes = ok ? 16 : 0;
      const uint32_t dsm = st * 8192 + swzl[i];
      cp16(sk_s + dsm, kbase + ro, bytes);
      cp16(sv_s + dsm, vbase + ro, bytes);
    }
  };
#pragma unroll
  for (int s = 0; s < WST - 1; s++) {
    issue(s, true);
    if (s == 0) {
#pragma unroll
      for (int t = WST - 1; t < 2 * WST - 2; t++) fetch_pt(t);
    }
    asm volatile("cp.async.commit_group;");
  }

  if (ROPE) {
    for (int e = tid; e < L * 32; e += WT) {
      int j = e >> 5;
      float ang = (float)(seq + j) * invf_t;
      float sn, cs; sincosf(ang, &sn, &cs);
      tab[2 * e] = cs; tab[2 * e + 1] = sn;
    }
    __syncthreads();
  }

  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (last) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] *= rinv;
    if (ROPE && hasnew) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int e = nj * 32 + npart * 4 + k;
        const float cs = tab[2 * e], sn = tab[2 * e + 1];
        const float a = x[2 * k], bb = x[2 * k + 1];
        x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
      }
    }
    if (hasnew) {
      const float ik = 1.f / ksc, iv = 1.f / vsc;
      nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
      nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
      const long off = (long)nloc * ROWB + (hp * 2 + nh) * 64 + 8 * npart;
      *reinterpret_cast<uint2*>(p.kc + off) = nk;
      *reinterpret_cast<uint2*>(p.vc + off) = nv;
    }
  }

  // ---- queries -> FP8 A fragments (natural k order: a0/a1 dims 32ks+4c.., a2/a3 dims 32ks+16+4c..)
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int j = 2 * mt + hh;
    float x[16];
#pragma unroll
    for (int q = 0; q < 4; q++) bf4(qraw[hh][q], x + 4 * q);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rinv;
    if (ROPE && j < L) {
#pragma unroll
      for (int q = 0; q < 4; q++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int e = j * 32 + 8 * q + 2 * c + k;   // pair index = dim / 2
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[4 * q + 2 * k], bb = x[4 * q + 2 * k + 1];
          x[4 * q + 2 * k] = a * cs - bb * sn; x[4 * q + 2 * k + 1] = a * sn + bb * cs;
        }
    }
    {
      const int row = 16 * mt + r + 8 * hh;
      uint8_t* qrow = qs + h * 4096 + row * 64 + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; q++)
        *reinterpret_cast<uint32_t*>(qrow + ((q ^ ((row >> 1) & 3)) << 4)) = fp8x4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
    }
  }
  const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
  fence_async();
  const uint32_t qs_s = (uint32_t)__cvta_generic_to_shared(qs) + h * 4096;

  float o[36], s[32];
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
  float mrow[2] = {-1e30f, -1e30f};
  const int vkey = tid & 63, vq = tid >> 6;
  // loop-invariant smem offsets / descriptors
  const int vsrc0 = swz(vkey, vq), vsrc1 = swz(vkey, vq + 4);
  const int vd00 = swz(vkey, 2 * vq), vd01 = swz(vkey, 2 * vq + 1);  // head 0 (+8192 for head 1)
  const uint64_t dq0 = mkdesc64(qs_s), dq1 = mkdesc64(qs_s + 32);
  const uint64_t dk0 = mkdesc(sk_s + h * 64), dk1 = mkdesc(sk_s + h * 64 + 32);
  const uint64_t dv0 = mkdesc_mn2(vh_s + h * 8192, VONES - h * 8192);

  for (int it = 0; it < ntiles; it++) {
    wg_wait0();  // PV(it-1): vh free
    asm volatile("cp.async.wait_group %0;" :: "n"(WST - 2));
    fence_async();
    __syncthreads();
    issue(it + WST - 1, false);
    fetch_pt(it + 2 * WST - 2);
    asm volatile("cp.async.commit_group;");
    const int st = it % WST;
    uint8_t* K = sk + st * 8192;
    uint8_t* V = sv + st * 8192;
    if (last && it == ntiles - 1) {
      if (hasnew) {
        const int key = BN - L + nj, ch = nh * 4 + (npart >> 1), sub = (npart & 1) * 8;
        *reinterpret_cast<uint2*>(K + swz(key, ch) + sub) = nk;
        *reinterpret_cast<uint2*>(V + swz(key, ch) + sub) = nv;
      }
      fence_async();
      __syncthreads();
    }
    // S = Q K^T (FP8)
    wg_fence();
    wg_qks(s, dq0, dk0 + (uint64_t)(st * 512), 0);
    wg_qks(s, dq1, dk1 + (uint64_t)(st * 512), 1);
    wg_commit();
    // V tile -> fp16 buffer (it & 1)
    {
      uint8_t* vb = vh;
      const uint4 w0 = *reinterpret_cast<const uint4*>(V + vsrc0);
      const uint4 w1 = *reinterpret_cast<const uint4*>(V + vsrc1);
      uint4 a0, a1, b0, b1;
      cvt4(w0.x, a0.x, a0.y); cvt4(w0.y, a0.z, a0.w); cvt4(w0.z, a1.x, a1.y); cvt4(w0.w, a1.z, a1.w);
      cvt4(w1.x, b0.x, b0.y); cvt4(w1.y, b0.z, b0.w); cvt4(w1.z, b1.x, b1.y); cvt4(w1.w, b1.z, b1.w);
      *reinterpret_cast<uint4*>(vb + vd00) = a0; *reinterpret_cast<uint4*>(vb + vd01) = a1;
      *reinterpret_cast<uint4*>(vb + 8192 + vd00) = b0; *reinterpret_cast<uint4*>(vb + 8192 + vd01) = b1;
    }
    fence_async();
    wg_wait0();  // QK(it), and PV(it-1)
#if WGF
    fence36(o);
    fence32(s);
#endif
    const int tstart = tile0 + it * BN;
    const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
                          (p.window <= 0 || tstart > seq + L - 1 - p.window);
    uint32_t pa[4][4];
    float al[2];
    if (!interior) {
      // mask in place (rare: window edges, split edges, the block's own causal tile)
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
        const int qpos = hh ? qpos1 : qpos0;
        const int pos = tstart + nt * 8 + 2 * c + e;
        const bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
        s[i] = vis ? s[i] : -INFINITY;
      }
    }
    {
      // row maxima as trees (rows g: elements 4nt+0,1; g+8: 4nt+2,3)
      float m0[8], m1[8];
#pragma unroll
      for (int nt = 0; nt < 8; nt++) { m0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]); m1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]); }
#pragma unroll
      for (int k = 4; k > 0; k >>= 1)
#pragma unroll
        for (int i = 0; i < k; i++) { m0[i] = fmaxf(m0[i], m0[i + k]); m1[i] = fmaxf(m1[i], m1[i + k]); }
      float mx0 = m0[0], mx1 = m1[0];
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      const float mn0 = fmaxf(mrow[0], mx0 * scale), mn1 = fmaxf(mrow[1], mx1 * scale);
      al[0] = ex2(mrow[0] - mn0); al[1] = ex2(mrow[1] - mn1);
      mrow[0] = mn0; mrow[1] = mn1;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        pa[nt >> 1][(nt & 1) << 1] = pack2(ex2(fmaf(s[4 * nt], scale, -mn0)), ex2(fmaf(s[4 * nt + 1], scale, -mn0)));
        pa[nt >> 1][((nt & 1) << 1) | 1] = pack2(ex2(fmaf(s[4 * nt + 2], scale, -mn1)), ex2(fmaf(s[4 * nt + 3], scale, -mn1)));
      }
    }
    // rescale O (and its row-sum columns) only when some row's max moved
    if (__any_sync(0xffffffff, (al[0] != 1.f) | (al[1] != 1.f))) {
#pragma unroll
      for (int i = 0; i < 36; i++) o[i] *= al[(i >> 1) & 1];
    }
    __syncthreads();  // fp16 V (it & 1) visible to both warpgroups
    wg_fence();
#pragma unroll
    for (int kst = 0; kst < 4; kst++) wg_pv72(o, pa[kst], dv0 + (uint64_t)(kst * 128), 1);
    wg_commit();
  }
  wg_wait0();
#if WGF
  fence36(o);
#endif
  asm volatile("cp.async.wait_group 0;");
  asm volatile("griddepcontrol.launch_dependents;");

  const int kvh = hp * 2 + h;
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float l = o[32 + 2 * hh];
    const int m = 16 * mt + r + 8 * hh;
    if (m >= M) continue;
    const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
    const float inv = l > 0.f ? vsc / l : 0.f;
    const float lse = l > 0.f ? mrow[hh] + __log2f(l) : -INFINITY;
    float* op = p.op + base * 64;
#pragma unroll
    for (int nd = 0; nd < 8; nd++)
      *reinterpret_cast<float2*>(op + nd * 8 + 2 * c) = make_float2(o[4 * nd + 2 * hh] * inv, o[4 * nd + 2 * hh + 1] * inv);
    if (c == 0) p.lp[base] = lse;
  }
}

// ======================= warp-specialised verify kernel =======================
#define SNS 8
#define SWT 384
#define SLAG 2
#define SPD 3
#define SOFF_V (SNS * 8192)
#define SOFF_VH (2 * SNS * 8192)
#define SOFF_ONES (SOFF_VH + 32768)
#define SOFF_Q (SOFF_ONES + 8192)
#define SOFF_TAB (SOFF_Q + 8192)
#define SOFF_MB (SOFF_TAB + 2048)
#define SSMEM (SOFF_MB + 2 * SNS * 8)
__device__ __forceinline__ void mb_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t a, int ph) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n" : "=r"(ok) : "r"(a), "r"(ph) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }

// Producer warpgroup (threads 0..127): page-table ring + cp.async gathers of whole 128-B K/V rows into a
// SNS-stage ring, V fp8 -> fp16 (SW128 MN-major) per stage, the block's new K/V; mbarrier full/empty handshake.
// Consumer warpgroups (128..255 head 0, 256..383 head 1): QK(t) | PV(t-1) in flight during softmax(t).
template <bool ROPE, bool PG1>
__global__ void __launch_bounds__(SWT, 1) ws_kernel(P p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  if ((__cvta_generic_to_shared(smem) & 1023) != 0) __trap();
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  float* tab = reinterpret_cast<float*>(smem + SOFF_TAB);
  const uint32_t mbf = sbase + SOFF_MB, mbe = sbase + SOFF_MB + SNS * 8;
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, c = lane & 3;
  const int wgi = __shfl_sync(0xffffffff, tid >> 7, 0);   // warp-uniform warpgroup role
  const int wi = __shfl_sync(0xffffffff, tid >> 5, 0);
  const bool prod = wgi == 0;
  const int h = prod ? 0 : wgi - 1, kk = 0, mt = prod ? 0 : (wi & 3);
  const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
  const int QS = (2 * p.HQ + 2 * HKV) * 64;
  const int M = L * 8;
  const int kvl = p.kvlen[b];
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
  const bool last = sid == p.nsplit - 1;
  uint2 qraw[2][4];
  if (!prod) {
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int j = 2 * mt + hh;
      const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + ((hp * 2 + h) * 8 + r) * 64 + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; q++) qraw[hh][q] = j < L ? ld8(src + 16 * q) : make_uint2(0, 0);
    }
  }
  const int nrow = tid >> 3, npart = tid & 7, nj = nrow >> 1, nh = nrow & 1;
  const bool hasnew = prod && last && nrow < 2 * L;
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    const long tb = (long)(b * L + nj) * QS;
    const int kvh = hp * 2 + nh;
    kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
    vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
    nloc = p.cloc[b * L + nj];
  }
  for (int i = tid; i < 2048; i += SWT) reinterpret_cast<uint32_t*>(smem + SOFF_ONES)[i] = 0x3C003C00u;
  if (tid == 0) {
    for (int i = 0; i < SNS; i++) { mb_init(mbf + 8 * i, 128); mb_init(mbe + 8 * i, 256); }  // empty: the 2 warpgroups of that tile
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int seq = kvl - L;
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int n = kvl - lo;
  // tiles (aligned to the newest key) dealt evenly over the splits
  const int Tt_ = (n + BN - 1) / BN, q_ = p.nsplit - 1 - sid;
  const int k0_ = (int)(((long long)q_ * Tt_ + p.nsplit - 1) / p.nsplit), k1_ = (int)(((long long)(q_ + 1) * Tt_ + p.nsplit - 1) / p.nsplit);  // ceil: the newest tile is always the last split's
  const int end = kvl - k0_ * BN;
  const int start = max(lo, kvl - k1_ * BN);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
  const int tile0 = end - ntiles * BN;
  const int ldend = min(end, seq);
  if (ROPE) {
    for (int e = tid; e < L * 32; e += SWT) {
      const int j = e >> 5;
      const float ang = (float)(seq + j) * invf_t;
      float sn, cs; sincosf(ang, &sn, &cs);
      tab[2 * e] = cs; tab[2 * e + 1] = sn;
    }
  }
  fence_async();
  __syncthreads();

  if (prod) {
    // ---------------- producer ----------------

    const int* ptb = p.pt + (long)b * p.pt_stride;
    const int lkey = tid >> 3, lch = tid & 7;
    const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
    const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
    const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
    int swzl[4];
#pragma unroll
    for (int i = 0; i < 4; i++) swzl[i] = swz(lkey + 16 * i, lch);
    uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
    if (last) {
      float x[8], y[8];
      bf8(kraw, x); bf8(vraw, y);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; i++) x[i] *= rinv;
      if (ROPE && hasnew) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int e = nj * 32 + npart * 4 + k;
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[2 * k], bb = x[2 * k + 1];
          x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
        }
      }
      if (hasnew) {
        const float ik = 1.f / ksc, iv = 1.f / vsc;
        nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
        nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
        const long off = (long)nloc * ROWB + (hp * 2 + nh) * 64 + 8 * npart;
        *reinterpret_cast<uint2*>(p.kc + off) = nk;
        *reinterpret_cast<uint2*>(p.vc + off) = nv;
      }
    }
    // page ids 4 tiles ahead in a statically indexed register ring (no per-tile stall)
    int rr[4][4];
    auto ld_pt = [&](int t, int (&q)[4]) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int pos = tile0 + t * BN + lkey + 16 * i;
        const bool ok = t < ntiles && pos >= start && pos < ldend;
        q[i] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
      }
    };
#pragma unroll
    for (int j = 0; j < 4; j++) ld_pt(j, rr[j]);
    for (int tb = 0; tb < ntiles; tb += 4) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int t = tb + j;
        if (t < ntiles) {
          if (t >= SNS) mb_wait(mbe + 8 * (t % SNS), ((t / SNS) - 1) & 1);
          const int st = t % SNS;
          const int tp = tile0 + t * BN;
          if (tp >= start && tp + BN <= ldend) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const int pos = tp + lkey + 16 * i;
              const unsigned rowi = PG1 ? (unsigned)rr[j][i] : (unsigned)(rr[j][i] * p.page + (pos & pmask));
              const size_t ro = (size_t)rowi * (unsigned)ROWB;
              const uint32_t dsm = st * 8192 + swzl[i];
              cp16f(sbase + dsm, kbase + ro);
              cp16f(sbase + SOFF_V + dsm, vbase + ro);
            }
          } else {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int pid = rr[j][i];
            const int pos = tile0 + t * BN + lkey + 16 * i;
            const bool ok = pid >= 0;
            const unsigned rowi = ok ? (PG1 ? (unsigned)pid : (unsigned)(pid * p.page + (pos & pmask))) : 0u;
            const size_t ro = (size_t)rowi * (unsigned)ROWB;
            const uint32_t dsm = st * 8192 + swzl[i];
            cp16(sbase + dsm, kbase + ro, ok ? 16 : 0);
            cp16(sbase + SOFF_V + dsm, vbase + ro, ok ? 16 : 0);
          }
          }
          ld_pt(t + 4, rr[j]);
          if (last && t == ntiles - 1) {
            // the block's own keys / values go into this (final) tile
            asm volatile("cp.async.wait_all;" ::: "memory");
            asm volatile("bar.sync 1, 128;" ::: "memory");
            if (hasnew) {
              const int key = BN - L + nj, ch = nh * 4 + (npart >> 1), sub = (npart & 1) * 8;
              *reinterpret_cast<uint2*>(smem + st * 8192 + swz(key, ch) + sub) = nk;
              *reinterpret_cast<uint2*>(smem + SOFF_V + st * 8192 + swz(key, ch) + sub) = nv;
            }
            fence_async();
            mb_arrive(mbf + 8 * st);
          } else {
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
          }
        }
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    return;
  }

  // ---------------- consumers ----------------

  uint8_t* qs = smem + SOFF_Q;
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int j = 2 * mt + hh;
    float x[16];
#pragma unroll
    for (int q = 0; q < 4; q++) bf4(qraw[hh][q], x + 4 * q);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rinv;
    if (ROPE && j < L) {
#pragma unroll
      for (int q = 0; q < 4; q++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int e = j * 32 + 8 * q + 2 * c + k;
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[4 * q + 2 * k], bb = x[4 * q + 2 * k + 1];
          x[4 * q + 2 * k] = a * cs - bb * sn; x[4 * q + 2 * k + 1] = a * sn + bb * cs;
        }
    }
    const int row = 16 * mt + r + 8 * hh;
    uint8_t* qrow = qs + h * 4096 + row * 64 + 4 * c;
    if (kk == 0) {
#pragma unroll
      for (int q = 0; q < 4; q++)
        *reinterpret_cast<uint32_t*>(qrow + ((q ^ ((row >> 1) & 3)) << 4)) = fp8x4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
    }
  }
  fence_async();
  asm volatile("bar.sync 2, 256;" ::: "memory");
  const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
  const float scale = p.sl2 * p.qsf * ksc;
  const uint32_t qs_s = sbase + SOFF_Q + h * 4096;
  const uint64_t dq0 = mkdesc64(qs_s), dq1 = mkdesc64(qs_s + 32);
  const uint64_t dk0 = mkdesc(sbase + h * 64), dk1 = mkdesc(sbase + h * 64 + 32);
  const uint32_t vhh = sbase + SOFF_VH + h * 8192;
  const uint32_t ones_s = sbase + SOFF_ONES;

  float o[36], s[32];
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
  float mrow[2] = {-1e30f, -1e30f};
  const int wg = wgi - 1;
  const int ct128 = tid & 127, vkey = ct128 & 63, vhalf = ct128 >> 6;
  const uint32_t vmine = sbase + SOFF_VH + wg * 16384;
  uint32_t pa0[4][4], pa1[4][4];
  auto pv = [&](uint32_t (&pa)[4][4], int buf) {
    const uint32_t vs = vmine + buf * 8192;
    const uint64_t dv = mkdesc_mn2(vs, ones_s - vs);
#pragma unroll
    for (int kst = 0; kst < 4; kst++) wg_pv72(o, pa[kst], dv + (uint64_t)(kst * 128), 1);
  };
  auto step = [&](int t, uint32_t (&cur)[4][4], uint32_t (&prev)[4][4], auto first) {
    constexpr bool F = decltype(first)::value;
    const int st = t % SNS;
    mb_wait(mbf + 8 * st, (t / SNS) & 1);
    {
      const uint8_t* V = smem + SOFF_V + st * 8192;
      uint8_t* vb = smem + SOFF_VH + wg * 16384 + (t & 1) * 8192;
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int ch = h * 4 + vhalf * 2 + u;
        const uint4 w = *reinterpret_cast<const uint4*>(V + swz(vkey, ch));
        uint4 a0, a1;
        cvt4(w.x, a0.x, a0.y); cvt4(w.y, a0.z, a0.w); cvt4(w.z, a1.x, a1.y); cvt4(w.w, a1.z, a1.w);
        const int cc = 2 * (ch & 3);
        *reinterpret_cast<uint4*>(vb + swz(vkey, cc)) = a0;
        *reinterpret_cast<uint4*>(vb + swz(vkey, cc + 1)) = a1;
      }
    }
    fence_async();
    wg_fence();
    wg_qks(s, dq0, dk0 + (uint64_t)(st * 512), 0);
    wg_qks(s, dq1, dk1 + (uint64_t)(st * 512), 1);
    wg_commit();
    if constexpr (!F) { wg_fence(); pv(prev, (t - 1) & 1); wg_commit(); wg_wait1(); }
    else wg_wait0();
    mb_arrive(mbe + 8 * st);
    const int tstart = tile0 + t * BN;
    const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
                          (p.window <= 0 || tstart > seq + L - 1 - p.window);
    if (!interior) {
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
        const int qpos = hh ? qpos1 : qpos0;
        const int pos = tstart + nt * 8 + 2 * c + e;
        const bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
        s[i] = vis ? s[i] : -INFINITY;
      }
    }
    float al0, al1;
    {
      float m0[8], m1[8];
#pragma unroll
      for (int nt = 0; nt < 8; nt++) { m0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]); m1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]); }
#pragma unroll
      for (int k = 4; k > 0; k >>= 1)
#pragma unroll
        for (int i = 0; i < k; i++) { m0[i] = fmaxf(m0[i], m0[i + k]); m1[i] = fmaxf(m1[i], m1[i + k]); }
      float mx0 = m0[0], mx1 = m1[0];
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      const float mn0 = fmaxf(mrow[0], mx0 * scale), mn1 = fmaxf(mrow[1], mx1 * scale);
      al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
      mrow[0] = mn0; mrow[1] = mn1;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        cur[nt >> 1][(nt & 1) << 1] = pack2(ex2(fmaf(s[4 * nt], scale, -mn0)), ex2(fmaf(s[4 * nt + 1], scale, -mn0)));
        cur[nt >> 1][((nt & 1) << 1) | 1] = pack2(ex2(fmaf(s[4 * nt + 2], scale, -mn1)), ex2(fmaf(s[4 * nt + 3], scale, -mn1)));
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(3 + wg) : "memory");  // my fp16 V (t) visible for PV(t)
    if constexpr (!F) wg_wait0();
    if (__any_sync(0xffffffff, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
      for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
    }
  };
  using TF = std::integral_constant<bool, true>;
  using FF = std::integral_constant<bool, false>;
  if (ntiles > 0) step(0, pa0, pa1, TF{});
  int t = 1;
  for (; t + 1 < ntiles; t += 2) { step(t, pa1, pa0, FF{}); step(t + 1, pa0, pa1, FF{}); }
  if (t < ntiles) step(t, pa1, pa0, FF{});
  if (ntiles > 0) {
    wg_fence();
    if ((ntiles - 1) & 1) pv(pa1, (ntiles - 1) & 1); else pv(pa0, (ntiles - 1) & 1);
    wg_commit();
  }
  wg_wait0();
  asm volatile("griddepcontrol.launch_dependents;");

  const int kvh = hp * 2 + h;
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float l = o[32 + 2 * hh];
    const int m = 16 * mt + r + 8 * hh;
    if (m >= M) continue;
    const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
    const float inv = l > 0.f ? vsc / l : 0.f;
    float* op = p.op + base * 64;
#pragma unroll
    for (int nd = 0; nd < 8; nd++)
      *reinterpret_cast<float2*>(op + nd * 8 + 2 * c) = make_float2(o[4 * nd + 2 * hh] * inv, o[4 * nd + 2 * hh + 1] * inv);
    if (c == 0) p.lp[base] = l > 0.f ? mrow[hh] + __log2f(l) : -INFINITY;
  }
}

#define NVH 3
#ifndef WS2S
#define WS2S 1
#endif
#ifndef CWIDE
#define CWIDE 1
#endif
#ifndef PP
#define PP 1
#endif
#ifndef QREG
#define QREG 1
#endif
#define W2_SOFF_VH (2 * SNS * 8192)
#define W2_SOFF_ONES (W2_SOFF_VH + NVH * 16384)
#define W2_SOFF_Q (W2_SOFF_ONES + 8192)
#define W2_SOFF_TAB (W2_SOFF_Q + 8192)
#define W2_SOFF_STASH (W2_SOFF_TAB + 2048)
#define W2_SOFF_MB (W2_SOFF_STASH + 2048)
#define W2_SOFF_IDR (W2_SOFF_MB + 256)
#define IDR_SI 520
#define W2_SOFF_MBI (W2_SOFF_IDR + 4 * IDR_SI * 4)
#if VF_IDR
#define W2_SSMEM (W2_SOFF_MBI + 64)
#else
#define W2_SSMEM (W2_SOFF_MB + 2 * SNS * 8 + 2 * NVH * 8)
#endif
// Producer warpgroup (threads 0..127), two roles:
//   warps 0-1 (loaders): page-table ring + cp.async gathers of whole 128-B K/V rows into an SNS-stage fp8 ring;
//   warps 2-3 (converters): once a stage lands, insert the block's new K/V (last tile), convert V fp8 -> fp16
//   (SW128 MN-major) into an NVH-deep ring, signal the consumers.
// Consumer warpgroups (128..255 head 0, 256..383 head 1): QK(t) | PV(t-1) in flight during softmax(t); no
// conversion work on their critical path.
template <bool ROPE, bool PG1>
__global__ void __launch_bounds__(SWT, 1) ws2_kernel(P p) {
  long long vf_wa = 0, vf_wb = 0, vf_wc = 0, vf_first = 0; (void)vf_first;
#if VF_DBG
  if (threadIdx.x == 0) { unsigned long long* _R = g_vf + VF_CTA * 128; _R[0] = vf_gt(); _R[1] = vf_clk(); unsigned _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); _R[2] = _s; }
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
  if ((__cvta_generic_to_shared(smem) & 1023) != 0) __trap();
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  float* tab = reinterpret_cast<float*>(smem + W2_SOFF_TAB);
  const uint32_t mbf = sbase + W2_SOFF_MB, mbe = mbf + SNS * 8, mbvf = mbe + SNS * 8, mbve = mbvf + NVH * 8;
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, c = lane & 3;
  const int wgi = __shfl_sync(0xffffffff, tid >> 7, 0);   // warp-uniform warpgroup role
  const int wi = __shfl_sync(0xffffffff, tid >> 5, 0);
  const bool prod = wgi == 0;
  const int h = prod ? 0 : wgi - 1, mt = prod ? 0 : (wi & 3);
  const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
  const int QS = (2 * p.HQ + 2 * HKV) * 64;
  const int M = L * 8;
  const int kvl = p.kvlen[b];
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
  const bool last = sid == p.nsplit - 1;
  uint2 qraw[2][4];
  if (!prod) {
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int j = 2 * mt + hh;
      const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + ((hp * 2 + h) * 8 + r) * 64 + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; q++) qraw[hh][q] = j < L ? ld8(src + 16 * q) : make_uint2(0, 0);
    }
  }
  const int nrow = tid >> 3, npart = tid & 7, nj = nrow >> 1, nh = nrow & 1;
  const bool hasnew = prod && last && nrow < 2 * L;
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    const long tb = (long)(b * L + nj) * QS;
    const int kvh = hp * 2 + nh;
    kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
    vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
    nloc = p.cloc[b * L + nj];
  }
  for (int i = tid; i < NVH * 2 * 128; i += SWT) {
    const int slot = i >> 8, hh2 = (i >> 7) & 1, w = i & 127;  // rows 64..71: 8 x 64 B = 128 words
    reinterpret_cast<uint32_t*>(smem + W2_SOFF_VH + slot * 16384 + hh2 * 4608 + 4096)[w] = 0x38383838u;
  }
  if (tid == 0) {
    for (int i = 0; i < SNS; i++) { mb_init(mbf + 8 * i, 64); mb_init(mbe + 8 * i, 256 + 64); }
    for (int i = 0; i < NVH; i++) { mb_init(mbvf + 8 * i, 64); mb_init(mbve + 8 * i, 256); }
    if (VF_IDR) for (int i = 0; i < 4; i++) { mb_init(sbase + W2_SOFF_MBI + 8 * i, 64); mb_init(sbase + W2_SOFF_MBI + 32 + 8 * i, 64); }   // + sx S7 IDR-empty
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int seq = kvl - L;
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int n = kvl - lo;
  int chunk = (n + p.nsplit - 1) / p.nsplit; chunk = (chunk + BN - 1) / BN * BN;
  const int end = kvl - (p.nsplit - 1 - sid) * chunk;
  const int start = max(lo, end - chunk);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
  const int tile0 = end - ntiles * BN;
  const int ldend = min(end, seq);
  constexpr bool IDR = VF_IDR && PG1;
  const int idr_rb = b * p.pt_stride, idr_a = (idr_rb + tile0) & ~3, idr_nch = (ntiles + 7) >> 3;
  const uint32_t mbi = sbase + W2_SOFF_MBI; (void)mbi; (void)idr_a; (void)idr_nch;
#if VF_DBG
  if (threadIdx.x == 0) { unsigned long long* _R = g_vf + VF_CTA * 128; _R[3] = kvl; _R[4] = ntiles; _R[5] = sid; _R[6] = b; _R[7] = p.nsplit; }
#endif
  if (ROPE) {
    for (int e = tid; e < L * 32; e += SWT) {
      const int j = e >> 5;
      const float ang = (float)(seq + j) * invf_t;
      float sn, cs; sincosf(ang, &sn, &cs);
      tab[2 * e] = cs; tab[2 * e + 1] = sn;
    }
  }
#if VF_CONLY
  for (int i = tid; i < 2 * SNS * 8192 / 16; i += SWT) reinterpret_cast<uint4*>(smem)[i] = make_uint4(0, 0, 0, 0);
#endif
  fence_async();
  __syncthreads();

  if (prod) {
    // ---------------- producer ----------------
    if (last) {
      // the block's new keys / values: rmsnorm (+RoPE) of K, fp8, into the cache and a stash for the last tile
      float x[8], y[8];
      bf8(kraw, x); bf8(vraw, y);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; i++) x[i] *= rinv;
      if (ROPE && hasnew) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int e = nj * 32 + npart * 4 + k;
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[2 * k], bb = x[2 * k + 1];
          x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
        }
      }
      if (hasnew) {
        const float ik = 1.f / ksc, iv = 1.f / vsc;
        uint2 nk, nv;
        nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
        nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
        const long off = (long)nloc * ROWB + (hp * 2 + nh) * 64 + 8 * npart;
        *reinterpret_cast<uint2*>(p.kc + off) = nk;
        *reinterpret_cast<uint2*>(p.vc + off) = nv;
        reinterpret_cast<uint2*>(smem + W2_SOFF_STASH)[tid] = nk;
        reinterpret_cast<uint2*>(smem + W2_SOFF_STASH + 1024)[tid] = nv;
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
    }
    if (wi < 2) {
      // ---- loaders: 64 threads, 8 keys x (K, V) 16-B chunks each per tile
      const int* ptb = p.pt + (long)b * p.pt_stride;
      const int lkey = tid >> 3, lch = tid & 7;
      const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
      const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
      const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
      int swzl[8];
#pragma unroll
      for (int i = 0; i < 8; i++) swzl[i] = swz(lkey + 8 * i, lch);
      int rr[4][8];
      auto ld_pt = [&](int t, int (&q)[8]) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pos = tile0 + t * BN + lkey + 8 * i;
          const bool ok = t < ntiles && pos >= start && pos < ldend;
#if VF_CONLY
          q[i] = -1; (void)ok;
#else
          q[i] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
#endif
        }
      };
      if (!IDR) {
#pragma unroll
      for (int j = 0; j < 4; j++) ld_pt(j, rr[j]);
      }
      const int* idr = reinterpret_cast<const int*>(smem + W2_SOFF_IDR);
      for (int tb = 0; tb < ntiles; tb += 4) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int t = tb + j;
          if (t < ntiles) {
            if (t >= SNS) { VF_T0(); mb_wait(mbe + 8 * (t % SNS), ((t / SNS) - 1) & 1); VF_ACC(vf_wa); }
            const int st = t % SNS;
            const int tp = tile0 + t * BN;
            int qd[8];
            if (IDR) {
              const int c = t >> 3;
              if ((t & 7) == 0) { VF_T0(); mb_wait(mbi + 8 * (c & 3), (c >> 2) & 1); VF_ACC(vf_wb); }
              const int* ib = idr + (c & 3) * IDR_SI + (idr_rb + tp - idr_a - 512 * c);
#pragma unroll
              for (int i = 0; i < 8; i++) { const int pos = tp + lkey + 8 * i; qd[i] = (pos >= start && pos < ldend) ? ib[lkey + 8 * i] : -1; }
              if ((t & 7) == 7) mb_arrive(mbi + 32 + 8 * (c & 3));   // sx S7 (#8081 item 2): release IDR slot c & 3 after this loader's last read of chunk c
            } else {
#pragma unroll
              for (int i = 0; i < 8; i++) qd[i] = rr[j][i];
            }
            if (VF_PLAIN && tp >= start && tp + BN <= ldend) {
#pragma unroll
              for (int i = 0; i < 8; i++) {
                const int pos = tp + lkey + 8 * i;
                const unsigned rowi = PG1 ? (unsigned)qd[i] : (unsigned)(qd[i] * p.page + (pos & pmask));
                const size_t ro = (size_t)rowi * (unsigned)ROWB;
                const uint32_t dsm = st * 8192 + swzl[i];
                cp16f(sbase + dsm, kbase + ro);
                cp16f(sbase + SOFF_V + dsm, vbase + ro);
              }
            } else {
#pragma unroll
            for (int i = 0; i < 8; i++) {
              const int pid = qd[i];
              const int pos = tile0 + t * BN + lkey + 8 * i;
              const bool ok = pid >= 0;
              const unsigned rowi = ok ? (PG1 ? (unsigned)pid : (unsigned)(pid * p.page + (pos & pmask))) : 0u;
              const size_t ro = (size_t)rowi * (unsigned)ROWB;
              const uint32_t dsm = st * 8192 + swzl[i];
#if !VF_CONLY
              cp16(sbase + dsm, kbase + ro, ok ? 16 : 0);
              cp16(sbase + SOFF_V + dsm, vbase + ro, ok ? 16 : 0);
#else
              (void)ro; (void)dsm;
#endif
            }
            }
            if (!IDR) ld_pt(t + 4, rr[j]);
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
          }
        }
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
    } else {
      // ---- converters: 64 threads, one key (all 8 chunks) each per tile
      const int key = tid - 64;
      const int need_lo = idr_rb + start, need_hi = idr_rb + ldend, ptot = gridDim.y * p.pt_stride;
      const bool ptal = (reinterpret_cast<size_t>(p.pt) & 15) == 0;
      auto idfill = [&](int c) {
        if (c >= 4) mb_wait(mbi + 32 + 8 * ((c - 4) & 3), ((c - 4) >> 2) & 1);   // sx S7: every loader finished reading chunk c - 4 (same slot)
        for (int g = key; g < 129; g += 64) {
          const int G = idr_a + 512 * c + 4 * g;
          const uint32_t dst = sbase + W2_SOFF_IDR + (c & 3) * (IDR_SI * 4) + 16 * g;
          if (G + 4 <= need_lo || G >= need_hi) continue;
          if (ptal && G >= 0 && G + 4 <= ptot) cp16f(dst, p.pt + G);
          else {
#pragma unroll
            for (int e = 0; e < 4; e++) { const int a2 = G + e; if (a2 >= need_lo && a2 < need_hi) cp4(dst + 4 * e, p.pt + a2, 4); }
          }
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbi + 8 * (c & 3)) : "memory");
      };
      if (IDR) { for (int c = 0; c < min(idr_nch, 4); c++) idfill(c); }
      for (int u = 0; u < ntiles; u++) {
        const int st = u % SNS, vs = u % NVH;
        { VF_T0(); mb_wait(mbf + 8 * st, (u / SNS) & 1); VF_ACC(vf_wa); }
#if VF_DBG
        if (u == 0) vf_first = vf_clk();
#endif
        if (IDR && (u & 7) == 7 && (u >> 3) + 4 < idr_nch) idfill((u >> 3) + 4);
        if (VF_EARLYVF) mb_arrive(mbvf + 8 * vs);
        if (u >= NVH) { VF_T0(); mb_wait(mbve + 8 * vs, ((u / NVH) - 1) & 1); VF_ACC(vf_wb); }
        if (last && u == ntiles - 1) {
          // new rows land after the (zero-filled) gathers of their slots
          for (int e = key; e < 16 * L; e += 64) {
            const int rj = (e >> 3) >> 1, rh = (e >> 3) & 1, rp = e & 7;
            const int k2 = BN - L + rj, ch = rh * 4 + (rp >> 1), sub = (rp & 1) * 8;
            *reinterpret_cast<uint2*>(smem + st * 8192 + swz(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W2_SOFF_STASH)[e];
            *reinterpret_cast<uint2*>(smem + SOFF_V + st * 8192 + swz(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W2_SOFF_STASH + 1024)[e];
          }
          asm volatile("bar.sync 5, 64;" ::: "memory");
        }
        const uint8_t* V = smem + SOFF_V + st * 8192;
        uint8_t* vb = smem + W2_SOFF_VH + vs * 16384;
#if VF_VT2
        if (!VF_LONLY && !VF_NOCONV) {
          // V^T via ldmatrix.trans (b16 = 2 dims of one key) + 1 PRMT per output word + stmatrix (rows = dims; the
          // swizzle goes in the per-row addresses); converter warp (tid >> 5) - 2 does head hv. Output layout = the
          // original (row = head dim, SW64, columns in P's A-register order).
          const int hv = (tid >> 5) - 2, T = tid & 31, ri = T & 7, mi = T >> 3;
          const uint32_t src = sbase + SOFF_V + st * 8192, dst = sbase + W2_SOFF_VH + vs * 16384 + hv * 4608;
#pragma unroll
          for (int n = 0; n < 8; n++) {
            const int kk = 16 * (n >> 1) + 8 * (mi & 1) + ri, ch = 4 * hv + 2 * (n & 1) + (mi >> 1);
            uint32_t r0, r1, r2, r3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src + kk * 128 + ((ch ^ ri) << 4)) : "memory");
#if VF_VT3
            // conflict-free stmatrix: matrix A of a 16-dim chunk holds dims {0,2,4,6,9,11,13,15}, B {1,3,5,7,8,10,12,14}: row r
            // of A = dim 2r + (r >= 4), of B = 2r + (r < 4) -> the 8 rows hit 8 distinct 16-B bank groups (d mod 8 distinct).
            // Lane T (dim pair T >> 2) feeds row T >> 2: A takes its even dim when T < 16, its odd dim otherwise (per-lane selector).
            const uint32_t sA = T < 16 ? 0x6420u : 0x7531u, sB = T < 16 ? 0x7531u : 0x6420u;
            const uint32_t w0 = prmt(r0, r1, sA), w1 = prmt(r0, r1, sB), w2 = prmt(r2, r3, sA), w3 = prmt(r2, r3, sB);
            const int d = 16 * (2 * (n & 1) + (mi >> 1)) + 2 * ri + ((mi & 1) ? (ri < 4) : (ri >= 4)), q = n >> 1;
#else
            const uint32_t w0 = prmt(r0, r1, 0x6420), w1 = prmt(r0, r1, 0x7531), w2 = prmt(r2, r3, 0x6420), w3 = prmt(r2, r3, 0x7531);
            const int d = 16 * (2 * (n & 1) + (mi >> 1)) + 2 * ri + (mi & 1), q = n >> 1;
#endif
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(dst + (d >> 3) * 512 + (d & 7) * 64 + ((q ^ ((d >> 1) & 3)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
          }
        }
#else
        if (!VF_LONLY && !VF_NOCONV) {
          // V^T as the K-major B of an E4M3 PV (as stock FA3 runs it): row = head dim (SW64, 64 B), column j = key
          // in the order P sits in the A registers: j = 32 kb + 16 hi + 4 cc + i <-> key 32 kb + 16 hi + 2 cc + 8 (i >> 1) + (i & 1)
          const int m = key & 15, dg = key >> 4;          // 4 positions j = 4m..4m+3, dims 32 dg .. 32 dg + 31
          const int kb = m >> 3, hi = (m >> 2) & 1, cc = m & 3;
          const int k0 = 32 * kb + 16 * hi + 2 * cc;
          uint4 r[4][2];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int kq = k0 + (q & 1) + 8 * (q >> 1);
            r[q][0] = *reinterpret_cast<const uint4*>(V + swz(kq, 2 * dg));
            r[q][1] = *reinterpret_cast<const uint4*>(V + swz(kq, 2 * dg + 1));
          }
          uint8_t* vt = vb + (dg >> 1) * 4608;
          const int jb = 4 * m;
#pragma unroll
          for (int dl = 0; dl < 32; dl++) {
            const int u = dl >> 4, wsel = (dl >> 2) & 3, by = dl & 3;
            auto W = [&](const uint4& x) { return wsel == 0 ? x.x : wsel == 1 ? x.y : wsel == 2 ? x.z : x.w; };
            const uint32_t sel = (uint32_t)by | ((uint32_t)(by + 4) << 4);
            const uint32_t lo = prmt(W(r[0][u]), W(r[1][u]), sel), hi2 = prmt(W(r[2][u]), W(r[3][u]), sel);
            const uint32_t word = prmt(lo, hi2, 0x5410);
            const int dd = (dg & 1) * 32 + dl;
            *reinterpret_cast<uint32_t*>(vt + (dd >> 3) * 512 + (dd & 7) * 64 + ((((jb >> 4) ^ ((dd >> 1) & 3))) << 4) + (jb & 15)) = word;
          }
        }
#endif
        fence_async();
        if (!VF_EARLYVF) mb_arrive(mbvf + 8 * vs);
        mb_arrive(mbe + 8 * st);
      }
    }
    VF_WEND();
    asm volatile("griddepcontrol.launch_dependents;");
    return;
  }

  // ---------------- consumers ----------------
#if VF_LONLY
  for (int t = 0; t < ntiles; t++) { { VF_T0(); mb_wait(mbvf + 8 * (t % NVH), (t / NVH) & 1); VF_ACC(vf_wa); }
#if VF_DBG
    if (t == 0) vf_first = vf_clk();
#endif
    mb_arrive(mbe + 8 * (t % SNS)); mb_arrive(mbve + 8 * (t % NVH)); }
  VF_WEND();
  asm volatile("griddepcontrol.launch_dependents;");
  if (ntiles >= 0) return;
#endif

  uint8_t* qs = smem + W2_SOFF_Q;
  uint32_t qa[2][4];  // Q as the register A operand of QK (wgmma m64 fragment: rows r / r + 8, k 4c / 16 + 4c)
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int j = 2 * mt + hh;
    float x[16];
#pragma unroll
    for (int q = 0; q < 4; q++) bf4(qraw[hh][q], x + 4 * q);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rinv;
    if (ROPE && j < L) {
#pragma unroll
      for (int q = 0; q < 4; q++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int e = j * 32 + 8 * q + 2 * c + k;
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[4 * q + 2 * k], bb = x[4 * q + 2 * k + 1];
          x[4 * q + 2 * k] = a * cs - bb * sn; x[4 * q + 2 * k + 1] = a * sn + bb * cs;
        }
    }
    const int row = 16 * mt + r + 8 * hh;
    uint8_t* qrow = qs + h * 4096 + row * 64 + 4 * c;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint32_t w8 = fp8x4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
      if (!QREG) *reinterpret_cast<uint32_t*>(qrow + ((q ^ ((row >> 1) & 3)) << 4)) = w8;
      qa[q >> 1][((q & 1) << 1) | hh] = w8;
    }
  }
  fence_async();
  asm volatile("bar.sync 2, 256;" ::: "memory");
  const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
  const float scale = p.sl2 * p.qsf * ksc;
  const uint32_t qs_s = sbase + W2_SOFF_Q + h * 4096;
  const uint64_t dq0 = mkdesc64(qs_s), dq1 = mkdesc64(qs_s + 32);
  const uint64_t dk0 = mkdesc(sbase + h * 64), dk1 = mkdesc(sbase + h * 64 + 32);
  const uint32_t ones_s = sbase + W2_SOFF_ONES;

#if VF_QKPF
  // ---- VF_QKPF consumer: QK(t+1) is issued one step ahead (S double buffer sA / sB), PV(t-1) with it; softmax(t) runs on
  //      a finished S(t). Ping-pong arrive point VF_PPX: 0 after the issue, 1 after the row max, 2 after the exps.
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
  float sA[32], sB[32];
#pragma unroll
  for (int i = 0; i < 32; i++) { asm volatile("mov.b32 %0, 0;" : "=f"(sA[i])); asm volatile("mov.b32 %0, 0;" : "=f"(sB[i])); }
  float mrow[2] = {-1e30f, -1e30f};
  uint32_t pA[2][4], pB[2][4];
  auto pv = [&](uint32_t (&pa)[2][4], int tt) {
    const uint32_t vs = sbase + W2_SOFF_VH + (tt % NVH) * 16384 + h * 4608;
    const uint64_t dv = mkdesc64(vs);
#pragma unroll
    for (int kb = 0; kb < 2; kb++) wg_pv72f8(o, pa[kb], dv + (uint64_t)(kb * 2), 1);
  };
  auto qk = [&](float (&sx)[32], int tt) {
    const int st = tt % SNS;
    wg_qk(sx, qa[0], dk0 + (uint64_t)(st * 512), 0);
    wg_qk(sx, qa[1], dk1 + (uint64_t)(st * 512), 1);
  };
  auto soft = [&](float (&sx)[32], uint32_t (&cur)[2][4], int t, float& al0, float& al1) {
    const int tstart = tile0 + t * BN;
    const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
                          (p.window <= 0 || tstart > seq + L - 1 - p.window);
    if (!interior) {
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
        const int qpos = hh ? qpos1 : qpos0;
        const int pos = tstart + nt * 8 + 2 * c + e;
        const bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
        sx[i] = vis ? sx[i] : -INFINITY;
      }
    }
    float m0[8], m1[8];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) { m0[nt] = fmaxf(sx[4 * nt], sx[4 * nt + 1]); m1[nt] = fmaxf(sx[4 * nt + 2], sx[4 * nt + 3]); }
#pragma unroll
    for (int k = 4; k > 0; k >>= 1)
#pragma unroll
      for (int i = 0; i < k; i++) { m0[i] = fmaxf(m0[i], m0[i + k]); m1[i] = fmaxf(m1[i], m1[i + k]); }
    float mx0 = m0[0], mx1 = m1[0];
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(mrow[0], mx0 * scale), mn1 = fmaxf(mrow[1], mx1 * scale);
    al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
    mrow[0] = mn0; mrow[1] = mn1;
#if VF_PPX == 1
    if (PP) asm volatile("bar.arrive %0, 256;" :: "r"(9 - h) : "memory");
#endif
    const float o0 = 8.f - mn0, o1 = 8.f - mn1;
    float pf[32];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      pf[4 * nt] = VFEX(fmaf(sx[4 * nt], scale, o0)); pf[4 * nt + 1] = VFEX(fmaf(sx[4 * nt + 1], scale, o0));
      pf[4 * nt + 2] = VFEX(fmaf(sx[4 * nt + 2], scale, o1)); pf[4 * nt + 3] = VFEX(fmaf(sx[4 * nt + 3], scale, o1));
    }
#pragma unroll
    for (int kb = 0; kb < 2; kb++)
#pragma unroll
      for (int hi = 0; hi < 2; hi++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          const int n0 = 4 * kb + 2 * hi;
          cur[kb][2 * hi + hr] = fp8x4(pf[4 * n0 + 2 * hr], pf[4 * n0 + 2 * hr + 1], pf[4 * (n0 + 1) + 2 * hr], pf[4 * (n0 + 1) + 2 * hr + 1]);
        }
  };
  // K(u) usable for QK: landed (mbf) or, for the last tile of the newest split, after the converters inserted the
  // block's new rows (they signal mbvf(u) after that)
  auto kready = [&](int u) {
    VF_T0();
    if (last && u == ntiles - 1) mb_wait(mbvf + 8 * (u % NVH), (u / NVH) & 1);
    else mb_wait(mbf + 8 * (u % SNS), (u / SNS) & 1);
    VF_ACC(vf_wa);
  };
  // HPV / HQK compile-time: no runtime branch around a wgmma inside a pipeline stage (ptxas would serialize them all)
  auto stepq = [&](int t, float (&scur)[32], float (&snext)[32], uint32_t (&pcur)[2][4], uint32_t (&pprev)[2][4], auto hpv, auto hqk) {
    constexpr bool HPV = decltype(hpv)::value, HQK = decltype(hqk)::value;
    if (PP) { VF_T0(); asm volatile("bar.sync %0, 256;" :: "r"(8 + h) : "memory"); VF_ACC(vf_wb); }
    if constexpr (HPV) { VF_T0(); mb_wait(mbvf + 8 * ((t - 1) % NVH), ((t - 1) / NVH) & 1); VF_ACC(vf_wa); }
    if constexpr (HQK) kready(t + 1);
    // one fence per commit group: PV(t-1) and QK(t+1) are separate ptxas pipeline stages, so the O rescale below (inside
    // QK(t+1)'s stage, which retires one step later) never defines an accumulator of a wgmma of its own stage (C7515)
    wg_fence();
    if constexpr (HPV) pv(pprev, t - 1);
    wg_commit();
    wg_fence();
    if constexpr (HQK) qk(snext, t + 1);
    wg_commit();
#if VF_PPX == 0
    if (PP) asm volatile("bar.arrive %0, 256;" :: "r"(9 - h) : "memory");
#endif
    { VF_T0(); asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory"); VF_ACC(vf_wc); }
    mb_arrive(mbe + 8 * (t % SNS));
    float al0, al1;
    soft(scur, pcur, t, al0, al1);
#if VF_PPX == 2
    if (PP) asm volatile("bar.arrive %0, 256;" :: "r"(9 - h) : "memory");
#endif
    if constexpr (HPV) { { VF_T0(); wg_wait1(); VF_ACC(vf_wc); } mb_arrive(mbve + 8 * ((t - 1) % NVH)); }
    if (__any_sync(0xffffffff, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
      for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
    }
  };
  if (PP && h == 1) asm volatile("bar.arrive 8, 256;" ::: "memory");
  using TQ = std::integral_constant<bool, true>;
  using FQ = std::integral_constant<bool, false>;
  if (ntiles > 0) {
    kready(0);
#if VF_DBG
    vf_first = vf_clk();
#endif
    wg_fence();
    qk(sA, 0);
    wg_commit();
  }
  if (ntiles == 1) stepq(0, sA, sB, pA, pB, FQ{}, FQ{});
  else if (ntiles > 1) {
    stepq(0, sA, sB, pA, pB, FQ{}, TQ{});
    int t = 1;
    for (; t + 2 < ntiles; t += 2) { stepq(t, sB, sA, pB, pA, TQ{}, TQ{}); stepq(t + 1, sA, sB, pA, pB, TQ{}, TQ{}); }
    if (t + 1 < ntiles) { stepq(t, sB, sA, pB, pA, TQ{}, TQ{}); stepq(t + 1, sA, sB, pA, pB, TQ{}, FQ{}); }
    else stepq(t, sB, sA, pB, pA, TQ{}, FQ{});
  }
  if (PP && h == 0) asm volatile("bar.sync 8, 256;" ::: "memory");  // WG 1's last turn hand-off
  if (ntiles > 0) {
    { VF_T0(); mb_wait(mbvf + 8 * ((ntiles - 1) % NVH), ((ntiles - 1) / NVH) & 1); VF_ACC(vf_wa); }
    wg_fence();
    if ((ntiles - 1) & 1) pv(pB, ntiles - 1); else pv(pA, ntiles - 1);
    wg_commit();
  }
#else
  float o[36], s[32];
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
  float mrow[2] = {-1e30f, -1e30f};
  uint32_t pa0[2][4], pa1[2][4];
  auto pv = [&](uint32_t (&pa)[2][4], int tt) {
    const uint32_t vs = sbase + W2_SOFF_VH + (tt % NVH) * 16384 + h * 4608;
    const uint64_t dv = mkdesc64(vs);
#pragma unroll
    for (int kb = 0; kb < 2; kb++) if (!VF_NOMMA) wg_pv72f8(o, pa[kb], dv + (uint64_t)(kb * 2), 1);
  };
  auto step = [&](int t, uint32_t (&cur)[2][4], uint32_t (&prev)[2][4], auto first) {
    constexpr bool F = decltype(first)::value;
    const int st = t % SNS;
#if VF_DECV
    { VF_T0(); if (last && t == ntiles - 1) mb_wait(mbvf + 8 * (t % NVH), (t / NVH) & 1); else mb_wait(mbf + 8 * (t % SNS), (t / SNS) & 1); VF_ACC(vf_wa); }
#else
    { VF_T0(); mb_wait(mbvf + 8 * (t % NVH), (t / NVH) & 1); VF_ACC(vf_wa); }
#endif
#if VF_DBG
    if (F) vf_first = vf_clk();
#endif
    if (PP) { VF_T0(); asm volatile("bar.sync %0, 256;" :: "r"(8 + h) : "memory"); VF_ACC(vf_wb); }
    wg_fence();
    if (VF_NOMMA) {} else if (QREG) {
      wg_qk(s, qa[0], dk0 + (uint64_t)(st * 512), 0);
      wg_qk(s, qa[1], dk1 + (uint64_t)(st * 512), 1);
    } else {
      wg_qks(s, dq0, dk0 + (uint64_t)(st * 512), 0);
      wg_qks(s, dq1, dk1 + (uint64_t)(st * 512), 1);
    }
    wg_commit();
    if constexpr (!F) {
#if VF_DECV
      if (!(last && t - 1 == ntiles - 1)) { VF_T0(); mb_wait(mbvf + 8 * ((t - 1) % NVH), ((t - 1) / NVH) & 1); VF_ACC(vf_wa); }
#endif
      wg_fence(); pv(prev, t - 1); wg_commit(); }
#if VF_PPX == 0
    if (PP) asm volatile("bar.arrive %0, 256;" :: "r"(9 - h) : "memory");
#endif
    { VF_T0();
    if constexpr (!F) wg_wait1();
    else wg_wait0();
    VF_ACC(vf_wc); }
    mb_arrive(mbe + 8 * st);
    const int tstart = tile0 + t * BN;
    const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
                          (p.window <= 0 || tstart > seq + L - 1 - p.window);
    if (!interior) {
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
        const int qpos = hh ? qpos1 : qpos0;
        const int pos = tstart + nt * 8 + 2 * c + e;
        const bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
        s[i] = vis ? s[i] : -INFINITY;
      }
    }
    float al0, al1;
    {
      float m0[8], m1[8];
#pragma unroll
      for (int nt = 0; nt < 8; nt++) { m0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]); m1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]); }
#pragma unroll
      for (int k = 4; k > 0; k >>= 1)
#pragma unroll
        for (int i = 0; i < k; i++) { m0[i] = fmaxf(m0[i], m0[i + k]); m1[i] = fmaxf(m1[i], m1[i + k]); }
      float mx0 = m0[0], mx1 = m1[0];
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      const float mn0 = fmaxf(mrow[0], mx0 * scale), mn1 = fmaxf(mrow[1], mx1 * scale);
#if VF_ALSKIP
      if (__any_sync(0xffffffff, (mn0 != mrow[0]) | (mn1 != mrow[1]))) { al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1); } else { al0 = 1.f; al1 = 1.f; }
#else
      al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
#endif
      mrow[0] = mn0; mrow[1] = mn1;
      // P = 2^(x - max + 8) in E4M3 (FA3's FP8 scheme: the row max maps to 256), exp in FP32
      float o0 = 8.f - mn0, o1 = 8.f - mn1;
#if VF_PPX == 1
      if (PP) asm volatile("bar.arrive %0, 256;" :: "r"(9 - h) : "memory");
      asm volatile("mov.b32 %0, %0;\n mov.b32 %1, %1;" : "+f"(o0), "+f"(o1));
#endif
      float pf[32];
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        pf[4 * nt] = VFEX(fmaf(s[4 * nt], scale, o0)); pf[4 * nt + 1] = VFEX(fmaf(s[4 * nt + 1], scale, o0));
        pf[4 * nt + 2] = VFEX(fmaf(s[4 * nt + 2], scale, o1)); pf[4 * nt + 3] = VFEX(fmaf(s[4 * nt + 3], scale, o1));
      }
#pragma unroll
      for (int kb = 0; kb < 2; kb++)
#pragma unroll
        for (int hi = 0; hi < 2; hi++)
#pragma unroll
          for (int hr = 0; hr < 2; hr++) {
            const int n0 = 4 * kb + 2 * hi;  // n-tiles n0, n0 + 1 -> positions 16 hi + 4 c + {0..3}
            cur[kb][2 * hi + hr] = fp8x4(pf[4 * n0 + 2 * hr], pf[4 * n0 + 2 * hr + 1], pf[4 * (n0 + 1) + 2 * hr], pf[4 * (n0 + 1) + 2 * hr + 1]);
          }
#if VF_PPX == 2
      asm volatile("" :: "r"(cur[0][0]), "r"(cur[0][1]), "r"(cur[0][2]), "r"(cur[0][3]), "r"(cur[1][0]), "r"(cur[1][1]), "r"(cur[1][2]), "r"(cur[1][3]));
      if (PP) asm volatile("bar.arrive %0, 256;" :: "r"(9 - h) : "memory");
#endif
    }
    if constexpr (!F) { { VF_T0(); wg_wait0(); VF_ACC(vf_wc); } mb_arrive(mbve + 8 * ((t - 1) % NVH)); }
    if (__any_sync(0xffffffff, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
      for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
    }
  };
  using TF = std::integral_constant<bool, true>;
  using FF = std::integral_constant<bool, false>;
  if (PP && h == 1) asm volatile("bar.arrive 8, 256;" ::: "memory");
  if (ntiles > 0) step(0, pa0, pa1, TF{});
  int t = 1;
  for (; t + 1 < ntiles; t += 2) { step(t, pa1, pa0, FF{}); step(t + 1, pa0, pa1, FF{}); }
  if (t < ntiles) step(t, pa1, pa0, FF{});
  if (PP && h == 0) asm volatile("bar.sync 8, 256;" ::: "memory");  // WG 1's last turn hand-off
  if (ntiles > 0) {
#if VF_DECV
    mb_wait(mbvf + 8 * ((ntiles - 1) % NVH), ((ntiles - 1) / NVH) & 1);
#endif
    wg_fence();
    if ((ntiles - 1) & 1) pv(pa1, ntiles - 1); else pv(pa0, ntiles - 1);
    wg_commit();
  }
#endif
  wg_wait0();
  asm volatile("griddepcontrol.launch_dependents;");

  const int kvh = hp * 2 + h;
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float l = o[32 + 2 * hh];
    const int m = 16 * mt + r + 8 * hh;
    if (m >= M) continue;
    const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
    const float inv = l > 0.f ? vsc / l : 0.f;
    float* op = p.op + base * 64;
#pragma unroll
    for (int nd = 0; nd < 8; nd++)
      *reinterpret_cast<float2*>(op + nd * 8 + 2 * c) = make_float2(o[4 * nd + 2 * hh] * inv, o[4 * nd + 2 * hh + 1] * inv);
    if (c == 0) p.lp[base] = l > 0.f ? mrow[hh] - 8.f + __log2f(l) : -INFINITY;
  }
  VF_WEND();
}

template <bool ROPE, bool PG1> static void setup_ws2() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(ws2_kernel<ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, W2_SSMEM + 1024); set = true; }
}
template <bool ROPE, bool PG1> static void setup_ws() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(ws_kernel<ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SSMEM + 1024); set = true; }
}


// ---------------- ws5: ws2 with one KV head per CTA (2 CTAs/SM) ----------------
// grid (nsplit, B, HKV): CTA = (split, request, KV head). Producer warpgroup (loaders warps 0-1, converters 2-3) +
// one consumer warpgroup (M = 64 query rows of its head). K / V tiles hold this head's 64-B half rows (SW64);
// the L2::128B hint lets the other head's CTA hit the whole 128-B row in L2. No intra-CTA ping-pong: the two
// CTAs per SM overlap each other.
#ifndef W5_SNS
#define W5_SNS 8
#endif
#ifndef W5_NVH
#define W5_NVH 3
#endif
#ifndef W5_L2
#define W5_L2 1
#endif
#ifndef WS5ON
#define WS5ON 1
#endif
#define W5_VSL 4608
#define W5_SOFF_V (W5_SNS * 4096)
#define W5_SOFF_VH (2 * W5_SNS * 4096)
#define W5_SOFF_TAB (W5_SOFF_VH + W5_NVH * W5_VSL)
#define W5_SOFF_STASH (W5_SOFF_TAB + 2048)
#define W5_SOFF_MB (W5_SOFF_STASH + 2048)
#define W5_SSMEM (W5_SOFF_MB + 2 * W5_SNS * 8 + 2 * W5_NVH * 8)
__device__ __forceinline__ int swz64(int key, int chunk) { return key * 64 + ((chunk ^ ((key >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp16h(uint32_t dst, const void* src, int bytes) {
#if W5_L2
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
#endif
}
template <bool ROPE, bool PG1>
__global__ void __launch_bounds__(256, 2) ws5_kernel(P p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  if ((__cvta_generic_to_shared(smem) & 1023) != 0) __trap();
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  float* tab = reinterpret_cast<float*>(smem + W5_SOFF_TAB);
  const uint32_t mbf = sbase + W5_SOFF_MB, mbe = mbf + W5_SNS * 8, mbvf = mbe + W5_SNS * 8, mbve = mbvf + W5_NVH * 8;
  const int sid = blockIdx.x, b = blockIdx.y, kvh = blockIdx.z;
  const int hp = kvh >> 1, h = kvh & 1;
  const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, c = lane & 3;
  const int wgi = __shfl_sync(0xffffffff, tid >> 7, 0);   // warp-uniform warpgroup role
  const int wi = __shfl_sync(0xffffffff, tid >> 5, 0);
  const bool prod = wgi == 0;
  const int mt = prod ? 0 : (wi & 3);
  const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
  const int QS = (2 * p.HQ + 2 * HKV) * 64;
  const int M = L * 8;
  const int kvl = p.kvlen[b];
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
  const bool last = sid == p.nsplit - 1;
  uint2 qraw[2][4];
  if (!prod) {
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int j = 2 * mt + hh;
      const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + (kvh * 8 + r) * 64 + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; q++) qraw[hh][q] = j < L ? ld8(src + 16 * q) : make_uint2(0, 0);
    }
  }
  // new rows: producer thread (nj = token, npart = 8 dims) of this head
  const int nj = tid >> 3, npart = tid & 7;
  const bool hasnew = prod && last && nj < L;
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    const long tb = (long)(b * L + nj) * QS;
    kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
    vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
    nloc = p.cloc[b * L + nj];
  }
  for (int i = tid; i < W5_NVH * 128; i += 256) {
    const int slot = i >> 7, w = i & 127;  // rows 64..71: 8 x 64 B = 128 words of ones (e4m3 1.0)
    reinterpret_cast<uint32_t*>(smem + W5_SOFF_VH + slot * W5_VSL + 4096)[w] = 0x38383838u;
  }
  if (tid == 0) {
    for (int i = 0; i < W5_SNS; i++) { mb_init(mbf + 8 * i, 64); mb_init(mbe + 8 * i, 128 + 64); }
    for (int i = 0; i < W5_NVH; i++) { mb_init(mbvf + 8 * i, 64); mb_init(mbve + 8 * i, 128); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int seq = kvl - L;
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int n = kvl - lo;
  int chunk = (n + p.nsplit - 1) / p.nsplit; chunk = (chunk + BN - 1) / BN * BN;
  const int end = kvl - (p.nsplit - 1 - sid) * chunk;
  const int start = max(lo, end - chunk);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
  const int tile0 = end - ntiles * BN;
  const int ldend = min(end, seq);
  // page ids of the first 4 tiles: issued before the RoPE table / barrier and the new-K/V work (length-only dependency)
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int lkey = tid >> 2, lch = tid & 3;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  auto ld_pt = [&](int t, int (&q)[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int pos = tile0 + t * BN + lkey + 16 * i;
      const bool ok = t < ntiles && pos >= start && pos < ldend;
      q[i] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  };
  int rr[4][4];
  if (prod && wi < 2) {
#pragma unroll
    for (int j = 0; j < 4; j++) ld_pt(j, rr[j]);
  }
  if (ROPE) {
    for (int e = tid; e < L * 32; e += 256) {
      const int j = e >> 5;
      const float ang = (float)(seq + j) * invf_t;
      float sn, cs; sincosf(ang, &sn, &cs);
      tab[2 * e] = cs; tab[2 * e + 1] = sn;
    }
  }
  fence_async();
  __syncthreads();

  if (prod) {
    if (last) {
      float x[8], y[8];
      bf8(kraw, x); bf8(vraw, y);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; i++) x[i] *= rinv;
      if (ROPE && hasnew) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int e = nj * 32 + npart * 4 + k;
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[2 * k], bb = x[2 * k + 1];
          x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
        }
      }
      if (hasnew) {
        const float ik = 1.f / ksc, iv = 1.f / vsc;
        uint2 nk, nv;
        nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
        nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
        const long off = (long)nloc * ROWB + kvh * 64 + 8 * npart;
        *reinterpret_cast<uint2*>(p.kc + off) = nk;
        *reinterpret_cast<uint2*>(p.vc + off) = nv;
        reinterpret_cast<uint2*>(smem + W5_SOFF_STASH)[tid] = nk;
        reinterpret_cast<uint2*>(smem + W5_SOFF_STASH + 1024)[tid] = nv;
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
    }
    if (wi < 2) {
      // ---- loaders: 64 threads, 4 keys x (K, V) 16-B chunks each per tile (this head's 64-B half rows)
      const uint8_t* kbase = p.kc + kvh * 64 + lch * 16;
      const uint8_t* vbase = p.vc + kvh * 64 + lch * 16;
      int swzl[4];
#pragma unroll
      for (int i = 0; i < 4; i++) swzl[i] = swz64(lkey + 16 * i, lch);
      for (int tb = 0; tb < ntiles; tb += 4) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int t = tb + j;
          if (t < ntiles) {
            if (t >= W5_SNS) mb_wait(mbe + 8 * (t % W5_SNS), ((t / W5_SNS) - 1) & 1);
            const int st = t % W5_SNS;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const int pid = rr[j][i];
              const int pos = tile0 + t * BN + lkey + 16 * i;
              const bool ok = pid >= 0;
              const unsigned rowi = ok ? (PG1 ? (unsigned)pid : (unsigned)(pid * p.page + (pos & pmask))) : 0u;
              const size_t ro = (size_t)rowi * (unsigned)ROWB;
              const uint32_t dsm = st * 4096 + swzl[i];
              cp16h(sbase + dsm, kbase + ro, ok ? 16 : 0);
              cp16h(sbase + W5_SOFF_V + dsm, vbase + ro, ok ? 16 : 0);
            }
            ld_pt(t + 4, rr[j]);
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
          }
        }
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
    } else {
      // ---- converters: 64 threads; thread = (position group m, 32-dim group dg, 16-dim half u)
      const int key = tid - 64;
      for (int u = 0; u < ntiles; u++) {
        const int st = u % W5_SNS, vs = u % W5_NVH;
        mb_wait(mbf + 8 * st, (u / W5_SNS) & 1);
        if (u >= W5_NVH) mb_wait(mbve + 8 * vs, ((u / W5_NVH) - 1) & 1);
        if (last && u == ntiles - 1) {
          // new rows land after the (zero-filled) gathers of their slots
          for (int e = key; e < 8 * L; e += 64) {
            const int rj = e >> 3, rp = e & 7;
            const int k2 = BN - L + rj, ch = rp >> 1, sub = (rp & 1) * 8;
            *reinterpret_cast<uint2*>(smem + st * 4096 + swz64(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W5_SOFF_STASH)[e];
            *reinterpret_cast<uint2*>(smem + W5_SOFF_V + st * 4096 + swz64(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W5_SOFF_STASH + 1024)[e];
          }
          asm volatile("bar.sync 5, 64;" ::: "memory");
        }
        const uint8_t* V = smem + W5_SOFF_V + st * 4096;
        uint8_t* vt = smem + W5_SOFF_VH + vs * W5_VSL;
        {
          // V^T as the K-major B of an E4M3 PV: row = head dim (SW64, 64 B), column j = key in P's register order
          const int m = key & 15, dg = (key >> 4) & 1, uu = key >> 5;
          const int kb = m >> 3, hi = (m >> 2) & 1, cc = m & 3;
          const int k0 = 32 * kb + 16 * hi + 2 * cc;
          uint4 rq[4];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int kq = k0 + (q & 1) + 8 * (q >> 1);
            rq[q] = *reinterpret_cast<const uint4*>(V + swz64(kq, 2 * dg + uu));
          }
          const int jb = 4 * m;
#pragma unroll
          for (int dl = 0; dl < 16; dl++) {
            const int wsel = (dl >> 2) & 3, by = dl & 3;
            auto W = [&](const uint4& x) { return wsel == 0 ? x.x : wsel == 1 ? x.y : wsel == 2 ? x.z : x.w; };
            const uint32_t sel = (uint32_t)by | ((uint32_t)(by + 4) << 4);
            const uint32_t lo = prmt(W(rq[0]), W(rq[1]), sel), hi2 = prmt(W(rq[2]), W(rq[3]), sel);
            const uint32_t word = prmt(lo, hi2, 0x5410);
            const int dd = dg * 32 + uu * 16 + dl;
            *reinterpret_cast<uint32_t*>(vt + (dd >> 3) * 512 + (dd & 7) * 64 + ((((jb >> 4) ^ ((dd >> 1) & 3))) << 4) + (jb & 15)) = word;
          }
        }
        fence_async();
        mb_arrive(mbvf + 8 * vs);
        mb_arrive(mbe + 8 * st);
      }
    }
    asm volatile("griddepcontrol.launch_dependents;");
    return;
  }

  // ---------------- consumer ----------------
  uint32_t qa[2][4];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int j = 2 * mt + hh;
    float x[16];
#pragma unroll
    for (int q = 0; q < 4; q++) bf4(qraw[hh][q], x + 4 * q);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rinv;
    if (ROPE && j < L) {
#pragma unroll
      for (int q = 0; q < 4; q++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int e = j * 32 + 8 * q + 2 * c + k;
          const float cs = tab[2 * e], sn = tab[2 * e + 1];
          const float a = x[4 * q + 2 * k], bb = x[4 * q + 2 * k + 1];
          x[4 * q + 2 * k] = a * cs - bb * sn; x[4 * q + 2 * k + 1] = a * sn + bb * cs;
        }
    }
#pragma unroll
    for (int q = 0; q < 4; q++) qa[q >> 1][((q & 1) << 1) | hh] = fp8x4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
  }
  const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
  const float scale = p.sl2 * p.qsf * ksc;
  const uint64_t dk0 = mkdesc64(sbase), dk1 = mkdesc64(sbase + 32);

  float o[36], s[32];
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
  float mrow[2] = {-1e30f, -1e30f};
  uint32_t pa0[2][4], pa1[2][4];
  auto pv = [&](uint32_t (&pa)[2][4], int tt) {
    const uint32_t vs = sbase + W5_SOFF_VH + (tt % W5_NVH) * W5_VSL;
    const uint64_t dv = mkdesc64(vs);
#pragma unroll
    for (int kb = 0; kb < 2; kb++) wg_pv72f8(o, pa[kb], dv + (uint64_t)(kb * 2), 1);
  };
  auto step = [&](int t, uint32_t (&cur)[2][4], uint32_t (&prev)[2][4], auto first) {
    constexpr bool F = decltype(first)::value;
    const int st = t % W5_SNS;
    mb_wait(mbvf + 8 * (t % W5_NVH), (t / W5_NVH) & 1);
    wg_fence();
    wg_qk(s, qa[0], dk0 + (uint64_t)(st * 256), 0);
    wg_qk(s, qa[1], dk1 + (uint64_t)(st * 256), 1);
    wg_commit();
    if constexpr (!F) { wg_fence(); pv(prev, t - 1); wg_commit(); }
    if constexpr (!F) wg_wait1();
    else wg_wait0();
    mb_arrive(mbe + 8 * st);
    const int tstart = tile0 + t * BN;
    const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
                          (p.window <= 0 || tstart > seq + L - 1 - p.window);
    if (!interior) {
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
        const int qpos = hh ? qpos1 : qpos0;
        const int pos = tstart + nt * 8 + 2 * c + e;
        const bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
        s[i] = vis ? s[i] : -INFINITY;
      }
    }
    float al0, al1;
    {
      float m0[8], m1[8];
#pragma unroll
      for (int nt = 0; nt < 8; nt++) { m0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]); m1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]); }
#pragma unroll
      for (int k = 4; k > 0; k >>= 1)
#pragma unroll
        for (int i = 0; i < k; i++) { m0[i] = fmaxf(m0[i], m0[i + k]); m1[i] = fmaxf(m1[i], m1[i + k]); }
      float mx0 = m0[0], mx1 = m1[0];
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      const float mn0 = fmaxf(mrow[0], mx0 * scale), mn1 = fmaxf(mrow[1], mx1 * scale);
      al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
      mrow[0] = mn0; mrow[1] = mn1;
      const float o0 = 8.f - mn0, o1 = 8.f - mn1;
      float pf[32];
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        pf[4 * nt] = ex2(fmaf(s[4 * nt], scale, o0)); pf[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], scale, o0));
        pf[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], scale, o1)); pf[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], scale, o1));
      }
#pragma unroll
      for (int kb = 0; kb < 2; kb++)
#pragma unroll
        for (int hi = 0; hi < 2; hi++)
#pragma unroll
          for (int hr = 0; hr < 2; hr++) {
            const int n0 = 4 * kb + 2 * hi;
            cur[kb][2 * hi + hr] = fp8x4(pf[4 * n0 + 2 * hr], pf[4 * n0 + 2 * hr + 1], pf[4 * (n0 + 1) + 2 * hr], pf[4 * (n0 + 1) + 2 * hr + 1]);
          }
    }
    if constexpr (!F) { wg_wait0(); mb_arrive(mbve + 8 * ((t - 1) % W5_NVH)); }
    if (__any_sync(0xffffffff, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
      for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
    }
  };
  using TF = std::integral_constant<bool, true>;
  using FF = std::integral_constant<bool, false>;
  if (ntiles > 0) step(0, pa0, pa1, TF{});
  int t = 1;
  for (; t + 1 < ntiles; t += 2) { step(t, pa1, pa0, FF{}); step(t + 1, pa0, pa1, FF{}); }
  if (t < ntiles) step(t, pa1, pa0, FF{});
  if (ntiles > 0) {
    wg_fence();
    if ((ntiles - 1) & 1) pv(pa1, ntiles - 1); else pv(pa0, ntiles - 1);
    wg_commit();
  }
  wg_wait0();
  asm volatile("griddepcontrol.launch_dependents;");

#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float l = o[32 + 2 * hh];
    const int m = 16 * mt + r + 8 * hh;
    if (m >= M) continue;
    const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
    const float inv = l > 0.f ? vsc / l : 0.f;
    float* op = p.op + base * 64;
#pragma unroll
    for (int nd = 0; nd < 8; nd++)
      *reinterpret_cast<float2*>(op + nd * 8 + 2 * c) = make_float2(o[4 * nd + 2 * hh] * inv, o[4 * nd + 2 * hh + 1] * inv);
    if (c == 0) p.lp[base] = l > 0.f ? mrow[hh] - 8.f + __log2f(l) : -INFINITY;
  }
}
template <bool ROPE, bool PG1> static void setup_ws5() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(ws5_kernel<ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, W5_SSMEM + 1024); set = true; }
}

// ---------------- sliding-window decode (q_len 1): one straight-line pass over the window ----------------
// NS splits per (request, KV-head pair), each a CTA of 8 warps with TPC = 32 / NS whole 64-key tiles (a 2,048-key
// window is 32 tiles, aligned to the newest key). Warp w owns KV head (w & 1) and keys 16 (w >> 1) .. + 15 of every
// tile. The length load goes out first, the page-table entries the moment it lands, the row gathers the moment they
// land, every tile at once (no ring); the other cold loads, the RoPE table and the Q fragments ride in the gaps.
// Cross-CTA merge: MERGE 0 partials to global for the combine kernel; MERGE 1 the NS CTAs of a group form one
// cluster, push their partial rows into the finishing CTA's shared memory (DSMEM) and meet at the cluster barrier;
// MERGE 2 a ticket counter (never zeroed: every launch adds exactly 64 per group) and the last CTA merges.
#ifndef SWD_DBG
#define SWDST(k)
#endif
__device__ __forceinline__ void cp_wait_n(int n) {   // n is a compile-time constant after unrolling
  if (n <= 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  else if (n == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
  else if (n == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
  else if (n == 3) asm volatile("cp.async.wait_group 3;" ::: "memory");
  else if (n == 4) asm volatile("cp.async.wait_group 4;" ::: "memory");
  else if (n == 5) asm volatile("cp.async.wait_group 5;" ::: "memory");
  else if (n == 6) asm volatile("cp.async.wait_group 6;" ::: "memory");
  else asm volatile("cp.async.wait_group 7;" ::: "memory");
}
__device__ __forceinline__ uint32_t bf16x2(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ void cpa4(uint32_t dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src)); }
__device__ __forceinline__ int ldv32(const int* p) { int v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ void cpa8(uint32_t dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst), "l"(src)); }
// aT staging area (after the merge buffers): q rows (2 KB), gate rows (2 KB), new K / V raw rows (2 KB each), inv_freq, scalars
#define STG_Q 0
#define STG_G 2048
#define STG_K 4096
#define STG_V 6144
#define STG_F 8192
#define STG_S 8320
#define STG_QA 8448
#define STG_BYTES (8448 + 4096)
#define SWD_TPC(NS) (32 / (NS))
#define SWD_S_V(NS) (SWD_TPC(NS) * 8192)
#define SWD_S_TAB(NS) (2 * SWD_TPC(NS) * 8192)
#define SWD_S_RECV(NS) (SWD_S_TAB(NS) + 256)
#define SWD_S_RLSE(NS) (SWD_S_RECV(NS) + 16 * 256)
#define SWD_S_FLAG(NS) (SWD_S_RLSE(NS) + 16 * 4)
#define SWD_S_STG(NS) ((SWD_S_FLAG(NS) + 16 + 127) / 128 * 128)
#define SWD_SMEM(NS) (SWD_S_STG(NS) + STG_BYTES)
#define SWD_S_MB(NS) (SWD_S_FLAG(NS) + 8)

template <int NT>
__device__ __forceinline__ void vA_amerge(const P& p, const SP& sp, const int b, const int hp, const int row, const int part4,
                                          const float4 o4, const float lse, const int target, int* flag);
// zAP SWH: FP16-accumulated mma.sync (c0 swd / c2 ci06d): accumulator registers hold (col 2c, col 2c + 1) of rows g / g + 8
__device__ __forceinline__ void mma16816h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t swh_fma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t v; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c)); return v; }
__device__ __forceinline__ uint32_t swh_mul2(uint32_t a, uint32_t b) { uint32_t v; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ uint32_t swh_add2(uint32_t a, uint32_t b) { uint32_t v; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ uint32_t swh_max2(uint32_t a, uint32_t b) { uint32_t v; asm("max.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ uint32_t swh_ex2(uint32_t x) { uint32_t v; asm("ex2.approx.f16x2 %0, %1;" : "=r"(v) : "r"(x)); return v; }
__device__ __forceinline__ uint32_t swh_pk(float lo, float hi) { uint32_t v; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo)); return v; }
__device__ __forceinline__ float swh_lo(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)(v & 0xFFFFu))); }
__device__ __forceinline__ float swh_hi(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)(v >> 16))); }

// Both tiles occupy one stage. The first instruction of each tile overwrites D.
// No C++ accumulator access can move inside this single asm's fence/wait interval.
__device__ __forceinline__ void zap_qk2_h(uint32_t (&d)[2][2], uint64_t a0, uint64_t b0) {
  const uint64_t a1 = a0 + 2, a2 = a0 + 512, a3 = a0 + 514, b1 = b0 + 2;
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.u32 p0, 0, 0;\nsetp.eq.u32 p1, 0, 0;\n"
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f16.e4m3.e4m3 {%0,%1}, %4, %8, p0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f16.e4m3.e4m3 {%0,%1}, %5, %9, p1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f16.e4m3.e4m3 {%2,%3}, %6, %8, p0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f16.e4m3.e4m3 {%2,%3}, %7, %9, p1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}"
    : "=r"(d[0][0]), "=r"(d[0][1]), "=r"(d[1][0]), "=r"(d[1][1])
    : "l"(a0), "l"(a1), "l"(a2), "l"(a3), "l"(b0), "l"(b1) : "memory");
}
// Both tiles occupy one stage. The first instruction of each tile overwrites D.
// No C++ accumulator access can move inside this single asm's fence/wait interval.
__device__ __forceinline__ void zap_qk2_f(float (&d)[2][4], uint64_t a0, uint64_t b0) {
  const uint64_t a1 = a0 + 2, a2 = a0 + 512, a3 = a0 + 514, b1 = b0 + 2;
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.u32 p0, 0, 0;\nsetp.eq.u32 p1, 0, 0;\n"
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %8, %12, p0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %9, %13, p1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%4,%5,%6,%7}, %10, %12, p0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%4,%5,%6,%7}, %11, %13, p1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
    : "l"(a0), "l"(a1), "l"(a2), "l"(a3), "l"(b0), "l"(b1) : "memory");
}
// Stack-free RoPE reduction. The input angle is the same FP32 product
// as the base. Reduce in FP64 before the bounded fast sin/cos instructions.
__device__ __forceinline__ void zap_sincos(float angle, float* sn, float* cs) {
  const double turns = nearbyint((double)angle * 0.15915494309189533577);
  double reduced = fma(-turns, 6.28318530717958623200, (double)angle);
  reduced = fma(-turns, 2.44929359829470641435e-16, reduced);
  __sincosf((float)reduced, sn, cs);
}

template <int NS, bool PG1, int MERGE, bool PAIR>
__global__ void __launch_bounds__(256, 2) swd_kernel(P p, SP sp) {
  constexpr int TPC = SWD_TPC(NS), LNS = NS == 16 ? 4 : (NS == 8 ? 3 : 2), SLOTS = 16 / NS;  // rows finished per CTA (MERGE 1)
  constexpr int S_V = SWD_S_V(NS), S_TAB = SWD_S_TAB(NS), S_RECV = SWD_S_RECV(NS), S_RLSE = SWD_S_RLSE(NS), S_FLAG = SWD_S_FLAG(NS);
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  if (MERGE == 1) { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + SWD_S_MB(NS)); }
  int kvl = ldv32(p.kvlen + b);                                      // the chain root: issued first
  unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));   // (ptxas keeps memory ops on their side of clock reads)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;                     // this warp: KV head h, keys kw .. kw + 15 of each tile
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qb = p.qkv + (long)b * QS;
  const int row16 = tid >> 4, part4 = tid & 15;                      // 16 rows (2 heads x 8 q-heads) x 16 x 4 dims
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const bool last = sid == NS - 1;
  const int nrow = lane >> 3, npart = lane & 7;   // aI WPP: warp 6 lanes 0..15 (pair 3 owns key 63)                        // new key / value: threads 0..15 = 2 heads x 8 parts
  // ---- aT: every cold load that does not depend on the length: cp.async into the staging area, issued at entry
  const uint32_t stg = sb + SWD_S_STG(NS);
  const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
  if (tid < 128) cp16f(stg + STG_Q + tid * 16, qb + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);   // rows (hp*2+h)*8+r
  if (MERGE == 2 && tid >= 128) { const int t = tid - 128; cp16f(stg + STG_G + t * 16, gb + (hp * 16 + (t >> 3)) * 64 + (t & 7) * 8); }
  if (MERGE == 1 && tid >= 128 && tid < 128 + 8 * SLOTS) {
    const int t = tid - 128, row = sid + NS * (t >> 3);
    cp16f(stg + STG_G + t * 16, gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + (t & 7) * 8);
  }
  if (tid < 8) cp16f(stg + STG_F + tid * 16, p.invf + tid * 4);
  if (tid == 8) cpa4(stg + STG_S, p.ks);
  if (tid == 9) cpa4(stg + STG_S + 4, p.vs);
  if (last && tid == 10) cpa8(stg + STG_S + 8, p.cloc + b);
  if (last && warp == 6 && lane < 16) {
    cp16f(stg + STG_K + lane * 16, qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    cp16f(stg + STG_V + lane * 16, qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (MERGE == 1 && gridDim.y <= 2 && PG1) {   // zAS SWPF: only my keys' page-table lines toward L2, under the guess kvl = row width
    const int kg = p.pt_stride, lg = max(kg - p.window, 0), Tg = (kg - lg + 63) >> 6, qg = NS - 1 - sid;
    const int eg = kg - ((qg * Tg + NS - 1) >> LNS) * 64, sg = max(lg, kg - (((qg + 1) * Tg + NS - 1) >> LNS) * 64);
    const int ln = (sg >> 5) + tid;
    if (tid < 8 && sg < eg && ln <= ((eg - 1) >> 5)) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + (long)b * p.pt_stride + ln * 32));
  } else if (MERGE == 1 && gridDim.y <= 2 && p.pt_stride <= NS * 256 * 32) {   // aC2 PF: my request's page-table row toward L2
    const int ln = sid * 256 + tid;
    if (ln * 32 < p.pt_stride) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + (long)b * p.pt_stride + ln * 32));
  }
  // ptxas would schedule the length's consumers first (critical-path priority) and issue the copies after it lands: a clock
  // read after the copies, folded into the length (min with a value >= 2^30: unchanged), pins the order
  { unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
  // ---- the window and this split's tiles (NS is a power of two: shifts only)
  const int seq = kvl - 1;
  const int lo = max(seq - p.window + 1, 0);
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;      // <= TPC
  const int tile0 = end - ntiles * 64, ldend = min(end, seq);
  SWDST(1);
  // ---- page-table entries of my keys (key lkey + 32 j of each tile; this thread gathers chunk lch of them)
  const int lkey = kw + (((warp & 1) * 32 + lane) >> 3), lch = lane & 7;   // aI WPP: pair-private gather
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 8 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");                                   // the page-table loads go out first
  if (MERGE == 1) cl_arrive_rel();
  // ---- row gathers: every tile at once, one commit group per tile (plain form on whole tiles, zero-fill at the edges
  //      and on the tiles past ntiles, whose zeros a tile pair may read)
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 8 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq)) {   // new-key slot: written below, never gathered (racecheck)
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  // ---- aT: the staging group landed (the TPC tile groups may still be in flight); RoPE table for the new position
  cp_wait_n(TPC);
  __syncwarp();
  const uint8_t* stgp = smem + SWD_S_STG(NS);
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  if (tid < 32) { const float invf_t = reinterpret_cast<const float*>(stgp + STG_F)[lane]; float sn, cs; sincosf((float)seq * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
  SWDST(2);
  __syncthreads();                                                    // the RoPE table and the staged loads
  SWDST(3);
  const float ksc = reinterpret_cast<const float*>(stgp + STG_S)[0], vsc = reinterpret_cast<const float*>(stgp + STG_S)[1];
  uint4 qraw[2];
  {
    const uint4* src = reinterpret_cast<const uint4*>(stgp + STG_Q + ((h * 8 + r) * 8 + 2 * c) * 16);
    qraw[0] = src[0]; qraw[1] = src[1];
  }
  uint2 graw = make_uint2(0, 0);
  uint32_t graw2 = 0;
  if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(stgp + STG_G + (row16 * 64 + part4 * 4) * 2);
  if (MERGE == 1 && warp < SLOTS) graw2 = *reinterpret_cast<const uint32_t*>(stgp + STG_G + warp * 128 + lane * 4);
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (last && warp == 6 && lane < 16) {
    kraw = *reinterpret_cast<const uint4*>(stgp + STG_K + lane * 16);
    vraw = *reinterpret_cast<const uint4*>(stgp + STG_V + lane * 16);
    nloc = *reinterpret_cast<const long long*>(stgp + STG_S + 8);
  }
  // ---- Q fragments of my head: rmsnorm * qsf, RoPE, bf16 (rows 8..15 of the m-tile are unused: zero)
  // aT: in the last split, warps < QSKIP compute the new K/V instead and take these from warp + QSRC (same KV head)
  constexpr int QSKIP = 0, QSRC = 2;   // aI WPP: off
  const bool qsh = last && warp < QSKIP;
  uint32_t qa[4][4];
  if (!qsh) {
  {
    float x[16];
    bf8(qraw[0], x); bf8(qraw[1], x + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
    for (int kq = 0; kq < 8; kq++) {
      const int e = 8 * c + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
      qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
    if (last && warp >= QSRC && warp < QSRC + QSKIP) {
      uint4* qd = reinterpret_cast<uint4*>(smem + SWD_S_STG(NS) + STG_QA + ((warp - QSRC) * 32 + lane) * 32);
      qd[0] = make_uint4(qa[0][0], qa[0][2], qa[1][0], qa[1][2]); qd[1] = make_uint4(qa[2][0], qa[2][2], qa[3][0], qa[3][2]);
    }
  }
  // ---- the new key / value (last split): rmsnorm + RoPE, fp8, into the cache now and into the last tile below
  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (last && warp == 6 && lane < 16) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      const int e = npart * 4 + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
    *reinterpret_cast<uint2*>(p.kc + off) = nk;
    *reinterpret_cast<uint2*>(p.vc + off) = nv;
    if (ntiles > 0) {   // aT: the new key's slot (63 of the last tile, never gathered) now; visible at the loop's first barrier
      const int ch = nrow * 4 + (npart >> 1), sb8 = (npart & 1) * 8, it = ntiles - 1;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sb8) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sb8) = nv;
    }
  }
  SWDST(4);
  // ---- this warp's 16 keys of every tile, head h
  const float scale = p.sl2 * ksc;
  // aI SAB: O^T[dim 8r + 2mt + {0,1}][heads 2c, 2c + 1]; row sums / maxima of heads 2c, 2c + 1
  float ot[4][4], lt[2] = {0.f, 0.f}, mh[2] = {-1e30f, -1e30f};
#pragma unroll
  for (int i = 0; i < 4; i++) { ot[i][0] = ot[i][1] = ot[i][2] = ot[i][3] = 0.f; }
  constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;              // tiles per step, n-tiles per step
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    cp_wait_n(TPC - STEP - i);                                        // tiles i .. i + STEP - 1 landed (this thread's part)
    asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");   // aI WPP: pair barrier
    if (i == 0) SWDST(5);
    if (i == 0 && qsh) {
      const uint4* qd = reinterpret_cast<const uint4*>(smem + SWD_S_STG(NS) + STG_QA + (warp * 32 + lane) * 32);
      const uint4 q0 = qd[0], q1 = qd[1];
      qa[0][0] = q0.x; qa[0][2] = q0.y; qa[1][0] = q0.z; qa[1][2] = q0.w; qa[2][0] = q1.x; qa[2][2] = q1.y; qa[3][0] = q1.z; qa[3][2] = q1.w;
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { qa[ks][1] = 0u; qa[ks][3] = 0u; }
    }
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    float st[STEP][4];                                                // aI SAB: S^T[keys kw + r, kw + r + 8][heads 2c, 2c + 1]
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      st[kt][0] = st[kt][1] = st[kt][2] = st[kt][3] = 0.f;
      const uint8_t* K = smem + (i + kt) * 8192;
      const uint4 ka = *reinterpret_cast<const uint4*>(K + koff(kw + r, h * 4 + c));
      const uint4 kb = *reinterpret_cast<const uint4*>(K + koff(kw + r + 8, h * 4 + c));
      const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t aq[4]; cvt4(wa[ks], aq[0], aq[2]); cvt4(wb[ks], aq[1], aq[3]); mma16816(st[kt], aq, qa[ks][0], qa[ks][2]); }
    }
    if (i == 0) SWDST(6);
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      if (!interior) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int pos = tstart + kt * 64 + kw + r + ((e >> 1) << 3);
          if (!(pos >= start && pos < end)) st[kt][e] = -INFINITY;
        }
      }
      m0 = fmaxf(m0, fmaxf(st[kt][0], st[kt][2])); m1 = fmaxf(m1, fmaxf(st[kt][1], st[kt][3]));
    }
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, x)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, x)); }
    const float n0 = fmaxf(mh[0], m0 * scale), n1 = fmaxf(mh[1], m1 * scale);
    const float al0 = ex2(mh[0] - n0), al1 = ex2(mh[1] - n1);
    mh[0] = n0; mh[1] = n1;
    lt[0] *= al0; lt[1] *= al1;
    uint32_t pb[STEP][2];
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      const float2 e01 = ex2h2f(fmaf(st[kt][0], scale, -n0), fmaf(st[kt][1], scale, -n1));
      const float2 e23 = ex2h2f(fmaf(st[kt][2], scale, -n0), fmaf(st[kt][3], scale, -n1));
      lt[0] += e01.x + e23.x; lt[1] += e01.y + e23.y;
      const uint32_t q01 = pack2(e01.x, e01.y), q23 = pack2(e23.x, e23.y);
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][0]) : "r"(q01));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][1]) : "r"(q23));
    }
#pragma unroll
    for (int mt = 0; mt < 4; mt++) { ot[mt][0] *= al0; ot[mt][1] *= al1; ot[mt][2] *= al0; ot[mt][3] *= al1; }
    if (i == 0) SWDST(7);
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) { const uint32_t aq[4] = {bA[2 * mt], bA[2 * mt + 1], bB[2 * mt], bB[2 * mt + 1]}; mma16816(ot[mt], aq, pb[kst][0], pb[kst][1]); }
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");             // sx B1' (#8081 item 3): the `i >= ntiles` break can skip the last wait: drain before the merge scratch / exit
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();                                                    // the tiles are dead: their space is the merge scratch
  // ---- cross-warp merge: the 4 key blocks of each head; thread (row16, part4) sums its 4 dims
  float* sm_o = reinterpret_cast<float*>(smem);                      // [2 heads][4 key blocks][8 rows][72] (mma column order)
  float* sm_m = sm_o + 2 * 4 * 8 * 72;
  float* sm_l = sm_m + 2 * 4 * 8;
  {
    const int slot = h * 4 + (warp >> 1);
    float* o = sm_o + (slot * 8 + r) * 72 + 2 * c;
#pragma unroll
    // aC2 P: (MERGE 1) the partial pre-scaled by 2^mrow: QK-norm has no weights, |logit| <= 8 * 5.473 * 8.5 / 8 * log2(e) < 68
    // log2 units, so 2^mrow and the sums stay inside fp32 (2^-68 .. 2^84) and the merge needs no common max
    (void)o;   // aI SAB: heads 2c, 2c + 1; dim 8r + 2mt + u sits at position (2mt + u) * 8 + r of the merge layout
    float l0 = lt[0], l1 = lt[1];
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) { l0 += __shfl_xor_sync(0xffffffff, l0, x); l1 += __shfl_xor_sync(0xffffffff, l1, x); }
    const float e0 = MERGE == 1 ? ex2(mh[0]) : 1.f, e1 = MERGE == 1 ? ex2(mh[1]) : 1.f;
    float* o0 = sm_o + (slot * 8 + 2 * c) * 72 + r;
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
      o0[(2 * mt) * 8] = ot[mt][0] * e0; o0[72 + (2 * mt) * 8] = ot[mt][1] * e1;
      o0[(2 * mt + 1) * 8] = ot[mt][2] * e0; o0[72 + (2 * mt + 1) * 8] = ot[mt][3] * e1;
    }
    if (r == 0) { sm_m[slot * 8 + 2 * c] = mh[0]; sm_m[slot * 8 + 2 * c + 1] = mh[1]; sm_l[slot * 8 + 2 * c] = l0 * e0; sm_l[slot * 8 + 2 * c + 1] = l1 * e1; }
  }
  __syncthreads();
  const int hh = row16 >> 3, g = row16 & 7;
  float mm = -1e30f;
  float wt[4], lsum = 0.f;
  if (MERGE == 1) {   // aC2 P: pre-scaled partials, plain sums
    mm = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) { wt[w] = 1.f; lsum += sm_l[(hh * 4 + w) * 8 + g]; }
  } else {
#pragma unroll
  for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(hh * 4 + w) * 8 + g]);
#pragma unroll
  for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(hh * 4 + w) * 8 + g] - mm); lsum += wt[w] * sm_l[(hh * 4 + w) * 8 + g]; }
  }
  float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    // dims part4 * 4 + q sit at positions ((part4 & 1) * 4 + q) * 8 + (part4 >> 1)
    const int pbase = (part4 & 1) * 32 + (part4 >> 1);
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const float* src = sm_o + ((hh * 4 + w) * 8 + g) * 72 + pbase;
      o4.x += wt[w] * src[0]; o4.y += wt[w] * src[8]; o4.z += wt[w] * src[16]; o4.w += wt[w] * src[24];
    }
  }
  const float inv = lsum > 0.f ? (MERGE == 1 ? __fdividef(vsc, lsum) : vsc / lsum) : 0.f;
  o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
  const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
  const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
  SWDST(14);
  if (MERGE == 0) {
    const long base = ((long)(b * HKV + kvh) * NS + sid) * 8 + g;
    *reinterpret_cast<float4*>(p.op + base * 64 + part4 * 4) = o4;
    if (part4 == 0) p.lp[base] = lse;
    return;
  }
  if (MERGE == 1) {
    cl_wait_acq();                                                    // every CTA passed its mbarrier init (arrived at entry)
    {
      const int rank = row16 & (NS - 1), slot = row16 >> LNS;
      const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
      st_async2u(cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part4 * 4) * 2, rank), pack2(o4.x, o4.y), pack2(o4.z, o4.w), rmb);   // aT a9: fp16 partial
      if (part4 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lsum, rmb);   // aC2 O: W = 2^lse
    }
    if (warp >= SLOTS) return;                                        // senders leave; the owner rows' warps wait for their partials
    // aC2 G: the gate's sigmoid while the partials are in flight
    const float2 gfp_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const float sgx_ = __fdividef(1.f, 1.f + __expf(-gfp_.x)), sgy_ = __fdividef(1.f, 1.f + __expf(-gfp_.y));
    if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (64 * 2 + 4));
    mbar_wait0h(sb + S_FLAG + 8);
    SWDST(10);
    if (warp < SLOTS) {
      // my rows (sid + NS * warp): NS partials each, dims 2 lane, 2 lane + 1
      const __half* recv = reinterpret_cast<const __half*>(smem + S_RECV);
      const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
      float l[NS]; float2 o[NS];
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane)); }
      // aC2 O: l[] = W = 2^lse of each partial: weighted sums, 4 independent chains
      float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) { wq[s2 & 3] += l[s2]; xq[s2 & 3] = fmaf(l[s2], o[s2].x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l[s2], o[s2].y, yq[s2 & 3]); }
      const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
      float ax = (xq[0] + xq[1]) + (xq[2] + xq[3]), ay = (yq[0] + yq[1]) + (yq[2] + yq[3]);
      const float iw = __fdividef(1.f, ws);
      ax *= iw; ay *= iw;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&graw2);
      const float2 gf = __bfloat1622float2(gg);
      const int rowf = sid + NS * warp, hqr = (hp * 2 + (rowf >> 3)) * 8 + (rowf & 7);
      *reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + hqr) * 64 + 2 * lane) =
          bf16x2(ax * rr * sgx_, ay * rr * sgy_); (void)gf;
      SWDST(15);
    }
    return;
  }
  // MERGE 2 (vAb): red merge into the persistent workspace (vA_amerge), the last CTA of the group finishes
  (void)graw; (void)kvh; (void)hq;
  vA_amerge<256>(p, sp, b, hp, row16, part4, o4, lse, NS, reinterpret_cast<int*>(smem + S_FLAG));
  SWDST(13);
}

// zAP: only the existing NS16/PG1/MERGE1/PAIR route is specialized.
template <>
__global__ void __launch_bounds__(256, 2) swd_kernel<16, true, 1, true>(P p, SP sp) {
  constexpr int NS = 16, MERGE = 1;
  constexpr bool PG1 = true, PAIR = true;
  constexpr int TPC = SWD_TPC(NS), LNS = NS == 16 ? 4 : (NS == 8 ? 3 : 2), SLOTS = 16 / NS;  // rows finished per CTA (MERGE 1)
  constexpr int S_V = SWD_S_V(NS), S_TAB = SWD_S_TAB(NS), S_RECV = SWD_S_RECV(NS), S_RLSE = SWD_S_RLSE(NS), S_FLAG = SWD_S_FLAG(NS);
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  if (MERGE == 1) { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + SWD_S_MB(NS)); }
  int kvl = ldv32(p.kvlen + b);                                      // the chain root: issued first
  unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));   // (ptxas keeps memory ops on their side of clock reads)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;                     // this warp: KV head h, keys kw .. kw + 15 of each tile
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qb = p.qkv + (long)b * QS;
  const int row16 = tid >> 4, part4 = tid & 15;                      // 16 rows (2 heads x 8 q-heads) x 16 x 4 dims
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const bool last = sid == NS - 1;
  const int nrow = lane >> 3, npart = lane & 7;   // aI WPP: warp 6 lanes 0..15 (pair 3 owns key 63)                        // new key / value: threads 0..15 = 2 heads x 8 parts
  // ---- aT: every cold load that does not depend on the length: cp.async into the staging area, issued at entry
  const uint32_t stg = sb + SWD_S_STG(NS);
  const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
  if (tid < 128) cp16f(stg + STG_Q + tid * 16, qb + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);   // rows (hp*2+h)*8+r
  if (MERGE == 2 && tid >= 128) { const int t = tid - 128; cp16f(stg + STG_G + t * 16, gb + (hp * 16 + (t >> 3)) * 64 + (t & 7) * 8); }
  if (MERGE == 1 && tid >= 128 && tid < 128 + 8 * SLOTS) {
    const int t = tid - 128, row = sid + NS * (t >> 3);
    cp16f(stg + STG_G + t * 16, gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + (t & 7) * 8);
  }
  if (tid < 8) cp16f(stg + STG_F + tid * 16, p.invf + tid * 4);
  if (tid == 8) cpa4(stg + STG_S, p.ks);
  if (tid == 9) cpa4(stg + STG_S + 4, p.vs);
  if (last && tid == 10) cpa8(stg + STG_S + 8, p.cloc + b);
  if (last && warp == 6 && lane < 16) {
    cp16f(stg + STG_K + lane * 16, qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    cp16f(stg + STG_V + lane * 16, qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (MERGE == 1 && gridDim.y <= 2 && PG1) {   // zAS SWPF: only my keys' page-table lines toward L2, under the guess kvl = row width
    const int kg = p.pt_stride, lg = max(kg - p.window, 0), Tg = (kg - lg + 63) >> 6, qg = NS - 1 - sid;
    const int eg = kg - ((qg * Tg + NS - 1) >> LNS) * 64, sg = max(lg, kg - (((qg + 1) * Tg + NS - 1) >> LNS) * 64);
    const int ln = (sg >> 5) + tid;
    if (tid < 8 && sg < eg && ln <= ((eg - 1) >> 5)) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + (long)b * p.pt_stride + ln * 32));
  } else if (MERGE == 1 && gridDim.y <= 2 && p.pt_stride <= NS * 256 * 32) {   // aC2 PF: my request's page-table row toward L2
    const int ln = sid * 256 + tid;
    if (ln * 32 < p.pt_stride) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + (long)b * p.pt_stride + ln * 32));
  }
  // ptxas would schedule the length's consumers first (critical-path priority) and issue the copies after it lands: a clock
  // read after the copies, folded into the length (min with a value >= 2^30: unchanged), pins the order
  { unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
  // ---- the window and this split's tiles (NS is a power of two: shifts only)
  const int seq = kvl - 1;
  const int lo = max(seq - p.window + 1, 0);
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;      // <= TPC
  const int tile0 = end - ntiles * 64, ldend = min(end, seq);
  SWDST(1);
  // ---- page-table entries of my keys (key lkey + 32 j of each tile; this thread gathers chunk lch of them)
  const int lkey = kw + (((warp & 1) * 32 + lane) >> 3), lch = lane & 7;   // aI WPP: pair-private gather
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 8 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");                                   // the page-table loads go out first
  if (MERGE == 1) cl_arrive_rel();
  // ---- row gathers: every tile at once, one commit group per tile (plain form on whole tiles, zero-fill at the edges
  //      and on the tiles past ntiles, whose zeros a tile pair may read)
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 8 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq)) {   // new-key slot: written below, never gathered (racecheck)
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  // ---- aT: the staging group landed (the TPC tile groups may still be in flight); RoPE table for the new position
  cp_wait_n(TPC);
  __syncwarp();
  const uint8_t* stgp = smem + SWD_S_STG(NS);
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  if (tid < 32) { const float invf_t = reinterpret_cast<const float*>(stgp + STG_F)[lane]; float sn, cs; zap_sincos((float)seq * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
  SWDST(2);
  __syncthreads();                                                    // the RoPE table and the staged loads
  SWDST(3);
  const float ksc = reinterpret_cast<const float*>(stgp + STG_S)[0], vsc = reinterpret_cast<const float*>(stgp + STG_S)[1];
  uint4 qraw[2];
  {
    const uint4* src = reinterpret_cast<const uint4*>(stgp + STG_Q + ((h * 8 + r) * 8 + 2 * c) * 16);
    qraw[0] = src[0]; qraw[1] = src[1];
  }
  uint2 graw = make_uint2(0, 0);
  uint32_t graw2 = 0;
  if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(stgp + STG_G + (row16 * 64 + part4 * 4) * 2);
  if (MERGE == 1 && warp < SLOTS) graw2 = *reinterpret_cast<const uint32_t*>(stgp + STG_G + warp * 128 + lane * 4);
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (last && warp == 6 && lane < 16) {
    kraw = *reinterpret_cast<const uint4*>(stgp + STG_K + lane * 16);
    vraw = *reinterpret_cast<const uint4*>(stgp + STG_V + lane * 16);
    nloc = *reinterpret_cast<const long long*>(stgp + STG_S + 8);
  }
  // ---- Q fragments of my head: rmsnorm * qsf, RoPE, bf16 (rows 8..15 of the m-tile are unused: zero)
  // aT: in the last split, warps < QSKIP compute the new K/V instead and take these from warp + QSRC (same KV head)
  constexpr int QSKIP = 0, QSRC = 2;   // aI WPP: off
  const bool qsh = last && warp < QSKIP;
  uint32_t qa[4][4];
  if (!qsh) {
  {
    float x[16];
    bf8(qraw[0], x); bf8(qraw[1], x + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
    for (int kq = 0; kq < 8; kq++) {
      const int e = 8 * c + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
      qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
    if (last && warp >= QSRC && warp < QSRC + QSKIP) {
      uint4* qd = reinterpret_cast<uint4*>(smem + SWD_S_STG(NS) + STG_QA + ((warp - QSRC) * 32 + lane) * 32);
      qd[0] = make_uint4(qa[0][0], qa[0][2], qa[1][0], qa[1][2]); qd[1] = make_uint4(qa[2][0], qa[2][2], qa[3][0], qa[3][2]);
    }
  }
  // ---- the new key / value (last split): rmsnorm + RoPE, fp8, into the cache now and into the last tile below
  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (last && warp == 6 && lane < 16) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      const int e = npart * 4 + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
    *reinterpret_cast<uint2*>(p.kc + off) = nk;
    *reinterpret_cast<uint2*>(p.vc + off) = nv;
    if (ntiles > 0) {   // aT: the new key's slot (63 of the last tile, never gathered) now; visible at the loop's first barrier
      const int ch = nrow * 4 + (npart >> 1), sb8 = (npart & 1) * 8, it = ntiles - 1;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sb8) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sb8) = nv;
    }
  }
  SWDST(4);
  // ---- this warp's 16 keys of every tile, head h
  const float scale = p.sl2 * ksc;
  // aI SAB: O^T[dim 8r + 2mt + {0,1}][heads 2c, 2c + 1]; row sums / maxima of heads 2c, 2c + 1
  float ot[4][4], lt[2] = {0.f, 0.f}, mh[2] = {-1e30f, -1e30f};
  uint32_t lt2 = 0u;   // zAP SWH: f16x2 row sums (heads 2c, 2c + 1)
  uint32_t oth[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};   // zAP SWH: f16x2 O^T accumulators
#pragma unroll
  for (int i = 0; i < 4; i++) { ot[i][0] = ot[i][1] = ot[i][2] = ot[i][3] = 0.f; }
  constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;              // tiles per step, n-tiles per step
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    cp_wait_n(TPC - STEP - i);                                        // tiles i .. i + STEP - 1 landed (this thread's part)
    asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");   // aI WPP: pair barrier
    if (i == 0) SWDST(5);
    if (i == 0 && qsh) {
      const uint4* qd = reinterpret_cast<const uint4*>(smem + SWD_S_STG(NS) + STG_QA + (warp * 32 + lane) * 32);
      const uint4 q0 = qd[0], q1 = qd[1];
      qa[0][0] = q0.x; qa[0][2] = q0.y; qa[1][0] = q0.z; qa[1][2] = q0.w; qa[2][0] = q1.x; qa[2][2] = q1.y; qa[3][0] = q1.z; qa[3][2] = q1.w;
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { qa[ks][1] = 0u; qa[ks][3] = 0u; }
    }
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    uint32_t st[STEP][2];                                             // zAP SWH: f16x2 S^T[key kw + r | kw + r + 8][heads 2c, 2c + 1]
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      st[kt][0] = st[kt][1] = 0u;
      const uint8_t* K = smem + (i + kt) * 8192;
      const uint4 ka = *reinterpret_cast<const uint4*>(K + koff(kw + r, h * 4 + c));
      const uint4 kb = *reinterpret_cast<const uint4*>(K + koff(kw + r + 8, h * 4 + c));
      const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t aq[4]; cvt4(wa[ks], aq[0], aq[2]); cvt4(wb[ks], aq[1], aq[3]); mma16816h(st[kt], aq, qa[ks][0], qa[ks][2]); }
    }
    if (i == 0) SWDST(6);
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    uint32_t mx2 = 0xFC00FC00u;                                       // zAP SWH: f16x2 row max of heads (2c, 2c + 1)
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      if (!interior) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + kt * 64 + kw + r + (e << 3);
          if (!(pos >= start && pos < end)) st[kt][e] = 0xFC00FC00u;   // f16 -inf (both heads)
        }
      }
      mx2 = swh_max2(mx2, swh_max2(st[kt][0], st[kt][1]));
    }
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) mx2 = swh_max2(mx2, __shfl_xor_sync(0xffffffff, mx2, x));
    // offsets rounded once to f16 and taken back (exact f32 bookkeeping); -30000 keeps a fully masked head finite (P = 0)
    const uint32_t nn2 = swh_pk(-fmaxf(fmaxf(mh[0], swh_lo(mx2) * scale), -30000.f), -fmaxf(fmaxf(mh[1], swh_hi(mx2) * scale), -30000.f));
    const float n0 = -swh_lo(nn2), n1 = -swh_hi(nn2);
    const float al0 = ex2(mh[0] - n0), al1 = ex2(mh[1] - n1);
    mh[0] = n0; mh[1] = n1;
    const uint32_t al2 = swh_pk(al0, al1), sc2 = swh_pk(scale, scale);
    lt2 = swh_mul2(lt2, al2);
    uint32_t pb[STEP][2];
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      const uint32_t q01 = swh_ex2(swh_fma2(st[kt][0], sc2, nn2)), q23 = swh_ex2(swh_fma2(st[kt][1], sc2, nn2));
      lt2 = swh_add2(lt2, swh_add2(q01, q23));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][0]) : "r"(q01));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][1]) : "r"(q23));
    }
#pragma unroll
    for (int mt = 0; mt < 4; mt++) { oth[mt][0] = swh_mul2(oth[mt][0], al2); oth[mt][1] = swh_mul2(oth[mt][1], al2); }
    if (i == 0) SWDST(7);
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) { const uint32_t aq[4] = {bA[2 * mt], bA[2 * mt + 1], bB[2 * mt], bB[2 * mt + 1]}; mma16816h(oth[mt], aq, pb[kst][0], pb[kst][1]); }
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
  }
#pragma unroll
  for (int mt = 0; mt < 4; mt++) { ot[mt][0] = swh_lo(oth[mt][0]); ot[mt][1] = swh_hi(oth[mt][0]); ot[mt][2] = swh_lo(oth[mt][1]); ot[mt][3] = swh_hi(oth[mt][1]); }
  lt[0] = swh_lo(lt2); lt[1] = swh_hi(lt2);   // zAP SWH: f16x2 row sums -> f32 for the merge
  asm volatile("cp.async.wait_group 0;" ::: "memory");             // sx B1' (#8081 item 3): the `i >= ntiles` break can skip the last wait: drain before the merge scratch / exit
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();                                                    // the tiles are dead: their space is the merge scratch
  // Packed local partials: FP16 normalized O, FP32 exponent weights.
  // A pre-scaled FP16 O would overflow for legal large logits. Instead
  // move exp2(m) from the producer's elementwise multiply to consumer FMA.
  uint32_t* sm_o = reinterpret_cast<uint32_t*>(smem); // [8 slots][8 heads][36 words]
  float* sm_m = reinterpret_cast<float*>(sm_o + 8 * 8 * 36);
  float* sm_l = sm_m + 64;
  {
    const int slot = h * 4 + (warp >> 1);
    float l0 = lt[0], l1 = lt[1];
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) { l0 += __shfl_xor_sync(0xffffffff, l0, x); l1 += __shfl_xor_sync(0xffffffff, l1, x); }
    const float e0 = ex2(mh[0]), e1 = ex2(mh[1]);
    uint32_t* o0 = sm_o + (slot * 8 + 2 * c) * 36 + r;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      o0[8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x5410);
      o0[36 + 8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x7632);
    }
    if (r == 0) {
      sm_m[slot * 8 + 2 * c] = e0; sm_m[slot * 8 + 2 * c + 1] = e1;
      sm_l[slot * 8 + 2 * c] = l0 * e0; sm_l[slot * 8 + 2 * c + 1] = l1 * e1;
    }
  }
  __syncthreads();
  const int hh = row16 >> 3, g = row16 & 7;
  const float mm = 0.f;
  float lsum = 0.f;
  float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
  const int pb = (part4 & 1) * 16 + (part4 >> 1);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int row = (hh * 4 + w) * 8 + g;
    const float weight = sm_m[row];
    lsum += sm_l[row];
    const uint32_t x = sm_o[row * 36 + pb], y = sm_o[row * 36 + pb + 8];
    o4.x = fmaf(weight, swh_lo(x), o4.x); o4.y = fmaf(weight, swh_hi(x), o4.y);
    o4.z = fmaf(weight, swh_lo(y), o4.z); o4.w = fmaf(weight, swh_hi(y), o4.w);
  }
  const float inv = lsum > 0.f ? (MERGE == 1 ? __fdividef(vsc, lsum) : vsc / lsum) : 0.f;
  o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
  const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
  const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
  SWDST(14);
  if (MERGE == 0) {
    const long base = ((long)(b * HKV + kvh) * NS + sid) * 8 + g;
    *reinterpret_cast<float4*>(p.op + base * 64 + part4 * 4) = o4;
    if (part4 == 0) p.lp[base] = lse;
    return;
  }
  if (MERGE == 1) {
    cl_wait_acq();                                                    // every CTA passed its mbarrier init (arrived at entry)
    {
      const int rank = row16 & (NS - 1), slot = row16 >> LNS;
      const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
      st_async2u(cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part4 * 4) * 2, rank), pack2(o4.x, o4.y), pack2(o4.z, o4.w), rmb);   // aT a9: fp16 partial
      if (part4 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lsum, rmb);   // aC2 O: W = 2^lse
    }
    if (warp >= SLOTS) return;                                        // senders leave; the owner rows' warps wait for their partials
    // aC2 G: the gate's sigmoid while the partials are in flight
    const float2 gfp_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const float sgx_ = __fdividef(1.f, 1.f + __expf(-gfp_.x)), sgy_ = __fdividef(1.f, 1.f + __expf(-gfp_.y));
    if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (64 * 2 + 4));
    mbar_wait0h(sb + S_FLAG + 8);
    SWDST(10);
    if (warp < SLOTS) {
      // my rows (sid + NS * warp): NS partials each, dims 2 lane, 2 lane + 1
      const __half* recv = reinterpret_cast<const __half*>(smem + S_RECV);
      const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
      float l[NS]; float2 o[NS];
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane)); }
      // aC2 O: l[] = W = 2^lse of each partial: weighted sums, 4 independent chains
      float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) { wq[s2 & 3] += l[s2]; xq[s2 & 3] = fmaf(l[s2], o[s2].x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l[s2], o[s2].y, yq[s2 & 3]); }
      const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
      float ax = (xq[0] + xq[1]) + (xq[2] + xq[3]), ay = (yq[0] + yq[1]) + (yq[2] + yq[3]);
      const float iw = __fdividef(1.f, ws);
      ax *= iw; ay *= iw;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&graw2);
      const float2 gf = __bfloat1622float2(gg);
      const int rowf = sid + NS * warp, hqr = (hp * 2 + (rowf >> 3)) * 8 + (rowf & 7);
      *reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + hqr) * 64 + 2 * lane) =
          bf16x2(ax * rr * sgx_, ay * rr * sgy_); (void)gf;
      SWDST(15);
    }
    return;
  }
  // MERGE 2 (vAb): red merge into the persistent workspace (vA_amerge), the last CTA of the group finishes
  (void)graw; (void)kvh; (void)hq;
  vA_amerge<256>(p, sp, b, hp, row16, part4, o4, lse, NS, reinterpret_cast<int*>(smem + S_FLAG));
  SWDST(13);
}

template <bool PG1>
__global__ void __launch_bounds__(256, 2) svt_kernel(P p, SP sp) {
  constexpr int NS = 16, MERGE = 1; constexpr bool PAIR = true;
  constexpr int TPC = SWD_TPC(NS), LNS = NS == 16 ? 4 : (NS == 8 ? 3 : 2), SLOTS = 16 / NS;  // rows finished per CTA (MERGE 1)
  constexpr int S_V = SWD_S_V(NS), S_TAB = SWD_S_TAB(NS), S_RECV = SWD_S_TAB(NS) + 2048, S_RLSE = S_RECV + 16 * 256, S_FLAG = S_RLSE + 16 * 4, S_STG = (S_FLAG + 16 + 127) / 128 * 128;
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, hp = blockIdx.z, L = p.L;
  const int b = blockIdx.y / L, jt = blockIdx.y - b * L;             // pseudo-request (b, block token jt)
  { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + S_FLAG + 8); cl_arrive_rel(); }
  int kvl = ldv32(p.kvlen + b) - L + jt + 1;                         // token jt's own causal end (the chain root, issued first)
  unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));   // (ptxas keeps memory ops on their side of clock reads)
  const long tk = (long)b * L + jt;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;                     // this warp: KV head h, keys kw .. kw + 15 of each tile
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qb = p.qkv + tk * QS;
  const int row16 = tid >> 4, part4 = tid & 15;                      // 16 rows (2 heads x 8 q-heads) x 16 x 4 dims
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const bool last = sid == NS - 1;
  const int nt = tid >> 4, nrow = (tid >> 3) & 1, npart = tid & 7;  // new keys 0..jt of the block: token nt, head nrow, 8 dims
  const bool hasnew = last && nt <= jt;
  // ---- aT: every cold load that does not depend on the length: cp.async into the staging area, issued at entry
  const uint32_t stg = sb + S_STG;
  const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
  if (tid < 128) cp16f(stg + STG_Q + tid * 16, qb + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);
  if (tid >= 128 && tid < 136) { const int t = tid - 128; cp16f(stg + STG_G + t * 16, gb + ((hp * 2 + (sid >> 3)) * 8 + (sid & 7)) * 64 + t * 8); }
  if (tid >= 136 && tid < 144) cp16f(stg + STG_F + (tid - 136) * 16, p.invf + (tid - 136) * 4);
  if (tid == 144) cpa4(stg + STG_S, p.ks);
  if (tid == 145) cpa4(stg + STG_S + 4, p.vs);
  if (last && tid == 146) cpa8(stg + STG_S + 8, p.cloc + tk);
  if (hasnew) {
    const __nv_bfloat16* nb = p.qkv + ((long)b * L + nt) * QS;
    cp16f(stg + STG_K + tid * 16, nb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    cp16f(stg + STG_V + tid * 16, nb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  // ptxas would schedule the length's consumers first (critical-path priority) and issue the copies after it lands: a clock
  // read after the copies, folded into the length (min with a value >= 2^30: unchanged), pins the order
  { unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
  // ---- the window and this split's tiles (NS is a power of two: shifts only)
  const int seq = kvl - 1;
  const int lo = max(seq - p.window + 1, 0);
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;      // <= TPC
  const int seq0 = kvl - 1 - jt;                                     // the block's first new position
  const int tile0 = end - ntiles * 64, ldend = min(end, seq0);
  SWDST(1);
  // ---- page-table entries of my keys (key lkey + 32 j of each tile; this thread gathers chunk lch of them)
  const int lkey = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 32 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");                                   // the page-table loads go out first
  // ---- row gathers: every tile at once, one commit group per tile (plain form on whole tiles, zero-fill at the edges
  //      and on the tiles past ntiles, whose zeros a tile pair may read)
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 32 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq0)) {   // new-key slots: written below, never gathered
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  // ---- aT: the staging group landed (the TPC tile groups may still be in flight); RoPE table for the block's positions
  cp_wait_n(TPC);
  __syncthreads();                                                    // the staged inv_freq (other warps' copies)
  const uint8_t* stgp = smem + S_STG;
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  if (tid < 32 * (jt + 1)) { const float invf_t = reinterpret_cast<const float*>(stgp + STG_F)[lane]; float sn, cs; sincosf((float)(seq0 + (tid >> 5)) * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
  SWDST(2);
  __syncthreads();                                                    // the RoPE table
  SWDST(3);
  const float ksc = reinterpret_cast<const float*>(stgp + STG_S)[0], vsc = reinterpret_cast<const float*>(stgp + STG_S)[1];
  uint4 qraw[2];
  {
    const uint4* src = reinterpret_cast<const uint4*>(stgp + STG_Q + ((h * 8 + r) * 8 + 2 * c) * 16);
    qraw[0] = src[0]; qraw[1] = src[1];
  }
  uint2 graw = make_uint2(0, 0);
  uint32_t graw2 = 0;
  if (warp < SLOTS) graw2 = *reinterpret_cast<const uint32_t*>(stgp + STG_G + lane * 4);
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    kraw = *reinterpret_cast<const uint4*>(stgp + STG_K + tid * 16);
    vraw = *reinterpret_cast<const uint4*>(stgp + STG_V + tid * 16);
    if (nt == jt) nloc = *reinterpret_cast<const long long*>(stgp + STG_S + 8);
  }
  // ---- Q fragments of my head: rmsnorm * qsf, RoPE, bf16 (rows 8..15 of the m-tile are unused: zero)
  // aT: in the last split, warps < QSKIP compute the new K/V instead and take these from warp + QSRC (same KV head)
  constexpr int QSKIP = 4, QSRC = 4;
  const bool qsh = last && warp < QSKIP;
  uint32_t qa[4][4];
  if (!qsh) {
  {
    float x[16];
    bf8(qraw[0], x); bf8(qraw[1], x + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
    for (int kq = 0; kq < 8; kq++) {
      const int e = jt * 32 + 8 * c + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
      qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
    if (last && warp >= QSRC && warp < QSRC + QSKIP) {
      uint4* qd = reinterpret_cast<uint4*>(smem + S_STG + STG_QA + ((warp - QSRC) * 32 + lane) * 32);
      qd[0] = make_uint4(qa[0][0], qa[0][2], qa[1][0], qa[1][2]); qd[1] = make_uint4(qa[2][0], qa[2][2], qa[3][0], qa[3][2]);
    }
  }
  // ---- the new key / value (last split): rmsnorm + RoPE, fp8, into the cache now and into the last tile below
  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (hasnew) {
    const unsigned hm = lane < 16 ? 0x0000ffffu : 0xffff0000u;
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(hm, ss, 1);
    ss += __shfl_xor_sync(hm, ss, 2);
    ss += __shfl_xor_sync(hm, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      const int e = nt * 32 + npart * 4 + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    if (nt == jt) {
      const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
      *reinterpret_cast<uint2*>(p.kc + off) = nk;
      *reinterpret_cast<uint2*>(p.vc + off) = nv;
    }
    const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1, slot = 63 - jt + nt;
    *reinterpret_cast<uint2*>(smem + it * 8192 + koff(slot, ch) + sub) = nk;
    *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(slot, ch) + sub) = nv;
  }
  SWDST(4);
  // ---- this warp's 16 keys of every tile, head h
  const float scale = p.sl2 * ksc;
  float acc[8][4], accl[4], mrow = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
  constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;              // tiles per step, n-tiles per step
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    cp_wait_n(TPC - STEP - i);                                        // tiles i .. i + STEP - 1 landed (this thread's part)
    __syncthreads();
    if (i == 0) SWDST(5);
    if (i == 0 && qsh) {
      const uint4* qd = reinterpret_cast<const uint4*>(smem + S_STG + STG_QA + (warp * 32 + lane) * 32);
      const uint4 q0 = qd[0], q1 = qd[1];
      qa[0][0] = q0.x; qa[0][2] = q0.y; qa[1][0] = q0.z; qa[1][2] = q0.w; qa[2][0] = q1.x; qa[2][2] = q1.y; qa[3][0] = q1.z; qa[3][2] = q1.w;
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { qa[ks][1] = 0u; qa[ks][3] = 0u; }
    }
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    float s[NTL][4];                                                  // [tile (nt >> 1), n-tile (nt & 1)][4]
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) {
      const uint8_t* K = smem + (i + (nt >> 1)) * 8192;
      const int key = kw + (nt & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    // mask (a step straddling the window's start, or one whose last tile is past the split's end) + online softmax
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    float mx;
    if (interior) {
      mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
      if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
    } else {
      mx = -1e30f;
#pragma unroll
      for (int nt = 0; nt < NTL; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
          const bool vis = pos >= start && pos < end;
          const float v = vis ? s[nt][e] : -INFINITY;
          s[nt][e] = v; mx = fmaxf(mx, v);
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    const float mn = fmaxf(mrow, mx * scale);
    const float al = ex2(mrow - mn);
    mrow = mn;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
    accl[0] *= al; accl[1] *= al;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
    if (i == 0) SWDST(7);
    // P V: one k-step of 16 keys per tile
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
  }
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();                                                    // the tiles are dead: their space is the merge scratch
  // ---- cross-warp merge: the 4 key blocks of each head; thread (row16, part4) sums its 4 dims
  float* sm_o = reinterpret_cast<float*>(smem);                      // [2 heads][4 key blocks][8 rows][72] (mma column order)
  float* sm_m = sm_o + 2 * 4 * 8 * 72;
  float* sm_l = sm_m + 2 * 4 * 8;
  {
    const int slot = h * 4 + (warp >> 1);
    float* o = sm_o + (slot * 8 + r) * 72 + 2 * c;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0], acc[nd][1]);
    if (c == 0) { sm_m[slot * 8 + r] = mrow; sm_l[slot * 8 + r] = accl[0]; }
  }
  __syncthreads();
  const int hh = row16 >> 3, g = row16 & 7;
  float mm = -1e30f;
#pragma unroll
  for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(hh * 4 + w) * 8 + g]);
  float wt[4], lsum = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(hh * 4 + w) * 8 + g] - mm); lsum += wt[w] * sm_l[(hh * 4 + w) * 8 + g]; }
  float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    // dims part4 * 4 + q sit at positions ((part4 & 1) * 4 + q) * 8 + (part4 >> 1)
    const int pbase = (part4 & 1) * 32 + (part4 >> 1);
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const float* src = sm_o + ((hh * 4 + w) * 8 + g) * 72 + pbase;
      o4.x += wt[w] * src[0]; o4.y += wt[w] * src[8]; o4.z += wt[w] * src[16]; o4.w += wt[w] * src[24];
    }
  }
  const float inv = lsum > 0.f ? vsc / lsum : 0.f;
  o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
  const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
  const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
  SWDST(14);
  if (MERGE == 0) {
    const long base = ((long)(b * HKV + kvh) * NS + sid) * 8 + g;
    *reinterpret_cast<float4*>(p.op + base * 64 + part4 * 4) = o4;
    if (part4 == 0) p.lp[base] = lse;
    return;
  }
  if (MERGE == 1) {
    cl_wait_acq();                                                    // every CTA passed its mbarrier init (arrived at entry)
    {
      const int rank = row16 & (NS - 1), slot = row16 >> LNS;
      const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
      st_async4(cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part4 * 4) * 4, rank), o4, rmb);
      if (part4 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lse, rmb);
    }
    if (warp >= SLOTS) return;                                        // senders leave; the owner rows' warps wait for their partials
    if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (16 * 16 + 4));
    mbar_wait0(sb + S_FLAG + 8);
    SWDST(10);
    if (warp < SLOTS) {
      // my rows (sid + NS * warp): NS partials each, dims 2 lane, 2 lane + 1
      const float* recv = reinterpret_cast<const float*>(smem + S_RECV);
      const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
      float l[NS]; float2 o[NS];
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = *reinterpret_cast<const float2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane); }
      float m = l[0];
#pragma unroll
      for (int s2 = 1; s2 < NS; s2++) m = fmaxf(m, l[s2]);
      float ws = 0.f, ax = 0.f, ay = 0.f;
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) {
        const float w = l[s2] > -INFINITY ? ex2(l[s2] - m) : 0.f;
        ws += w; ax = fmaf(w, o[s2].x, ax); ay = fmaf(w, o[s2].y, ay);
      }
      const float iw = __fdividef(1.f, ws);
      ax *= iw; ay *= iw;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&graw2);
      const float2 gf = __bfloat1622float2(gg);
      const int rowf = sid + NS * warp, hqr = (hp * 2 + (rowf >> 3)) * 8 + (rowf & 7);
      *reinterpret_cast<uint32_t*>(sp.out + (tk * p.HQ + hqr) * 64 + 2 * lane) =
          bf16x2(ax * rr * __fdividef(1.f, 1.f + __expf(-gf.x)), ay * rr * __fdividef(1.f, 1.f + __expf(-gf.y)));
      SWDST(15);
    }
    return;
  }
  // MERGE 2: partial to global, then the ticket
  const int grp = b * (HKV >> 1) + hp;
  float* pp = p.op + ((long)grp * NS + sid) * 1024;
  *reinterpret_cast<float4*>(pp + row16 * 64 + part4 * 4) = o4;
  if (part4 == 0) p.lp[((long)grp * NS + sid) * 16 + row16] = lse;
  __syncthreads();
  int* flag = reinterpret_cast<int*>(smem + S_FLAG);
  if (tid == 0) {
    __threadfence();   // aT a17: after the barrier (cumulative over the CTA's stores), right before the ticket
    const unsigned old = atomicAdd(sp.cnt + grp, 1u);
    *flag = old + 1u == (unsigned)NS;
  }
  __syncthreads();
  if (!*flag) return;
  if (tid == 0) sp.cnt[grp] = 0u;   // vA: the last arriver resets its ticket (zero at entry and exit, no state across calls)
  __threadfence();
  const float* op0 = p.op + (long)grp * NS * 1024 + row16 * 64 + part4 * 4;
  const float* lp0 = p.lp + (long)grp * NS * 16 + row16;
  float l[NS]; float4 oa[NS];
#pragma unroll
  for (int s2 = 0; s2 < NS; s2++) { l[s2] = __ldcg(lp0 + s2 * 16); oa[s2] = __ldcg(reinterpret_cast<const float4*>(op0 + s2 * 1024)); }
  float m = l[0];
#pragma unroll
  for (int s2 = 1; s2 < NS; s2++) m = fmaxf(m, l[s2]);
  float ws = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s2 = 0; s2 < NS; s2++) {
    const float w = l[s2] > -INFINITY ? ex2(l[s2] - m) : 0.f;
    ws += w;
    a[0] = fmaf(w, oa[s2].x, a[0]); a[1] = fmaf(w, oa[s2].y, a[1]); a[2] = fmaf(w, oa[s2].z, a[2]); a[3] = fmaf(w, oa[s2].w, a[3]);
  }
  const float iw = __fdividef(1.f, ws);
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) { a[k] *= iw; ss += a[k] * a[k]; }
#pragma unroll
  for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float4 sg = gate_sig(graw);
  uint2 ov;
  ov.x = bf16x2(a[0] * rr * sg.x, a[1] * rr * sg.y); ov.y = bf16x2(a[2] * rr * sg.z, a[3] * rr * sg.w);
  *reinterpret_cast<uint2*>(sp.out + ((long)b * p.HQ + hq) * 64 + part4 * 4) = ov;
  SWDST(13);
}

template <bool PG1> static void launch_svt(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  static bool set = false;
  constexpr int SM_ = (SWD_S_TAB(16) + 2048 + 16 * 256 + 16 * 4 + 16 + 127) / 128 * 128 + STG_BYTES;
  if (!set) {
    cudaFuncSetAttribute(svt_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_);
    cudaFuncSetAttribute(svt_kernel<PG1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    set = true;
  }
  cudaLaunchConfig_t lc = lc0;
  lc.gridDim = dim3(16, lc0.gridDim.y * p.L, p.HKV / 2);
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = SM_;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 16; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, svt_kernel<PG1>, p, sp);
}

// ---------------- aT svq: sliding verify (q_len L even), TWO block tokens per 16-CTA cluster ----------------
// svt runs one 16-CTA cluster per block token; the GPU has only 7 disjoint 16-SM cluster slots, so with L = 8 two of the
// eight clusters always share SMs (2 CTAs/SM) and end ~0.8 us late. svq packs tokens tA = 2z, tB = 2z + 1 into one
// cluster (m-tile rows 0..7 = tA's 8 q heads, rows 8..15 = tB's, rows svt leaves empty): L/2 = 4 clusters, one wave.
// Tiles are aligned to tA's causal end kvl (32 whole tiles of tA's window, 2 per split, as svt). tB sees the same keys
// minus the oldest (masked) plus its own new key at position kvl, which the newest split adds as one extra column of
// row B after its loop (scalar, from the new K/V it computes anyway). Merge: 32 rows per cluster, 2 per owner CTA, the
// svt DSMEM push + mbarrier. Staging / new-K/V warp split as svt (aT a4/a6).
#define SVQ_Q 0
#define SVQ_G 2048
#define SVQ_K 4096
#define SVQ_V 6144
#define SVQ_F 8192
#define SVQ_S 8320
#define SVQ_EX 8448
#define SVQ_QA 8704
#define SVQ_QB 16896
#define SVQ_STG_BYTES 18944
#define SVQ_S_TAB 40960
#define SVQ_S_RECV (SVQ_S_TAB + 2048)
#define SVQ_S_RLSE (SVQ_S_RECV + 16 * 2 * 256)
#define SVQ_S_FLAG (SVQ_S_RLSE + 16 * 2 * 4)
#define SVQ_S_STG ((SVQ_S_FLAG + 16 + 127) / 128 * 128)
#define SVQ_SMEM (SVQ_S_STG + SVQ_STG_BYTES)
template <bool PG1>
__global__ void __launch_bounds__(256, 2) svq_kernel(P p, SP sp) {
  constexpr int NS = 16, LNS = 4, TPC = 2, SLOTS = 2, STEP = 2, NTL = 4;
  constexpr int S_V = TPC * 8192, S_TAB = SVQ_S_TAB, S_RECV = SVQ_S_RECV, S_RLSE = SVQ_S_RLSE, S_FLAG = SVQ_S_FLAG, S_STG = SVQ_S_STG;
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, hp = blockIdx.z, L = p.L, NZ = L >> 1;
  const int b = blockIdx.y / NZ, z = blockIdx.y - b * NZ, tA = 2 * z, tB = tA + 1;
  { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + S_FLAG + 8); cl_arrive_rel(); }
  int kvl = ldv32(p.kvlen + b) - L + tA + 1;                         // token tA's causal end (the chain root, issued first)
  unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));
  const long tkA = (long)b * L + tA, tkB = tkA + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qbA = p.qkv + tkA * QS;
  const __nv_bfloat16* qbB = qbA + QS;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const bool last = sid == NS - 1;
  const int nt = tid >> 4, nrow = (tid >> 3) & 1, npart = tid & 7;  // new keys 0..tB of the block: token nt, head nrow, 8 dims
  const bool hasnew = last && nt <= tB;
  // ---- cold loads that do not depend on the length: cp.async into the staging area at entry
  const uint32_t stg = sb + S_STG;
  if (tid < 128) {
    cp16f(stg + SVQ_Q + tid * 16, qbA + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);
    cp16f(stg + SVQ_QB + tid * 16, qbB + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);
  }
  if (tid >= 128 && tid < 144) {   // gate rows of my 2 owned rows: slot w = head w, row sid (< 8: token A, else token B)
    const int t = tid - 128, w = t >> 3;
    const __nv_bfloat16* gq = (sid < 8 ? qbA : qbB) + (p.HQ + 2 * HKV) * 64;
    cp16f(stg + SVQ_G + t * 16, gq + ((hp * 2 + w) * 8 + (sid & 7)) * 64 + (t & 7) * 8);
  }
  if (tid >= 144 && tid < 152) cp16f(stg + SVQ_F + (tid - 144) * 16, p.invf + (tid - 144) * 4);
  if (tid == 152) cpa4(stg + SVQ_S, p.ks);
  if (tid == 153) cpa4(stg + SVQ_S + 4, p.vs);
  if (last && tid == 154) cpa8(stg + SVQ_S + 8, p.cloc + tkA);
  if (last && tid == 155) cpa8(stg + SVQ_S + 16, p.cloc + tkB);
  if (hasnew) {
    const __nv_bfloat16* nb = p.qkv + ((long)b * L + nt) * QS;
    cp16f(stg + SVQ_K + tid * 16, nb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    cp16f(stg + SVQ_V + tid * 16, nb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  { unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
  // ---- the window (tA's) and this split's tiles
  const int seq = kvl - 1;
  const int lo = max(seq - p.window + 1, 0);
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
  const int seq0 = kvl - 1 - tA;                                     // the block's first new position
  const int tile0 = end - ntiles * 64, ldend = min(end, seq0);
  const int loB = max(start, kvl + 1 - p.window);                    // tB: one key less at the old end
  SWDST(1);
  const int lkey = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 32 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 32 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq0)) {   // new-key slots: written below, never gathered
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  cp_wait_n(TPC);
  __syncthreads();
  const uint8_t* stgp = smem + S_STG;
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  if (tid < 32 * (tB + 1)) { const float invf_t = reinterpret_cast<const float*>(stgp + SVQ_F)[lane]; float sn, cs; sincosf((float)(seq0 + (tid >> 5)) * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
  SWDST(2);
  __syncthreads();
  SWDST(3);
  const float ksc = reinterpret_cast<const float*>(stgp + SVQ_S)[0], vsc = reinterpret_cast<const float*>(stgp + SVQ_S)[1];
  uint32_t graw2 = 0;
  if (warp < SLOTS) graw2 = *reinterpret_cast<const uint32_t*>(stgp + SVQ_G + warp * 128 + lane * 4);
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    kraw = *reinterpret_cast<const uint4*>(stgp + SVQ_K + tid * 16);
    vraw = *reinterpret_cast<const uint4*>(stgp + SVQ_V + tid * 16);
    if (nt == tA) nloc = *reinterpret_cast<const long long*>(stgp + SVQ_S + 8);
    if (nt == tB) nloc = *reinterpret_cast<const long long*>(stgp + SVQ_S + 16);
  }
  // ---- Q fragments: rows r (token tA) and r + 8 (token tB) of my head; last split: warps 0..3 take theirs from 4..7
  const bool qsh = last && warp < 4;
  uint32_t qa[4][4];
  if (!qsh) {
#pragma unroll
    for (int t = 0; t < 2; t++) {
      float x[16];
      {
        const uint4* src = reinterpret_cast<const uint4*>(stgp + (t ? SVQ_QB : SVQ_Q) + ((h * 8 + r) * 8 + 2 * c) * 16);
        const uint4 q0 = src[0], q1 = src[1];
        bf8(q0, x); bf8(q1, x + 8);
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
      for (int kq = 0; kq < 8; kq++) {
        const int e = (tA + t) * 32 + 8 * c + kq;
        const float cs = tab[2 * e], sn = tab[2 * e + 1];
        const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
        x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
      }
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        qa[ks][t] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
        qa[ks][2 + t] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      }
    }
    if (last && warp >= 4) {
      uint4* qd = reinterpret_cast<uint4*>(smem + S_STG + SVQ_QA + ((warp - 4) * 32 + lane) * 64);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) qd[ks] = make_uint4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
    }
  }
  // ---- new keys / values 0..tB (last split): rmsnorm + RoPE, fp8; tA's and tB's into the cache; 0..tA into the last tile,
  //      tB's (the extra column of row B) into the EX slot
  if (hasnew) {
    const unsigned hm = lane < 16 ? 0x0000ffffu : 0xffff0000u;
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(hm, ss, 1);
    ss += __shfl_xor_sync(hm, ss, 2);
    ss += __shfl_xor_sync(hm, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      const int e = nt * 32 + npart * 4 + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    uint2 nk, nv;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    if (nt == tA || nt == tB) {
      const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
      *reinterpret_cast<uint2*>(p.kc + off) = nk;
      *reinterpret_cast<uint2*>(p.vc + off) = nv;
    }
    if (nt <= tA) {
      const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1, slot = 63 - tA + nt;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(slot, ch) + sub) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(slot, ch) + sub) = nv;
    } else if (nt == tB) {   // EX: [K | V][head][64 dims] fp8
      *reinterpret_cast<uint2*>(smem + S_STG + SVQ_EX + nrow * 64 + npart * 8) = nk;
      *reinterpret_cast<uint2*>(smem + S_STG + SVQ_EX + 128 + nrow * 64 + npart * 8) = nv;
    }
  }
  SWDST(4);
  const float scale = p.sl2 * ksc;
  float acc[8][4], accl[4], mA = -1e30f, mB = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    cp_wait_n(TPC - STEP - i);
    __syncthreads();
    if (i == 0) SWDST(5);
    if (i == 0 && qsh) {
      const uint4* qd = reinterpret_cast<const uint4*>(smem + S_STG + SVQ_QA + (warp * 32 + lane) * 64);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { const uint4 q = qd[ks]; qa[ks][0] = q.x; qa[ks][1] = q.y; qa[ks][2] = q.z; qa[ks][3] = q.w; }
    }
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;
    float s[NTL][4];
#pragma unroll
    for (int q = 0; q < NTL; q++) s[q][0] = s[q][1] = s[q][2] = s[q][3] = 0.f;
#pragma unroll
    for (int q = 0; q < NTL; q++) {
      const uint8_t* K = smem + (i + (q >> 1)) * 8192;
      const int key = kw + (q & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[q], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    const bool interior = tstart >= loB && i + STEP - 1 < ntiles;
    float xA, xB;
    if (interior) {
      xA = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])), fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
      xB = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])), fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    } else {
      xA = -1e30f; xB = -1e30f;
#pragma unroll
      for (int q = 0; q < NTL; q++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (q >> 1) * 64 + kw + (q & 1) * 8 + 2 * c + e;
          const float va = (pos >= start && pos < end) ? s[q][e] : -INFINITY;
          const float vb = (pos >= loB && pos < end) ? s[q][2 + e] : -INFINITY;
          s[q][e] = va; s[q][2 + e] = vb; xA = fmaxf(xA, va); xB = fmaxf(xB, vb);
        }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffff, xA, 1)); xB = fmaxf(xB, __shfl_xor_sync(0xffffffff, xB, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffff, xA, 2)); xB = fmaxf(xB, __shfl_xor_sync(0xffffffff, xB, 2));
    const float nA = fmaxf(mA, xA * scale), nB = fmaxf(mB, xB * scale);
    const float alA = ex2(mA - nA), alB = ex2(mB - nB);
    mA = nA; mB = nB;
#pragma unroll
    for (int q = 0; q < NTL; q++) {
      { const float2 e2 = ex2h2f(fmaf(s[q][0], scale, -nA), fmaf(s[q][1], scale, -nA)); s[q][0] = e2.x; s[q][1] = e2.y; }
      { const float2 e2 = ex2h2f(fmaf(s[q][2], scale, -nB), fmaf(s[q][3], scale, -nB)); s[q][2] = e2.x; s[q][3] = e2.y; }
    }
    accl[0] *= alA; accl[1] *= alA; accl[2] *= alB; accl[3] *= alB;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= alA; acc[nd][1] *= alA; acc[nd][2] *= alB; acc[nd][3] *= alB; }
    if (i == 0) SWDST(7);
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = pack2(s[2 * kst][2], s[2 * kst][3]);
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = pack2(s[2 * kst + 1][2], s[2 * kst + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
  }
  // ---- the extra column of row B (tB's own new key, position kvl): newest split, warp h of each head (keys block 0)
  if (last && warp < 2) {
    const uint8_t* ex = smem + S_STG + SVQ_EX;
    float sx = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {   // qa[ks][1] / [3]: row r + 8, dims 16c + 4ks + {0,1} / {2,3} (the K fragment order)
      uint32_t k01, k23; cvt4(*reinterpret_cast<const uint32_t*>(ex + h * 64 + 16 * c + 4 * ks), k01, k23);
      const float2 qa01 = __half22float2(*reinterpret_cast<const __half2*>(&qa[ks][1]));
      const float2 qa23 = __half22float2(*reinterpret_cast<const __half2*>(&qa[ks][3]));
      const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&k01));
      const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&k23));
      sx = fmaf(qa01.x, ka.x, fmaf(qa01.y, ka.y, fmaf(qa23.x, kb.x, fmaf(qa23.y, kb.y, sx))));
    }
    sx += __shfl_xor_sync(0xffffffff, sx, 1);
    sx += __shfl_xor_sync(0xffffffff, sx, 2);
    const float nB = fmaxf(mB, sx * scale);
    const float alB = ex2(mB - nB), pB = __half2float(__float2half_rn(ex2(fmaf(sx, scale, -nB))));
    mB = nB;
    accl[2] = fmaf(accl[2], alB, pB); accl[3] = fmaf(accl[3], alB, pB);
    // acc[nd][e] is dim 8 (2c + e) + nd (the V fragment order; see the merge's position map)
#pragma unroll
    for (int nd = 0; nd < 8; nd++) {
      uint32_t w = (uint32_t)ex[128 + h * 64 + 16 * c + nd] | ((uint32_t)ex[128 + h * 64 + 16 * c + 8 + nd] << 8);
      uint32_t v01, vhi; cvt4(w, v01, vhi);
      const float2 vd = __half22float2(*reinterpret_cast<const __half2*>(&v01));
      acc[nd][2] = fmaf(acc[nd][2], alB, pB * vd.x); acc[nd][3] = fmaf(acc[nd][3], alB, pB * vd.y);
    }
  }
  __syncthreads();                                                    // the tiles are dead: merge scratch
  // ---- cross-warp merge: [2 heads][4 key blocks][16 rows][72]; thread (row32, part8) sums 8 dims
  float* sm_o = reinterpret_cast<float*>(smem);
  float* sm_m = sm_o + 2 * 4 * 16 * 72;
  float* sm_l = sm_m + 2 * 4 * 16;
  {
    const int slot = h * 4 + (warp >> 1);
    float* o = sm_o + (slot * 16 + r) * 72 + 2 * c;
#pragma unroll
    const float eA = ex2(mA), eB = ex2(mB);   // aC2 P: pre-scaled partials (|logit| < 68 log2 units: fp32-safe)
    for (int nd = 0; nd < 8; nd++) {
      *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0] * eA, acc[nd][1] * eA);
      *reinterpret_cast<float2*>(o + 8 * 72 + nd * 8) = make_float2(acc[nd][2] * eB, acc[nd][3] * eB);
    }
    if (c == 0) { sm_l[slot * 16 + r] = accl[0] * eA; sm_l[slot * 16 + 8 + r] = accl[2] * eB; }
  }
  __syncthreads();
  const int row32 = tid >> 3, part8 = tid & 7, hh = row32 >> 4, rr = row32 & 15;
  const float mm = 0.f; (void)sm_m;
  float lsum = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) lsum += sm_l[(hh * 4 + w) * 16 + rr];
  float o8[8];
#pragma unroll
  for (int q = 0; q < 8; q++) o8[q] = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const float* src = sm_o + ((hh * 4 + w) * 16 + rr) * 72 + part8;   // dim 8 * part8 + q sits at position q * 8 + part8
#pragma unroll
    for (int q = 0; q < 8; q++) o8[q] += src[q * 8];
  }
  const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
#pragma unroll
  for (int q = 0; q < 8; q++) o8[q] *= inv;
  SWDST(14);
  cl_wait_acq();
  {
    const int rank = rr, slot = hh;                                  // owner CTA rr finishes rows (head 0, rr) and (head 1, rr)
    const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
    // aT a8: the partial rows travel as fp16 (normalized partial outputs, |o| <= max|v| * v_scale; lse stays fp32): half the
    // DSMEM bytes, which bound this tail
    const uint32_t ra = cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part8 * 8) * 2, rank);
    const uint32_t h0 = pack2(o8[0], o8[1]), h1 = pack2(o8[2], o8[3]), h2 = pack2(o8[4], o8[5]), h3 = pack2(o8[6], o8[7]);
    st_async4(ra, make_float4(__uint_as_float(h0), __uint_as_float(h1), __uint_as_float(h2), __uint_as_float(h3)), rmb);
    if (part8 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lsum, rmb);   // aC2 O: W = 2^lse
  }
  if (warp >= SLOTS) return;
  // aC2 G: the gate's sigmoid while the partials are in flight
    const float2 gfp_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const float sgx_ = __fdividef(1.f, 1.f + __expf(-gfp_.x)), sgy_ = __fdividef(1.f, 1.f + __expf(-gfp_.y));
  if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (64 * 2 + 4));
  mbar_wait0h(sb + S_FLAG + 8);
  SWDST(10);
  {
    const __half* recv = reinterpret_cast<const __half*>(smem + S_RECV);
    const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
    float l[NS]; float2 o[NS];
#pragma unroll
    for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane)); }
    // aC2 O: l[] = W = 2^lse of each partial: weighted sums, 4 independent chains
    float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s2 = 0; s2 < NS; s2++) { wq[s2 & 3] += l[s2]; xq[s2 & 3] = fmaf(l[s2], o[s2].x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l[s2], o[s2].y, yq[s2 & 3]); }
    const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
    float ax = (xq[0] + xq[1]) + (xq[2] + xq[3]), ay = (yq[0] + yq[1]) + (yq[2] + yq[3]);
    const float iw = __fdividef(1.f, ws);
    ax *= iw; ay *= iw;
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
    const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const long tk = sid < 8 ? tkA : tkB;
    const int hq = (hp * 2 + warp) * 8 + (sid & 7);
    *reinterpret_cast<uint32_t*>(sp.out + (tk * p.HQ + hq) * 64 + 2 * lane) =
        bf16x2(ax * rq * sgx_, ay * rq * sgy_); (void)gf;
    SWDST(15);
  }
}
template <bool PG1> static void launch_svq(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(svq_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SVQ_SMEM);
    cudaFuncSetAttribute(svq_kernel<PG1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    set = true;
  }
  cudaLaunchConfig_t lc = lc0;
  lc.gridDim = dim3(16, lc0.gridDim.y * (p.L / 2), p.HKV / 2);
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = SVQ_SMEM;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 16; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, svq_kernel<PG1>, p, sp);
}

// Round 11 c6 experiment, modified by team miketung.
// Modified by team miketung: private Round 8 svq experiment.
// ---------------- aT svq: sliding verify (q_len L even), TWO block tokens per 16-CTA cluster ----------------
// svt runs one 16-CTA cluster per block token; the GPU has only 7 disjoint 16-SM cluster slots, so with L = 8 two of the
// eight clusters always share SMs (2 CTAs/SM) and end ~0.8 us late. svq packs tokens tA = 2z, tB = 2z + 1 into one
// cluster (m-tile rows 0..7 = tA's 8 q heads, rows 8..15 = tB's, rows svt leaves empty): L/2 = 4 clusters, one wave.
// Tiles are aligned to tA's causal end kvl (32 whole tiles of tA's window, 2 per split, as svt). tB sees the same keys
// minus the oldest (masked) plus its own new key at position kvl, which the newest split adds as one extra column of
// row B after its loop (scalar, from the new K/V it computes anyway). Merge: 32 rows per cluster, 2 per owner CTA, the
// svt DSMEM push + mbarrier. Staging / new-K/V warp split as svt (aT a4/a6).
#define CJ06_Q 0
#define CJ06_G 2048
#define CJ06_K 4096
#define CJ06_V 6144
#define CJ06_F 8192
#define CJ06_S 8320
#define CJ06_EX 8448
#define CJ06_QA 8704
#define CJ06_QB 16896
#define CJ06_STG_BYTES 18944
#define CJ06_S_TAB 65536
#define CJ06_S_RECV (CJ06_S_TAB + 2048)
#define CJ06_S_RLSE (CJ06_S_RECV + 16 * 2 * 256)
#define CJ06_S_FLAG (CJ06_S_RLSE + 16 * 2 * 4)
#define CJ06_S_STG ((CJ06_S_FLAG + 16 + 127) / 128 * 128)
#define CJ06_SMEM (CJ06_S_STG + CJ06_STG_BYTES)
template <bool PG1>
__global__ void __launch_bounds__(256, 2) cj06_kernel(P p, SP sp) {
  constexpr int NS = 8, LNS = 3, TPC = 4, SLOTS = 2, STEP = 4, NTL = 8;
  constexpr int S_V = TPC * 8192, S_TAB = CJ06_S_TAB, S_RECV = CJ06_S_RECV, S_RLSE = CJ06_S_RLSE, S_FLAG = CJ06_S_FLAG, S_STG = CJ06_S_STG;
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, hp = blockIdx.z >> 1, L = p.L, NZ = L >> 1;
  const int b = blockIdx.y / NZ, z = blockIdx.y - b * NZ, tA = 2 * z, tB = tA + 1;
  { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + S_FLAG + 8); cl_arrive_rel(); }
  int kvl = ldv32(p.kvlen + b) - L + tA + 1;                         // token tA's causal end (the chain root, issued first)
  unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));
  const long tkA = (long)b * L + tA, tkB = tkA + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  SWDST(0);
  const int h = blockIdx.z & 1, kw = (warp & 3) * 16;
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qbA = p.qkv + tkA * QS;
  const __nv_bfloat16* qbB = qbA + QS;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const bool last = sid == NS - 1;
  const int nt = tid >> 3, nrow = h, npart = tid & 7;  // new keys 0..tB of the block: token nt, head nrow, 8 dims
  const bool hasnew = last && nt <= tB;
  // ---- cold loads that do not depend on the length: cp.async into the staging area at entry
  const uint32_t stg = sb + S_STG;
  if (tid < 128) {
    cp16f(stg + CJ06_Q + tid * 16, qbA + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);
    cp16f(stg + CJ06_QB + tid * 16, qbB + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);
  }
  if (tid >= 128 && tid < 144) {   // gate rows of my 2 owned rows: slot w = head w, row sid (< 8: token A, else token B)
    const int t = tid - 128, w = t >> 3;
    const __nv_bfloat16* gq = (w == 0 ? qbA : qbB) + (p.HQ + 2 * HKV) * 64;
    cp16f(stg + CJ06_G + t * 16, gq + ((hp * 2 + h) * 8 + sid) * 64 + (t & 7) * 8);
  }
  if (tid >= 144 && tid < 152) cp16f(stg + CJ06_F + (tid - 144) * 16, p.invf + (tid - 144) * 4);
  if (tid == 152) cpa4(stg + CJ06_S, p.ks);
  if (tid == 153) cpa4(stg + CJ06_S + 4, p.vs);
  if (last && tid == 154) cpa8(stg + CJ06_S + 8, p.cloc + tkA);
  if (last && tid == 155) cpa8(stg + CJ06_S + 16, p.cloc + tkB);
  if (hasnew) {
    const __nv_bfloat16* nb = p.qkv + ((long)b * L + nt) * QS;
    cp16f(stg + CJ06_K + tid * 16, nb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    cp16f(stg + CJ06_V + tid * 16, nb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  { unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
  // ---- the window (tA's) and this split's tiles
  const int seq = kvl - 1;
  const int lo = max(seq - p.window + 1, 0);
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
  const int seq0 = kvl - 1 - tA;                                     // the block's first new position
  const int tile0 = end - ntiles * 64, ldend = min(end, seq0);
  const int loB = max(start, kvl + 1 - p.window);                    // tB: one key less at the old end
  SWDST(1);
  const int lkey = tid >> 2, lch = (tid & 3) + h * 4;
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][1];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 1; j++) {
      const int pos = tile0 + i * 64 + lkey + 32 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 1; j++) {
      const int key = lkey + 32 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq0)) {   // new-key slots: written below, never gathered
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  cp_wait_n(TPC);
  __syncthreads();
  const uint8_t* stgp = smem + S_STG;
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  if (tid < 32 * (tB + 1)) { const float invf_t = reinterpret_cast<const float*>(stgp + CJ06_F)[lane]; float sn, cs; sincosf((float)(seq0 + (tid >> 5)) * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
  SWDST(2);
  __syncthreads();
  SWDST(3);
  const float ksc = reinterpret_cast<const float*>(stgp + CJ06_S)[0], vsc = reinterpret_cast<const float*>(stgp + CJ06_S)[1];
  uint32_t graw2 = 0;
  if (warp < SLOTS) graw2 = *reinterpret_cast<const uint32_t*>(stgp + CJ06_G + warp * 128 + lane * 4);
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    kraw = *reinterpret_cast<const uint4*>(stgp + CJ06_K + tid * 16);
    vraw = *reinterpret_cast<const uint4*>(stgp + CJ06_V + tid * 16);
    if (nt == tA) nloc = *reinterpret_cast<const long long*>(stgp + CJ06_S + 8);
    if (nt == tB) nloc = *reinterpret_cast<const long long*>(stgp + CJ06_S + 16);
  }
  // ---- Q fragments: rows r (token tA) and r + 8 (token tB) of my head; last split: warps 0..3 take theirs from 4..7
  const bool qsh = last && warp < 4;
  uint32_t qa[4][4];
  if (!qsh && (last || warp < 4)) {   // kD QS: in splits 0..6 warps 4..7 leave at the loop start: skip their unused Q fragments
#pragma unroll
    for (int t = 0; t < 2; t++) {
      float x[16];
      {
        const uint4* src = reinterpret_cast<const uint4*>(stgp + (t ? CJ06_QB : CJ06_Q) + ((h * 8 + r) * 8 + 2 * c) * 16);
        const uint4 q0 = src[0], q1 = src[1];
        bf8(q0, x); bf8(q1, x + 8);
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
      for (int kq = 0; kq < 8; kq++) {
        const int e = (tA + t) * 32 + 8 * c + kq;
        const float cs = tab[2 * e], sn = tab[2 * e + 1];
        const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
        x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
      }
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        qa[ks][t] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
        qa[ks][2 + t] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      }
    }
    if (last && warp >= 4) {
      uint4* qd = reinterpret_cast<uint4*>(smem + S_STG + CJ06_QA + ((warp - 4) * 32 + lane) * 64);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) qd[ks] = make_uint4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
    }
  }
  // ---- new keys / values 0..tB (last split): rmsnorm + RoPE, fp8; tA's and tB's into the cache; 0..tA into the last tile,
  //      tB's (the extra column of row B) into the EX slot
  if (hasnew) {
    const unsigned hm = lane < 16 ? 0x0000ffffu : 0xffff0000u;
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(hm, ss, 1);
    ss += __shfl_xor_sync(hm, ss, 2);
    ss += __shfl_xor_sync(hm, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      const int e = nt * 32 + npart * 4 + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    uint2 nk, nv;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    if (nt == tA || nt == tB) {
      const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
      *reinterpret_cast<uint2*>(p.kc + off) = nk;
      *reinterpret_cast<uint2*>(p.vc + off) = nv;
    }
    if (nt <= tA) {
      const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1, slot = 63 - tA + nt;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(slot, ch) + sub) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(slot, ch) + sub) = nv;
    } else if (nt == tB) {   // EX: [K | V][head][64 dims] fp8
      *reinterpret_cast<uint2*>(smem + S_STG + CJ06_EX + nrow * 64 + npart * 8) = nk;
      *reinterpret_cast<uint2*>(smem + S_STG + CJ06_EX + 128 + nrow * 64 + npart * 8) = nv;
    }
  }
  SWDST(4);
  const float scale = p.sl2 * ksc;
  float acc[8][4], accl[4], mA = -1e30f, mB = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
  {
    const int i = 0;
    cp_wait_n(0);
    __syncthreads();
    cl_wait_acq();  // complete entry publication before non-owner warps leave

    if (warp >= 4) return; // all producers joined, only four compute warps remain
    if (i == 0) SWDST(5);
    if (i == 0 && qsh) {
      const uint4* qd = reinterpret_cast<const uint4*>(smem + S_STG + CJ06_QA + (warp * 32 + lane) * 64);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { const uint4 q = qd[ks]; qa[ks][0] = q.x; qa[ks][1] = q.y; qa[ks][2] = q.z; qa[ks][3] = q.w; }
    }
    if (i < ntiles) {
    const int tstart = tile0 + i * 64;
    float s[NTL][4];
#pragma unroll
    for (int q = 0; q < NTL; q++) s[q][0] = s[q][1] = s[q][2] = s[q][3] = 0.f;
#pragma unroll
    for (int q = 0; q < NTL; q++) {
      const uint8_t* K = smem + (i + (q >> 1)) * 8192;
      const int key = kw + (q & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[q], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    const bool interior = tstart >= loB && i + STEP - 1 < ntiles;
    float xA, xB;
    if (interior) {
      xA = -1e30f; xB = -1e30f;
#pragma unroll
      for (int q=0;q<NTL;q++) {
        xA = fmaxf(xA,fmaxf(s[q][0],s[q][1]));
        xB = fmaxf(xB,fmaxf(s[q][2],s[q][3]));
      }
    } else {
      xA = -1e30f; xB = -1e30f;
#pragma unroll
      for (int q = 0; q < NTL; q++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (q >> 1) * 64 + kw + (q & 1) * 8 + 2 * c + e;
          const float va = (pos >= start && pos < end) ? s[q][e] : -INFINITY;
          const float vb = (pos >= loB && pos < end) ? s[q][2 + e] : -INFINITY;
          s[q][e] = va; s[q][2 + e] = vb; xA = fmaxf(xA, va); xB = fmaxf(xB, vb);
        }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffff, xA, 1)); xB = fmaxf(xB, __shfl_xor_sync(0xffffffff, xB, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffff, xA, 2)); xB = fmaxf(xB, __shfl_xor_sync(0xffffffff, xB, 2));
    const float nA = fmaxf(mA, xA * scale), nB = fmaxf(mB, xB * scale);
    const float alA = ex2(mA - nA), alB = ex2(mB - nB);
    mA = nA; mB = nB;
#pragma unroll
    for (int q = 0; q < NTL; q++) {
      { const float2 e2 = ex2h2f(fmaf(s[q][0], scale, -nA), fmaf(s[q][1], scale, -nA)); s[q][0] = e2.x; s[q][1] = e2.y; }
      { const float2 e2 = ex2h2f(fmaf(s[q][2], scale, -nB), fmaf(s[q][3], scale, -nB)); s[q][2] = e2.x; s[q][3] = e2.y; }
    }
    accl[0] *= alA; accl[1] *= alA; accl[2] *= alB; accl[3] *= alB;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= alA; acc[nd][1] *= alA; acc[nd][2] *= alB; acc[nd][3] *= alB; }
    if (i == 0) SWDST(7);
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = pack2(s[2 * kst][2], s[2 * kst][3]);
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = pack2(s[2 * kst + 1][2], s[2 * kst + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
    }
  }
  // ---- the extra column of row B (tB's own new key, position kvl): newest split, warp h of each head (keys block 0)
  if (last && warp == 0) {
    const uint8_t* ex = smem + S_STG + CJ06_EX;
    float sx = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {   // qa[ks][1] / [3]: row r + 8, dims 16c + 4ks + {0,1} / {2,3} (the K fragment order)
      uint32_t k01, k23; cvt4(*reinterpret_cast<const uint32_t*>(ex + h * 64 + 16 * c + 4 * ks), k01, k23);
      const float2 qa01 = __half22float2(*reinterpret_cast<const __half2*>(&qa[ks][1]));
      const float2 qa23 = __half22float2(*reinterpret_cast<const __half2*>(&qa[ks][3]));
      const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&k01));
      const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&k23));
      sx = fmaf(qa01.x, ka.x, fmaf(qa01.y, ka.y, fmaf(qa23.x, kb.x, fmaf(qa23.y, kb.y, sx))));
    }
    sx += __shfl_xor_sync(0xffffffff, sx, 1);
    sx += __shfl_xor_sync(0xffffffff, sx, 2);
    const float nB = fmaxf(mB, sx * scale);
    const float alB = ex2(mB - nB), pB = __half2float(__float2half_rn(ex2(fmaf(sx, scale, -nB))));
    mB = nB;
    accl[2] = fmaf(accl[2], alB, pB); accl[3] = fmaf(accl[3], alB, pB);
    // acc[nd][e] is dim 8 (2c + e) + nd (the V fragment order; see the merge's position map)
#pragma unroll
    for (int nd = 0; nd < 8; nd++) {
      uint32_t w = (uint32_t)ex[128 + h * 64 + 16 * c + nd] | ((uint32_t)ex[128 + h * 64 + 16 * c + 8 + nd] << 8);
      uint32_t v01, vhi; cvt4(w, v01, vhi);
      const float2 vd = __half22float2(*reinterpret_cast<const __half2*>(&v01));
      acc[nd][2] = fmaf(acc[nd][2], alB, pB * vd.x); acc[nd][3] = fmaf(acc[nd][3], alB, pB * vd.y);
    }
  }
  asm volatile("bar.sync 5, 128;" ::: "memory"); // only four live compute warps
  // ---- cross-warp merge: [2 heads][4 key blocks][16 rows][72]; thread (row32, part8) sums 8 dims
  float* sm_o = reinterpret_cast<float*>(smem);
  float* sm_m = sm_o + 2 * 4 * 16 * 72;
  float* sm_l = sm_m + 2 * 4 * 16;
  {
    const int slot = warp;
    float* o = sm_o + (slot * 16 + r) * 72 + 2 * c;
#pragma unroll
    const float eA = ex2(mA), eB = ex2(mB);   // aC2 P: pre-scaled partials (|logit| < 68 log2 units: fp32-safe)
    for (int nd = 0; nd < 8; nd++) {
      *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0] * eA, acc[nd][1] * eA);
      *reinterpret_cast<float2*>(o + 8 * 72 + nd * 8) = make_float2(acc[nd][2] * eB, acc[nd][3] * eB);
    }
    if (c == 0) { sm_l[slot * 16 + r] = accl[0] * eA; sm_l[slot * 16 + 8 + r] = accl[2] * eB; }
  }
  asm volatile("bar.sync 5, 128;" ::: "memory");
  if (tid >= 128) return;  // all four warp partials are now published locally
  const int row32 = tid >> 3, part8 = tid & 7, rr = row32;

  const float mm = 0.f; (void)sm_m;
  float lsum = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) lsum += sm_l[w * 16 + rr];
  float o8[8];
#pragma unroll
  for (int q = 0; q < 8; q++) o8[q] = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const float* src = sm_o + (w * 16 + rr) * 72 + part8;   // dim 8 * part8 + q sits at position q * 8 + part8
#pragma unroll
    for (int q = 0; q < 8; q++) o8[q] += src[q * 8];
  }
  const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
#pragma unroll
  for (int q = 0; q < 8; q++) o8[q] *= inv;
  SWDST(14);
  {
    const int rank = rr & 7, slot = rr >> 3;                                  // owner CTA rr finishes rows (head 0, rr) and (head 1, rr)
    const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
    // aT a8: the partial rows travel as fp16 (normalized partial outputs, |o| <= max|v| * v_scale; lse stays fp32): half the
    // DSMEM bytes, which bound this tail
    const uint32_t ra = cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part8 * 8) * 2, rank);
    const uint32_t h0 = pack2(o8[0], o8[1]), h1 = pack2(o8[2], o8[3]), h2 = pack2(o8[4], o8[5]), h3 = pack2(o8[6], o8[7]);
    st_async4(ra, make_float4(__uint_as_float(h0), __uint_as_float(h1), __uint_as_float(h2), __uint_as_float(h3)), rmb);
    if (part8 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lsum, rmb);   // aC2 O: W = 2^lse
  }
  if (warp >= SLOTS) return;
  // aC2 G: the gate's sigmoid while the partials are in flight
    const float2 gfp_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const float sgx_ = __fdividef(1.f, 1.f + __expf(-gfp_.x)), sgy_ = __fdividef(1.f, 1.f + __expf(-gfp_.y));
  if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (64 * 2 + 4));
  mbar_wait0h(sb + S_FLAG + 8);
  SWDST(10);
  {
    const __half* recv = reinterpret_cast<const __half*>(smem + S_RECV);
    const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
    float l[NS]; float2 o[NS];
#pragma unroll
    for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane)); }
    // aC2 O: l[] = W = 2^lse of each partial: weighted sums, 4 independent chains
    float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s2 = 0; s2 < NS; s2++) { wq[s2 & 3] += l[s2]; xq[s2 & 3] = fmaf(l[s2], o[s2].x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l[s2], o[s2].y, yq[s2 & 3]); }
    const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
    float ax = (xq[0] + xq[1]) + (xq[2] + xq[3]), ay = (yq[0] + yq[1]) + (yq[2] + yq[3]);
    const float iw = __fdividef(1.f, ws);
    ax *= iw; ay *= iw;
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
    const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const long tk = warp == 0 ? tkA : tkB;
    const int hq = (hp * 2 + h) * 8 + sid;
    *reinterpret_cast<uint32_t*>(sp.out + (tk * p.HQ + hq) * 64 + 2 * lane) =
        bf16x2(ax * rq * sgx_, ay * rq * sgy_); (void)gf;
    SWDST(15);
  }
}
#define K6CLEAN 1
// ---------------- kF k6h (team miketung): c6 = verify 1 sliding (B = 1, L = 8, page 1, tp8): one 16-CTA cluster per (KV head,
// token half) ----
// CTA (split s of 16, token half f, KV head h): the 32 query rows of tokens 4f..4f+3 of head h (rr = 8 (token - 4f) + q head) over
// the 128 cached keys [P0 - 2048 + 128 s, P0 - 1920 + 128 s) (P0 = the block's first position): every K/V half row is gathered
// twice (cj06: 4x). S = Q K^T: SS FP8 E4M3 wgmma m64n128k32, real row rr in m-row 16 (rr >> 3) + (rr & 7) (each thread owns ONE
// real row: 32 softmax values, as cj06), m-rows 16w + 8 .. 15 zero. O += P V: RS fp16 wgmma m64n72k16 (P = 0 in the zero rows;
// warps 4-7 convert V to fp16 once, columns permuted so thread c holds dims 16c..16c+15; columns 64..71 = ones -> row sums). The
// block's 8 new keys (causal) are a 16-key mini tile of split 15, run while the gathers fly. Merge through DSMEM: owner rank
// (rr & 15) receives 16 fp16 partials + W = l 2^m for its 2 rows (4.2 KB/owner, 67 KB/cluster: half of an all-rows CTA's).
#define K6_K8 0          // [144 keys][64 B] e4m3 K, SW64 K-major (rows 128..135 = new keys of split 15, 136..143 zero)
#define K6_V8 9216       // [128 keys][64 B] e4m3 V as gathered, SW64
#define K6_V16 18432     // [144 keys][128 B] fp16 V, SW128 MN-major, permuted columns
#define K6_ONE 36864     // [144 keys][128 B] fp16 1.0 (the second 64-column atom of the PV B operand)
#define K6_Q8 55296      // [64 m-rows][64 B] e4m3 Q, SW64 K-major
#define K6_TAB 59392     // [8 tokens][32 pairs] (cos, sin)
#define K6_SQ 61440      // staging: Q bf16 [32 rows][128 B]
#define K6_SNK 69632     // staging: new K bf16 [8][128 B]
#define K6_SNV 70656     // staging: new V bf16 [8][128 B]
#define K6_SG 71680      // staging: gate rows of my 2 owned rows [2][128 B]
#define K6_SF 72192      // staging: inv_freq [32] f32
#define K6_SS 72320      // staging: k_scale, v_scale
#define K6_SL 72336      // staging: cache_loc [8] i64
#define K6_RECV 72448    // [16 src][2 slot][64] fp16 normalized partials
#define K6_RL 80640      // [16 src][2 slot] f32 W = l 2^m
#define K6_MB 80896      // transaction mbarrier
#define K6_SMEM 80960
__device__ __forceinline__ void k6_qk128(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void k6_qk16(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db), "r"(acc));
}

__device__ __forceinline__ void k6_sta4u(uint32_t ra, uint4 v, uint32_t rmb) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rmb) : "memory");
}
// kF DBG stamps (anatomy builds only): globaltimer into registers of thread 0 (consumer path) / 128 (producer path), flushed
// to k6dbg_g at that thread's end. DBG = false is the timed instance.
__device__ unsigned long long k6dbg_g[64 * 32];
#ifndef K6DEF
#define K6DEF 2
#endif
static int k6_mode = K6DEF;   // kF: mode = 2 VAR + DBG; default = the timed instance (VAR 1 = SX exps)
// kF SX: Schraudolph 2^x into fp16 bits (kD k4_sx2: low 16 bits of 1.5 2^23 + 1024 (x + 15) - 44, clamped at x = -15 -> +0); X2-class
__device__ __forceinline__ uint32_t k6_sx2(float a, float b, float s1k, float cc) {
  const float va = fmaxf(fmaf(a, s1k, cc), 12582912.f), vb = fmaxf(fmaf(b, s1k, cc), 12582912.f);
  return prmt(__float_as_uint(va), __float_as_uint(vb), 0x5410);
}

// zAP K6H: f16-accumulated QK^T (32 f16x2 registers; h[2 nb] = real row r, keys 8 nb + 2c, +1; h[2 nb + 1] = the zero rows)
__device__ __forceinline__ void k6_qk128h(uint32_t* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "l"(da), "l"(db), "r"(acc));
}
template <int N> __device__ __forceinline__ void k6_fenceu(uint32_t* d) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t k6_hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t v; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c)); return v; }
__device__ __forceinline__ uint32_t k6_hex2(uint32_t x) { uint32_t v; asm("ex2.approx.f16x2 %0, %1;" : "=r"(v) : "r"(x)); return v; }
// FP8 E4M3 P by the FSX centered Schraudolph code u = round(relu(8 x + 56 - 0.375)) of x + 8 (P at scale 2^8), then the exact
// e4m3 -> f16 conversion for the f16 PV wgmma: x (f16x2, log2 units) -> f16x2 of the two e4m3 values
__device__ __forceinline__ uint32_t k6_sx8h(uint32_t x) {
  uint32_t v; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(x), "r"(0x48004800u), "r"(0x52F452F4u));   // 8 x + 55.625 (x already carries the +8 of the 2^8 scale)
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));   // + 1024: the f16 grid is the integer grid (codes in bytes 0 / 2)
  uint32_t w; asm("prmt.b32 %0, %1, 0, 0x4420;" : "=r"(w) : "r"(v));
  uint32_t y; asm("{\n.reg .b16 t;\nmov.b32 {t, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(y) : "r"(w));
  return y;
}
#define K6T(A, I) do { if (DBG) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); A[I] = _t; } } while (0)
#define K6TR(A, I, D) do { if (DBG) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) : "r"(D)); A[I] = _t; } } while (0)
#define K6TF(A, I, D) do { if (DBG) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) : "f"(D)); A[I] = _t; } } while (0)
template <int N> __device__ __forceinline__ void k6_fence(float* d) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <bool DBG, int VAR>   // VAR bit 1: SX exps for odd k-steps (MUFU / FMA+ALU balance); DBG: anatomy stamps (not launched here)
__global__ void __launch_bounds__(256, 1) k6c6_kernel(P p, SP sp) {
  constexpr bool SX = (VAR & 1) != 0;
  unsigned long long ta[16], tb[8];
  extern __shared__ __align__(1024) uint8_t k6raw[];
  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(k6raw);
  const uint32_t sb = (raw_s + 1023u) & ~1023u;
  uint8_t* const sm = k6raw + (sb - raw_s);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  const int sid = blockIdx.x, f = blockIdx.y, kvh = blockIdx.z;
  const bool last = sid == 15;
  K6T(ta, 0);
  if (tid == 0) mbar_init1(sb + K6_MB);
  int kvl = ldv32(p.kvlen);                                          // the chain root, issued first
  if (tid < 5) {   // zAS K6PF: my keys' page-table lines toward L2 under the one-request guess kvl = row width (a hint only)
    const int pg = p.pt_stride - 8 - 2048 + 128 * sid + 32 * tid;
    if (pg >= 0 && pg < p.pt_stride) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + pg));
  }
  unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  // ---- cold loads that do not depend on the length: cp.async staging at entry
  {
    const int rr = tid >> 3, part = tid & 7;
    cp16f(sb + K6_SQ + rr * 128 + part * 16, p.qkv + (long)(4 * f + (rr >> 3)) * QS + (kvh * 8 + (rr & 7)) * 64 + part * 8);
  }
  if (tid >= 128 && tid < 144) {
    const int j = (tid - 128) >> 3, part = tid & 7, rr = sid + 16 * j;
    cp16f(sb + K6_SG + j * 128 + part * 16, p.qkv + (long)(4 * f + (rr >> 3)) * QS + (p.HQ + 2 * HKV) * 64 + (kvh * 8 + (rr & 7)) * 64 + part * 8);
  }
  if (tid >= 160 && tid < 168) cp16f(sb + K6_SF + (tid - 160) * 16, p.invf + (tid - 160) * 4);
  if (tid == 168) cpa4(sb + K6_SS, p.ks);
  if (tid == 169) cpa4(sb + K6_SS + 4, p.vs);
  if (last && tid >= 176 && tid < 240) {
    const int idx = tid - 176, tk = idx >> 3, part = idx & 7;
    const __nv_bfloat16* nb = p.qkv + (long)tk * QS;
    cp16f(sb + K6_SNK + tk * 128 + part * 16, nb + (p.HQ + kvh) * 64 + part * 8);
    cp16f(sb + K6_SNV + tk * 128 + part * 16, nb + (p.HQ + HKV + kvh) * 64 + part * 8);
  }
  if (last && f == 0 && tid >= 240 && tid < 248) cpa8(sb + K6_SL + (tid - 240) * 8, p.cloc + (tid - 240));
  asm volatile("cp.async.commit_group;" ::: "memory");
  cl_arrive_rel();
  { unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
  K6TR(ta, 1, kvl);
  // ---- this split's keys and their gathers: keys n0 = tid >> 2 and n0 + 64, 16-B chunk q of the head's 64-B half row
  const int Wn = p.window, P0 = kvl - 8;
  const int base = P0 - 2048 + 128 * sid;
  const int lo = max(0, P0 + 4 * f - Wn + 1);                        // the oldest key a token of this half sees
  {
    const int q = tid & 3, n0 = tid >> 2, pos0 = base + n0, pos1 = pos0 + 64;
    const bool ok0 = pos0 >= lo, ok1 = pos1 >= lo;
    const int pid0 = ok0 ? __ldg(p.pt + pos0) : 0, pid1 = ok1 ? __ldg(p.pt + pos1) : 0;
    const uint8_t* kb = p.kc + kvh * 64 + q * 16;
    const uint8_t* vb = p.vc + kvh * 64 + q * 16;
    const uint32_t d0 = n0 * 64 + ((q ^ ((n0 >> 1) & 3)) << 4), d1 = d0 + 64 * 64;
    const size_t r0 = (size_t)(unsigned)pid0 * (unsigned)ROWB, r1 = (size_t)(unsigned)pid1 * (unsigned)ROWB;
    if (base >= lo) {
      cp16f(sb + K6_K8 + d0, kb + r0); cp16f(sb + K6_V8 + d0, vb + r0);
      cp16f(sb + K6_K8 + d1, kb + r1); cp16f(sb + K6_V8 + d1, vb + r1);
    } else {   // keys no token of this half sees: zero-filled (V must stay finite: P = 0 there)
      cp16(sb + K6_K8 + d0, kb + r0, ok0 ? 16 : 0); cp16(sb + K6_V8 + d0, vb + r0, ok0 ? 16 : 0);
      cp16(sb + K6_K8 + d1, kb + r1, ok1 ? 16 : 0); cp16(sb + K6_V8 + d1, vb + r1, ok1 ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  K6T(ta, 2);
  // ---- while the gathers fly: ones block, zero Q m-rows, mini-tile padding, staging -> RoPE table -> Q (e4m3) and the new K/V
  for (int i = tid; i < 144 * 8; i += 256) *reinterpret_cast<uint4*>(sm + K6_ONE + i * 16) = make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
  if (tid < 64) *reinterpret_cast<uint4*>(sm + K6_V16 + (tid >> 5) * 4608 + 4096 + (tid & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);   // zAP K6F8
  if (tid < 128) *reinterpret_cast<uint4*>(sm + K6_Q8 + (16 * (tid >> 5) + 8 + ((tid >> 2) & 7)) * 64 + (tid & 3) * 16) = make_uint4(0, 0, 0, 0);
  else if (last && tid < 224) {
    const int t = tid - 128;
    if (t < 32) *reinterpret_cast<uint4*>(sm + K6_K8 + 136 * 64 + t * 16) = make_uint4(0, 0, 0, 0);
    else *reinterpret_cast<uint4*>(sm + K6_V16 + 136 * 128 + (t - 32) * 16) = make_uint4(0, 0, 0, 0);
  }
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncthreads();
  K6T(ta, 3);
  {
    const float fr = reinterpret_cast<const float*>(sm + K6_SF)[lane];
    float sn, cs; sincosf((float)(P0 + warp) * fr, &sn, &cs);
    reinterpret_cast<float2*>(sm + K6_TAB)[tid] = make_float2(cs, sn);
  }
  __syncthreads();
  K6T(ta, 4);
  const float ksc = reinterpret_cast<const float*>(sm + K6_SS)[0], vsc = reinterpret_cast<const float*>(sm + K6_SS)[1];
  {   // Q row rr = tid >> 3 (token 4f + (rr >> 3), q head rr & 7), dims 8 part .. 8 part + 7: rmsnorm, RoPE, e4m3 -> m-row M
    const int rr = tid >> 3, part = tid & 7, tk = 4 * f + (rr >> 3), M = 16 * (rr >> 3) + (rr & 7);
    float x[8];
    bf8(*reinterpret_cast<const uint4*>(sm + K6_SQ + rr * 128 + part * 16), x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2* tb2 = reinterpret_cast<const float2*>(sm + K6_TAB) + tk * 32 + part * 4;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const float2 t = tb2[u];
      const float a = x[2 * u] * rinv, bb = x[2 * u + 1] * rinv;
      x[2 * u] = a * t.x - bb * t.y; x[2 * u + 1] = a * t.y + bb * t.x;
    }
    *reinterpret_cast<uint2*>(sm + K6_Q8 + M * 64 + (((part >> 1) ^ ((M >> 1) & 3)) << 4) + (part & 1) * 8) =
        make_uint2(fp8x4(x[0], x[1], x[2], x[3]), fp8x4(x[4], x[5], x[6], x[7]));
  }
  if (last && tid >= 128) {   // the block's new keys (warps 4-5) / values (warps 6-7) of this head: mini-tile rows (+ cache rows: half 0)
    const int t2 = tid & 63, tk = t2 >> 3, part = t2 & 7, row = 128 + tk;
    const bool isv = tid >= 192;
    float x[8];
    bf8(*reinterpret_cast<const uint4*>(sm + (isv ? K6_SNV : K6_SNK) + tk * 128 + part * 16), x);
    if (!isv) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const float2* tb2 = reinterpret_cast<const float2*>(sm + K6_TAB) + tk * 32 + part * 4;
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float2 t = tb2[u];
        const float a = x[2 * u] * rinv, bb = x[2 * u + 1] * rinv;
        x[2 * u] = a * t.x - bb * t.y; x[2 * u + 1] = a * t.y + bb * t.x;
      }
      const float ik = 1.f / ksc;
      uint2 nk;
      nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
      if (f == 0) {
        const long long loc = reinterpret_cast<const long long*>(sm + K6_SL)[tk];
        *reinterpret_cast<uint2*>(p.kc + (long)loc * ROWB + kvh * 64 + 8 * part) = nk;
      }
      *reinterpret_cast<uint2*>(sm + K6_K8 + row * 64 + (((part >> 1) ^ ((row >> 1) & 3)) << 4) + (part & 1) * 8) = nk;
    } else {
      const float iv = 1.f / vsc;
      uint2 nv;
      nv.x = fp8x4(x[0] * iv, x[1] * iv, x[2] * iv, x[3] * iv); nv.y = fp8x4(x[4] * iv, x[5] * iv, x[6] * iv, x[7] * iv);
      if (f == 0) {
        const long long loc = reinterpret_cast<const long long*>(sm + K6_SL)[tk];
        *reinterpret_cast<uint2*>(p.vc + (long)loc * ROWB + kvh * 64 + 8 * part) = nv;
      }
      uint32_t h[4];
      cvt4(nv.x, h[0], h[1]); cvt4(nv.y, h[2], h[3]);
#pragma unroll
      for (int u = 0; u < 4; u++)   // dims 8 part + 2u, +1 -> column pair 8 jj + 2 (part >> 1), jj = 4 (part & 1) + u
        *reinterpret_cast<uint32_t*>(sm + K6_V16 + row * 128 + (((4 * (part & 1) + u) ^ (row & 7)) << 4) + 4 * (part >> 1)) = h[u];
    }
  }
  fence_async();
  __syncthreads();
  K6T(ta, 5); K6T(tb, 5);
  const uint32_t q8s = sb + K6_Q8;
  const uint64_t dq0 = mkdesc64(q8s), dq1 = mkdesc64(q8s + 32);
  const float scale = p.sl2 * p.qsf * ksc;
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
  float m0 = -1e30f;
  const int tkr = 4 * f + warp;   // consumer thread's real row: m-row 16 warp + r = token tkr, q head r
  if (warp < 4 && last) {   // mini tile: the 8 new keys (causal), 8 zero pads
    float s8[8];
#pragma unroll
    for (int i = 0; i < 8; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s8[i]));
    wg_fence();
    k6_qk16(s8, dq0, mkdesc64(sb + K6_K8 + 128 * 64), 0);
    k6_qk16(s8, dq1, mkdesc64(sb + K6_K8 + 128 * 64 + 32), 1);
    wg_commit();
    wg_wait0();
    k6_fence<8>(s8);
#pragma unroll
    for (int nb = 0; nb < 2; nb++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int j = 8 * nb + 2 * c + e;
        s8[4 * nb + e] = j <= tkr ? s8[4 * nb + e] : -INFINITY;
      }
    float x0 = fmaxf(fmaxf(s8[0], s8[1]), fmaxf(s8[4], s8[5]));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
    m0 = x0 * scale;   // new key 0 is visible to every token: finite
    uint32_t pa[4];
    pa[0] = ex2h2(fmaf(s8[0], scale, 8.f - m0), fmaf(s8[1], scale, 8.f - m0));   // zAP K6H: P at 2^8
    asm volatile("mov.b32 %0, 0;" : "=r"(pa[1]));
    pa[2] = ex2h2(fmaf(s8[4], scale, 8.f - m0), fmaf(s8[5], scale, 8.f - m0));
    asm volatile("mov.b32 %0, 0;" : "=r"(pa[3]));
    wg_fence();
    wg_pv72(o, pa, mkdesc_mn2(sb + K6_V16 + 128 * 128, K6_ONE - K6_V16), 1);
    wg_commit();
  }
  K6T(ta, 6);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  fence_async();
  __syncthreads();
  K6T(ta, 7); K6T(tb, 0);
  if (warp < 4) {
    uint32_t h[32];
#pragma unroll
    for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=r"(h[i]));
    wg_fence();
    k6_qk128h(h, dq0, mkdesc64(sb + K6_K8), 0);
    k6_qk128h(h, dq1, mkdesc64(sb + K6_K8 + 32), 1);
    wg_commit();
    wg_wait0();   // (and split 15's mini-tile PV)
    k6_fenceu<32>(h);
    k6_fence<36>(o);
    K6TR(ta, 8, h[0]);
    if (!(base >= max(0, P0 + 4 * f + 4 - Wn))) {   // split edges: token t sees keys >= P0 + t - W + 1 (and >= 0)
      const int lo0 = max(0, P0 + tkr - Wn + 1);
#pragma unroll
      for (int nb = 0; nb < 16; nb++) {
        const int pos = base + 8 * nb + 2 * c;
        const uint32_t keep = (pos >= lo0 ? 0x0000FFFFu : 0u) | (pos + 1 >= lo0 ? 0xFFFF0000u : 0u);
        h[2 * nb] = (h[2 * nb] & keep) | (0xFC00FC00u & ~keep);   // f16 -inf
      }
    }
    float x0;
    {
      uint32_t a0[8];
#pragma unroll
      for (int i = 0; i < 8; i++) a0[i] = xfa_hmax2(h[4 * i], h[4 * i + 2]);
#pragma unroll
      for (int k = 4; k > 0; k >>= 1)
#pragma unroll
        for (int i = 0; i < k; i++) a0[i] = xfa_hmax2(a0[i], a0[i + k]);
      x0 = xfa_hmaxlh(a0[0]);
    }
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
    // zAP K6F8 offset: code u = round(relu(8 (s scale - n0 + 8) + 55.625)) (FSX centered Schraudolph, FP8 E4M3 P at scale 2^8)
    // by one f16x2 FMA; its offset C8 = 119.625 - 8 n0 is rounded once and n0 is taken back from it (exact f32 bookkeeping for
    // alpha / W); -7000 keeps a fully masked row finite in f16 (P = 0 there)
    const float n0r = fmaxf(fmaxf(m0, x0 * scale), -7000.f);
    const __half c8 = __float2half_rn(119.625f - 8.f * n0r);
    const float n0 = (119.625f - __half2float(c8)) * 0.125f;
    const float al0 = ex2(m0 - n0);
    m0 = n0;
#pragma unroll
    for (int i = 0; i < 36; i++) o[i] *= al0;   // all 36 (zero rows too): a partial rescale makes ptxas serialize the PV wgmmas (C7511)
    uint32_t pa[4][4];
    {
      const uint32_t a8 = xfa_h2(8.f * scale), c82 = (uint32_t)__half_as_ushort(c8) * 0x10001u;
#pragma unroll
      for (int kst = 0; kst < 4; kst++) {   // A registers: keys 2c, 2c+1, 8+2c, 9+2c of each 16-key chunk (V^T keys in the same order)
        uint32_t v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(v[u]) : "r"(h[8 * kst + 2 * u]), "r"(a8), "r"(c82));
          asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v[u]) : "r"(0x64006400u));   // + 1024: the f16 grid is the integer grid (codes in bytes 0 / 2)
        }
        pa[kst][0] = prmt(v[0], v[1], 0x6420u);
        pa[kst][2] = prmt(v[2], v[3], 0x6420u);
        asm volatile("mov.b32 %0, 0;" : "=r"(pa[kst][1]));   // zero rows: distinct opaque zero registers (C7511)
        asm volatile("mov.b32 %0, 0;" : "=r"(pa[kst][3]));
      }
    }
    K6TR(ta, 9, pa[3][2]);
    asm volatile("bar.sync 1, 256;" ::: "memory");   // warps 4-7 converted V to fp16
    K6T(ta, 10);
    wg_fence();
    const uint64_t dv0 = mkdesc64(sb + K6_V16), dv1 = mkdesc64(sb + K6_V16 + 4608);   // zAP K6F8: FP8 V^T (2 x 64 keys)
#pragma unroll
    for (int kst = 0; kst < 4; kst++) wg_pv72f8(o, pa[kst], (kst >> 1 ? dv1 : dv0) + (uint64_t)(2 * (kst & 1)), 1);
    wg_commit();
    wg_wait0();
    k6_fence<36>(o);
    K6TF(ta, 11, o[0]);
    // ---- normalized fp16 partial row rr = 8 warp + r (thread c: dims 16c .. 16c + 15) + W = l 2^m to owner rr & 15, slot rr >> 4
    const float l0 = o[32];
    const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f;
    const float W0 = l0 * ex2(m0 - 8.f);   // zAP K6H: l carries the 2^8 P scale
    const uint4 a0 = make_uint4(pack2(o[0] * i0, o[1] * i0), pack2(o[4] * i0, o[5] * i0), pack2(o[8] * i0, o[9] * i0), pack2(o[12] * i0, o[13] * i0));
    const uint4 a1 = make_uint4(pack2(o[16] * i0, o[17] * i0), pack2(o[20] * i0, o[21] * i0), pack2(o[24] * i0, o[25] * i0), pack2(o[28] * i0, o[29] * i0));
    cl_wait_acq();
    const int rr = 8 * warp + r, own = rr & 15, slot = rr >> 4;
    const uint32_t mb = cl_map(sb + K6_MB, own);
      const uint32_t off = sb + K6_RECV + ((sid * 2 + slot) * 64 + 16 * c) * 2;
      k6_sta4u(cl_map(off, own), a0, mb); k6_sta4u(cl_map(off + 16, own), a1, mb);
    if (c == 0) st_async1(cl_map(sb + K6_RL + (sid * 2 + slot) * 4, own), W0, mb);
    K6T(ta, 12);
    if (DBG && tid == 0) {
      unsigned long long* g = k6dbg_g + ((blockIdx.z * 2 + f) * 16 + sid) * 32;
#pragma unroll
      for (int i = 0; i < 13; i++) g[i] = ta[i];
    }
    return;
  }
  {   // zAP K6F8, warps 4-7: V (e4m3, keys 32 w4 .. 32 w4 + 31) -> FP8 V^T (2 buffers of 72 rows x 64 keys, SW64; rows 64..71
      // e4m3 ones -> row sums; keys in P's A-register order), the ldmatrix.trans / prmt / stmatrix transpose of the cf kernel
    const int w4 = warp - 4, T = lane, ri = T & 7, mi = T >> 3;
    const uint32_t sA = T < 16 ? 0x6420u : 0x7531u, sB = T < 16 ? 0x7531u : 0x6420u;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const int kb = 2 * w4 + (it >> 1), dh = it & 1;   // 16-key block kb (0..7), dim half dh
      const int kk = 16 * kb + 8 * (mi & 1) + ri, q = 2 * dh + (mi >> 1);
      uint32_t r0, r1, r2, r3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                   : "r"(sb + K6_V8 + kk * 64 + ((q ^ ((kk >> 1) & 3)) << 4)) : "memory");
      const uint32_t w0 = prmt(r0, r1, sA), w1 = prmt(r0, r1, sB), w2 = prmt(r2, r3, sA), w3 = prmt(r2, r3, sB);
      const int d = 16 * (2 * dh + (mi >> 1)) + 2 * ri + ((mi & 1) ? (ri < 4) : (ri >= 4)), qd = kb & 3;
      // V^T row = the PV accumulator column of dim d: column 8 t + 2 c + e holds dim 16 c + 2 t + e (thread c owns dims 16c..16c+15,
      // the order the partial send below expects; the fp16 V16 path permuted its columns the same way)
      const int vr = 8 * ((d >> 1) & 7) + 2 * (d >> 4) + (d & 1);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(sb + K6_V16 + (kb >> 2) * 4608 + (vr >> 3) * 512 + (vr & 7) * 64 + ((qd ^ ((vr >> 1) & 3)) << 4)),
                      "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
    }
    fence_async();
    K6T(tb, 1);
    asm volatile("bar.arrive 1, 256;" ::: "memory");
  }
  // ---- warps 4-5: owner finish of row rr = sid + 16 j (j = warp - 4): 16 partials, rmsnorm, sigmoid(gate); warps 6-7 leave
  const int j = warp - 4, rr = sid + 16 * (j & 1);
  const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm + K6_SG + (j & 1) * 128 + lane * 4));
  const float sgx = __fdividef(1.f, 1.f + __expf(-gf.x)), sgy = __fdividef(1.f, 1.f + __expf(-gf.y));
  cl_wait_acq();
  K6T(tb, 2);
  if (j >= 2) return;
  if (tid == 128) mbar_expect(sb + K6_MB, 16 * 2 * (128 + 4));
  mbar_wait0h(sb + K6_MB);
  K6T(tb, 3);
  {
    const __half* recv = reinterpret_cast<const __half*>(sm + K6_RECV);
    const float* rl = reinterpret_cast<const float*>(sm + K6_RL);
    float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s2 = 0; s2 < 16; s2++) {
      const float l = rl[s2 * 2 + j];
      const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * 2 + j) * 64 + 2 * lane));
      wq[s2 & 3] += l; xq[s2 & 3] = fmaf(l, ov.x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l, ov.y, yq[s2 & 3]);
    }
    const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
    const float iw = __fdividef(vsc, ws);
    const float ax = ((xq[0] + xq[1]) + (xq[2] + xq[3])) * iw, ay = ((yq[0] + yq[1]) + (yq[2] + yq[3])) * iw;
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
    const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    *reinterpret_cast<uint32_t*>(sp.out + ((long)(4 * f + (rr >> 3)) * p.HQ + kvh * 8 + (rr & 7)) * 64 + 2 * lane) = bf16x2(ax * rq * sgx, ay * rq * sgy);
  }
  K6T(tb, 4);
  if (DBG && tid == 128) {
    unsigned long long* g = k6dbg_g + ((blockIdx.z * 2 + f) * 16 + sid) * 32 + 16;
    g[5] = tb[5];
#pragma unroll
    for (int i = 0; i < 5; i++) g[i] = tb[i];
  }
}
template <bool DBG, int VAR> static void k6c6_launch_t(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(k6c6_kernel<DBG, VAR>, cudaFuncAttributeMaxDynamicSharedMemorySize, K6_SMEM + 1024);
    cudaFuncSetAttribute(k6c6_kernel<DBG, VAR>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    set = true;
  }
  cudaLaunchConfig_t lc = lc0;
  lc.gridDim = dim3(16, 2, p.HKV);
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = K6_SMEM + 1024;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 16; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, k6c6_kernel<DBG, VAR>, p, sp);
}
#if K6CLEAN
static void k6c6_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) { k6c6_launch_t<false, 1>(lc0, p, sp); }
#else
static void k6c6_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  switch (k6_mode) {
    case 0: k6c6_launch_t<false, 0>(lc0, p, sp); break;  case 1: k6c6_launch_t<true, 0>(lc0, p, sp); break;
    case 3: k6c6_launch_t<true, 1>(lc0, p, sp); break;
    case 6: k6c6_launch_t<false, 3>(lc0, p, sp); break;  case 7: k6c6_launch_t<true, 3>(lc0, p, sp); break;
    default: k6c6_launch_t<false, 1>(lc0, p, sp); break;
  }
}
#endif
void k6_set(int m) { k6_mode = m; }
void k6_read(long dst) { cudaMemcpyFromSymbol((void*)dst, k6dbg_g, sizeof(k6dbg_g), 0, cudaMemcpyDeviceToDevice); }

template <bool PG1> static void cj06_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(cj06_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, CJ06_SMEM);
    cudaFuncSetAttribute(cj06_kernel<PG1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    set = true;
  }
  cudaLaunchConfig_t lc = lc0;
  lc.gridDim = dim3(8, lc0.gridDim.y * (p.L / 2), p.HKV);
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = CJ06_SMEM;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 8; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, cj06_kernel<PG1>, p, sp);
}

// Round 10 private c2, modified by team miketung.
template <int NS, int MERGE>   // <16, 1>: one 16-CTA cluster per group (DSMEM merge); <NS, 2>: workspace red merge + ticket
__global__ void __launch_bounds__(256, 2) ci06d_kernel(P p, SP sp) {
  constexpr bool PG1 = true, PAIR = true;
  constexpr int TPC = SWD_TPC(NS), LNS = NS == 16 ? 4 : (NS == 8 ? 3 : 2), SLOTS = 16 / NS;  // rows finished per CTA (MERGE 1)
  constexpr int S_V = SWD_S_V(NS), S_TAB = SWD_S_TAB(NS), S_RECV = SWD_S_RECV(NS), S_RLSE = SWD_S_RLSE(NS), S_FLAG = SWD_S_FLAG(NS);
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  int kvl = ldv32(p.kvlen + b);                                      // the chain root: issued first
  unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));   // (ptxas keeps memory ops on their side of clock reads)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;                     // this warp: KV head h, keys kw .. kw + 15 of each tile
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qb = p.qkv + (long)b * QS;
  const int row16 = (warp & 1) * 8 + (warp >> 1) * 2 + (lane >> 4), part4 = lane & 15;                      // 16 rows (2 heads x 8 q-heads) x 16 x 4 dims
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const bool last = sid == NS - 1;
  const int nrow = lane >> 3, npart = lane & 7;   // aI WPP: warp 6 lanes 0..15 (pair 3 owns key 63)                        // new key / value: threads 0..15 = 2 heads x 8 parts
  // ---- aT: every cold load that does not depend on the length: cp.async into the staging area, issued at entry
  const uint32_t stg = sb + SWD_S_STG(NS);
  const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
  if (tid < 128) cp16f(stg + STG_Q + tid * 16, qb + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);   // rows (hp*2+h)*8+r
  if (MERGE == 2 && tid >= 128) { const int t = tid - 128; cp16f(stg + STG_G + t * 16, gb + (hp * 16 + (t >> 3)) * 64 + (t & 7) * 8); }
  if (MERGE == 1 && tid >= 128 && tid < 128 + 8 * SLOTS) {
    const int t = tid - 128, row = sid + NS * (t >> 3);
    cp16f(stg + STG_G + t * 16, gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + (t & 7) * 8);
  }
  if (tid < 8) cp16f(stg + STG_F + tid * 16, p.invf + tid * 4);
  if (tid == 8) cpa4(stg + STG_S, p.ks);
  if (tid == 9) cpa4(stg + STG_S + 4, p.vs);
  if (last && tid == 10) cpa8(stg + STG_S + 8, p.cloc + b);
  if (last && warp == 6 && lane < 16) {
    cp16f(stg + STG_K + lane * 16, qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    cp16f(stg + STG_V + lane * 16, qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (MERGE == 1 && gridDim.y <= 2 && p.pt_stride <= NS * 256 * 32) {   // aC2 PF: my request's page-table row toward L2
    const int ln = sid * 256 + tid;
    if (ln * 32 < p.pt_stride) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + (long)b * p.pt_stride + ln * 32));
  }
  // ptxas would schedule the length's consumers first (critical-path priority) and issue the copies after it lands: a clock
  // read after the copies, folded into the length (min with a value >= 2^30: unchanged), pins the order
  { unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
  // ---- the window and this split's tiles (NS is a power of two: shifts only)
  const int seq = kvl - 1;
  const int lo = max(seq - p.window + 1, 0);
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;      // <= TPC
  const int tile0 = end - ntiles * 64, ldend = min(end, seq);
  SWDST(1);
  // ---- page-table entries of my keys (key lkey + 32 j of each tile; this thread gathers chunk lch of them)
  const int lkey = kw + (((warp & 1) * 32 + lane) >> 3), lch = lane & 7;   // aI WPP: pair-private gather
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 8 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");                                   // the page-table loads go out first
  // ---- row gathers: every tile at once, one commit group per tile (plain form on whole tiles, zero-fill at the edges
  //      and on the tiles past ntiles, whose zeros a tile pair may read)
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 8 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq)) {   // new-key slot: written below, never gathered (racecheck)
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  if (MERGE == 1) { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + SWD_S_MB(NS)); cl_arrive_rel(); }
  // ---- aT: the staging group landed (the TPC tile groups may still be in flight); RoPE table for the new position
  if (TPC >= 8) asm volatile("cp.async.wait_group 8;" ::: "memory"); else cp_wait_n(TPC);
  __syncwarp();
  const uint8_t* stgp = smem + SWD_S_STG(NS);
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  if (tid < 32) { const float invf_t = reinterpret_cast<const float*>(stgp + STG_F)[lane]; float sn, cs; zap_sincos((float)seq * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
  SWDST(2);
  __syncthreads();                                                    // the RoPE table and the staged loads
  if (MERGE == 1) cl_wait_acq();  // publish all receiver barriers before independent head progress
  SWDST(3);
  const float ksc = reinterpret_cast<const float*>(stgp + STG_S)[0], vsc = reinterpret_cast<const float*>(stgp + STG_S)[1];
  uint4 qraw[2];
  {
    const uint4* src = reinterpret_cast<const uint4*>(stgp + STG_Q + ((h * 8 + r) * 8 + 2 * c) * 16);
    qraw[0] = src[0]; qraw[1] = src[1];
  }
  uint2 graw = make_uint2(0, 0);
  uint32_t graw2 = 0;
  if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(stgp + STG_G + (row16 * 64 + part4 * 4) * 2);
  if (MERGE == 1 && warp < SLOTS) graw2 = *reinterpret_cast<const uint32_t*>(stgp + STG_G + warp * 128 + lane * 4);
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (last && warp == 6 && lane < 16) {
    kraw = *reinterpret_cast<const uint4*>(stgp + STG_K + lane * 16);
    vraw = *reinterpret_cast<const uint4*>(stgp + STG_V + lane * 16);
    nloc = *reinterpret_cast<const long long*>(stgp + STG_S + 8);
  }
  // ---- Q fragments of my head: rmsnorm * qsf, RoPE, bf16 (rows 8..15 of the m-tile are unused: zero)
  // aT: in the last split, warps < QSKIP compute the new K/V instead and take these from warp + QSRC (same KV head)
  constexpr int QSKIP = 0, QSRC = 2;   // aI WPP: off
  const bool qsh = last && warp < QSKIP;
  uint32_t qa[4][4];
  if (!qsh) {
  {
    float x[16];
    bf8(qraw[0], x); bf8(qraw[1], x + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
    for (int kq = 0; kq < 8; kq++) {
      const int e = 8 * c + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
      qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
    if (last && warp >= QSRC && warp < QSRC + QSKIP) {
      uint4* qd = reinterpret_cast<uint4*>(smem + SWD_S_STG(NS) + STG_QA + ((warp - QSRC) * 32 + lane) * 32);
      qd[0] = make_uint4(qa[0][0], qa[0][2], qa[1][0], qa[1][2]); qd[1] = make_uint4(qa[2][0], qa[2][2], qa[3][0], qa[3][2]);
    }
  }
  // ---- the new key / value (last split): rmsnorm + RoPE, fp8, into the cache now and into the last tile below
  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (last && warp == 6 && lane < 16) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      const int e = npart * 4 + kq;
      const float cs = tab[2 * e], sn = tab[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
    *reinterpret_cast<uint2*>(p.kc + off) = nk;
    *reinterpret_cast<uint2*>(p.vc + off) = nv;
    if (ntiles > 0) {   // aT: the new key's slot (63 of the last tile, never gathered) now; visible at the loop's first barrier
      const int ch = nrow * 4 + (npart >> 1), sb8 = (npart & 1) * 8, it = ntiles - 1;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sb8) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sb8) = nv;
    }
  }
  SWDST(4);
  // ---- this warp's 16 keys of every tile, head h
  const float scale = p.sl2 * ksc;
  // aI SAB: O^T[dim 8r + 2mt + {0,1}][heads 2c, 2c + 1]; row sums / maxima of heads 2c, 2c + 1
  float ot[4][4], lt[2] = {0.f, 0.f}, mh[2] = {-1e30f, -1e30f};
  uint32_t lt2 = 0u;   // zAP SWH: f16x2 row sums (heads 2c, 2c + 1)
  uint32_t oth[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};   // zAP SWH: f16x2 O^T accumulators
#pragma unroll
  for (int i = 0; i < 4; i++) { ot[i][0] = ot[i][1] = ot[i][2] = ot[i][3] = 0.f; }
  constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;              // tiles per step, n-tiles per step
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    cp_wait_n(TPC - STEP - i);                                        // tiles i .. i + STEP - 1 landed (this thread's part)
    asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");   // aI WPP: pair barrier
    if (i == 0) SWDST(5);
    if (i == 0 && qsh) {
      const uint4* qd = reinterpret_cast<const uint4*>(smem + SWD_S_STG(NS) + STG_QA + (warp * 32 + lane) * 32);
      const uint4 q0 = qd[0], q1 = qd[1];
      qa[0][0] = q0.x; qa[0][2] = q0.y; qa[1][0] = q0.z; qa[1][2] = q0.w; qa[2][0] = q1.x; qa[2][2] = q1.y; qa[3][0] = q1.z; qa[3][2] = q1.w;
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { qa[ks][1] = 0u; qa[ks][3] = 0u; }
    }
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    uint32_t st[STEP][2];                                             // zAP SWH: f16x2 S^T[key kw + r | kw + r + 8][heads 2c, 2c + 1]
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      st[kt][0] = st[kt][1] = 0u;
      const uint8_t* K = smem + (i + kt) * 8192;
      const uint4 ka = *reinterpret_cast<const uint4*>(K + koff(kw + r, h * 4 + c));
      const uint4 kb = *reinterpret_cast<const uint4*>(K + koff(kw + r + 8, h * 4 + c));
      const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t aq[4]; cvt4(wa[ks], aq[0], aq[2]); cvt4(wb[ks], aq[1], aq[3]); mma16816h(st[kt], aq, qa[ks][0], qa[ks][2]); }
    }
    if (i == 0) SWDST(6);
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    uint32_t mx2 = 0xFC00FC00u;                                       // zAP SWH: f16x2 row max of heads (2c, 2c + 1)
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      if (!interior) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + kt * 64 + kw + r + (e << 3);
          if (!(pos >= start && pos < end)) st[kt][e] = 0xFC00FC00u;   // f16 -inf (both heads)
        }
      }
      mx2 = swh_max2(mx2, swh_max2(st[kt][0], st[kt][1]));
    }
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) mx2 = swh_max2(mx2, __shfl_xor_sync(0xffffffff, mx2, x));
    // offsets rounded once to f16 and taken back (exact f32 bookkeeping); -30000 keeps a fully masked head finite (P = 0)
    const uint32_t nn2 = swh_pk(-fmaxf(fmaxf(mh[0], swh_lo(mx2) * scale), -30000.f), -fmaxf(fmaxf(mh[1], swh_hi(mx2) * scale), -30000.f));
    const float n0 = -swh_lo(nn2), n1 = -swh_hi(nn2);
    const float al0 = ex2(mh[0] - n0), al1 = ex2(mh[1] - n1);
    mh[0] = n0; mh[1] = n1;
    const uint32_t al2 = swh_pk(al0, al1), sc2 = swh_pk(scale, scale);
    lt2 = swh_mul2(lt2, al2);
    uint32_t pb[STEP][2];
#pragma unroll
    for (int kt = 0; kt < STEP; kt++) {
      const uint32_t q01 = swh_ex2(swh_fma2(st[kt][0], sc2, nn2)), q23 = swh_ex2(swh_fma2(st[kt][1], sc2, nn2));
      lt2 = swh_add2(lt2, swh_add2(q01, q23));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][0]) : "r"(q01));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][1]) : "r"(q23));
    }
#pragma unroll
    for (int mt = 0; mt < 4; mt++) { oth[mt][0] = swh_mul2(oth[mt][0], al2); oth[mt][1] = swh_mul2(oth[mt][1], al2); }
    if (i == 0) SWDST(7);
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) { const uint32_t aq[4] = {bA[2 * mt], bA[2 * mt + 1], bB[2 * mt], bB[2 * mt + 1]}; mma16816h(oth[mt], aq, pb[kst][0], pb[kst][1]); }
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
  }
#pragma unroll
  for (int mt = 0; mt < 4; mt++) { ot[mt][0] = swh_lo(oth[mt][0]); ot[mt][1] = swh_hi(oth[mt][0]); ot[mt][2] = swh_lo(oth[mt][1]); ot[mt][3] = swh_hi(oth[mt][1]); }
  lt[0] = swh_lo(lt2); lt[1] = swh_hi(lt2);   // zAP SWH: f16x2 row sums -> f32 for the merge
  asm volatile("cp.async.wait_group 0;" ::: "memory");             // sx B1' (#8081 item 3): the `i >= ntiles` break can skip the last wait: drain before the merge scratch / exit
  asm volatile("griddepcontrol.launch_dependents;");
  // Packed local partials: FP16 normalized O, FP32 exponent weights.
  // A pre-scaled FP16 O would overflow for legal large logits. Instead
  // move exp2(m) from the producer's elementwise multiply to consumer FMA.
  uint32_t* sm_o = reinterpret_cast<uint32_t*>(smem + SWD_SMEM(NS)); // [8 slots][8 heads][36 words]
  float* sm_m = reinterpret_cast<float*>(sm_o + 8 * 8 * 36);
  float* sm_l = sm_m + 64;
  {
    const int slot = h * 4 + (warp >> 1);
    float l0 = lt[0], l1 = lt[1];
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) { l0 += __shfl_xor_sync(0xffffffff, l0, x); l1 += __shfl_xor_sync(0xffffffff, l1, x); }
    const float e0 = ex2(mh[0]), e1 = ex2(mh[1]);
    uint32_t* o0 = sm_o + (slot * 8 + 2 * c) * 36 + r;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      o0[8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x5410);
      o0[36 + 8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x7632);
    }
    if (r == 0) {
      sm_m[slot * 8 + 2 * c] = e0; sm_m[slot * 8 + 2 * c + 1] = e1;
      sm_l[slot * 8 + 2 * c] = l0 * e0; sm_l[slot * 8 + 2 * c + 1] = l1 * e1;
    }
  }
  if (h == 0) asm volatile("barrier.cta.sync 5, 128;" ::: "memory");
  else asm volatile("barrier.cta.sync 6, 128;" ::: "memory");
  const int hh = row16 >> 3, g = row16 & 7;
  const float mm = 0.f;
  float lsum = 0.f;
  float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
  const int pb = (part4 & 1) * 16 + (part4 >> 1);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int row = (hh * 4 + w) * 8 + g;
    const float weight = sm_m[row];
    lsum += sm_l[row];
    const uint32_t x = sm_o[row * 36 + pb], y = sm_o[row * 36 + pb + 8];
    o4.x = fmaf(weight, swh_lo(x), o4.x); o4.y = fmaf(weight, swh_hi(x), o4.y);
    o4.z = fmaf(weight, swh_lo(y), o4.z); o4.w = fmaf(weight, swh_hi(y), o4.w);
  }
  const float inv = lsum > 0.f ? (MERGE == 1 ? __fdividef(vsc, lsum) : vsc / lsum) : 0.f;
  o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
  const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
  const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
  SWDST(14);
  if (MERGE == 0) {
    const long base = ((long)(b * HKV + kvh) * NS + sid) * 8 + g;
    *reinterpret_cast<float4*>(p.op + base * 64 + part4 * 4) = o4;
    if (part4 == 0) p.lp[base] = lse;
    return;
  }
  if (MERGE == 1) {
    {
      const int rank = row16 & (NS - 1), slot = row16 >> LNS;
      const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
      st_async2u(cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part4 * 4) * 2, rank), pack2(o4.x, o4.y), pack2(o4.z, o4.w), rmb);   // aT a9: fp16 partial
      if (part4 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lsum, rmb);   // aC2 O: W = 2^lse
    }
    if (warp >= SLOTS) return;                                        // senders leave; the owner rows' warps wait for their partials
    // aC2 G: the gate's sigmoid while the partials are in flight
    const float2 gfp_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const float sgx_ = __fdividef(1.f, 1.f + __expf(-gfp_.x)), sgy_ = __fdividef(1.f, 1.f + __expf(-gfp_.y));
    if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (64 * 2 + 4));
    mbar_wait0h(sb + S_FLAG + 8);
    SWDST(10);
    if (warp < SLOTS) {
      // my rows (sid + NS * warp): NS partials each, dims 2 lane, 2 lane + 1
      const __half* recv = reinterpret_cast<const __half*>(smem + S_RECV);
      const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
      float l[NS]; float2 o[NS];
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane)); }
      // aC2 O: l[] = W = 2^lse of each partial: weighted sums, 4 independent chains
      float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) { wq[s2 & 3] += l[s2]; xq[s2 & 3] = fmaf(l[s2], o[s2].x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l[s2], o[s2].y, yq[s2 & 3]); }
      const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
      float ax = (xq[0] + xq[1]) + (xq[2] + xq[3]), ay = (yq[0] + yq[1]) + (yq[2] + yq[3]);
      const float iw = __fdividef(1.f, ws);
      ax *= iw; ay *= iw;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&graw2);
      const float2 gf = __bfloat1622float2(gg);
      const int rowf = sid + NS * warp, hqr = (hp * 2 + (rowf >> 3)) * 8 + (rowf & 7);
      *reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + hqr) * 64 + 2 * lane) =
          bf16x2(ax * rr * sgx_, ay * rr * sgy_); (void)gf;
      SWDST(15);
    }
    return;
  }
  // MERGE 2: red merge into the persistent workspace (vA_amerge, as swd_kernel's MERGE 2), the last CTA of the group finishes
  (void)graw; (void)kvh; (void)hq;
  vA_amerge<256>(p, sp, b, hp, row16, part4, o4, lse, NS, reinterpret_cast<int*>(smem + S_FLAG));
}

static void ci06d_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  static bool set=false;
  if (!set) {
    cudaFuncSetAttribute(ci06d_kernel<16, 1>,cudaFuncAttributeMaxDynamicSharedMemorySize,(SWD_SMEM(16) + 18944));
    cudaFuncSetAttribute(ci06d_kernel<16, 1>,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    set=true;
  }
  cudaLaunchConfig_t lc=lc0;
  lc.blockDim=dim3(256); lc.dynamicSmemBytes=(SWD_SMEM(16) + 18944);
  cudaLaunchAttribute la[1]; la[0].id=cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x=16;la[0].val.clusterDim.y=1;la[0].val.clusterDim.z=1;
  lc.attrs=la;lc.numAttrs=1;cudaLaunchKernelEx(&lc,ci06d_kernel<16, 1>,p,sp);
}
// one-token sliding step, many requests: ci06d<8, 2> (no cluster; workspace red merge)
static void ci8_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(ci06d_kernel<8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWD_SMEM(8) + 18944); set = true; }
  cudaLaunchConfig_t lc = lc0;
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWD_SMEM(8) + 18944; lc.numAttrs = 0;
  cudaLaunchKernelEx(&lc, ci06d_kernel<8, 2>, p, sp);
}
template <int NS, bool PG1, int MERGE, bool PAIR> static void setup_swd() {
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(swd_kernel<NS, PG1, MERGE, PAIR>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWD_SMEM(NS));
    if (MERGE == 1) cudaFuncSetAttribute(swd_kernel<NS, PG1, MERGE, PAIR>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    set = true;
  }
}
template <int NS, bool PG1, bool PAIR>
static void launch_swd(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp, int merge) {
  cudaLaunchConfig_t lc = lc0;
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWD_SMEM(NS);
  cudaLaunchAttribute la[1];
  if (merge == 1) { la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = NS; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1; lc.attrs = la; lc.numAttrs = 1; }
  if (merge == 1) { setup_swd<NS, PG1, 1, PAIR>(); cudaLaunchKernelEx(&lc, swd_kernel<NS, PG1, 1, PAIR>, p, sp); }
  else if (merge == 2) { setup_swd<NS, PG1, 2, PAIR>(); cudaLaunchKernelEx(&lc, swd_kernel<NS, PG1, 2, PAIR>, p, sp); }
  else { setup_swd<NS, PG1, 0, PAIR>(); cudaLaunchKernelEx(&lc, swd_kernel<NS, PG1, 0, PAIR>, p, sp); }
}


// ---------------- sliding-window verify (q_len L even, <= 8): the swd design, two block tokens per m-tile ----------------
// Grid (16 splits, B, HKV/2 * L/2), one 16-CTA cluster per (request, KV-head pair, token pair). CTA = swd's CTA (8 warps,
// warp = KV head x 16-key block, both heads' 128-byte rows gathered at once, every tile at once), but m-tile rows 0..7 are
// token 2z's 8 q heads and rows 8..15 token 2z + 1's (rows that swd leaves empty). The window union of the block's tokens
// (<= 2,055 keys, <= 33 tiles) is split newest-first, floor rule: the oldest split takes the 33rd tile. The split holding
// the newest tile (positions seq .. kvl - 1 = the block's new keys) computes the new K/V itself (z == 0 also stores them to the
// cache); those slots are never gathered. Per-row causal + window masks. DSMEM merge in the 16-CTA cluster: 32 rows per
// cluster, 2 per CTA, finished with rmsnorm * sigmoid(gate).
#define SVD_TPC 4
#define SVD_S_V (SVD_TPC * 8192)
#define SVD_S_TAB (2 * SVD_TPC * 8192)
#define SVD_S_RECV (SVD_S_TAB + 2048)
#define SVD_S_RLSE (SVD_S_RECV + 16 * 2 * 256)
#define SVD_SMEM (SVD_S_RLSE + 16 * 2 * 4)

template <bool PG1>
__global__ void __launch_bounds__(256, 2) svd_kernel(P p, SP sp) {
  constexpr int NS = 16, LNS = 4, TPC = SVD_TPC, SLOTS = 2, STEP = 2, NTL = 4;
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, b = blockIdx.y;
  const int kvl = p.kvlen[b];                                        // the chain root: issued first
  const int L = p.L, NZ = L >> 1;
  const int hp = blockIdx.z / NZ, z = blockIdx.z - hp * NZ;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // phase 1: this CTA runs (DSMEM target valid)
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const long tok0 = (long)b * L + 2 * z;
  const __nv_bfloat16* qb0 = p.qkv + tok0 * QS;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const int W = p.window;
  const int seq = kvl - L;                                           // first new position
  const int lo = max(seq - W + 1, 0);
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T) >> LNS, k1 = ((q_ + 1) * T) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;      // <= 3
  const int tile0 = end - ntiles * 64, ldend = min(end, seq);
  const bool last = k0 == 0 && k1 > 0;                               // holds the newest tile (the new keys)
  const int nzt = (ntiles + 1) & ~1;                                 // tiles a pair step reads
  SWDST(1);
  const int lkey = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 32 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");
  uint4 qraw[2][2];
#pragma unroll
  for (int t = 0; t < 2; t++) {
    const uint4* src = reinterpret_cast<const uint4*>(qb0 + (long)t * QS + ((hp * 2 + h) * 8 + r) * 64 + 16 * c);
    qraw[t][0] = src[0]; qraw[t][1] = src[1];
  }
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = __ldg(p.invf + lane);
  uint32_t graw2 = 0;
  if (warp < SLOTS) {
    const int jj = sid >> 3, g = sid & 7;
    graw2 = *reinterpret_cast<const uint32_t*>(p.qkv + (tok0 + jj) * QS + (p.HQ + 2 * HKV) * 64 + ((hp * 2 + warp) * 8 + g) * 64 + 2 * lane);
  }
  const int nj = tid >> 4, nrow = (tid >> 3) & 1, npart = tid & 7;   // new key / value: token nj, head nrow, 8 dims
  const bool hasnew = last && nj < L;
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (hasnew) {
    const __nv_bfloat16* tb = p.qkv + ((long)b * L + nj) * QS;
    kraw = *reinterpret_cast<const uint4*>(tb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    vraw = *reinterpret_cast<const uint4*>(tb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
    if (z == 0) nloc = p.cloc[b * L + nj];
  }
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    if (i < nzt) {
      const int tp = tile0 + i * 64;
      const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int key = lkey + 32 * j;
        const int pid = rows[i][j];
        const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + SVD_S_V + i * 8192 + voff(key, lch);
        const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
        if (whole) {
          const size_t ro = (size_t)rowi * (unsigned)ROWB;
          cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
        } else if (!(i == ntiles - 1 && last && tp + key >= seq)) {  // new-key slots are written below, never gathered
          const bool ok = pid >= 0;
          const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
          cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
        }
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  float* tab = reinterpret_cast<float*>(smem + SVD_S_TAB);           // [token][32] (cos, sin)
  if (tid < L * 32) { float sn, cs; sincosf((float)(seq + (tid >> 5)) * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
  SWDST(2);
  __syncthreads();
  SWDST(3);
  uint32_t qa[4][4];
#pragma unroll
  for (int t = 0; t < 2; t++) {
    float x[16];
    bf8(qraw[t][0], x); bf8(qraw[t][1], x + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
    const float* tt = tab + (2 * z + t) * 64;
#pragma unroll
    for (int kq = 0; kq < 8; kq++) {
      const int e = 8 * c + kq;
      const float cs = tt[2 * e], sn = tt[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qa[ks][t] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
      qa[ks][2 + t] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
    }
  }
  if (hasnew) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float* tt = tab + nj * 64;
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      const int e = npart * 4 + kq;
      const float cs = tt[2 * e], sn = tt[2 * e + 1];
      const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
      x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
    }
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    uint2 nk, nv;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    if (z == 0) {
      const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
      *reinterpret_cast<uint2*>(p.kc + off) = nk;
      *reinterpret_cast<uint2*>(p.vc + off) = nv;
    }
    const int slot = 64 - L + nj, ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1;
    *reinterpret_cast<uint2*>(smem + it * 8192 + koff(slot, ch) + sub) = nk;
    *reinterpret_cast<uint2*>(smem + SVD_S_V + it * 8192 + voff(slot, ch) + sub) = nv;
  }
  SWDST(4);
  const float scale = p.sl2 * ksc;
  // per-row visible ranges: row r = token 2z, row r + 8 = token 2z + 1 (this split's part)
  const int eA = seq + 2 * z + 1, eB = eA + 1;
  const int loA = max(max(eA - W, 0), start), hiA = min(eA, end);
  const int loB = max(max(eB - W, 0), start), hiB = min(eB, end);
  float acc[8][4], accl[4], mA = -1e30f, mB = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    if (i >= ntiles) break;
    cp_wait_n(TPC - STEP - i);
    __syncthreads();
    if (i == 0) SWDST(5);
    const int tstart = tile0 + i * 64;
    float s[NTL][4];
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) {
      const uint8_t* K = smem + (i + (nt >> 1)) * 8192;
      const int key = kw + (nt & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    const bool interior = tstart >= loB && tstart + STEP * 64 <= hiA;
    float xA, xB;
    if (interior) {
      xA = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])), fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
      xB = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])), fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    } else {
      xA = -1e30f; xB = -1e30f;
#pragma unroll
      for (int nt = 0; nt < NTL; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
          const float va = (pos >= loA && pos < hiA) ? s[nt][e] : -INFINITY;
          const float vb = (pos >= loB && pos < hiB) ? s[nt][2 + e] : -INFINITY;
          s[nt][e] = va; s[nt][2 + e] = vb; xA = fmaxf(xA, va); xB = fmaxf(xB, vb);
        }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffff, xA, 1)); xB = fmaxf(xB, __shfl_xor_sync(0xffffffff, xB, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffff, xA, 2)); xB = fmaxf(xB, __shfl_xor_sync(0xffffffff, xB, 2));
    const float nA = fmaxf(mA, xA * scale), nB = fmaxf(mB, xB * scale);
    const float alA = ex2(mA - nA), alB = ex2(mB - nB);
    mA = nA; mB = nB;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) {
      s[nt][0] = ex2(fmaf(s[nt][0], scale, -nA)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -nA));
      s[nt][2] = ex2(fmaf(s[nt][2], scale, -nB)); s[nt][3] = ex2(fmaf(s[nt][3], scale, -nB));
    }
    accl[0] *= alA; accl[1] *= alA; accl[2] *= alB; accl[3] *= alB;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= alA; acc[nd][1] *= alA; acc[nd][2] *= alB; acc[nd][3] *= alB; }
    if (i == 0) SWDST(7);
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + SVD_S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = pack2(s[2 * kst][2], s[2 * kst][3]);
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = pack2(s[2 * kst + 1][2], s[2 * kst + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
  }
  __syncthreads();                                                    // the tiles are dead: merge scratch
  SWDST(16);
  float* sm_o = reinterpret_cast<float*>(smem);                      // [2 heads][4 key blocks][16 rows][72]
  float* sm_m = sm_o + 2 * 4 * 16 * 72;
  float* sm_l = sm_m + 2 * 4 * 16;
  {
    const int slot = h * 4 + (warp >> 1);
    float* o = sm_o + (slot * 16 + r) * 72 + 2 * c;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) {
      *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0], acc[nd][1]);
      *reinterpret_cast<float2*>(o + 8 * 72 + nd * 8) = make_float2(acc[nd][2], acc[nd][3]);
    }
    if (c == 0) { sm_m[slot * 16 + r] = mA; sm_l[slot * 16 + r] = accl[0]; sm_m[slot * 16 + 8 + r] = mB; sm_l[slot * 16 + 8 + r] = accl[2]; }
  }
  __syncthreads();
  SWDST(17);
  const int row32 = tid >> 3, part8 = tid & 7, hh = row32 >> 4, rr = row32 & 15;
  float mm = -1e30f;
#pragma unroll
  for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(hh * 4 + w) * 16 + rr]);
  float wt[4], lsum = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(hh * 4 + w) * 16 + rr] - mm); lsum += wt[w] * sm_l[(hh * 4 + w) * 16 + rr]; }
  float o8[8];
#pragma unroll
  for (int q = 0; q < 8; q++) o8[q] = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const float* src = sm_o + ((hh * 4 + w) * 16 + rr) * 72 + part8;   // dim 8 * part8 + q sits at position q * 8 + part8
#pragma unroll
    for (int q = 0; q < 8; q++) o8[q] = fmaf(wt[w], src[q * 8], o8[q]);
  }
  const float inv = lsum > 0.f ? vsc / lsum : 0.f;
#pragma unroll
  for (int q = 0; q < 8; q++) o8[q] *= inv;
  const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
  SWDST(14);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  {
    const int rank = row32 & 15, slot = row32 >> 4;
    const uint32_t ra = cl_map(sb + SVD_S_RECV + ((sid * SLOTS + slot) * 64 + part8 * 8) * 4, rank);
    cl_st4(ra, make_float4(o8[0], o8[1], o8[2], o8[3])); cl_st4(ra + 16, make_float4(o8[4], o8[5], o8[6], o8[7]));
    if (part8 == 0) cl_st1(cl_map(sb + SVD_S_RLSE + (sid * SLOTS + slot) * 4, rank), lse);
  }
  SWDST(18);
  cl_sync();
  SWDST(10);
  if (warp < SLOTS) {
    const float* recv = reinterpret_cast<const float*>(smem + SVD_S_RECV);
    const float* rl = reinterpret_cast<const float*>(smem + SVD_S_RLSE);
    float l[NS]; float2 o[NS];
#pragma unroll
    for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = *reinterpret_cast<const float2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane); }
    float m = l[0];
#pragma unroll
    for (int s2 = 1; s2 < NS; s2++) m = fmaxf(m, l[s2]);
    float ws = 0.f, ax = 0.f, ay = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < NS; s2++) {
      const float w = l[s2] > -INFINITY ? ex2(l[s2] - m) : 0.f;
      ws += w; ax = fmaf(w, o[s2].x, ax); ay = fmaf(w, o[s2].y, ay);
    }
    const float iw = __fdividef(1.f, ws);
    ax *= iw; ay *= iw;
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
    const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
    const int jj = sid >> 3, g = sid & 7, hq = (hp * 2 + warp) * 8 + g;
    *reinterpret_cast<uint32_t*>(sp.out + ((tok0 + jj) * p.HQ + hq) * 64 + 2 * lane) =
        bf16x2(ax * rq * __fdividef(1.f, 1.f + __expf(-gf.x)), ay * rq * __fdividef(1.f, 1.f + __expf(-gf.y)));
    SWDST(15);
  }
}
template <bool PG1> static void launch_svd(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(svd_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SVD_SMEM);
    cudaFuncSetAttribute(svd_kernel<PG1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    set = true;
  }
  cudaLaunchConfig_t lc = lc0;
  lc.gridDim = dim3(16, lc0.gridDim.y, (p.HKV / 2) * (p.L / 2));
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = SVD_SMEM;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 16; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, svd_kernel<PG1>, p, sp);
}


// vA amerge: a CTA's normalized partial row (o4 = 4 dims, lse in log2 units) is added,
// rescaled to the fixed reference 2^Mref (Mref = the QK-norm logit bound), into the group's fp32 workspace rows; the CTA
// then takes a ticket; the last one finishes every row of the group (rmsnorm * sigmoid(gate)) and re-zeroes the rows.
// Call with all NT threads of the CTA (each owning row `row` of the group's 2*M rows and dims 4*part4..+3).
template <int NT>
__device__ __forceinline__ void vA_amerge(const P& p, const SP& sp, const int b, const int hp, const int row, const int part4,
                                          const float4 o4, const float lse, const int target, int* flag) {
  const int M = 8 * p.L, HKV = p.HKV, tid = threadIdx.x;
  const float Mref = 64.f * p.qsf * p.sl2;
  const int grp = b * (HKV >> 1) + hp;
  float* acc = p.op + (long)grp * (2 * M) * 64;
  float* lac = p.lp + (long)grp * (2 * M);
  if (lse > -INFINITY) {
    const float w = ex2(lse - Mref);
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(acc + (long)row * 64 + 4 * part4),
                 "f"(o4.x * w), "f"(o4.y * w), "f"(o4.z * w), "f"(o4.w * w) : "memory");
    if (part4 == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
  }
  __syncthreads();
  // vAb: one acq_rel ticket atomic after the CTA barrier releases every thread's reds
  // (cumulativity through bar.sync) and acquires the other CTAs' for the finishing CTA; no fence.sc
  if (tid == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(reinterpret_cast<int*>(sp.cnt) + grp) : "memory");
    *flag = old + 1 == target;
  }
  __syncthreads();
  if (!*flag) return;
  if (tid == 0) reinterpret_cast<int*>(sp.cnt)[grp] = 0;   // the last CTA of the group resets its ticket
  const int QS = (2 * p.HQ + 2 * HKV) * 64, d4 = tid & 15;
  for (int rr = tid >> 4; rr < 2 * M; rr += NT / 16) {
    float4 a = __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4));
    const float lv = __ldcg(lac + rr);
    const int h2 = rr / M, mm = rr - h2 * M, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * p.L + j;
    const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
    const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
    a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
    for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float4 sg = gate_sig(graw);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg.x, a.y * rs * sg.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg.z, a.w * rs * sg.w);
    uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
    __stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
    if (d4 == 0) __stcg(lac + rr, 0.f);
  }
}

// zAM SCR (self-counting reds): a group's row = 24 16-byte chunks (96 floats; chunks 0..21 used). Chunk k holds values
// 3k .. 3k+2 of [64 weighted output dims, the weight sum l, 0] and, in its 4th word, the number of CTAs whose 16-byte
// red has been applied to it (each CTA adds 1.0 with its three values in the SAME red.v4). A poller that reads a chunk
// whose count equals the group's split count therefore holds every contribution to those three values, so the finish
// needs no fence, no ticket and no re-read: 16 poller rows (CTA sid owns rows sid, sid + NS, ...) poll their 22 chunks,
// finish the row (1/l, rmsnorm, sigmoid gate, bf16) and re-zero the chunks (zero at entry and exit of every launch).
#define SCR_RS 96
#ifndef SCR_SLACK
#define SCR_SLACK 0
#endif
#ifndef SCR_NC
#define SCR_NC 2
#endif
#ifndef SCR_SLEEP
#define SCR_SLEEP 0
#endif
#ifndef SCR_RONLY
#define SCR_RONLY 0
#endif
__device__ __forceinline__ float4 scr_ld(const float* a) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void scr_row(const P& p, const SP& sp, float* ra, const int b, const int hp, const int rr,
                                        const int NSg, const uint32_t g2, float* xw) {
  // ra = copy 0 of row rr; copy c sits SCR_NC * 0 + c * 16 * SCR_RS floats further (rows of a group: [copy][16][96])
  const int lane = threadIdx.x & 31;
  constexpr int NE = (SCR_NC * 22 + 31) / 32;
  const int ncv = NSg < SCR_NC ? NSg : SCR_NC;
  float4 v[NE];
  bool ok[NE];
#pragma unroll
  for (int q = 0; q < NE; ++q) { v[q] = make_float4(0.f, 0.f, 0.f, 0.f); const int e = lane + 32 * q; ok[q] = e >= ncv * 22; }
#pragma unroll 1
  for (int it = 0; it < (1 << 22); ++it) {          // watchdog: never hang the stream on a protocol bug
    bool all = true;
#pragma unroll
    for (int q = 0; q < NE; ++q) {
      const int e = lane + 32 * q, c = e / 22, k = e - 22 * c;
      if (!ok[q]) {
        v[q] = scr_ld(ra + c * 16 * SCR_RS + 4 * k);
        const float tg = (float)((NSg - 1 - c) / SCR_NC + 1);
        ok[q] = v[q].w >= tg - (float)SCR_SLACK;
      }
      all = all && ok[q];
    }
    if (__all_sync(0xffffffffu, all)) break;
    if (SCR_SLEEP) __nanosleep(SCR_SLEEP);
  }
  float4 s4;
  if (SCR_NC == 1) s4 = v[0];
  else {
#pragma unroll
    for (int q = 0; q < NE; ++q) { const int e = lane + 32 * q; if (e < ncv * 22) reinterpret_cast<float4*>(xw)[e] = v[q]; }
    __syncwarp();
    s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (lane < 22)
      for (int c = 0; c < ncv; ++c) { const float4 t = reinterpret_cast<const float4*>(xw)[c * 22 + lane]; s4.x += t.x; s4.y += t.y; s4.z += t.z; }
  }
  const float l = __shfl_sync(0xffffffffu, s4.y, 21);  // value 64 = chunk 21, word 1
  const float iv = l > 0.f ? __fdividef(1.f, l) : 0.f;
  float a0 = s4.x * iv, a1 = s4.y * iv, a2 = s4.z * iv;
  if (lane == 21) { a1 = 0.f; a2 = 0.f; }
  if (lane > 21) { a0 = 0.f; a1 = 0.f; a2 = 0.f; }
  float ss = a0 * a0 + a1 * a1 + a2 * a2;
#pragma unroll
  for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const int d0 = 2 * lane, d1 = d0 + 1, s0 = d0 / 3, s1 = d1 / 3, c0 = d0 - 3 * s0, c1 = d1 - 3 * s1;
  const float x0 = __shfl_sync(0xffffffffu, a0, s0), y0 = __shfl_sync(0xffffffffu, a1, s0), z0 = __shfl_sync(0xffffffffu, a2, s0);
  const float x1 = __shfl_sync(0xffffffffu, a0, s1), y1 = __shfl_sync(0xffffffffu, a1, s1), z1 = __shfl_sync(0xffffffffu, a2, s1);
  const float ax = c0 == 0 ? x0 : c0 == 1 ? y0 : z0, ay = c1 == 0 ? x1 : c1 == 1 ? y1 : z1;
  const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2));
  const int hq = hp * 16 + rr;
  *reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + hq) * 64 + 2 * lane) =
      bf16x2(ax * rq * __fdividef(1.f, 1.f + __expf(-gf.x)), ay * rq * __fdividef(1.f, 1.f + __expf(-gf.y)));
#pragma unroll
  for (int q = 0; q < NE; ++q) {
    const int e = lane + 32 * q, c = e / 22, k = e - 22 * c;
    if (e < ncv * 22) __stcg(reinterpret_cast<float4*>(ra + c * 16 * SCR_RS + 4 * k), make_float4(0.f, 0.f, 0.f, 0.f));
  }
}
#define SWF_TPC(NS) 10
#define SWF_S_V(NS) (SWF_TPC(NS) * 8192)
#define SWF_S_TAB(NS) (2 * SWF_TPC(NS) * 8192)
#define SWF_S_RECV(NS) (SWF_S_TAB(NS) + 256)
#define SWF_S_RLSE(NS) (SWF_S_RECV(NS) + 16 * 256)
#define SWF_S_FLAG(NS) (SWF_S_RLSE(NS) + 16 * 4)
#define SWF_SMEM(NS) (SWF_S_FLAG(NS) + 16)

// full-layer decode, one request: the swd design with NS = 128 splits; the first TPC tiles are gathered at once,
// later ones refill the TPC-slot ring two tiles at a time as each pair is consumed (any context length)
template <int NS, bool PG1, int MERGE, bool PAIR>
__device__ __forceinline__ bool swf_body(const P& p, const SP& sp, const int kvl, const int kvl_r) {
  constexpr int TPC = SWF_TPC(NS), LNS = NS == 128 ? 7 : NS == 64 ? 6 : NS == 32 ? 5 : NS == 16 ? 4 : NS == 8 ? 3 : NS == 4 ? 2 : NS == 2 ? 1 : 0, SLOTS = 16 / NS;  // rows finished per CTA (MERGE 1)
  constexpr int S_V = SWF_S_V(NS), S_TAB = SWF_S_TAB(NS), S_RECV = SWF_S_RECV(NS), S_RLSE = SWF_S_RLSE(NS), S_FLAG = SWF_S_FLAG(NS);
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  // zAS SPXN: aC2 PF (page-table row toward L2) removed here: the demand page-id loads now issue right behind it
  if (MERGE == 0 && sid == 0 && tid < 48) {   // zAM SCR: the group's 16 x 384-B self-counting rows toward L2 (cold-line RMW otherwise)
    const int grp = b * (p.HKV >> 1) + hp;
    for (int q = tid; q < 48 * SCR_NC; q += 48)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.op + (long)grp * SCR_NC * 16 * SCR_RS) + q * 128));
  }
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;                     // this warp: KV head h, keys kw .. kw + 15 of each tile
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qb = p.qkv + (long)b * QS;
  const int row16 = tid >> 4, part4 = tid & 15;                      // 16 rows (2 heads x 8 q-heads) x 16 x 4 dims
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  // ---- the window and this split's tiles (NS is a power of two: shifts only)
  const int seq = kvl - 1;
  const int lo = 0;
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
  const int tile0 = end - ntiles * 64, ldend = min(end, seq);
  SWDST(1);
  // ---- page-table entries of my keys (key lkey + 32 j of each tile; this thread gathers chunk lch of them)
  const int lkey = kw + (((warp & 1) * 32 + lane) >> 3), lch = lane & 7;   // aI WPP: pair-private gather
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 8 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");                                   // the page-table loads go out first
  // ---- the other cold loads
  uint4 qraw[2];
  {
    const uint4* src = reinterpret_cast<const uint4*>(qb + ((hp * 2 + h) * 8 + r) * 64 + 16 * c);
    qraw[0] = src[0]; qraw[1] = src[1];
  }
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = __ldg(p.invf + lane);
  const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
  uint2 graw = make_uint2(0, 0);
  uint32_t graw2 = 0;
  if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(gb + ((hp * 2 + (row16 >> 3)) * 8 + (row16 & 7)) * 64 + part4 * 4);
  if (MERGE == 1 && warp < SLOTS) { const int row = sid + NS * warp; graw2 = *reinterpret_cast<const uint32_t*>(gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + 2 * lane); }
  uint32_t scr_g2a = 0, scr_g2b = 0;   // zAM SCR: the poller rows' gate words (row rr -> q head hp * 16 + rr)
  if (MERGE == 0 && sid < 16) {
    const int rA = sid + NS * warp, rB = sid + NS * (warp + 8);
    if (rA < 16) scr_g2a = *reinterpret_cast<const uint32_t*>(gb + (hp * 16 + rA) * 64 + 2 * lane);
    if (NS == 1 && rB < 16) scr_g2b = *reinterpret_cast<const uint32_t*>(gb + (hp * 16 + rB) * 64 + 2 * lane);
  }
  const bool last = sid == NS - 1;
  const int nrow = lane >> 3, npart = lane & 7;   // aI WPP: warp 6 lanes 0..15 (pair 3 owns key 63)                        // new key / value: threads 0..15 = 2 heads x 8 parts
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (last && warp == 6 && lane < 16) {
    kraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    vraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
    nloc = p.cloc[b];
  }
  // ---- row gathers: every tile at once, one commit group per tile (plain form on whole tiles, zero-fill at the edges
  //      and on the tiles past ntiles, whose zeros a tile pair may read)
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 8 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const int pidc = max(pid, 0);   // aV C1S: a speculated range may reach past the real length (page id -1)
      const unsigned rowi = PG1 ? (unsigned)pidc : (unsigned)(pidc * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq)) {   // new-key slot: written below, never gathered (racecheck)
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  // ---- RoPE table for the new position (computed while the gathers are in flight)
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  (void)tab; (void)invf_t;
  SWDST(2);
  __syncthreads();                                                    // the RoPE table
  SWDST(3);
  // ---- Q fragments of my head: rmsnorm * qsf, RoPE, bf16 (rows 8..15 of the m-tile are unused: zero)
  uint32_t qa[4][4];
  {
    float x[16];
    bf8(qraw[0], x); bf8(qraw[1], x + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
    for (int kq = 0; kq < 16; kq++) x[kq] *= rinv;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
      qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  // ---- the new key / value (last split): rmsnorm + RoPE, fp8, into the cache now and into the last tile below
  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (last && warp == 6 && lane < 16) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 8; kq++) x[kq] *= rinv;
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
    *reinterpret_cast<uint2*>(p.kc + off) = nk;
    *reinterpret_cast<uint2*>(p.vc + off) = nv;
  }
  SWDST(4);
  if (kvl != kvl_r) {   // aV C1S: the speculated length missed: drain the gathers, re-run the body with the real length
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    return false;
  }
  // ---- this warp's 16 keys of every tile, head h
  const float scale = p.sl2 * ksc;
  float acc[8][4], accl[4], mrow = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
  constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;              // tiles per step, n-tiles per step
  static_assert(TPC % STEP == 0, "the ring holds whole steps");
  // refill: tile t (>= TPC) into slot t % TPC; page ids read just before (L2), zero-fill past ntiles
  auto refill = [&](int t, const int (&rr)[2]) {
    const int sl = t % TPC, tp = tile0 + t * 64;
    const bool whole = t < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 8 * j;
      const int pid = rr[j];
      const uint32_t dk = sb + sl * 8192 + koff(key, lch), dv = sb + S_V + sl * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && t == ntiles - 1 && tp + key >= seq)) {   // new-key slot: written below, never gathered (racecheck)
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if (ntiles <= TPC) {   // every tile of the split is already in flight: straight-line, fully unrolled
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    cp_wait_n(TPC - STEP - i);                                        // tiles i .. i + STEP - 1 landed (this thread's part)
    if (last && warp == 6 && lane < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {   // the new key is slot 63 of the last tile
      const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
    }
    asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");   // aI WPP: pair barrier
    if (i == 0) SWDST(5);
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    float s[NTL][4];                                                  // [tile (nt >> 1), n-tile (nt & 1)][4]
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) {
      const uint8_t* K = smem + (i + (nt >> 1)) * 8192;
      const int key = kw + (nt & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    // mask (a step straddling the window's start, or one whose last tile is past the split's end) + online softmax
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    float mx;
    if (interior) {
      mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
      if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
    } else {
      mx = -1e30f;
#pragma unroll
      for (int nt = 0; nt < NTL; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
          const bool vis = pos >= start && pos < end;
          const float v = vis ? s[nt][e] : -INFINITY;
          s[nt][e] = v; mx = fmaxf(mx, v);
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    const float mn = fmaxf(mrow, mx * scale);
    const float al = ex2(mrow - mn);
    mrow = mn;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
    accl[0] *= al; accl[1] *= al;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
    if (i == 0) SWDST(7);
    // P V: one k-step of 16 keys per tile
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
  }
  } else {               // longer splits: the TPC-slot ring
  for (int i = 0; i < ntiles; i += STEP) {
    int nr[STEP][2];                                                  // page ids of the refill tiles (latency hidden by this step)
#pragma unroll
    for (int kq = 0; kq < STEP; kq++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int t = i + TPC + kq, pos = tile0 + t * 64 + lkey + 8 * j;
        const bool ok = t < ntiles && pos >= start && pos < ldend;
        nr[kq][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
      }
    cp_wait_n(TPC - STEP);                                            // tiles i .. i + STEP - 1 landed (this thread's part)
    if (last && warp == 6 && lane < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {   // the new key is slot 63 of the last tile
      const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = (ntiles - 1) % TPC;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
    }
    asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");   // aI WPP: pair barrier
    if (i == 0) SWDST(5);
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    float s[NTL][4];                                                  // [tile (nt >> 1), n-tile (nt & 1)][4]
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) {
      const uint8_t* K = smem + ((i + (nt >> 1)) % TPC) * 8192;
      const int key = kw + (nt & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    // mask (a step straddling the window's start, or one whose last tile is past the split's end) + online softmax
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    float mx;
    if (interior) {
      mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
      if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
    } else {
      mx = -1e30f;
#pragma unroll
      for (int nt = 0; nt < NTL; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
          const bool vis = pos >= start && pos < end;
          const float v = vis ? s[nt][e] : -INFINITY;
          s[nt][e] = v; mx = fmaxf(mx, v);
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    const float mn = fmaxf(mrow, mx * scale);
    const float al = ex2(mrow - mn);
    mrow = mn;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
    accl[0] *= al; accl[1] *= al;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
    if (i == 0) SWDST(7);
    // P V: one k-step of 16 keys per tile
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + ((i + kst) % TPC) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
    asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");   // aI WPP: pair barrier
#pragma unroll
    for (int kq = 0; kq < STEP; kq++) refill(i + TPC + kq, nr[kq]);
  }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");             // the ring's last (zero-fill) refills, before the scratch reuse
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();                                                    // the tiles are dead: their space is the merge scratch
  // ---- cross-warp merge: the 4 key blocks of each head; thread (row16, part4) sums its 4 dims
  float* sm_o = reinterpret_cast<float*>(smem);                      // [2 heads][4 key blocks][8 rows][72] (mma column order)
  float* sm_m = sm_o + 2 * 4 * 8 * 72;
  float* sm_l = sm_m + 2 * 4 * 8;
  {
    const int slot = h * 4 + (warp >> 1);
    float* o = sm_o + (slot * 8 + r) * 72 + 2 * c;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0], acc[nd][1]);
    if (c == 0) { sm_m[slot * 8 + r] = mrow; sm_l[slot * 8 + r] = accl[0]; }
  }
  __syncthreads();
  const int hh = row16 >> 3, g = row16 & 7;
  float mm = -1e30f;
#pragma unroll
  for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(hh * 4 + w) * 8 + g]);
  float wt[4], lsum = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(hh * 4 + w) * 8 + g] - mm); lsum += wt[w] * sm_l[(hh * 4 + w) * 8 + g]; }
  float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    // dims part4 * 4 + q sit at positions ((part4 & 1) * 4 + q) * 8 + (part4 >> 1)
    const int pbase = (part4 & 1) * 32 + (part4 >> 1);
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const float* src = sm_o + ((hh * 4 + w) * 8 + g) * 72 + pbase;
      o4.x += wt[w] * src[0]; o4.y += wt[w] * src[8]; o4.z += wt[w] * src[16]; o4.w += wt[w] * src[24];
    }
  }
  const float inv = lsum > 0.f ? vsc / lsum : 0.f;
  o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
  const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
  const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
  SWDST(14);
  if (MERGE == 0) {
    (void)kvh; (void)hq; (void)sid;
    { const float Mref_ = 64.f * p.qsf * p.sl2; const int grp_ = b * (p.HKV >> 1) + hp;
      float* acc0 = p.op + (long)grp_ * SCR_NC * 16 * SCR_RS;
      float* accs = acc0 + (sid % SCR_NC) * 16 * SCR_RS;
      const float w_ = lse > -INFINITY ? ex2(lse - Mref_) : 0.f;
      float* stg = reinterpret_cast<float*>(smem + 20480);       // [16 rows][68]: past the cross-warp scratch
      *reinterpret_cast<float4*>(stg + row16 * 68 + 4 * part4) = make_float4(o4.x * w_, o4.y * w_, o4.z * w_, o4.w * w_);
      if (part4 == 0) { stg[row16 * 68 + 64] = w_; stg[row16 * 68 + 65] = 0.f; }
      __syncthreads();
#pragma unroll 1
      for (int i = tid; i < 16 * 22; i += 256) {
        const int rr = i / 22, k = i - rr * 22;
        const float* s = stg + rr * 68 + 3 * k;
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(accs + rr * SCR_RS + 4 * k),
                     "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(1.f) : "memory");
      }
      float* xw = reinterpret_cast<float*>(smem + 20480 + 16 * 68 * 4) + warp * (SCR_NC * 22 * 4);
      if (!SCR_RONLY && sid < 16) {
        const int rA = sid + NS * warp;
        if (rA < 16) scr_row(p, sp, acc0 + rA * SCR_RS, b, hp, rA, NS, scr_g2a, xw);
        const int rB = sid + NS * (warp + 8);
        __syncwarp();
        if (NS == 1 && rB < 16) scr_row(p, sp, acc0 + rB * SCR_RS, b, hp, rB, NS, scr_g2b, xw);
      }
    }
    return true;
  }
  return true;
}
template <int NS, bool PG1, int MERGE, bool PAIR, bool SPEC>
__global__ void __launch_bounds__(256, 1) swf_kernel(P p, SP sp) {
  const int kvl_r = p.kvlen[blockIdx.y];                             // the chain root: issued first
  // aV C1S: one request -> speculate length = page-table width x page (exact either way: a miss re-runs).
  // zAS SPX: SPEC (one request, set by the host) makes the speculated length the loop's initial value; kvl_r is read only
  // by the miss check and the back edge, so no select waits for the cold length load before the page-id loads.
  int kvl = SPEC ? p.pt_stride * p.page : kvl_r;
#pragma unroll 1
  for (int it = 0; it < 2; ++it) {
    if (swf_body<NS, PG1, MERGE, PAIR>(p, sp, kvl, kvl_r)) return;
    kvl = kvl_r;
  }
}


template <int NS, bool PG1> static void launch_swf1(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  cudaLaunchConfig_t lc = lc0;
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWF_SMEM(NS);
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(swf_kernel<NS, PG1, 0, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWF_SMEM(NS));
    cudaFuncSetAttribute(swf_kernel<NS, PG1, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWF_SMEM(NS));
    set = true;
  }
  if (lc.gridDim.y == 1) cudaLaunchKernelEx(&lc, swf_kernel<NS, PG1, 0, true, true>, p, sp);
  else cudaLaunchKernelEx(&lc, swf_kernel<NS, PG1, 0, true, false>, p, sp);
}
template <bool PG1> static void launch_swf(const cudaLaunchConfig_t& lc, const P& p, const SP& sp) {
  switch (p.nsplit) {
    case 128: launch_swf1<128, PG1>(lc, p, sp); break;
    case 64: launch_swf1<64, PG1>(lc, p, sp); break;
    case 32: launch_swf1<32, PG1>(lc, p, sp); break;
    case 16: launch_swf1<16, PG1>(lc, p, sp); break;
    case 8: launch_swf1<8, PG1>(lc, p, sp); break;
    case 4: launch_swf1<4, PG1>(lc, p, sp); break;
    case 2: launch_swf1<2, PG1>(lc, p, sp); break;
    default: launch_swf1<1, PG1>(lc, p, sp); break;
  }
}

#ifndef SWG_T
#define SWG_T 6
#endif
#define SWG_TPC(NS) ((NS) >= 64 ? SWG_T : 4)   /* few long splits keep the 6-slot ring; many-request splits use 4 */
#define SWG_S_V(NS) (SWG_TPC(NS) * 8192)
#define SWG_S_TAB(NS) (2 * SWG_TPC(NS) * 8192)
#define SWG_S_RECV(NS) (SWG_S_TAB(NS) + 256)
#define SWG_S_RLSE(NS) (SWG_S_RECV(NS) + 16 * 256)
#define SWG_S_FLAG(NS) (SWG_S_RLSE(NS) + 16 * 4)
#define SWG_SMEM(NS) (SWG_S_FLAG(NS) + 16)

// full-layer decode, one request: the swd design with NS = 128 splits; the first TPC tiles are gathered at once,
// later ones refill the TPC-slot ring two tiles at a time as each pair is consumed (any context length)
template <int NS, bool PG1, int MERGE, bool PAIR>
__global__ void __launch_bounds__(256, 2) swg_kernel(P p, SP sp) {
  constexpr int TPC = SWG_TPC(NS), LNS = NS == 128 ? 7 : NS == 64 ? 6 : NS == 32 ? 5 : NS == 16 ? 4 : NS == 8 ? 3 : NS == 4 ? 2 : NS == 2 ? 1 : 0, SLOTS = 16 / NS;  // rows finished per CTA (MERGE 1)
  constexpr int S_V = SWG_S_V(NS), S_TAB = SWG_S_TAB(NS), S_RECV = SWG_S_RECV(NS), S_RLSE = SWG_S_RLSE(NS), S_FLAG = SWG_S_FLAG(NS);
  extern __shared__ __align__(128) uint8_t smem[];
  const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
  const int kvl = p.kvlen[b];                                        // the chain root: issued first
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
  SWDST(0);
  const int h = warp & 1, kw = (warp >> 1) * 16;                     // this warp: KV head h, keys kw .. kw + 15 of each tile
  const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qb = p.qkv + (long)b * QS;
  const int row16 = tid >> 4, part4 = tid & 15;                      // 16 rows (2 heads x 8 q-heads) x 16 x 4 dims
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  // ---- the window and this split's tiles (NS is a power of two: shifts only)
  const int seq = kvl - 1;
  const int lo = 0;
  const int n = kvl - lo;
  const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
  const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
  const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
  const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
  const int tile0 = end - ntiles * 64, ldend = min(end, seq);
  SWDST(1);
  // ---- page-table entries of my keys (key lkey + 32 j of each tile; this thread gathers chunk lch of them)
  const int lkey = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (long)b * p.pt_stride;
  const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
  int rows[TPC][2];
#pragma unroll
  for (int i = 0; i < TPC; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int pos = tile0 + i * 64 + lkey + 32 * j;
      const bool ok = i < ntiles && pos >= start && pos < ldend;
      rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
    }
  SWDST(13);
  asm volatile("" ::: "memory");                                   // the page-table loads go out first
  // ---- the other cold loads
  uint4 qraw[2];
  {
    const uint4* src = reinterpret_cast<const uint4*>(qb + ((hp * 2 + h) * 8 + r) * 64 + 16 * c);
    qraw[0] = src[0]; qraw[1] = src[1];
  }
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float invf_t = __ldg(p.invf + lane);
  const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
  uint2 graw = make_uint2(0, 0);
  uint32_t graw2 = 0;
  if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(gb + ((hp * 2 + (row16 >> 3)) * 8 + (row16 & 7)) * 64 + part4 * 4);
  if (MERGE == 1 && warp < SLOTS) { const int row = sid + NS * warp; graw2 = *reinterpret_cast<const uint32_t*>(gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + 2 * lane); }
  const bool last = sid == NS - 1;
  const int nrow = tid >> 3, npart = tid & 7;                        // new key / value: threads 0..15 = 2 heads x 8 parts
  uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
  long long nloc = 0;
  if (last && tid < 16) {
    kraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
    vraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
    nloc = p.cloc[b];
  }
  // ---- row gathers: every tile at once, one commit group per tile (plain form on whole tiles, zero-fill at the edges
  //      and on the tiles past ntiles, whose zeros a tile pair may read)
  const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
  const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
  for (int i = 0; i < TPC; i++) {
    const int tp = tile0 + i * 64;
    const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 32 * j;
      const int pid = rows[i][j];
      const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && i == ntiles - 1 && tp + key >= seq)) {   // new-key slot: written below, never gathered (racecheck)
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  SWDST(9);
  // ---- RoPE table for the new position (computed while the gathers are in flight)
  float* tab = reinterpret_cast<float*>(smem + S_TAB);
  (void)tab; (void)invf_t;
  SWDST(2);
  __syncthreads();                                                    // the RoPE table
  SWDST(3);
  // ---- Q fragments of my head: rmsnorm * qsf, RoPE, bf16 (rows 8..15 of the m-tile are unused: zero)
  uint32_t qa[4][4];
  {
    float x[16];
    bf8(qraw[0], x); bf8(qraw[1], x + 8);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
    for (int kq = 0; kq < 16; kq++) x[kq] *= rinv;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
      qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  // ---- the new key / value (last split): rmsnorm + RoPE, fp8, into the cache now and into the last tile below
  uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
  if (last && tid < 16) {
    float x[8], y[8];
    bf8(kraw, x); bf8(vraw, y);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
    const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int kq = 0; kq < 8; kq++) x[kq] *= rinv;
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
    nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
    const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
    *reinterpret_cast<uint2*>(p.kc + off) = nk;
    *reinterpret_cast<uint2*>(p.vc + off) = nv;
  }
  SWDST(4);
  // ---- this warp's 16 keys of every tile, head h
  const float scale = p.sl2 * ksc;
  float acc[8][4], accl[4], mrow = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
  constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;              // tiles per step, n-tiles per step
  static_assert(TPC % STEP == 0, "the ring holds whole steps");
  // refill: tile t (>= TPC) into slot t % TPC; page ids read just before (L2), zero-fill past ntiles
  auto refill = [&](int t, const int (&rr)[2]) {
    const int sl = t % TPC, tp = tile0 + t * 64;
    const bool whole = t < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int key = lkey + 32 * j;
      const int pid = rr[j];
      const uint32_t dk = sb + sl * 8192 + koff(key, lch), dv = sb + S_V + sl * 8192 + voff(key, lch);
      const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
      if (whole) {
        const size_t ro = (size_t)rowi * (unsigned)ROWB;
        cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
      } else if (!(last && t == ntiles - 1 && tp + key >= seq)) {   // new-key slot: written below, never gathered (racecheck)
        const bool ok = pid >= 0;
        const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
        cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if (ntiles <= TPC) {   // every tile of the split is already in flight: straight-line, fully unrolled
#pragma unroll
  for (int i = 0; i < TPC; i += STEP) {
    cp_wait_n(TPC - STEP - i);                                        // tiles i .. i + STEP - 1 landed (this thread's part)
    if (last && tid < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {   // the new key is slot 63 of the last tile
      const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
    }
    __syncthreads();
    if (i == 0) SWDST(5);
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    float s[NTL][4];                                                  // [tile (nt >> 1), n-tile (nt & 1)][4]
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) {
      const uint8_t* K = smem + (i + (nt >> 1)) * 8192;
      const int key = kw + (nt & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    // mask (a step straddling the window's start, or one whose last tile is past the split's end) + online softmax
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    float mx;
    if (interior) {
      mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
      if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
    } else {
      mx = -1e30f;
#pragma unroll
      for (int nt = 0; nt < NTL; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
          const bool vis = pos >= start && pos < end;
          const float v = vis ? s[nt][e] : -INFINITY;
          s[nt][e] = v; mx = fmaxf(mx, v);
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    const float mn = fmaxf(mrow, mx * scale);
    const float al = ex2(mrow - mn);
    mrow = mn;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
    accl[0] *= al; accl[1] *= al;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
    if (i == 0) SWDST(7);
    // P V: one k-step of 16 keys per tile
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + (i + kst) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
  }
  } else {               // longer splits: the TPC-slot ring
  for (int i = 0; i < ntiles; i += STEP) {
    int nr[STEP][2];                                                  // page ids of the refill tiles (latency hidden by this step)
#pragma unroll
    for (int kq = 0; kq < STEP; kq++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int t = i + TPC + kq, pos = tile0 + t * 64 + lkey + 32 * j;
        const bool ok = t < ntiles && pos >= start && pos < ldend;
        nr[kq][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
      }
    cp_wait_n(TPC - STEP);                                            // tiles i .. i + STEP - 1 landed (this thread's part)
    if (last && tid < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {   // the new key is slot 63 of the last tile
      const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = (ntiles - 1) % TPC;
      *reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
      *reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
    }
    __syncthreads();
    if (i == 0) SWDST(5);
    if (i >= ntiles) break;
    const int tstart = tile0 + i * 64;                                // tile i (and i + 1 in a pair; zeros past ntiles)
    float s[NTL][4];                                                  // [tile (nt >> 1), n-tile (nt & 1)][4]
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) {
      const uint8_t* K = smem + ((i + (nt >> 1)) % TPC) * 8192;
      const int key = kw + (nt & 1) * 8 + r;
      const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
      const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
      for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
    }
    if (i == 0) SWDST(6);
    // mask (a step straddling the window's start, or one whose last tile is past the split's end) + online softmax
    const bool interior = tstart >= start && i + STEP - 1 < ntiles;
    float mx;
    if (interior) {
      mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
      if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
    } else {
      mx = -1e30f;
#pragma unroll
      for (int nt = 0; nt < NTL; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
          const bool vis = pos >= start && pos < end;
          const float v = vis ? s[nt][e] : -INFINITY;
          s[nt][e] = v; mx = fmaxf(mx, v);
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    const float mn = fmaxf(mrow, mx * scale);
    const float al = ex2(mrow - mn);
    mrow = mn;
#pragma unroll
    for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
    accl[0] *= al; accl[1] *= al;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
    if (i == 0) SWDST(7);
    // P V: one k-step of 16 keys per tile
#pragma unroll
    for (int kst = 0; kst < STEP; kst++) {
      const uint8_t* V = smem + S_V + ((i + kst) % TPC) * 8192;
      const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
      const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
      const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
      const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
      const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
      const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
      const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
      const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
      const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
      const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
      uint32_t bA[8], bB[8];
      cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
      cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
      uint32_t a[4];
      a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
      a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
      for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
      mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
    }
    if (i == 0) SWDST(8);
    if (i == STEP) SWDST(11);
    __syncthreads();                                                  // every warp is done with this step's slots
#pragma unroll
    for (int kq = 0; kq < STEP; kq++) refill(i + TPC + kq, nr[kq]);
  }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");             // the ring's last (zero-fill) refills, before the scratch reuse
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();                                                    // the tiles are dead: their space is the merge scratch
  // ---- cross-warp merge: the 4 key blocks of each head; thread (row16, part4) sums its 4 dims
  float* sm_o = reinterpret_cast<float*>(smem);                      // [2 heads][4 key blocks][8 rows][72] (mma column order)
  float* sm_m = sm_o + 2 * 4 * 8 * 72;
  float* sm_l = sm_m + 2 * 4 * 8;
  {
    const int slot = h * 4 + (warp >> 1);
    float* o = sm_o + (slot * 8 + r) * 72 + 2 * c;
#pragma unroll
    for (int nd = 0; nd < 8; nd++) *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0], acc[nd][1]);
    if (c == 0) { sm_m[slot * 8 + r] = mrow; sm_l[slot * 8 + r] = accl[0]; }
  }
  __syncthreads();
  const int hh = row16 >> 3, g = row16 & 7;
  float mm = -1e30f;
#pragma unroll
  for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(hh * 4 + w) * 8 + g]);
  float wt[4], lsum = 0.f;
#pragma unroll
  for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(hh * 4 + w) * 8 + g] - mm); lsum += wt[w] * sm_l[(hh * 4 + w) * 8 + g]; }
  float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    // dims part4 * 4 + q sit at positions ((part4 & 1) * 4 + q) * 8 + (part4 >> 1)
    const int pbase = (part4 & 1) * 32 + (part4 >> 1);
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const float* src = sm_o + ((hh * 4 + w) * 8 + g) * 72 + pbase;
      o4.x += wt[w] * src[0]; o4.y += wt[w] * src[8]; o4.z += wt[w] * src[16]; o4.w += wt[w] * src[24];
    }
  }
  const float inv = lsum > 0.f ? vsc / lsum : 0.f;
  o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
  const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
  const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
  SWDST(14);
  if (MERGE == 0) {
    (void)kvh; (void)hq; (void)sid;
    vA_amerge<256>(p, sp, b, hp, row16, part4, o4, lse, NS, reinterpret_cast<int*>(smem + S_FLAG));
    return;
  }
}


template <int NS, bool PG1> static void launch_swg1(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
  cudaLaunchConfig_t lc = lc0;
  lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWG_SMEM(NS);
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(swg_kernel<NS, PG1, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWG_SMEM(NS)); set = true; }
  cudaLaunchKernelEx(&lc, swg_kernel<NS, PG1, 0, true>, p, sp);
}
template <bool PG1> static void launch_swg(const cudaLaunchConfig_t& lc, const P& p, const SP& sp) {
  switch (p.nsplit) {
    case 128: launch_swg1<128, PG1>(lc, p, sp); break;
    case 64: launch_swg1<64, PG1>(lc, p, sp); break;
    case 32: launch_swg1<32, PG1>(lc, p, sp); break;
    case 16: launch_swg1<16, PG1>(lc, p, sp); break;
    case 8: launch_swg1<8, PG1>(lc, p, sp); break;
    case 4: launch_swg1<4, PG1>(lc, p, sp); break;
    case 2: launch_swg1<2, PG1>(lc, p, sp); break;
    default: launch_swg1<1, PG1>(lc, p, sp); break;
  }
}

struct CP { const float* op; const float* lp; const __nv_bfloat16* qkv; __nv_bfloat16* out; int HQ, HKV, L, nsplit, B; };

// one CTA per (query head, token): 8 groups of 16 threads (float4 each) over the splits, online LSE merge,
// then rmsnorm * sigmoid(gate)
// many splits (> 32): 32 groups of 16 lanes, every group's KPG splits loaded at once (indices clamped, weights
// masked: no guard in front of the loads), an in-warp merge of the two groups of a warp, then 16 warps through smem
template <int KPG>
__global__ void __launch_bounds__(512) combine_wide(CP p) {
  __shared__ float sacc[16][64];
  __shared__ float sm[16], sw[16];
  const int hq = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, g4 = tid >> 4, d4 = tid & 15, wid = tid >> 5;
  const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
  const float4 sig = gate_sig(*reinterpret_cast<const uint2*>(p.qkv + tok * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4));
  const int L = p.L, M = 8 * L, NS = p.nsplit;
  const int b = tok / L, j = tok - b * L, h = hq >> 3;
  const long row0 = ((long)(b * p.HKV + h) * NS) * M + j * 8 + (hq & 7);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float l[KPG]; float4 o[KPG];
#pragma unroll
  for (int k = 0; k < KPG; k++) {
    const int s = min(g4 + 32 * k, NS - 1);
    l[k] = __ldcg(p.lp + row0 + (long)s * M);
    o[k] = __ldcg(reinterpret_cast<const float4*>(p.op + (row0 + (long)s * M) * 64 + 4 * d4));
  }
#pragma unroll
  for (int k = 0; k < KPG; k++) if (g4 + 32 * k >= NS) l[k] = -INFINITY;
  float m = l[0];
#pragma unroll
  for (int k = 1; k < KPG; k++) m = fmaxf(m, l[k]);
  float ws = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < KPG; k++) {
    const float w = l[k] > -INFINITY ? ex2(l[k] - m) : 0.f;
    acc.x = fmaf(w, o[k].x, acc.x); acc.y = fmaf(w, o[k].y, acc.y); acc.z = fmaf(w, o[k].z, acc.z); acc.w = fmaf(w, o[k].w, acc.w);
    ws += w;
  }
  {  // the warp's two groups
    const float m2 = __shfl_xor_sync(0xffffffff, m, 16), ws2 = __shfl_xor_sync(0xffffffff, ws, 16);
    const float ax = __shfl_xor_sync(0xffffffff, acc.x, 16), ay = __shfl_xor_sync(0xffffffff, acc.y, 16);
    const float az = __shfl_xor_sync(0xffffffff, acc.z, 16), aw = __shfl_xor_sync(0xffffffff, acc.w, 16);
    const float mn = fmaxf(m, m2);
    const float f1 = m > -INFINITY ? ex2(m - mn) : 0.f, f2 = m2 > -INFINITY ? ex2(m2 - mn) : 0.f;
    acc.x = acc.x * f1 + ax * f2; acc.y = acc.y * f1 + ay * f2; acc.z = acc.z * f1 + az * f2; acc.w = acc.w * f1 + aw * f2;
    ws = ws * f1 + ws2 * f2; m = mn;
  }
  if ((tid & 31) < 16) {
    *reinterpret_cast<float4*>(&sacc[wid][4 * d4]) = acc;
    if (d4 == 0) { sm[wid] = m; sw[wid] = ws; }
  }
  __syncthreads();
  if (tid >= 16) return;
  float mm = sm[0];
#pragma unroll
  for (int g = 1; g < 16; g++) mm = fmaxf(mm, sm[g]);
  float a[4] = {0.f, 0.f, 0.f, 0.f}, wt = 0.f;
#pragma unroll
  for (int g = 0; g < 16; g++) {
    const float f = sm[g] > -INFINITY ? ex2(sm[g] - mm) : 0.f;
    wt += f * sw[g];
    const float4 v = *reinterpret_cast<const float4*>(&sacc[g][4 * d4]);
    a[0] += f * v.x; a[1] += f * v.y; a[2] += f * v.z; a[3] += f * v.w;
  }
  const float iw = __fdividef(1.f, wt);
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) { a[k] *= iw; ss += a[k] * a[k]; }
#pragma unroll
  for (int k2 = 8; k2 > 0; k2 >>= 1) ss += __shfl_xor_sync(0x0000ffff, ss, k2);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 r0 = __floats2bfloat162_rn(a[0] * rr * sig.x, a[1] * rr * sig.y);
  __nv_bfloat162 r1 = __floats2bfloat162_rn(a[2] * rr * sig.z, a[3] * rr * sig.w);
  uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&r0); ov.y = *reinterpret_cast<uint32_t*>(&r1);
  *reinterpret_cast<uint2*>(p.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
}

template <int NG>
__global__ void __launch_bounds__(NG * 16) combine_kernel(CP p) {
  __shared__ float sacc[NG][64];
  __shared__ float sm[NG], sw[NG];
  const int hq = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, g4 = tid >> 4, d4 = tid & 15;
  const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
  const float4 sig = gate_sig(*reinterpret_cast<const uint2*>(p.qkv + tok * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4));
  const int L = p.L, M = 8 * L, NS = p.nsplit;
  const int b = tok / L, j = tok - b * L, h = hq >> 3;
  const long row0 = ((long)(b * p.HKV + h) * NS) * M + j * 8 + (hq & 7);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float m = -INFINITY, ws = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s0 = g4; s0 < NS; s0 += 4 * NG) {
    float l[4]; float4 o[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int s = s0 + k * NG;
      if (s < NS) { l[k] = __ldcg(p.lp + row0 + (long)s * M); o[k] = __ldcg(reinterpret_cast<const float4*>(p.op + (row0 + (long)s * M) * 64 + 4 * d4)); }
      else { l[k] = -INFINITY; o[k] = make_float4(0.f, 0.f, 0.f, 0.f); }
    }
    const float mn = fmaxf(fmaxf(m, fmaxf(l[0], l[1])), fmaxf(l[2], l[3]));
    if (mn > -INFINITY) {
      const float sc = ex2(m - mn);
      acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc; ws *= sc; m = mn;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float w = ex2(l[k] - mn);
        acc.x = fmaf(w, o[k].x, acc.x); acc.y = fmaf(w, o[k].y, acc.y); acc.z = fmaf(w, o[k].z, acc.z); acc.w = fmaf(w, o[k].w, acc.w);
        ws += w;
      }
    }
  }
  *reinterpret_cast<float4*>(&sacc[g4][4 * d4]) = acc;
  if (d4 == 0) { sm[g4] = m; sw[g4] = ws; }
  __syncthreads();
  if (tid >= 16) return;
  float mm = -INFINITY;
#pragma unroll
  for (int g = 0; g < NG; g++) mm = fmaxf(mm, sm[g]);
  float a[4] = {0.f, 0.f, 0.f, 0.f}, wt = 0.f;
#pragma unroll
  for (int g = 0; g < NG; g++) {
    const float f = sm[g] > -INFINITY ? ex2(sm[g] - mm) : 0.f;
    wt += f * sw[g];
#pragma unroll
    for (int k = 0; k < 4; k++) a[k] += f * sacc[g][4 * d4 + k];
  }
  const float iw = __fdividef(1.f, wt);
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) { a[k] *= iw; ss += a[k] * a[k]; }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0x0000ffff, ss, o);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 r0 = __floats2bfloat162_rn(a[0] * rr * sig.x, a[1] * rr * sig.y);
  __nv_bfloat162 r1 = __floats2bfloat162_rn(a[2] * rr * sig.z, a[3] * rr * sig.w);
  uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&r0); ov.y = *reinterpret_cast<uint32_t*>(&r1);
  *reinterpret_cast<uint2*>(p.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
}

// few splits (<= 8): 16 threads per (token, query head) row, 8 rows per CTA, every split's loads in flight
__global__ void __launch_bounds__(128) combine_small(CP p) {
  const int tid = threadIdx.x, d4 = tid & 15;
  const int row = blockIdx.x * 8 + (tid >> 4);
  const int L = p.L, M = 8 * L, NS = p.nsplit;
  const bool on = row < p.B * L * p.HQ;
  const int tok = on ? row / p.HQ : 0, hq = on ? row - tok * p.HQ : 0;
  const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
  const float4 sig = gate_sig(*reinterpret_cast<const uint2*>(p.qkv + tok * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4));
  const int b = tok / L, j = tok - b * L, h = hq >> 3;
  const long row0 = ((long)(b * p.HKV + h) * NS) * M + j * 8 + (hq & 7);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float l[8];
  float4 o[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (s < NS) { l[s] = p.lp[row0 + (long)s * M]; o[s] = *reinterpret_cast<const float4*>(p.op + (row0 + (long)s * M) * 64 + 4 * d4); }
    else { l[s] = -INFINITY; o[s] = make_float4(0.f, 0.f, 0.f, 0.f); }
  }
  float mx = l[0];
#pragma unroll
  for (int s = 1; s < 8; s++) mx = fmaxf(mx, l[s]);
  float ws = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const float w = l[s] > -INFINITY ? ex2(l[s] - mx) : 0.f;
    ws += w; a0 = fmaf(w, o[s].x, a0); a1 = fmaf(w, o[s].y, a1); a2 = fmaf(w, o[s].z, a2); a3 = fmaf(w, o[s].w, a3);
  }
  const float iw = __fdividef(1.f, ws);
  a0 *= iw; a1 *= iw; a2 *= iw; a3 *= iw;
  float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
  for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 r0 = __floats2bfloat162_rn(a0 * rr * sig.x, a1 * rr * sig.y);
  __nv_bfloat162 r1 = __floats2bfloat162_rn(a2 * rr * sig.z, a3 * rr * sig.w);
  uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&r0); ov.y = *reinterpret_cast<uint32_t*>(&r1);
  if (on) *reinterpret_cast<uint2*>(p.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
}

template <bool DEC, bool ROPE, bool PG1 = false> static void setup_attr() {
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(attn_kernel<DEC, ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, ASMEM);
    cudaFuncSetAttribute(attn_kernel<DEC, ROPE, PG1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    set = true;
  }
}

template <bool ROPE, bool PG1> static void setup_wg() {
  static bool set = false;
  if (!set) {
    cudaFuncSetAttribute(wg_kernel<ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, WSMEM);
    set = true;
  }
}
#define FV_UNR 2
#ifndef FV_BF
#define FV_BF 1   // aD3 bf16 fv merge partials; 0 = kill switch
#endif
#ifndef FV_SX
#define FV_SX 1   // aD3 fv P exps by the pD2 SCHR=2 f16x2 direct-e4m3 form; 0 = kill switch (AX2 split)
#endif
#ifndef FV_FPA
#define FV_FPA 1   // aD3 fast fv prologue (EP/NC/KL); 0 = kill switch
#endif
#define FV_NIF 0
#define FV_SEGK 600
#define FV_COOP 1
// ---------------- vA fv: full-layer verify (q_len 8), flat key partition, 2 CTAs/SM ----------------
// Flat q_len-8 path:
//   384 threads = 2 consumer warpgroups (one per KV head of the pair, M = 64 rows = 8 tokens x 8 heads) + 1 producer
//   warpgroup (setmaxnreg 32 / 104); grid = (2 CTAs/SM x SMs) / pairs, CTA c takes keys [cT/G, (c+1)T/G) of all requests'
//   keys laid end to end (segments = the requests it touches); producers gather whole 128-B K/V cache rows (cp.async,
//   SW128) into a 4-stage ring handed over with mbarriers (the ring continues across segments); consumers: e4m3 q in
//   smem (SS FP8 QK^T wgmma), V -> FP8 V^T (+ ones rows: the PV wgmma also gives the row sums), RS FP8 PV wgmma;
//   each segment's partial is red.added into the request's fp32 workspace rows at a fixed reference (vA_amerge
//   convention); the last CTA of a request finishes rmsnorm * sigmoid(gate) and re-zeroes the rows.
#ifndef FV_LONLY
#define FV_LONLY 0
#endif
#ifndef FV_LAZY
#define FV_LAZY 1
#endif
#ifndef FV_LZOFF
#define FV_LZOFF 0.f
#endif
#ifndef FV_LATESYNC
#define FV_LATESYNC 1
#endif
#ifndef FV_NOMERGE
#define FV_NOMERGE 0
#endif
#ifndef FV_NOPV
#define FV_NOPV 0
#endif
#ifndef FV_NOTR
#define FV_NOTR 0
#endif
#ifndef FV_NOQK
#define FV_NOQK 0
#endif
#ifndef FV_RED4
#define FV_RED4 1
#endif
#ifndef FV_NORED
#define FV_NORED 0
#endif
#ifndef FV_NOFIN
#define FV_NOFIN 0
#endif
#ifndef FV_PVASYNC
#define FV_PVASYNC 1
#endif
#ifndef FV_PREG
#define FV_PREG 56
#endif
#ifndef FV_CREG
#define FV_CREG 104
#endif
#define FV_NT 640
#define FV_HNT 320
#define FV_ST 4
#define FV_MAXSEG 64
#define FV_OK 0
#define FV_OV (FV_ST * 8192)
#define FV_OVT (2 * FV_ST * 8192)
#define FV_OQ (FV_OVT + 4 * 4608)
#define FV_OSTK (FV_OQ + 8192)
#define FV_OSTV (FV_OSTK + 1024)
#define FV_OMB (FV_OSTV + 1024)
#define FV_OSEG (FV_OMB + 64)
#define FV_OCUM (FV_OSEG + FV_MAXSEG * 16)
#define FV_OMISC (FV_OCUM + (FV_MAXSEG + 2) * 4)
#define FV_SMEM (FV_OMISC + 64)
#define FV_HS ((FV_SMEM + 1023) & ~1023)
#define FV_SMEM2 (2 * FV_HS)

#ifndef FV_DBG
#define FV_DBG 0
#endif
__device__ __forceinline__ float fv_ex2b(float sv, float ssc, float md) {   // 2^(s ssc - off), md = 1.5 2^17 - off, x >= -24
  const float v = fmaxf(fmaf(sv, ssc, md), 196584.f);
  return __uint_as_float(__float_as_uint(v) * 131072u + (0x3F800000u - 361140u));
}
__device__ __forceinline__ uint32_t vr_sx2nc(float a, float b, float A8, float C8) {   // tA NC: fv_sx2 without the 126 clamp
  uint32_t v; asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(fmaf(b, A8, C8)), "f"(fmaf(a, A8, C8)));
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
  return v;
}
__device__ __forceinline__ uint32_t fv_sx2m(float a, float b, float A8, float C8, uint32_t& mx) {   // tA HS: no clamp, max tracked
  uint32_t v; asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(fmaf(b, A8, C8)), "f"(fmaf(a, A8, C8)));
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
  asm("max.f16x2 %0, %0, %1;" : "+r"(mx) : "r"(v));
  return v;
}
__device__ __forceinline__ uint32_t fv_sx2(float a, float b, float A8, float C8) {   // e4m3 bits of 2^x(a) in byte 0, 2^x(b) in byte 2
  uint32_t v; asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(fmaf(b, A8, C8)), "f"(fmaf(a, A8, C8)));
  asm("min.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x57E057E0u));   // u <= 126 (0x7E: a lazy-offset overflow still shows as byte > 0x78)
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));   // + 1024: the f16 grid is the integer grid = e4m3 grid
  return v;
}
__device__ __forceinline__ uint32_t fv_e2x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ unsigned long long g_fvdbg[1024 * 16];
#define FV_ST_(k) do { if (FV_DBG && threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); g_fvdbg[(blockIdx.z * gridDim.x + blockIdx.x) * 16 + (k)] = _t; } } while (0)
__device__ __forceinline__ void fv_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n FV_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 1000000;\n @!p bra FV_W;\n}"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void fv_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }


#ifndef FV_SEGK
#define FV_SEGK 0
#endif
#ifndef FV_W0
#define FV_W0 1024   // key weight (/1024) of the first-dispatched half of the grid (it wins the warp schedulers on its SM)
#endif
// CTA c's first key: T * W(c) / W(Ge), W(c) = w0 * min(c, H) + w1 * max(0, c - H), H = Ge / 2; uneven weights only when
// every share keeps >= 1 key (T >= 4 Ge), so every CTA range is non-empty
__device__ __forceinline__ int fv_bnd(int c, long long T, int Ge) {
  const bool unev = FV_W0 != 1024 && T >= 4LL * Ge;
  const int w0 = unev ? FV_W0 : 1024, w1 = unev ? 2048 - FV_W0 : 1024, H = Ge >> 1;
  const long long Wc = (long long)w0 * min(c, H) + (long long)w1 * max(0, c - H);
  const long long Wt = (long long)w0 * H + (long long)w1 * (Ge - H);
  return (int)((T * Wc) / Wt);
}
// the CTA holding key X: the largest c < Ge with fv_bnd(c) <= X
__device__ __forceinline__ int fv_owner(int X, long long T, int Ge) {
  int lo = 0, hi = Ge - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (fv_bnd(mid, T, Ge) <= X) lo = mid; else hi = mid - 1; }
  return lo;
}
#ifndef FV_NIQ
#define FV_NIQ 0
#endif
#ifndef FV_NIF
#define FV_NIF 1
#endif
#define FV_NIQA __attribute__((noinline)) __noinline__
#undef FV_NIQA
#if FV_NIQ
#define FV_NIQA __noinline__
#else
#define FV_NIQA __forceinline__
#endif
#if FV_NIF
#define FV_NIFA __noinline__
#else
#define FV_NIFA __forceinline__
#endif
#ifndef FV_YIELD
#define FV_YIELD 0
#endif
#ifndef FV_PATCHNI
#define FV_PATCHNI 1
#endif
#ifndef FV_UNR
#define FV_UNR 1
#endif
__device__ __noinline__ void fv_patch(uint8_t* smem, int t0, int seq, int e0, int wt, int h, int st) {
  const int nlo = max(t0, seq), nhi = min(t0 + 64, e0);
  if (wt < (nhi - nlo) * 8) {
    const int pos = nlo + (wt >> 3), cc = (wt >> 1) & 3, kv = wt & 1, rr = pos - t0, chh = 4 * h + cc;
    const uint4 v = *reinterpret_cast<const uint4*>(smem + (kv ? FV_OSTV : FV_OSTK) + (pos - seq) * 128 + chh * 16);
    *reinterpret_cast<uint4*>(smem + (kv ? FV_OV : FV_OK) + st * 8192 + swz(rr, chh)) = v;
  }
}
// q of request b, head h: rmsnorm, e4m3 (unit-RMS; scores scaled after QK^T), SW64 K-major rows 8j + head (out of line)
__device__ FV_NIQA void fv_qbuild(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int mt, const int r, const int c) {
  constexpr int L = 8;
  const int QS = (2 * p.HQ + 2 * p.HKV) * 64;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int j = 2 * mt + hh;
      const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + (kvh * 8 + r) * 64 + 4 * c;
      float x[16];
#pragma unroll
      for (int qq = 0; qq < 4; qq++) bf4(ld8(src + 16 * qq), x + 4 * qq);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const int row = 16 * mt + r + 8 * hh;
      uint8_t* qrow = smem + FV_OQ + h * 4096 + row * 64 + 4 * c;
#pragma unroll
      for (int qq = 0; qq < 4; qq++)
        *reinterpret_cast<uint32_t*>(qrow + ((qq ^ ((row >> 1) & 3)) << 4)) =
            fp8x4(x[4 * qq] * rinv, x[4 * qq + 1] * rinv, x[4 * qq + 2] * rinv, x[4 * qq + 3] * rinv);
    }
}
// the block's new keys / values of head h -> the stash (and, by the CTA holding the last key, the cache) (out of line)
__device__ FV_NIQA void fv_stash(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int wt, const bool wcache,
                                      const float ksc, const float vsc) {
  constexpr int L = 8;
  const int QS = (2 * p.HQ + 2 * p.HKV) * 64, HKV = p.HKV, ROWB = HKV * 64;
    if (wt < 64) {
      const int tok = wt >> 3, part = wt & 7;
      const long tb = (long)(b * L + tok) * QS;
      float x[8], y[8];
      bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * part), x);
      bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * part), y);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const float ik = rinv / ksc, iv = 1.f / vsc;
      uint2 nk, nv;
      nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
      nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
      *reinterpret_cast<uint2*>(smem + FV_OSTK + tok * 128 + h * 64 + 8 * part) = nk;
      *reinterpret_cast<uint2*>(smem + FV_OSTV + tok * 128 + h * 64 + 8 * part) = nv;
      if (wcache) {   // the CTA holding the request's last key writes the new rows to the cache (nobody reads them)
        const long off = (long)p.cloc[b * L + tok] * ROWB + kvh * 64 + 8 * part;
        *reinterpret_cast<uint2*>(p.kc + off) = nk;
        *reinterpret_cast<uint2*>(p.vc + off) = nv;
      }
    }
}
// the last CTA of request b: rmsnorm(acc / l) * sigmoid(gate) -> out, re-zero the workspace rows (out of line: keeps the
// hot loop's codegen independent of the epilogue)
__device__ FV_NIFA void fv_fin(const P& p, const SP& sp, const int b, const int hp, const int grp, const int tid) {
  constexpr int L = 8, M = 64;
  const int HKV = p.HKV, QS = (2 * p.HQ + 2 * HKV) * 64;
  float* acc = p.op + (long)grp * (2 * M) * 64;
  float* lac = p.lp + (long)grp * (2 * M);
      if (tid == 0) reinterpret_cast<int*>(sp.cnt)[grp] = 0;
      __threadfence();
      const int d4 = tid & 15;
#pragma unroll
      for (int rr = tid >> 4; rr < 2 * M; rr += 16) {
        float4 a = __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4));
        const float lv = __ldcg(lac + rr);
        const int h2 = rr / M, mm = rr - h2 * M, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * L + j;
        const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
        const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
        a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
        float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
        for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float4 sg2 = gate_sig(graw);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg2.x, a.y * rs * sg2.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg2.z, a.w * rs * sg2.w);
        uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
        __stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
        if (d4 == 0) __stcg(lac + rr, 0.f);
      }
    }
#ifndef FV_COOP
#define FV_COOP 0
#endif
#define FV_GCNT 4000   // sp.cnt[4000 + 2 hp] arrivals, [4001 + 2 hp] epoch (the per-request tickets use cnt[grp], grp < 2048)
// FV_COOP: once every CTA of KV pair hp has merged all its segments (a
// pair-wide barrier: arrival counter reset by the last arriver, which then bumps an epoch the others wait on; the grid
// is exactly the resident CTAs), each CTA finalizes its own slice of the pair's B * 128 rows (no per-request tickets)
__device__ __forceinline__ void fv_fin_coop(const P& p, const SP& sp, const int B, const int hp, const int tid, const int ep, const int fvh) {
  constexpr int L = 8, M = 64;
  const int HKV = p.HKV, QS = (2 * p.HQ + 2 * HKV) * 64, pairs = HKV >> 1;
  const int G = 2 * gridDim.x, cta = 2 * blockIdx.x + fvh;
  int* gc = reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 4 * hp;   // bP FB: [ep & 1] arrivals of this launch, [2] epoch
  const int rows_ = B * 2 * M, R_ = (rows_ + G - 1) / G, rlo_ = cta * R_, rhi_ = min(rows_, rlo_ + R_);
  uint2 gpre = make_uint2(0u, 0u);   // bP FB-G: the first finalize row's gate words, loaded before the barrier (graph input)
  {
    const int rg = rlo_ + (tid >> 4), d4 = tid & 15;
    if (rg < rhi_) {
      const int b = rg >> 7, rr = rg & 127, mm = rr & 63, hq = (hp * 2 + (rr >> 6)) * 8 + (mm & 7), tok = b * L + (mm >> 3);
      gpre = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
    }
  }
  fv_bar(3 + 3 * fvh, 256);   // every consumer thread's reds issued
  if (tid == 0) {   // bP FB: release-add, then poll the counter itself (no last-arriver epoch hop); the bar above + release
                    // order every consumer's reds before the arrival (cumulativity, as L23)
    int* cc = gc + (ep & 1);
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cc) : "memory");
    int v;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cc) : "memory");
      if (v >= G) break;
      __nanosleep(32);
    }
    gc[2] = ep + 1;          // idempotent (every CTA writes the same value); read only by the next launch's prologue
    gc[(ep + 1) & 1] = 0;    // the next launch's counter (this launch's stays at G until the launch after next resets it)
  }
  fv_bar(3 + 3 * fvh, 256);
  const int rows = B * 2 * M, R = (rows + G - 1) / G;
  const int r_lo = cta * R, r_hi = min(rows, r_lo + R);
  const int d4 = tid & 15;
  for (int rb = r_lo; rb < r_hi; rb += 16) {   // (trip count uniform over the CTA: the shuffles below)
    const int rg = rb + (tid >> 4);
    const bool act = rg < r_hi;
    const int b = act ? rg >> 7 : 0, rr = rg & 127, grp = b * pairs + hp;
    float* acc = p.op + (long)grp * (2 * M) * 64;
    float* lac = p.lp + (long)grp * (2 * M);
    const int h2 = rr >> 6, mm = rr & 63, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * L + j;
#if FV_BF
    __nv_bfloat16* accb = reinterpret_cast<__nv_bfloat16*>(p.op) + (long)grp * (2 * M) * 64 + (long)rr * 64 + 4 * d4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act) { const uint2 u_ = __ldcg(reinterpret_cast<const uint2*>(accb)); const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_.x)), f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_.y)); a = make_float4(f0.x, f0.y, f1.x, f1.y); }
#else
    float4 a = act ? __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#endif
    const float lv = act ? __ldcg(lac + rr) : 0.f;
    const uint2 graw = (rb == r_lo) ? gpre : (act ? *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4) : make_uint2(0u, 0u));
    const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
    a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
    for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float4 sg2 = gate_sig(graw);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg2.x, a.y * rs * sg2.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg2.z, a.w * rs * sg2.w);
    uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
    if (act) {
      *reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
#if FV_BF
      __stcg(reinterpret_cast<uint2*>(accb), make_uint2(0u, 0u));
#else
      __stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
#endif
      if (d4 == 0) __stcg(lac + rr, 0.f);
    }
  }
}
template <bool PG1>
__global__ void __launch_bounds__(FV_NT, 1) fv_kernel(P p, SP sp) {
  extern __shared__ __align__(1024) uint8_t fv_smem_raw[];
  const int tid0 = threadIdx.x;
  const int fvh = __shfl_sync(0xffffffffu, tid0 < 512 ? (tid0 >> 8) : ((tid0 - 512) >> 6), 0);   // half (virtual CTA) of this warp (uniform)
  uint8_t* smem = fv_smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(fv_smem_raw) & 1023u)) & 1023u) + fvh * FV_HS;
  const uint32_t sbase = __shfl_sync(0xffffffffu, (uint32_t)__cvta_generic_to_shared(smem), 0);
  const uint32_t mbf = sbase + FV_OMB, mbe = mbf + 8 * FV_ST;
  int* seg = reinterpret_cast<int*>(smem + FV_OSEG);
  int* cum = reinterpret_cast<int*>(smem + FV_OCUM);
  int* misc = reinterpret_cast<int*>(smem + FV_OMISC);
  const int tid = tid0 < 512 ? tid0 - 256 * fvh : 256 + (tid0 - 512 - 64 * fvh), lane = tid & 31;   // virtual thread id
  const int wi = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wgi = wi >> 2;   // 0, 1: consumers (KV head h = wgi), 2: producers
  const int hp = blockIdx.z, G = 2 * gridDim.x, cta = 2 * blockIdx.x + fvh;
  const int B = p.ws;   // (p.ws carries the batch for this kernel)
  constexpr int L = 8;
  const int HKV = p.HKV, ROWB = HKV * 64;

  // ---- prologue: barriers, ones rows of the V^T buffers, the CTA's segment list
  const int kvl0_ = (FV_FPA && wi == 0 && lane < B) ? __ldg(p.kvlen + lane) : 0;   // aD3 KL: the chain root first
  const int ep_ = (FV_FPA && FV_COOP && wi == 0 && lane == 0) ? *reinterpret_cast<volatile int*>(reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 4 * hp + 2) : 0;   // aD3 EP
  FV_ST_(0);
  if (tid == 0) {
    for (int i = 0; i < FV_ST; i++) { mb_init(mbf + 8 * i, 64); mb_init(mbe + 8 * i, 256); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 4 * 128; i += FV_HNT)   // 4 buffers x rows 64..71 (8 x 64 B = 128 words)
    reinterpret_cast<uint32_t*>(smem + FV_OVT + (i >> 7) * 4608 + 4096)[i & 127] = 0x38383838u;
  if (wi == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = (FV_FPA && b0 == 0) ? kvl0_ : (b < B ? __ldg(p.kvlen + b) : 0);
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += t; }
      if (b < B) cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) cum[0] = 0;
    __syncwarp();
    // FV_SEGK: shares are cut in a virtual key space with FV_SEGK keys inserted before every
    // request after the first (a CTA that crosses a request boundary pays a whole extra segment: q staging, pipeline
    // turn, merge), then mapped back to real keys; virtual start of request b = cum[b] + b * SEGK
    const long long T = run + (long long)(B - 1) * FV_SEGK;
    const int Ge = (int)min((long long)G, T);
    // (exact floors of exact rationals via double: the quotients sit >= 1/T away from an integer, far above rounding)
    const double rG = (double)T / (double)Ge;
    int cs = cta < Ge ? (int)floor((double)cta * rG) : 0, ce = cta < Ge ? (int)floor((double)(cta + 1) * rG) : 0;
    if (FV_SEGK > 0) {   // virtual -> real: lo = the last request whose virtual start is <= v; real = min(v - lo S, cum[lo + 1])
      int ns_ = 0, ne_ = 0;
      for (int b0 = 0; b0 < B; b0 += 32) {
        const int b = b0 + lane;
        const int vst = b < B ? cum[b] + b * FV_SEGK : 0x7fffffff;
        ns_ += __popc(__ballot_sync(0xffffffffu, vst <= cs));
        ne_ += __popc(__ballot_sync(0xffffffffu, vst <= ce));
      }
      cs = min(cs - (ns_ - 1) * FV_SEGK, cum[ns_]);
      ce = min(ce - (ne_ - 1) * FV_SEGK, cum[ne_]);
    }
    int ns = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      const bool in = b < B && cum[b + 1] > cs && cum[b] < ce;
      const unsigned m = __ballot_sync(0xffffffffu, in);
      if (in) {
        const int k = ns + __popc(m & ((1u << lane) - 1u));
        if (k < FV_MAXSEG) {
          // contributors of request b: CTAs c with a non-empty range intersecting [cum[b], cum[b + 1])
          seg[4 * k] = b; seg[4 * k + 1] = max(cs, cum[b]) - cum[b]; seg[4 * k + 2] = min(ce, cum[b + 1]) - cum[b];
        }
      }
      ns += __popc(m);
    }
    ns = min(ns, FV_MAXSEG);
    __syncwarp();
    __syncwarp();
    if (!(FV_COOP && FV_FPA)) for (int k = lane; k < ns; k += 32) {   // contributors of request b = the CTAs holding keys cum[b] .. cum[b + 1] - 1
      const int b = seg[4 * k];               // (every range non-empty): owner(X) = ceil((X + 1) Ge / T) - 1
      const double gT = (double)Ge / (double)T;   // (virtual positions: request b's keys sit at cum[b] + b SEGK ..)
      seg[4 * k + 3] = (int)ceil((double)(cum[b + 1] + b * FV_SEGK) * gT) - (int)ceil((double)(cum[b] + b * FV_SEGK + 1) * gT) + 1;
    }
    if (lane == 0) misc[0] = ns;
    if (FV_COOP && lane == 0) misc[2] = FV_FPA ? ep_ : *reinterpret_cast<volatile int*>(reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 4 * hp + 2);
  }
  fence_async();
  __syncthreads();
  const int nseg = misc[0];
  FV_ST_(1); if (FV_DBG && tid == 0) g_fvdbg[(blockIdx.z * gridDim.x + blockIdx.x) * 16 + 15] = nseg;
  const int Ge = min(G, cum[B]);

  if (wgi == 2) {
    // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(FV_PREG));
    const int q = tid - 256, ch = q & 7, r0 = q >> 3;   // 16-B chunk ch of rows r0 + 8k (64 producer threads per half)
    const int pshift = __ffs(p.page) - 1, pmask = p.page - 1;
    const uint8_t* kb = p.kc + hp * 128 + ch * 16;
    const uint8_t* vb = p.vc + hp * 128 + ch * 16;
    uint32_t so[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { const int r = r0 + 8 * k; so[k] = r * 128 + ((ch ^ (r & 7)) << 4); }
    int gt = 0;
    for (int sg = 0; sg < nseg; sg++) {
      const int b = seg[4 * sg], s0 = seg[4 * sg + 1], e0 = seg[4 * sg + 2];
      const int kvl = cum[b + 1] - cum[b], seq = kvl - L, cend = min(e0, seq);
      const int* ptb = p.pt + (long)b * p.pt_stride;
      const int ntl = (e0 - s0 + 63) >> 6;
      int pg[8];
      auto ldpg = [&](int x, int (&d)[8]) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const int pos = s0 + 64 * x + r0 + 8 * k;
          d[k] = (x < ntl && pos < cend) ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : 0;
        }
      };
      ldpg(0, pg);
      for (int x = 0; x < ntl; x++, gt++) {
        int pn[8];
        ldpg(x + 1, pn);
        const int st = gt & (FV_ST - 1);
        if (gt >= FV_ST) fv_wait(mbe + 8 * st, ((gt / FV_ST) - 1) & 1);
        const uint32_t kd = sbase + FV_OK + st * 8192, vd = sbase + FV_OV + st * 8192;
        const int t0 = s0 + 64 * x;
        if (t0 + 64 <= cend) {
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const int pos = t0 + r0 + 8 * k;
            const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
            const size_t ro = (size_t)row * (unsigned)ROWB;
            cp16f(kd + so[k], kb + ro);
            cp16f(vd + so[k], vb + ro);
          }
        } else {
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const int pos = t0 + r0 + 8 * k;
            if (pos < cend) {
              const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
              const size_t ro = (size_t)row * (unsigned)ROWB;
              cp16f(kd + so[k], kb + ro);
              cp16f(vd + so[k], vb + ro);
            } else if (pos >= e0) {   // past the segment: zeros (V must not hold NaN patterns; the scores are masked)
              cp16(kd + so[k], p.kc, 0);
              cp16(vd + so[k], p.vc, 0);
            }   // seq <= pos < e0: the block's new rows, patched in by the consumers
          }
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
#pragma unroll
        for (int k = 0; k < 8; k++) pg[k] = pn[k];
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(FV_CREG));
  const int h = wgi, mt = wi & 3, r = lane >> 2, c = lane & 3, wt = tid & 127;
  const int QS = (2 * p.HQ + 2 * HKV) * 64, kvh = hp * 2 + h;
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float scale = p.sl2 * p.qsf * ksc;
  const float Mref = 64.f * p.qsf * p.sl2;
  const int M = 64;
  // descriptor low words as lane-0 broadcasts (uniform registers); high words are constants
  const uint32_t qlo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + FV_OQ + h * 4096) & 0x3FFFF) >> 4) | 0x10000u, 0);
  const uint32_t klo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + FV_OK + h * 64) & 0x3FFFF) >> 4) | 0x10000u, 0);
  const uint64_t dq0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo, dq1 = dq0 + 2;
  const uint64_t dk0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo, dk1 = dk0 + 2;
  int gt = 0;
  for (int sg = 0; sg < nseg; sg++) {
    // (lane-0 broadcasts: provably warp-uniform, so ptxas can keep them and their address math in uniform registers)
    const int b = __shfl_sync(0xffffffffu, seg[4 * sg], 0), s0 = __shfl_sync(0xffffffffu, seg[4 * sg + 1], 0), e0 = __shfl_sync(0xffffffffu, seg[4 * sg + 2], 0);
    const int kvl = __shfl_sync(0xffffffffu, cum[b + 1] - cum[b], 0), seq = kvl - L;
    const int ntl = (e0 - s0 + 63) >> 6;
    fv_bar(1 + h + 3 * fvh, 128);   // the previous segment's wgmmas / merge reads of this head are done
#if !FV_LONLY
    fv_qbuild(p, smem, b, kvh, h, mt, r, c);
    if (e0 > seq) fv_stash(p, smem, b, kvh, h, wt, e0 == kvl, ksc, vsc);
    fence_async();
    fv_bar(1 + h + 3 * fvh, 128);
#endif
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
    float mrow[2] = {-1e30f, -1e30f}; (void)mrow;
    float off0 = 0.f, off1 = 0.f;
    const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr int FVU = FV_UNR;
#pragma unroll (FVU)
    for (int x = 0; x < ntl; x++, gt++) {
      const int st = gt & (FV_ST - 1);
      fv_wait(mbf + 8 * st, (gt / FV_ST) & 1);
      if (gt == 0) FV_ST_(2);
      if (FV_YIELD > 0 && cta * 2 < Ge) __nanosleep(FV_YIELD);   // the first-dispatched CTA of an SM wins the schedulers
#if FV_LONLY
      mb_arrive(mbe + 8 * st);
      continue;
#else
      const int t0 = s0 + 64 * x;
      if (t0 + 64 > seq && t0 < e0) {   // this head's half of the block's new rows (rare: out of line)
#if FV_PATCHNI
        fv_patch(smem, t0, seq, e0, wt, h, st);
#else
        const int nlo = max(t0, seq), nhi = min(t0 + 64, e0);
        if (wt < (nhi - nlo) * 8) {
          const int pos = nlo + (wt >> 3), cc = (wt >> 1) & 3, kv = wt & 1, rr = pos - t0, chh = 4 * h + cc;
          const uint4 v = *reinterpret_cast<const uint4*>(smem + (kv ? FV_OSTV : FV_OSTK) + (pos - seq) * 128 + chh * 16);
          *reinterpret_cast<uint4*>(smem + (kv ? FV_OV : FV_OK) + st * 8192 + swz(rr, chh)) = v;
        }
#endif
        fence_async();
        fv_bar(1 + h + 3 * fvh, 128);
      }
      float s[32];
      wg_fence();
      if (!FV_NOQK) {
      wg_qks(s, dq0, dk0 + (uint64_t)(st * 512), 0);
      wg_qks(s, dq1, dk1 + (uint64_t)(st * 512), 1);
      } else {
#pragma unroll
        for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
      }
      wg_commit();
      // this head's V (64 keys x 64 dims) -> V^T (72 rows: dims + ones, SW64, keys in P's A-register order); warp mt: keys 16mt..
      const int vbuf = gt & 1;
      {
        const int T = lane, ri = T & 7, mi = T >> 3;
        const uint32_t src = sbase + FV_OV + st * 8192, dst = sbase + FV_OVT + (vbuf * 2 + h) * 4608;
#pragma unroll
        for (int n2 = 0; n2 < (FV_NOTR ? 0 : 2); n2++) {
          const int n = 2 * mt + n2;
          const int kk = 16 * (n >> 1) + 8 * (mi & 1) + ri, chv = 4 * h + 2 * (n & 1) + (mi >> 1);
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src + kk * 128 + ((chv ^ ri) << 4)) : "memory");
          const uint32_t sA = T < 16 ? 0x6420u : 0x7531u, sB = T < 16 ? 0x7531u : 0x6420u;
          const uint32_t w0 = prmt(r0, r1, sA), w1 = prmt(r0, r1, sB), w2 = prmt(r2, r3, sA), w3 = prmt(r2, r3, sB);
          const int d = 16 * (2 * (n & 1) + (mi >> 1)) + 2 * ri + ((mi & 1) ? (ri < 4) : (ri >= 4)), qd = n >> 1;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(dst + (d >> 3) * 512 + (d & 7) * 64 + ((qd ^ ((d >> 1) & 3)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
#if !FV_LATESYNC
      fence_async();
      fv_bar(1 + h + 3 * fvh, 128);
#endif
      wg_wait0();
      fence32(s);
#if FV_PVASYNC
      fence36(o);
#pragma unroll
      for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
#endif
      mb_arrive(mbe + 8 * st);
      const bool interior = (t0 + 64 <= e0) && (t0 + 63 <= seq);
      if (!interior) {
#pragma unroll
        for (int i = 0; i < 32; i++) {
          const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
          const int qpos = hh ? qpos1 : qpos0;
          const int pos = t0 + nt * 8 + 2 * c + e;
          s[i] = (pos < e0 && pos <= qpos) ? s[i] : -INFINITY;
        }
      }
#if FV_LAZY
      // lazy offset: P = 2^(s' - off), off = the segment's first-tile row max; a later score past off + 8
      // shows as an e4m3 byte above 0x78 (P > 256; +0x07 per byte sets bit 7, P >= 0 so no carries): then (rare) the
      // offsets move to the row maxima, the state is rescaled and P repacked
      uint32_t tA_mx[2] = {0u, 0u};
      auto packp = [&]() {
        tA_mx[0] = 0u; tA_mx[1] = 0u;
#pragma unroll
        for (int kb2 = 0; kb2 < 2; kb2++)
#pragma unroll
          for (int hi = 0; hi < 2; hi++)
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
              const int n0 = 4 * kb2 + 2 * hi; const float of = hr ? off1 : off0, mdo = 196608.f - of, sc8 = 8.f * scale, c8o = 55.625f - 8.f * of; (void)mdo; (void)sc8; (void)c8o;
              
#if FV_SX
              pa[kb2][2 * hi + hr] = prmt(fv_sx2m(s[4 * n0 + 2 * hr], s[4 * n0 + 2 * hr + 1], sc8, c8o, tA_mx[hr]),
                                           fv_sx2m(s[4 * (n0 + 1) + 2 * hr], s[4 * (n0 + 1) + 2 * hr + 1], sc8, c8o, tA_mx[hr]), 0x6420u);
#else
              pa[kb2][2 * hi + hr] = fp8x4(fv_ex2b(s[4 * n0 + 2 * hr], scale, mdo), fv_ex2b(s[4 * n0 + 2 * hr + 1], scale, mdo),
                                           ex2(fmaf(s[4 * (n0 + 1) + 2 * hr], scale, -of)), ex2(fmaf(s[4 * (n0 + 1) + 2 * hr + 1], scale, -of)));
#endif
             
            }
      };
      auto rowmax = [&](float& m0, float& m1) {
        m0 = -INFINITY; m1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) { m0 = fmaxf(m0, fmaxf(s[4 * nt], s[4 * nt + 1])); m1 = fmaxf(m1, fmaxf(s[4 * nt + 2], s[4 * nt + 3])); }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        m0 *= scale; m1 *= scale;
      };
      if (x == 0) {
        float m0, m1; rowmax(m0, m1);
        off0 = m0 == -INFINITY ? 0.f : m0 - FV_LZOFF; off1 = m1 == -INFINITY ? 0.f : m1 - FV_LZOFF;
        packp();
      } else {
        packp();
        uint32_t tA_m; asm("max.f16x2 %0, %1, %2;" : "=r"(tA_m) : "r"(tA_mx[0]), "r"(tA_mx[1]));
        int ov; asm("{ .reg .pred a, b; setp.gt.f16x2 a|b, %1, %2; or.pred a, a, b; selp.s32 %0, 1, 0, a; }" : "=r"(ov) : "r"(tA_m), "r"(0x64796479u));
        if (__any_sync(0xffffffffu, ov != 0)) {
          float m0, m1; rowmax(m0, m1);
          const float n0 = fmaxf(m0, off0), n1 = fmaxf(m1, off1);
          const float al0 = ex2(off0 - n0), al1 = ex2(off1 - n1);
#pragma unroll
          for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
          off0 = n0; off1 = n1;
          packp();
        }
      }
#else
      float al0, al1;
      {
        float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) { m0 = fmaxf(m0, fmaxf(s[4 * nt], s[4 * nt + 1])); m1 = fmaxf(m1, fmaxf(s[4 * nt + 2], s[4 * nt + 3])); }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        const float mn0 = fmaxf(mrow[0], m0 * scale), mn1 = fmaxf(mrow[1], m1 * scale);
        al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
        mrow[0] = mn0; mrow[1] = mn1;
        off0 = mn0 - 8.f; off1 = mn1 - 8.f;
        float pf[32];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
          pf[4 * nt] = ex2(fmaf(s[4 * nt], scale, -off0)); pf[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], scale, -off0));
          pf[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], scale, -off1)); pf[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], scale, -off1));
        }
#pragma unroll
        for (int kb2 = 0; kb2 < 2; kb2++)
#pragma unroll
          for (int hi = 0; hi < 2; hi++)
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
              const int n0 = 4 * kb2 + 2 * hi;
              pa[kb2][2 * hi + hr] = fp8x4(pf[4 * n0 + 2 * hr], pf[4 * n0 + 2 * hr + 1], pf[4 * (n0 + 1) + 2 * hr], pf[4 * (n0 + 1) + 2 * hr + 1]);
            }
      }
      if (__any_sync(0xffffffffu, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
        for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
      }
#endif
#if FV_LATESYNC
      fence_async();
      fv_bar(1 + h + 3 * fvh, 128);   // every warp's V^T of this tile written
#endif
      fence36(o);
      const uint64_t dv = mkdesc64(sbase + FV_OVT + (vbuf * 2 + h) * 4608);
      wg_fence();
      if (!FV_NOPV) {
      wg_pv72f8(o, pa[0], dv, 1);
      wg_pv72f8(o, pa[1], dv + 2, 1);
      }
      wg_commit();
#if !FV_PVASYNC
      wg_wait0();
      fence36(o);
#pragma unroll
      for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
#endif
#endif
    }
    FV_ST_(3 + (sg ? 3 : 0));
#if FV_PVASYNC && !FV_LONLY
    wg_wait0();   // the segment's last PV
    fence36(o);
#pragma unroll
    for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
#endif
#if !FV_LONLY && !FV_NOMERGE
    // -- merge this segment's partial into request b's workspace rows (fixed reference 2^Mref)
    const int grp = b * (HKV >> 1) + hp;
    float* acc = p.op + (long)grp * (2 * M) * 64;
    float* lac = p.lp + (long)grp * (2 * M);
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const float l = o[32 + 2 * hh];
      const int row = h * M + 16 * mt + r + 8 * hh;
#if FV_BF
      {   // aD3 FV_BF: bf16 partials, quad transpose (all lanes shuffle; only rows with l > 0 add)
        const bool lv_ = l > 0.f;
        const float w = lv_ ? ex2((hh ? off1 : off0) + __log2f(l) - Mref) : 0.f, f = lv_ ? w * vsc / l : 0.f;
        uint32_t Wd[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) { __nv_bfloat162 h_ = __floats2bfloat162_rn(o[4 * t + 2 * hh] * f, o[4 * t + 2 * hh + 1] * f); Wd[t] = *reinterpret_cast<uint32_t*>(&h_); }
        const bool hi2 = (c & 2) != 0, hi1 = (c & 1) != 0;
        __nv_bfloat16* arb = reinterpret_cast<__nv_bfloat16*>(p.op) + (long)grp * (2 * M) * 64 + (long)row * 64;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
          const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);
          const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
          const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
          if (lv_ && !FV_NORED) asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(arb + 8 * (4 * blk + c)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
        if (lv_ && c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
      }
      if (false) {
        const float lse = 0.f, w = 0.f, f = 0.f; float* ar = acc; (void)lse; (void)ar;
#else
      if (l > 0.f) {
        const float lse = (hh ? off1 : off0) + __log2f(l);
        const float w = ex2(lse - Mref), f = w * vsc / l;
        float* ar = acc + (long)row * 64 + 2 * c; (void)ar;
#endif
#if FV_RED4
        // 16-byte reds (half the L2 atomic operations): lane pairs (c, c ^ 1) swap halves so each lane holds 4
        // consecutive dims (even c: n-tiles nd even, odd c: nd odd)
        const bool odd = c & 1;
#pragma unroll
        for (int nd = 0; nd < 8; nd += 2) {
          const float a0 = o[4 * nd + 2 * hh] * f, a1 = o[4 * nd + 2 * hh + 1] * f;
          const float b0 = o[4 * nd + 4 + 2 * hh] * f, b1 = o[4 * nd + 4 + 2 * hh + 1] * f;
          const float x0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : b0, 1), x1 = __shfl_xor_sync(0xffffffffu, odd ? a1 : b1, 1);
          if (!FV_NORED)
          asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(acc + (long)row * 64 + 8 * (nd + (odd ? 1 : 0)) + 4 * (c >> 1)),
                       "f"(odd ? x0 : a0), "f"(odd ? x1 : a1), "f"(odd ? b0 : x0), "f"(odd ? b1 : x1) : "memory");
        }
#else
#pragma unroll
        for (int nd = 0; nd < 8; nd++)
          if (!FV_NORED)
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(ar + 8 * nd), "f"(o[4 * nd + 2 * hh] * f), "f"(o[4 * nd + 2 * hh + 1] * f) : "memory");
#endif
        if (c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
      }
    }
#if !FV_COOP
    fv_bar(3 + 3 * fvh, 256);
    if (tid == 0) { __threadfence(); misc[1] = atomicAdd(reinterpret_cast<int*>(sp.cnt) + grp, 1) + 1 == seg[4 * sg + 3]; }
    fv_bar(3 + 3 * fvh, 256);
    FV_ST_(4 + (sg ? 3 : 0));
    if (misc[1]) fv_fin(p, sp, b, hp, grp, tid);
#endif
#endif
  }
#if FV_COOP && !FV_LONLY && !FV_NOMERGE
  fv_fin_coop(p, sp, B, hp, tid, misc[2], fvh);
  FV_ST_(4);
#endif
}
template <bool PG1> static void setup_fv() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(fv_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, FV_SMEM2 + 1024); set = true; }
}
void fv_dbg(long dst) { cudaMemcpyFromSymbol((void*)dst, g_fvdbg, sizeof(g_fvdbg)); }
int fv_occupancy() {
  int n = 0; setup_fv<true>();
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fv_kernel<true>, FV_NT, FV_SMEM2 + 1024);
  return 2 * n;   // virtual CTAs (2 per real CTA)
}


#define CF_UNR 1   // tA cUNR1 (ae76eacf)
#ifndef CF_BF
#define CF_BF 1   // aD3 bf16 fv merge partials; 0 = kill switch
#endif
#ifndef CF_SX
#define CF_SX 1   // aD3 fv P exps by the pD2 SCHR=2 f16x2 direct-e4m3 form; 0 = kill switch (AX2 split)
#endif
#ifndef CF_FPA
#define CF_FPA 1   // aD3 fast fv prologue (EP/NC/KL); 0 = kill switch
#endif
#define CF_NIF 0
#define CF_SEGK 600
#define CF_COOP 1
// ---------------- vA fv: full-layer verify (q_len 8), flat key partition, 2 CTAs/SM ----------------
// Flat q_len-8 path:
//   384 threads = 2 consumer warpgroups (one per KV head of the pair, M = 64 rows = 8 tokens x 8 heads) + 1 producer
//   warpgroup (setmaxnreg 32 / 104); grid = (2 CTAs/SM x SMs) / pairs, CTA c takes keys [cT/G, (c+1)T/G) of all requests'
//   keys laid end to end (segments = the requests it touches); producers gather whole 128-B K/V cache rows (cp.async,
//   SW128) into a 4-stage ring handed over with mbarriers (the ring continues across segments); consumers: e4m3 q in
//   smem (SS FP8 QK^T wgmma), V -> FP8 V^T (+ ones rows: the PV wgmma also gives the row sums), RS FP8 PV wgmma;
//   each segment's partial is red.added into the request's fp32 workspace rows at a fixed reference (vA_amerge
//   convention); the last CTA of a request finishes rmsnorm * sigmoid(gate) and re-zeroes the rows.
#ifndef CF_LONLY
#define CF_LONLY 0
#endif
#ifndef CF_LAZY
#define CF_LAZY 1
#endif
#ifndef CF_LZOFF
#define CF_LZOFF 0.f
#endif
#ifndef CF_LATESYNC
#define CF_LATESYNC 1
#endif
#ifndef CF_NOMERGE
#define CF_NOMERGE 0
#endif
#ifndef CF_NOPV
#define CF_NOPV 0
#endif
#ifndef CF_NOTR
#define CF_NOTR 0
#endif
#ifndef CF_NOQK
#define CF_NOQK 0
#endif
#ifndef CF_RED4
#define CF_RED4 1
#endif
#ifndef CF_NORED
#define CF_NORED 0
#endif
#ifndef CF_NOFIN
#define CF_NOFIN 0
#endif
#ifndef CF_PVASYNC
#define CF_PVASYNC 1
#endif
#ifndef CF_PREG
#define CF_PREG 56
#endif
#ifndef CF_CREG
#define CF_CREG 104
#endif
#define CF_NT 640
#define CF_HNT 320
#define CF_ST 4
#define CF_MAXSEG 64
#define CF_OK 0
#define CF_OV (CF_ST * 8192)
#define CF_OVT (2 * CF_ST * 8192)
#define CF_OQ (CF_OVT + 4 * 4608)
#define CF_OSTK (CF_OQ + 8192)
#define CF_OSTV (CF_OSTK + 1024)
#define CF_OMB (CF_OSTV + 1024)
#define CF_OSEG (CF_OMB + 64)
#define CF_OCUM (CF_OSEG + CF_MAXSEG * 16)
#define CF_OMISC (CF_OCUM + (CF_MAXSEG + 2) * 4)
#define CF_ODEF ((CF_OMISC + 64 + 127) & ~127)   // yAt DEFER: 4 x 256 uint4 partial words + 2 x 256 lsum weights
#define CF_SMEM (CF_ODEF + 18432)
#define CF_HS ((CF_SMEM + 1023) & ~1023)
#define CF_SMEM2 (2 * CF_HS)

#ifndef CF_DBG
#define CF_DBG 0
#endif
__device__ __forceinline__ float cf_ex2b(float sv, float ssc, float md) {   // 2^(s ssc - off), md = 1.5 2^17 - off, x >= -24
  const float v = fmaxf(fmaf(sv, ssc, md), 196584.f);
  return __uint_as_float(__float_as_uint(v) * 131072u + (0x3F800000u - 361140u));
}
__device__ __forceinline__ uint32_t cf_sx2(float a, float b, float A8, float C8) {   // e4m3 bits of 2^x(a) in byte 0, 2^x(b) in byte 2
  uint32_t v; asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(fmaf(b, A8, C8)), "f"(fmaf(a, A8, C8)));
  asm("min.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x57E057E0u));   // u <= 126 (0x7E: a lazy-offset overflow still shows as byte > 0x78)
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));   // + 1024: the f16 grid is the integer grid = e4m3 grid
  return v;
}
__device__ __forceinline__ uint32_t cf_e2x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ unsigned long long g_cfdbg[1024 * 16];
#define CF_ST_(k) do { if (CF_DBG && threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); g_cfdbg[(blockIdx.z * gridDim.x + blockIdx.x) * 16 + (k)] = _t; } } while (0)
__device__ __forceinline__ void cf_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n CF_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 1000000;\n @!p bra CF_W;\n}"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void cf_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }


#ifndef CF_SEGK
#define CF_SEGK 0
#endif
#ifndef CF_W0
#define CF_W0 1024   // key weight (/1024) of the first-dispatched half of the grid (it wins the warp schedulers on its SM)
#endif
// CTA c's first key: T * W(c) / W(Ge), W(c) = w0 * min(c, H) + w1 * max(0, c - H), H = Ge / 2; uneven weights only when
// every share keeps >= 1 key (T >= 4 Ge), so every CTA range is non-empty
__device__ __forceinline__ int cf_bnd(int c, long long T, int Ge) {
  const bool unev = CF_W0 != 1024 && T >= 4LL * Ge;
  const int w0 = unev ? CF_W0 : 1024, w1 = unev ? 2048 - CF_W0 : 1024, H = Ge >> 1;
  const long long Wc = (long long)w0 * min(c, H) + (long long)w1 * max(0, c - H);
  const long long Wt = (long long)w0 * H + (long long)w1 * (Ge - H);
  return (int)((T * Wc) / Wt);
}
// the CTA holding key X: the largest c < Ge with cf_bnd(c) <= X
__device__ __forceinline__ int cf_owner(int X, long long T, int Ge) {
  int lo = 0, hi = Ge - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (cf_bnd(mid, T, Ge) <= X) lo = mid; else hi = mid - 1; }
  return lo;
}
#ifndef CF_NIQ
#define CF_NIQ 0
#endif
#ifndef CF_NIF
#define CF_NIF 1
#endif
#define CF_NIQA __attribute__((noinline)) __noinline__
#undef CF_NIQA
#if CF_NIQ
#define CF_NIQA __noinline__
#else
#define CF_NIQA __forceinline__
#endif
#if CF_NIF
#define CF_NIFA __noinline__
#else
#define CF_NIFA __forceinline__
#endif
#ifndef CF_YIELD
#define CF_YIELD 0
#endif
#ifndef CF_PATCHNI
#define CF_PATCHNI 1
#endif
#ifndef CF_UNR
#define CF_UNR 1
#endif
__device__ __noinline__ void cf_patch(uint8_t* smem, int t0, int seq, int e0, int wt, int h, int st) {
  const int nlo = max(t0, seq), nhi = min(t0 + 64, e0);
  if (wt < (nhi - nlo) * 8) {
    const int pos = nlo + (wt >> 3), cc = (wt >> 1) & 3, kv = wt & 1, rr = pos - t0, chh = 4 * h + cc;
    const uint4 v = *reinterpret_cast<const uint4*>(smem + (kv ? CF_OSTV : CF_OSTK) + (pos - seq) * 128 + chh * 16);
    *reinterpret_cast<uint4*>(smem + (kv ? CF_OV : CF_OK) + st * 8192 + swz(rr, chh)) = v;
  }
}
// q of request b, head h: rmsnorm, e4m3 (unit-RMS; scores scaled after QK^T), SW64 K-major rows 8j + head (out of line)
__device__ CF_NIQA void cf_qbuild(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int mt, const int r, const int c) {
  constexpr int L = 8;
  const int QS = (2 * p.HQ + 2 * p.HKV) * 64;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int j = 2 * mt + hh;
      const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + (kvh * 8 + r) * 64 + 4 * c;
      float x[16];
#pragma unroll
      for (int qq = 0; qq < 4; qq++) bf4(ld8(src + 16 * qq), x + 4 * qq);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * 0.125f;   // xFa F16S: |S| <= 64 x 448 x 1 < 65504 in f16
      const int row = 16 * mt + r + 8 * hh;
      uint8_t* qrow = smem + CF_OQ + h * 4096 + row * 64 + 4 * c;
#pragma unroll
      for (int qq = 0; qq < 4; qq++)
        *reinterpret_cast<uint32_t*>(qrow + ((qq ^ ((row >> 1) & 3)) << 4)) =
            fp8x4(x[4 * qq] * rinv, x[4 * qq + 1] * rinv, x[4 * qq + 2] * rinv, x[4 * qq + 3] * rinv);
    }
}
// the block's new keys / values of head h -> the stash (and, by the CTA holding the last key, the cache) (out of line)
__device__ CF_NIQA void cf_stash(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int wt, const bool wcache,
                                      const float ksc, const float vsc) {
  constexpr int L = 8;
  const int QS = (2 * p.HQ + 2 * p.HKV) * 64, HKV = p.HKV, ROWB = HKV * 64;
    if (wt < 64) {
      const int tok = wt >> 3, part = wt & 7;
      const long tb = (long)(b * L + tok) * QS;
      float x[8], y[8];
      bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * part), x);
      bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * part), y);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const float ik = rinv / ksc, iv = 1.f / vsc;
      uint2 nk, nv;
      nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
      nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
      *reinterpret_cast<uint2*>(smem + CF_OSTK + tok * 128 + h * 64 + 8 * part) = nk;
      *reinterpret_cast<uint2*>(smem + CF_OSTV + tok * 128 + h * 64 + 8 * part) = nv;
      if (wcache) {   // the CTA holding the request's last key writes the new rows to the cache (nobody reads them)
        const long off = (long)p.cloc[b * L + tok] * ROWB + kvh * 64 + 8 * part;
        *reinterpret_cast<uint2*>(p.kc + off) = nk;
        *reinterpret_cast<uint2*>(p.vc + off) = nv;
      }
    }
}
// the last CTA of request b: rmsnorm(acc / l) * sigmoid(gate) -> out, re-zero the workspace rows (out of line: keeps the
// hot loop's codegen independent of the epilogue)
__device__ CF_NIFA void cf_fin(const P& p, const SP& sp, const int b, const int hp, const int grp, const int tid) {
  constexpr int L = 8, M = 64;
  const int HKV = p.HKV, QS = (2 * p.HQ + 2 * HKV) * 64;
  float* acc = p.op + (long)grp * (2 * M) * 64;
  float* lac = p.lp + (long)grp * (2 * M);
      if (tid == 0) reinterpret_cast<int*>(sp.cnt)[grp] = 0;
      __threadfence();
      const int d4 = tid & 15;
#pragma unroll
      for (int rr = tid >> 4; rr < 2 * M; rr += 16) {
        float4 a = __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4));
        const float lv = __ldcg(lac + rr);
        const int h2 = rr / M, mm = rr - h2 * M, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * L + j;
        const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
        const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
        a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
        float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
        for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float4 sg2 = gate_sig(graw);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg2.x, a.y * rs * sg2.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg2.z, a.w * rs * sg2.w);
        uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
        __stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
        if (d4 == 0) __stcg(lac + rr, 0.f);
      }
    }
#ifndef CF_COOP
#define CF_COOP 0
#endif
#define CF_GCNT 4000   // sp.cnt[4000 + 2 hp] arrivals, [4001 + 2 hp] epoch (the per-request tickets use cnt[grp], grp < 2048)
// CF_COOP: once every CTA of KV pair hp has merged all its segments (a
// pair-wide barrier: arrival counter reset by the last arriver, which then bumps an epoch the others wait on; the grid
// is exactly the resident CTAs), each CTA finalizes its own slice of the pair's B * 128 rows (no per-request tickets)
__device__ __forceinline__ void cf_fin_coop(const P& p, const SP& sp, const int B, const int hp, const int tid, const int ep, const int fvh) {
  constexpr int L = 8, M = 64;
  const int HKV = p.HKV, QS = (2 * p.HQ + 2 * HKV) * 64, pairs = HKV >> 1;
  const int G = 2 * gridDim.x, cta = 2 * blockIdx.x + fvh;
  int* gc = reinterpret_cast<int*>(sp.cnt) + CF_GCNT + 4 * hp;   // bP FB: [ep & 1] arrivals of this launch, [2] epoch
  const int rows_ = B * 2 * M, R_ = (rows_ + G - 1) / G, rlo_ = cta * R_, rhi_ = min(rows_, rlo_ + R_);
  uint2 gpre = make_uint2(0u, 0u);   // bP FB-G: the first finalize row's gate words, loaded before the barrier (graph input)
  {
    const int rg = rlo_ + (tid >> 4), d4 = tid & 15;
    if (rg < rhi_) {
      const int b = rg >> 7, rr = rg & 127, mm = rr & 63, hq = (hp * 2 + (rr >> 6)) * 8 + (mm & 7), tok = b * L + (mm >> 3);
      gpre = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
    }
  }
  cf_bar(3 + 3 * fvh, 256);   // every consumer thread's reds issued
  if (tid == 0) {   // bP FB: release-add, then poll the counter itself (no last-arriver epoch hop); the bar above + release
                    // order every consumer's reds before the arrival (cumulativity, as L23)
    int* cc = gc + (ep & 1);
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cc) : "memory");
    int v;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cc) : "memory");
      if (v >= G) break;
      __nanosleep(32);
    }
    gc[2] = ep + 1;          // idempotent (every CTA writes the same value); read only by the next launch's prologue
    gc[(ep + 1) & 1] = 0;    // the next launch's counter (this launch's stays at G until the launch after next resets it)
  }
  cf_bar(3 + 3 * fvh, 256);
  const int rows = B * 2 * M, R = (rows + G - 1) / G;
  const int r_lo = cta * R, r_hi = min(rows, r_lo + R);
  const int d4 = tid & 15;
  for (int rb = r_lo; rb < r_hi; rb += 16) {   // (trip count uniform over the CTA: the shuffles below)
    const int rg = rb + (tid >> 4);
    const bool act = rg < r_hi;
    const int b = act ? rg >> 7 : 0, rr = rg & 127, grp = b * pairs + hp;
    float* acc = p.op + (long)grp * (2 * M) * 64;
    float* lac = p.lp + (long)grp * (2 * M);
    const int h2 = rr >> 6, mm = rr & 63, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * L + j;
#if CF_BF
    __nv_bfloat16* accb = reinterpret_cast<__nv_bfloat16*>(p.op) + (long)grp * (2 * M) * 64 + (long)rr * 64 + 4 * d4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act) { const uint2 u_ = __ldcg(reinterpret_cast<const uint2*>(accb)); const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_.x)), f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_.y)); a = make_float4(f0.x, f0.y, f1.x, f1.y); }
#else
    float4 a = act ? __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#endif
    const float lv = act ? __ldcg(lac + rr) : 0.f;
    const uint2 graw = (rb == r_lo) ? gpre : (act ? *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4) : make_uint2(0u, 0u));
    const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
    a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
    for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float4 sg2 = gate_sig(graw);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg2.x, a.y * rs * sg2.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg2.z, a.w * rs * sg2.w);
    uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
    if (act) {
      *reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
#if CF_BF
      __stcg(reinterpret_cast<uint2*>(accb), make_uint2(0u, 0u));
#else
      __stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
#endif
      if (d4 == 0) __stcg(lac + rr, 0.f);
    }
  }
}
template <bool PG1>
__global__ void __launch_bounds__(CF_NT, 1) cf_kernel(P p, SP sp) {
  extern __shared__ __align__(1024) uint8_t cf_smem_raw[];
  const int tid0 = threadIdx.x;
  const int fvh = __shfl_sync(0xffffffffu, tid0 < 512 ? (tid0 >> 8) : ((tid0 - 512) >> 6), 0);   // half (virtual CTA) of this warp (uniform)
  uint8_t* smem = cf_smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(cf_smem_raw) & 1023u)) & 1023u) + fvh * CF_HS;
  const uint32_t sbase = __shfl_sync(0xffffffffu, (uint32_t)__cvta_generic_to_shared(smem), 0);
  const uint32_t mbf = sbase + CF_OMB, mbe = mbf + 8 * CF_ST;
  int* seg = reinterpret_cast<int*>(smem + CF_OSEG);
  int* cum = reinterpret_cast<int*>(smem + CF_OCUM);
  int* misc = reinterpret_cast<int*>(smem + CF_OMISC);
  const int tid = tid0 < 512 ? tid0 - 256 * fvh : 256 + (tid0 - 512 - 64 * fvh), lane = tid & 31;   // virtual thread id
  const int wi = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wgi = wi >> 2;   // 0, 1: consumers (KV head h = wgi), 2: producers
  const int hp = blockIdx.z, G = 2 * gridDim.x, cta = 2 * blockIdx.x + fvh;
  const int B = p.ws;   // (p.ws carries the batch for this kernel)
  constexpr int L = 8;
  const int HKV = p.HKV, ROWB = HKV * 64;

  // ---- prologue: barriers, ones rows of the V^T buffers, the CTA's segment list
  const int kvl0_ = (CF_FPA && wi == 0 && lane < B) ? __ldg(p.kvlen + lane) : 0;   // aD3 KL: the chain root first
  const int ep_ = (CF_FPA && CF_COOP && wi == 0 && lane == 0) ? *reinterpret_cast<volatile int*>(reinterpret_cast<int*>(sp.cnt) + CF_GCNT + 4 * hp + 2) : 0;   // aD3 EP
  CF_ST_(0);
  if (tid == 0) {
    for (int i = 0; i < CF_ST; i++) { mb_init(mbf + 8 * i, 64); mb_init(mbe + 8 * i, 256); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 4 * 128; i += CF_HNT)   // 4 buffers x rows 64..71 (8 x 64 B = 128 words)
    reinterpret_cast<uint32_t*>(smem + CF_OVT + (i >> 7) * 4608 + 4096)[i & 127] = 0x38383838u;
  if (wi == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = (CF_FPA && b0 == 0) ? kvl0_ : (b < B ? __ldg(p.kvlen + b) : 0);
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += t; }
      if (b < B) cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) cum[0] = 0;
    __syncwarp();
    // CF_SEGK: shares are cut in a virtual key space with CF_SEGK keys inserted before every
    // request after the first (a CTA that crosses a request boundary pays a whole extra segment: q staging, pipeline
    // turn, merge), then mapped back to real keys; virtual start of request b = cum[b] + b * SEGK
    const long long T = run + (long long)(B - 1) * CF_SEGK;
    const int Ge = (int)min((long long)G, T);
    // (exact floors of exact rationals via double: the quotients sit >= 1/T away from an integer, far above rounding)
    const double rG = (double)T / (double)Ge;
    int cs = cta < Ge ? (int)floor((double)cta * rG) : 0, ce = cta < Ge ? (int)floor((double)(cta + 1) * rG) : 0;
    if (CF_SEGK > 0) {   // virtual -> real: lo = the last request whose virtual start is <= v; real = min(v - lo S, cum[lo + 1])
      int ns_ = 0, ne_ = 0;
      for (int b0 = 0; b0 < B; b0 += 32) {
        const int b = b0 + lane;
        const int vst = b < B ? cum[b] + b * CF_SEGK : 0x7fffffff;
        ns_ += __popc(__ballot_sync(0xffffffffu, vst <= cs));
        ne_ += __popc(__ballot_sync(0xffffffffu, vst <= ce));
      }
      cs = min(cs - (ns_ - 1) * CF_SEGK, cum[ns_]);
      ce = min(ce - (ne_ - 1) * CF_SEGK, cum[ne_]);
    }
    int ns = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      const bool in = b < B && cum[b + 1] > cs && cum[b] < ce;
      const unsigned m = __ballot_sync(0xffffffffu, in);
      if (in) {
        const int k = ns + __popc(m & ((1u << lane) - 1u));
        if (k < CF_MAXSEG) {
          // contributors of request b: CTAs c with a non-empty range intersecting [cum[b], cum[b + 1])
          seg[4 * k] = b; seg[4 * k + 1] = max(cs, cum[b]) - cum[b]; seg[4 * k + 2] = min(ce, cum[b + 1]) - cum[b];
        }
      }
      ns += __popc(m);
    }
    ns = min(ns, CF_MAXSEG);
    __syncwarp();
    __syncwarp();
    if (!(CF_COOP && CF_FPA)) for (int k = lane; k < ns; k += 32) {   // contributors of request b = the CTAs holding keys cum[b] .. cum[b + 1] - 1
      const int b = seg[4 * k];               // (every range non-empty): owner(X) = ceil((X + 1) Ge / T) - 1
      const double gT = (double)Ge / (double)T;   // (virtual positions: request b's keys sit at cum[b] + b SEGK ..)
      seg[4 * k + 3] = (int)ceil((double)(cum[b + 1] + b * CF_SEGK) * gT) - (int)ceil((double)(cum[b] + b * CF_SEGK + 1) * gT) + 1;
    }
    if (lane == 0) misc[0] = ns;
    if (CF_COOP && lane == 0) misc[2] = CF_FPA ? ep_ : *reinterpret_cast<volatile int*>(reinterpret_cast<int*>(sp.cnt) + CF_GCNT + 4 * hp + 2);
  }
  fence_async();
  __syncthreads();
  const int nseg = misc[0];
  CF_ST_(1); if (CF_DBG && tid == 0) g_cfdbg[(blockIdx.z * gridDim.x + blockIdx.x) * 16 + 15] = nseg;
  const int Ge = min(G, cum[B]);

  if (wgi == 2) {
    // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(CF_PREG));
    const int q = tid - 256, ch = q & 7, r0 = q >> 3;   // 16-B chunk ch of rows r0 + 8k (64 producer threads per half)
    const int pshift = __ffs(p.page) - 1, pmask = p.page - 1;
    const uint8_t* kb = p.kc + hp * 128 + ch * 16;
    const uint8_t* vb = p.vc + hp * 128 + ch * 16;
    uint32_t so[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { const int r = r0 + 8 * k; so[k] = r * 128 + ((ch ^ (r & 7)) << 4); }
    int gt = 0;
    for (int sg = 0; sg < nseg; sg++) {
      const int b = seg[4 * sg], s0 = seg[4 * sg + 1], e0 = seg[4 * sg + 2];
      const int kvl = cum[b + 1] - cum[b], seq = kvl - L, cend = min(e0, seq);
      const int* ptb = p.pt + (long)b * p.pt_stride;
      const int ntl = (e0 - s0 + 63) >> 6;
      const int idrow=(q>>5)*4+(lane&3)+8*(lane>>2);
      auto rowid=[&](int x) {
        const int pos=s0+64*x+idrow;
        return (x<ntl && pos<cend)?__ldg(ptb+(PG1?pos:(pos>>pshift))):0;
      };
      int id0=rowid(0),id1=rowid(1),id2=rowid(2);
      auto produce=[&](int x,int& id) {
        if(x>=ntl) return;

        int pg[8];
#pragma unroll
        for(int k=0;k<8;++k) pg[k]=__shfl_sync(0xffffffffu,id,(lane>>3)+4*k);
        id=rowid(x+3);
        const int st = gt & (CF_ST - 1);
        if (gt >= CF_ST) cf_wait(mbe + 8 * st, ((gt / CF_ST) - 1) & 1);
        const uint32_t kd = sbase + CF_OK + st * 8192, vd = sbase + CF_OV + st * 8192;
        const int t0 = s0 + 64 * x;
        if (t0 + 64 <= cend) {
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const int pos = t0 + r0 + 8 * k;
            const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
            const size_t ro = (size_t)row * (unsigned)ROWB;
            cp16f(kd + so[k], kb + ro);
            cp16f(vd + so[k], vb + ro);
          }
        } else {
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const int pos = t0 + r0 + 8 * k;
            if (pos < cend) {
              const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
              const size_t ro = (size_t)row * (unsigned)ROWB;
              cp16f(kd + so[k], kb + ro);
              cp16f(vd + so[k], vb + ro);
            } else if (pos >= e0) {   // past the segment: zeros (V must not hold NaN patterns; the scores are masked)
              cp16(kd + so[k], p.kc, 0);
              cp16(vd + so[k], p.vc, 0);
            }   // seq <= pos < e0: the block's new rows, patched in by the consumers
          }
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
        ++gt;
      
      };
#pragma unroll 1
      for(int x=0;x<ntl;x+=3) {
        produce(x,id0);produce(x+1,id1);produce(x+2,id2);
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CF_CREG));
  const int h = wgi, mt = wi & 3, r = lane >> 2, c = lane & 3, wt = tid & 127;
  const int QS = (2 * p.HQ + 2 * HKV) * 64, kvh = hp * 2 + h;
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float scale = p.sl2 * p.qsf * ksc * 8.f;   // xFa F16S: q pre-scaled by 1/8
  const float Mref = 64.f * p.qsf * p.sl2;
  const int M = 64;
  // descriptor low words as lane-0 broadcasts (uniform registers); high words are constants
  const uint32_t qlo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + CF_OQ + h * 4096) & 0x3FFFF) >> 4) | 0x10000u, 0);
  const uint32_t klo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + CF_OK + h * 64) & 0x3FFFF) >> 4) | 0x10000u, 0);
  const uint64_t dq0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo, dq1 = dq0 + 2;
  const uint64_t dk0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo, dk1 = dk0 + 2;
  int gt = 0;
  for (int sg = 0; sg < nseg; sg++) {
    // (lane-0 broadcasts: provably warp-uniform, so ptxas can keep them and their address math in uniform registers)
    const int b = __shfl_sync(0xffffffffu, seg[4 * sg], 0), s0 = __shfl_sync(0xffffffffu, seg[4 * sg + 1], 0), e0 = __shfl_sync(0xffffffffu, seg[4 * sg + 2], 0);
    const int kvl = __shfl_sync(0xffffffffu, cum[b + 1] - cum[b], 0), seq = kvl - L;
    const int ntl = (e0 - s0 + 63) >> 6;
    cf_bar(1 + h + 3 * fvh, 128);   // the previous segment's wgmmas / merge reads of this head are done
#if !CF_LONLY
    cf_qbuild(p, smem, b, kvh, h, mt, r, c);
    if (e0 > seq) cf_stash(p, smem, b, kvh, h, wt, e0 == kvl, ksc, vsc);
    fence_async();
    cf_bar(1 + h + 3 * fvh, 128);
#endif
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
    float mrow[2] = {-1e30f, -1e30f}; (void)mrow;
    float off0 = 0.f, off1 = 0.f;
    const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr int FVU = CF_UNR;
#pragma unroll (FVU)
    for (int x = 0; x < ntl; x++, gt++) {
      const int st = gt & (CF_ST - 1);
      cf_wait(mbf + 8 * st, (gt / CF_ST) & 1);
      if (gt == 0) CF_ST_(2);
      if (CF_YIELD > 0 && cta * 2 < Ge) __nanosleep(CF_YIELD);   // the first-dispatched CTA of an SM wins the schedulers
#if CF_LONLY
      mb_arrive(mbe + 8 * st);
      continue;
#else
      const int t0 = s0 + 64 * x;
      if (t0 + 64 > seq && t0 < e0) {   // this head's half of the block's new rows (rare: out of line)
#if CF_PATCHNI
        cf_patch(smem, t0, seq, e0, wt, h, st);
#else
        const int nlo = max(t0, seq), nhi = min(t0 + 64, e0);
        if (wt < (nhi - nlo) * 8) {
          const int pos = nlo + (wt >> 3), cc = (wt >> 1) & 3, kv = wt & 1, rr = pos - t0, chh = 4 * h + cc;
          const uint4 v = *reinterpret_cast<const uint4*>(smem + (kv ? CF_OSTV : CF_OSTK) + (pos - seq) * 128 + chh * 16);
          *reinterpret_cast<uint4*>(smem + (kv ? CF_OV : CF_OK) + st * 8192 + swz(rr, chh)) = v;
        }
#endif
        fence_async();
        cf_bar(1 + h + 3 * fvh, 128);
      }
      uint32_t s[16];   // xFa F16S: f16x2 scores, register 2 nt + hh holds (col 2c, col 2c + 1) of row half hh of n-tile nt
      wg_fence();
      xfa_qks16(s, dq0, dk0 + (uint64_t)(st * 512), 0);
      xfa_qks16(s, dq1, dk1 + (uint64_t)(st * 512), 1);
      wg_commit();
      // this head's V (64 keys x 64 dims) -> V^T (72 rows: dims + ones, SW64, keys in P's A-register order); warp mt: keys 16mt..
      const int vbuf = gt & 1;
      {
        const int T = lane, ri = T & 7, mi = T >> 3;
        const uint32_t src = sbase + CF_OV + st * 8192, dst = sbase + CF_OVT + (vbuf * 2 + h) * 4608;
#pragma unroll
        for (int n2 = 0; n2 < (CF_NOTR ? 0 : 2); n2++) {
          const int n = 2 * mt + n2;
          const int kk = 16 * (n >> 1) + 8 * (mi & 1) + ri, chv = 4 * h + 2 * (n & 1) + (mi >> 1);
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src + kk * 128 + ((chv ^ ri) << 4)) : "memory");
          const uint32_t sA = T < 16 ? 0x6420u : 0x7531u, sB = T < 16 ? 0x7531u : 0x6420u;
          const uint32_t w0 = prmt(r0, r1, sA), w1 = prmt(r0, r1, sB), w2 = prmt(r2, r3, sA), w3 = prmt(r2, r3, sB);
          const int d = 16 * (2 * (n & 1) + (mi >> 1)) + 2 * ri + ((mi & 1) ? (ri < 4) : (ri >= 4)), qd = n >> 1;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(dst + (d >> 3) * 512 + (d & 7) * 64 + ((qd ^ ((d >> 1) & 3)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
#if !CF_LATESYNC
      fence_async();
      cf_bar(1 + h + 3 * fvh, 128);
#endif
      wg_wait0();
      xfa_fence16(s);
#if CF_PVASYNC
      fence36(o);
#pragma unroll
      for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
#endif
      mb_arrive(mbe + 8 * st);
      const bool interior = (t0 + 64 <= e0) && (t0 + 63 <= seq);
      if (!interior) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const int hh = j & 1, nt = j >> 1;
          const int qpos = hh ? qpos1 : qpos0;
          const int pos = t0 + nt * 8 + 2 * c;
          const bool k0 = (pos < e0 && pos <= qpos), k1 = (pos + 1 < e0 && pos + 1 <= qpos);
          s[j] = (s[j] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
        }
      }
#if CF_LAZY
      // lazy offset: P = 2^(s' - off), off = the segment's first-tile row max; a later score past off + 8
      // shows as an e4m3 byte above 0x78 (P > 256; +0x07 per byte sets bit 7, P >= 0 so no carries): then (rare) the
      // offsets move to the row maxima, the state is rescaled and P repacked
      uint32_t tA_mx[2] = {0u, 0u};
      auto packp = [&]() {
        tA_mx[0] = 0u; tA_mx[1] = 0u;
        const uint32_t sc8h = xfa_h2(8.f * scale), c8o0h = xfa_h2(55.625f - 8.f * off0), c8o1h = xfa_h2(55.625f - 8.f * off1);
#pragma unroll
        for (int kb2 = 0; kb2 < 2; kb2++)
#pragma unroll
          for (int hi = 0; hi < 2; hi++)
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
              const int n0 = 4 * kb2 + 2 * hi; const uint32_t c8oh = hr ? c8o1h : c8o0h;
              
#if CF_SX
              pa[kb2][2 * hi + hr] = prmt(xfa_sx16m(s[2 * n0 + hr], sc8h, c8oh, tA_mx[hr]),
                                           xfa_sx16m(s[2 * (n0 + 1) + hr], sc8h, c8oh, tA_mx[hr]), 0x6420u);
#else
              pa[kb2][2 * hi + hr] = fp8x4(cf_ex2b(s[4 * n0 + 2 * hr], scale, mdo), cf_ex2b(s[4 * n0 + 2 * hr + 1], scale, mdo),
                                           ex2(fmaf(s[4 * (n0 + 1) + 2 * hr], scale, -of)), ex2(fmaf(s[4 * (n0 + 1) + 2 * hr + 1], scale, -of)));
#endif
             
            }
      };
      auto rowmax = [&](float& m0, float& m1) {
        uint32_t h0 = s[0], h1 = s[1];
#pragma unroll
        for (int nt = 1; nt < 8; nt++) { h0 = xfa_hmax2(h0, s[2 * nt]); h1 = xfa_hmax2(h1, s[2 * nt + 1]); }
        m0 = xfa_hmaxlh(h0); m1 = xfa_hmaxlh(h1);
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        m0 *= scale; m1 *= scale;
      };
      if (x == 0) {
        float m0, m1; rowmax(m0, m1);
        off0 = m0 == -INFINITY ? 0.f : m0 - CF_LZOFF; off1 = m1 == -INFINITY ? 0.f : m1 - CF_LZOFF;
        packp();
      } else {
        packp();
        uint32_t tA_m; asm("max.f16x2 %0, %1, %2;" : "=r"(tA_m) : "r"(tA_mx[0]), "r"(tA_mx[1]));
        int ov; asm("{ .reg .pred a, b; setp.gt.f16x2 a|b, %1, %2; or.pred a, a, b; selp.s32 %0, 1, 0, a; }" : "=r"(ov) : "r"(tA_m), "r"(0x64796479u));
        if (__any_sync(0xffffffffu, ov != 0)) {
          float m0, m1; rowmax(m0, m1);
          const float n0 = fmaxf(m0, off0), n1 = fmaxf(m1, off1);
          const float al0 = ex2(off0 - n0), al1 = ex2(off1 - n1);
#pragma unroll
          for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
          off0 = n0; off1 = n1;
          packp();
        }
      }
#else
      float al0, al1;
      {
        float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) { m0 = fmaxf(m0, fmaxf(s[4 * nt], s[4 * nt + 1])); m1 = fmaxf(m1, fmaxf(s[4 * nt + 2], s[4 * nt + 3])); }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        const float mn0 = fmaxf(mrow[0], m0 * scale), mn1 = fmaxf(mrow[1], m1 * scale);
        al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
        mrow[0] = mn0; mrow[1] = mn1;
        off0 = mn0 - 8.f; off1 = mn1 - 8.f;
        float pf[32];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
          pf[4 * nt] = ex2(fmaf(s[4 * nt], scale, -off0)); pf[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], scale, -off0));
          pf[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], scale, -off1)); pf[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], scale, -off1));
        }
#pragma unroll
        for (int kb2 = 0; kb2 < 2; kb2++)
#pragma unroll
          for (int hi = 0; hi < 2; hi++)
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
              const int n0 = 4 * kb2 + 2 * hi;
              pa[kb2][2 * hi + hr] = fp8x4(pf[4 * n0 + 2 * hr], pf[4 * n0 + 2 * hr + 1], pf[4 * (n0 + 1) + 2 * hr], pf[4 * (n0 + 1) + 2 * hr + 1]);
            }
      }
      if (__any_sync(0xffffffffu, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
        for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
      }
#endif
#if CF_LATESYNC
      fence_async();
      cf_bar(1 + h + 3 * fvh, 128);   // every warp's V^T of this tile written
#endif
      fence36(o);
      const uint64_t dv = mkdesc64(sbase + CF_OVT + (vbuf * 2 + h) * 4608);
      wg_fence();
      if (!CF_NOPV) {
      wg_pv72f8(o, pa[0], dv, 1);
      wg_pv72f8(o, pa[1], dv + 2, 1);
      }
      wg_commit();
#if !CF_PVASYNC
      wg_wait0();
      fence36(o);
#pragma unroll
      for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
#endif
#endif
    }
    CF_ST_(3 + (sg ? 3 : 0));
#if CF_PVASYNC && !CF_LONLY
    wg_wait0();   // the segment's last PV
    fence36(o);
#pragma unroll
    for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
#endif
#if !CF_LONLY && !CF_NOMERGE
    // -- merge this segment's partial into request b's workspace rows (fixed reference 2^Mref)
    const int grp = b * (HKV >> 1) + hp;
    const bool dfr_ = CF_COOP && nseg == 2 && sg == 0;   // yAt DEFER: segment 0 of a 2-segment vCTA: stash, red after the last segment
    float* acc = p.op + (long)grp * (2 * M) * 64;
    float* lac = p.lp + (long)grp * (2 * M);
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const float l = o[32 + 2 * hh];
      const int row = h * M + 16 * mt + r + 8 * hh;
#if CF_BF
      {   // aD3 CF_BF: bf16 partials, quad transpose (all lanes shuffle; only rows with l > 0 add)
        const bool lv_ = l > 0.f;
        const float w = lv_ ? ex2((hh ? off1 : off0) + __log2f(l) - Mref) : 0.f, f = lv_ ? w * vsc / l : 0.f;
        uint32_t Wd[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) { __nv_bfloat162 h_ = __floats2bfloat162_rn(o[4 * t + 2 * hh] * f, o[4 * t + 2 * hh + 1] * f); Wd[t] = *reinterpret_cast<uint32_t*>(&h_); }
        const bool hi2 = (c & 2) != 0, hi1 = (c & 1) != 0;
        __nv_bfloat16* arb = reinterpret_cast<__nv_bfloat16*>(p.op) + (long)grp * (2 * M) * 64 + (long)row * 64;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
          const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);
          const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
          const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
          if (dfr_) reinterpret_cast<uint4*>(smem + CF_ODEF)[(2 * hh + blk) * 256 + tid] = make_uint4(w0, w1, w2, w3);
          else if (lv_ && !CF_NORED) asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(arb + 8 * (4 * blk + c)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
        if (dfr_) reinterpret_cast<float*>(smem + CF_ODEF + 16384)[hh * 256 + tid] = lv_ ? w : -1.f;
        else if (lv_ && c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
      }
      if (false) {
        const float lse = 0.f, w = 0.f, f = 0.f; float* ar = acc; (void)lse; (void)ar;
#else
      if (l > 0.f) {
        const float lse = (hh ? off1 : off0) + __log2f(l);
        const float w = ex2(lse - Mref), f = w * vsc / l;
        float* ar = acc + (long)row * 64 + 2 * c; (void)ar;
#endif
#if CF_RED4
        // 16-byte reds (half the L2 atomic operations): lane pairs (c, c ^ 1) swap halves so each lane holds 4
        // consecutive dims (even c: n-tiles nd even, odd c: nd odd)
        const bool odd = c & 1;
#pragma unroll
        for (int nd = 0; nd < 8; nd += 2) {
          const float a0 = o[4 * nd + 2 * hh] * f, a1 = o[4 * nd + 2 * hh + 1] * f;
          const float b0 = o[4 * nd + 4 + 2 * hh] * f, b1 = o[4 * nd + 4 + 2 * hh + 1] * f;
          const float x0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : b0, 1), x1 = __shfl_xor_sync(0xffffffffu, odd ? a1 : b1, 1);
          if (!CF_NORED)
          asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(acc + (long)row * 64 + 8 * (nd + (odd ? 1 : 0)) + 4 * (c >> 1)),
                       "f"(odd ? x0 : a0), "f"(odd ? x1 : a1), "f"(odd ? b0 : x0), "f"(odd ? b1 : x1) : "memory");
        }
#else
#pragma unroll
        for (int nd = 0; nd < 8; nd++)
          if (!CF_NORED)
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(ar + 8 * nd), "f"(o[4 * nd + 2 * hh] * f), "f"(o[4 * nd + 2 * hh + 1] * f) : "memory");
#endif
        if (c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
      }
    }
    if (CF_COOP && nseg == 2 && sg == 1) {   // yAt DEFER: segment 0's stashed reds (its request = seg[0]); same rows / lanes as at stash time
      const int grp0 = __shfl_sync(0xffffffffu, seg[0], 0) * (HKV >> 1) + hp;
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int row = h * M + 16 * mt + r + 8 * hh;
        const float wv = reinterpret_cast<const float*>(smem + CF_ODEF + 16384)[hh * 256 + tid];
        const bool lv_ = wv >= 0.f;
        __nv_bfloat16* arb = reinterpret_cast<__nv_bfloat16*>(p.op) + (long)grp0 * (2 * M) * 64 + (long)row * 64;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint4 v_ = reinterpret_cast<const uint4*>(smem + CF_ODEF)[(2 * hh + blk) * 256 + tid];
          if (lv_ && !CF_NORED) asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(arb + 8 * (4 * blk + c)), "r"(v_.x), "r"(v_.y), "r"(v_.z), "r"(v_.w) : "memory");
        }
        if (lv_ && c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p.lp + (long)grp0 * (2 * M) + row), "f"(wv) : "memory");
      }
    }
#if !CF_COOP
    cf_bar(3 + 3 * fvh, 256);
    if (tid == 0) { __threadfence(); misc[1] = atomicAdd(reinterpret_cast<int*>(sp.cnt) + grp, 1) + 1 == seg[4 * sg + 3]; }
    cf_bar(3 + 3 * fvh, 256);
    CF_ST_(4 + (sg ? 3 : 0));
    if (misc[1]) cf_fin(p, sp, b, hp, grp, tid);
#endif
#endif
  }
#if CF_COOP && !CF_LONLY && !CF_NOMERGE
  cf_fin_coop(p, sp, B, hp, tid, misc[2], fvh);
  CF_ST_(4);
#endif
}
template <bool PG1> static void setup_cf() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(cf_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, CF_SMEM2 + 1024); set = true; }
}
void cf_dbg(long dst) { cudaMemcpyFromSymbol((void*)dst, g_cfdbg, sizeof(g_cfdbg)); }
int cf_occupancy() {
  int n = 0; setup_cf<true>();
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, cf_kernel<true>, CF_NT, CF_SMEM2 + 1024);
  return 2 * n;   // virtual CTAs (2 per real CTA)
}

// ---------------- vAc vr: per-request q_len-8 split-KV kernel, FP8 wgmma, in-kernel cooperative finalize ----------------
// Algorithm, layout, tiles, warp roles and synchronization:
//
//   grid (splits, requests, KV-head pairs), 256 threads = 2 warpgroups (one per KV head of the pair, M = 64 rows =
//   8 tokens x 8 heads), 2 CTAs/SM; each thread issues its own cp.async gathers of whole 128-B cache rows into a 3-stage
//   SW128 ring (page indices two tiles ahead, 6 slots); e4m3 queries (unit-RMS, RoPE) in an SW64 smem tile (SS QK^T
//   wgmma), V^T per tile by ldmatrix.trans / stmatrix into an SW64 buffer with 8 rows of e4m3 ones (the RS FP8 PV wgmma
//   m64n72k32 also yields the row sums), each PV half issued as soon as its P is packed; lazy softmax offset (moves only
//   when a tile's max exceeds it by 8); fp32 red.add (16-byte) of the partial at a fixed reference into nc workspace
//   copies; cooperative finalize (all splits of a request resident: a per-request arrival counter with per-launch parity,
//   every split normalizes a slice of the 128 rows and re-zeroes it). One request with page size 1: the context length
//   is speculated from the page-table width (checked before any use; a miss re-runs with the real length).
#ifndef R2_DBG
#define R2_DBG 0
#ifndef R2_R16
#define R2_R16 1   // aD3 16-B vr merge writes; 0 = kill switch
#endif
#endif
#ifndef R2_UNEV
#define R2_UNEV 0    // uneven shares by dispatch wave (measured slower on c7: the pair SMs are bandwidth-bound)
#endif
#define R2_NT 256
#define R2_ST 3
#define R2_IS 6
// shared memory layout (bytes from the 1024-aligned base)
#define R2_OK 0
#define R2_OV (R2_ST * 8192)
#define R2_OIDX (2 * R2_ST * 8192)
#define R2_OKVQ (R2_OIDX + 2048)            // q staging (bf16 128 x 64), then V^T: 2 buffers x 2 heads x 4608
#define R2_OQ8 (R2_OKVQ + 18432)            // e4m3 queries, 2 heads x 64 rows x 64 B (SW64)
#define R2_OKVST (R2_OQ8 + 8192)            // raw new k / v rows (bf16 32 x 64)
#define R2_OKN (R2_OKVST + 4096)            // new keys e4m3 [8][128]
#define R2_OVN (R2_OKN + 1024)
#define R2_OCS (R2_OVN + 1024)
#define R2_OSN (R2_OCS + 1024)
#define R2_OIF (R2_OSN + 1024)
#define R2_OSCL (R2_OIF + 128)
#define R2_OCLOC (R2_OSCL + 16)
#define R2_OSENSE (R2_OCLOC + 64)
#define R2_SMEM (R2_OSENSE + 16)
// counter workspace (int32): [0, 4096) and [4096, 8192) the two parity arrival counters, [8192, 12288) the epochs,
// [12288, 16384) the last-CTA tickets of non-cooperative launches (zero at entry and exit)
#define R2_CB 4096
#define R2_EP 8192
#define R2_TK 12288

struct R2P {
  const __nv_bfloat16* qkv; const int* seq; const long long* cloc;
  uint8_t* kc; uint8_t* vc; const int* pt; const float* ks; const float* vs; const float* invf;
  __nv_bfloat16* out; float* wacc; float* wl; int* cnt;
  int B, Hq, Hkv, lp, P, max_pages, ldq, lrb, window, rope, ns, nc;
  unsigned magic; float ssc, mref; int unev, w0;
};

__device__ __forceinline__ uint32_t r2_vr_sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void r2_vr_cp16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void r2_vr_cp16p(uint32_t d, const void* s, int n, bool pr) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}" :: "r"(d), "l"(s), "r"(n), "r"((int)pr));
}
__device__ __forceinline__ void r2_vr_cp4(uint32_t d, const void* s) { uint32_t v; asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(v) : "l"(s) : "memory"); asm volatile("st.shared.u32 [%0],%1;" :: "r"(d),"r"(v) : "memory"); }
__device__ __forceinline__ void r2_vr_commit() { asm volatile("cp.async.commit_group;" ::); }
template <int N> __device__ __forceinline__ void r2_vr_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ void r2_vr_wgbar(int h) { asm volatile("bar.sync %0, 128;" :: "r"(3 + h) : "memory"); }
__device__ __forceinline__ float r2_vr_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t r2_vr_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ uint32_t r2_vr_e4x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t r2_vr_e4(float x) { return (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
// aA2 X: 2^(s ssc - d) for an e4m3 P without MUFU; md = 1.5 2^17 - d; x clamped at -24 (P = 0 in e4m3; masked keys)
__device__ __forceinline__ float r2_vr_ex2b(float sv, float ssc, float md) {
  const float v = fmaxf(fmaf(sv, ssc, md), 196584.f);
  return __uint_as_float(__float_as_uint(v) * 131072u + (0x3F800000u - 361140u));
}
__device__ __forceinline__ void r2_vr_pfence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void r2_vr_rf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void r2_vr_ru(uint32_t& r) { asm volatile("" : "+r"(r)); }
__device__ __forceinline__ float r2_vr_qmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float r2_vr_qsum(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); }
__device__ __forceinline__ float r2_vr_osum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float r2_vr_sig(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ void r2_vr_red4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ uint32_t r2_vr_bf2(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void r2_vr_red4h(__nv_bfloat16* a, float x, float y, float z, float w) {   // aT a13
  asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};" :: "l"(a), "r"(r2_vr_bf2(x, y)), "r"(r2_vr_bf2(z, w)) : "memory");
}
__device__ __forceinline__ void r2_vr_unbf8(const uint4 u, float* y) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); y[2 * e] += f.x; y[2 * e + 1] += f.y; }
}
__device__ __forceinline__ void r2_vr_red1(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(x) : "memory"); }
__device__ __forceinline__ void r2_vr_qk(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void r2_vr_pv(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void r2_vr_wgf() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void r2_vr_wgc() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void r2_vr_wgw() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint64_t r2_vr_d64(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __noinline__ void r2_vr_trap() { __trap(); }
__device__ unsigned long long g_r2_vrdbg[4096 * 16];
#define R2_STAMP(k) do { if (R2_DBG && threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); \
  g_r2_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + (k)] = _t; } } while (0)

// one split of request b: returns false when the speculated length was wrong (nothing written; re-run)
// STM: partials stored per split (plain st.cg) and summed by the finalize; else fp32 reds into nc copies
template <bool SPEC, bool COOP, bool STM>
__device__ __forceinline__ bool r2_vr_split(const R2P& p, uint8_t* sm, const int b_, const int pair_, const int split_, const int start_,
                                         const int end_, const int seq_, const int nkeys_, const int nact_, const int seq_real) {
  constexpr int L = 8, NT = R2_NT, RPP = NT / 8;
  // (lane-0 broadcasts: warp-uniform values ptxas can keep in uniform registers)
  const int b = __shfl_sync(0xffffffffu, b_, 0), pair = __shfl_sync(0xffffffffu, pair_, 0), split = __shfl_sync(0xffffffffu, split_, 0);
  const int start = __shfl_sync(0xffffffffu, start_, 0), end = __shfl_sync(0xffffffffu, end_, 0), seq = __shfl_sync(0xffffffffu, seq_, 0);
  const int nkeys = __shfl_sync(0xffffffffu, nkeys_, 0), nact0 = __shfl_sync(0xffffffffu, nact_, 0);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int tig = lane & 3, g = lane >> 2;
  const int bp = b * (p.Hkv >> 1) + pair;
  const int copy = split % p.nc;
  const int ntiles = (end - start + 63) >> 6;
  const uint32_t sb = r2_vr_sa(sm);
  int* idx = reinterpret_cast<int*>(sm + R2_OIDX);
  const __nv_bfloat16* qst = reinterpret_cast<const __nv_bfloat16*>(sm + R2_OKVQ);
  const __nv_bfloat16* kvst = reinterpret_cast<const __nv_bfloat16*>(sm + R2_OKVST);
  float* cs = reinterpret_cast<float*>(sm + R2_OCS);
  float* sn = reinterpret_cast<float*>(sm + R2_OSN);
  const float* ifq = reinterpret_cast<const float*>(sm + R2_OIF);
  const float* scl = reinterpret_cast<const float*>(sm + R2_OSCL);
  const long long* clo = reinterpret_cast<const long long*>(sm + R2_OCLOC);
  const int* ptr = p.pt + b * p.max_pages;
  const int prow = tid >> 1, phalf = tid & 1, cch = tid & 7, crow = tid >> 3;
  // page indices of tile y (one thread per row: even threads of the first 128)
  auto issue_idx = [&](int y) {
    if (phalf == 0 && (prow & 3) == 0 && prow < 64 && y < ntiles) {
      const int pos=start+y*64+prow, left=min(end,seq)-pos;
      const uint32_t dst=sb+R2_OIDX+((y%R2_IS)*64+prow)*4;
      if (left>=4 && (((unsigned long long)(ptr+pos))&15ull)==0) r2_vr_cp16(dst,ptr+pos);
      else {
#pragma unroll
        for(int e=0;e<4;++e) if(e<left) r2_vr_cp4(dst+e*4,ptr+pos+e);
      }
    }
  };
  // K / V rows of tile x into stage x % 3 (rows crow, crow + 32; 16-B chunk cch); with_new: the block's new rows from smem
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % R2_ST;
    const int* ix = idx + (x % R2_IS) * 64;
    const uint32_t kst = sb + R2_OK + st * 8192, vst = sb + R2_OV + st * 8192;
    const uint32_t col = (uint32_t)(pair * 128 + cch * 16);
    if (with_new && p.lp == 0 && start + x * 64 + 64 <= min(end, seq)) {
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k;
        const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)ix[r] << p.lrb) + col;
        r2_vr_cp16(kst + so, p.kc + off);
        r2_vr_cp16(vst + so, p.vc + off);
      }
      return;
    }
    bool gen = false;
#pragma unroll
    for (int k = 0; k < 64 / RPP; ++k) {
      const int r = crow + RPP * k;
      const int pos = start + x * 64 + r;
      const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
      if (pos < end && pos < seq) {
        const uint32_t off = ((((uint32_t)ix[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + col;
        r2_vr_cp16(kst + so, p.kc + off);
        r2_vr_cp16(vst + so, p.vc + off);
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(sm + R2_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + R2_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + R2_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + R2_OVN + (pos - seq) * 128 + cch * 16);
          gen = true;
        }
      } else {
        *reinterpret_cast<uint4*>(sm + R2_OK + st * 8192 + so) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm + R2_OV + st * 8192 + so) = make_uint4(0, 0, 0, 0);
      }
    }
    if (gen) r2_vr_pfence();
  };
  int tidL = tid;
  const bool has_new = end > seq;
  // ---- prologue: page indices of the first two tiles, q rows, new k / v rows, constants
#pragma unroll
  for (int y = 0; y < R2_ST - 1; ++y) issue_idx(y);
  r2_vr_commit();
  if (SPEC) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL)); }
#pragma unroll
  for (int e0 = 0; e0 < L * 16 * 8; e0 += NT) {
    const int e = e0 + tidL, rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
    r2_vr_cp16(sb + R2_OKVQ + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + j) * p.ldq + (16 * pair + hh) * 64 + ch * 8);
  }
  if (has_new) {
    const int e = tidL, rr = e >> 3, ch = e & 7;   // 32 rows: k (2 heads x 8 tokens), then v
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
    r2_vr_cp16(sb + R2_OKVST + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + jj) * p.ldq + col);
  }
  uint32_t meta32=0;
  unsigned long long meta64=0;
  if(tidL==8) asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(meta32) : "l"(p.ks) : "memory");
  else if(tidL==9) asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(meta32) : "l"(p.vs) : "memory");
  else if(tidL>=16 && tidL<16+L) asm volatile("ld.global.cg.u64 %0,[%1];" : "=l"(meta64) : "l"(p.cloc+b*L+tidL-16) : "memory");
  r2_vr_commit();
  if (split == 0 && tidL < L * 16) {   // the gate rows (read by the finalize) toward L2
    const __nv_bfloat16* gp = p.qkv + (b * L + (tidL >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tidL & 15)) * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
  }
  r2_vr_wait<1>();
  __syncthreads();
  R2_STAMP(1);
  if (SPEC && seq_real != seq) {   // speculated length missed: drain and re-run
    r2_vr_wait<0>();
    __syncthreads();
    return false;
  }
  // first two tiles' K / V (new rows patched after the k pass), and the next two tiles' page indices
  issue_kv(0, false);
  issue_idx(2);
  r2_vr_commit();
  if(tidL==8) *reinterpret_cast<uint32_t*>(sm+R2_OSCL)=meta32;
  else if(tidL==9) *reinterpret_cast<uint32_t*>(sm+R2_OSCL+4)=meta32;
  else if(tidL>=16 && tidL<16+L) *reinterpret_cast<unsigned long long*>(sm+R2_OCLOC+(tidL-16)*8)=meta64;
  R2_STAMP(8);
  r2_vr_wait<1>();   // aT ST1: G0 (ids) + G1 (staging) landed; G2 (tile 0) may be in flight
  __syncthreads();
  if (p.rope) {
    const int j = tidL >> 5, i = tidL & 31;
    const float ang = (float)(seq + j) * ifq[i];
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    float sv, cv;
    __sincosf(rr, &sv, &cv);
    cs[tidL] = cv; sn[tidL] = sv;
  }
  __syncthreads();
  R2_STAMP(9);
  const float kscale = scl[0], vscale = scl[1];
  const float ssc = p.ssc * kscale * 8.f;   // xFa F16S: q pre-scaled by 1/8
  // q pass: unit-RMS (+RoPE) queries -> e4m3, SW64 rows (j * 8 + head) per KV head; 4 threads per row, 16 dims each
  {
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int rr = ps * 64 + (tidL >> 2), j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16 + 8);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y; x[8 + 2 * e] = fb.x; x[9 + 2 * e] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r * 0.125f;   // xFa F16S
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = cs[j * 32 + i], s = sn[j * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      const int hk = hh >> 3, r4 = j * 8 + (hh & 7);
      *reinterpret_cast<uint4*>(sm + R2_OQ8 + hk * 4096 + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(r2_vr_e4x4(x[0], x[1], x[2], x[3]), r2_vr_e4x4(x[4], x[5], x[6], x[7]), r2_vr_e4x4(x[8], x[9], x[10], x[11]),
                     r2_vr_e4x4(x[12], x[13], x[14], x[15]));
    }
  }
  // aT ST1: tile 1's K/V (+ tile 3's page ids) only now, behind tile 0 in the DRAM queues (G3, same group order as before)
  if (1 < ntiles) issue_kv(1, false);
  issue_idx(3);
  r2_vr_commit();
  r2_vr_pfence();
  R2_STAMP(10);
  // the block's new keys / values: rmsnorm (+RoPE) keys, e4m3 at the cache scales; the split holding a row writes it to the cache
  if (has_new) {
    const int rr = tidL >> 3, part = tidL & 7;
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const uint4 kv = *reinterpret_cast<const uint4*>(kvst + rr * 64 + part * 8);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h2[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = r2_vr_osum(ss);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = cs[jj * 32 + i], s = sn[jj * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) { w0 |= r2_vr_e4(x[e] * sc) << (8 * e); w1 |= r2_vr_e4(x[4 + e] * sc) << (8 * e); }
    *reinterpret_cast<uint2*>(sm + (kind == 0 ? R2_OKN : R2_OVN) + jj * 128 + hh * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    if (pos >= start && pos < end) {
      const uint32_t off = ((uint32_t)clo[jj] << p.lrb) + (uint32_t)((2 * pair + hh) * 64 + part * 8);
      *reinterpret_cast<uint2*>((kind == 0 ? p.kc : p.vc) + off) = make_uint2(w0, w1);
    }
  }
  __syncthreads();
  R2_STAMP(11);
  if (has_new) {   // the new rows of the two tiles already in flight
    for (int x = 0; x < R2_ST - 1 && x < ntiles; ++x) {
      const int st = x % R2_ST;
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k, pos = start + x * 64 + r;
        if (pos >= seq && pos < end) {
          const int so = r * 128 + ((cch ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(sm + R2_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + R2_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + R2_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + R2_OVN + (pos - seq) * 128 + cch * 16);
        }
      }
    }
    r2_vr_pfence();
  }
  R2_STAMP(2);
  // ---- main loop: warpgroup hk = KV head, warp wsub = tokens 2 wsub, 2 wsub + 1 (rows g / g + 8 of its m16 slice)
  const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  float cr0 = 0.f, cr1 = 0.f, th0 = 0.f, th1 = 0.f; const float tA_is = __fdividef(1.f, ssc);
  bool first = true;
#pragma unroll
  for (int e = 0; e < 32; ++e) r2_vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) r2_vr_rf(lacc[e]);
  const int lo_all = p.window ? max(start, seq + (L - 1) - p.window + 1) : start;
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  // V^T (ldmatrix.trans of the stage, stmatrix into the SW64 72-row buffer, keys permuted to P's register order)
  const int vwq = warp & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld0 = vkey * 128 + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vsto = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st_c = 0;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + R2_OQ8 + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + R2_OK + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t QHI = (uint64_t)((512 >> 4) | (2u << 30)) << 32, KHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const uint64_t qd0 = QHI | qlo0, qd1 = QHI | (qlo0 + 2u);
  const uint32_t vsrc0 = sb + R2_OV;
  uint32_t vtb_c = sb + R2_OKVQ + hk * 4608;
  const uint32_t vtb_x = (sb + R2_OKVQ + hk * 4608) ^ (sb + R2_OKVQ + (2 + hk) * 4608);
  uint64_t vd_c = r2_vr_d64(sb + R2_OKVQ + hk * 4608);
  const uint64_t vd_x = vd_c ^ r2_vr_d64(sb + R2_OKVQ + (2 + hk) * 4608);
#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
    r2_vr_wait<R2_ST - 2>();
    __syncthreads();
    if (i == 0) R2_STAMP(12);
    const int st = st_c;
    uint32_t s[16];   // xFa F16S: f16x2 scores (register 2 nt + hf = cols 2 tig, 2 tig + 1 of row half hf of n-tile nt)
    r2_vr_wgf();
    {
      const uint32_t kl = klo0 + (uint32_t)(st * (8192 >> 4));
      xfa_qks16(s, qd0, KHI | kl, 0);
      xfa_qks16(s, qd1, KHI | (kl + 2u), 1);
    }
    r2_vr_wgc();
    // the copies of tile i + 2 (stage i - 1, freed by the barrier above) and the page indices of tile i + 4
    if (i + R2_ST - 1 < ntiles) issue_kv(i + R2_ST - 1, true);
    issue_idx(i + 2 * R2_ST - 2);
    r2_vr_commit();
    if (i == 0) {   // the ones rows (64..71) of this head's two V^T buffers
      const int wt = tid & 127;
      *reinterpret_cast<uint2*>(sm + R2_OKVQ + ((wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
    }
    {
      const uint32_t vsrc = vsrc0 + st * 8192;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vsrc + (u ? (vld0 ^ 32u) : vld0)));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + vsto + 2048 * u),
                     "r"(r2_vr_prmt(r0, r1, vsel0)), "r"(r2_vr_prmt(r0, r1, vsel1)), "r"(r2_vr_prmt(r2, r3, vsel0)), "r"(r2_vr_prmt(r2, r3, vsel1)) : "memory");
      }
    }
    r2_vr_wgw();
#pragma unroll
    for (int e = 0; e < 16; ++e) r2_vr_ru(s[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) r2_vr_ru(pa[e >> 2][e & 3]);
    const int t0 = start + i * 64;
    if (!((t0 >= lo_all) && (t0 + 63 <= hi_all))) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int pos = t0 + 8 * nt + 2 * tig;
          const bool k0 = !(pos < vlo || pos > vhi), k1 = !(pos + 1 < vlo || pos + 1 > vhi);
          s[2 * nt + hf] = (s[2 * nt + hf] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
        }
      }
    }
    float rlo, rhi;   // tA T: balanced raw row-max trees (ssc > 0: compared against the raw thresholds)
    {
      const uint32_t a01 = xfa_hmax2(s[0], s[2]), a23 = xfa_hmax2(s[4], s[6]), a45 = xfa_hmax2(s[8], s[10]), a67 = xfa_hmax2(s[12], s[14]);
      const uint32_t b01 = xfa_hmax2(s[1], s[3]), b23 = xfa_hmax2(s[5], s[7]), b45 = xfa_hmax2(s[9], s[11]), b67 = xfa_hmax2(s[13], s[15]);
      rlo = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(a01, a23), xfa_hmax2(a45, a67)));
      rhi = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(b01, b23), xfa_hmax2(b45, b67)));
    }
    float mlo, mhi;
    float dlo, dhi;
    if (first) {
      mlo = r2_vr_qmax(rlo * ssc); mhi = r2_vr_qmax(rhi * ssc);
      dlo = (mlo == -INFINITY) ? 0.f : mlo; dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr0 = dlo; cr1 = dhi;
      th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      first = false;
    } else {
      dlo = cr0; dhi = cr1;
      if (__any_sync(0xffffffffu, rlo > th0 || rhi > th1)) {   // (rare) the offsets move to the row maxima
        mlo = r2_vr_qmax(rlo * ssc); mhi = r2_vr_qmax(rhi * ssc);
        const float nlo = fmaxf(mlo, cr0), nhi = fmaxf(mhi, cr1);
        const float alo = r2_vr_ex2(cr0 - nlo), ahi = r2_vr_ex2(cr1 - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr0 = nlo; cr1 = nhi; dlo = nlo; dhi = nhi;
        th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      }
    }
    // P = 2^(s ssc - offset) in e4m3, each 32-key half's PV issued as soon as it is packed
    const float mdlo = 196608.f - dlo, mdhi = 196608.f - dhi;
    const float vs8 = 8.f * ssc, vc8lo = 55.625f - 8.f * dlo, vc8hi = 55.625f - 8.f * dhi; (void)vs8; (void)vc8lo; (void)vc8hi;
    const uint32_t vs8h = xfa_h2(vs8), vc8loh = xfa_h2(vc8lo), vc8hih = xfa_h2(vc8hi);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t* sv = s + 8 * kk;
#if FV_SX
      pa[kk][0] = prmt(xfa_sx16nc(sv[0], vs8h, vc8loh), xfa_sx16nc(sv[2], vs8h, vc8loh), 0x6420u);
      pa[kk][1] = prmt(xfa_sx16nc(sv[1], vs8h, vc8hih), xfa_sx16nc(sv[3], vs8h, vc8hih), 0x6420u);
      pa[kk][2] = prmt(xfa_sx16nc(sv[4], vs8h, vc8loh), xfa_sx16nc(sv[6], vs8h, vc8loh), 0x6420u);
      pa[kk][3] = prmt(xfa_sx16nc(sv[5], vs8h, vc8hih), xfa_sx16nc(sv[7], vs8h, vc8hih), 0x6420u);
#else
      pa[kk][0] = r2_vr_e4x4(r2_vr_ex2b(sv[0], ssc, mdlo), r2_vr_ex2b(sv[1], ssc, mdlo), r2_vr_ex2(fmaf(sv[4], ssc, -dlo)), r2_vr_ex2(fmaf(sv[5], ssc, -dlo)));
      pa[kk][1] = r2_vr_e4x4(r2_vr_ex2b(sv[2], ssc, mdhi), r2_vr_ex2b(sv[3], ssc, mdhi), r2_vr_ex2(fmaf(sv[6], ssc, -dhi)), r2_vr_ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = r2_vr_e4x4(r2_vr_ex2b(sv[8], ssc, mdlo), r2_vr_ex2b(sv[9], ssc, mdlo), r2_vr_ex2(fmaf(sv[12], ssc, -dlo)), r2_vr_ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = r2_vr_e4x4(r2_vr_ex2b(sv[10], ssc, mdhi), r2_vr_ex2b(sv[11], ssc, mdhi), r2_vr_ex2(fmaf(sv[14], ssc, -dhi)), r2_vr_ex2(fmaf(sv[15], ssc, -dhi)));
#endif
      if (kk == 0) {   // every warp of this head has written its V^T rows
        r2_vr_pfence();
        r2_vr_wgbar(hk);
#pragma unroll
        for (int e = 0; e < 32; ++e) r2_vr_rf(o[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) r2_vr_rf(lacc[e]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) r2_vr_ru(pa[kk][e]);
      r2_vr_wgf();
      r2_vr_pv(o, lacc, pa[kk], vd_c + 2 * kk);
      r2_vr_wgc();
    }
    r2_vr_wgw();
#pragma unroll
    for (int e = 0; e < 32; ++e) r2_vr_rf(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) r2_vr_rf(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) r2_vr_ru(pa[e >> 2][e & 3]);
    if (i == 0) R2_STAMP(13);
    if (++st_c == R2_ST) st_c = 0;
    vtb_c ^= vtb_x;
    vd_c ^= vd_x;
  }
  R2_STAMP(3);
  // ---- merge: the partial at the fixed reference 2^mref, 16-byte reds into workspace copy `copy`
  {
    const float mr0 = first ? -INFINITY : cr0, mr1 = first ? -INFINITY : cr1;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = 2 * wsub + hf, hh = hk * 8 + g;
      const float lsum = r2_vr_qsum(0.25f * lacc[2 * hf]);
      const float m = hf ? mr1 : mr0;
      const float f = (m == -INFINITY) ? 0.f : r2_vr_ex2(m - p.mref);
      __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((STM ? bp * p.ns + split : bp * p.nc + copy) * L + j) * 16 + hh) * 64;
#if R2_R16
      if (!STM) {   // aD3 R16: quad transpose of the bf16x2 words -> lane tig holds tiles tig, tig + 4 (8 dims each), one 16-B op per tile
        uint32_t Wd[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) Wd[t] = r2_vr_bf2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
        const bool hi2 = (tig & 2) != 0, hi1 = (tig & 1) != 0;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
          const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);   // src tig ^ 2
          const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);   // src tig ^ 1, tig ^ 3
          const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
          const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
          __nv_bfloat16* ad = acc + 8 * (4 * blk + tig);
          if (STM) __stcg(reinterpret_cast<uint4*>(ad), make_uint4(w0, w1, w2, w3));
          else asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(ad), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
      else
#endif
      {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[4 * t + 2 * hf] * f, a1 = o[4 * t + 2 * hf + 1] * f;
        const float b0 = o[4 * t + 4 + 2 * hf] * f, b1 = o[4 * t + 4 + 2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        if (STM) __stcg(reinterpret_cast<uint2*>(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)), make_uint2(r2_vr_bf2(odd ? r0 : a0, odd ? r1 : a1), r2_vr_bf2(odd ? b0 : r0, odd ? b1 : r1)));
        else r2_vr_red4h(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
      }
      if (tig == 0) {
        if (STM) __stcg(p.wl + ((bp * p.ns + split) * L + j) * 16 + hh, lsum * f);
        else r2_vr_red1(p.wl + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
  }
  // the split count and this split's slice of the 128 rows (before the wait)
  int nact = nact0;
  int R = (L * 16 + nact - 1) / nact;
  asm volatile("" : "+r"(nact), "+r"(R));
  const int fin_index=nact-1-split;
  // the gate rows of this split's first finalize pass, loaded before the wait (they do not depend on other splits)
  uint4 g0 = make_uint4(0, 0, 0, 0);
  if (COOP) {
    const int rr0 = fin_index * R + (tid >> 3);
    if (rr0 < min(L * 16, fin_index * R + R) && (tid >> 3) < 32)
      g0 = *reinterpret_cast<const uint4*>(p.qkv + (b * L + (rr0 >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr0 & 15)) * 64 + (tid & 7) * 8);
  }
  R2_STAMP(7);
  __syncthreads();
  int* flag = reinterpret_cast<int*>(sm + R2_OSENSE + 4);
  if (COOP) {
    // Every active CTA increments once. The final increment wraps to zero.
    // No subsequent launch can begin before every CTA finishes this launch,
    // so zero remains a stable completion value for all participating CTAs.
    if(tid==0) {
      unsigned old;
      unsigned* c=reinterpret_cast<unsigned*>(p.cnt+R2_TK+bp);
      asm volatile("atom.acq_rel.gpu.global.inc.u32 %0,[%1],%2;" : "=r"(old) : "l"(c),"r"((unsigned)nact-1u) : "memory");
      R2_STAMP(14);
      if(old!=(unsigned)nact-1u && fin_index*R<L*16) {
        unsigned v,n=0;
        for(;;) {
          asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(c) : "memory");
          if(v==0) break;
          if(++n>(1u<<24)) r2_vr_trap();
          __nanosleep(64);
        }
      }
    }
    __syncthreads();
    R2_STAMP(4);
  } else {
    if (tid == 0) {
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p.cnt + R2_TK + bp), "r"(mine) : "memory");
      *flag = old + mine == nkeys;
      if (old + mine == nkeys) p.cnt[R2_TK + bp] = 0;
    }
    __syncthreads();
    R2_STAMP(4);
    if (!*flag) return true;
    nact = STM ? nact0 : 1; R = L * 16;
  }
  if(COOP && fin_index*R>=L*16) return true;
  // ---- finalize rows [r_lo, r_hi): sum the copies (re-zeroing them), rmsnorm(acc / l) * sigmoid(gate)
  const int r_lo = (COOP ? fin_index : 0) * R, r_hi = min(L * 16, r_lo + R);
  const int part = tid & 7;
  if constexpr (STM) {
  // the splits' stored partials: rows in passes of rpp; per row, ngrp thread groups take every ngrp-th split, then group 0
  // adds the groups' sums (smem) and finishes the row
  {
    const int rpp = min(R, 32), ngrp = 32 / rpp, sl = tid >> 3, rin = sl % rpp, grp = sl / rpp;
    float* xs = reinterpret_cast<float*>(sm + R2_OK);
    r2_vr_wait<0>();
    for (int rb = r_lo; rb < r_hi; rb += rpp) {
      const int rr = rb + rin;
      const bool live = rr < r_hi, act = live && grp < ngrp;
      const int j = live ? rr >> 4 : 0, hh = live ? rr & 15 : 0;
      const uint4 graw = (COOP && rb == r_lo) ? g0 : (live && grp == 0) ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                                            : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      if (act) {
#pragma unroll 4
        for (int sp = grp; sp < nact; sp += ngrp) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.ns + sp) * L + j) * 16 + hh) * 64 + part * 8;
          lsum += __ldcg(p.wl + ((bp * p.ns + sp) * L + j) * 16 + hh);
          r2_vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
        }
      }
      if (ngrp > 1) {
        float* mine = xs + tid * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = y[e];
        mine[8] = lsum;
        __syncthreads();
        if (grp == 0) {
          for (int gq = 1; gq < ngrp; ++gq) {
            const float* o2 = xs + ((gq * rpp + rin) * 8 + part) * 9;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] += o2[e];
            lsum += o2[8];
          }
        }
        __syncthreads();
      }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
      ss = r2_vr_osum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * r2_vr_sig(gt.x), y[2 * e + 1] * rn * r2_vr_sig(gt.y));
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (live && grp == 0) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  } else {
  for (int rb = r_lo; rb < r_hi; rb += NT / 8) {
    const int rr = rb + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw = (COOP && rb == r_lo) ? g0 : act ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (act) {
      if (p.nc == 8) {
        uint4 xa[8]; float lc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          xa[c] = __ldcg(reinterpret_cast<const uint4*>(a));
          lc[c] = __ldcg(p.wl + ((bp * 8 + c) * L + j) * 16 + hh);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          r2_vr_unbf8(xa[c], y);
          lsum += lc[c];
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
        }
      } else if (p.nc <= 4) {   // aC UFIN: every copy's loads in flight before any accumulate / re-zero
        uint4 xa[4]; float lc4[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          xa[c] = make_uint4(0u, 0u, 0u, 0u); lc4[c] = 0.f;
          if (c < p.nc) {
            xa[c] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8));
            lc4[c] = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (c < p.nc) {
            r2_vr_unbf8(xa[c], y); lsum += lc4[c];
            *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
            if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
          }
        }
      } else {
#pragma unroll 1
        for (int c = 0; c < p.nc; ++c) {
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          r2_vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
          const float lc = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          lsum += lc;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
    ss = r2_vr_osum(ss);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * r2_vr_sig(gt.x), y[2 * e + 1] * rn * r2_vr_sig(gt.y));
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  }
  R2_STAMP(5);
  if (R2_DBG && tid == 0) g_r2_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 6] = 1;
  __syncthreads();
  return true;
}

template <bool SPEC, bool COOP, bool STM>
__global__ void __launch_bounds__(R2_NT, 2) r2_vr_kernel(const __grid_constant__ R2P pin) {
  R2P p=pin; p.rope=0; p.window=0; p.Hq=16; p.Hkv=2; p.lp=0; p.P=1; p.lrb=7; p.ldq=2304; p.nc=8;
  extern __shared__ __align__(1024) uint8_t r2_vr_raw[];
  uint8_t* sm = r2_vr_raw + ((1024u - (r2_vr_sa(r2_vr_raw) & 1023u)) & 1023u);
  R2_STAMP(0);
  if (R2_DBG && threadIdx.x == 0) { unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    g_r2_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 15] = smid; }
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  constexpr int L = 8;
  const int seq_ld = __ldg(p.seq + b);
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int nkeys = seq + L - lo;
    // whole 64-key tiles per split: ceil(tiles / splits) via the host's magic multiplier ceil(2^32 / splits)
    const int ntl = ((nkeys + 63) >> 6) + p.ns - 1;
    const int chunk = (p.magic ? (int)__umulhi((unsigned)ntl, p.magic) : ntl) << 6;
    int start = lo + split * chunk, end = min(seq + L, start + chunk);
    int nact = (nkeys + chunk - 1) / chunk;
    // vAc: uneven whole-tile shares by dispatch wave (the first-dispatched split of an SM pair wins the schedulers):
    // splits < H weigh p.w0 / 1024 of a later split; only when every split keeps >= 1 tile (all splits active)
#if R2_UNEV
    const int tt = (nkeys + 63) >> 6;
    if (p.unev > 0 && tt >= 2 * p.ns) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.ns, H) + 1024LL * max(0, p.ns - H);
      const long long ws_ = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long we_ = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(tt * ws_ / wn) * 64;
      end = min(seq + L, lo + (int)(tt * we_ / wn) * 64);
      nact = p.ns;
    }
#endif
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      return;   // no keys: not counted by the finalize (nact counts the splits with keys)
    }
    if (r2_vr_split<SPEC, COOP, STM>(p, sm, b, pair, split, start, end, seq, nkeys, nact, SPEC ? seq_ld : seq)) return;
    seq = seq_ld;
  }
}

template <bool SPEC, bool COOP, bool STM> static void r2_vr_setup() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(r2_vr_kernel<SPEC, COOP, STM>, cudaFuncAttributeMaxDynamicSharedMemorySize, R2_SMEM + 1024); set = true; }
}
int r2_vr_occupancy() {
  int n = 0; r2_vr_setup<false, true, false>();
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, r2_vr_kernel<false, true, false>, R2_NT, R2_SMEM + 1024);
  return n;
}
void r2_vr_dbg_read(long dst) { cudaMemcpyFromSymbol((void*)dst, g_r2_vrdbg, sizeof(g_r2_vrdbg)); }
void r2_vr_dbg_clr() { static unsigned long long z[4096 * 16]; cudaMemcpyToSymbol(g_r2_vrdbg, z, sizeof(z)); }
void r2_vr_launch(long qkv, long seq, long cloc, long kc, long vc, long pt, long ks, long vs, long invf, long out, long wacc, long wl,
               long cnt, int B, int Hq, int Hkv, int P, int max_pages, int ldq, int window, int rope, int ns, int nc,
               double ssc, double mref, int spec, int coop, long stream, int unev, int w0, int stm) {
  R2P p;
  p.qkv = (const __nv_bfloat16*)qkv; p.seq = (const int*)seq; p.cloc = (const long long*)cloc;
  p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc; p.pt = (const int*)pt; p.ks = (const float*)ks; p.vs = (const float*)vs;
  p.invf = (const float*)invf; p.out = (__nv_bfloat16*)out; p.wacc = (float*)wacc; p.wl = (float*)wl; p.cnt = (int*)cnt;
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.P = P; p.lp = 0; while ((1 << p.lp) < P) ++p.lp;
  p.lrb = 0; while ((1 << p.lrb) < Hkv * 64) ++p.lrb;
  p.max_pages = max_pages; p.ldq = ldq; p.window = 0; p.rope = 0; p.ns = ns; p.nc = nc;
  p.magic = (ns >= 2 && ns <= 1024) ? (unsigned)(((1ull << 32) + (unsigned long long)ns - 1) / (unsigned long long)ns) : 0u;
  p.ssc = (float)ssc; p.mref = (float)mref; p.unev = unev; p.w0 = w0;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(ns, B, Hkv / 2); lc.blockDim = dim3(R2_NT); lc.dynamicSmemBytes = R2_SMEM + 1024;
  lc.stream = (cudaStream_t)stream;
#define R2_L(S, C, M) do { r2_vr_setup<S, C, M>(); cudaLaunchKernelEx(&lc, r2_vr_kernel<S, C, M>, p); } while (0)
  if(spec) R2_L(true,true,false); else R2_L(false,true,false);
#undef R2_L
}

// ---------------- vAc vr: per-request q_len-8 split-KV kernel, FP8 wgmma, in-kernel cooperative finalize ----------------
// Algorithm, layout, tiles, warp roles and synchronization:
//
//   grid (splits, requests, KV-head pairs), 256 threads = 2 warpgroups (one per KV head of the pair, M = 64 rows =
//   8 tokens x 8 heads), 2 CTAs/SM; each thread issues its own cp.async gathers of whole 128-B cache rows into a 3-stage
//   SW128 ring (page indices two tiles ahead, 6 slots); e4m3 queries (unit-RMS, RoPE) in an SW64 smem tile (SS QK^T
//   wgmma), V^T per tile by ldmatrix.trans / stmatrix into an SW64 buffer with 8 rows of e4m3 ones (the RS FP8 PV wgmma
//   m64n72k32 also yields the row sums), each PV half issued as soon as its P is packed; lazy softmax offset (moves only
//   when a tile's max exceeds it by 8); fp32 red.add (16-byte) of the partial at a fixed reference into nc workspace
//   copies; cooperative finalize (all splits of a request resident: a per-request arrival counter with per-launch parity,
//   every split normalizes a slice of the 128 rows and re-zeroes it). One request with page size 1: the context length
//   is speculated from the page-table width (checked before any use; a miss re-runs with the real length).
#ifndef VR_DBG
#define VR_DBG 0
#ifndef VR_R16
#define VR_R16 1   // aD3 16-B vr merge writes; 0 = kill switch
#endif
#endif
#ifndef VR_UNEV
#define VR_UNEV 0    // uneven shares by dispatch wave (measured slower on c7: the pair SMs are bandwidth-bound)
#endif
#define VR_NT 256
#define VR_ST 3
#define VR_IS 6
// shared memory layout (bytes from the 1024-aligned base)
#define VR_OK 0
#define VR_OV (VR_ST * 8192)
#define VR_OIDX (2 * VR_ST * 8192)
#define VR_OKVQ (VR_OIDX + 2048)            // q staging (bf16 128 x 64), then V^T: 2 buffers x 2 heads x 4608
#define VR_OQ8 (VR_OKVQ + 18432)            // e4m3 queries, 2 heads x 64 rows x 64 B (SW64)
#define VR_OKVST (VR_OQ8 + 8192)            // raw new k / v rows (bf16 32 x 64)
#define VR_OKN (VR_OKVST + 4096)            // new keys e4m3 [8][128]
#define VR_OVN (VR_OKN + 1024)
#define VR_OCS (VR_OVN + 1024)
#define VR_OSN (VR_OCS + 1024)
#define VR_OIF (VR_OSN + 1024)
#define VR_OSCL (VR_OIF + 128)
#define VR_OCLOC (VR_OSCL + 16)
#define VR_OSENSE (VR_OCLOC + 64)
#define VR_SMEM (VR_OSENSE + 16)
// counter workspace (int32): [0, 4096) and [4096, 8192) the two parity arrival counters, [8192, 12288) the epochs,
// [12288, 16384) the last-CTA tickets of non-cooperative launches (zero at entry and exit)
#define VR_CB 4096
#define VR_EP 8192
#define VR_TK 12288

struct VRP {
  const __nv_bfloat16* qkv; const int* seq; const long long* cloc;
  uint8_t* kc; uint8_t* vc; const int* pt; const float* ks; const float* vs; const float* invf;
  __nv_bfloat16* out; float* wacc; float* wl; int* cnt;
  int B, Hq, Hkv, lp, P, max_pages, ldq, lrb, window, rope, ns, nc;
  unsigned magic; float ssc, mref; int unev, w0;
};

__device__ __forceinline__ uint32_t vr_sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void vr_cp16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void vr_cp16p(uint32_t d, const void* s, int n, bool pr) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}" :: "r"(d), "l"(s), "r"(n), "r"((int)pr));
}
__device__ __forceinline__ void vr_cp4(uint32_t d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void vr_commit() { asm volatile("cp.async.commit_group;" ::); }
template <int N> __device__ __forceinline__ void vr_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ void vr_wgbar(int h) { asm volatile("bar.sync %0, 128;" :: "r"(3 + h) : "memory"); }
__device__ __forceinline__ float vr_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t vr_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ uint32_t vr_e4x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t vr_e4(float x) { return (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
// aA2 X: 2^(s ssc - d) for an e4m3 P without MUFU; md = 1.5 2^17 - d; x clamped at -24 (P = 0 in e4m3; masked keys)
__device__ __forceinline__ float vr_ex2b(float sv, float ssc, float md) {
  const float v = fmaxf(fmaf(sv, ssc, md), 196584.f);
  return __uint_as_float(__float_as_uint(v) * 131072u + (0x3F800000u - 361140u));
}
__device__ __forceinline__ void vr_pfence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void vr_rf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void vr_ru(uint32_t& r) { asm volatile("" : "+r"(r)); }
__device__ __forceinline__ float vr_qmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float vr_qsum(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); }
__device__ __forceinline__ float vr_osum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float vr_sig(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ void vr_red4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ uint32_t vr_bf2(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void vr_red4h(__nv_bfloat16* a, float x, float y, float z, float w) {   // aT a13
  asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};" :: "l"(a), "r"(vr_bf2(x, y)), "r"(vr_bf2(z, w)) : "memory");
}
__device__ __forceinline__ void vr_unbf8(const uint4 u, float* y) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); y[2 * e] += f.x; y[2 * e + 1] += f.y; }
}
__device__ __forceinline__ void vr_red1(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(x) : "memory"); }
__device__ __forceinline__ void vr_qk(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void vr_pv(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void vr_wgf() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void vr_wgc() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void vr_wgw() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint64_t vr_d64(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __noinline__ void vr_trap() { __trap(); }
__device__ unsigned long long g_vrdbg[4096 * 16];
#define VR_STAMP(k) do { if (VR_DBG && threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); \
  g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + (k)] = _t; } } while (0)

// one split of request b: returns false when the speculated length was wrong (nothing written; re-run)
// STM: partials stored per split (plain st.cg) and summed by the finalize; else fp32 reds into nc copies
#define VR_HOIST 1
#define VR_RING 1
template <bool SPEC, bool COOP, bool STM>
__device__ __forceinline__ bool vr_split(const VRP& p, uint8_t* sm, const int b_, const int pair_, const int split_, const int start_,
                                         const int end_, const int seq_, const int nkeys_, const int nact_, const int seq_real) {
  constexpr int L = 8, NT = VR_NT, RPP = NT / 8;
  // (lane-0 broadcasts: warp-uniform values ptxas can keep in uniform registers)
  const int b = __shfl_sync(0xffffffffu, b_, 0), pair = __shfl_sync(0xffffffffu, pair_, 0), split = __shfl_sync(0xffffffffu, split_, 0);
  const int start = __shfl_sync(0xffffffffu, start_, 0), end = __shfl_sync(0xffffffffu, end_, 0), seq = __shfl_sync(0xffffffffu, seq_, 0);
  const int nkeys = __shfl_sync(0xffffffffu, nkeys_, 0), nact0 = __shfl_sync(0xffffffffu, nact_, 0);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int tig = lane & 3, g = lane >> 2;
  const int bp = b * (p.Hkv >> 1) + pair;
  const int copy = split % p.nc;
  const int ntiles = (end - start + 63) >> 6;
  const uint32_t sb = vr_sa(sm);
  int* idx = reinterpret_cast<int*>(sm + VR_OIDX);
  const __nv_bfloat16* qst = reinterpret_cast<const __nv_bfloat16*>(sm + VR_OKVQ);
  const __nv_bfloat16* kvst = reinterpret_cast<const __nv_bfloat16*>(sm + VR_OKVST);
  float* cs = reinterpret_cast<float*>(sm + VR_OCS);
  float* sn = reinterpret_cast<float*>(sm + VR_OSN);
  const float* ifq = reinterpret_cast<const float*>(sm + VR_OIF);
  const float* scl = reinterpret_cast<const float*>(sm + VR_OSCL);
  const long long* clo = reinterpret_cast<const long long*>(sm + VR_OCLOC);
  const int* ptr = p.pt + b * p.max_pages;
  const int prow = tid >> 1, phalf = tid & 1, cch = tid & 7, crow = tid >> 3;
  // page indices of tile y (one thread per row: even threads of the first 128)
  auto issue_idx = [&](int y, int is_in) {
    if (phalf == 0 && prow < 64 && y < ntiles) {
      const int pos = start + y * 64 + prow;
      if (pos < end && pos < seq) vr_cp4(sb + VR_OIDX + (((VR_RING ? is_in : y % VR_IS)) * 64 + prow) * 4, ptr + (pos >> p.lp));
    }
  };
  // K / V rows of tile x into stage x % 3 (rows crow, crow + 32; 16-B chunk cch); with_new: the block's new rows from smem
  auto issue_kv = [&](int x, bool with_new, int st_in, int is_in) {
    const int st = VR_RING ? st_in : x % VR_ST;
    const int* ix = idx + (VR_RING ? is_in : x % VR_IS) * 64;
    const uint32_t kst = sb + VR_OK + st * 8192, vst = sb + VR_OV + st * 8192;
    const uint32_t col = (uint32_t)(pair * 128 + cch * 16);
    if (with_new && p.lp == 0 && start + x * 64 + 64 <= min(end, seq)) {
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k;
        const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)ix[r] << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      }
      return;
    }
    bool gen = false;
#pragma unroll
    for (int k = 0; k < 64 / RPP; ++k) {
      const int r = crow + RPP * k;
      const int pos = start + x * 64 + r;
      const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
      if (pos < end && pos < seq) {
        const uint32_t off = ((((uint32_t)ix[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OVN + (pos - seq) * 128 + cch * 16);
          gen = true;
        }
      } else {
        *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = make_uint4(0, 0, 0, 0);
      }
    }
    if (gen) vr_pfence();
  };
  int tidL = tid;
  const bool has_new = end > seq;
  // ---- prologue: page indices of the first two tiles, q rows, new k / v rows, constants
#pragma unroll
  for (int y = 0; y < VR_ST - 1; ++y) issue_idx(y, y);
  vr_commit();
  if (SPEC) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL)); }
#pragma unroll
  for (int e0 = 0; e0 < L * 16 * 8; e0 += NT) {
    const int e = e0 + tidL, rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
    vr_cp16(sb + VR_OKVQ + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + j) * p.ldq + (16 * pair + hh) * 64 + ch * 8);
  }
  if (has_new) {
    const int e = tidL, rr = e >> 3, ch = e & 7;   // 32 rows: k (2 heads x 8 tokens), then v
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
    vr_cp16(sb + VR_OKVST + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + jj) * p.ldq + col);
  }
  if (tidL < 8) vr_cp16(sb + VR_OIF + tidL * 16, p.invf + tidL * 4);
  else if (tidL == 8) vr_cp4(sb + VR_OSCL, p.ks);
  else if (tidL == 9) vr_cp4(sb + VR_OSCL + 4, p.vs);
    else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sb + VR_OCLOC + jj * 8), "l"(p.cloc + b * L + jj));
  }
  vr_commit();
  if (split == 0 && tidL < L * 16) {   // the gate rows (read by the finalize) toward L2
    const __nv_bfloat16* gp = p.qkv + (b * L + (tidL >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tidL & 15)) * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
  }
  vr_wait<1>();
  __syncthreads();
  VR_STAMP(1);
  if (SPEC && seq_real != seq) {   // speculated length missed: drain and re-run
    vr_wait<0>();
    __syncthreads();
    return false;
  }
  // first two tiles' K / V (new rows patched after the k pass), and the next two tiles' page indices
  issue_kv(0, false, 0, 0);
  issue_idx(2, 2);
  vr_commit();
  if (1 < ntiles) issue_kv(1, false, 1, 1);
  issue_idx(3, 3);
  vr_commit();
  VR_STAMP(8);
  vr_wait<2>();
  __syncthreads();
  if (p.rope) {
    const int j = tidL >> 5, i = tidL & 31;
    const float ang = (float)(seq + j) * ifq[i];
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    float sv, cv;
    __sincosf(rr, &sv, &cv);
    cs[tidL] = cv; sn[tidL] = sv;
  }
  __syncthreads();
  VR_STAMP(9);
  const float kscale = scl[0], vscale = scl[1];
  const float ssc = p.ssc * kscale * 8.f;   // xFa F16S: q pre-scaled by 1/8
  // q pass: unit-RMS (+RoPE) queries -> e4m3, SW64 rows (j * 8 + head) per KV head; 4 threads per row, 16 dims each
  {
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int rr = ps * 64 + (tidL >> 2), j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16 + 8);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y; x[8 + 2 * e] = fb.x; x[9 + 2 * e] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r * 0.125f;   // xFa F16S
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = cs[j * 32 + i], s = sn[j * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      const int hk = hh >> 3, r4 = j * 8 + (hh & 7);
      *reinterpret_cast<uint4*>(sm + VR_OQ8 + hk * 4096 + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(vr_e4x4(x[0], x[1], x[2], x[3]), vr_e4x4(x[4], x[5], x[6], x[7]), vr_e4x4(x[8], x[9], x[10], x[11]),
                     vr_e4x4(x[12], x[13], x[14], x[15]));
    }
  }
  vr_pfence();
  VR_STAMP(10);
  // the block's new keys / values: rmsnorm (+RoPE) keys, e4m3 at the cache scales; the split holding a row writes it to the cache
  if (has_new) {
    const int rr = tidL >> 3, part = tidL & 7;
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const uint4 kv = *reinterpret_cast<const uint4*>(kvst + rr * 64 + part * 8);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h2[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = vr_osum(ss);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = cs[jj * 32 + i], s = sn[jj * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) { w0 |= vr_e4(x[e] * sc) << (8 * e); w1 |= vr_e4(x[4 + e] * sc) << (8 * e); }
    *reinterpret_cast<uint2*>(sm + (kind == 0 ? VR_OKN : VR_OVN) + jj * 128 + hh * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    if (pos >= start && pos < end) {
      const uint32_t off = ((uint32_t)clo[jj] << p.lrb) + (uint32_t)((2 * pair + hh) * 64 + part * 8);
      *reinterpret_cast<uint2*>((kind == 0 ? p.kc : p.vc) + off) = make_uint2(w0, w1);
    }
  }
  __syncthreads();
  VR_STAMP(11);
  if (has_new) {   // the new rows of the two tiles already in flight
    for (int x = 0; x < VR_ST - 1 && x < ntiles; ++x) {
      const int st = x % VR_ST;
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k, pos = start + x * 64 + r;
        if (pos >= seq && pos < end) {
          const int so = r * 128 + ((cch ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OVN + (pos - seq) * 128 + cch * 16);
        }
      }
    }
    vr_pfence();
  }
  VR_STAMP(2);
  // ---- main loop: warpgroup hk = KV head, warp wsub = tokens 2 wsub, 2 wsub + 1 (rows g / g + 8 of its m16 slice)
  const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  float cr0 = 0.f, cr1 = 0.f, th0 = 0.f, th1 = 0.f; const float tA_is = __fdividef(1.f, ssc);
  bool first = true;
#pragma unroll
  for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
  const int lo_all = p.window ? max(start, seq + (L - 1) - p.window + 1) : start;
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  // V^T (ldmatrix.trans of the stage, stmatrix into the SW64 72-row buffer, keys permuted to P's register order)
  const int vwq = warp & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld0 = vkey * 128 + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vsto = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st_c = 0;
  int rg_s2 = (VR_ST - 1) % VR_ST, rg_i2 = (VR_ST - 1) % VR_IS, rg_i4 = (2 * VR_ST - 2) % VR_IS;   // RING counters
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + VR_OQ8 + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + VR_OK + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t QHI = (uint64_t)((512 >> 4) | (2u << 30)) << 32, KHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const uint64_t qd0 = QHI | qlo0, qd1 = QHI | (qlo0 + 2u);
  const uint32_t vsrc0 = sb + VR_OV;
  uint32_t vtb_c = sb + VR_OKVQ + hk * 4608;
  const uint32_t vtb_x = (sb + VR_OKVQ + hk * 4608) ^ (sb + VR_OKVQ + (2 + hk) * 4608);
  uint64_t vd_c = vr_d64(sb + VR_OKVQ + hk * 4608);
  const uint64_t vd_x = vd_c ^ vr_d64(sb + VR_OKVQ + (2 + hk) * 4608);
#if VR_HOIST
  uint32_t hv_s0 = vsel0, hv_s1 = vsel1, hv_l0 = vsrc0 + vld0, hv_l1 = vsrc0 + (vld0 ^ 32u), hv_st = vsto;
  int hv_lo = lo_all, hv_hi = hi_all;
#endif
  {   // zSS: ones rows before the loop
    const int wt = tid & 127;
    *reinterpret_cast<uint2*>(sm + VR_OKVQ + ((wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
#if VR_HOIST
    asm volatile("" : "+r"(hv_s0), "+r"(hv_s1), "+r"(hv_l0), "+r"(hv_l1), "+r"(hv_st), "+r"(hv_lo), "+r"(hv_hi));
#endif
    vr_wait<VR_ST - 2>();
    __syncthreads();
    if (i == 0) VR_STAMP(12);
    const int st = st_c;
    uint32_t s[16];   // xFa F16S: f16x2 scores (register 2 nt + hf = cols 2 tig, 2 tig + 1 of row half hf of n-tile nt)
    vr_wgf();
    {
      const uint32_t kl = klo0 + (uint32_t)(st * (8192 >> 4));
      xfa_qks16(s, qd0, KHI | kl, 0);
      xfa_qks16(s, qd1, KHI | (kl + 2u), 1);
    }
    vr_wgc();
    // the copies of tile i + 2 (stage i - 1, freed by the barrier above) and the page indices of tile i + 4
    if (i + VR_ST - 1 < ntiles) issue_kv(i + VR_ST - 1, true, rg_s2, rg_i2);
    issue_idx(i + 2 * VR_ST - 2, rg_i4);
    vr_commit();
#if VR_HOIST
    {
      const uint32_t so = (uint32_t)st * 8192u;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"((u ? hv_l1 : hv_l0) + so));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + hv_st + 2048u * u),
                     "r"(vr_prmt(r0, r1, hv_s0)), "r"(vr_prmt(r0, r1, hv_s1)), "r"(vr_prmt(r2, r3, hv_s0)), "r"(vr_prmt(r2, r3, hv_s1)) : "memory");
      }
    }
#else
    {
      const uint32_t vsrc = vsrc0 + st * 8192;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vsrc + (u ? (vld0 ^ 32u) : vld0)));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + vsto + 2048 * u),
                     "r"(vr_prmt(r0, r1, vsel0)), "r"(vr_prmt(r0, r1, vsel1)), "r"(vr_prmt(r2, r3, vsel0)), "r"(vr_prmt(r2, r3, vsel1)) : "memory");
      }
    }
#endif
    vr_wgw();
#pragma unroll
    for (int e = 0; e < 16; ++e) vr_ru(s[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    const int t0 = start + i * 64;
#if VR_HOIST
    if (!((t0 >= hv_lo) && (t0 + 63 <= hv_hi))) {
#else
    if (!((t0 >= lo_all) && (t0 + 63 <= hi_all))) {
#endif
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int pos = t0 + 8 * nt + 2 * tig;
          const bool k0 = !(pos < vlo || pos > vhi), k1 = !(pos + 1 < vlo || pos + 1 > vhi);
          s[2 * nt + hf] = (s[2 * nt + hf] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
        }
      }
    }
    float rlo, rhi;   // tA T: balanced raw row-max trees (ssc > 0: compared against the raw thresholds)
    {
      const uint32_t a01 = xfa_hmax2(s[0], s[2]), a23 = xfa_hmax2(s[4], s[6]), a45 = xfa_hmax2(s[8], s[10]), a67 = xfa_hmax2(s[12], s[14]);
      const uint32_t b01 = xfa_hmax2(s[1], s[3]), b23 = xfa_hmax2(s[5], s[7]), b45 = xfa_hmax2(s[9], s[11]), b67 = xfa_hmax2(s[13], s[15]);
      rlo = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(a01, a23), xfa_hmax2(a45, a67)));
      rhi = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(b01, b23), xfa_hmax2(b45, b67)));
    }
    float mlo, mhi;
    float dlo, dhi;
    if (first) {
      mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
      dlo = (mlo == -INFINITY) ? 0.f : mlo; dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr0 = dlo; cr1 = dhi;
      th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      first = false;
    } else {
      dlo = cr0; dhi = cr1;
      if (__any_sync(0xffffffffu, rlo > th0 || rhi > th1)) {   // (rare) the offsets move to the row maxima
        mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
        const float nlo = fmaxf(mlo, cr0), nhi = fmaxf(mhi, cr1);
        const float alo = vr_ex2(cr0 - nlo), ahi = vr_ex2(cr1 - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr0 = nlo; cr1 = nhi; dlo = nlo; dhi = nhi;
        th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      }
    }
    // P = 2^(s ssc - offset) in e4m3, each 32-key half's PV issued as soon as it is packed
    const float mdlo = 196608.f - dlo, mdhi = 196608.f - dhi;
    const float vs8 = 8.f * ssc, vc8lo = 55.625f - 8.f * dlo, vc8hi = 55.625f - 8.f * dhi; (void)vs8; (void)vc8lo; (void)vc8hi;
    const uint32_t vs8h = xfa_h2(vs8), vc8loh = xfa_h2(vc8lo), vc8hih = xfa_h2(vc8hi);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t* sv = s + 8 * kk;
#if FV_SX
      pa[kk][0] = prmt(xfa_sx16nc(sv[0], vs8h, vc8loh), xfa_sx16nc(sv[2], vs8h, vc8loh), 0x6420u);
      pa[kk][1] = prmt(xfa_sx16nc(sv[1], vs8h, vc8hih), xfa_sx16nc(sv[3], vs8h, vc8hih), 0x6420u);
      pa[kk][2] = prmt(xfa_sx16nc(sv[4], vs8h, vc8loh), xfa_sx16nc(sv[6], vs8h, vc8loh), 0x6420u);
      pa[kk][3] = prmt(xfa_sx16nc(sv[5], vs8h, vc8hih), xfa_sx16nc(sv[7], vs8h, vc8hih), 0x6420u);
#else
      pa[kk][0] = vr_e4x4(vr_ex2b(sv[0], ssc, mdlo), vr_ex2b(sv[1], ssc, mdlo), vr_ex2(fmaf(sv[4], ssc, -dlo)), vr_ex2(fmaf(sv[5], ssc, -dlo)));
      pa[kk][1] = vr_e4x4(vr_ex2b(sv[2], ssc, mdhi), vr_ex2b(sv[3], ssc, mdhi), vr_ex2(fmaf(sv[6], ssc, -dhi)), vr_ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = vr_e4x4(vr_ex2b(sv[8], ssc, mdlo), vr_ex2b(sv[9], ssc, mdlo), vr_ex2(fmaf(sv[12], ssc, -dlo)), vr_ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = vr_e4x4(vr_ex2b(sv[10], ssc, mdhi), vr_ex2b(sv[11], ssc, mdhi), vr_ex2(fmaf(sv[14], ssc, -dhi)), vr_ex2(fmaf(sv[15], ssc, -dhi)));
#endif
      if (kk == 0) {   // every warp of this head has written its V^T rows
        vr_pfence();
        vr_wgbar(hk);
#pragma unroll
        for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) vr_ru(pa[kk][e]);
      vr_wgf();
      vr_pv(o, lacc, pa[kk], vd_c + 2 * kk);
      vr_wgc();
    }
    vr_wgw();
#pragma unroll
    for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    if (i == 0) VR_STAMP(13);
    if (++st_c == VR_ST) st_c = 0;
    rg_s2 = (rg_s2 == VR_ST - 1) ? 0 : rg_s2 + 1; rg_i2 = (rg_i2 == VR_IS - 1) ? 0 : rg_i2 + 1; rg_i4 = (rg_i4 == VR_IS - 1) ? 0 : rg_i4 + 1;
    vtb_c ^= vtb_x;
    vd_c ^= vd_x;
  }
  VR_STAMP(3);
  // ---- merge: the partial at the fixed reference 2^mref, 16-byte reds into workspace copy `copy`
  {
    const float mr0 = first ? -INFINITY : cr0, mr1 = first ? -INFINITY : cr1;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = 2 * wsub + hf, hh = hk * 8 + g;
      const float lsum = vr_qsum(0.25f * lacc[2 * hf]);
      const float m = hf ? mr1 : mr0;
      const float f = (m == -INFINITY) ? 0.f : vr_ex2(m - p.mref);
      __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((STM ? bp * p.ns + split : bp * p.nc + copy) * L + j) * 16 + hh) * 64;
#if VR_R16
      if (!STM) {   // aD3 R16: quad transpose of the bf16x2 words -> lane tig holds tiles tig, tig + 4 (8 dims each), one 16-B op per tile
        uint32_t Wd[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) Wd[t] = vr_bf2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
        const bool hi2 = (tig & 2) != 0, hi1 = (tig & 1) != 0;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
          const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);   // src tig ^ 2
          const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);   // src tig ^ 1, tig ^ 3
          const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
          const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
          __nv_bfloat16* ad = acc + 8 * (4 * blk + tig);
          if (STM) __stcg(reinterpret_cast<uint4*>(ad), make_uint4(w0, w1, w2, w3));
          else asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(ad), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
      else
#endif
      {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[4 * t + 2 * hf] * f, a1 = o[4 * t + 2 * hf + 1] * f;
        const float b0 = o[4 * t + 4 + 2 * hf] * f, b1 = o[4 * t + 4 + 2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        if (STM) __stcg(reinterpret_cast<uint2*>(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)), make_uint2(vr_bf2(odd ? r0 : a0, odd ? r1 : a1), vr_bf2(odd ? b0 : r0, odd ? b1 : r1)));
        else vr_red4h(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
      }
      if (tig == 0) {
        if (STM) __stcg(p.wl + ((bp * p.ns + split) * L + j) * 16 + hh, lsum * f);
        else vr_red1(p.wl + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
  }
  // the split count and this split's slice of the 128 rows (before the wait)
  int nact = nact0;
  int R = (L * 16 + nact - 1) / nact;
  asm volatile("" : "+r"(nact), "+r"(R));
  // the gate rows of this split's first finalize pass, loaded before the wait (they do not depend on other splits)
  uint4 g0 = make_uint4(0, 0, 0, 0);
  if (COOP) {
    const int rr0 = split * R + (tid >> 3);
    if (rr0 < min(L * 16, split * R + R) && (tid >> 3) < 32)
      g0 = *reinterpret_cast<const uint4*>(p.qkv + (b * L + (rr0 >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr0 & 15)) * 64 + (tid & 7) * 8);
  }
  VR_STAMP(7);
  __syncthreads();
  int* flag = reinterpret_cast<int*>(sm + VR_OSENSE + 4);
  if (COOP) {
    // every split of the request: arrival counter (keys) with per-launch parity; the last arrival clears the other
    // parity's counter and advances the epoch; the others wait until all keys have arrived
    // aV K7 (port of cA r3a / Codex cb10 from r2_vr): every active split increments the VR_TK ticket once with a
    // self-wrapping atom.inc (wraps at nact - 1, so the final arrival leaves 0 = the slot's between-launch value);
    // the others wait for 0. No epoch / parity counters. The next launch cannot start before every CTA exits.
    if (tid == 0) {
      unsigned old;
      unsigned* c = reinterpret_cast<unsigned*>(p.cnt + VR_TK + bp);
      asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"((unsigned)nact - 1u) : "memory");
      VR_STAMP(14);
      if (old != (unsigned)nact - 1u) {
        unsigned v, n = 0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          if (v == 0) break;
          if (++n > (1u << 24)) vr_trap();
          __nanosleep(64);
        }
      }
    }
    __syncthreads();
    VR_STAMP(4);
  } else {
    if (tid == 0) {
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p.cnt + VR_TK + bp), "r"(mine) : "memory");
      *flag = old + mine == nkeys;
      if (old + mine == nkeys) p.cnt[VR_TK + bp] = 0;
    }
    __syncthreads();
    VR_STAMP(4);
    if (!*flag) return true;
    nact = STM ? nact0 : 1; R = L * 16;
  }
  // ---- finalize rows [r_lo, r_hi): sum the copies (re-zeroing them), rmsnorm(acc / l) * sigmoid(gate)
  const int r_lo = (COOP ? split : 0) * R, r_hi = min(L * 16, r_lo + R);
  const int part = tid & 7;
  if constexpr (STM) {
  // the splits' stored partials: rows in passes of rpp; per row, ngrp thread groups take every ngrp-th split, then group 0
  // adds the groups' sums (smem) and finishes the row
  {
    const int rpp = min(R, 32), ngrp = 32 / rpp, sl = tid >> 3, rin = sl % rpp, grp = sl / rpp;
    float* xs = reinterpret_cast<float*>(sm + VR_OK);
    vr_wait<0>();
    for (int rb = r_lo; rb < r_hi; rb += rpp) {
      const int rr = rb + rin;
      const bool live = rr < r_hi, act = live && grp < ngrp;
      const int j = live ? rr >> 4 : 0, hh = live ? rr & 15 : 0;
      const uint4 graw = (COOP && rb == r_lo) ? g0 : (live && grp == 0) ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                                            : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      if (act) {
#pragma unroll 4
        for (int sp = grp; sp < nact; sp += ngrp) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.ns + sp) * L + j) * 16 + hh) * 64 + part * 8;
          lsum += __ldcg(p.wl + ((bp * p.ns + sp) * L + j) * 16 + hh);
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
        }
      }
      if (ngrp > 1) {
        float* mine = xs + tid * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = y[e];
        mine[8] = lsum;
        __syncthreads();
        if (grp == 0) {
          for (int gq = 1; gq < ngrp; ++gq) {
            const float* o2 = xs + ((gq * rpp + rin) * 8 + part) * 9;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] += o2[e];
            lsum += o2[8];
          }
        }
        __syncthreads();
      }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
      ss = vr_osum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (live && grp == 0) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  } else {
  for (int rb = r_lo; rb < r_hi; rb += NT / 8) {
    const int rr = rb + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw = (COOP && rb == r_lo) ? g0 : act ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (act) {
      if (p.nc == 8) {
        uint4 xa[8]; float lc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          xa[c] = __ldcg(reinterpret_cast<const uint4*>(a));
          lc[c] = __ldcg(p.wl + ((bp * 8 + c) * L + j) * 16 + hh);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          vr_unbf8(xa[c], y);
          lsum += lc[c];
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
        }
      } else if (p.nc <= 4) {   // aC UFIN: every copy's loads in flight before any accumulate / re-zero
        uint4 xa[4]; float lc4[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          xa[c] = make_uint4(0u, 0u, 0u, 0u); lc4[c] = 0.f;
          if (c < p.nc) {
            xa[c] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8));
            lc4[c] = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (c < p.nc) {
            vr_unbf8(xa[c], y); lsum += lc4[c];
            *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
            if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
          }
        }
      } else {
#pragma unroll 1
        for (int c = 0; c < p.nc; ++c) {
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
          const float lc = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          lsum += lc;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
    ss = vr_osum(ss);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  }
  VR_STAMP(5);
  if (VR_DBG && tid == 0) g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 6] = 1;
  __syncthreads();
  return true;
}

template <bool SPEC, bool COOP, bool STM>
__global__ void __launch_bounds__(VR_NT, 2) vr_kernel(const __grid_constant__ VRP p) {
  extern __shared__ __align__(1024) uint8_t vr_raw[];
  uint8_t* sm = vr_raw + ((1024u - (vr_sa(vr_raw) & 1023u)) & 1023u);
  VR_STAMP(0);
  if (VR_DBG && threadIdx.x == 0) { unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 15] = smid; }
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  constexpr int L = 8;
  const int seq_ld = __ldg(p.seq + b);
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int nkeys = seq + L - lo;
    // whole 64-key tiles per split: ceil(tiles / splits) via the host's magic multiplier ceil(2^32 / splits)
    const int ntl = ((nkeys + 63) >> 6) + p.ns - 1;
    const int chunk = (p.magic ? (int)__umulhi((unsigned)ntl, p.magic) : ntl) << 6;
    int start = lo + split * chunk, end = min(seq + L, start + chunk);
    int nact = (nkeys + chunk - 1) / chunk;
    // vAc: uneven whole-tile shares by dispatch wave (the first-dispatched split of an SM pair wins the schedulers):
    // splits < H weigh p.w0 / 1024 of a later split; only when every split keeps >= 1 tile (all splits active)
#if VR_UNEV
    const int tt = (nkeys + 63) >> 6;
    if (p.unev > 0 && tt >= 2 * p.ns) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.ns, H) + 1024LL * max(0, p.ns - H);
      const long long ws_ = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long we_ = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(tt * ws_ / wn) * 64;
      end = min(seq + L, lo + (int)(tt * we_ / wn) * 64);
      nact = p.ns;
    }
#endif
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      return;   // no keys: not counted by the finalize (nact counts the splits with keys)
    }
    if (vr_split<SPEC, COOP, STM>(p, sm, b, pair, split, start, end, seq, nkeys, nact, SPEC ? seq_ld : seq)) return;
    seq = seq_ld;
  }
}


// ---- aZ vr2c layout (two chains): K / V rings 2 x 3 stages, idx rings 2 x 2 KB, q staging / V^T 2 chains x 4 x 4608
#define V2_OK 0
#define V2_OV (2 * VR_ST * 8192)
#define V2_OIDX (4 * VR_ST * 8192)
#define V2_OKVQ (V2_OIDX + 4096)
#define V2_OQ8 (V2_OKVQ + 36864)
#define V2_OKVST (V2_OQ8 + 8192)
#define V2_OKN (V2_OKVST + 4096)
#define V2_OVN (V2_OKN + 1024)
#define V2_OCS (V2_OVN + 1024)
#define V2_OSN (V2_OCS + 1024)
#define V2_OIF (V2_OSN + 1024)
#define V2_OSCL (V2_OIF + 128)
#define V2_OCLOC (V2_OSCL + 16)
#define V2_OSENSE (V2_OCLOC + 64)
#define V2_SMEM (V2_OSENSE + 16)
template <bool SPEC, bool COOP, bool STM>
__device__ __forceinline__ bool vr2_split(const VRP& p, uint8_t* sm, const int b_, const int pair_, const int split_, const int start_,
                                         const int end_, const int seq_, const int nkeys_, const int nact_, const int seq_real) {
  constexpr int L = 8, NT = 512, RPP = 32;
  // (lane-0 broadcasts: warp-uniform values ptxas can keep in uniform registers)
  const int b = __shfl_sync(0xffffffffu, b_, 0), pair = __shfl_sync(0xffffffffu, pair_, 0), split = __shfl_sync(0xffffffffu, split_, 0);
  const int start = __shfl_sync(0xffffffffu, start_, 0), end = __shfl_sync(0xffffffffu, end_, 0), seq = __shfl_sync(0xffffffffu, seq_, 0);
  const int nkeys = __shfl_sync(0xffffffffu, nkeys_, 0), nact0 = __shfl_sync(0xffffffffu, nact_, 0);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int tig = lane & 3, g = lane >> 2;
  const int chain = __shfl_sync(0xffffffffu, tid >> 8, 0), ctid = tid & 255;   // vr2c: tile chain
  const int bp = b * (p.Hkv >> 1) + pair;
  const int copy = split % p.nc;
  const int ntiles = (end - start + 63) >> 6;
  const int ntc = (ntiles - chain + 1) >> 1;   // this chain's tiles: global tile 2 m + chain
  const uint32_t sb = vr_sa(sm);
  int* idx = reinterpret_cast<int*>(sm + V2_OIDX);
  const __nv_bfloat16* qst = reinterpret_cast<const __nv_bfloat16*>(sm + V2_OKVQ);
  const __nv_bfloat16* kvst = reinterpret_cast<const __nv_bfloat16*>(sm + V2_OKVST);
  float* cs = reinterpret_cast<float*>(sm + V2_OCS);
  float* sn = reinterpret_cast<float*>(sm + V2_OSN);
  const float* ifq = reinterpret_cast<const float*>(sm + V2_OIF);
  const float* scl = reinterpret_cast<const float*>(sm + V2_OSCL);
  const long long* clo = reinterpret_cast<const long long*>(sm + V2_OCLOC);
  const int* ptr = p.pt + b * p.max_pages;
  const int prow = ctid >> 1, phalf = ctid & 1, cch = ctid & 7, crow = ctid >> 3;
  // page indices of tile y (one thread per row: even threads of the first 128)
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < 64 && y < ntc) {
      const int pos = start + (2 * y + chain) * 64 + prow;
      if (pos < end && pos < seq) vr_cp4(sb + V2_OIDX + chain * 2048 + ((y % VR_IS) * 64 + prow) * 4, ptr + (pos >> p.lp));
    }
  };
  // K / V rows of tile x into stage x % 3 (rows crow, crow + 32; 16-B chunk cch); with_new: the block's new rows from smem
  auto issue_kv = [&](int x, bool with_new) {
    const int st = chain * VR_ST + x % VR_ST;
    const int* ix = idx + chain * 512 + (x % VR_IS) * 64;
    const int xg = 2 * x + chain;
    const uint32_t kst = sb + V2_OK + st * 8192, vst = sb + V2_OV + st * 8192;
    const uint32_t col = (uint32_t)(pair * 128 + cch * 16);
    if (with_new && p.lp == 0 && start + xg * 64 + 64 <= min(end, seq)) {
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k;
        const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)ix[r] << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      }
      return;
    }
    bool gen = false;
#pragma unroll
    for (int k = 0; k < 64 / RPP; ++k) {
      const int r = crow + RPP * k;
      const int pos = start + xg * 64 + r;
      const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
      if (pos < end && pos < seq) {
        const uint32_t off = ((((uint32_t)ix[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(sm + V2_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + V2_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OVN + (pos - seq) * 128 + cch * 16);
          gen = true;
        }
      } else {
        *reinterpret_cast<uint4*>(sm + V2_OK + st * 8192 + so) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm + V2_OV + st * 8192 + so) = make_uint4(0, 0, 0, 0);
      }
    }
    if (gen) vr_pfence();
  };
  int tidL = tid;
  const bool has_new = end > seq;
  // ---- prologue: page indices of the first two tiles, q rows, new k / v rows, constants
#pragma unroll
  for (int y = 0; y < VR_ST - 1; ++y) issue_idx(y);
  vr_commit();
  if (SPEC) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL)); }
#pragma unroll
  for (int e0 = 0; e0 < L * 16 * 8; e0 += NT) {
    const int e = e0 + tidL, rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
    vr_cp16(sb + V2_OKVQ + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + j) * p.ldq + (16 * pair + hh) * 64 + ch * 8);
  }
  if (has_new && tidL < 256) {
    const int e = tidL, rr = e >> 3, ch = e & 7;   // 32 rows: k (2 heads x 8 tokens), then v
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
    vr_cp16(sb + V2_OKVST + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + jj) * p.ldq + col);
  }
  if (tidL < 8) vr_cp16(sb + V2_OIF + tidL * 16, p.invf + tidL * 4);
  else if (tidL == 8) vr_cp4(sb + V2_OSCL, p.ks);
  else if (tidL == 9) vr_cp4(sb + V2_OSCL + 4, p.vs);
  else if (COOP && tidL == 10) vr_cp4(sb + V2_OSENSE, p.cnt + VR_EP + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sb + V2_OCLOC + jj * 8), "l"(p.cloc + b * L + jj));
  }
  vr_commit();
  if (split == 0 && tidL < L * 16) {   // the gate rows (read by the finalize) toward L2
    const __nv_bfloat16* gp = p.qkv + (b * L + (tidL >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tidL & 15)) * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
  }
  const float zss_if = __ldcg(p.invf + (tid & 31));   // zSS vTAB
  vr_wait<1>();
  __syncthreads();
  VR_STAMP(1);
  if (SPEC && seq_real != seq) {   // speculated length missed: drain and re-run
    vr_wait<0>();
    __syncthreads();
    return false;
  }
  // first two tiles' K / V (new rows patched after the k pass), and the next two tiles' page indices
  if (0 < ntc) issue_kv(0, false);
  issue_idx(2);
  vr_commit();
  if (p.rope && tidL < 256) {   // zSS vTAB: before the staging wait
    const int j = tidL >> 5, i = tidL & 31;
    const float ang = (float)(seq + j) * zss_if;
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    float sv, cv;
    __sincosf(rr, &sv, &cv);
    cs[tidL] = cv; sn[tidL] = sv;
  }
  VR_STAMP(8);
  vr_wait<1>();   // aT ST2: G0 + G1 landed; G2 (tile 0) may be in flight
  __syncthreads();
  VR_STAMP(9);
  const float kscale = scl[0], vscale = scl[1];
  const float ssc = p.ssc * kscale * 8.f;   // xFa F16S: q pre-scaled by 1/8
  // q pass: unit-RMS (+RoPE) queries -> e4m3, SW64 rows (j * 8 + head) per KV head; 4 threads per row, 16 dims each
  if (tidL < 256) {
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int rr = ps * 64 + (tidL >> 2), j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16 + 8);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y; x[8 + 2 * e] = fb.x; x[9 + 2 * e] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r * 0.125f;   // xFa F16S
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = cs[j * 32 + i], s = sn[j * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      const int hk = hh >> 3, r4 = j * 8 + (hh & 7);
      *reinterpret_cast<uint4*>(sm + V2_OQ8 + hk * 4096 + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(vr_e4x4(x[0], x[1], x[2], x[3]), vr_e4x4(x[4], x[5], x[6], x[7]), vr_e4x4(x[8], x[9], x[10], x[11]),
                     vr_e4x4(x[12], x[13], x[14], x[15]));
    }
  }
  if (1 < ntc) issue_kv(1, false);   // aT ST2: tile 1 behind tile 0 in the DRAM queues (G3)
  issue_idx(3);
  vr_commit();
  vr_pfence();
  VR_STAMP(10);
  // the block's new keys / values: rmsnorm (+RoPE) keys, e4m3 at the cache scales; the split holding a row writes it to the cache
  if (has_new && tidL < 256) {
    const int rr = tidL >> 3, part = tidL & 7;
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const uint4 kv = *reinterpret_cast<const uint4*>(kvst + rr * 64 + part * 8);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h2[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = vr_osum(ss);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = cs[jj * 32 + i], s = sn[jj * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) { w0 |= vr_e4(x[e] * sc) << (8 * e); w1 |= vr_e4(x[4 + e] * sc) << (8 * e); }
    *reinterpret_cast<uint2*>(sm + (kind == 0 ? V2_OKN : V2_OVN) + jj * 128 + hh * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    if (pos >= start && pos < end) {
      const uint32_t off = ((uint32_t)clo[jj] << p.lrb) + (uint32_t)((2 * pair + hh) * 64 + part * 8);
      *reinterpret_cast<uint2*>((kind == 0 ? p.kc : p.vc) + off) = make_uint2(w0, w1);
    }
  }
  __syncthreads();
  VR_STAMP(11);
  if (has_new) {   // the new rows of the two tiles already in flight
    for (int x = 0; x < VR_ST - 1 && x < ntc; ++x) {
      const int st = chain * VR_ST + x % VR_ST;
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k, pos = start + (2 * x + chain) * 64 + r;
        if (pos >= seq && pos < end) {
          const int so = r * 128 + ((cch ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(sm + V2_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + V2_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OVN + (pos - seq) * 128 + cch * 16);
        }
      }
    }
    vr_pfence();
  }
  VR_STAMP(2);
  // ---- main loop: warpgroup hk = KV head, warp wsub = tokens 2 wsub, 2 wsub + 1 (rows g / g + 8 of its m16 slice)
  const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  float cr0 = 0.f, cr1 = 0.f, th0 = 0.f, th1 = 0.f; const float tA_is = __fdividef(1.f, ssc);
  bool first = true;
#pragma unroll
  for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
  const int lo_all = p.window ? max(start, seq + (L - 1) - p.window + 1) : start;
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  // V^T (ldmatrix.trans of the stage, stmatrix into the SW64 72-row buffer, keys permuted to P's register order)
  const int vwq = warp & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld0 = vkey * 128 + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vsto = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st_c = 0;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + V2_OQ8 + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + V2_OK + chain * VR_ST * 8192 + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t QHI = (uint64_t)((512 >> 4) | (2u << 30)) << 32, KHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const uint64_t qd0 = QHI | qlo0, qd1 = QHI | (qlo0 + 2u);
  const uint32_t vsrc0 = sb + V2_OV + chain * VR_ST * 8192;
  const int vtq = chain * 4;
  uint32_t vtb_c = sb + V2_OKVQ + (vtq + hk) * 4608;
  const uint32_t vtb_x = (sb + V2_OKVQ + (vtq + hk) * 4608) ^ (sb + V2_OKVQ + (vtq + 2 + hk) * 4608);
  uint64_t vd_c = vr_d64(sb + V2_OKVQ + (vtq + hk) * 4608);
  const uint64_t vd_x = vd_c ^ vr_d64(sb + V2_OKVQ + (vtq + 2 + hk) * 4608);
  {   // zSS: ones rows before the loop
    const int wt = tid & 127;
    *reinterpret_cast<uint2*>(sm + V2_OKVQ + (vtq + (wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
#pragma unroll 1
  for (int i = 0; i < ntc; ++i) {
    vr_wait<VR_ST - 2>();
    asm volatile("bar.sync %0, 256;" :: "r"(1 + chain) : "memory");
    if (i == 0) VR_STAMP(12);
    const int st = st_c;
    uint32_t s[16];   // xFa F16S: f16x2 scores (register 2 nt + hf = cols 2 tig, 2 tig + 1 of row half hf of n-tile nt)
    vr_wgf();
    {
      const uint32_t kl = klo0 + (uint32_t)(st * (8192 >> 4));
      xfa_qks16(s, qd0, KHI | kl, 0);
      xfa_qks16(s, qd1, KHI | (kl + 2u), 1);
    }
    vr_wgc();
    // the copies of tile i + 2 (stage i - 1, freed by the barrier above) and the page indices of tile i + 4
    if (i + VR_ST - 1 < ntc) issue_kv(i + VR_ST - 1, true);
    issue_idx(i + 2 * VR_ST - 2);
    vr_commit();
    {
      const uint32_t vsrc = vsrc0 + st * 8192;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vsrc + (u ? (vld0 ^ 32u) : vld0)));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + vsto + 2048 * u),
                     "r"(vr_prmt(r0, r1, vsel0)), "r"(vr_prmt(r0, r1, vsel1)), "r"(vr_prmt(r2, r3, vsel0)), "r"(vr_prmt(r2, r3, vsel1)) : "memory");
      }
    }
    vr_wgw();
#pragma unroll
    for (int e = 0; e < 16; ++e) vr_ru(s[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    const int t0 = start + (2 * i + chain) * 64;
    if (!((t0 >= lo_all) && (t0 + 63 <= hi_all))) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int pos = t0 + 8 * nt + 2 * tig;
          const bool k0 = !(pos < vlo || pos > vhi), k1 = !(pos + 1 < vlo || pos + 1 > vhi);
          s[2 * nt + hf] = (s[2 * nt + hf] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
        }
      }
    }
    float rlo, rhi;   // tA T: balanced raw row-max trees (ssc > 0: compared against the raw thresholds)
    {
      const uint32_t a01 = xfa_hmax2(s[0], s[2]), a23 = xfa_hmax2(s[4], s[6]), a45 = xfa_hmax2(s[8], s[10]), a67 = xfa_hmax2(s[12], s[14]);
      const uint32_t b01 = xfa_hmax2(s[1], s[3]), b23 = xfa_hmax2(s[5], s[7]), b45 = xfa_hmax2(s[9], s[11]), b67 = xfa_hmax2(s[13], s[15]);
      rlo = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(a01, a23), xfa_hmax2(a45, a67)));
      rhi = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(b01, b23), xfa_hmax2(b45, b67)));
    }
    float mlo, mhi;
    float dlo, dhi;
    if (first) {
      mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
      dlo = (mlo == -INFINITY) ? 0.f : mlo; dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr0 = dlo; cr1 = dhi;
      th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      first = false;
    } else {
      dlo = cr0; dhi = cr1;
      if (__any_sync(0xffffffffu, rlo > th0 || rhi > th1)) {   // (rare) the offsets move to the row maxima
        mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
        const float nlo = fmaxf(mlo, cr0), nhi = fmaxf(mhi, cr1);
        const float alo = vr_ex2(cr0 - nlo), ahi = vr_ex2(cr1 - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr0 = nlo; cr1 = nhi; dlo = nlo; dhi = nhi;
        th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      }
    }
    // P = 2^(s ssc - offset) in e4m3, each 32-key half's PV issued as soon as it is packed
    const float mdlo = 196608.f - dlo, mdhi = 196608.f - dhi;
    const float vs8 = 8.f * ssc, vc8lo = 55.625f - 8.f * dlo, vc8hi = 55.625f - 8.f * dhi; (void)vs8; (void)vc8lo; (void)vc8hi;
    const uint32_t vs8h = xfa_h2(vs8), vc8loh = xfa_h2(vc8lo), vc8hih = xfa_h2(vc8hi);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t* sv = s + 8 * kk;
#if FV_SX
      pa[kk][0] = prmt(xfa_sx16nc(sv[0], vs8h, vc8loh), xfa_sx16nc(sv[2], vs8h, vc8loh), 0x6420u);
      pa[kk][1] = prmt(xfa_sx16nc(sv[1], vs8h, vc8hih), xfa_sx16nc(sv[3], vs8h, vc8hih), 0x6420u);
      pa[kk][2] = prmt(xfa_sx16nc(sv[4], vs8h, vc8loh), xfa_sx16nc(sv[6], vs8h, vc8loh), 0x6420u);
      pa[kk][3] = prmt(xfa_sx16nc(sv[5], vs8h, vc8hih), xfa_sx16nc(sv[7], vs8h, vc8hih), 0x6420u);
#else
      pa[kk][0] = vr_e4x4(vr_ex2b(sv[0], ssc, mdlo), vr_ex2b(sv[1], ssc, mdlo), vr_ex2(fmaf(sv[4], ssc, -dlo)), vr_ex2(fmaf(sv[5], ssc, -dlo)));
      pa[kk][1] = vr_e4x4(vr_ex2b(sv[2], ssc, mdhi), vr_ex2b(sv[3], ssc, mdhi), vr_ex2(fmaf(sv[6], ssc, -dhi)), vr_ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = vr_e4x4(vr_ex2b(sv[8], ssc, mdlo), vr_ex2b(sv[9], ssc, mdlo), vr_ex2(fmaf(sv[12], ssc, -dlo)), vr_ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = vr_e4x4(vr_ex2b(sv[10], ssc, mdhi), vr_ex2b(sv[11], ssc, mdhi), vr_ex2(fmaf(sv[14], ssc, -dhi)), vr_ex2(fmaf(sv[15], ssc, -dhi)));
#endif
      if (kk == 0) {   // every warp of this head has written its V^T rows
        vr_pfence();
        asm volatile("bar.sync %0, 128;" :: "r"(3 + hk + 2 * chain) : "memory");
#pragma unroll
        for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) vr_ru(pa[kk][e]);
      vr_wgf();
      vr_pv(o, lacc, pa[kk], vd_c + 2 * kk);
      vr_wgc();
    }
    vr_wgw();
#pragma unroll
    for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    if (i == 0) VR_STAMP(13);
    if (++st_c == VR_ST) st_c = 0;
    vtb_c ^= vtb_x;
    vd_c ^= vd_x;
  }
  VR_STAMP(3);
  if (VR_DBG && tid == 256) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 6] = _t; }
  // ---- vr2c: chain 1 -> chain 0 (same thread layout: thread t of chain 0 holds the rows of thread t + 256)
#if V2_HAND
  vr_wait<0>();
  __syncthreads();
  {
    float* xs = reinterpret_cast<float*>(sm + V2_OK) + ctid;   // [value][256] (conflict-free)
    if (chain == 1) {
#pragma unroll
      for (int e = 0; e < 32; ++e) xs[e * 256] = o[e];
#pragma unroll
      for (int e = 0; e < 4; ++e) xs[(32 + e) * 256] = lacc[e];
      xs[36 * 256] = first ? -INFINITY : cr0; xs[37 * 256] = first ? -INFINITY : cr1;
    }
    __syncthreads();
    if (chain == 0) {
      const float ma0 = first ? -INFINITY : cr0, mb0 = first ? -INFINITY : cr1, ma1 = xs[36 * 256], mb1 = xs[37 * 256];
      const float Ma = fmaxf(ma0, ma1), Mb = fmaxf(mb0, mb1);
      const float fa0 = (ma0 == -INFINITY) ? 0.f : vr_ex2(ma0 - Ma), fa1 = (ma1 == -INFINITY) ? 0.f : vr_ex2(ma1 - Ma);
      const float fb0 = (mb0 == -INFINITY) ? 0.f : vr_ex2(mb0 - Mb), fb1 = (mb1 == -INFINITY) ? 0.f : vr_ex2(mb1 - Mb);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[4 * t] = o[4 * t] * fa0 + xs[(4 * t) * 256] * fa1; o[4 * t + 1] = o[4 * t + 1] * fa0 + xs[(4 * t + 1) * 256] * fa1;
        o[4 * t + 2] = o[4 * t + 2] * fb0 + xs[(4 * t + 2) * 256] * fb1; o[4 * t + 3] = o[4 * t + 3] * fb0 + xs[(4 * t + 3) * 256] * fb1;
      }
      lacc[0] = lacc[0] * fa0 + xs[32 * 256] * fa1; lacc[1] = lacc[1] * fa0 + xs[33 * 256] * fa1;
      lacc[2] = lacc[2] * fb0 + xs[34 * 256] * fb1; lacc[3] = lacc[3] * fb0 + xs[35 * 256] * fb1;
      cr0 = Ma; cr1 = Mb; first = false;
    }
  }
  if (chain == 0) {
#else
  {   // V2_HAND 0: every chain reds its own partial (fixed reference: the copies sum linearly)
#endif
    const float mr0 = first ? -INFINITY : cr0, mr1 = first ? -INFINITY : cr1;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = 2 * wsub + hf, hh = hk * 8 + g;
      const float lsum = vr_qsum(0.25f * lacc[2 * hf]);
      const float m = hf ? mr1 : mr0;
      const float f = (m == -INFINITY) ? 0.f : vr_ex2(m - p.mref);
      __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((STM ? bp * p.ns + split : bp * p.nc + copy) * L + j) * 16 + hh) * 64;
#if VR_R16
      if (!STM) {   // aD3 R16: quad transpose of the bf16x2 words -> lane tig holds tiles tig, tig + 4 (8 dims each), one 16-B op per tile
        uint32_t Wd[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) Wd[t] = vr_bf2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
        const bool hi2 = (tig & 2) != 0, hi1 = (tig & 1) != 0;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
          const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);   // src tig ^ 2
          const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);   // src tig ^ 1, tig ^ 3
          const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
          const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
          __nv_bfloat16* ad = acc + 8 * (4 * blk + tig);
          if (STM) __stcg(reinterpret_cast<uint4*>(ad), make_uint4(w0, w1, w2, w3));
          else asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(ad), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
      else
#endif
      {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[4 * t + 2 * hf] * f, a1 = o[4 * t + 2 * hf + 1] * f;
        const float b0 = o[4 * t + 4 + 2 * hf] * f, b1 = o[4 * t + 4 + 2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        if (STM) __stcg(reinterpret_cast<uint2*>(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)), make_uint2(vr_bf2(odd ? r0 : a0, odd ? r1 : a1), vr_bf2(odd ? b0 : r0, odd ? b1 : r1)));
        else vr_red4h(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
      }
      if (tig == 0) {
        if (STM) __stcg(p.wl + ((bp * p.ns + split) * L + j) * 16 + hh, lsum * f);
        else vr_red1(p.wl + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
  }
  // the split count and this split's slice of the 128 rows (before the wait)
  int nact = nact0;
  int R = (L * 16 + nact - 1) / nact;
  asm volatile("" : "+r"(nact), "+r"(R));
  // the gate rows of this split's first finalize pass, loaded before the wait (they do not depend on other splits)
  uint4 g0 = make_uint4(0, 0, 0, 0);
  if (COOP) {
    const int rr0 = split * R + (tid >> 3);
    if (rr0 < min(L * 16, split * R + R) && (tid >> 3) < NT / 8)
      g0 = *reinterpret_cast<const uint4*>(p.qkv + (b * L + (rr0 >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr0 & 15)) * 64 + (tid & 7) * 8);
  }
  VR_STAMP(7);
  __syncthreads();
  int* flag = reinterpret_cast<int*>(sm + V2_OSENSE + 4);
  if (COOP) {
    // every split of the request: arrival counter (keys) with per-launch parity; the last arrival clears the other
    // parity's counter and advances the epoch; the others wait until all keys have arrived
    if (tid == 0) {
      const int ep = *reinterpret_cast<const int*>(sm + V2_OSENSE);
      int* c = p.cnt + ((ep & 1) ? VR_CB : 0) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      VR_STAMP(14);
      if (old + mine == nkeys) {
        p.cnt[((ep & 1) ? 0 : VR_CB) + bp] = 0;
        p.cnt[VR_EP + bp] = ep + 1;
      } else {
        int v;
        unsigned n = 0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          if (v >= nkeys) break;
          if (++n > (1u << 24)) vr_trap();
          __nanosleep(64);
        }
      }
    }
    __syncthreads();
    VR_STAMP(4);
  } else {
    if (tid == 0) {
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p.cnt + VR_TK + bp), "r"(mine) : "memory");
      *flag = old + mine == nkeys;
      if (old + mine == nkeys) p.cnt[VR_TK + bp] = 0;
    }
    __syncthreads();
    VR_STAMP(4);
    if (!*flag) return true;
    nact = STM ? nact0 : 1; R = L * 16;
  }
  // ---- finalize rows [r_lo, r_hi): sum the copies (re-zeroing them), rmsnorm(acc / l) * sigmoid(gate)
  const int r_lo = (COOP ? split : 0) * R, r_hi = min(L * 16, r_lo + R);
  const int part = tid & 7;
  if constexpr (STM) {
  // the splits' stored partials: rows in passes of rpp; per row, ngrp thread groups take every ngrp-th split, then group 0
  // adds the groups' sums (smem) and finishes the row
  {
    const int rpp = min(R, 32), ngrp = 32 / rpp, sl = tid >> 3, rin = sl % rpp, grp = sl / rpp;
    float* xs = reinterpret_cast<float*>(sm + V2_OK);
    vr_wait<0>();
    for (int rb = r_lo; rb < r_hi; rb += rpp) {
      const int rr = rb + rin;
      const bool live = rr < r_hi, act = live && grp < ngrp;
      const int j = live ? rr >> 4 : 0, hh = live ? rr & 15 : 0;
      const uint4 graw = (COOP && rb == r_lo) ? g0 : (live && grp == 0) ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                                            : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      if (act) {
#pragma unroll 4
        for (int sp = grp; sp < nact; sp += ngrp) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.ns + sp) * L + j) * 16 + hh) * 64 + part * 8;
          lsum += __ldcg(p.wl + ((bp * p.ns + sp) * L + j) * 16 + hh);
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
        }
      }
      if (ngrp > 1) {
        float* mine = xs + tid * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = y[e];
        mine[8] = lsum;
        __syncthreads();
        if (grp == 0) {
          for (int gq = 1; gq < ngrp; ++gq) {
            const float* o2 = xs + ((gq * rpp + rin) * 8 + part) * 9;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] += o2[e];
            lsum += o2[8];
          }
        }
        __syncthreads();
      }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
      ss = vr_osum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (live && grp == 0) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  } else {
  for (int rb = r_lo; rb < r_hi; rb += NT / 8) {
    const int rr = rb + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw = (COOP && rb == r_lo) ? g0 : act ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (act) {
      if (p.nc == 8) {
        uint4 xa[8]; float lc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          xa[c] = __ldcg(reinterpret_cast<const uint4*>(a));
          lc[c] = __ldcg(p.wl + ((bp * 8 + c) * L + j) * 16 + hh);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          vr_unbf8(xa[c], y);
          lsum += lc[c];
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
        }
      } else if (p.nc <= 4) {   // aC UFIN: every copy's loads in flight before any accumulate / re-zero
        uint4 xa[4]; float lc4[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          xa[c] = make_uint4(0u, 0u, 0u, 0u); lc4[c] = 0.f;
          if (c < p.nc) {
            xa[c] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8));
            lc4[c] = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (c < p.nc) {
            vr_unbf8(xa[c], y); lsum += lc4[c];
            *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
            if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
          }
        }
      } else {
#pragma unroll 1
        for (int c = 0; c < p.nc; ++c) {
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
          const float lc = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          lsum += lc;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
    ss = vr_osum(ss);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  }
  VR_STAMP(5);
  __syncthreads();
  return true;
}

template <bool SPEC, bool COOP, bool STM>
__global__ void __launch_bounds__(512, 1) vr2_kernel(const __grid_constant__ VRP p) {
  extern __shared__ __align__(1024) uint8_t vr_raw[];
  uint8_t* sm = vr_raw + ((1024u - (vr_sa(vr_raw) & 1023u)) & 1023u);
  VR_STAMP(0);
  if (VR_DBG && threadIdx.x == 0) { unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 15] = smid; }
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  constexpr int L = 8;
  const int seq_ld = __ldg(p.seq + b);
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int nkeys = seq + L - lo;
    // whole 64-key tiles per split: ceil(tiles / splits) via the host's magic multiplier ceil(2^32 / splits)
    const int ntl = ((nkeys + 63) >> 6) + p.ns - 1;
    const int chunk = (p.magic ? (int)__umulhi((unsigned)ntl, p.magic) : ntl) << 6;
    int start = lo + split * chunk, end = min(seq + L, start + chunk);
    int nact = (nkeys + chunk - 1) / chunk;
    // vAc: uneven whole-tile shares by dispatch wave (the first-dispatched split of an SM pair wins the schedulers):
    // splits < H weigh p.w0 / 1024 of a later split; only when every split keeps >= 1 tile (all splits active)
#if VR_UNEV
    const int tt = (nkeys + 63) >> 6;
    if (p.unev > 0 && tt >= 2 * p.ns) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.ns, H) + 1024LL * max(0, p.ns - H);
      const long long ws_ = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long we_ = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(tt * ws_ / wn) * 64;
      end = min(seq + L, lo + (int)(tt * we_ / wn) * 64);
      nact = p.ns;
    }
#endif
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      return;   // no keys: not counted by the finalize (nact counts the splits with keys)
    }
    if (vr2_split<SPEC, COOP, STM>(p, sm, b, pair, split, start, end, seq, nkeys, nact, SPEC ? seq_ld : seq)) return;
    seq = seq_ld;
  }
}


// ---- Codex c8/c10 PV-carry kernels; original kernels above are unchanged.
template <bool SPEC, bool COOP, bool STM>
__device__ __forceinline__ bool vrpc_vr_split(const VRP& p, uint8_t* sm, const int b_, const int pair_, const int split_, const int start_,
                                         const int end_, const int seq_, const int nkeys_, const int nact_, const int seq_real) {
  constexpr int L = 8, NT = VR_NT, RPP = NT / 8;
  // (lane-0 broadcasts: warp-uniform values ptxas can keep in uniform registers)
  const int b = __shfl_sync(0xffffffffu, b_, 0), pair = __shfl_sync(0xffffffffu, pair_, 0), split = __shfl_sync(0xffffffffu, split_, 0);
  const int start = __shfl_sync(0xffffffffu, start_, 0), end = __shfl_sync(0xffffffffu, end_, 0), seq = __shfl_sync(0xffffffffu, seq_, 0);
  const int nkeys = __shfl_sync(0xffffffffu, nkeys_, 0), nact0 = __shfl_sync(0xffffffffu, nact_, 0);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int tig = lane & 3, g = lane >> 2;
  const int bp = b * (p.Hkv >> 1) + pair;
  const int copy = split % p.nc;
  const int ntiles = (end - start + 63) >> 6;
  const uint32_t sb = vr_sa(sm);
  int* idx = reinterpret_cast<int*>(sm + VR_OIDX);
  const __nv_bfloat16* qst = reinterpret_cast<const __nv_bfloat16*>(sm + VR_OKVQ);
  const __nv_bfloat16* kvst = reinterpret_cast<const __nv_bfloat16*>(sm + VR_OKVST);
  float* cs = reinterpret_cast<float*>(sm + VR_OCS);
  float* sn = reinterpret_cast<float*>(sm + VR_OSN);
  const float* ifq = reinterpret_cast<const float*>(sm + VR_OIF);
  const float* scl = reinterpret_cast<const float*>(sm + VR_OSCL);
  const long long* clo = reinterpret_cast<const long long*>(sm + VR_OCLOC);
  const int* ptr = p.pt + b * p.max_pages;
  const int prow = tid >> 1, phalf = tid & 1, cch = tid & 7, crow = tid >> 3;
  // page indices of tile y (one thread per row: even threads of the first 128)
  auto issue_idx = [&](int y, int is_in) {
    if (phalf == 0 && prow < 64 && y < ntiles) {
      const int pos = start + y * 64 + prow;
      if (pos < end && pos < seq) vr_cp4(sb + VR_OIDX + (((VR_RING ? is_in : y % VR_IS)) * 64 + prow) * 4, ptr + (pos >> p.lp));
    }
  };
  // K / V rows of tile x into stage x % 3 (rows crow, crow + 32; 16-B chunk cch); with_new: the block's new rows from smem
  auto issue_kv = [&](int x, bool with_new, int st_in, int is_in) {
    const int st = VR_RING ? st_in : x % VR_ST;
    const int* ix = idx + (VR_RING ? is_in : x % VR_IS) * 64;
    const uint32_t kst = sb + VR_OK + st * 8192, vst = sb + VR_OV + st * 8192;
    const uint32_t col = (uint32_t)(pair * 128 + cch * 16);
    if (with_new && p.lp == 0 && start + x * 64 + 64 <= min(end, seq)) {
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k;
        const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)ix[r] << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      }
      return;
    }
    bool gen = false;
#pragma unroll
    for (int k = 0; k < 64 / RPP; ++k) {
      const int r = crow + RPP * k;
      const int pos = start + x * 64 + r;
      const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
      if (pos < end && pos < seq) {
        const uint32_t off = ((((uint32_t)ix[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OVN + (pos - seq) * 128 + cch * 16);
          gen = true;
        }
      } else {
        *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = make_uint4(0, 0, 0, 0);
      }
    }
    if (gen) vr_pfence();
  };
  int tidL = tid;
  const bool has_new = end > seq;
  // ---- prologue: page indices of the first two tiles, q rows, new k / v rows, constants
#pragma unroll
  for (int y = 0; y < VR_ST - 1; ++y) issue_idx(y, y);
  vr_commit();
  if (SPEC) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL)); }
#pragma unroll
  for (int e0 = 0; e0 < L * 16 * 8; e0 += NT) {
    const int e = e0 + tidL, rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
    vr_cp16(sb + VR_OKVQ + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + j) * p.ldq + (16 * pair + hh) * 64 + ch * 8);
  }
  if (has_new) {
    const int e = tidL, rr = e >> 3, ch = e & 7;   // 32 rows: k (2 heads x 8 tokens), then v
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
    vr_cp16(sb + VR_OKVST + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + jj) * p.ldq + col);
  }
  if (tidL < 8) vr_cp16(sb + VR_OIF + tidL * 16, p.invf + tidL * 4);
  else if (tidL == 8) vr_cp4(sb + VR_OSCL, p.ks);
  else if (tidL == 9) vr_cp4(sb + VR_OSCL + 4, p.vs);
    else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sb + VR_OCLOC + jj * 8), "l"(p.cloc + b * L + jj));
  }
  vr_commit();
  if (split == 0 && tidL < L * 16) {   // the gate rows (read by the finalize) toward L2
    const __nv_bfloat16* gp = p.qkv + (b * L + (tidL >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tidL & 15)) * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
  }
  vr_wait<1>();
  __syncthreads();
  VR_STAMP(1);
  if (SPEC && seq_real != seq) {   // speculated length missed: drain and re-run
    vr_wait<0>();
    __syncthreads();
    return false;
  }
  // first two tiles' K / V (new rows patched after the k pass), and the next two tiles' page indices
  issue_kv(0, false, 0, 0);
  issue_idx(2, 2);
  vr_commit();
  if (1 < ntiles) issue_kv(1, false, 1, 1);
  issue_idx(3, 3);
  vr_commit();
  VR_STAMP(8);
  vr_wait<2>();
  __syncthreads();
  if (p.rope) {
    const int j = tidL >> 5, i = tidL & 31;
    const float ang = (float)(seq + j) * ifq[i];
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    float sv, cv;
    __sincosf(rr, &sv, &cv);
    cs[tidL] = cv; sn[tidL] = sv;
  }
  __syncthreads();
  VR_STAMP(9);
  const float kscale = scl[0], vscale = scl[1];
  const float ssc = p.ssc * kscale * 8.f;   // xFa F16S: q pre-scaled by 1/8
  // q pass: unit-RMS (+RoPE) queries -> e4m3, SW64 rows (j * 8 + head) per KV head; 4 threads per row, 16 dims each
  {
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int rr = ps * 64 + (tidL >> 2), j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16 + 8);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y; x[8 + 2 * e] = fb.x; x[9 + 2 * e] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r * 0.125f;   // xFa F16S
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = cs[j * 32 + i], s = sn[j * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      const int hk = hh >> 3, r4 = j * 8 + (hh & 7);
      *reinterpret_cast<uint4*>(sm + VR_OQ8 + hk * 4096 + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(vr_e4x4(x[0], x[1], x[2], x[3]), vr_e4x4(x[4], x[5], x[6], x[7]), vr_e4x4(x[8], x[9], x[10], x[11]),
                     vr_e4x4(x[12], x[13], x[14], x[15]));
    }
  }
  vr_pfence();
  VR_STAMP(10);
  // the block's new keys / values: rmsnorm (+RoPE) keys, e4m3 at the cache scales; the split holding a row writes it to the cache
  if (has_new) {
    const int rr = tidL >> 3, part = tidL & 7;
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const uint4 kv = *reinterpret_cast<const uint4*>(kvst + rr * 64 + part * 8);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h2[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = vr_osum(ss);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = cs[jj * 32 + i], s = sn[jj * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) { w0 |= vr_e4(x[e] * sc) << (8 * e); w1 |= vr_e4(x[4 + e] * sc) << (8 * e); }
    *reinterpret_cast<uint2*>(sm + (kind == 0 ? VR_OKN : VR_OVN) + jj * 128 + hh * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    if (pos >= start && pos < end) {
      const uint32_t off = ((uint32_t)clo[jj] << p.lrb) + (uint32_t)((2 * pair + hh) * 64 + part * 8);
      *reinterpret_cast<uint2*>((kind == 0 ? p.kc : p.vc) + off) = make_uint2(w0, w1);
    }
  }
  __syncthreads();
  VR_STAMP(11);
  if (has_new) {   // the new rows of the two tiles already in flight
    for (int x = 0; x < VR_ST - 1 && x < ntiles; ++x) {
      const int st = x % VR_ST;
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k, pos = start + x * 64 + r;
        if (pos >= seq && pos < end) {
          const int so = r * 128 + ((cch ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OVN + (pos - seq) * 128 + cch * 16);
        }
      }
    }
    vr_pfence();
  }
  VR_STAMP(2);
  // ---- main loop: warpgroup hk = KV head, warp wsub = tokens 2 wsub, 2 wsub + 1 (rows g / g + 8 of its m16 slice)
  const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  float cr0 = 0.f, cr1 = 0.f, th0 = 0.f, th1 = 0.f; const float tA_is = __fdividef(1.f, ssc);
  bool first = true;
#pragma unroll
  for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
  const int lo_all = p.window ? max(start, seq + (L - 1) - p.window + 1) : start;
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  // V^T (ldmatrix.trans of the stage, stmatrix into the SW64 72-row buffer, keys permuted to P's register order)
  const int vwq = warp & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld0 = vkey * 128 + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vsto = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st_c = 0;
  int rg_s2 = (VR_ST - 1) % VR_ST, rg_i2 = (VR_ST - 1) % VR_IS, rg_i4 = (2 * VR_ST - 2) % VR_IS;   // RING counters
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + VR_OQ8 + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + VR_OK + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t QHI = (uint64_t)((512 >> 4) | (2u << 30)) << 32, KHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const uint64_t qd0 = QHI | qlo0, qd1 = QHI | (qlo0 + 2u);
  const uint32_t vsrc0 = sb + VR_OV;
  uint32_t vtb_c = sb + VR_OKVQ + hk * 4608;
  const uint32_t vtb_x = (sb + VR_OKVQ + hk * 4608) ^ (sb + VR_OKVQ + (2 + hk) * 4608);
  uint64_t vd_c = vr_d64(sb + VR_OKVQ + hk * 4608);
  const uint64_t vd_x = vd_c ^ vr_d64(sb + VR_OKVQ + (2 + hk) * 4608);
#if VR_HOIST
  uint32_t hv_s0 = vsel0, hv_s1 = vsel1, hv_l0 = vsrc0 + vld0, hv_l1 = vsrc0 + (vld0 ^ 32u), hv_st = vsto;
  int hv_lo = lo_all, hv_hi = hi_all;
#endif
  {   // zSS: ones rows before the loop
    const int wt = tid & 127;
    *reinterpret_cast<uint2*>(sm + VR_OKVQ + ((wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
#if VR_HOIST
    asm volatile("" : "+r"(hv_s0), "+r"(hv_s1), "+r"(hv_l0), "+r"(hv_l1), "+r"(hv_st), "+r"(hv_lo), "+r"(hv_hi));
#endif
    vr_wait<VR_ST - 2>();
    __syncthreads();
    if (i == 0) VR_STAMP(12);
    const int st = st_c;
    uint32_t s[16];   // xFa F16S: f16x2 scores (register 2 nt + hf = cols 2 tig, 2 tig + 1 of row half hf of n-tile nt)
    vr_wgf();
    {
      const uint32_t kl = klo0 + (uint32_t)(st * (8192 >> 4));
      xfa_qks16(s, qd0, KHI | kl, 0);
      xfa_qks16(s, qd1, KHI | (kl + 2u), 1);
    }
    vr_wgc();
    // the copies of tile i + 2 (stage i - 1, freed by the barrier above) and the page indices of tile i + 4
    if (i + VR_ST - 1 < ntiles) issue_kv(i + VR_ST - 1, true, rg_s2, rg_i2);
    issue_idx(i + 2 * VR_ST - 2, rg_i4);
    vr_commit();
#if VR_HOIST
    {
      const uint32_t so = (uint32_t)st * 8192u;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"((u ? hv_l1 : hv_l0) + so));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + hv_st + 2048u * u),
                     "r"(vr_prmt(r0, r1, hv_s0)), "r"(vr_prmt(r0, r1, hv_s1)), "r"(vr_prmt(r2, r3, hv_s0)), "r"(vr_prmt(r2, r3, hv_s1)) : "memory");
      }
    }
#else
    {
      const uint32_t vsrc = vsrc0 + st * 8192;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vsrc + (u ? (vld0 ^ 32u) : vld0)));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + vsto + 2048 * u),
                     "r"(vr_prmt(r0, r1, vsel0)), "r"(vr_prmt(r0, r1, vsel1)), "r"(vr_prmt(r2, r3, vsel0)), "r"(vr_prmt(r2, r3, vsel1)) : "memory");
      }
    }
#endif
    // Retire QK(i) and PV(i-1) before accessing s, o, lacc, or pa.
    vr_wgw();
#pragma unroll
    for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
    for (int e = 0; e < 16; ++e) vr_ru(s[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    const int t0 = start + i * 64;
#if VR_HOIST
    if (!((t0 >= hv_lo) && (t0 + 63 <= hv_hi))) {
#else
    if (!((t0 >= lo_all) && (t0 + 63 <= hi_all))) {
#endif
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int pos = t0 + 8 * nt + 2 * tig;
          const bool k0 = !(pos < vlo || pos > vhi), k1 = !(pos + 1 < vlo || pos + 1 > vhi);
          s[2 * nt + hf] = (s[2 * nt + hf] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
        }
      }
    }
    float rlo, rhi;   // tA T: balanced raw row-max trees (ssc > 0: compared against the raw thresholds)
    {
      const uint32_t a01 = xfa_hmax2(s[0], s[2]), a23 = xfa_hmax2(s[4], s[6]), a45 = xfa_hmax2(s[8], s[10]), a67 = xfa_hmax2(s[12], s[14]);
      const uint32_t b01 = xfa_hmax2(s[1], s[3]), b23 = xfa_hmax2(s[5], s[7]), b45 = xfa_hmax2(s[9], s[11]), b67 = xfa_hmax2(s[13], s[15]);
      rlo = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(a01, a23), xfa_hmax2(a45, a67)));
      rhi = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(b01, b23), xfa_hmax2(b45, b67)));
    }
    float mlo, mhi;
    float dlo, dhi;
    if (first) {
      mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
      dlo = (mlo == -INFINITY) ? 0.f : mlo; dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr0 = dlo; cr1 = dhi;
      th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      first = false;
    } else {
      dlo = cr0; dhi = cr1;
      if (__any_sync(0xffffffffu, rlo > th0 || rhi > th1)) {   // (rare) the offsets move to the row maxima
        mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
        const float nlo = fmaxf(mlo, cr0), nhi = fmaxf(mhi, cr1);
        const float alo = vr_ex2(cr0 - nlo), ahi = vr_ex2(cr1 - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr0 = nlo; cr1 = nhi; dlo = nlo; dhi = nhi;
        th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      }
    }
    // P = 2^(s ssc - offset) in e4m3, each 32-key half's PV issued as soon as it is packed
    const float mdlo = 196608.f - dlo, mdhi = 196608.f - dhi;
    const float vs8 = 8.f * ssc, vc8lo = 55.625f - 8.f * dlo, vc8hi = 55.625f - 8.f * dhi; (void)vs8; (void)vc8lo; (void)vc8hi;
    const uint32_t vs8h = xfa_h2(vs8), vc8loh = xfa_h2(vc8lo), vc8hih = xfa_h2(vc8hi);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t* sv = s + 8 * kk;
#if FV_SX
      pa[kk][0] = prmt(xfa_sx16nc(sv[0], vs8h, vc8loh), xfa_sx16nc(sv[2], vs8h, vc8loh), 0x6420u);
      pa[kk][1] = prmt(xfa_sx16nc(sv[1], vs8h, vc8hih), xfa_sx16nc(sv[3], vs8h, vc8hih), 0x6420u);
      pa[kk][2] = prmt(xfa_sx16nc(sv[4], vs8h, vc8loh), xfa_sx16nc(sv[6], vs8h, vc8loh), 0x6420u);
      pa[kk][3] = prmt(xfa_sx16nc(sv[5], vs8h, vc8hih), xfa_sx16nc(sv[7], vs8h, vc8hih), 0x6420u);
#else
      pa[kk][0] = vr_e4x4(vr_ex2b(sv[0], ssc, mdlo), vr_ex2b(sv[1], ssc, mdlo), vr_ex2(fmaf(sv[4], ssc, -dlo)), vr_ex2(fmaf(sv[5], ssc, -dlo)));
      pa[kk][1] = vr_e4x4(vr_ex2b(sv[2], ssc, mdhi), vr_ex2b(sv[3], ssc, mdhi), vr_ex2(fmaf(sv[6], ssc, -dhi)), vr_ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = vr_e4x4(vr_ex2b(sv[8], ssc, mdlo), vr_ex2b(sv[9], ssc, mdlo), vr_ex2(fmaf(sv[12], ssc, -dlo)), vr_ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = vr_e4x4(vr_ex2b(sv[10], ssc, mdhi), vr_ex2b(sv[11], ssc, mdhi), vr_ex2(fmaf(sv[14], ssc, -dhi)), vr_ex2(fmaf(sv[15], ssc, -dhi)));
#endif
      if (kk == 0) {   // every warp of this head has written its V^T rows
        vr_pfence();
        vr_wgbar(hk);
#pragma unroll
        for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) vr_ru(pa[kk][e]);
      vr_wgf();
      vr_pv(o, lacc, pa[kk], vd_c + 2 * kk);
      vr_wgc();
    }
    // Leave PV in flight across the backedge. The next iteration writes
    // the OTHER V^T buffer and does not touch o/lacc/pa before its QK wait.
    // Stamp 13 now measures PV issue, not PV completion.
    if (i == 0) VR_STAMP(13);
    if (++st_c == VR_ST) st_c = 0;
    rg_s2 = (rg_s2 == VR_ST - 1) ? 0 : rg_s2 + 1; rg_i2 = (rg_i2 == VR_IS - 1) ? 0 : rg_i2 + 1; rg_i4 = (rg_i4 == VR_IS - 1) ? 0 : rg_i4 + 1;
    vtb_c ^= vtb_x;
    vd_c ^= vd_x;
  }
  // The final PV must finish before any accumulator read or shared reuse.
  vr_wgw();
#pragma unroll
  for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
  for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
  VR_STAMP(3);
  // ---- merge: the partial at the fixed reference 2^mref, 16-byte reds into workspace copy `copy`
  {
    const float mr0 = first ? -INFINITY : cr0, mr1 = first ? -INFINITY : cr1;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = 2 * wsub + hf, hh = hk * 8 + g;
      const float lsum = vr_qsum(0.25f * lacc[2 * hf]);
      const float m = hf ? mr1 : mr0;
      const float f = (m == -INFINITY) ? 0.f : vr_ex2(m - p.mref);
      __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((STM ? bp * p.ns + split : bp * p.nc + copy) * L + j) * 16 + hh) * 64;
#if VR_R16
      if (!STM) {   // aD3 R16: quad transpose of the bf16x2 words -> lane tig holds tiles tig, tig + 4 (8 dims each), one 16-B op per tile
        uint32_t Wd[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) Wd[t] = vr_bf2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
        const bool hi2 = (tig & 2) != 0, hi1 = (tig & 1) != 0;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
          const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);   // src tig ^ 2
          const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);   // src tig ^ 1, tig ^ 3
          const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
          const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
          __nv_bfloat16* ad = acc + 8 * (4 * blk + tig);
          if (STM) __stcg(reinterpret_cast<uint4*>(ad), make_uint4(w0, w1, w2, w3));
          else asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(ad), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
      else
#endif
      {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[4 * t + 2 * hf] * f, a1 = o[4 * t + 2 * hf + 1] * f;
        const float b0 = o[4 * t + 4 + 2 * hf] * f, b1 = o[4 * t + 4 + 2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        if (STM) __stcg(reinterpret_cast<uint2*>(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)), make_uint2(vr_bf2(odd ? r0 : a0, odd ? r1 : a1), vr_bf2(odd ? b0 : r0, odd ? b1 : r1)));
        else vr_red4h(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
      }
      if (tig == 0) {
        if (STM) __stcg(p.wl + ((bp * p.ns + split) * L + j) * 16 + hh, lsum * f);
        else vr_red1(p.wl + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
  }
  // the split count and this split's slice of the 128 rows (before the wait)
  int nact = nact0;
  int R = (L * 16 + nact - 1) / nact;
  asm volatile("" : "+r"(nact), "+r"(R));
  // the gate rows of this split's first finalize pass, loaded before the wait (they do not depend on other splits)
  uint4 g0 = make_uint4(0, 0, 0, 0);
  if (COOP) {
    const int rr0 = split * R + (tid >> 3);
    if (rr0 < min(L * 16, split * R + R) && (tid >> 3) < 32)
      g0 = *reinterpret_cast<const uint4*>(p.qkv + (b * L + (rr0 >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr0 & 15)) * 64 + (tid & 7) * 8);
  }
  VR_STAMP(7);
  __syncthreads();
  int* flag = reinterpret_cast<int*>(sm + VR_OSENSE + 4);
  if (COOP) {
    // every split of the request: arrival counter (keys) with per-launch parity; the last arrival clears the other
    // parity's counter and advances the epoch; the others wait until all keys have arrived
    // aV K7 (port of cA r3a / Codex cb10 from r2_vr): every active split increments the VR_TK ticket once with a
    // self-wrapping atom.inc (wraps at nact - 1, so the final arrival leaves 0 = the slot's between-launch value);
    // the others wait for 0. No epoch / parity counters. The next launch cannot start before every CTA exits.
    if (tid == 0) {
      unsigned old;
      unsigned* c = reinterpret_cast<unsigned*>(p.cnt + VR_TK + bp);
      asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"((unsigned)nact - 1u) : "memory");
      VR_STAMP(14);
      if (old != (unsigned)nact - 1u) {
        unsigned v, n = 0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          if (v == 0) break;
          if (++n > (1u << 24)) vr_trap();
          __nanosleep(64);
        }
      }
    }
    __syncthreads();
    VR_STAMP(4);
  } else {
    if (tid == 0) {
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p.cnt + VR_TK + bp), "r"(mine) : "memory");
      *flag = old + mine == nkeys;
      if (old + mine == nkeys) p.cnt[VR_TK + bp] = 0;
    }
    __syncthreads();
    VR_STAMP(4);
    if (!*flag) return true;
    nact = STM ? nact0 : 1; R = L * 16;
  }
  // ---- finalize rows [r_lo, r_hi): sum the copies (re-zeroing them), rmsnorm(acc / l) * sigmoid(gate)
  const int r_lo = (COOP ? split : 0) * R, r_hi = min(L * 16, r_lo + R);
  const int part = tid & 7;
  if constexpr (STM) {
  // the splits' stored partials: rows in passes of rpp; per row, ngrp thread groups take every ngrp-th split, then group 0
  // adds the groups' sums (smem) and finishes the row
  {
    const int rpp = min(R, 32), ngrp = 32 / rpp, sl = tid >> 3, rin = sl % rpp, grp = sl / rpp;
    float* xs = reinterpret_cast<float*>(sm + VR_OK);
    vr_wait<0>();
    for (int rb = r_lo; rb < r_hi; rb += rpp) {
      const int rr = rb + rin;
      const bool live = rr < r_hi, act = live && grp < ngrp;
      const int j = live ? rr >> 4 : 0, hh = live ? rr & 15 : 0;
      const uint4 graw = (COOP && rb == r_lo) ? g0 : (live && grp == 0) ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                                            : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      if (act) {
#pragma unroll 4
        for (int sp = grp; sp < nact; sp += ngrp) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.ns + sp) * L + j) * 16 + hh) * 64 + part * 8;
          lsum += __ldcg(p.wl + ((bp * p.ns + sp) * L + j) * 16 + hh);
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
        }
      }
      if (ngrp > 1) {
        float* mine = xs + tid * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = y[e];
        mine[8] = lsum;
        __syncthreads();
        if (grp == 0) {
          for (int gq = 1; gq < ngrp; ++gq) {
            const float* o2 = xs + ((gq * rpp + rin) * 8 + part) * 9;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] += o2[e];
            lsum += o2[8];
          }
        }
        __syncthreads();
      }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
      ss = vr_osum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (live && grp == 0) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  } else {
  for (int rb = r_lo; rb < r_hi; rb += NT / 8) {
    const int rr = rb + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw = (COOP && rb == r_lo) ? g0 : act ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (act) {
      if (p.nc == 8) {
        uint4 xa[8]; float lc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          xa[c] = __ldcg(reinterpret_cast<const uint4*>(a));
          lc[c] = __ldcg(p.wl + ((bp * 8 + c) * L + j) * 16 + hh);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          vr_unbf8(xa[c], y);
          lsum += lc[c];
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
        }
      } else if (p.nc <= 4) {   // aC UFIN: every copy's loads in flight before any accumulate / re-zero
        uint4 xa[4]; float lc4[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          xa[c] = make_uint4(0u, 0u, 0u, 0u); lc4[c] = 0.f;
          if (c < p.nc) {
            xa[c] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8));
            lc4[c] = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (c < p.nc) {
            vr_unbf8(xa[c], y); lsum += lc4[c];
            *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
            if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
          }
        }
      } else {
#pragma unroll 1
        for (int c = 0; c < p.nc; ++c) {
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
          const float lc = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          lsum += lc;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
    ss = vr_osum(ss);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  }
  VR_STAMP(5);
  if (VR_DBG && tid == 0) g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 6] = 1;
  __syncthreads();
  return true;
}

template <bool SPEC, bool COOP, bool STM>
__global__ void __launch_bounds__(VR_NT, 2) vrpc_vr_kernel(const __grid_constant__ VRP p) {
  extern __shared__ __align__(1024) uint8_t vr_raw[];
  uint8_t* sm = vr_raw + ((1024u - (vr_sa(vr_raw) & 1023u)) & 1023u);
  VR_STAMP(0);
  if (VR_DBG && threadIdx.x == 0) { unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 15] = smid; }
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  constexpr int L = 8;
  const int seq_ld = __ldg(p.seq + b);
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int nkeys = seq + L - lo;
    // whole 64-key tiles per split: ceil(tiles / splits) via the host's magic multiplier ceil(2^32 / splits)
    const int ntl = ((nkeys + 63) >> 6) + p.ns - 1;
    const int chunk = (p.magic ? (int)__umulhi((unsigned)ntl, p.magic) : ntl) << 6;
    int start = lo + split * chunk, end = min(seq + L, start + chunk);
    int nact = (nkeys + chunk - 1) / chunk;
    // vAc: uneven whole-tile shares by dispatch wave (the first-dispatched split of an SM pair wins the schedulers):
    // splits < H weigh p.w0 / 1024 of a later split; only when every split keeps >= 1 tile (all splits active)
#if VR_UNEV
    const int tt = (nkeys + 63) >> 6;
    if (p.unev > 0 && tt >= 2 * p.ns) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.ns, H) + 1024LL * max(0, p.ns - H);
      const long long ws_ = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long we_ = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(tt * ws_ / wn) * 64;
      end = min(seq + L, lo + (int)(tt * we_ / wn) * 64);
      nact = p.ns;
    }
#endif
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      return;   // no keys: not counted by the finalize (nact counts the splits with keys)
    }
    if (vrpc_vr_split<SPEC, COOP, STM>(p, sm, b, pair, split, start, end, seq, nkeys, nact, SPEC ? seq_ld : seq)) return;
    seq = seq_ld;
  }
}


template <bool SPEC, bool COOP, bool STM>
__device__ __forceinline__ bool vrpc_vr2_split(const VRP& p, uint8_t* sm, const int b_, const int pair_, const int split_, const int start_,
                                         const int end_, const int seq_, const int nkeys_, const int nact_, const int seq_real) {
  constexpr int L = 8, NT = 512, RPP = 32;
  // (lane-0 broadcasts: warp-uniform values ptxas can keep in uniform registers)
  const int b = __shfl_sync(0xffffffffu, b_, 0), pair = __shfl_sync(0xffffffffu, pair_, 0), split = __shfl_sync(0xffffffffu, split_, 0);
  const int start = __shfl_sync(0xffffffffu, start_, 0), end = __shfl_sync(0xffffffffu, end_, 0), seq = __shfl_sync(0xffffffffu, seq_, 0);
  const int nkeys = __shfl_sync(0xffffffffu, nkeys_, 0), nact0 = __shfl_sync(0xffffffffu, nact_, 0);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int tig = lane & 3, g = lane >> 2;
  const int chain = __shfl_sync(0xffffffffu, tid >> 8, 0), ctid = tid & 255;   // vr2c: tile chain
  const int bp = b * (p.Hkv >> 1) + pair;
  const int copy = split % p.nc;
  const int ntiles = (end - start + 63) >> 6;
  const int ntc = (ntiles - chain + 1) >> 1;   // this chain's tiles: global tile 2 m + chain
  const uint32_t sb = vr_sa(sm);
  int* idx = reinterpret_cast<int*>(sm + V2_OIDX);
  const __nv_bfloat16* qst = reinterpret_cast<const __nv_bfloat16*>(sm + V2_OKVQ);
  const __nv_bfloat16* kvst = reinterpret_cast<const __nv_bfloat16*>(sm + V2_OKVST);
  float* cs = reinterpret_cast<float*>(sm + V2_OCS);
  float* sn = reinterpret_cast<float*>(sm + V2_OSN);
  const float* ifq = reinterpret_cast<const float*>(sm + V2_OIF);
  const float* scl = reinterpret_cast<const float*>(sm + V2_OSCL);
  const long long* clo = reinterpret_cast<const long long*>(sm + V2_OCLOC);
  const int* ptr = p.pt + b * p.max_pages;
  const int prow = ctid >> 1, phalf = ctid & 1, cch = ctid & 7, crow = ctid >> 3;
  // page indices of tile y (one thread per row: even threads of the first 128)
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < 64 && y < ntc) {
      const int pos = start + (2 * y + chain) * 64 + prow;
      if (pos < end && pos < seq) vr_cp4(sb + V2_OIDX + chain * 2048 + ((y % VR_IS) * 64 + prow) * 4, ptr + (pos >> p.lp));
    }
  };
  // K / V rows of tile x into stage x % 3 (rows crow, crow + 32; 16-B chunk cch); with_new: the block's new rows from smem
  auto issue_kv = [&](int x, bool with_new) {
    const int st = chain * VR_ST + x % VR_ST;
    const int* ix = idx + chain * 512 + (x % VR_IS) * 64;
    const int xg = 2 * x + chain;
    const uint32_t kst = sb + V2_OK + st * 8192, vst = sb + V2_OV + st * 8192;
    const uint32_t col = (uint32_t)(pair * 128 + cch * 16);
    if (with_new && p.lp == 0 && start + xg * 64 + 64 <= min(end, seq)) {
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k;
        const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)ix[r] << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      }
      return;
    }
    bool gen = false;
#pragma unroll
    for (int k = 0; k < 64 / RPP; ++k) {
      const int r = crow + RPP * k;
      const int pos = start + xg * 64 + r;
      const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
      if (pos < end && pos < seq) {
        const uint32_t off = ((((uint32_t)ix[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(sm + V2_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + V2_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OVN + (pos - seq) * 128 + cch * 16);
          gen = true;
        }
      } else {
        *reinterpret_cast<uint4*>(sm + V2_OK + st * 8192 + so) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm + V2_OV + st * 8192 + so) = make_uint4(0, 0, 0, 0);
      }
    }
    if (gen) vr_pfence();
  };
  int tidL = tid;
  const bool has_new = end > seq;
  // ---- prologue: page indices of the first two tiles, q rows, new k / v rows, constants
#pragma unroll
  for (int y = 0; y < VR_ST - 1; ++y) issue_idx(y);
  vr_commit();
  if (SPEC) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL)); }
#pragma unroll
  for (int e0 = 0; e0 < L * 16 * 8; e0 += NT) {
    const int e = e0 + tidL, rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
    vr_cp16(sb + V2_OKVQ + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + j) * p.ldq + (16 * pair + hh) * 64 + ch * 8);
  }
  if (has_new && tidL < 256) {
    const int e = tidL, rr = e >> 3, ch = e & 7;   // 32 rows: k (2 heads x 8 tokens), then v
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
    vr_cp16(sb + V2_OKVST + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + jj) * p.ldq + col);
  }
  if (tidL < 8) vr_cp16(sb + V2_OIF + tidL * 16, p.invf + tidL * 4);
  else if (tidL == 8) vr_cp4(sb + V2_OSCL, p.ks);
  else if (tidL == 9) vr_cp4(sb + V2_OSCL + 4, p.vs);
  else if (COOP && tidL == 10) vr_cp4(sb + V2_OSENSE, p.cnt + VR_EP + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sb + V2_OCLOC + jj * 8), "l"(p.cloc + b * L + jj));
  }
  vr_commit();
  if (split == 0 && tidL < L * 16) {   // the gate rows (read by the finalize) toward L2
    const __nv_bfloat16* gp = p.qkv + (b * L + (tidL >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tidL & 15)) * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
  }
  const float zss_if = __ldcg(p.invf + (tid & 31));   // zSS vTAB
  vr_wait<1>();
  __syncthreads();
  VR_STAMP(1);
  if (SPEC && seq_real != seq) {   // speculated length missed: drain and re-run
    vr_wait<0>();
    __syncthreads();
    return false;
  }
  // first two tiles' K / V (new rows patched after the k pass), and the next two tiles' page indices
  if (0 < ntc) issue_kv(0, false);
  issue_idx(2);
  vr_commit();
  if (p.rope && tidL < 256) {   // zSS vTAB: before the staging wait
    const int j = tidL >> 5, i = tidL & 31;
    const float ang = (float)(seq + j) * zss_if;
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    float sv, cv;
    __sincosf(rr, &sv, &cv);
    cs[tidL] = cv; sn[tidL] = sv;
  }
  VR_STAMP(8);
  vr_wait<1>();   // aT ST2: G0 + G1 landed; G2 (tile 0) may be in flight
  __syncthreads();
  VR_STAMP(9);
  const float kscale = scl[0], vscale = scl[1];
  const float ssc = p.ssc * kscale * 8.f;   // xFa F16S: q pre-scaled by 1/8
  // q pass: unit-RMS (+RoPE) queries -> e4m3, SW64 rows (j * 8 + head) per KV head; 4 threads per row, 16 dims each
  if (tidL < 256) {
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int rr = ps * 64 + (tidL >> 2), j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16 + 8);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y; x[8 + 2 * e] = fb.x; x[9 + 2 * e] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r * 0.125f;   // xFa F16S
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = cs[j * 32 + i], s = sn[j * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      const int hk = hh >> 3, r4 = j * 8 + (hh & 7);
      *reinterpret_cast<uint4*>(sm + V2_OQ8 + hk * 4096 + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(vr_e4x4(x[0], x[1], x[2], x[3]), vr_e4x4(x[4], x[5], x[6], x[7]), vr_e4x4(x[8], x[9], x[10], x[11]),
                     vr_e4x4(x[12], x[13], x[14], x[15]));
    }
  }
  if (1 < ntc) issue_kv(1, false);   // aT ST2: tile 1 behind tile 0 in the DRAM queues (G3)
  issue_idx(3);
  vr_commit();
  vr_pfence();
  VR_STAMP(10);
  // the block's new keys / values: rmsnorm (+RoPE) keys, e4m3 at the cache scales; the split holding a row writes it to the cache
  if (has_new && tidL < 256) {
    const int rr = tidL >> 3, part = tidL & 7;
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const uint4 kv = *reinterpret_cast<const uint4*>(kvst + rr * 64 + part * 8);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h2[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = vr_osum(ss);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = cs[jj * 32 + i], s = sn[jj * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) { w0 |= vr_e4(x[e] * sc) << (8 * e); w1 |= vr_e4(x[4 + e] * sc) << (8 * e); }
    *reinterpret_cast<uint2*>(sm + (kind == 0 ? V2_OKN : V2_OVN) + jj * 128 + hh * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    if (pos >= start && pos < end) {
      const uint32_t off = ((uint32_t)clo[jj] << p.lrb) + (uint32_t)((2 * pair + hh) * 64 + part * 8);
      *reinterpret_cast<uint2*>((kind == 0 ? p.kc : p.vc) + off) = make_uint2(w0, w1);
    }
  }
  __syncthreads();
  VR_STAMP(11);
  if (has_new) {   // the new rows of the two tiles already in flight
    for (int x = 0; x < VR_ST - 1 && x < ntc; ++x) {
      const int st = chain * VR_ST + x % VR_ST;
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k, pos = start + (2 * x + chain) * 64 + r;
        if (pos >= seq && pos < end) {
          const int so = r * 128 + ((cch ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(sm + V2_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + V2_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + V2_OVN + (pos - seq) * 128 + cch * 16);
        }
      }
    }
    vr_pfence();
  }
  VR_STAMP(2);
  // ---- main loop: warpgroup hk = KV head, warp wsub = tokens 2 wsub, 2 wsub + 1 (rows g / g + 8 of its m16 slice)
  const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  float cr0 = 0.f, cr1 = 0.f, th0 = 0.f, th1 = 0.f; const float tA_is = __fdividef(1.f, ssc);
  bool first = true;
#pragma unroll
  for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
  const int lo_all = p.window ? max(start, seq + (L - 1) - p.window + 1) : start;
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  // V^T (ldmatrix.trans of the stage, stmatrix into the SW64 72-row buffer, keys permuted to P's register order)
  const int vwq = warp & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld0 = vkey * 128 + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vsto = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st_c = 0;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + V2_OQ8 + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + V2_OK + chain * VR_ST * 8192 + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t QHI = (uint64_t)((512 >> 4) | (2u << 30)) << 32, KHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const uint64_t qd0 = QHI | qlo0, qd1 = QHI | (qlo0 + 2u);
  const uint32_t vsrc0 = sb + V2_OV + chain * VR_ST * 8192;
  const int vtq = chain * 4;
  uint32_t vtb_c = sb + V2_OKVQ + (vtq + hk) * 4608;
  const uint32_t vtb_x = (sb + V2_OKVQ + (vtq + hk) * 4608) ^ (sb + V2_OKVQ + (vtq + 2 + hk) * 4608);
  uint64_t vd_c = vr_d64(sb + V2_OKVQ + (vtq + hk) * 4608);
  const uint64_t vd_x = vd_c ^ vr_d64(sb + V2_OKVQ + (vtq + 2 + hk) * 4608);
  {   // zSS: ones rows before the loop
    const int wt = tid & 127;
    *reinterpret_cast<uint2*>(sm + V2_OKVQ + (vtq + (wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
#pragma unroll 1
  for (int i = 0; i < ntc; ++i) {
    vr_wait<VR_ST - 2>();
    asm volatile("bar.sync %0, 256;" :: "r"(1 + chain) : "memory");
    if (i == 0) VR_STAMP(12);
    const int st = st_c;
    uint32_t s[16];   // xFa F16S: f16x2 scores (register 2 nt + hf = cols 2 tig, 2 tig + 1 of row half hf of n-tile nt)
    vr_wgf();
    {
      const uint32_t kl = klo0 + (uint32_t)(st * (8192 >> 4));
      xfa_qks16(s, qd0, KHI | kl, 0);
      xfa_qks16(s, qd1, KHI | (kl + 2u), 1);
    }
    vr_wgc();
    // the copies of tile i + 2 (stage i - 1, freed by the barrier above) and the page indices of tile i + 4
    if (i + VR_ST - 1 < ntc) issue_kv(i + VR_ST - 1, true);
    issue_idx(i + 2 * VR_ST - 2);
    vr_commit();
    {
      const uint32_t vsrc = vsrc0 + st * 8192;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vsrc + (u ? (vld0 ^ 32u) : vld0)));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + vsto + 2048 * u),
                     "r"(vr_prmt(r0, r1, vsel0)), "r"(vr_prmt(r0, r1, vsel1)), "r"(vr_prmt(r2, r3, vsel0)), "r"(vr_prmt(r2, r3, vsel1)) : "memory");
      }
    }
    // Retire QK(i) and PV(i-1) before accessing s, o, lacc, or pa.
    vr_wgw();
#pragma unroll
    for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
    for (int e = 0; e < 16; ++e) vr_ru(s[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    const int t0 = start + (2 * i + chain) * 64;
    if (!((t0 >= lo_all) && (t0 + 63 <= hi_all))) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int pos = t0 + 8 * nt + 2 * tig;
          const bool k0 = !(pos < vlo || pos > vhi), k1 = !(pos + 1 < vlo || pos + 1 > vhi);
          s[2 * nt + hf] = (s[2 * nt + hf] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
        }
      }
    }
    float rlo, rhi;   // tA T: balanced raw row-max trees (ssc > 0: compared against the raw thresholds)
    {
      const uint32_t a01 = xfa_hmax2(s[0], s[2]), a23 = xfa_hmax2(s[4], s[6]), a45 = xfa_hmax2(s[8], s[10]), a67 = xfa_hmax2(s[12], s[14]);
      const uint32_t b01 = xfa_hmax2(s[1], s[3]), b23 = xfa_hmax2(s[5], s[7]), b45 = xfa_hmax2(s[9], s[11]), b67 = xfa_hmax2(s[13], s[15]);
      rlo = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(a01, a23), xfa_hmax2(a45, a67)));
      rhi = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(b01, b23), xfa_hmax2(b45, b67)));
    }
    float mlo, mhi;
    float dlo, dhi;
    if (first) {
      mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
      dlo = (mlo == -INFINITY) ? 0.f : mlo; dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr0 = dlo; cr1 = dhi;
      th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      first = false;
    } else {
      dlo = cr0; dhi = cr1;
      if (__any_sync(0xffffffffu, rlo > th0 || rhi > th1)) {   // (rare) the offsets move to the row maxima
        mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
        const float nlo = fmaxf(mlo, cr0), nhi = fmaxf(mhi, cr1);
        const float alo = vr_ex2(cr0 - nlo), ahi = vr_ex2(cr1 - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr0 = nlo; cr1 = nhi; dlo = nlo; dhi = nhi;
        th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
      }
    }
    // P = 2^(s ssc - offset) in e4m3, each 32-key half's PV issued as soon as it is packed
    const float mdlo = 196608.f - dlo, mdhi = 196608.f - dhi;
    const float vs8 = 8.f * ssc, vc8lo = 55.625f - 8.f * dlo, vc8hi = 55.625f - 8.f * dhi; (void)vs8; (void)vc8lo; (void)vc8hi;
    const uint32_t vs8h = xfa_h2(vs8), vc8loh = xfa_h2(vc8lo), vc8hih = xfa_h2(vc8hi);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t* sv = s + 8 * kk;
#if FV_SX
      pa[kk][0] = prmt(xfa_sx16nc(sv[0], vs8h, vc8loh), xfa_sx16nc(sv[2], vs8h, vc8loh), 0x6420u);
      pa[kk][1] = prmt(xfa_sx16nc(sv[1], vs8h, vc8hih), xfa_sx16nc(sv[3], vs8h, vc8hih), 0x6420u);
      pa[kk][2] = prmt(xfa_sx16nc(sv[4], vs8h, vc8loh), xfa_sx16nc(sv[6], vs8h, vc8loh), 0x6420u);
      pa[kk][3] = prmt(xfa_sx16nc(sv[5], vs8h, vc8hih), xfa_sx16nc(sv[7], vs8h, vc8hih), 0x6420u);
#else
      pa[kk][0] = vr_e4x4(vr_ex2b(sv[0], ssc, mdlo), vr_ex2b(sv[1], ssc, mdlo), vr_ex2(fmaf(sv[4], ssc, -dlo)), vr_ex2(fmaf(sv[5], ssc, -dlo)));
      pa[kk][1] = vr_e4x4(vr_ex2b(sv[2], ssc, mdhi), vr_ex2b(sv[3], ssc, mdhi), vr_ex2(fmaf(sv[6], ssc, -dhi)), vr_ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = vr_e4x4(vr_ex2b(sv[8], ssc, mdlo), vr_ex2b(sv[9], ssc, mdlo), vr_ex2(fmaf(sv[12], ssc, -dlo)), vr_ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = vr_e4x4(vr_ex2b(sv[10], ssc, mdhi), vr_ex2b(sv[11], ssc, mdhi), vr_ex2(fmaf(sv[14], ssc, -dhi)), vr_ex2(fmaf(sv[15], ssc, -dhi)));
#endif
      if (kk == 0) {   // every warp of this head has written its V^T rows
        vr_pfence();
        asm volatile("bar.sync %0, 128;" :: "r"(3 + hk + 2 * chain) : "memory");
#pragma unroll
        for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) vr_ru(pa[kk][e]);
      vr_wgf();
      vr_pv(o, lacc, pa[kk], vd_c + 2 * kk);
      vr_wgc();
    }
    // Leave PV in flight across the backedge. The next iteration writes
    // the OTHER V^T buffer and does not touch o/lacc/pa before its QK wait.
    // Stamp 13 now measures PV issue, not PV completion.
    if (i == 0) VR_STAMP(13);
    if (++st_c == VR_ST) st_c = 0;
    vtb_c ^= vtb_x;
    vd_c ^= vd_x;
  }
  // The final PV must finish before any accumulator read or shared reuse.
  vr_wgw();
#pragma unroll
  for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
  for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
  VR_STAMP(3);
  if (VR_DBG && tid == 256) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 6] = _t; }
  // ---- vr2c: chain 1 -> chain 0 (same thread layout: thread t of chain 0 holds the rows of thread t + 256)
#if V2_HAND
  vr_wait<0>();
  __syncthreads();
  {
    float* xs = reinterpret_cast<float*>(sm + V2_OK) + ctid;   // [value][256] (conflict-free)
    if (chain == 1) {
#pragma unroll
      for (int e = 0; e < 32; ++e) xs[e * 256] = o[e];
#pragma unroll
      for (int e = 0; e < 4; ++e) xs[(32 + e) * 256] = lacc[e];
      xs[36 * 256] = first ? -INFINITY : cr0; xs[37 * 256] = first ? -INFINITY : cr1;
    }
    __syncthreads();
    if (chain == 0) {
      const float ma0 = first ? -INFINITY : cr0, mb0 = first ? -INFINITY : cr1, ma1 = xs[36 * 256], mb1 = xs[37 * 256];
      const float Ma = fmaxf(ma0, ma1), Mb = fmaxf(mb0, mb1);
      const float fa0 = (ma0 == -INFINITY) ? 0.f : vr_ex2(ma0 - Ma), fa1 = (ma1 == -INFINITY) ? 0.f : vr_ex2(ma1 - Ma);
      const float fb0 = (mb0 == -INFINITY) ? 0.f : vr_ex2(mb0 - Mb), fb1 = (mb1 == -INFINITY) ? 0.f : vr_ex2(mb1 - Mb);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[4 * t] = o[4 * t] * fa0 + xs[(4 * t) * 256] * fa1; o[4 * t + 1] = o[4 * t + 1] * fa0 + xs[(4 * t + 1) * 256] * fa1;
        o[4 * t + 2] = o[4 * t + 2] * fb0 + xs[(4 * t + 2) * 256] * fb1; o[4 * t + 3] = o[4 * t + 3] * fb0 + xs[(4 * t + 3) * 256] * fb1;
      }
      lacc[0] = lacc[0] * fa0 + xs[32 * 256] * fa1; lacc[1] = lacc[1] * fa0 + xs[33 * 256] * fa1;
      lacc[2] = lacc[2] * fb0 + xs[34 * 256] * fb1; lacc[3] = lacc[3] * fb0 + xs[35 * 256] * fb1;
      cr0 = Ma; cr1 = Mb; first = false;
    }
  }
  if (chain == 0) {
#else
  {   // V2_HAND 0: every chain reds its own partial (fixed reference: the copies sum linearly)
#endif
    const float mr0 = first ? -INFINITY : cr0, mr1 = first ? -INFINITY : cr1;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = 2 * wsub + hf, hh = hk * 8 + g;
      const float lsum = vr_qsum(0.25f * lacc[2 * hf]);
      const float m = hf ? mr1 : mr0;
      const float f = (m == -INFINITY) ? 0.f : vr_ex2(m - p.mref);
      __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((STM ? bp * p.ns + split : bp * p.nc + copy) * L + j) * 16 + hh) * 64;
#if VR_R16
      if (!STM) {   // aD3 R16: quad transpose of the bf16x2 words -> lane tig holds tiles tig, tig + 4 (8 dims each), one 16-B op per tile
        uint32_t Wd[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) Wd[t] = vr_bf2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
        const bool hi2 = (tig & 2) != 0, hi1 = (tig & 1) != 0;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
          const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);   // src tig ^ 2
          const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
          const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);   // src tig ^ 1, tig ^ 3
          const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
          const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
          __nv_bfloat16* ad = acc + 8 * (4 * blk + tig);
          if (STM) __stcg(reinterpret_cast<uint4*>(ad), make_uint4(w0, w1, w2, w3));
          else asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(ad), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
      else
#endif
      {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[4 * t + 2 * hf] * f, a1 = o[4 * t + 2 * hf + 1] * f;
        const float b0 = o[4 * t + 4 + 2 * hf] * f, b1 = o[4 * t + 4 + 2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        if (STM) __stcg(reinterpret_cast<uint2*>(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)), make_uint2(vr_bf2(odd ? r0 : a0, odd ? r1 : a1), vr_bf2(odd ? b0 : r0, odd ? b1 : r1)));
        else vr_red4h(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
      }
      if (tig == 0) {
        if (STM) __stcg(p.wl + ((bp * p.ns + split) * L + j) * 16 + hh, lsum * f);
        else vr_red1(p.wl + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
  }
  // the split count and this split's slice of the 128 rows (before the wait)
  int nact = nact0;
  int R = (L * 16 + nact - 1) / nact;
  asm volatile("" : "+r"(nact), "+r"(R));
  // the gate rows of this split's first finalize pass, loaded before the wait (they do not depend on other splits)
  uint4 g0 = make_uint4(0, 0, 0, 0);
  if (COOP) {
    const int rr0 = split * R + (tid >> 3);
    if (rr0 < min(L * 16, split * R + R) && (tid >> 3) < NT / 8)
      g0 = *reinterpret_cast<const uint4*>(p.qkv + (b * L + (rr0 >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr0 & 15)) * 64 + (tid & 7) * 8);
  }
  VR_STAMP(7);
  __syncthreads();
  int* flag = reinterpret_cast<int*>(sm + V2_OSENSE + 4);
  if (COOP) {
    // every split of the request: arrival counter (keys) with per-launch parity; the last arrival clears the other
    // parity's counter and advances the epoch; the others wait until all keys have arrived
    if (tid == 0) {
      const int ep = *reinterpret_cast<const int*>(sm + V2_OSENSE);
      int* c = p.cnt + ((ep & 1) ? VR_CB : 0) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      VR_STAMP(14);
      if (old + mine == nkeys) {
        p.cnt[((ep & 1) ? 0 : VR_CB) + bp] = 0;
        p.cnt[VR_EP + bp] = ep + 1;
      } else {
        int v;
        unsigned n = 0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          if (v >= nkeys) break;
          if (++n > (1u << 24)) vr_trap();
          __nanosleep(64);
        }
      }
    }
    __syncthreads();
    VR_STAMP(4);
  } else {
    if (tid == 0) {
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p.cnt + VR_TK + bp), "r"(mine) : "memory");
      *flag = old + mine == nkeys;
      if (old + mine == nkeys) p.cnt[VR_TK + bp] = 0;
    }
    __syncthreads();
    VR_STAMP(4);
    if (!*flag) return true;
    nact = STM ? nact0 : 1; R = L * 16;
  }
  // ---- finalize rows [r_lo, r_hi): sum the copies (re-zeroing them), rmsnorm(acc / l) * sigmoid(gate)
  const int r_lo = (COOP ? split : 0) * R, r_hi = min(L * 16, r_lo + R);
  const int part = tid & 7;
  if constexpr (STM) {
  // the splits' stored partials: rows in passes of rpp; per row, ngrp thread groups take every ngrp-th split, then group 0
  // adds the groups' sums (smem) and finishes the row
  {
    const int rpp = min(R, 32), ngrp = 32 / rpp, sl = tid >> 3, rin = sl % rpp, grp = sl / rpp;
    float* xs = reinterpret_cast<float*>(sm + V2_OK);
    vr_wait<0>();
    for (int rb = r_lo; rb < r_hi; rb += rpp) {
      const int rr = rb + rin;
      const bool live = rr < r_hi, act = live && grp < ngrp;
      const int j = live ? rr >> 4 : 0, hh = live ? rr & 15 : 0;
      const uint4 graw = (COOP && rb == r_lo) ? g0 : (live && grp == 0) ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                                            : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      if (act) {
#pragma unroll 4
        for (int sp = grp; sp < nact; sp += ngrp) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.ns + sp) * L + j) * 16 + hh) * 64 + part * 8;
          lsum += __ldcg(p.wl + ((bp * p.ns + sp) * L + j) * 16 + hh);
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
        }
      }
      if (ngrp > 1) {
        float* mine = xs + tid * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = y[e];
        mine[8] = lsum;
        __syncthreads();
        if (grp == 0) {
          for (int gq = 1; gq < ngrp; ++gq) {
            const float* o2 = xs + ((gq * rpp + rin) * 8 + part) * 9;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] += o2[e];
            lsum += o2[8];
          }
        }
        __syncthreads();
      }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
      ss = vr_osum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (live && grp == 0) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  } else {
  for (int rb = r_lo; rb < r_hi; rb += NT / 8) {
    const int rr = rb + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw = (COOP && rb == r_lo) ? g0 : act ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (act) {
      if (p.nc == 8) {
        uint4 xa[8]; float lc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          xa[c] = __ldcg(reinterpret_cast<const uint4*>(a));
          lc[c] = __ldcg(p.wl + ((bp * 8 + c) * L + j) * 16 + hh);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          vr_unbf8(xa[c], y);
          lsum += lc[c];
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
        }
      } else if (p.nc <= 4) {   // aC UFIN: every copy's loads in flight before any accumulate / re-zero
        uint4 xa[4]; float lc4[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          xa[c] = make_uint4(0u, 0u, 0u, 0u); lc4[c] = 0.f;
          if (c < p.nc) {
            xa[c] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8));
            lc4[c] = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (c < p.nc) {
            vr_unbf8(xa[c], y); lsum += lc4[c];
            *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
            if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
          }
        }
      } else {
#pragma unroll 1
        for (int c = 0; c < p.nc; ++c) {
          __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
          const float lc = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          lsum += lc;
          *reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
          if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
    ss = vr_osum(ss);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  }
  VR_STAMP(5);
  __syncthreads();
  return true;
}

template <bool SPEC, bool COOP, bool STM>
__global__ void __launch_bounds__(512, 1) vrpc_vr2_kernel(const __grid_constant__ VRP p) {
  extern __shared__ __align__(1024) uint8_t vr_raw[];
  uint8_t* sm = vr_raw + ((1024u - (vr_sa(vr_raw) & 1023u)) & 1023u);
  VR_STAMP(0);
  if (VR_DBG && threadIdx.x == 0) { unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    g_vrdbg[(((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) & 4095) * 16 + 15] = smid; }
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  constexpr int L = 8;
  const int seq_ld = __ldg(p.seq + b);
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int nkeys = seq + L - lo;
    // whole 64-key tiles per split: ceil(tiles / splits) via the host's magic multiplier ceil(2^32 / splits)
    const int ntl = ((nkeys + 63) >> 6) + p.ns - 1;
    const int chunk = (p.magic ? (int)__umulhi((unsigned)ntl, p.magic) : ntl) << 6;
    int start = lo + split * chunk, end = min(seq + L, start + chunk);
    int nact = (nkeys + chunk - 1) / chunk;
    // vAc: uneven whole-tile shares by dispatch wave (the first-dispatched split of an SM pair wins the schedulers):
    // splits < H weigh p.w0 / 1024 of a later split; only when every split keeps >= 1 tile (all splits active)
#if VR_UNEV
    const int tt = (nkeys + 63) >> 6;
    if (p.unev > 0 && tt >= 2 * p.ns) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.ns, H) + 1024LL * max(0, p.ns - H);
      const long long ws_ = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long we_ = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(tt * ws_ / wn) * 64;
      end = min(seq + L, lo + (int)(tt * we_ / wn) * 64);
      nact = p.ns;
    }
#endif
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      return;   // no keys: not counted by the finalize (nact counts the splits with keys)
    }
    if (vrpc_vr2_split<SPEC, COOP, STM>(p, sm, b, pair, split, start, end, seq, nkeys, nact, SPEC ? seq_ld : seq)) return;
    seq = seq_ld;
  }
}


template <bool SPEC, bool COOP, bool STM> static void vr2_setup() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(vr2_kernel<SPEC, COOP, STM>, cudaFuncAttributeMaxDynamicSharedMemorySize, V2_SMEM + 1024); set = true; }
}
template <bool SPEC, bool COOP, bool STM> static void vr_setup() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(vr_kernel<SPEC, COOP, STM>, cudaFuncAttributeMaxDynamicSharedMemorySize, VR_SMEM + 1024); set = true; }
}
int vr_occupancy() {
  int n = 0; vr_setup<false, true, false>();
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, vr_kernel<false, true, false>, VR_NT, VR_SMEM + 1024);
  return n;
}
void vr_dbg_read(long dst) { cudaMemcpyFromSymbol((void*)dst, g_vrdbg, sizeof(g_vrdbg)); }
void vr_dbg_clr() { static unsigned long long z[4096 * 16]; cudaMemcpyToSymbol(g_vrdbg, z, sizeof(z)); }
void vr_launch(long qkv, long seq, long cloc, long kc, long vc, long pt, long ks, long vs, long invf, long out, long wacc, long wl,
               long cnt, int B, int Hq, int Hkv, int P, int max_pages, int ldq, int window, int rope, int ns, int nc,
               double ssc, double mref, int spec, int coop, long stream, int unev, int w0, int stm) {
  if (B == 1 && Hq == 16 && Hkv == 2 && P == 1 && window == 0 && !rope && coop && !stm && nc == 8 && ldq == 2304) { r2_vr_launch(qkv,seq,cloc,kc,vc,pt,ks,vs,invf,out,wacc,wl,cnt,B,Hq,Hkv,P,max_pages,ldq,window,rope,ns,nc,ssc,mref,spec,coop,stream,unev,w0,stm);return; }
  VRP p;
  p.qkv = (const __nv_bfloat16*)qkv; p.seq = (const int*)seq; p.cloc = (const long long*)cloc;
  p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc; p.pt = (const int*)pt; p.ks = (const float*)ks; p.vs = (const float*)vs;
  p.invf = (const float*)invf; p.out = (__nv_bfloat16*)out; p.wacc = (float*)wacc; p.wl = (float*)wl; p.cnt = (int*)cnt;
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.P = P; p.lp = 0; while ((1 << p.lp) < P) ++p.lp;
  p.lrb = 0; while ((1 << p.lrb) < Hkv * 64) ++p.lrb;
  p.max_pages = max_pages; p.ldq = ldq; p.window = window; p.rope = rope; p.ns = ns; p.nc = nc;
  p.magic = (ns >= 2 && ns <= 1024) ? (unsigned)(((1ull << 32) + (unsigned long long)ns - 1) / (unsigned long long)ns) : 0u;
  p.ssc = (float)ssc; p.mref = (float)mref; p.unev = unev; p.w0 = w0;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(ns, B, Hkv / 2); lc.blockDim = dim3(VR_NT); lc.dynamicSmemBytes = VR_SMEM + 1024;
  lc.stream = (cudaStream_t)stream;
  // q_len == 8 and head_dim == 64 are fixed by this entry point.
  // Preserve all original dispatch for other shapes and override plans.
  const bool vrpc_shape = Hq == 16 && Hkv == 2 && P == 1 &&
      window == 2048 && ldq == 2304 && nc == 2 && coop == 1 &&
      spec == 0 && unev == 0 && w0 == 1024;
  if (vrpc_shape && B == 16 && ns == 8 && stm == 0) {
    static bool set = false;
    if (!set) {
      cudaFuncSetAttribute(vrpc_vr_kernel<false, true, false>,
                          cudaFuncAttributeMaxDynamicSharedMemorySize, VR_SMEM + 1024);
      set = true;
    }
    cudaLaunchKernelEx(&lc, vrpc_vr_kernel<false, true, false>, p);
    return;
  }
#define VR_L(S, C, M) do { vr_setup<S, C, M>(); cudaLaunchKernelEx(&lc, vr_kernel<S, C, M>, p); } while (0)
  if (stm == 2) {   // aZ vr2c
    lc.blockDim = dim3(512); lc.dynamicSmemBytes = V2_SMEM + 1024;
    if (coop) { vr2_setup<false, true, false>(); cudaLaunchKernelEx(&lc, vr2_kernel<false, true, false>, p); }
    else { vr2_setup<false, false, false>(); cudaLaunchKernelEx(&lc, vr2_kernel<false, false, false>, p); }
  } else if (stm) {   // (sliding windows: no SPEC instance)
    if (coop) VR_L(false, true, true); else VR_L(false, false, true);
  } else if (coop) { if (spec) VR_L(true, true, false); else VR_L(false, true, false); }
  else { if (spec) VR_L(true, false, false); else VR_L(false, false, false); }
#undef VR_L
}

int attn_occupancy(int L, int ws) {
  if (ws == 3) return fv_occupancy();
  int n = 0;
  if (L > 1 && ws) { setup_ws<true, true>(); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, ws_kernel<true, true>, SWT, SSMEM + 1024); return n; }
  if (L > 1 && USE_WG) { setup_wg<true, true>(); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, wg_kernel<true, true>, WT, WSMEM); return n; }
  if (L == 1) { setup_attr<true, true>(); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel<true, true, false>, NTHR, ASMEM); }
  else { setup_attr<false, true>(); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel<false, true, false>, NTHR, ASMEM); }
  return n;
}

void attn_launch(long qkv, long cloc, long invf, long kc, long vc, long pt, long kvlen, long ks, long vs, long op, long lp, long out,
                 int pt_stride, int HQ, int HKV, int page, int window, int nsplit, int L, double sl2, double qsf, int rope, int B, int ws, long stream, int csz, int swd, long cnt, int swf) {
  P p;
  p.ws = L == 1 ? csz : ws;
  SP sp; sp.out = (__nv_bfloat16*)out; sp.cnt = (unsigned*)cnt;
  p.qkv = (const __nv_bfloat16*)qkv; p.cloc = (const long long*)cloc; p.invf = (const float*)invf;
  p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc; p.pt = (const int*)pt;
  p.kvlen = (const int*)kvlen; p.ks = (const float*)ks; p.vs = (const float*)vs; p.op = (float*)op; p.lp = (float*)lp;
  if (L == 1 && csz > 1 && nsplit == csz) p.op = (float*)out;
  p.pt_stride = pt_stride; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.nsplit = nsplit; p.L = L;
  p.sl2 = (float)sl2; p.qsf = (float)qsf;
  dim3 grid(nsplit, B, HKV / 2);
  cudaStream_t s = (cudaStream_t)stream;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = grid; lc.stream = s; lc.numAttrs = 0;
  cudaLaunchAttribute la[1];
  if (csz > 1) { la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = csz; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1; lc.attrs = la; lc.numAttrs = 1; }
  if (ws == 3 && (B == 16 || B == 32) && HQ == 16 && HKV == 2 && L == 8 && !window && !rope) {
    p.ws=B;lc.gridDim=dim3(max(1,nsplit/2),1,HKV/2);lc.blockDim=dim3(CF_NT);lc.dynamicSmemBytes=CF_SMEM2+1024;
    if(page==1) {setup_cf<true>();cudaLaunchKernelEx(&lc,cf_kernel<true>,p,sp);}
    else {setup_cf<false>();cudaLaunchKernelEx(&lc,cf_kernel<false>,p,sp);}
    return;
  }
  if (ws == 3) {   // vA fv: full-layer verify, flat partition, in-kernel merge
    p.ws = B; lc.gridDim = dim3(max(1, nsplit / 2), 1, HKV / 2); lc.blockDim = dim3(FV_NT); lc.dynamicSmemBytes = FV_SMEM2 + 1024;
    if (page == 1) { setup_fv<true>(); cudaLaunchKernelEx(&lc, fv_kernel<true>, p, sp); }
    else { setup_fv<false>(); cudaLaunchKernelEx(&lc, fv_kernel<false>, p, sp); }
    return;
  }
  if (swf == 2) {
    if (page == 1) launch_swg<true>(lc, p, sp); else launch_swg<false>(lc, p, sp);
    return;   // vA amerge: merged in-kernel
  } else if (swf & 3) {
    if (page == 1) launch_swf<true>(lc, p, sp); else launch_swf<false>(lc, p, sp);
    return;   // vA amerge: merged in-kernel
  } else if (swd == 16) {
    if (page == 1) launch_svd<true>(lc, p, sp); else launch_svd<false>(lc, p, sp);
    return;
  } else if (swd == 17) {
    if (page == 1) launch_svt<true>(lc, p, sp); else launch_svt<false>(lc, p, sp);
    return;
  } else if (swd == 18) {
    if (B == 1) {   // cA: c6-shaped batch 1 only; kF k6: page 1, L 8, tp8, window <= 2048 -> one 16-CTA cluster per KV head
      if (page == 1 && L == 8 && HQ == 16 && HKV == 2 && window >= 8 && window <= 2048) k6c6_launch(lc, p, sp);
      else if (page == 1) cj06_launch<true>(lc, p, sp); else cj06_launch<false>(lc, p, sp);
    }
    else { if (page == 1) launch_svq<true>(lc, p, sp); else launch_svq<false>(lc, p, sp); }
    return;
  } else if (B == 16 && L == 1 && page == 1 && window > 0 && window <= 2048 && HQ == 16 && HKV == 2 && swd == 5 && nsplit == 16) {
    ci06d_launch(lc, p, sp);
    return;
  } else if (swd == 2 && nsplit == 8 && B >= 17 && L == 1 && page == 1 && HQ == 16 && HKV == 2 && window > 0 && window <= 2048 && rope) {
    ci8_launch(lc, p, sp);   // one-token sliding step, many requests: the f16 ci06d design, workspace merge
    return;
  } else if (swd) {
    const int merge = (swd & 3) == 3 ? 0 : (swd & 3);
    const bool pr = (swd & 4) != 0;
    if (nsplit == 16) { if (page == 1) { if (pr) launch_swd<16, true, true>(lc, p, sp, merge); else launch_swd<16, true, false>(lc, p, sp, merge); } else { if (pr) launch_swd<16, false, true>(lc, p, sp, merge); else launch_swd<16, false, false>(lc, p, sp, merge); } }
    else { if (page == 1) { if (pr) launch_swd<8, true, true>(lc, p, sp, merge); else launch_swd<8, true, false>(lc, p, sp, merge); } else { if (pr) launch_swd<8, false, true>(lc, p, sp, merge); else launch_swd<8, false, false>(lc, p, sp, merge); } }
    if (merge != 0) return;
  } else if (L == 1) {
    lc.blockDim = dim3(NTHR); lc.dynamicSmemBytes = ASMEM;
    if (page == 1) {
      if (rope) { setup_attr<true, true, true>(); cudaLaunchKernelEx(&lc, attn_kernel<true, true, true>, p); }
      else { setup_attr<true, false, true>(); cudaLaunchKernelEx(&lc, attn_kernel<true, false, true>, p); }
    } else {
      if (rope) { setup_attr<true, true, false>(); cudaLaunchKernelEx(&lc, attn_kernel<true, true, false>, p); }
      else { setup_attr<true, false, false>(); cudaLaunchKernelEx(&lc, attn_kernel<true, false, false>, p); }
    }
  } else if (ws == 2 && WS5ON) {
    lc.gridDim = dim3(nsplit, B, HKV); lc.blockDim = dim3(256); lc.dynamicSmemBytes = W5_SSMEM + 1024;
    if (page == 1) { if (rope) { setup_ws5<true, true>(); cudaLaunchKernelEx(&lc, ws5_kernel<true, true>, p); } else { setup_ws5<false, true>(); cudaLaunchKernelEx(&lc, ws5_kernel<false, true>, p); } }
    else { if (rope) { setup_ws5<true, false>(); cudaLaunchKernelEx(&lc, ws5_kernel<true, false>, p); } else { setup_ws5<false, false>(); cudaLaunchKernelEx(&lc, ws5_kernel<false, false>, p); } }
  } else if (ws && (!window || WS2S)) {
    // full layers: converter warps take the V conversion off the consumers' critical path
    lc.blockDim = dim3(SWT); lc.dynamicSmemBytes = W2_SSMEM + 1024;
    if (page == 1) {
      if (rope) { setup_ws2<true, true>(); cudaLaunchKernelEx(&lc, ws2_kernel<true, true>, p); }
      else { setup_ws2<false, true>(); cudaLaunchKernelEx(&lc, ws2_kernel<false, true>, p); }
    } else {
      if (rope) { setup_ws2<true, false>(); cudaLaunchKernelEx(&lc, ws2_kernel<true, false>, p); }
      else { setup_ws2<false, false>(); cudaLaunchKernelEx(&lc, ws2_kernel<false, false>, p); }
    }
  } else if (ws) {
    lc.blockDim = dim3(SWT); lc.dynamicSmemBytes = SSMEM + 1024;
    if (page == 1) {
      if (rope) { setup_ws<true, true>(); cudaLaunchKernelEx(&lc, ws_kernel<true, true>, p); }
      else { setup_ws<false, true>(); cudaLaunchKernelEx(&lc, ws_kernel<false, true>, p); }
    } else {
      if (rope) { setup_ws<true, false>(); cudaLaunchKernelEx(&lc, ws_kernel<true, false>, p); }
      else { setup_ws<false, false>(); cudaLaunchKernelEx(&lc, ws_kernel<false, false>, p); }
    }
  } else {
    lc.blockDim = dim3(WT); lc.dynamicSmemBytes = WSMEM;
    if (page == 1) {
      if (rope) { setup_wg<true, true>(); cudaLaunchKernelEx(&lc, wg_kernel<true, true>, p); }
      else { setup_wg<false, true>(); cudaLaunchKernelEx(&lc, wg_kernel<false, true>, p); }
    } else {
      if (rope) { setup_wg<true, false>(); cudaLaunchKernelEx(&lc, wg_kernel<true, false>, p); }
      else { setup_wg<false, false>(); cudaLaunchKernelEx(&lc, wg_kernel<false, false>, p); }
    }
  }
  if (csz > 1 && nsplit == csz) return;
  if (csz > 1) nsplit /= csz;
  CP c; c.op = (const float*)op; c.lp = (const float*)lp; c.qkv = (const __nv_bfloat16*)qkv; c.out = (__nv_bfloat16*)out;
  c.HQ = HQ; c.HKV = HKV; c.L = L; c.nsplit = nsplit; c.B = B;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(HQ, B * L); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (c.nsplit <= 8 && SMALLC) { cfg.gridDim = dim3((B * L * HQ + 7) / 8); cfg.blockDim = dim3(128); cudaLaunchKernelEx(&cfg, combine_small, c); }
  else if (c.nsplit > 32 && c.nsplit <= 160 && CWIDE && L == 1) { cfg.blockDim = dim3(512); cudaLaunchKernelEx(&cfg, combine_wide<5>, c); }
  else if (c.nsplit > 32 && c.nsplit <= 256 && CWIDE && L == 1) { cfg.blockDim = dim3(512); cudaLaunchKernelEx(&cfg, combine_wide<8>, c); }
  else if (c.nsplit > 32) { cfg.blockDim = dim3(512); cudaLaunchKernelEx(&cfg, combine_kernel<32>, c); }
  else cudaLaunchKernelEx(&cfg, combine_kernel<8>, c);
}
"""


def _mod():
    if not _MOD:
        from torch.utils.cpp_extension import load_inline
        cpp = ("void attn_launch(long qkv, long cloc, long invf, long kc, long vc, long pt, long kvlen, long ks, long vs, long op, long lp, long out,"
               " int pt_stride, int HQ, int HKV, int page, int window, int nsplit, int L, double sl2, double qsf, int rope, int B, int ws, long stream, int csz, int swd, long cnt, int swf);"
               "int attn_occupancy(int L, int ws); void vr_launch(long qkv, long seq, long cloc, long kc, long vc, long pt, long ks, long vs, long invf, long out, long wacc, long wl, long cnt, int B, int Hq, int Hkv, int P, int max_pages, int ldq, int window, int rope, int ns, int nc, double ssc, double mref, int spec, int coop, long stream, int unev, int w0, int stm); int vr_occupancy(); void vr_dbg_read(long dst); void vr_dbg_clr(); void fv_dbg(long dst); void k6_set(int m); void k6_read(long dst);")
        _MOD.append(load_inline(name="attn_sp1kb_pvc8", cpp_sources=cpp, cuda_sources=_CUDA_SRC, functions=["attn_launch", "attn_occupancy", "vr_launch", "vr_occupancy", "vr_dbg_read", "vr_dbg_clr", "fv_dbg", "k6_set", "k6_read"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fvisibility=hidden", "-Xcompiler", "-fno-gnu-unique"], extra_cflags=["-fvisibility=hidden", "-fno-gnu-unique"],
                                verbose=False))
    return _MOD[0]


def _inv_freq(theta, d, device):
    key = (theta, d, str(device))
    t = _INV_FREQ.get(key)
    if t is None:
        # Exactly as the reference builds it (a constant of the model config).
        t = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        _INV_FREQ[key] = t
    return t


def _num_sms(device):
    i = device.index if device.index is not None else torch.cuda.current_device()
    if i not in _NUM_SMS:
        _NUM_SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NUM_SMS[i]


def _plan(batch, pairs_per_req, max_keys, sms, waves, min_tiles, length, ws=0):
    """Splits per (request, KV-head pair): fill whole waves of resident CTAs (no tail wave)."""
    if (length, ws) not in _OCC:
        _OCC[(length, ws)] = max(1, _mod().attn_occupancy(length, ws))
    slots = _OCC[(length, ws)] * sms
    pairs = batch * pairs_per_req
    cap = max(1, -(-max_keys // (min_tiles * 64)))
    best = None
    for w in range(1, 65):
        ns = (w * slots) // pairs
        if ns < 1:
            continue
        if ns > cap:
            break
        best = ns
        if w >= waves:
            break
    if best is None:
        best = min(cap, max(1, -(-slots // pairs)))
    return best


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0 and 1 <= length <= 8
    page = cfg["page_size"]
    window = cfg["window"]
    qkv = data["qkv"]
    device = qkv.device
    page_table = data["page_table"]
    rope = bool(cfg["rope_theta"])
    inv_freq = _inv_freq(cfg["rope_theta"] if rope else 1.0, d, device)
    m = length * 8
    o = OVERRIDE
    # vAc vr: per-request q_len-8 kernel
    if (length == 8 and o.get("vr", 1) and (page & (page - 1)) == 0 and batch * (hkv // 2) <= 4096
            and data["k_cache"].numel() < (1 << 32) and data["v_cache"].numel() < (1 << 32)):
        sms = _num_sms(device)
        reqs = batch * (hkv // 2)
        width = page_table.shape[1]
        vrn = 0
        if not window and batch == 1 and hkv == 2 and 1:
            tiles = max(1, -(-(width * page) // 64))
            vrn = max(1, min(tiles, ((2 * sms * 21) // 22) // reqs)); vrc = max(1, min(vrn, 8)); vco = int(vrn >= 64)
        elif window and reqs >= 16 and 1:
            tiles = max(1, -(-min(window + length - 1, width * page) // 64))
            vrn = max(1, min(tiles, (sms * 1) // reqs)); vrc = 2; vco = 1
        vrn = int(o.get("vrns", vrn))
        if vrn:
            if (8, 7) not in _OCC:
                _OCC[(8, 7)] = max(1, _mod().vr_occupancy())
            if vrn * batch * (hkv // 2) > _OCC[(8, 7)] * sms:
                vco = 0
            vrc = int(o.get("vrnc", vrc))
            vstm = int(o.get("vrstm", 1 if (window and reqs >= 24) else 0))
            if window and int(o.get("vr2c", 1)) and vrn * reqs <= sms and reqs >= 24:   # c10-like only (c8 x0.98)
                vstm = 2; vco = 1
            # two workspaces: the reds merge needs zero at entry (its finalize re-zeroes); the store merge leaves its
            # slots written (one per split), so it must never share the reds' rows. One counter set (shape-agnostic protocol)
            rows = max(batch * (hkv // 2) * (vrn if vstm == 1 else vrc) * 128, 1 << 13)
            w = _VRW.get((device, vstm))
            if w is None or w[1].numel() < rows:
                w = _VRW[(device, vstm)] = (torch.zeros(rows * 64, dtype=torch.float32, device=device), torch.zeros(rows, dtype=torch.float32, device=device))
            vcnt = _VRW.get((device, "cnt"))
            if vcnt is None:
                vcnt = _VRW[(device, "cnt")] = torch.zeros(16384, dtype=torch.int32, device=device)
            out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
            ssc = float(cfg["sm_scale"]) * LOG2E * float(cfg["qk_scale_factor"])
            vw0 = int(o.get("vrw0", 1024 if (vco and not window and vrn > sms) else 1024)); vun = sms if vw0 != 1024 else 0
            spec = int(o.get("vrspec", int(batch == 1 and page == 1 and width >= length)))
            if vstm: spec = 0
            _mod().vr_launch(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), data["k_cache"].data_ptr(),
                             data["v_cache"].data_ptr(), page_table.data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
                             inv_freq.data_ptr(), out.data_ptr(), w[0].data_ptr(), w[1].data_ptr(), vcnt.data_ptr(), batch, hq, hkv,
                             page, width, qkv.shape[-1], window, int(rope), vrn, vrc, ssc, 64.0 * ssc, spec, vco,
                             torch.cuda.current_stream().cuda_stream, vun, vw0, vstm)
            return out
    max_ctx = page_table.shape[1] * page
    max_keys = min(max_ctx, window + length) if window else max_ctx
    pairs = batch * (hkv // 2)
    ws = int(o.get("ws", length > 1))
    if "ns" in o:
        nsplit = o["ns"]
    elif window and pairs > 2:
        # sliding window (<= 2,056 keys), many requests: the per-CTA chain dominates
        if length > 1:
            nsplit = 8 if pairs <= 16 else 4
        else:
            nsplit = 16 if pairs <= 16 else (8 if pairs <= 48 else 4)
    elif not window and length == 1 and pairs <= 2:
        # full-context decode, one request: one CTA per SM keeps the combine short
        nsplit = max(1, _num_sms(device) // pairs)
    else:
        nsplit = _plan(batch, hkv // 2, max_keys, _num_sms(device), o.get("waves", 1), o.get("mt", 2), length, ws)
    if not window and length > 1 and ws and "ns" not in o and pairs <= 2:
        # ws2 chunks are ceil(n / ns) rounded up to 64 keys: drop the splits that rounding leaves (nearly) empty
        ch = -(-max_keys // nsplit); ch = -(-ch // 64) * 64; nsplit = -(-max_keys // ch)
    if window and length > 1 and ws and "ns" not in o:
        # balanced tile splits: the fewest CTAs with the same largest split (no redundant CTAs from rounding)
        tt = -(-max_keys // 64); per = -(-tt // nsplit); nsplit = -(-tt // per)
    # sliding-window decode, few requests: one 16-CTA cluster per (request, KV-head pair), merged through DSMEM
    cdef = 16 if (window and length == 1 and pairs <= 4 and "ns" not in o) else 0
    if cdef:
        nsplit = 16
    csz = int(o.get("cs", cdef)) if length == 1 else 0
    # sliding-window decode: the straight-line kernel; one cluster per group when few, a ticket merge otherwise
    swd = 0
    # full-layer decode, one request (any context length): the swd-style kernel, 128 splits
    # full-layer decode: the swd-style kernel, one CTA per SM, splits = the largest power of two that fits one wave
    swf = int(o.get("swf", 1 if pairs == 1 else 2)) if (not window and length == 1 and pairs <= _num_sms(device)) else 0
    if swf:
        ns_old = nsplit
        cap = _num_sms(device) * (2 if swf == 2 else 1)
        nsplit = 1
        while nsplit * 2 * pairs <= cap and nsplit < 128:
            nsplit *= 2
        nsplit = int(o.get("swfns", nsplit))
        if swf == 2 and nsplit * pairs < 0.9 * cap and "swf" not in o:
            # a power-of-two split count that leaves SMs idle: the 3-CTA/SM kernel below balances better
            swf = 0
            nsplit = ns_old
        else:
            csz = 0
    if window and length == 1 and window <= 2048 and nsplit in (8, 16) and pairs <= 4096:
        # 16 splits: one 16-CTA cluster per group (DSMEM merge), tile pairs; 8 splits (17..48 groups): the
        # clusters would not all be co-resident, so the ticket merge (the last CTA of a group finishes it)
        swd = int(o.get("swd", 5 if nsplit == 16 else 2))
        csz = 0
    if csz not in (2, 4, 8, 16):  # the DSMEM receive buffer holds 16 rows: the cluster must divide them
        csz = 0
    if csz > 1:
        nsplit = max(1, -(-nsplit // csz)) * csz
    if ws and length > 1 and o.get("w5", 1) and ((window and pairs <= 32) or (not window and pairs <= 2)):
        ws = 2
    if (window and length > 1 and length % 2 == 0 and window <= 2048 and o.get("svd", int(pairs <= SVDP))):
        # sliding verify, few requests: the swd design with two block tokens per m-tile, 16-CTA cluster merge (svd_kernel)
        swd = 18 if o.get("svq", SVQ) else (17 if o.get("svt", SVT) else 16); nsplit = 16; csz = 0
    fv = int(o.get("fv", int(not window and length == 8 and 8 <= batch <= 64 and hq == 8 * hkv)))
    if fv:   # vA fv kernel: grid = resident CTAs (2 per SM) per KV-head pair; flat key partition over the requests
        ws = 3; swf = 0; swd = 0; csz = 0
        if (8, 3) not in _OCC:
            _OCC[(8, 3)] = max(1, _mod().attn_occupancy(8, 3))
        nsplit = max(1, (_OCC[(8, 3)] * _num_sms(device)) // (hkv // 2))
    nparts = nsplit
    cnt = _CNT.get(device)
    if cnt is None:
        # ticket counters, one per (request, KV-head pair) group: zero at entry and exit of every launch (the last
        # arriver of a group resets it); allocated once (this problem has no prepare())
        cnt = _CNT[device] = torch.zeros(4096, dtype=torch.int32, device=device)
    if swf or fv or swd == 2:   # vA amerge (vAb: also swd merge 2): in-kernel merge into a persistent workspace, zero at entry and exit
        wsa = _WSA.get(device)
        if wsa is None or wsa[1].numel() < batch * hkv * m:
            n = max(batch * hkv * m, 1 << 13)
            wsa = _WSA[device] = (torch.zeros(n * 96 * 2, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device))   # zAM SCR: 2 copies x 96 floats per swf row
        o_part, lse_part = wsa
    else:
        o_part = torch.empty((batch, hkv, nparts, m, 64), dtype=torch.float32, device=device)
        lse_part = torch.empty((batch, hkv, nparts, m), dtype=torch.float32, device=device)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
    _mod().attn_launch(qkv.data_ptr(), data["cache_loc"].data_ptr(), inv_freq.data_ptr(), data["k_cache"].data_ptr(),
                       data["v_cache"].data_ptr(), page_table.data_ptr(), data["cache_seqlens"].data_ptr(),
                       data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), o_part.data_ptr(), lse_part.data_ptr(),
                       out.data_ptr(), page_table.stride(0), hq, hkv, page, window, nsplit, length,
                       float(cfg["sm_scale"]) * LOG2E, float(cfg["qk_scale_factor"]), int(rope), batch, ws,
                       torch.cuda.current_stream().cuda_stream, csz, swd, cnt.data_ptr(), swf)
    return out


# ---- held-out guard (heldout audit 10-26): q_len > 8 blocks run as consecutive <= 8-token sub-blocks -------------
# The fast path asserts 1 <= q_len <= 8 (the judged and tested values). A longer block is causal inside, so it equals
# sub-blocks run in order: sub-block j sees the cache with the earlier sub-blocks' new entries already written, and
# cache_seqlens shortened by the tokens that follow it, seq_lens advanced by the tokens before it (fv7b fix).
# q_len <= 8 takes exactly the original path.
_kernel_fn_le8 = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    L = cfg["q_len"]
    if L <= 8:
        return _kernel_fn_le8(data)
    B = cfg["batch"]
    qkv = data["qkv"].view(B, L, -1)
    loc = data["cache_loc"].view(B, L)
    pos = data["positions"].view(B, L)
    outs = []
    for j in range(0, L, 8):
        lc = min(8, L - j)
        sub = dict(data)
        sub["config"] = {**cfg, "q_len": lc}
        sub["qkv"] = qkv[:, j:j + lc].contiguous()
        sub["cache_loc"] = loc[:, j:j + lc].contiguous().reshape(-1)
        sub["positions"] = pos[:, j:j + lc].contiguous().reshape(-1)
        sub["cache_seqlens"] = data["cache_seqlens"] - (L - j - lc)
        sub["seq_lens"] = data["seq_lens"] + j   # fv7b: the vr path reads seq_lens (the sub-block's start position)
        sub["cu_seqlens_q"] = torch.arange(0, B * lc + 1, lc, dtype=torch.int32, device=qkv.device)
        sub["scheduler_metadata"] = None
        outs.append(_kernel_fn_le8(sub))
    return torch.cat(outs, dim=1)


# ---- aD4 ALT: per-case composite (10-30): the embedded Apache-2.0 attention module (notice at the top) on the shapes where it
# measured faster than ours (full-layer decode with many requests: its flat key partition over all requests; 32-request sliding decode)
# ==== BEGIN embedded Apache-2.0 attention module (third-party; see the notice at the top of this file), plain source ====
# Top-level names renamed: HEAD_DIM -> ALT_HEAD_DIM, Q_HEADS_PER_PAIR -> ALT_Q_HEADS_PER_PAIR, SUPPORTED_Q_LENS ->
#  ALT_SUPPORTED_Q_LENS, MAX_BATCH -> ALT_MAX_BATCH, MAX_REQUEST_PAIRS -> ALT_MAX_REQUEST_PAIRS, TILE_KEYS -> ALT_TILE_KEYS,
#  INDEX_LIMIT -> ALT_INDEX_LIMIT, WORKSPACE_MIN_ROWS -> ALT_WORKSPACE_MIN_ROWS, LOG2E -> ALT_LOG2E, COOP_BIT -> ALT_COOP_BIT,
#  PDL_BIT -> ALT_PDL_BIT, PLAN_HEADROOM_NUM -> ALT_PLAN_HEADROOM_NUM, PLAN_HEADROOM_DEN -> ALT_PLAN_HEADROOM_DEN, Config ->
#  _alt_Config, Inputs -> _alt_Inputs, CUDA_SRC -> ALT_CUDA_SRC, CPP_SRC -> ALT_CPP_SRC, _MOD -> _alt_MOD, _INV_FREQ ->
#  _alt_INV_FREQ, _WS -> _alt_WS, _NUM_SMS -> _alt_NUM_SMS, _cached -> _alt_cached, _TUNED -> _alt_TUNED, _build -> _alt_build,
#  _module -> _alt_module, _inv_freq -> _alt_inv_freq, _workspace -> _alt_workspace, _num_sms -> _alt_num_sms, _splits ->
#  _alt_splits, _copies -> _alt_copies, _headroom -> _alt_headroom, _plan -> _alt_plan, _launch -> _alt_launch, _supported ->
#  _alt_supported, _rms -> _alt_rms, _rope -> _alt_rope, _fallback -> _alt_fallback, _fits -> _alt_fits, kernel_fn ->
#  _alt_kernel_fn.
# (Comments inside the section keep the original names; its own '# okc: problem=' header line and imports are dropped.)
"""Gated attention decode for Muse Spark Open: one fused CUDA kernel per call.

Algorithm
---------
For each request, the kernel computes gated attention over the request's cached
keys/values plus the block's own new tokens:

    O = rmsnorm(softmax(Q K^T * sm_scale) V) * sigmoid(gate)

with Q/K first RMS-normalized (Q additionally scaled by qk_scale_factor), RoPE
applied on sliding-window layers, and K/V quantized to FP8 (E4M3) in the
cache. QK^T runs on FP8 tensor-core MMAs (queries rounded to E4M3, as FA3
does) and PV on FP16 MMAs (P in FP16, V exact in FP16) -- except q_len 8 on
sm_90, where PV is an FP8 wgmma (P in E4M3, as SGLang's FA3 FP8 path) -- with
an online softmax, so no full score matrix is ever materialized.

Design
------
* One CTA per (request, pair of KV heads, split-KV split). A "pair" is two KV
  heads, i.e. 16 query heads: the kernel's unit of work.
* Each CTA builds the block's new K/V (normalized, RoPE, FP8) and writes them
  to the cache, then streams its range of the paged FP8 cache through shared
  memory in 64-key tiles (cp.async, multi-stage pipeline).
* Splits are merged with FP32 atomics after rescaling to a fixed reference
  (QK-norm bounds the logits); the last CTA of each (request, KV pair)
  normalizes, applies rmsnorm * sigmoid(gate), writes the output, then zeroes
  the workspace for the next call.
* Launch shapes: per-request split-KV, per-request clusters (DSMEM
  reduction), a flat kernel (one CTA pass over all requests' keys, for full
  layers), and a cooperative finalize (every CTA finalizes a slice) for grids
  known resident. The host picks one in _plan(); the kernel itself is built
  once per launch mode (the MODE template parameter), so each build carries
  only its own epilogue.
* Fixed build: sm_90a only. There are no tuning switches left in the
  CUDA source; the taken path is the only path.
* CUDA-graph capturable: no host syncs in the timed path. The module-level
  caches hold only device properties, derived constants (RoPE frequencies),
  and scratch buffers (the workspace is zeroed by the kernel itself between
  calls), never call inputs or results.

Entry point: kernel_fn(data) -> output tensor. Shapes the CUDA path does not
cover fall back to _fallback(), a plain PyTorch implementation of the same
math.

CUDA layout: Cfg/Params/Smem (launch config, kernel
arguments, shared-memory layout), small device helpers (cp.async, mbarrier,
wgmma, conversions, cluster/DSMEM), the per-segment main loop (segment()),
the finalizes (sum_copies, fin_nc1, flat_finalize), attn_kernel, then the
host launchers (launch, run) at the end.
"""




# ---- shapes the kernel supports (see _supported) ----
ALT_HEAD_DIM = 64            # head_dim of the supported layout
ALT_Q_HEADS_PER_PAIR = 16    # query heads per KV-head pair (the kernel's unit of work)
ALT_SUPPORTED_Q_LENS = (1, 8)
ALT_MAX_BATCH = 512
ALT_MAX_REQUEST_PAIRS = 4096  # batch * (num_kv_heads // 2)

# ---- indexing ----
ALT_TILE_KEYS = 64            # keys per pipeline tile
ALT_INDEX_LIMIT = 1 << 31    # 32-bit indexing bound checked by _fits

# ---- scratch buffers ----
ALT_WORKSPACE_MIN_ROWS = 1 << 15  # _workspace grows to at least this many rows

ALT_LOG2E = 1.4426950408889634  # log2(e), to full double precision

# ---- packed kernel-mode bitfield (the `tma` argument to run) ----
# bit 1: cooperative finalize; bit 16: PDL.
ALT_COOP_BIT = 1   # bit 1: cooperative finalize
ALT_PDL_BIT = 16   # bit 16: programmatic dependent launch

# ---- per-(request, KV pair) launch grid: the per-request grids run slightly
# below the CTA target, leaving headroom for the finalize tail ----
ALT_PLAN_HEADROOM_NUM = 21
ALT_PLAN_HEADROOM_DEN = 22


class _alt_Config(TypedDict):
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


class _alt_Inputs(TypedDict):
    # scheduler_metadata, cache_seqlens and cu_seqlens_q are carried for the
    # harness interface; the CUDA path uses seq_lens / cache_loc / page_table
    # instead, and positions feeds only the fallback.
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
    config: _alt_Config


ALT_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = 2;   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                    // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;     // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               // flat partition: requests per call
constexpr int MAXSEG = 64;              // flat partition: segments per CTA
#define SP_PFT 8                        // static partition: page-index tiles sent toward L2 at entry
#define SP_KVT 2                        // static partition: K / V tiles sent toward L2 once the length lands

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;      // optional per-CTA phase timestamps (globaltimer), null in normal runs
  int cs, ncl;          // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// unbounded wait for a phase (producer / consumer hand-off)
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// 16 zero bytes into shared memory through the same cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// two e4m3 (HIGH 16 bits of x) -> f16x2: ptxas folds the half select into F2FP's operand (.H1), no SHF
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 (low 16 bits of x) -> f16x2 (low byte -> low half)
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
// conformance sensitivity probe only : round the attention output, which SGLang keeps in
// BF16 before rmsnorm * gate, to e4m3 -- the precision check must reject that build
__device__ __forceinline__ float pr8(float x) {
  return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}

// the merge / barrier fences as fence.acq_rel.gpu (MEMBAR.ALL.GPU) instead of __threadfence's
// fence.sc.gpu (MEMBAR.SC.GPU + ERRBAR + CCTL.IVALL): the message-passing pattern needs release / acquire only
__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}


__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}


// ---- per-warp phase profile of the main loops (diagnostic builds only: -DOKC_PROF=1) ----
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP

// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// K-major, 128-byte swizzled shared-memory matrix descriptor (8-row groups 1024 bytes apart)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x64] (+)= A[64x32] (e4m3, registers) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// the same with scale-d = 0 and write-only accumulators: the previous tile's (masked) scores do not feed this
// wgmma, so ptxas sees no non-wgmma definition of its accumulators inside the pipeline (warning C7515, which
// serializes every wgmma of the function)
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// sigmoid for the output gate: 0.5 + 0.5 tanh(x / 2) with the hardware tanh (3 instructions; abs error ~2^-12,
// below the BF16 output's rounding) or exp + fast reciprocal
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // (no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
// in the once-per-launch address math
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}


__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}

// ---- thread-block clusters (sm_90: DSMEM; elsewhere emulated through global memory for testing) ----
__device__ __forceinline__ int cl_rank(const Params& p) {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// float4 at byte offset `off` of peer `rank`'s partial buffer (`local` = this CTA's copy)
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}

template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];   // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];   // producer mode: page-index slots landed (TMA)
  int pgc;            // page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks : the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

// Cluster mode, several clusters per request (Params::ncl > 1): add this CTA's reduced slice into the global
// workspace; the last cluster to arrive sums the copies back into RB/RL and finalizes. Out of line: no scored shape
// uses it, and keeping it out of the one-cluster epilogue keeps that code contiguous (cold instruction fetch).
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < RPC * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      // every cluster of the request arrives (empty ones with zero partials)
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < RPC * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}

// Cluster mode epilogue. Every CTA of the cluster has written its rescaled partial (PB: [L*16][64] o * 2^m,
// PL: [L*16] l * 2^m) into its own shared memory. CTA `rank` sums rows [rank*RPC, (rank+1)*RPC) over the
// cluster through DSMEM, then either finalizes them (one cluster per request) or accumulates them into the
// global workspace, where the last cluster to arrive for this slice finalizes.
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int RPC = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  // S.k and S.v are adjacent: PB [L*16*64] | PL [L*16, padded to 1024] | RB [RPC*64] | RL [RPC]
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;   // emulation: per-CTA scratch floats (PB, then PL at +L*16*64)
  cl_sync(p, 1);
  
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
       // dry pass: same code, no work
    
    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {   // warp-uniform trip count
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
      } else
  {
  // compact: peers in groups of 4 (one loop body, warm after its first pass: this code runs once per launch)
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  
  }
  
  cl_sync(p, 2);   // peers are done reading this CTA's partial

  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {   // warp-uniform trip count (shuffles below)
      const int e = eb + (tid & 31);
      const bool act = e < RPC * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }
    
  }
}

// Gate rows of this CTA's cluster slice -> S.gst (cp.async, in the caller's commit group)
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
  for (int e = threadIdx.x; e < RPC * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  // loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
  // rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}

// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
// common path of every tile
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // (returns false only in the builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
  // epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 2 clusters,
  // 3 cooperative; 0 = decided at run time (flat kernels)
  // MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!skip_init_) {   // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);   // F2: one warpgroup per head takes each tile
        }
        
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = (L == 1);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
          
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);   // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      
      // tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      
      
      PROF_DUMP;
      
        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier
      
      return true;
    }
  }
  if constexpr (ROLE != 1) {

  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
      // prologue's cold copy of the tile-0 issue stays the plain one, s1 measured +1.5% with it)
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {   // past the range: masked out of S; V must be finite (P = 0 times V)
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  // producer mode: wait for stage `st` (tile i) and write the block's own new keys / values into it
  auto ws_patch = [&](int i, int st) {   // the block's own new rows (positions >= seq) into tile i's stage
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {   // (speculative builds only) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {  // warm L2 with the gate rows for whichever CTA finishes last
    tfor<L * 16, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle, as the reference builds it
      float sv, cv;
      // Cody-Waite reduction mod 2 pi with a 3-part constant (6.25 has 5 significant bits: exact products for
      // |k| < 2^19, angles up to ~3e6), then the hardware sin / cos on [-pi, pi]: ~5e-7 absolute, against
      // ~30 cold instructions (and a Payne-Hanek call above |x| ~ 1e5) for the accurate sincosf
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR) {
    // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
    // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
      // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read (scout's census: ~90 instr / warp)
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (scout: quad order 0,2,1,3)
    if constexpr (WS) {   // in place over the raw row (same thread, same 16 bytes)
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();   // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier

  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);   // every lane of the warp (rows of both kinds share warps)
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
      } else {                          // exact for the power-of-two scales)
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();   // new keys written with st.shared, read by the QK wgmma
  }

  
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);      // L==8: warpgroup = KV head
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = hk;          // named barrier of this warpgroup
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  // tiles with no window / causal / range edge skip the per-element mask
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

  if constexpr (L == 1) {
  // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
  // 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    // (scout: chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }

    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   // (scout: unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      if constexpr (ONE) {   // (scout: the only tile: o = 0 and l = 0, alpha would only multiply zeros)
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {   // (timing probe only, wrong results)
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_TILE;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;   // f16 staging, row = j*8 + g
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    // producer mode: in place in S.kvq, row j*16 + hk*8 + g
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {        // dims 32*ks + 16*hf + 4*tig .. +3
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
       // the A tile for the SS QK^T wgmma
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();   // read by the wgmma after the loop's first barrier
    
    
  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = sl2;   // raw score -> log2 units
  // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
     // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = !FLAT;
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  // per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  

  // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  // (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;   // S2: tiles 2jj and 2jj + 1; F2: claimed
    
      if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
        
       
      if (patched || i == 0) csync<WS, NT>();
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
    } else {
      cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
    }
      
    

    const int st = st_c;
    
    float s[32];
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
     
    wgmma_commit();
    if constexpr (!WS) {   // the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
      // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + 0;   // PV reads it asynchronously: double buffer
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = vtb_c;
    
      if (jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    
         // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;   // row 16(2u+g2) + 2vw + vr0
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;   // row 16(2u+g2) + 2vw + 1 - vr0
        }
        }
      }
      if (!LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
     
      if (LSYNC || LSYNCN) {   // (/ N: fence + barrier just before the PV)
    } else wgsync(wgi);   // this head's V16 / V^T ready
                              // V16 ready
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      mbar_arrive(&S.empty[st]);
    }
    

    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi); 
      
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        
      }
    }
       // my turn for the exponentials
    
       // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = PCHK;
      if constexpr (PK2) {
        auto pack2 = [&]() {   // both halves of P from the scores (32 independent chains)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          // an e4m3 byte above 0x78 (P > 256: a score past its row's offset + 8) sets bit 7 when 0x07 is added
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            // rare: offsets up to the tile's row maxima, state rescaled (no PV of this tile issued yet; the previous
            // tile's finished at its end), both halves repacked (P <= 1 afterwards: one pass)
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
        
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
         
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              // rare: a score of this half passed its row's offset + 8: offsets up to the half's row maxima,
              // state rescaled (half 0's PV wgmma finished first), this half repacked
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if ((kk == 1)) {   // (a PV wgmma may still accumulate into o)
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }   // (pack / check loop)
#undef EXQ
           // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          
          wgmma_commit();
        
      }
      
      
      float* od = &o[0][0][0];
      
           // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        
          // (!PVSPLIT)
     
    PROF_TILE;
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    
  }
  PROF_DUMP;
  pdl_launch_dependents();
  
  wgmma_wait<0>();
  
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
     // stream 1's state was merged into stream 0
  if (L == 1) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (outside cluster mode both halves add their own rescaled state to the workspace instead)
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
    // two tile streams (Cfg::S2): stream 0 writes its rows, then stream 1 (same rows) adds its own
#pragma unroll 1
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = true;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {                  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
  if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
      // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) + 0..3)
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        // even lane sends its t+1 pair, odd lane sends its t pair
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine) -- selects,
        // one atomic, no branch
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  // the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!(mode1 || !mode1)) gpu_fence();
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0) {
      atomicAdd(p.ws_cnt + bp, end - start);
      int v;
      SPIN_T0;
      for (int spin = 0;; ++spin) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
        if (v >= n_keys) break;
        SPIN_CHECK;
        
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
    
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      // gate row in flight with the copies (one L2 round trip per row instead of two)
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
     // consumers' shared memory is reused by the next segment
   __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();   // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
     // (thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else   if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = sigm(gt.x), s1 = sigm(gt.y);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
    // flashattention_backend.py, init_forward_metadata: decode / target-verify paths), so with one request its row
    // is exactly seq_len + q_len entries wide. The page table's width is a shape: speculate seq = width - q_len and
    // issue the window's page indices in the same trip as cache_seqlens; the real length is checked (segment) before
    // the indices are used for any K/V address or any softmax work, and a miss re-runs everything with the real one
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & -16;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (an empty split only on the real length)
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {   // still part of its cluster: contributes an empty partial, finalizes its slice
        pdl_wait();     // (the gate rows are qkv)
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;   // (miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  // the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  
  
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;   // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (fpart && p.flat == 2) {   // static per-request partition (host: grid = B * S, full layer, every CTA resident)
    if (threadIdx.x < 32) {
      // chunk j of request b: keys [j * C, (j + 1) * C) of the page table's capacity, C = whole tiles
      const int ns_r = (int)gridDim.x / p.B;
      const int b = (int)blockIdx.x / ns_r, j = (int)blockIdx.x - b * ns_r;
      const int kmax = p.max_pages << p.lp;
      const int C = ((kmax + ns_r - 1) / ns_r + TILE - 1) & -TILE;
      const int k0 = j * C;
      if (k0 < kmax) {   // this chunk's first SP_PFT tiles of page indices toward L2, before the length lands
        const long long e0 = (long long)b * p.max_pages + (k0 >> p.lp);
        const long long e1 = (long long)b * p.max_pages + ((min(kmax, k0 + SP_PFT * TILE) - 1) >> p.lp);
        const long long l0 = e0 >> 5, l1 = e1 >> 5;   // 128-byte lines of int32 page indices
        if (l0 + (int)threadIdx.x <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + threadIdx.x) << 5)));
      }
      const int seq = __ldg(p.seq_lens + b);
      const int k1 = min(k0 + C, seq + L);   // full layer: keys 0 .. seq + L - 1
#if SP_KVT > 0
      {   // the K / V rows of the chunk's first SP_KVT tiles toward L2: page indices read in the same trip as the length
        const int* ptb = p.page_table + (long long)b * p.max_pages;
        int pid[2 * SP_KVT];
#pragma unroll
        for (int t = 0; t < 2 * SP_KVT; ++t) {
          const int pos = k0 + 32 * t + (int)threadIdx.x;
          pid[t] = pos < kmax ? __ldg(ptb + (pos >> p.lp)) : -1;
        }
#pragma unroll
        for (int t = 0; t < 2 * SP_KVT; ++t) {
          const int pos = k0 + 32 * t + (int)threadIdx.x;
          if (pos < k1 && pid[t] >= 0) {   // (keys below the length only: their page indices are valid)
            const long long row = ((long long)pid[t] << p.lp) + (pos & ((1 << p.lp) - 1));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p.k_cache + (row << p.lrb)));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p.v_cache + (row << p.lrb)));
          }
        }
      }
#endif
      if (threadIdx.x == 0) {
        S.cum[p.B] = 0;
        if (k0 < k1) {
          S.seg[0][0] = b;
          S.seg[0][1] = k0;
          S.seg[0][2] = k1;
          S.nseg = 1;
          S.fcs = 0;
          S.fce = 1;
        } else {
          S.nseg = 0;
          S.fcs = 0;
          S.fce = 0;
        }
      }
    }
  } else
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {   // many requests: the generic partition by lane 0 (after the whole prefix sum)
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? 600 : 400;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {   // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? 600 : 400;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {   // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);   // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;   // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  // every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  // (experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {   // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  
  int vc = c;
  
  
  if (!fpart) {   // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;   // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {   // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  
  
  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();   // (warp 0 wrote the list before the barrier above)
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      
    }
       // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative)
  static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  const bool cl = cs > 1;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (; the kernel verifies and falls back)
  if (!p.flat && !cl && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat && !cl) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;   // (one cluster CTA per SM)
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cl) {
      attr[na].id = cudaLaunchAttributeClusterDimension;
      attr[na].val.clusterDim.x = cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
      ++na;
    }
    if (pdl) {
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// [rows, row_bytes] byte view of a cache, boxes of one 128-byte row (one KV pair), 128-byte swizzle

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((tma >> 1) & 1);
  const bool pdl = ((tma >> 16) & 1);   // programmatic dependent launch (off by default)
  if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
  else launch<8>(p, grid, stream, (int)cs, pdl);
}
"""


ALT_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""


_alt_MOD = None
_alt_INV_FREQ = {}
_alt_WS = {}
_alt_NUM_SMS = {}


def _alt_cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


# Per-shape launch overrides measured on the judge's H200:
# (batch, q_len, sliding, kv pairs) -> plan fields.
_alt_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}



def _alt_build(tag="", flags=()):
    # Fixed build: sm_90a only.
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=f"okc_attn_v298sp8b32k2{tag}_90a",
        cpp_sources=ALT_CPP_SRC,
        cuda_sources=ALT_CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", "-Xcompiler", "-fvisibility=hidden", *flags], extra_cflags=["-fvisibility=hidden"],   # aD4: embedded copy, symbols kept local
        verbose=False,
    )


def _alt_module():
    global _alt_MOD
    if _alt_MOD is None:
        _alt_MOD = _alt_build()
    return _alt_MOD


def _alt_inv_freq(theta, device, n_pairs=ALT_HEAD_DIM // 2):
    """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair."""

    def make():
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
        else:
            t = torch.zeros(n_pairs, device=device)
        return t.float().contiguous()

    return _alt_cached(_alt_INV_FREQ, (float(theta), str(device), n_pairs), make)


def _alt_workspace(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them)."""
    key = str(device)
    ws = _alt_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * ALT_HEAD_DIM:
        n = max(n_rows, ALT_WORKSPACE_MIN_ROWS)
        ws = (torch.zeros(n * ALT_HEAD_DIM, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        _alt_WS[key] = ws
    return ws


def _alt_num_sms(device):
    return _alt_cached(_alt_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)


def _alt_splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def _alt_copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def _alt_headroom(target):
    """The per-request grids run slightly below the CTA target."""
    return (target * ALT_PLAN_HEADROOM_NUM) // ALT_PLAN_HEADROOM_DEN


def _alt_plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = _alt_num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= ALT_MAX_BATCH:
        if True and L == 1 and pairs == 1 and 16 <= B <= target // 2 and B < 32:
            # Full layer, many requests: S equal chunks of the page table's capacity per request (from shapes only),
            # so every CTA issues its page-index loads at entry, without waiting for the other requests' lengths.
            sp = target // B
            return dict(n_splits=B * sp, flat=2, cs=0, ncl=1, nc=1)
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + ALT_TILE_KEYS - 1) // ALT_TILE_KEYS)
    reqs = B * pairs
    if not window:
        # One long request: plain split-KV over 2 CTAs per SM (clusters slower here).
        if L == 8:
            n = _alt_splits(tiles, _alt_headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_alt_copies(n, 8))
        n = _alt_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_alt_copies(n, 4), coop=0)
    if L == 1 and reqs < 24:
        # Few requests, sliding: plain split-KV with one tile per CTA and a single workspace copy.
        n = _alt_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        # q_len 8, few requests: plain split-KV with one tile per CTA and the cooperative finalize
        # (every CTA normalizes a slice of the rows) beats clusters.
        n = _alt_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        # q_len 8, many requests: plain split-KV with about one CTA per SM, plus the cooperative finalize.
        n = _alt_splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        # Many requests: clusters no longer fit one CTA per SM, so plain split-KV spreads evenly.
        n = _alt_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    # Sliding window: one cluster per (request, KV pair); keep the grid small enough that all
    # clusters are resident at once.
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16   # one CTA per SM: clusters of 8 fit 15 per 132 SMs, so stay below
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = _alt_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_alt_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_alt_copies(ncl, 4))


def _alt_launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _alt_plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = _alt_TUNED.get((B, L, bool(window), pairs))
    if tuned and not override:
        override = tuned
    if override:
        plan = dict(plan, **override)
        if "cs" in override and override["cs"] > 1:
            plan["flat"] = 0
            if "ncl" not in override:
                plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
            plan["n_splits"] = plan["cs"] * plan["ncl"]
            if "nc" not in override:
                plan["nc"] = _alt_copies(plan["ncl"], 4)
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else _alt_copies(plan["n_splits"], 4)
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    # Cooperative finalize (all CTAs resident): only for the long single-request grids, whose last-CTA
    # finalize reads and zeroes tens of KB from one SM; the short sliding grids finalize faster in one CTA.
    if flat:   # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(L == 8 and
                                        n_splits * pairs <= 2 * _alt_num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * _alt_num_sms(device))))
    use_pdl = bool(pdl)
    # tma packs the kernel-mode bitfield: bit 1 = cooperative finalize, bit 16 = PDL.
    tma = int(plan.get("tma", 0)) | (coop << ALT_COOP_BIT) | (int(use_pdl) << ALT_PDL_BIT)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _alt_workspace(B * pairs * nc * L * ALT_Q_HEADS_PER_PAIR, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * ALT_LOG2E
    (_mod or _alt_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _alt_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, tma)
    return out


def _alt_supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == ALT_HEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in ALT_SUPPORTED_Q_LENS and cfg["batch"] <= ALT_MAX_BATCH and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= ALT_MAX_REQUEST_PAIRS)


def _alt_rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _alt_rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = _alt_inv_freq(theta, x.device, d // 2)
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _alt_fallback(data):
    """Plain PyTorch path for shapes the CUDA kernel does not cover (other q_len / head layouts)."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _alt_rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _alt_rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _alt_rope(q, pos, cfg["rope_theta"]), _alt_rope(k, pos, cfg["rope_theta"])
    q = q.to(torch.bfloat16)
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    # The new K/V land in the cache, exactly as the CUDA path writes them.
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = _alt_rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _alt_fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < ALT_INDEX_LIMIT and data["page_table"].numel() < ALT_INDEX_LIMIT
            and out_elems < ALT_INDEX_LIMIT)


def _alt_kernel_fn(data: _alt_Inputs) -> torch.Tensor:
    if not _alt_supported(data["config"]) or not _alt_fits(data):
        return _alt_fallback(data)
    return _alt_launch(data)
# ==== END embedded Apache-2.0 attention module ====


_ALT_ROUTES = {(16, 'full', 1), (32, 'full', 1), (32, 'sliding', 1)}
_alt_prev_le8 = _kernel_fn_le8


def _alt_le8(data):
    cfg = data["config"]
    if (cfg["batch"], "sliding" if cfg.get("window") else "full", cfg["q_len"]) in _ALT_ROUTES and not (
            cfg.get("window") and cfg["q_len"] == 1 and cfg["page_size"] == 1):   # one-token sliding page 1: the main path
        return _alt_kernel_fn(data)
    return _alt_prev_le8(data)


_kernel_fn_le8 = _alt_le8
_alt_prev_mod = _mod
_ALT_BUILT = []


def _mod():   # also builds the embedded module's extension (CPU prebuild / first call)
    if not _ALT_BUILT:
        _alt_module(); _ALT_BUILT.append(1)
    return _alt_prev_mod()
