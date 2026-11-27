# okc: problem=muse_attention_decode
# Portions adapted from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0, (c) keell0renz; it contains vjeux/okc-2026 and Madhavan113/ParadigmKernelChallenge code, Apache-2.0); modified (embedded as the batch-1 full-attention path).
"""Gated attention decode for Muse Spark Open on H200 (sm_90a): one decode step (q_len 1) or an 8-token verify block
(q_len 8) of grouped-query attention (8 q-heads per KV head, head_dim 64) over a paged FP8 E4M3 cache.

Per token: q, k, v, gate = split(qkv); q = rmsnorm(q) * qk_scale_factor, k = rmsnorm(k), RoPE on sliding layers;
the new K / V rows go to the cache as FP8; out = rmsnorm(softmax(q K^T * sm_scale) V) * sigmoid(gate), over the last
`window` tokens (sliding) or the whole context (full), causal inside a verify block.

Design (every kernel fuses QK-norm, RoPE, the cache write, attention and the gated norm into one launch, plus at most
one combine kernel):
- The unit of work is a KV-head pair (16 q-heads: one 128-byte cache row per token). Split-KV partials are fp32.
- Queries are rounded to E4M3 as SGLang's FA3 does; QK on tensor cores (mma.sync f16 from exact FP8 conversions, or
  FP8 wgmma); P in f16 (decode) or E4M3 with FA3's 2^8 offset (verify).
- K / V gathers by cp.async / TMA into multi-stage smem rings, page-table entries prefetched ahead of them.
- Sliding layers: one thread-block cluster per request; partials merged through DSMEM (st.async + mbarrier).
- Full layers: dynamic chunk claiming or a flattened split balanced over all requests' tokens, merged by a PDL
  combine kernel or by fp32 atomics / a cooperative finalize; workspaces re-arm themselves (CUDA-graph replay safe).
- Dispatch is static (config and tensor shapes only).

Dispatch (kernel_fn; the scored shapes are batch 1 / 16 / 32, page 1, tp8 heads = one KV-head pair):

  layer    q_len  batch            path
  full     1, 8   1, 16, 32        keell0renz engine (_kl_*): split-KV over 252 CTAs (batch 1, q_len 1) or below
                                   2 CTAs / SM (batch 1, q_len 8); a flat kernel over all keys (batch 16 / 32)
  sliding  1      32               keell0renz engine: plain split-KV
  sliding  1      1 (tp8)          b1 slide1_kernel: 2 clusters (KV head) x 16 CTAs
  sliding  1      other            dec_cluster_kernel: one cluster of k <= 8 CTAs per request (4-8 warps per CTA)
  full     1      other            B x HP <= 32: dec_dyn_kernel (dynamic chunk claiming) + dec_combine_*;
                                   else attn_kernel<1> (flattened split)
  sliding  8      1 (tp8)          b1 slide_kernel: 4 clusters (KV head x token half) x 16 CTAs
  sliding  8      >= 2             s6 vkernel: one cluster of <= 8 CTAs per request
  full     8      other            w vkernel: per-request clusters (short contexts) or a flattened split; long
                                   per-CTA ranges at batch >= 2: the D3 extension (w8 vkernel<2>)
  any page size that is not a power of two: SGLang's own FA3 path; batches > 256 run as chunks of 256 requests.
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


# ======== decode (q_len 1): sliding-layer clusters, full-layer dynamic claiming, flattened split ========
CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>
namespace dec {

#define NW 8
#define NTHR (NW * 32)
#define MAXB 256
#define RMS_EPS 1e-5f

template <int L> struct KC;
template <> struct KC<1> { static constexpr int TOK = 32, S = 3; };   // per-warp ring of 32-token tiles
template <> struct KC<8> { static constexpr int TOK = 64, S = 6; };   // CTA ring of 64-token tiles

// Field order = constant-bank layout (kernel params start at c[0x0][0x210]; 64 B constant-cache lines; a uniform
// param read from a line not yet cached stalls the warp for a full miss): line [0x210, 0x240) holds every operand of
// the prologue up to the page-table issue, the next line the pointers of the other early loads. The unused_* fields
// keep that layout.
struct Params {
  const int* seq_lens;
  const __nv_bfloat16* qkv;
  int qkv_stride, rope, Hq, Hkv, window, page_shift, pt_stride;
  int kt;         // cluster kernel: CTAs per (request, head pair) | (2 MB K / V pages to TLB-warm, 0) << 16 | (B == 1) << 24
  const int64_t* cache_loc;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  const int* page_table;
  uint8_t* k_cache; uint8_t* v_cache;
  float qk_log2;  // sm_scale * qk_scale_factor * log2(e)
  int pdl;        // early PDL trigger (0 here: standalone launches)
  __nv_bfloat16* out;
  float* part_o; float2* part_ml; int* cnt;
  int B, HP, G, R;
  int vt;         // virtual tokens charged per request (flattened split: the cost of a request boundary)
  int pdl_wait;   // 0 here (1 = launched as a PDL secondary)
  int unused_0;
  int dyn;        // dynamic chunk claiming: the combine kernel resets the claim counters p.cnt[HP][B]
  int row_bytes;
  int unused_1, unused_2;
  void* unused_3;
  size_t unused_4;
  int cmbtrig;    // combine kernels' late trigger (0 here)
  int unused_5;
};
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
// qkv (written by the previous kernel, possibly a running PDL primary): never ld.global.nc. attn_kernel (fallback)
// uses ld.global.cg; the PDL-secondary cluster-kernel instances use ld.global.ca after griddepcontrol.wait (the
// L1-bypassing .cg path queues behind the in-flight cp.async.cg gathers)
__device__ __forceinline__ __nv_bfloat162 ldcg_bf2(const __nv_bfloat16* a) {
  const unsigned v = __ldcg(reinterpret_cast<const unsigned*>(a));
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                      uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
#define SENT 0xFFFFFFFFu
__device__ __forceinline__ bool is_sent(float x) { return __float_as_uint(x) == SENT; }
__device__ __forceinline__ float canon(float x) { return x != x ? __int_as_float(0x7FC00000) : x; }  // never SENT
__device__ __forceinline__ void st_rlx4(float* a, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "l"(a), "f"(canon(v.x)), "f"(canon(v.y)),
               "f"(canon(v.z)), "f"(canon(v.w)) : "memory");
}
__device__ __forceinline__ void st_rlx2(void* a, float x, float y) {
  asm volatile("st.relaxed.gpu.global.v2.f32 [%0], {%1,%2};\n" :: "l"(a), "f"(canon(x)), "f"(canon(y)) : "memory");
}
__device__ __forceinline__ void st_sent2(void* a) {
  asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1,%1};\n" :: "l"(a), "r"(SENT) : "memory");
}
__device__ __forceinline__ float2 ld_rlx2(const void* a) {
  float2 v;
  asm volatile("ld.relaxed.gpu.global.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}
// cos / sin of fl(pos * inv_freq) (fp32 product, as the reference), reduced mod 2 pi in double.
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}

struct Smem {
  int pref[MAXB + 1];
  int lo[MAXB];
  int seq[MAXB];
  int segb[MAXB];
  __align__(16) float2 cs[8 * 32];
  __align__(16) uint8_t newk[8 * 128];
  __align__(16) uint8_t newv[8 * 128];
  __align__(16) int ptr[NW * 2 * 3 * 32];   // page-table rings: decode [warp][2S][32], verify [2S][64]
};
#define SMEM_HDR ((int)((sizeof(Smem) + 127) & ~127))

// Query fragment (f16x2): o[2i] = dims 16i+4q+{0,1}, o[2i+1] = dims 16i+4q+{2,3} of q-head qh of token row trow
// (block token j): RMS-normalized, RoPE'd, rounded to E4M3 (exact in f16).
__device__ __noinline__ void q_frag(const Params& p, int trow, int qh, int j, const Smem& sm, int q, uint32_t* o) {
  const __nv_bfloat16* src = p.qkv + (size_t)trow * p.qkv_stride + qh * 64 + 4 * q;
  float x[16];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint2 u = __ldcg(reinterpret_cast<const uint2*>(src + 16 * i));
    __nv_bfloat162 a = *reinterpret_cast<__nv_bfloat162*>(&u.x), c = *reinterpret_cast<__nv_bfloat162*>(&u.y);
    x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c); x[4 * i + 3] = __high2float(c);
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 16; ++k) x[k] *= r;
  if (p.rope) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      #pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const float2 c = sm.cs[j * 32 + 8 * i + 2 * q + pp];
        const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
        x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
        x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), o[2 * i], o[2 * i + 1]);
}

// New tokens j in [j0, j1) of request b: normalized (+RoPE) FP8 keys and FP8 values, written to the cache and to
// sm.newk / sm.newv (row j: the head pair's 128 B). One warp per (j, hk); lane = dims 2*lane, 2*lane+1.
__device__ void new_rows(const Params& p, int L, int hp, int b, int j0, int j1, Smem& sm, int warp, int lane,
                         float ks, float vs) {
  for (int t = warp; t < (j1 - j0) * 2; t += NW) {
    const int j = j0 + t / 2, hk = t & 1, kvh = 2 * hp + hk;
    const int trow = b * L + j;
    const __nv_bfloat16* base = p.qkv + (size_t)trow * p.qkv_stride;
    const __nv_bfloat162 kk = ldcg_bf2(base + (p.Hq + kvh) * 64 + 2 * lane);
    const __nv_bfloat162 vv = ldcg_bf2(base + (p.Hq + p.Hkv + kvh) * 64 + 2 * lane);
    float k0 = __low2float(kk), k1 = __high2float(kk);
    const float ss = warp_sum(k0 * k0 + k1 * k1);
    const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    k0 *= r; k1 *= r;
    if (p.rope) {
      const float2 c = sm.cs[j * 32 + lane];
      const float y0 = k0 * c.x - k1 * c.y, y1 = k0 * c.y + k1 * c.x;
      k0 = y0; k1 = y1;
    }
    const float rks = 1.f / ks, rvs = 1.f / vs;
    const uint16_t kb = f2_fp8(k0 * rks, k1 * rks);
    const uint16_t vb = f2_fp8(__low2float(vv) * rvs, __high2float(vv) * rvs);
    const int64_t row = p.cache_loc[trow];
    *reinterpret_cast<uint16_t*>(p.k_cache + row * p.row_bytes + kvh * 64 + 2 * lane) = kb;
    *reinterpret_cast<uint16_t*>(p.v_cache + row * p.row_bytes + kvh * 64 + 2 * lane) = vb;
    *reinterpret_cast<uint16_t*>(sm.newk + j * 128 + hk * 64 + 2 * lane) = kb;
    *reinterpret_cast<uint16_t*>(sm.newv + j * 128 + hk * 64 + 2 * lane) = vb;
  }
}

// One 16 B chunk of token row tau (swizzled) for K and V: cp.async from the cache (zero-fill past the segment), or,
// for the block's new tokens, from smem.
__device__ __forceinline__ void stage_chunk(const Params& p, int hp, uint32_t kst, uint32_t vst, int tau, int ch,
                                            int row, int pos, int pos_e, int seq, const Smem& sm) {
  const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
  if (pos >= seq && pos < pos_e) {
    const int j = pos - seq;
    const uint4 kv = *reinterpret_cast<const uint4*>(sm.newk + j * 128 + ch * 16);
    const uint4 vv = *reinterpret_cast<const uint4*>(sm.newv + j * 128 + ch * 16);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kst + off), "r"(kv.x), "r"(kv.y), "r"(kv.z), "r"(kv.w) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vst + off), "r"(vv.x), "r"(vv.y), "r"(vv.z), "r"(vv.w) : "memory");
  } else {
    const int nb = pos < pos_e ? 16 : 0;
    const size_t go = (size_t)row * p.row_bytes + hp * 128 + ch * 16;
    cp_async16(kst + off, p.k_cache + go, nb);
    cp_async16(vst + off, p.v_cache + go, nb);
  }
}

// Online-softmax update for 2 rows (g, g+8) given raw scores s[NT8][4]; s becomes P (scaled by 2^8).
template <int NT8>
__device__ __forceinline__ void softmax_rows(float (&s)[NT8][4], float qk_log2, float (&m)[2], float (&l)[2],
                                             float (&o)[8][4]) {
  float mx0 = -INFINITY, mx1 = -INFINITY;
  #pragma unroll
  for (int n = 0; n < NT8; ++n) {
    mx0 = fmaxf(mx0, fmaxf(s[n][0], s[n][1]));
    mx1 = fmaxf(mx1, fmaxf(s[n][2], s[n][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  if (__any_sync(0xffffffffu, (mn0 > m[0]) | (mn1 > m[1]))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
    l[0] *= a0; l[1] *= a1;
    m[0] = mn0; m[1] = mn1;
  }
  const float b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  const float b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
  #pragma unroll
  for (int n = 0; n < NT8; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
    l[0] += s[n][0] + s[n][1];
    l[1] += s[n][2] + s[n][3];
  }
}

// P (NKS k16 steps of 16 tokens from smem row tau0, A regs ap[ks]) times V (head chunks hc..hc+3) into o.
// V B-fragment: ldmatrix.trans of FP8 rows gives [V[t][2g], V[t][2g+1], V[t+1][2g], V[t+1][2g+1]] at t = 2q;
// cvt -> f16 pairs, 16-bit permutes -> (V[t][d], V[t+1][d]) for d = 2g (even n-tile) and 2g+1 (odd n-tile).
template <int NKS>
__device__ __forceinline__ void pv16(const uint32_t (&ap)[NKS][4], uint32_t vst, int tau0, int hc, int lane,
                                     float (&o)[8][4]) {
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    if constexpr (NKS == 1) {   // one k16 step (16-token tile): two 8x8 matrices
      const int tau = tau0 + (lane & 15);
      uint32_t x0, x1;
      ldsm_x2_t(vst + tau * 128 + (((hc + c) ^ (tau & 7)) << 4), x0, x1);
      uint32_t l0, h0, l1, h1;
      e4m3x4_f16(x0, l0, h0); e4m3x4_f16(x1, l1, h1);
      mma16(o[2 * c], ap[0][0], ap[0][1], ap[0][2], ap[0][3], prmt(l0, h0, 0x5410), prmt(l1, h1, 0x5410));
      mma16(o[2 * c + 1], ap[0][0], ap[0][1], ap[0][2], ap[0][3], prmt(l0, h0, 0x7632), prmt(l1, h1, 0x7632));
      continue;
    }
    #pragma unroll
    for (int kp = 0; kp < NKS; kp += 2) {
      const int tau = tau0 + 16 * kp + lane;
      uint32_t x0, x1, x2, x3;
      ldsm_x4_t(vst + tau * 128 + (((hc + c) ^ (tau & 7)) << 4), x0, x1, x2, x3);
      uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
      e4m3x4_f16(x0, l0, h0); e4m3x4_f16(x1, l1, h1); e4m3x4_f16(x2, l2, h2); e4m3x4_f16(x3, l3, h3);
      mma16(o[2 * c], ap[kp][0], ap[kp][1], ap[kp][2], ap[kp][3], prmt(l0, h0, 0x5410), prmt(l1, h1, 0x5410));
      mma16(o[2 * c + 1], ap[kp][0], ap[kp][1], ap[kp][2], ap[kp][3], prmt(l0, h0, 0x7632), prmt(l1, h1, 0x7632));
      if (kp + 1 < NKS) {
        mma16(o[2 * c], ap[kp + 1][0], ap[kp + 1][1], ap[kp + 1][2], ap[kp + 1][3], prmt(l2, h2, 0x5410), prmt(l3, h3, 0x5410));
        mma16(o[2 * c + 1], ap[kp + 1][0], ap[kp + 1][1], ap[kp + 1][2], ap[kp + 1][3], prmt(l2, h2, 0x7632), prmt(l3, h3, 0x7632));
      }
    }
  }
}

// Finish one output row (request b, row r = j*16 + local q-head) from merged sums (lane: dims 2l, 2l+1).
__device__ __noinline__ void finish_row(const Params& p, int L, int hp, int b, int r, float a0, float a1, float den,
                                        int lane, float vs) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  const size_t trow = (size_t)b * L + j;
  const __nv_bfloat162 gt = ldcg_bf2(p.qkv + trow * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + 2 * lane);
  const float inv = vs / den;
  a0 *= inv; a1 *= inv;
  const float ss = warp_sum(a0 * a0 + a1 * a1);
  const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float g0 = 1.f / (1.f + __expf(-__low2float(gt))), g1 = 1.f / (1.f + __expf(-__high2float(gt)));
  *reinterpret_cast<__nv_bfloat162*>(p.out + trow * (p.Hq * 64) + qh * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rn * g0, a1 * rn * g1);
}

template <int L>
__global__ void __launch_bounds__(NTHR, 1) attn_kernel(const Params p) {
  if (p.pdl) pdl_trigger();
  if (p.pdl_wait) pdl_wait();
  constexpr int TOK = KC<L>::TOK, S = KC<L>::S;
  extern __shared__ __align__(1024) uint8_t dsm[];
  Smem& sm = *reinterpret_cast<Smem*>(dsm);
  uint8_t* stages = dsm + SMEM_HDR;
  float* scratch = reinterpret_cast<float*>(stages);  // merge / combine scratch aliases the stages
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int B = p.B, G = p.G, R = p.R;
  const int sh = p.page_shift;
  const uint32_t st0 = smem_u32(stages);
  // independent loads first: they overlap the seq_lens round trip
  const float my_invf = p.rope ? p.inv_freq[lane] : 0.f;
  const float ks = *p.k_scale, vs = *p.v_scale;

  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
        n = seq + L - lo + p.vt;
        sm.lo[b] = lo; sm.seq[b] = seq;
      }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) sm.pref[b + 1] = run + x;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) sm.pref[0] = 0;
  }
  __syncthreads();
  const int N = sm.pref[B];
  const bool dense = N >= G;
  const int t0 = (int)((long long)c * N / G), t1 = (int)((long long)(c + 1) * N / G);
  const float qk_log2 = p.qk_log2 * ks;
  int nseg_cta = 0;
  if (t0 < t1) {
    int b = 0;
    while (sm.pref[b + 1] <= t0) ++b;
    for (; b < B && sm.pref[b] < t1; ++b) {
      const int xs = sm.pref[b] + p.vt;  // first real token of request b
      if (max(t0, xs) >= min(t1, sm.pref[b + 1])) continue;
      const int seq = sm.seq[b], lo = sm.lo[b];
      const int pos_s = max(t0, xs) - xs + lo;
      const int pos_e = min(t1, sm.pref[b + 1]) - xs + lo;
      const int segid = c + b;
      if (tid == 0) sm.segb[nseg_cta] = b;
      ++nseg_cta;
      const int n = pos_e - pos_s;
      const int* ptb = p.page_table + (size_t)b * p.pt_stride;
      float* po = p.part_o + ((size_t)hp * (G + B) + segid) * R * 64;
      float2* pml = p.part_ml + ((size_t)hp * (G + B) + segid) * R;
      // this CTA's combine rows for request b: prefetch their gate rows into L2
      {
        const int x0 = sm.pref[b] + p.vt;
        int nseg, k;
        if (dense) {
          const int clo = (int)(((long long)(x0 + 1) * G - 1) / N);
          const int chi = (int)(((long long)sm.pref[b + 1] * G - 1) / N);
          nseg = chi - clo + 1; k = c - clo;
        } else { nseg = sm.pref[b + 1] - x0; k = t0 - x0; }
        for (int r = k + tid * nseg; r < R; r += NTHR * nseg) {
          const int j = r >> 4, qh = 16 * hp + (r & 15);
          const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64;
          asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gp));
        }
      }
      const int j0 = max(pos_s, seq) - seq, j1 = min(pos_e, seq + L) - seq;
      float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[8][4];
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      if constexpr (L == 1) {
        // ---------------- decode: each warp owns a sub-range and a private ring ----------------
        const int ws = pos_s + (int)((long long)warp * n / NW), we = pos_s + (int)((long long)(warp + 1) * n / NW);
        const int ntile = (we - ws + TOK - 1) / TOK;
        const uint32_t wst = st0 + warp * (S * 8192);
        int* ring = sm.ptr + warp * (2 * S) * 32;
        auto issue_pt = [&](int z) {
          const int pos = ws + z * TOK + lane;
          const bool ok = pos < we && pos < seq;
          cp_async4(smem_u32(ring + (z % (2 * S)) * 32 + lane), ok ? (const void*)(ptb + (pos >> sh)) : (const void*)ptb,
                    ok ? 4 : 0);
        };
        auto issue_kv = [&](int x) {
          const int tp = ws + x * TOK;
          const uint32_t kst = wst + (x % S) * 8192, vst = kst + 4096;
          const int* rr = ring + (x % (2 * S)) * 32;
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
            int row = rr[tau];
            if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
            stage_chunk(p, hp, kst, vst, tau, lane & 7, row, pos, we, seq, sm);
          }
        };
        #pragma unroll
        for (int z = 0; z < 2 * S - 1; ++z) issue_pt(z);
        cp_commit();
        // cos/sin of the block's position and the new token's rows (barriers: whole CTA)
        if (p.rope && tid < 32) sm.cs[tid] = rope_cs(seq, my_invf);
        __syncthreads();
        if (j1 > j0) {
          new_rows(p, L, hp, b, j0, j1, sm, warp, lane, ks, vs);
          __syncthreads();
        }
        cp_wait<0>();
        __syncwarp();
        for (int x = 0; x < S - 1; ++x) { if (x < ntile) issue_kv(x); cp_commit(); }
        uint32_t qh0[8], qh1[8];
        q_frag(p, b, 16 * hp + g, 0, sm, q, qh0);
        q_frag(p, b, 16 * hp + 8 + g, 0, sm, q, qh1);
        for (int it = 0; it < ntile; ++it) {
          __syncwarp();
          if (it + S - 1 < ntile) issue_kv(it + S - 1);
          issue_pt(it + 2 * S - 1);
          cp_commit();
          cp_wait<S - 1>();
          __syncwarp();
          const uint32_t kst = wst + (it % S) * 8192, vst = kst + 4096;
          const int nvalid = min(TOK, (we - ws) - it * TOK);
          float s[4][4];
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const int row = 8 * nt + (lane & 7);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = 4 * h + (lane >> 3);
              uint32_t x[4];
              ldsm_x4(kst + row * 128 + ((ch ^ (row & 7)) << 4), x[0], x[1], x[2], x[3]);
              #pragma unroll
              for (int i = 0; i < 4; ++i) {  // chunk 4h+i: one k16 step (block-diagonal Q)
                uint32_t b0, b1;
                e4m3x4_f16(x[i], b0, b1);
                if (h == 0) mma16(s[nt], qh0[2 * i], 0u, qh0[2 * i + 1], 0u, b0, b1);
                else mma16(s[nt], 0u, qh1[2 * i], 0u, qh1[2 * i + 1], b0, b1);
              }
            }
          }
          if (nvalid < TOK) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              #pragma unroll
              for (int e = 0; e < 2; ++e) {
                if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
              }
            }
          }
          softmax_rows<4>(s, qk_log2, m, l, o);
          {
            // stacked K: head-0 k-steps use rows g (A rows g+8 zero), head-1 k-steps rows g+8
            const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                        {pack_h2(s[2][0], s[2][1]), 0u, pack_h2(s[3][0], s[3][1]), 0u}};
            const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                        {0u, pack_h2(s[2][2], s[2][3]), 0u, pack_h2(s[3][2], s[3][3])}};
            pv16<2>(ap0, vst, 0, 0, lane, o);
            pv16<2>(ap1, vst, 0, 4, lane, o);
          }
        }
        cp_wait<0>();
        // merge the warps' states into this segment's partial (scratch aliases the stages)
        l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
        l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
        __syncthreads();
        float* wm = scratch;
        float* wl = wm + NW * 16;
        float* wo = wl + NW * 16;
        if (q == 0) { wm[warp * 16 + g] = m[0]; wm[warp * 16 + 8 + g] = m[1]; wl[warp * 16 + g] = l[0]; wl[warp * 16 + 8 + g] = l[1]; }
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const int d = 16 * cc + 4 * q;
          *reinterpret_cast<float4*>(wo + (warp * 16 + g) * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
          *reinterpret_cast<float4*>(wo + (warp * 16 + 8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
        }
        __syncthreads();
        {
          const int row = tid >> 4, d = (tid & 15) * 4;
          float M = -INFINITY;
          #pragma unroll
          for (int w = 0; w < NW; ++w) M = fmaxf(M, wm[w * 16 + row]);
          float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
          float lsum = 0.f;
          #pragma unroll
          for (int w = 0; w < NW; ++w) {
            const float mw = wm[w * 16 + row];
            const float sc = (mw == -INFINITY) ? 0.f : ex2(mw - M);
            const float4 v = *reinterpret_cast<const float4*>(wo + (w * 16 + row) * 64 + d);
            acc.x += sc * v.x; acc.y += sc * v.y; acc.z += sc * v.z; acc.w += sc * v.w;
            lsum += sc * wl[w * 16 + row];
          }
          st_rlx4(po + row * 64 + d, acc);
          if ((tid & 15) == 0) st_rlx2(pml + row, M, lsum);
        }
      } else {
        // ---------------- verify: CTA ring of 64-token tiles, warps split the rows ----------------
        const int ntile = (n + TOK - 1) / TOK;
        const int ptau = tid >> 2, pcg = tid & 3;
        int* ring = sm.ptr;  // [2S][64]
        auto issue_pt = [&](int z) {
          if (tid < 64) {
            const int pos = pos_s + z * TOK + tid;
            const bool ok = pos < pos_e && pos < seq;
            cp_async4(smem_u32(ring + (z % (2 * S)) * 64 + tid), ok ? (const void*)(ptb + (pos >> sh)) : (const void*)ptb,
                      ok ? 4 : 0);
          }
        };
        auto issue_kv = [&](int x) {
          const int pos = pos_s + x * TOK + ptau;
          int row = ring[(x % (2 * S)) * 64 + ptau];
          if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
          const uint32_t kst = st0 + (x % S) * 16384, vst = kst + 8192;
          stage_chunk(p, hp, kst, vst, ptau, 2 * pcg, row, pos, pos_e, seq, sm);
          stage_chunk(p, hp, kst, vst, ptau, 2 * pcg + 1, row, pos, pos_e, seq, sm);
        };
        #pragma unroll
        for (int z = 0; z < 2 * S - 1; ++z) issue_pt(z);
        cp_commit();
        if (p.rope) sm.cs[tid] = rope_cs(seq + (tid >> 5), my_invf);
        __syncthreads();
        if (j1 > j0) {
          new_rows(p, L, hp, b, j0, j1, sm, warp, lane, ks, vs);
          __syncthreads();
        }
        cp_wait<0>();
        __syncthreads();
        for (int x = 0; x < S - 1; ++x) { if (x < ntile) issue_kv(x); cp_commit(); }
        const int hk = warp >> 2, mt = warp & 3;
        const int qh = 16 * hp + 8 * hk + g;
        uint32_t f0[8], f1[8];  // rows g (token 2mt) and g+8 (token 2mt+1)
        q_frag(p, b * L + 2 * mt, qh, 2 * mt, sm, q, f0);
        q_frag(p, b * L + 2 * mt + 1, qh, 2 * mt + 1, sm, q, f1);
        const int qp0 = seq + 2 * mt, qp1 = qp0 + 1;
        for (int it = 0; it < ntile; ++it) {
          cp_wait<S - 2>();
          __syncthreads();
          if (it + S - 1 < ntile) issue_kv(it + S - 1);
          issue_pt(it + 2 * S - 1);
          cp_commit();
          const uint32_t kst = st0 + (it % S) * 16384, vst = kst + 8192;
          const int tp = pos_s + it * TOK;
          float s[8][4];
          #pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const int row = 8 * nt + (lane & 7);
            const int ch = 4 * hk + (lane >> 3);
            uint32_t x[4];
            ldsm_x4(kst + row * 128 + ((ch ^ (row & 7)) << 4), x[0], x[1], x[2], x[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              uint32_t b0, b1;
              e4m3x4_f16(x[i], b0, b1);
              mma16(s[nt], f0[2 * i], f1[2 * i], f0[2 * i + 1], f1[2 * i + 1], b0, b1);
            }
          }
          const bool edge = (tp + TOK > pos_e) || (tp + TOK > seq) || (p.window && tp < lo + L);
          if (edge) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              #pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int kp = tp + 8 * nt + 2 * q + e;
                const bool in = kp < pos_e;
                const bool v0 = in && kp <= qp0 && (!p.window || kp > qp0 - p.window);
                const bool v1 = in && kp <= qp1 && (!p.window || kp > qp1 - p.window);
                if (!v0) s[nt][e] = -INFINITY;
                if (!v1) s[nt][2 + e] = -INFINITY;
              }
            }
          }
          softmax_rows<8>(s, qk_log2, m, l, o);
          {
            uint32_t ap[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              ap[ks][0] = pack_h2(s[2 * ks][0], s[2 * ks][1]);
              ap[ks][1] = pack_h2(s[2 * ks][2], s[2 * ks][3]);
              ap[ks][2] = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
              ap[ks][3] = pack_h2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
            }
            pv16<4>(ap, vst, 0, 4 * hk, lane, o);
          }
        }
        cp_wait<0>();
        l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
        l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
        const int r0 = (2 * mt) * 16 + 8 * hk + g, r1 = r0 + 16;
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const int d = 16 * cc + 4 * q;
          st_rlx4(po + r0 * 64 + d, make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]));
          st_rlx4(po + r1 * 64 + d, make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]));
        }
        if (q == 0) { st_rlx2(pml + r0, m[0], l[0]); st_rlx2(pml + r1, m[1], l[1]); }
      }
      // the barrier protects the stages / scratch before the next segment (no publish step: the partial words
      // validate themselves)
      __syncthreads();
    }
  }
  __syncthreads();

  // ---------------- combine: this CTA's share of each of its requests' rows ----------------
  for (int si = 0; si < nseg_cta; ++si) {
    const int b = sm.segb[si];
    const int x0 = sm.pref[b] + p.vt;
    int nseg, k, clo = 0;
    if (dense) {
      clo = (int)(((long long)(x0 + 1) * G - 1) / N);
      const int chi = (int)(((long long)sm.pref[b + 1] * G - 1) / N);
      nseg = chi - clo + 1; k = c - clo;
    } else { nseg = sm.pref[b + 1] - x0; k = t0 - x0; }
    const int nr = (k < R) ? (R - k + nseg - 1) / nseg : 0;
    const int P = (nr >= NW || nr == 0) ? 1 : NW / nr;
    const int items = nr * P;
    const size_t sbase = (size_t)hp * (G + B) + b;
    for (int it = warp; it < items; it += NW) {
      const int ri = it / P, pc = it % P, r = k + ri * nseg;
      const int tb = pc * nseg / P, te = (pc + 1) * nseg / P;
      auto part = [&](int t) -> size_t {
        return sbase + (dense ? clo + t : (int)(((long long)(x0 + t + 1) * G - 1) / N));
      };
      // pass 1: running max (lanes split the participants; each lane spins on its own words)
      float M = -INFINITY;
      for (int t = tb + lane; t < te; t += 32) {
        const float2* a = p.part_ml + part(t) * R + r;
        float2 ml = ld_rlx2(a);
        while (is_sent(ml.x) | is_sent(ml.y)) ml = ld_rlx2(a);
        M = fmaxf(M, ml.x);
      }
      M = warp_max(M);
      // pass 2: weighted sums, 8 participants per batch (all loads issued, one vote; re-load only if needed)
      float a0 = 0.f, a1 = 0.f, den = 0.f;
      for (int t0b = tb; t0b < te; t0b += 8) {
        float2 mlv[8], ovv[8];
        bool bad = false;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (t0b + u < te) {
            const size_t sidx = part(t0b + u);
            mlv[u] = ld_rlx2(p.part_ml + sidx * R + r);
            ovv[u] = ld_rlx2(reinterpret_cast<const float2*>(p.part_o + (sidx * R + r) * 64) + lane);
            bad |= is_sent(mlv[u].x) | is_sent(mlv[u].y) | is_sent(ovv[u].x) | is_sent(ovv[u].y);
          }
        }
        while (__any_sync(0xffffffffu, bad)) {
          bad = false;
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            if (t0b + u < te) {
              const size_t sidx = part(t0b + u);
              mlv[u] = ld_rlx2(p.part_ml + sidx * R + r);
              ovv[u] = ld_rlx2(reinterpret_cast<const float2*>(p.part_o + (sidx * R + r) * 64) + lane);
              bad |= is_sent(mlv[u].x) | is_sent(mlv[u].y) | is_sent(ovv[u].x) | is_sent(ovv[u].y);
            }
          }
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (t0b + u < te) {
            const float w = (mlv[u].x == -INFINITY) ? 0.f : ex2(mlv[u].x - M);
            a0 += w * ovv[u].x; a1 += w * ovv[u].y; den += w * mlv[u].y;
            st_sent2(reinterpret_cast<float2*>(p.part_o + (part(t0b + u) * R + r) * 64) + lane);  // re-arm
          }
        }
      }
      __syncwarp();
      for (int t = tb + lane; t < te; t += 32) st_sent2(p.part_ml + part(t) * R + r);  // re-arm
      if (P == 1) {
        finish_row(p, L, hp, b, r, a0, a1, den, lane, vs);
      } else {
        float* sc = scratch + it * 68;
        sc[2 * lane] = a0; sc[2 * lane + 1] = a1;
        if (lane == 0) { sc[64] = M; sc[65] = den; }
      }
    }
    if (P > 1) {
      __syncthreads();
      for (int ri = warp; ri < nr; ri += NW) {
        float M = -INFINITY;
        for (int pc = 0; pc < P; ++pc) M = fmaxf(M, scratch[(ri * P + pc) * 68 + 64]);
        float a0 = 0.f, a1 = 0.f, den = 0.f;
        for (int pc = 0; pc < P; ++pc) {
          const float* sc = scratch + (ri * P + pc) * 68;
          const float w = (sc[64] == -INFINITY) ? 0.f : ex2(sc[64] - M);
          a0 += w * sc[2 * lane]; a1 += w * sc[2 * lane + 1]; den += w * sc[65];
        }
        finish_row(p, L, hp, b, k + ri * nseg, a0, a1, den, lane, vs);
      }
      __syncthreads();
    }
  }
  // exit: the last CTA of this head pair resets the counters (graph-replay safe)
  __syncthreads();

}

// ============ sliding-window decode: one cluster of k CTAs per (request, head pair), DSMEM combine ============
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
// predicated stores (branch-free special cases: the store is in every warp's instruction stream)
__device__ __forceinline__ void st_global_u16_if(void* a, uint16_t v, bool c) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q st.global.b16 [%0], %1;\n}\n" :: "l"(a), "h"(v), "r"((int)c) : "memory");
}
__device__ __forceinline__ void st_shared_u16_if(uint32_t a, uint16_t v, bool c) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q st.shared.b16 [%0], %1;\n}\n" :: "r"(a), "h"(v), "r"((int)c) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acq() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
// remote (or own) CTA smem store whose completion is counted (bytes) on that CTA's mbarrier
__device__ __forceinline__ void st_async4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
                  "r"(__float_as_uint(v.w)), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(__float_as_uint(y)), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_par0(uint32_t a) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a) : "memory");
}

template <int S, int NWT = 8> struct CLB {
  static constexpr int STAGE = NWT * S * 32 * 256, SCR = (NWT * 16 * 66 + 16 * 66 + NWT * 68 + 2 * 256) * 4;
  static constexpr int BODY = STAGE > SCR ? STAGE : SCR;
  static constexpr int RING = NWT * 2 * S * 32 * 4;
  static constexpr int COMB = 16 * 68 * 4;   // [rows owned][k writers][68] partials pushed by the cluster
  static constexpr int QSHB = 2048;           // Q fragments [2 groups][2 halves][32 lanes] uint4
  static constexpr int SMEM = 1024 + BODY + RING + COMB + 16 + QSHB;
};
// Sliding-window decode: one hardware cluster of k CTAs per (request, head pair); NWT warps per CTA, each with a
// private ring of S 32-token tiles; the CTAs' partials are pushed to the row owners through DSMEM (st.async).
template <int MINB, int S, int NWT = 8>
__global__ void __launch_bounds__(NWT * 32, MINB) dec_cluster_kernel(const Params p) {
  constexpr int TOK = 32, TSZ = TOK * 256, VOFF = TOK * 128;   // tile: K rows [TOK][128 B], then V rows
  static_assert(S * TSZ >= 4224, "per-warp merge scratch fits the warp's stages");
  extern __shared__ __align__(1024) uint8_t dsm[];
  uint8_t* stages = dsm + (((smem_u32(dsm) + 1023) & ~1023u) - smem_u32(dsm));
  int* rings = reinterpret_cast<int*>(stages + CLB<S, NWT>::BODY);  // [NWT][2S][32]
  float* comb = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rings) + CLB<S, NWT>::RING);
  const uint32_t mbar = smem_u32(comb + 16 * 68);
  uint4* qsm = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(comb) + CLB<S, NWT>::COMB + 16);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  // grid (k, head pairs, B) with clusters (k, 1, 1), so rank = blockIdx.x = %cluster_ctarank
  const int hp = blockIdx.y, rank = blockIdx.x, b = blockIdx.z;
  const int k = p.kt & 0xffff, tlbw = (p.kt >> 16) & 0xff;
  const bool batch1 = (p.kt >> 24) & 1;
  // ---- independent loads first: seq_lens heads the dependent chain seq -> page table -> K / V ----
  const int seq = p.seq_lens[b];
  const int64_t crow = p.cache_loc[b];   // the new token's cache row (used by one warp; loaded early by all)
  const float ks = *p.k_scale, vs = *p.v_scale;
  if (warp == 0 && lane < tlbw) {   // K / V cache TLB entries (batch 1: a few 2 MB pages; page starts < kv_bytes)
    const size_t o = (size_t)lane << 21;
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.k_cache + o));
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.v_cache + o));
  }
  if (batch1) {   // the page-table row -> L2 while seq_lens is in flight (batch 1 only: slower at 16 / 32)
    const char* r0c = reinterpret_cast<const char*>(p.page_table + (size_t)b * p.pt_stride);
    if (lane == 0) {   // one bulk prefetch per warp: the row split over the cluster's k * NWT warps
      const uintptr_t r0 = (uintptr_t)r0c & ~(uintptr_t)15;
      const uint32_t bytes = (uint32_t)(((uintptr_t)r0c + (uintptr_t)p.pt_stride * 4 + 15 - r0) & ~(uintptr_t)15);
      const uint32_t nw = (uint32_t)(k * NWT), wi = (uint32_t)(rank * NWT + warp);
      const uint32_t chunk = ((bytes + nw - 1) / nw + 15) & ~15u;
      const uint32_t c0 = wi * chunk, c1 = min(bytes, c0 + chunk);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(r0 + c0), "r"(c1 - c0) : "memory");
    }
  }
  const __nv_bfloat16* qbase = p.qkv + (size_t)b * p.qkv_stride;
  const int nrow = rank < 16 ? (16 - rank + k - 1) / k : 0;   // output rows rank, rank + k, ... (local q-heads)
  const bool has_row = warp < nrow;
  const int orow = rank + k * warp;
  const float invl = p.rope ? p.inv_freq[lane] : 0.f;
  const uint32_t st0 = smem_u32(stages);
  const int sh = p.page_shift;
  auto ldq2 = [&](const __nv_bfloat16* a) -> uint2 { return *reinterpret_cast<const uint2*>(a); };
  auto ldbf2 = [&](const __nv_bfloat16* a) -> __nv_bfloat162 { return *reinterpret_cast<const __nv_bfloat162*>(a); };
  uint2 qr[2][4];
  __nv_bfloat162 gate = __floats2bfloat162_rn(0.f, 0.f);
  auto load_q1 = [&]() {   // Q math once per CTA: warp h < 2 loads q-head group h into qr[0]
    if (warp < 2) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) qr[0][i] = ldq2(qbase + (16 * hp + 8 * warp + g) * 64 + 4 * q + 16 * i);
    }
    if (has_row) gate = ldbf2(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + orow) * 64 + 2 * lane);
  };
  load_q1();
  if (p.pdl == 1) pdl_trigger();
  // the push combine's mbarrier: expects nrow * k partial rows of 264 B
  if (tid == 0) {
    mbar_init(mbar, 1);
    if (k > 1) mbar_arrive_expect_tx(mbar, (uint32_t)(nrow * k * 264));
    fence_mbar_init_cluster();
  }
  cluster_arrive_relaxed();
  // ---- this warp's range of the request's window ----
  const int lo = p.window ? max(0, seq - (p.window - 1)) : 0, n = seq + 1 - lo;
  // 32-bit: (rank + 1) * n < 2^32 for any context below 31M tokens at k <= 136
  const unsigned c0 = (unsigned)rank * (unsigned)n / (unsigned)k, c1 = (unsigned)(rank + 1) * (unsigned)n / (unsigned)k;
  const int cs = lo + (int)c0, cn = (int)(c1 - c0);
  const int ws = cs + (int)((unsigned)warp * (unsigned)cn / NWT), we = cs + (int)((unsigned)(warp + 1) * (unsigned)cn / NWT);
  const int ntile = (we - ws + TOK - 1) / TOK;
  const bool has_new = seq >= ws && seq < we;   // warp-uniform
  __nv_bfloat162 kr[2], vr[2];
  auto load_new = [&]() {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      kr[h] = ldbf2(qbase + (p.Hq + 2 * hp + h) * 64 + 2 * lane);
      vr[h] = ldbf2(qbase + (p.Hq + p.Hkv + 2 * hp + h) * 64 + 2 * lane);
    }
  };
  load_new();   // every warp (branch-free new-token path)
  const int* ptb = p.page_table + (size_t)b * p.pt_stride;
  int* ring = rings + warp * (2 * S) * 32;
  auto issue_pt = [&](int z) {
    const int pos = ws + z * TOK + lane;
    const bool ok = lane < TOK && pos < we && pos < seq;
    cp_async4(smem_u32(ring + (z % (2 * S)) * 32 + lane), ok ? (const void*)(ptb + (pos >> sh)) : (const void*)ptb,
              ok ? 4 : 0);
  };
  #pragma unroll
  for (int z = 0; z < 2 * S - 1; ++z) issue_pt(z);
  cp_commit();
  // ---- Q (rms, RoPE, E4M3, f16 fragments) and the new token's K / V rows (the warp that holds position seq) ----
  uint32_t qf[2][8];
  uint16_t kb[2] = {0, 0}, vb[2] = {0, 0};
  // RoPE (cos, sin) of frequency `lane` at position seq (also the new token's); thread (g, q) needs frequencies
  // 8 (i >> 1) + 2 q + (i & 1), i = 0..7, the same for both heads
  float2 csl, csq[8];
  auto rope_prep = [&]() {
    csl = p.rope ? rope_cs(seq, invl) : make_float2(1.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int f = 8 * (i >> 1) + 2 * q + (i & 1);
      csq[i] = make_float2(__shfl_sync(0xffffffffu, csl.x, f), __shfl_sync(0xffffffffu, csl.y, f));
    }
  };
  auto q_head = [&](const int h) {
    {
      float x[16];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].x);
        const __nv_bfloat162 c2 = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].y);
        x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c2); x[4 * i + 3] = __high2float(c2);
      }
      float ss = 0.f;
      #pragma unroll
      for (int t = 0; t < 16; ++t) ss += x[t] * x[t];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      #pragma unroll
      for (int t = 0; t < 16; ++t) x[t] *= r;
      if (p.rope) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          #pragma unroll
          for (int pp = 0; pp < 2; ++pp) {
            const float2 c = csq[2 * i + pp];
            const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
            x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
            x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), qf[h][2 * i], qf[h][2 * i + 1]);
    }
  };
  auto new_kv = [&]() {   // every warp (cheap; only the warp holding position seq stores the result)
    {
      const float2 c = csl;
      const float rks = 1.f / ks, rvs = 1.f / vs;   // 2 divisions instead of 8
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        float k0 = __low2float(kr[h]), k1 = __high2float(kr[h]);
        const float r = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + RMS_EPS);
        k0 *= r; k1 *= r;
        const float y0 = k0 * c.x - k1 * c.y, y1 = k0 * c.y + k1 * c.x;
        kb[h] = f2_fp8(y0 * rks, y1 * rks);
        vb[h] = f2_fp8(__low2float(vr[h]) * rvs, __high2float(vr[h]) * rvs);
      }
    }
  };
  // the new token's K / V rows to the cache: off the critical path (after the first KV issue)
  auto store_new = [&]() {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      st_global_u16_if(p.k_cache + crow * (p.Hkv * 64) + (2 * hp + h) * 64 + 2 * lane, kb[h], has_new);
      st_global_u16_if(p.v_cache + crow * (p.Hkv * 64) + (2 * hp + h) * 64 + 2 * lane, vb[h], has_new);
    }
  };
  // warps 0 / 1: q-head group h's fragments into smem (read by every warp); the warp holding the new token: its K / V row
  auto qmath_sh = [&]() {
    if (warp < 2) {
      rope_prep();
      q_head(0);
      qsm[(2 * warp) * 32 + lane] = make_uint4(qf[0][0], qf[0][1], qf[0][2], qf[0][3]);
      qsm[(2 * warp + 1) * 32 + lane] = make_uint4(qf[0][4], qf[0][5], qf[0][6], qf[0][7]);
    }
    if (has_new) {
      if (warp >= 2) csl = p.rope ? rope_cs(seq, invl) : make_float2(1.f, 0.f);
      new_kv();
      store_new();
    }
  };
  const float qk_log2 = p.qk_log2 * ks;
  // ---- KV pipeline (per-warp ring) ----
  const uint32_t wst = st0 + warp * (S * TSZ);
  // tile x: row tau of lane (lane >> 3) + 4 u, 16 B chunk lane & 7; the page-table entry of row tau comes from lane
  // tau's ring slot by shuffle; rows past the warp's range are zero-filled; the new token's row (its page-table
  // entry reads as 0) loads an arbitrary row and is overwritten from registers after this tile's wait (new_row)
  auto issue_kv = [&](int x) {
    const int tp = ws + x * TOK;
    const uint32_t kst = wst + (x % S) * TSZ, vst = kst + VOFF;
    const int ent = ring[(x % (2 * S)) * 32 + lane];
    const int ch = lane & 7;
    const char* kb0 = reinterpret_cast<const char*>(p.k_cache) + hp * 128 + ch * 16;
    const char* vb0 = reinterpret_cast<const char*>(p.v_cache) + hp * 128 + ch * 16;
    #pragma unroll
    for (int u = 0; u < TOK / 4; ++u) {
      const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
      int row = __shfl_sync(0xffffffffu, ent, tau);
      if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
      const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
      const int nb = pos < we ? 16 : 0;
      const size_t go = (size_t)row * (p.Hkv * 64);
      cp_async16(kst + off, kb0 + go, nb);
      cp_async16(vst + off, vb0 + go, nb);
    }
  };
  // the new token's row into its tile's stage (after that tile's cp.async wait: its own cp.async row is overwritten)
  auto new_row = [&](int it) {   // predicated stores: only the tile holding position seq writes
    const int tp = ws + it * TOK;
    const bool nr = has_new && seq >= tp && seq < tp + TOK;
    const int tau = nr ? seq - tp : 0;
    const uint32_t kst = wst + (it % S) * TSZ, vst = kst + VOFF;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int o = h * 64 + 2 * lane, chh = o >> 4;
      const uint32_t a = tau * 128 + ((chh ^ (tau & 7)) << 4) + (o & 15);
      st_shared_u16_if(kst + a, kb[h], nr);
      st_shared_u16_if(vst + a, vb[h], nr);
    }
    __syncwarp();
  };
  cp_wait<0>();
  __syncwarp();
  for (int x = 0; x < S - 1; ++x) { if (x < ntile) issue_kv(x); cp_commit(); }
  {
    qmath_sh();
    __syncthreads();   // both groups' fragments are in smem
    cluster_wait_acq();   // every CTA's mbarrier is initialized (long done by now)
    {
      const uint4 a0 = qsm[lane], a1 = qsm[32 + lane], b0 = qsm[64 + lane], b1 = qsm[96 + lane];
      qf[0][0] = a0.x; qf[0][1] = a0.y; qf[0][2] = a0.z; qf[0][3] = a0.w;
      qf[0][4] = a1.x; qf[0][5] = a1.y; qf[0][6] = a1.z; qf[0][7] = a1.w;
      qf[1][0] = b0.x; qf[1][1] = b0.y; qf[1][2] = b0.z; qf[1][3] = b0.w;
      qf[1][4] = b1.x; qf[1][5] = b1.y; qf[1][6] = b1.z; qf[1][7] = b1.w;
    }
  }
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  for (int it = 0; it < ntile; ++it) {
    __syncwarp();
    if (it + S - 1 < ntile) issue_kv(it + S - 1);
    issue_pt(it + 2 * S - 1);
    cp_commit();
    cp_wait<S - 1>();
    __syncwarp();
    new_row(it);
    const uint32_t kst = wst + (it % S) * TSZ, vst = kst + VOFF;
    const int nvalid = min(TOK, (we - ws) - it * TOK);
    float s[TOK / 8][4];
    #pragma unroll
    for (int nt = 0; nt < TOK / 8; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      const int row = 8 * nt + (lane & 7);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ch = 4 * h + (lane >> 3);
        uint32_t xx[4];
        ldsm_x4(kst + row * 128 + ((ch ^ (row & 7)) << 4), xx[0], xx[1], xx[2], xx[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t b0, b1;
          e4m3x4_f16(xx[i], b0, b1);
          if (h == 0) mma16(s[nt], qf[0][2 * i], 0u, qf[0][2 * i + 1], 0u, b0, b1);
          else mma16(s[nt], 0u, qf[1][2 * i], 0u, qf[1][2 * i + 1], b0, b1);
        }
      }
    }
    if (nvalid < TOK) {
      #pragma unroll
      for (int nt = 0; nt < TOK / 8; ++nt) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
        }
      }
    }
    softmax_rows<TOK / 8>(s, qk_log2, m, l, o);
    const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                {pack_h2(s[2][0], s[2][1]), 0u, pack_h2(s[3][0], s[3][1]), 0u}};
    const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                {0u, pack_h2(s[2][2], s[2][3]), 0u, pack_h2(s[3][2], s[3][3])}};
    pv16<2>(ap0, vst, 0, 0, lane, o);
    pv16<2>(ap1, vst, 0, 4, lane, o);
  }
  cp_wait<0>();
  if (p.pdl == 2) pdl_trigger();
  // ---- CTA merge of the 8 warps -> this CTA's partial (smem) ----
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  // warp w's partial in its own stage area: [16] m, [16] l, [16][64] O (4224 B <= S * TSZ); its own ldmatrix reads
  // of that area are done (program order), so no CTA barrier before the writes
  __syncwarp();
  auto wpart = [&](int w) -> float* { return reinterpret_cast<float*>(stages + w * (S * TSZ)); };
  {
    float* mine = wpart(warp);
    if (q == 0) { mine[g] = m[0]; mine[8 + g] = m[1]; mine[16 + g] = l[0]; mine[24 + g] = l[1]; }
    float* wo = mine + 32;
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const int d = 16 * cc + 4 * q;
      *reinterpret_cast<float4*>(wo + g * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
      *reinterpret_cast<float4*>(wo + (8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
    }
  }
  __syncthreads();
  {   // all of this thread's elements first (no serial chains), then their pushes
    constexpr int NE = 256 / (NWT * 32);
    float4 acc[NE];
    float Mv[NE], ls[NE];
    #pragma unroll
    for (int j = 0; j < NE; ++j) {
      const int e = tid + j * NWT * 32, row = e >> 4, d = (e & 15) * 4;
      float M = -INFINITY;
      #pragma unroll
      for (int w = 0; w < NWT; ++w) M = fmaxf(M, wpart(w)[row]);
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
      float lsum = 0.f;
      #pragma unroll
      for (int w = 0; w < NWT; ++w) {
        const float mw = wpart(w)[row];
        const float e2 = ex2(mw - M);
        const float sc = (mw == -INFINITY) ? 0.f : e2;
        const float4 v = *reinterpret_cast<const float4*>((wpart(w) + 32 + row * 64 + d));
        a.x += sc * v.x; a.y += sc * v.y; a.z += sc * v.z; a.w += sc * v.w;
        lsum += sc * wpart(w)[16 + row];
      }
      acc[j] = a; Mv[j] = M; ls[j] = lsum;
    }
    const int lk = __ffs(k) - 1;
    #pragma unroll
    for (int j = 0; j < NE; ++j) {   // push to the row's owner (rank row % k), slot [row / k][rank]; k a power of two
      const int e = tid + j * NWT * 32, row = e >> 4, d = (e & 15) * 4;
      const int o = row & (k - 1);
      float* dst = comb + (((row >> lk) << lk) + rank) * 68;
      if (k > 1) {
        const uint32_t rb = mapa_u32(mbar, (uint32_t)o);
        st_async4(mapa_u32(smem_u32(dst + d), (uint32_t)o), acc[j], rb);
        if ((e & 15) == 0) st_async2(mapa_u32(smem_u32(dst + 64), (uint32_t)o), Mv[j], ls[j], rb);
      } else {
        *reinterpret_cast<float4*>(dst + d) = acc[j];
        if ((e & 15) == 0) { dst[64] = Mv[j]; dst[65] = ls[j]; }
      }
    }
  }
  // ---- push combine: this CTA owns rows rank, rank + k, ...; its mbarrier completes when all k partials of all
  // its rows have landed in comb (st.async complete_tx); then each owned row is merged from local smem ----
  if (k == 1) __syncthreads();
  for (int ri = warp; ri < nrow; ri += NWT) {
    const int row = rank + k * ri;
    // the gate's sigmoid before the wait (off the critical path)
    const __nv_bfloat162 gt = ri == warp ? gate
        : ldbf2(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + row) * 64 + 2 * lane);
    const float g0 = __fdividef(1.f, 1.f + __expf(-__low2float(gt))), g1 = __fdividef(1.f, 1.f + __expf(-__high2float(gt)));
    if (k > 1) mbar_wait_par0(mbar);
    const float* cb = comb + ri * k * 68;
    // all 16 slots read at once (slots >= k clamp to k - 1: valid smem, weight 0), no per-slot branches
    float mv[16], lv[16];
    float2 ov[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
      const float* c = cb + min(s, k - 1) * 68;
      mv[s] = c[64]; lv[s] = c[65];
      ov[s] = *reinterpret_cast<const float2*>(c + 2 * lane);
    }
    float tm[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) tm[i] = fmaxf(mv[2 * i], mv[2 * i + 1]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) tm[i] = fmaxf(tm[2 * i], tm[2 * i + 1]);
    const float M = fmaxf(fmaxf(tm[0], tm[1]), fmaxf(tm[2], tm[3]));
    float ta[8], tb[8], td[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int s0 = 2 * i, s1 = 2 * i + 1;
      const float w0 = (s0 < k && mv[s0] != -INFINITY) ? ex2(mv[s0] - M) : 0.f;
      const float w1 = (s1 < k && mv[s1] != -INFINITY) ? ex2(mv[s1] - M) : 0.f;
      ta[i] = fmaf(w0, ov[s0].x, w1 * ov[s1].x); tb[i] = fmaf(w0, ov[s0].y, w1 * ov[s1].y); td[i] = fmaf(w0, lv[s0], w1 * lv[s1]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { ta[i] += ta[i + 4]; tb[i] += tb[i + 4]; td[i] += td[i + 4]; }
    float a0 = (ta[0] + ta[2]) + (ta[1] + ta[3]), a1 = (tb[0] + tb[2]) + (tb[1] + tb[3]);
    const float den = (td[0] + td[2]) + (td[1] + td[3]);
    const float inv = __fdividef(vs, den);
    a0 *= inv; a1 *= inv;
    const float rn = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + RMS_EPS);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * (p.Hq * 64) + (16 * hp + row) * 64 + 2 * lane) =
        __floats2bfloat162_rn(a0 * rn * g0, a1 * rn * g1);
  }
}

// ======== full-context decode with dynamic chunk claiming (MODE 2; partials combined by dec_combine_*) ========
// Grid (B * k, HP): k CTAs per (request, head pair) share the request's chunk counter p.cnt[hp * B + b] (reset by the
// combine kernel). 9 warps: warp 8 claims chunks of DCH = 256 tokens (atomicAdd) and copies their page-table entries
// into a ring of DQ slots (cp.async, mbarrier full[s], 33 arrivals: 32 cp.async completions + lane 0 publishing the
// chunk id); compute warp w takes tile w (32 tokens) of every chunk this CTA claimed, gathers its K / V rows into a
// per-warp ring of DS stages, releases the slot (empty[s], 8 arrivals). Fast SMs claim more chunks than slow ones.
constexpr int DQ = 8, DS = 3, DCH = 256;
constexpr int DYN_STAGE = 8 * DS * 8192;
constexpr int DYN_SMEM = 1024 + DYN_STAGE + DQ * 256 * 4 + DQ * 4 + 8 * DS * 4 + 2 * DQ * 8;
__device__ __forceinline__ void mbw(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void mba(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cpa_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void bar_compute() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }

template <bool STL>
__global__ void __launch_bounds__(288, 1) dec_dyn_kernel(const Params p, int k) {
  int xs = 0;   // k = home CTAs per request | (extra partial slots per request << 16)
  if constexpr (STL) { xs = k >> 16; k &= 0xffff; }
  constexpr int TOK = 32, NWT = 8;
  extern __shared__ __align__(1024) uint8_t dsm[];
  uint8_t* stages = dsm + (((smem_u32(dsm) + 1023) & ~1023u) - smem_u32(dsm));
  int* pt = reinterpret_cast<int*>(stages + DYN_STAGE);     // [DQ][256] page-table entries of each slot's chunk
  int* cid = pt + DQ * 256;                                  // [DQ] chunk id of each slot
  int* tpos = cid + DQ;                                      // [8][DS] first position of each warp's in-flight tiles
  uint64_t* bars = reinterpret_cast<uint64_t*>(tpos + 8 * DS);
  __shared__ int vinfo[4];   // victim request, its extra slot, its seq_lens
  const uint32_t fullb = smem_u32(bars), emptyb = fullb + DQ * 8;
  float* scr = reinterpret_cast<float*>(stages);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int hp = blockIdx.y, rank = (int)(blockIdx.x % k), b = blockIdx.x / k;
  const uint32_t st0 = smem_u32(stages);
  const int sh = p.page_shift;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < DQ; ++s) { mbar_init(fullb + s * 8, 33); mbar_init(emptyb + s * 8, 8); }
  }
  pdl_trigger();   // the combine kernel may launch (it waits for this grid)
  __syncthreads();
  const int seq = p.seq_lens[b];
  const int n = seq + 1, nch = (n + DCH - 1) / DCH;
  const int* ptb = p.page_table + (size_t)b * p.pt_stride;
  if (STL && warp == 8) {   // ---------------- claimer: home chunks, then one victim's ----------------
    int x = 0;
    auto publish = [&](int s, int c, int sq, const int* ptq, int tag) {
      const int pg0 = (c * DCH) >> sh;
      #pragma unroll
      for (int u = 0; u < DCH / 32; ++u) {
        const int i = u * 32 + lane, pg = pg0 + i;
        const bool ok = (pg << sh) < sq && pg < p.pt_stride;
        cp_async4(smem_u32(pt + s * 256 + i), ok ? (const void*)(ptq + pg) : (const void*)ptq, ok ? 4 : 0);
      }
      cpa_arrive(fullb + s * 8);
      __syncwarp();
      if (lane == 0) { cid[s] = c | tag; mba(fullb + s * 8); }
    };
    {
      int* ctr = p.cnt + hp * p.B + b;
      for (;; ++x) {
        const int s = x % DQ;
        if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
        int c = 0;
        if (lane == 0) c = atomicAdd(ctr, 1);
        c = __shfl_sync(0xffffffffu, c, 0);
        if (c >= nch) break;   // slot s stays free (its empty phase was awaited: re-waiting returns at once)
        publish(s, c, seq, ptb, 0);
      }
    }
    if (xs > 0) {   // the victim: most unclaimed chunks (ties: lowest index)
      int best = 0, bv = -1;
      for (int v = lane; v < p.B; v += 32) {
        if (v == b) continue;
        const int nv = (p.seq_lens[v] + 1 + DCH - 1) / DCH;
        const int rem = nv - atomicAdd(p.cnt + hp * p.B + v, 0);
        if (rem > best) { best = rem; bv = v; }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int ob = __shfl_xor_sync(0xffffffffu, best, o), ov = __shfl_xor_sync(0xffffffffu, bv, o);
        if (ob > best || (ob == best && ov >= 0 && (bv < 0 || ov < bv))) { best = ob; bv = ov; }
      }
      int vs_ = -1;
      if (best >= 2) {
        if (lane == 0) vs_ = atomicAdd(p.cnt + p.HP * p.B + hp * p.B + bv, 1);
        vs_ = __shfl_sync(0xffffffffu, vs_, 0);
        if (vs_ >= xs) vs_ = -1;
      }
      if (vs_ >= 0) {
        const int sv = p.seq_lens[bv], nchv = (sv + 1 + DCH - 1) / DCH;
        if (lane == 0) { vinfo[0] = bv; vinfo[1] = vs_; vinfo[2] = sv; }   // published by the chunks' full arrivals
        const int* ptv = p.page_table + (size_t)bv * p.pt_stride;
        int* ctv = p.cnt + hp * p.B + bv;
        for (;; ++x) {
          const int s = x % DQ;
          if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
          int c = 0;
          if (lane == 0) c = atomicAdd(ctv, 1);
          c = __shfl_sync(0xffffffffu, c, 0);
          if (c >= nchv) break;
          publish(s, c, sv, ptv, 0x40000000);
        }
      }
    }
    {   // terminal slot
      const int s = x % DQ;
      if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
      mba(fullb + s * 8);
      __syncwarp();
      if (lane == 0) { cid[s] = 0x7fffffff; mba(fullb + s * 8); }
    }
    return;
  }
  if (warp == 8) {   // ---------------- claimer / page-table loader ----------------
    int* ctr = p.cnt + hp * p.B + b;
    for (int x = 0; ; ++x) {
      const int s = x % DQ;
      if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
      int c = 0;
      if (lane == 0) c = atomicAdd(ctr, 1);
      c = __shfl_sync(0xffffffffu, c, 0);
      const bool valid = c < nch;
      if (valid) {
        const int pg0 = (c * DCH) >> sh;
        #pragma unroll
        for (int u = 0; u < DCH / 32; ++u) {
          const int i = u * 32 + lane, pg = pg0 + i;
          const bool ok = (pg << sh) < seq && pg < p.pt_stride;
          cp_async4(smem_u32(pt + s * 256 + i), ok ? (const void*)(ptb + pg) : (const void*)ptb, ok ? 4 : 0);
        }
        cpa_arrive(fullb + s * 8);
      } else {
        mba(fullb + s * 8);
      }
      __syncwarp();
      if (lane == 0) { cid[s] = c; mba(fullb + s * 8); }
      if (!valid) break;
    }
    return;
  }
  // ---------------- compute warps ----------------
  const float ks = *p.k_scale, vs = *p.v_scale;
  const float invl = p.rope ? p.inv_freq[lane] : 0.f;
  const __nv_bfloat16* qbase = p.qkv + (size_t)b * p.qkv_stride;
  auto ldq2 = [&](const __nv_bfloat16* a) -> uint2 { return *reinterpret_cast<const uint2*>(a); };
  auto ldbf2 = [&](const __nv_bfloat16* a) -> __nv_bfloat162 { return *reinterpret_cast<const __nv_bfloat162*>(a); };
  uint2 qr[2][4];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) qr[h][i] = ldq2(qbase + (16 * hp + 8 * h + g) * 64 + 4 * q + 16 * i);
  }
  if (tid < 16 && rank == (tid % k))
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + tid) * 64));
  __nv_bfloat162 kr[2], vr[2];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    kr[h] = ldbf2(qbase + (p.Hq + 2 * hp + h) * 64 + 2 * lane);
    vr[h] = ldbf2(qbase + (p.Hq + p.Hkv + 2 * hp + h) * 64 + 2 * lane);
  }
  const int64_t crow = p.cache_loc[b];
  uint32_t qf[2][8];
  uint16_t kb[2], vb[2];
  {
    const float2 csl = p.rope ? rope_cs(seq, invl) : make_float2(1.f, 0.f);
    float2 csq[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int f = 8 * (i >> 1) + 2 * q + (i & 1);
      csq[i] = make_float2(__shfl_sync(0xffffffffu, csl.x, f), __shfl_sync(0xffffffffu, csl.y, f));
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      float x[16];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].x);
        const __nv_bfloat162 c2 = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].y);
        x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c2); x[4 * i + 3] = __high2float(c2);
      }
      float ss = 0.f;
      #pragma unroll
      for (int t = 0; t < 16; ++t) ss += x[t] * x[t];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      #pragma unroll
      for (int t = 0; t < 16; ++t) x[t] *= r;
      if (p.rope) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          #pragma unroll
          for (int pp = 0; pp < 2; ++pp) {
            const float2 c = csq[2 * i + pp];
            const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
            x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
            x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), qf[h][2 * i], qf[h][2 * i + 1]);
    }
    const float rks = 1.f / ks, rvs = 1.f / vs;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      float k0 = __low2float(kr[h]), k1 = __high2float(kr[h]);
      const float r = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + RMS_EPS);
      k0 *= r; k1 *= r;
      const float y0 = k0 * csl.x - k1 * csl.y, y1 = k0 * csl.y + k1 * csl.x;
      kb[h] = f2_fp8(y0 * rks, y1 * rks);
      vb[h] = f2_fp8(__low2float(vr[h]) * rvs, __high2float(vr[h]) * rvs);
    }
  }
  if (rank == 0 && warp == 0) {   // the new token's K / V rows to the cache (exactly once per request)
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      *reinterpret_cast<uint16_t*>(p.k_cache + crow * p.row_bytes + (2 * hp + h) * 64 + 2 * lane) = kb[h];
      *reinterpret_cast<uint16_t*>(p.v_cache + crow * p.row_bytes + (2 * hp + h) * 64 + 2 * lane) = vb[h];
    }
  }
  const float qk_log2 = p.qk_log2 * ks;
  const uint32_t wst = st0 + warp * (DS * 8192);
  const int ch = lane & 7;
  const char* kb0 = reinterpret_cast<const char*>(p.k_cache) + hp * 128 + ch * 16;
  const char* vb0 = reinterpret_cast<const char*>(p.v_cache) + hp * 128 + ch * 16;
  // issue chunk x of this CTA: wait for its slot, gather this warp's tile, release the slot
  auto issue = [&](int x) -> bool {
    const int s = x % DQ;
    mbw(fullb + s * 8, (x / DQ) & 1);
    const int c = cid[s];
    if (c >= nch) return false;
    const int tp = c * DCH + warp * TOK, pg0 = (c * DCH) >> sh;
    const uint32_t kst = wst + (x % DS) * 8192, vst = kst + 4096;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
      int row = pt[s * 256 + ((pos >> sh) - pg0)];
      if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
      const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
      const int nb = pos < n ? 16 : 0;
      const size_t go = (size_t)row * p.row_bytes;
      cp_async16(kst + off, kb0 + go, nb);
      cp_async16(vst + off, vb0 + go, nb);
    }
    __syncwarp();
    if (lane == 0) { tpos[warp * DS + (x % DS)] = tp; mba(emptyb + s * 8); }
    return true;
  };
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  int nis = 0;          // chunks issued successfully
  bool more = true;
  for (int x = 0; x < DS - 1; ++x) { if (more) { more = issue(x); nis += more; } cp_commit(); }
  for (int it = 0; it < nis; ++it) {
    __syncwarp();
    if (more) { more = issue(it + DS - 1); nis += more; }
    cp_commit();
    cp_wait<DS - 1>();
    __syncwarp();
    const int tp = tpos[warp * DS + (it % DS)];
    const uint32_t kst = wst + (it % DS) * 8192, vst = kst + 4096;
    if (seq >= tp && seq < tp + TOK) {   // the new token's row from registers (its cp.async row loaded junk)
      const int tau = seq - tp;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int o2 = h * 64 + 2 * lane, chh = o2 >> 4;
        const uint32_t a = tau * 128 + ((chh ^ (tau & 7)) << 4) + (o2 & 15);
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(kst + a), "h"(kb[h]) : "memory");
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(vst + a), "h"(vb[h]) : "memory");
      }
      __syncwarp();
    }
    const int nvalid = min(TOK, n - tp);
    float s[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      const int row = 8 * nt + (lane & 7);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c8 = 4 * h + (lane >> 3);
        uint32_t xx[4];
        ldsm_x4(kst + row * 128 + ((c8 ^ (row & 7)) << 4), xx[0], xx[1], xx[2], xx[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t b0, b1;
          e4m3x4_f16(xx[i], b0, b1);
          if (h == 0) mma16(s[nt], qf[0][2 * i], 0u, qf[0][2 * i + 1], 0u, b0, b1);
          else mma16(s[nt], 0u, qf[1][2 * i], 0u, qf[1][2 * i + 1], b0, b1);
        }
      }
    }
    if (nvalid < TOK) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
        }
      }
    }
    softmax_rows<4>(s, qk_log2, m, l, o);
    {
      const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                  {pack_h2(s[2][0], s[2][1]), 0u, pack_h2(s[3][0], s[3][1]), 0u}};
      const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                  {0u, pack_h2(s[2][2], s[2][3]), 0u, pack_h2(s[3][2], s[3][3])}};
      pv16<2>(ap0, vst, 0, 0, lane, o);
      pv16<2>(ap1, vst, 0, 4, lane, o);
    }
  }
  cp_wait<0>();
  // ---- CTA merge of the 8 compute warps -> partial [HP][B][k][16][68] (plain stores; read after this grid ends) ----
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  bar_compute();
  float* wm = scr;
  float* wl = wm + NWT * 16;
  float* wo = wl + NWT * 16;
  if (q == 0) { wm[warp * 16 + g] = m[0]; wm[warp * 16 + 8 + g] = m[1]; wl[warp * 16 + g] = l[0]; wl[warp * 16 + 8 + g] = l[1]; }
  #pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int d = 16 * cc + 4 * q;
    *reinterpret_cast<float4*>(wo + (warp * 16 + g) * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
    *reinterpret_cast<float4*>(wo + (warp * 16 + 8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
  }
  bar_compute();
  {
    const int e = tid, row = e >> 4, d = (e & 15) * 4;
    float M = -INFINITY;
    #pragma unroll
    for (int w = 0; w < NWT; ++w) M = fmaxf(M, wm[w * 16 + row]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float lsum = 0.f;
    #pragma unroll
    for (int w = 0; w < NWT; ++w) {
      const float mw = wm[w * 16 + row];
      const float e2 = ex2(mw - M);
      const float sc = (mw == -INFINITY) ? 0.f : e2;
      const float4 v = *reinterpret_cast<const float4*>(wo + (w * 16 + row) * 64 + d);
      acc.x += sc * v.x; acc.y += sc * v.y; acc.z += sc * v.z; acc.w += sc * v.w;
      lsum += sc * wl[w * 16 + row];
    }
    float* gp = p.part_o + ((((size_t)hp * p.B + b) * k + rank) * 16 + row) * 68;
    *reinterpret_cast<float4*>(gp + d) = acc;
    if ((e & 15) == 0) *reinterpret_cast<float2*>(gp + 64) = make_float2(M, lsum);
  }

  if constexpr (STL) {
    // the slot that stopped the home loop (index nis) holds a victim chunk or the terminal one; every compute warp
    // stopped at the same slot (each takes its tile of every chunk), so the branch is CTA-uniform
    if (cid[nis % DQ] != 0x7fffffff) {
      bar_compute();   // the home merge's scratch (the stages) is read out before the victim's gathers reuse it
      const int bv = vinfo[0], vslot = vinfo[1], sv = vinfo[2], nv = sv + 1;
      {   // the victim's Q fragments and new K / V (the same construction for request bv)
        const __nv_bfloat16* qv = p.qkv + (size_t)bv * p.qkv_stride;
        uint2 qr2[2][4];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          #pragma unroll
          for (int i = 0; i < 4; ++i) qr2[h][i] = ldq2(qv + (16 * hp + 8 * h + g) * 64 + 4 * q + 16 * i);
        }
        __nv_bfloat162 kr2[2], vr2[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          kr2[h] = ldbf2(qv + (p.Hq + 2 * hp + h) * 64 + 2 * lane);
          vr2[h] = ldbf2(qv + (p.Hq + p.Hkv + 2 * hp + h) * 64 + 2 * lane);
        }
        const float2 csl = p.rope ? rope_cs(sv, invl) : make_float2(1.f, 0.f);
        float2 csq[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int f = 8 * (i >> 1) + 2 * q + (i & 1);
          csq[i] = make_float2(__shfl_sync(0xffffffffu, csl.x, f), __shfl_sync(0xffffffffu, csl.y, f));
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          float x[16];
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qr2[h][i].x);
            const __nv_bfloat162 c2 = *reinterpret_cast<const __nv_bfloat162*>(&qr2[h][i].y);
            x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c2); x[4 * i + 3] = __high2float(c2);
          }
          float ss = 0.f;
          #pragma unroll
          for (int t = 0; t < 16; ++t) ss += x[t] * x[t];
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
          #pragma unroll
          for (int t = 0; t < 16; ++t) x[t] *= r;
          if (p.rope) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              #pragma unroll
              for (int pp = 0; pp < 2; ++pp) {
                const float2 c = csq[2 * i + pp];
                const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
                x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
                x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
              }
            }
          }
          #pragma unroll
          for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), qf[h][2 * i], qf[h][2 * i + 1]);
        }
        const float rks = 1.f / ks, rvs = 1.f / vs;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          float k0 = __low2float(kr2[h]), k1 = __high2float(kr2[h]);
          const float r = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + RMS_EPS);
          k0 *= r; k1 *= r;
          const float y0 = k0 * csl.x - k1 * csl.y, y1 = k0 * csl.y + k1 * csl.x;
          kb[h] = f2_fp8(y0 * rks, y1 * rks);
          vb[h] = f2_fp8(__low2float(vr2[h]) * rvs, __high2float(vr2[h]) * rvs);
        }
      }
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      auto issue_v = [&](int x) -> bool {
        const int s = x % DQ;
        mbw(fullb + s * 8, (x / DQ) & 1);
        const int c0 = cid[s];
        if (c0 == 0x7fffffff) return false;
        const int c = c0 & (0x40000000 - 1);
        const int tp = c * DCH + warp * TOK, pg0 = (c * DCH) >> sh;
        const uint32_t kst = wst + (x % DS) * 8192, vst = kst + 4096;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
          int row = pt[s * 256 + ((pos >> sh) - pg0)];
          if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
          const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
          const int nb = pos < nv ? 16 : 0;
          const size_t go = (size_t)row * p.row_bytes;
          cp_async16(kst + off, kb0 + go, nb);
          cp_async16(vst + off, vb0 + go, nb);
        }
        __syncwarp();
        if (lane == 0) { tpos[warp * DS + (x % DS)] = tp; mba(emptyb + s * 8); }
        return true;
      };
      int nis2 = nis;
      bool more2 = true;
      for (int x = nis; x < nis + DS - 1; ++x) { if (more2) { more2 = issue_v(x); nis2 += more2; } cp_commit(); }
      for (int it = nis; it < nis2; ++it) {
        __syncwarp();
        if (more2) { more2 = issue_v(it + DS - 1); nis2 += more2; }
        cp_commit();
        cp_wait<DS - 1>();
        __syncwarp();
        const int tp = tpos[warp * DS + (it % DS)];
        const uint32_t kst = wst + (it % DS) * 8192, vst = kst + 4096;
        if (sv >= tp && sv < tp + TOK) {   // the victim's new token from registers
          const int tau = sv - tp;
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int o2 = h * 64 + 2 * lane, chh = o2 >> 4;
            const uint32_t a = tau * 128 + ((chh ^ (tau & 7)) << 4) + (o2 & 15);
            asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(kst + a), "h"(kb[h]) : "memory");
            asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(vst + a), "h"(vb[h]) : "memory");
          }
          __syncwarp();
        }
        const int nvalid = min(TOK, nv - tp);
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
          const int row = 8 * nt + (lane & 7);
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c8 = 4 * h + (lane >> 3);
            uint32_t xx[4];
            ldsm_x4(kst + row * 128 + ((c8 ^ (row & 7)) << 4), xx[0], xx[1], xx[2], xx[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              uint32_t b0, b1;
              e4m3x4_f16(xx[i], b0, b1);
              if (h == 0) mma16(s[nt], qf[0][2 * i], 0u, qf[0][2 * i + 1], 0u, b0, b1);
              else mma16(s[nt], 0u, qf[1][2 * i], 0u, qf[1][2 * i + 1], b0, b1);
            }
          }
        }
        if (nvalid < TOK) {
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
            }
          }
        }
        softmax_rows<4>(s, qk_log2, m, l, o);
        {
          const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                      {pack_h2(s[2][0], s[2][1]), 0u, pack_h2(s[3][0], s[3][1]), 0u}};
          const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                      {0u, pack_h2(s[2][2], s[2][3]), 0u, pack_h2(s[3][2], s[3][3])}};
          pv16<2>(ap0, vst, 0, 0, lane, o);
          pv16<2>(ap1, vst, 0, 4, lane, o);
        }
      }
      cp_wait<0>();
      // the victim's CTA merge -> its extra slot (array after the [HP][B][k] home partials)
      l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
      l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
      bar_compute();
      float* wm = scr;
      float* wl = wm + NWT * 16;
      float* wo = wl + NWT * 16;
      if (q == 0) { wm[warp * 16 + g] = m[0]; wm[warp * 16 + 8 + g] = m[1]; wl[warp * 16 + g] = l[0]; wl[warp * 16 + 8 + g] = l[1]; }
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        const int d = 16 * cc + 4 * q;
        *reinterpret_cast<float4*>(wo + (warp * 16 + g) * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
        *reinterpret_cast<float4*>(wo + (warp * 16 + 8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
      }
      bar_compute();
      {
        const int e = tid, row = e >> 4, d = (e & 15) * 4;
        float M = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWT; ++w) M = fmaxf(M, wm[w * 16 + row]);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        float lsum = 0.f;
        #pragma unroll
        for (int w = 0; w < NWT; ++w) {
          const float mw = wm[w * 16 + row];
          const float e2 = ex2(mw - M);
          const float sc = (mw == -INFINITY) ? 0.f : e2;
          const float4 v = *reinterpret_cast<const float4*>(wo + (w * 16 + row) * 64 + d);
          acc.x += sc * v.x; acc.y += sc * v.y; acc.z += sc * v.z; acc.w += sc * v.w;
          lsum += sc * wl[w * 16 + row];
        }
        float* gp = p.part_o + ((((size_t)p.HP * p.B * k) + ((size_t)hp * p.B + bv) * xs + vslot) * 16 + row) * 68;
        *reinterpret_cast<float4*>(gp + d) = acc;
        if ((e & 15) == 0) *reinterpret_cast<float2*>(gp + 64) = make_float2(M, lsum);
      }
    }
  }
}

// ---- full-context decode combine: a PDL secondary of dec_dyn_kernel (resident early, waits in griddepcontrol.wait) ----
// rows g = b * 16 + r of head pair hp; k participants per row (partials [HP][B][k][16][68]: O 64, m, l).
// k > 32: one CTA (8 warps) per row, warp w merges participants w, w + 8, ...; else one warp per row.
__device__ __forceinline__ __nv_bfloat162 gate_of(const Params& p, int b, int hp, int r, int lane) {
  return ldcg_bf2(p.qkv + (size_t)b * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + r) * 64 + 2 * lane);
}
__device__ __forceinline__ void finish_out(const Params& p, int b, int hp, int r, int lane, float c0, float c1, float dd,
                                           bool store, __nv_bfloat162 gt, float vs) {
  const float inv = vs / dd;
  c0 *= inv; c1 *= inv;
  const float rn = rsqrtf(warp_sum(c0 * c0 + c1 * c1) * (1.f / 64.f) + RMS_EPS);
  const float g0 = 1.f / (1.f + __expf(-__low2float(gt))), g1 = 1.f / (1.f + __expf(-__high2float(gt)));
  const __nv_bfloat162 res = __floats2bfloat162_rn(c0 * rn * g0, c1 * rn * g1);
  if (store) *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * (p.Hq * 64) + (16 * hp + r) * 64 + 2 * lane) = res;
  else asm volatile("" :: "r"(*reinterpret_cast<const uint32_t*>(&res)));
}
// k > 32: one CTA of 4 warps per row; warp w merges participants [w KW, w KW + KW) (KW = ceil(k / 4) <= 34): lane l
// loads the (m, l) of participants j0 + l (and j0 + l + 32), every lane the O words of all its warp's participants
// (one round trip), weights broadcast by shuffles; registers stay low so these CTAs fit beside the attention CTAs
// (1 per SM, 208 KB smem, 146 registers) and launch early (PDL)
__global__ void __launch_bounds__(128) dec_combine_big(const Params p, int k) {
  constexpr int KW = 34;
  __shared__ float wb[4][68];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hp = blockIdx.y;
  if (p.pdl == 1 && !p.cmbtrig) pdl_trigger();
  const int g = blockIdx.x, b = g >> 4, r = g & 15;
  const int kw = (k + 3) >> 2, j0 = warp * kw, jn = max(0, min(kw, k - j0));
  // gate and v_scale before the wait: the attention kernel triggers this grid only after its own qkv wait
  const __nv_bfloat162 gt = gate_of(p, b, hp, r, lane);
  const float vs = *p.v_scale;
  // pass 0 runs the whole path on whatever the buffers hold (no global store) while the attention grid is still
  // running, so that this code is in the instruction cache when the real pass starts (cold after the L2 flush)
  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  if (pass == 1) {
    pdl_wait();
    if (p.cmbtrig) pdl_trigger();   // late trigger: dependents only once the attention grid has completed
    if (p.dyn && blockIdx.x == 0 && blockIdx.y == 0)
      for (int i = tid; i < p.HP * p.B; i += blockDim.x) p.cnt[i] = 0;   // claim counters for the next call
  }
  const float* base = p.part_o + (((size_t)hp * p.B + b) * k) * 16 * 68 + r * 68;
  float2 ov[KW];
  #pragma unroll
  for (int j = 0; j < KW; ++j) {
    const int t = j0 + min(j, max(jn - 1, 0));
    ov[j] = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)t * 16 * 68) + lane) : make_float2(0.f, 0.f);
  }
  const int ta = j0 + min(lane, max(jn - 1, 0)), tb = j0 + min(lane + 32, max(jn - 1, 0));
  const float2 mla = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)ta * 16 * 68 + 64)) : make_float2(0.f, 1.f);
  const float2 mlb = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)tb * 16 * 68 + 64)) : make_float2(0.f, 1.f);
  const bool va = lane < jn, vb = lane + 32 < jn;
  float M = fmaxf(va ? mla.x : -INFINITY, vb ? mlb.x : -INFINITY);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float ea = ex2(mla.x - M), eb = ex2(mlb.x - M);
  const float wa = (va && mla.x != -INFINITY) ? ea : 0.f, wbb = (vb && mlb.x != -INFINITY) ? eb : 0.f;
  float den = wa * mla.y + wbb * mlb.y;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll
  for (int j = 0; j < KW; ++j) {
    const float w = __shfl_sync(0xffffffffu, j < 32 ? wa : wbb, j & 31);
    const float wj = j < jn ? w : 0.f;
    a0 = fmaf(wj, ov[j].x, a0); a1 = fmaf(wj, ov[j].y, a1);
  }
  wb[warp][2 * lane] = a0; wb[warp][2 * lane + 1] = a1;
  if (lane == 0) { wb[warp][64] = (jn > 0) ? M : -INFINITY; wb[warp][65] = den; }
  __syncthreads();
  if (warp == 0) {
    float MM = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) MM = fmaxf(MM, wb[w][64]);
    float c0 = 0.f, c1 = 0.f, dd = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float mw = wb[w][64];
      const float e = ex2(mw - MM);
      const float sc = (mw == -INFINITY) ? 0.f : e;
      c0 = fmaf(sc, wb[w][2 * lane], c0); c1 = fmaf(sc, wb[w][2 * lane + 1], c1); dd = fmaf(sc, wb[w][65], dd);
    }
    finish_out(p, b, hp, r, lane, c0, c1, dd, pass == 1, gt, vs);
  }
  __syncthreads();
  }
}

// k <= KMAX <= 32: one warp per row (8 rows per CTA); lane l loads the (m, l) of participant l
template <int KMAX>
__global__ void __launch_bounds__(256) dec_combine_small(const Params p, int k) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hp = blockIdx.y;
  if (p.pdl == 1 && !p.cmbtrig) pdl_trigger();
  const int g = blockIdx.x * (int)(blockDim.x >> 5) + warp;   // 8 or 4 warps per CTA
  if (g >= p.B * 16) { pdl_wait(); if (p.cmbtrig) pdl_trigger(); return; }
  const __nv_bfloat162 gt = gate_of(p, g >> 4, hp, g & 15, lane);
  const float vs = *p.v_scale;
  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {   // pass 0: instruction-cache warm-up (see dec_combine_big)
  if (pass == 1) {
    pdl_wait();
    if (p.cmbtrig) pdl_trigger();   // late trigger (see dec_combine_big)
    if (p.dyn && blockIdx.x == 0 && blockIdx.y == 0)
      for (int i = tid; i < p.HP * p.B; i += blockDim.x) p.cnt[i] = 0;   // claim counters for the next call
  }
  const int b = g >> 4, r = g & 15;
  const float* base = p.part_o + (((size_t)hp * p.B + b) * k) * 16 * 68 + r * 68;
  float2 ov[KMAX];
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) ov[j] = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)min(j, k - 1) * 16 * 68) + lane) : make_float2(0.f, 0.f);
  const float2 ml = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)min(lane, k - 1) * 16 * 68 + 64)) : make_float2(0.f, 1.f);
  const bool v = lane < k;
  float M = v ? ml.x : -INFINITY;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float e = ex2(ml.x - M);
  const float wl = (v && ml.x != -INFINITY) ? e : 0.f;
  float den = wl * ml.y;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) {
    const float w = __shfl_sync(0xffffffffu, wl, j);
    const float wj = j < k ? w : 0.f;
    a0 = fmaf(wj, ov[j].x, a0); a1 = fmaf(wj, ov[j].y, a1);
  }
  finish_out(p, b, hp, r, lane, a0, a1, den, pass == 1, gt, vs);
  }
}

// dec_combine_small for MODE 2 with cross-request stealing: k = home participants | (extra slots << 16); the
// extra partials [HP][B][xs][16][68] follow the home ones; an extra slot counts iff its row's m was written this
// launch (not -inf), unwritten ones are skipped NaN-safely and pass 1 re-arms the extra rows' m
template <int KMAX>
__global__ void __launch_bounds__(256) dec_combine_stl(const Params p, int k) {
  const int kh = k & 0xffff, xs = k >> 16;
  k = kh + xs;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hp = blockIdx.y;
  if (p.pdl == 1 && !p.cmbtrig) pdl_trigger();
  const int g = blockIdx.x * (int)(blockDim.x >> 5) + warp;   // 8 or 4 warps per CTA
  if (g >= p.B * 16) { pdl_wait(); if (p.cmbtrig) pdl_trigger(); return; }
  const __nv_bfloat162 gt = gate_of(p, g >> 4, hp, g & 15, lane);
  const float vs = *p.v_scale;
  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {   // pass 0: instruction-cache warm-up (see dec_combine_big)
  if (pass == 1) {
    pdl_wait();
    if (p.cmbtrig) pdl_trigger();   // late trigger (see dec_combine_big)
    if (p.dyn && blockIdx.x == 0 && blockIdx.y == 0)
      for (int i = tid; i < 2 * p.HP * p.B; i += blockDim.x) p.cnt[i] = 0;   // claim + reservation counters for the next call
  }
  const int b = g >> 4, r = g & 15;
  const float* base = p.part_o + (((size_t)hp * p.B + b) * kh) * 16 * 68 + r * 68;
  const float* bx = p.part_o + ((size_t)p.HP * p.B * kh + ((size_t)hp * p.B + b) * xs) * 16 * 68 + r * 68 - (size_t)kh * 16 * 68;
  float2 ov[KMAX];
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) {
    const int jj = min(j, k - 1);
    const float* pj = jj >= kh ? bx + (size_t)jj * 16 * 68 : base + (size_t)jj * 16 * 68;
    ov[j] = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(pj) + lane) : make_float2(0.f, 0.f);
  }
  const int jl = min(lane, k - 1);
  const float* pml = jl >= kh ? bx + (size_t)jl * 16 * 68 : base + (size_t)jl * 16 * 68;
  const float2 ml = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(pml + 64)) : make_float2(0.f, 1.f);
  const bool v = lane < k && (lane < kh || ml.x != -INFINITY);
  float M = v ? ml.x : -INFINITY;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float e = ex2(ml.x - M);
  const float wl = (v && ml.x != -INFINITY) ? e : 0.f;
  float den = wl != 0.f ? wl * ml.y : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) {
    const float w = __shfl_sync(0xffffffffu, wl, j);
    const float wj = j < k ? w : 0.f;
    if (wj == 0.f) continue;   // unwritten extra slots may hold anything (NaN)
    a0 = fmaf(wj, ov[j].x, a0); a1 = fmaf(wj, ov[j].y, a1);
  }
  finish_out(p, b, hp, r, lane, a0, a1, den, pass == 1, gt, vs);
  if (pass == 1 && lane >= kh && lane < k && ml.x != -INFINITY)   // re-arm this row of the extra slot
    *const_cast<float*>(pml + 64) = -INFINITY;
  }
}

// cluster kernel variants: 0 = 1 CTA/SM, 3 stages; 1 = 2 CTAs/SM, 1 stage; 2 = 3 CTAs/SM, 1 stage;
// 3 = 4 warps per CTA, 2 stages per warp, 3 CTAs/SM
static void* cl_func(int v) {
  if (v == 0) return (void*)dec_cluster_kernel<1, 3>;
  if (v == 1) return (void*)dec_cluster_kernel<2, 1>;
  if (v == 3) return (void*)dec_cluster_kernel<3, 2, 4>;
  return (void*)dec_cluster_kernel<3, 1>;
}
static int cl_smem(int v) { return v == 0 ? CLB<3>::SMEM : v == 3 ? CLB<2, 4>::SMEM : CLB<1>::SMEM; }
static int cl_threads(int v) { return v == 3 ? 128 : NTHR; }

}  // namespace dec
using namespace dec;

// co-resident clusters of size k for a variant (host query, cached by the caller)
int64_t dec_cluster_capacity(int64_t k, int64_t v) {
  const int smem = cl_smem((int)v);
  cudaFuncSetAttribute(cl_func((int)v), cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (k > 8) cudaFuncSetAttribute(cl_func((int)v), cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(k * 64), 1, 1);
  cfg.blockDim = dim3((unsigned)cl_threads((int)v), 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)k; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, cl_func((int)v), &cfg) != cudaSuccess) return 0;
  return n;
}

// clk > 0: sliding layers, clusters of clk CTAs (variant clv); clk < 0: full layers, dynamic claiming over -clk CTAs
// per request (clv extra stealing slots); clk == 0: the flattened attn_kernel
void dec_attn_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                  torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                  torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                  int64_t window, int64_t rope, int64_t G, double qk_log2, int64_t vt, int64_t clk, int64_t clv) {
  Params prm = {};
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.pt_stride = (int)page_table.size(1);
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.row_bytes = (int)(Hkv * 64);
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.part_o = part_o.data_ptr<float>();
  prm.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  prm.cnt = cnt.data_ptr<int>();
  prm.B = (int)B; prm.Hq = (int)Hq; prm.Hkv = (int)Hkv; prm.HP = (int)(Hkv / 2);
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.G = (int)G; prm.R = 16;
  prm.qk_log2 = (float)qk_log2;
  prm.vt = (int)vt;
  prm.dyn = clk < 0;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (clk > 0) {
    const int v = (int)clv;
    const int smem = cl_smem(v);
    void* fn = cl_func(v);
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (clk > 8) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    prm.kt = (int)clk | ((B == 1 ? 1 : 0) << 24);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)clk, (unsigned)prm.HP, (unsigned)B);   // (rank, head pair, request)
    cfg.blockDim = dim3((unsigned)cl_threads(v), 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = (unsigned)clk;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    void* args[1] = {(void*)&prm};
    cudaLaunchKernelExC(&cfg, fn, args);
    return;
  }
  if (clk < 0) {
    const int kk = (int)(-clk);
    const int xs = (B >= 2 && kk + (int)clv <= 16) ? (int)clv : 0;   // extra (stealing) partial slots per request
    void* fn = xs ? (void*)dec_dyn_kernel<true> : (void*)dec_dyn_kernel<false>;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN_SMEM);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)G, (unsigned)prm.HP, 1);
    cfg.blockDim = dim3(288, 1, 1);
    cfg.dynamicSmemBytes = DYN_SMEM;
    cfg.stream = stream;
    int kx = kk | (xs << 16);
    void* args[2] = {(void*)&prm, xs ? (void*)&kx : (void*)&kk};
    cudaLaunchKernelExC(&cfg, fn, args);
    // the combine: a PDL secondary of the attention kernel (resident early, waits in griddepcontrol.wait)
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3(kk > 32 ? (unsigned)(B * 16) : (unsigned)((B * 16 + 7) / 8), (unsigned)prm.HP, 1);
    c2.blockDim = dim3(kk > 32 ? 128 : 256, 1, 1);
    c2.dynamicSmemBytes = 0;
    c2.stream = stream;
    cudaLaunchAttribute a2[1];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a2[0].val.programmaticStreamSerializationAllowed = 1;
    c2.attrs = a2; c2.numAttrs = 1;
    if (xs && kk + xs <= 8) cudaLaunchKernelEx(&c2, dec_combine_stl<8>, prm, kx);
    else if (xs) cudaLaunchKernelEx(&c2, dec_combine_stl<16>, prm, kx);
    else if (kk > 32) cudaLaunchKernelEx(&c2, dec_combine_big, prm, kk);
    else if (kk > 8) cudaLaunchKernelEx(&c2, dec_combine_small<32>, prm, kk);
    else cudaLaunchKernelEx(&c2, dec_combine_small<8>, prm, kk);
    return;
  }
  const int smem = SMEM_HDR + NW * KC<1>::S * KC<1>::TOK * 256;
  cudaFuncSetAttribute(attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(prm.G, prm.HP, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchKernelEx(&cfg, attn_kernel<1>, prm);
}
// never launched: instantiated because without it the noinline helpers shared with attn_kernel<1> compile differently
template __global__ void dec::attn_kernel<8>(const Params p);
"""


CPP_SRC = r"""
#include <torch/extension.h>
int64_t dec_cluster_capacity(int64_t k, int64_t v);
void dec_attn_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                  torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                  torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                  int64_t window, int64_t rope, int64_t G, double qk_log2, int64_t vt, int64_t clk, int64_t clv);
"""


_MODULES = {}


def _load(name, cpp, cuda, functions):
    """Build (or load from the torch extension cache) one CUDA extension; sm_90a only."""
    mod = _MODULES.get(name)
    if mod is None:
        mod = _MODULES[name] = load_inline(
            name="okc_attn_c1400_" + name, cpp_sources=cpp, cuda_sources=cuda, functions=functions,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)
    return mod


def _ext():
    return _load("dec", CPP_SRC, CUDA_SRC, ["dec_attn_forward", "dec_cluster_capacity"])


_NSM = {}
_INVF = {}


def _num_sms(dev):
    key = str(dev)
    if key not in _NSM:
        _NSM[key] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _NSM[key]


def _inv_freq(theta, device):
    """RoPE inverse frequencies 1 / theta^(2i / 64), i < 32 (zeros without RoPE)."""
    key = (float(theta), str(device))
    if key not in _INVF:
        if theta:
            _INVF[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
        else:
            _INVF[key] = torch.zeros(32, dtype=torch.float32, device=device)
    return _INVF[key]


# ---- decode (q_len 1) dispatch: static, from shapes only ----
_WS = {}
_CLCAP = {}


def grid_size(B, HP, window, max_tokens, nsm):
    """Flattened split (attn_kernel): CTAs per KV-head pair, one 256-token chunk or more each."""
    cap = max(1, nsm // HP)
    if window:
        k = max(1, min(window // 256, cap // B)) if B <= cap else 1
        return max(1, min(cap, B * k))
    return max(1, min(cap, -(-(B * max_tokens) // 256)))


def cluster_k(B, HP, window):
    """Sliding layers: (k, variant): k CTAs per request = cluster size, grid B * k per head pair; the first kernel
    variant (fewest CTAs per SM, so most registers / stages) whose B * HP clusters of k are all co-resident (one wave).
    4-warp CTAs with 2 stages per warp (variant 3) first: equal or faster at every batch; clusters of 16 at batch 1."""
    k = max(1, min(8, window // 256))
    order = ([(16, 3)] if B * HP == 1 and window >= 16 * 128 else []) + ([(k, 3)] if k >= 4 else []) \
        + [(k, 0), (k, 1)] + [(kk, 1) for kk in (k // 2, k // 4) if kk >= 1] + [(k, 2)]
    for kk, v in order:
        if (kk, v) not in _CLCAP:
            _CLCAP[(kk, v)] = int(_ext().dec_cluster_capacity(kk, v))
        if B * HP <= _CLCAP[(kk, v)]:
            return kk, v
    return max(1, k // 4), 1


def split_k(B, HP, page_size, nsm):
    """Full layers: k CTAs per (request, head pair) with dynamic chunk claiming, all co-resident; 0 = the flattened
    attn_kernel. Above 32 (request, head pair) units the per-request split follows the LONGEST request / k (k <= 4:
    0.40-0.94x SGLang on log-normal mixed lengths) while the flattened split balances all tokens (>= 1.56x); the same
    at exactly 5 CTAs per request on paged caches (0.73-0.92x vs 1.39-1.82x at page 64)."""
    if B * HP > 32:
        return 0
    k = min(136, nsm // (B * HP))
    return 0 if (k == 5 and page_size > 1) else k


def _stl_slots(B, k):
    """Full layers, dynamic claiming: extra partial slots per request for CTAs that steal another request's chunks once
    their own are exhausted (combine participants k + xs <= 16). Only at k <= 4, where the per-request groups are
    coarse enough for stealing to pay."""
    if B < 2 or k > 4:
        return 0
    return min(4, 16 - k)


def boundary_cost(B, window, max_tokens, G):
    """Flattened split: virtual tokens charged per request, ~ the pipeline restart cost of a request boundary inside a
    CTA (full layers, B > 1, long ranges only)."""
    if B == 1 or window or B * max_tokens < 16 * G * 256:
        return 0
    return 2400

# Per-launch request capacity of every kernel here (per-CTA smem tables, per-request counters): MAXB = 256.
_LAUNCH_MAXB = 256


def _attn_chunks(fn, qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, batch, q_len,
                 num_q_heads, out, **kw):
    """batch > 256: attention is independent per request, so run chunks of <= 256 requests one after another, each
    writing its own rows of one output (views of the inputs; chunks of equal size share one workspace: every kernel
    leaves its workspace re-armed for the next launch)."""
    T = batch * q_len
    qkv = qkv.reshape(T, qkv.shape[-1])
    if out is None:
        out = torch.empty((T, num_q_heads * 64), dtype=torch.bfloat16, device=qkv.device)
    for b0 in range(0, batch, _LAUNCH_MAXB):
        b1 = min(batch, b0 + _LAUNCH_MAXB)
        t0, t1 = b0 * q_len, b1 * q_len
        fn(qkv[t0:t1], seq_lens[b0:b1], cache_loc[t0:t1], page_table[b0:b1], k_cache, v_cache, k_scale, v_scale,
           batch=b1 - b0, q_len=q_len, num_q_heads=num_q_heads, out=out[t0:t1], **kw)
    return out


def attn_decode(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, batch, q_len,
                num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, out=None):
    """Decode step (q_len 1). qkv bf16 [B, (2Hq+2Hkv)*64] (q | k | v | gate, before QK-norm); seq_lens int32 [B];
    cache_loc int64 [B]; page_table int32 [B, max_pages]; k/v_cache fp8 [pages, page, Hkv, 64] (written in place);
    k/v_scale float32 []. Returns bf16 [B, Hq*64] = rmsnorm(attn) * sigmoid(gate)."""
    if batch > _LAUNCH_MAXB:
        return _attn_chunks(attn_decode, qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale,
                            batch=batch, q_len=q_len, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                            page_size=page_size, window=window, rope_theta=rope_theta,
                            qk_scale_factor=qk_scale_factor, sm_scale=sm_scale, out=out)
    if b1d_usable(batch, num_q_heads, num_kv_heads, window, qkv.device):
        return b1_attn_decode1(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale,
                               num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, page_size=page_size, window=window,
                               rope_theta=rope_theta, qk_scale_factor=qk_scale_factor, sm_scale=sm_scale, out=out)
    ext = _ext()
    B, Hq, Hkv = batch, num_q_heads, num_kv_heads
    assert q_len == 1 and Hq == 8 * Hkv and Hkv % 2 == 0 and B <= 256
    dev = qkv.device
    nsm = _num_sms(dev)
    HP = Hkv // 2
    max_tokens = page_table.shape[1] * page_size
    G, clk, clv = grid_size(B, HP, window, max_tokens, nsm), 0, 0
    if window:   # clusters of clk CTAs
        clk, clv = cluster_k(B, HP, window)
        G = B * clk
    elif split_k(B, HP, page_size, nsm):   # dynamic claiming over -clk CTAs per request, clv stealing slots
        # (batch 1 never gets here: kernel_fn routes it to the keell0renz engine)
        ksplit = split_k(B, HP, page_size, nsm)
        clk, G, clv = -ksplit, B * ksplit, _stl_slots(B, ksplit)
    key = (str(dev), B, HP, G, clk, clv)
    ws = _WS.get(key)
    if ws is None and clk < 0:
        # partials [HP][B][k][16][68], every word the sentinel between calls; then the stealing slots' partials
        # [HP][B][xs][16][68] with their m words -inf (the combine re-arms what it consumed); claim + reservation
        # counters [2][HP][B]
        if clv:
            nh = HP * B * -clk
            w0 = torch.full((nh + HP * B * clv, 16, 68), -1, dtype=torch.int32, device=dev).view(torch.float32)
            w0[nh:, :, 64] = float("-inf")
        else:
            w0 = torch.full((HP, B, -clk, 16, 68), -1, dtype=torch.int32, device=dev).view(torch.float32)
        ws = (w0, torch.empty((1, 2), dtype=torch.float32, device=dev),
              torch.zeros((2 if clv else 1) * HP * B, dtype=torch.int32, device=dev))
        _WS[key] = ws
    if ws is None:
        # flattened split: partial words hold the sentinel 0xFFFFFFFF between calls (the kernel re-arms what it reads)
        ws = (torch.full((HP, G + B, 16, 64), -1, dtype=torch.int32, device=dev).view(torch.float32),
              torch.full((HP, G + B, 16, 2), -1, dtype=torch.int32, device=dev).view(torch.float32),
              torch.zeros(1, dtype=torch.int32, device=dev))
        _WS[key] = ws
    if out is None:
        out = torch.empty((B, Hq * 64), dtype=torch.bfloat16, device=dev)
    qk_log2 = sm_scale * qk_scale_factor * 1.4426950408889634
    ext.dec_attn_forward(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale,
                            _inv_freq(rope_theta, dev), out, ws[0], ws[1], ws[2], B, Hq, Hkv, page_size, window,
                            1 if rope_theta else 0, G, qk_log2, boundary_cost(B, window, max_tokens, G), clk, clv)
    return out


# ======== verify (q_len 8), general path: the w extension ========
# Warp-specialized wgmma kernel (loader warps + 2 consumer warpgroups, ping-pong softmax), the new tokens as a causal
# mini-tile. vkernel<0> / <4>: one cluster of KC <= 8 / <= 4 CTAs per request with a DSMEM push combine (in <4> the
# idle loader warps take combine rows too); <1> / <2>: flattened split over all requests' tokens (one / several
# requests) with phantom tokens at each request's start and a global combine; <2> stores P as E4M3 and runs the PV
# as an FP8 wgmma on a V^T the loaders transpose.
_W_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>

namespace wv {
#include <stddef.h>
#include <type_traits>
#define MAXB 256
#define RMS_EPS 1e-5f

struct Params {
  const __nv_bfloat16* qkv; int qkv_stride;
  const int* seq_lens;
  const int64_t* cache_loc;
  const int* page_table; int pt_stride;
  uint8_t* k_cache; uint8_t* v_cache; int row_bytes;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* part_o; float2* part_ml; int* cnt;
  int B, Hq, Hkv, HP, page_shift, window, rope, G;   // G CTAs per KV-head pair
  int KC;          // cluster size (CTAs per request) on the cluster path, 0 = flattened split-K path
  int xph;         // flattened path: phantom tokens at the start of every request's range
  float qk_log2;  // sm_scale * qk_scale_factor * log2(e)
  long long* trace;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}
// SS form: A = Q tile (smem descriptor, K-major, 128B swizzle), B = K rows (smem descriptor); _0 = first k-step (D = A B)
__device__ __forceinline__ void wgmma_qk128ss(float (&d)[16][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk128ss_z(float (&d)[16][4], uint64_t da, uint64_t db) {   // D = A B, "+f"
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss_0(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void fence_regs(float (&d)[2][4]) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
// PV with the row-sum column block: B = [V (64 dims) | ones (8)] (the ones atom at LBO from each k-step's V rows)
__device__ __forceinline__ void wgmma_pv72(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
// PV with an E4M3 P (registers) and B = [V^T (64 dims) | ones (8 rows)] K-major in smem (128B swizzle, SBO 1024)
__device__ __forceinline__ void wgmma_pv72e(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
// compiler-side fences on wgmma operand registers (CUTLASS warpgroup_fence_operand)
__device__ __forceinline__ void fence_regs(float (&d)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[9][4]) {
  #pragma unroll
  for (int i = 0; i < 9; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[16][4]) {
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void desc2(uint32_t saddr, uint32_t step, uint64_t& d0, uint64_t& d1) {
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step);
}
// 4 PV B descriptors (V rows base + 2048 ks, MN-major 128B swizzle) whose LBO (the next 64-column atom) is the ones block
__device__ __forceinline__ void desc4v(uint32_t vaddr, uint32_t ones, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3) {
  const uint32_t lo = ((vaddr & 0x3FFFFu) >> 4) | (((ones - vaddr) >> 4) << 16);
  const uint32_t step = 128u - (128u << 16);   // start += 2048 B, LBO -= 2048 B (fields never cross)
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step); d2 = hi | (lo + 2 * step); d3 = hi | (lo + 3 * step);
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// cos / sin of fl(pos * inv_freq) (fp32 product, as the reference), reduced mod 2 pi in double.
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}

#define VT 128             // tokens per tile
#define VD 4               // stages in the ring (FP8 K + V)
#define VD2 4              // MODE 2 (FP8 PV, flattened B >= 2): stages in the ring
#define VDM (VD > VD2 ? VD : VD2)   // mbarrier slots per ring (>= every instance's stage count)
#define NVB 2              // f16 V tiles (both heads, 128 tok x 256 B), double-buffered
#define NLDW 4             // loader warps (a 512-thread CTA would compile every role at 128 registers)
#define NLD (NLDW * 32)
#define VTHR (NLD + 256)   // + 2 consumer warpgroups (one per KV head of the pair)
#define NLDW2 8            // MODE 2: loader warps (setmaxnreg splits the register file between the roles)
#define LDREG 64           // MODE 2 with 8 loader warps: loader / consumer registers (256 x 64 + 256 x 192 = 65536)
#define CNREG (256 - LDREG)
#define RV 128             // partial rows per (unit, request): 8 tokens x 16 q-heads of a KV-head pair
#define VSTAGE (VT * 256)  // one stage: K [128 tok][128 B] + V [128 tok][128 B], 128B-swizzled rows
#define PD 4               // page-table prefetch distance (tiles), loader register ring
#define PDP 4              // MODE 2: page-table prefetch distance (tiles) of the cp.async smem ring
#define PRING (PDP + 2)    // MODE 2: ring slots (1 KB each: 8 warps x 32 lanes x 4 B)
#define VDC 3              // cluster instance: stages in the ring (frees 32 KB for the receive buffer)
#define RCVS 133           // receive slots: max over KC of KC x ceil(128 / KC)
#define VT8 9216           // FP8 PV: one head's V^T buffer: 64 dim rows + 8 ones rows (E4M3 1.0) of 128 B (128 keys)
#define LAZY8 0.75f        // FP8 P: lazy rescale threshold (log2 units): P <= 2^(8 + LAZY8) < 448 (E4M3 max)
#define LAZY 6.f           // lazy rescale threshold (log2 units): P <= 2^(8 + LAZY) in f16

#define CT(k) do { } while (0)
struct VHdr {
  int t0, t1, xph;   // xph: phantom tokens at the start of every request's range (flattened path)
  int pref[MAXB + 1];
  int lo[MAXB];
  int seq[MAXB];
  __align__(8) uint64_t rcv;          // cluster path: this CTA's combine rows received (tx bytes of all KC pushes)
  __align__(8) uint64_t full[VDM];    // the stage's K / V rows landed (NLD async cp.async arrivals)
  __align__(8) uint64_t kfree[VDM];   // consumers -> loaders: K of the stage read by both heads' QK (8 warp arrivals)
  __align__(8) uint64_t vready[NVB]; // loaders -> consumers: f16 V tile converted + fenced (NLD arrivals)
  __align__(8) uint64_t vfree[NVB];  // consumers -> loaders: f16 V tile read by both heads' PV (8 warp arrivals)
};
struct VCo {                          // per consumer warpgroup (KV head)
  __align__(16) float2 cs[8 * 32];    // cos / sin of the block's 8 positions x 32 pairs
  __align__(16) uint32_t gate[32 * 32];   // cluster path: this CTA's combine rows' gate values (half of them per WG)
};
#define VHDR_BYTES ((int)((sizeof(VHdr) + 127) & ~127))
#define VCO_BYTES ((int)((sizeof(VCo) + 127) & ~127))

__device__ __forceinline__ void mb_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
// non-blocking: has the phase with this parity completed? (acquire, like the wait)
__device__ __forceinline__ bool mb_test(uint32_t a, int ph) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mb_wait(uint32_t a, int ph) {
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
// arrive on the mbarrier when all of this thread's prior cp.async complete (the count was preset: .noinc)
// base + 16 * i in one IMAD.WIDE.U32 (the loader's per-copy global address)
__device__ __forceinline__ const uint8_t* madw16(uint32_t i, const uint8_t* base) {
  const uint8_t* r; asm("mad.wide.u32 %0, %1, 16, %2;" : "=l"(r) : "r"(i), "l"(base)); return r;
}
__device__ __forceinline__ void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// Q tile row r (SS-form A operand: 64 rows x 128 B, both heads side by side, 128B-swizzled): this thread writes dims
// 32 h .. 32 h + 31 of q-head qh of token row trow (block token j), RMS-normalized over the head (the other half is in
// lane ^ 1), RoPE'd (interleaved pairs, cs = the block's cos / sin table), rounded to E4M3.
__device__ __forceinline__ void q_row32(const Params& p, int trow, int qh, int j, int h, const float2* cs, uint32_t qt,
                                        int r, int hk) {
  const __nv_bfloat16* src = p.qkv + (size_t)trow * p.qkv_stride + qh * 64 + 32 * h;
  float x[32];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 u = __ldcg(reinterpret_cast<const uint4*>(src + 8 * i));   // PDL: the primary's output -> bypass L1
    const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = __low2float(v[k]); x[8 * i + 2 * k + 1] = __high2float(v[k]); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 32; ++k) x[k] *= rr;
  if (p.rope) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 c = cs[j * 32 + 16 * h + k];
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * c.x - x1 * c.y;
      x[2 * k + 1] = x0 * c.y + x1 * c.x;
    }
  }
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t a = qt + r * 128 + (((4 * hk + 2 * h + c) ^ (r & 7)) << 4);
    sts128(a, pack4(x[16 * c], x[16 * c + 1], x[16 * c + 2], x[16 * c + 3]),
           pack4(x[16 * c + 4], x[16 * c + 5], x[16 * c + 6], x[16 * c + 7]),
           pack4(x[16 * c + 8], x[16 * c + 9], x[16 * c + 10], x[16 * c + 11]),
           pack4(x[16 * c + 12], x[16 * c + 13], x[16 * c + 14], x[16 * c + 15]));
  }
}

template <int NT, bool F8P = false>
__device__ __forceinline__ void softmax_rows(float (&s)[NT][4], float qk_log2, float (&m)[2], float (&o)[9][4],
                                             int ho_id = -1, float* la = nullptr) {
  // row maxima by trees (depth log2(2 NT) instead of a 2 NT-long dependent chain)
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define TSTEP(W, OP) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = OP(t0[n], t0[n + (W)]); t1[n] = OP(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) TSTEP(8, fmaxf)
  if constexpr (NT >= 8) TSTEP(4, fmaxf)
  if constexpr (NT >= 4) TSTEP(2, fmaxf)
  if constexpr (NT >= 2) TSTEP(1, fmaxf)
  float mx0 = t0[0], mx1 = t1[0];
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  // lazy rescale (FA4): keep a stale row max until a row's max grew by more than LAZY (log2 units); P then reaches at
  // most 2^(8 + LAZY) < 65504 (f16), the row sums / O are fp32: same P precision, no overflow
  constexpr float LZ = F8P ? (LAZY8) : (LAZY);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + LZ) | (mn1 > m[1] + LZ))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }   // incl. the row sums
    if (la) { la[0] *= a0; la[1] *= a1; }   // the row sums already promoted to fp32
    m[0] = mn0; m[1] = mn1;
  }
  float b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  float b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
  #pragma unroll
  for (int n = 0; n < NT; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
#undef TSTEP
  // row sums: the PV wgmma's ones column block (O columns 64..71)
}

// Finish one output row (request b, row r = j*16 + local q-head) from merged sums (lane: dims 2l, 2l+1).
__device__ __forceinline__ uint32_t gate_ld(const Params& p, int hp, int b, int r, int lane) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  return __ldcg(reinterpret_cast<const unsigned int*>(
      p.qkv + ((size_t)b * 8 + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + 2 * lane));
}
__device__ __forceinline__ void finish_row(const Params& p, int hp, int b, int r, float a0, float a1, float den, int lane,
                                           uint32_t gu, float vsc) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  const size_t trow = (size_t)b * 8 + j;
  const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gu);
  const float inv = vsc * __frcp_rn(den);
  a0 *= inv; a1 *= inv;
  const float ss = warp_sum(a0 * a0 + a1 * a1);
  const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float g0 = __frcp_rn(1.f + __expf(-__low2float(gt))), g1 = __frcp_rn(1.f + __expf(-__high2float(gt)));
  *reinterpret_cast<__nv_bfloat162*>(p.out + trow * (p.Hq * 64) + qh * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rn * g0, a1 * rn * g1);
}

// segment of request b within this unit's range [t0, t1) of the batch-flattened token space
struct Seg { int seq, lo, pos_s, pos_e, ntile; };
__device__ __forceinline__ Seg seg_of(const VHdr& hd, int b, int t0, int t1) {
  Seg s;
  s.seq = hd.seq[b]; s.lo = hd.lo[b];
  s.pos_s = max(0, max(t0, hd.pref[b]) - hd.pref[b] - hd.xph) + s.lo;   // the first xph tokens of the range: phantom
  s.pos_e = max(0, min(t1, hd.pref[b + 1]) - hd.pref[b] - hd.xph) + s.lo;
  s.ntile = (max(0, min(s.pos_e, s.seq) - s.pos_s) + VT - 1) / VT;   // gathered tiles: positions < seq only
  return s;
}

template <int MODE>   // 0: per-request clusters (KC >= 1), 1: flattened, one request, 2: flattened, B >= 2
__global__ void __launch_bounds__(MODE == 2 ? NLDW2 * 32 + 256 : VTHR, 1) vkernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  VHdr& hd = *reinterpret_cast<VHdr*>(dsm);
  const uint32_t hdb = smem_u32(&hd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t d0 = smem_u32(dsm);
  constexpr int VDK = (MODE == 0 || MODE == 4) ? VDC : (MODE == 2 ? VD2 : VD);   // stages of this instance
  constexpr int VCOB = (MODE == 2) ? 2048 : VCO_BYTES;   // per-head scratch (MODE 2: the RoPE table only, no gates)
  constexpr int NLDWK = (MODE == 2) ? NLDW2 : NLDW, NLDK = NLDWK * 32;   // loader warps / threads of this instance
  constexpr int RPW = VT / NLDWK, GPW = RPW / 16;   // rows and 16-key groups per loader warp per tile
  constexpr bool PTR = (MODE == 2);   // page-table entries through the cp.async smem ring
  constexpr bool F8 = (MODE == 2);   // FP8 PV (E4M3 P, V^T transposed by the loaders)
  const uint32_t qt = (d0 + VHDR_BYTES + 2 * VCOB + 1023) & ~1023u;   // Q tile [64 rows][128 B] (both heads)
  const uint32_t st0 = qt + 64 * 128;                                       // stage ring (1024-aligned)
  const uint32_t v16b = st0 + VDK * VSTAGE;   // NVB f16 V buffers, each [head][128 tok][128 B]
  const uint32_t knew = v16b + (F8 ? NVB * 2 * VT8 : NVB * 2 * VT * 128);   // new tokens: K FP8 [16][128 B] (both heads), then f16 V per head
  const uint32_t ones = knew + 3 * 2048;              // 16 rows x 128 B of f16 1.0: the PV B operand's columns 64..71
  const uint32_t recvo = ones + 2048, recvml = recvo + RCVS * 256;   // cluster path: [KC][RPM] O rows / (m, l)
  const int c = blockIdx.x, hp = blockIdx.y, B = p.B, U = p.G;
  const int sh = p.page_shift;

  const int KC = (MODE == 0 || MODE == 4) ? max(p.KC, 1) : 0;   // compile-time zero / non-zero per instance
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may launch (PDL)

  if (KC) {
    // cluster path: request b = blockIdx.x / KC, part = cluster rank; tile-aligned parts of [lo, seq + 8)
    if (warp == 0 && lane == 0) {
      const int b = blockIdx.x / KC, part = blockIdx.x % KC;
      const int seq = p.seq_lens[b];
      const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
      const int n = seq + 8 - lo, nm = seq - lo, T = (nm + VT - 1) / VT;   // gathered tiles cover [lo, seq)
      hd.lo[b] = lo; hd.seq[b] = seq; hd.pref[b] = 0; hd.pref[b + 1] = n; hd.xph = 0;
      // T tiles over KC parts, the T % KC spare tiles on the FIRST parts: the last part also runs the new tokens
      const int q0 = T / KC, r0 = T % KC;
      hd.t0 = min(nm, (part * q0 + min(part, r0)) * VT);
      hd.t1 = (part == KC - 1) ? n : min(nm, ((part + 1) * q0 + min(part + 1, r0)) * VT);
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      mb_init((hdb + (uint32_t)offsetof(VHdr, rcv)), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      {   // every source pushes this CTA's rows [rb, re): KC x rows x (256 + 8) bytes
        const int rows = (part + 1) * RV / KC - part * RV / KC;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(hdb + (uint32_t)offsetof(VHdr, rcv)),
                     "r"(KC * rows * 264) : "memory");
      }
    }
  } else if (warp == 0) {
    const int xph = (MODE == 2) ? p.xph : 0;   // phantom tokens per request (host: shapes only)
    if (lane == 0) hd.xph = xph;
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
        n = seq + 8 - lo + xph;
        hd.lo[b] = lo; hd.seq[b] = seq;
      }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) hd.pref[b + 1] = run + x;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) {
      hd.pref[0] = 0;
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  __syncthreads();
  if (KC) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // receive mbarriers initialized
  const int N = KC ? 0 : hd.pref[B];
  const bool dense = N >= U;
  const int t0 = KC ? hd.t0 : (int)((long long)c * N / U), t1 = KC ? hd.t1 : (int)((long long)(c + 1) * N / U);
  int bfirst = KC ? (int)(blockIdx.x / KC) : 0;
  if (!KC && t0 < t1) { while (hd.pref[bfirst + 1] <= t0) ++bfirst; }

  if (warp < NLDWK) {
    // ============================ loaders ============================
    if constexpr (MODE == 2 && NLDW2 == 8) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(LDREG));
    // per-thread copy bases: this lane's 16 B chunk (lane & 7) of a row; row offsets in 16 B units (< 2^32: caches up to 64 GB)
    const uint8_t* kb16 = p.k_cache + (lane & 7) * 16;
    const uint8_t* vb16 = p.v_cache + (lane & 7) * 16;
    const uint32_t rb16 = (uint32_t)p.row_bytes >> 4, hp8 = (uint32_t)hp * 8u;
    const long long dkv = (long long)(p.v_cache - p.k_cache);
    // FP8 PV transpose roles: LDSM.T source row (key 16 g + 8 (mi & 1) + rr, chunk 2 warp + (mi >> 1)); STSM destination
    // row (matrix mi, row c: dim nrow of head warp >> 1); PRMT selectors by the data role (row cd = lane >> 2)
    // (each warp: its own key rows 32 warp .. + 31 = 16-key groups 2 warp + gg; all 4 chunk pairs cp of both heads)
    const int tmi = lane >> 3, trr = lane & 7, tcd = lane >> 2;
    uint32_t tsrc[GPW], tgx[GPW];
    // source row: key 16 g + 8 (mi & 1) + rr of the stage's V half; chunk 2 cp + (mi >> 1) at swizzled slot chunk ^ rr:
    // ((2 cp + x) ^ rr) << 4 = ((2 cp) << 4) ^ tsw with tsw = ((x ^ rr) << 4) (x = mi >> 1; 2 cp even)
    const uint32_t tsw = (uint32_t)(((tmi >> 1) ^ trr) << 4);
    const int nrow = 16 * (tmi >> 1) + 2 * trr + (((trr >> 2) ^ tmi) & 1);   // + 32 (cp & 1): the dim row
    const uint32_t tdst = (uint32_t)(nrow * 128), tn7 = (uint32_t)(nrow & 7) << 4;
    #pragma unroll
    for (int gg = 0; gg < GPW; ++gg) {
      const int g = GPW * warp + gg;
      tsrc[gg] = (uint32_t)((16 * g + 8 * (tmi & 1) + trr) * 128);
      tgx[gg] = ((uint32_t)g << 4) ^ tn7;
    }
    const uint32_t selA = tcd < 4 ? 0x6420u : 0x7531u, selB = tcd < 4 ? 0x7531u : 0x6420u;
    if (t0 < t1) {
      int tg = 0;   // global tile counter (stage / phase)
      auto convert = [&](int t) {   // global tile t of the unit
          const int s = t % (unsigned)VDK, vb = t % (unsigned)NVB;
          mb_wait((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);                       // every loader's rows landed
          if (t >= NVB) mb_wait((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(vb)), ((t / (unsigned)NVB) + 1) & 1); // PV of tile t - NVB done
          const uint32_t vst = st0 + s * VSTAGE + VT * 128, vdst = v16b + vb * (2 * VT * 128);
          if constexpr (F8) {
            // V^T of both heads (K-major, 128B swizzle): row n = dim, the 16 B chunk g of a row = keys 16 g .. 16 g + 15
            // in the order kk = 4 q + 2 h + b <-> key 8 h + 2 q + b (the S accumulator's order of thread q's keys);
            // per (16-key group, 32 dims): one LDSM.T, 4 PRMT, one STSM (4 x 8 rows of 16 B, bank-conflict free).
            // A warp transposes only the 32 key rows it gathered itself (groups 2 warp, 2 warp + 1): its own program order
            // then keeps these reads before its next cp.async into the stage (issue(t + VD) waits only for kfree).
            const uint32_t vtb = v16b + vb * (2 * VT8) + tdst;
            #pragma unroll
            for (int gg = 0; gg < GPW; ++gg) {
              #pragma unroll
              for (int cp = 0; cp < 4; ++cp) {   // chunks 2 cp, 2 cp + 1 = head cp >> 1, dims 32 (cp & 1) .. + 31
                uint32_t r0, r1, r2, r3;
                ldsm4t(vst + tsrc[gg] + (((uint32_t)(2 * cp) << 4) ^ tsw), r0, r1, r2, r3);
                const uint32_t w0 = prmt(r0, r1, selA), w1 = prmt(r0, r1, selB);
                const uint32_t w2 = prmt(r2, r3, selA), w3 = prmt(r2, r3, selB);
                stsm4((vtb + (uint32_t)((cp >> 1) * VT8 + (cp & 1) * 32 * 128)) | tgx[gg], w0, w1, w2, w3);
              }
            }
          } else {
          // thread: token row tau = tid (0..127), both heads: 8 x 16 B in, 16 x 16 B out
          const int tau = tid;
          #pragma unroll
          for (int ch = 0; ch < 8; ++ch) {
            const uint4 x = lds128(vst + tau * 128 + ((ch ^ (tau & 7)) << 4));   // lanes hit 8 distinct banks
            uint32_t w[8];
            e4m3x4_f16(x.x, w[0], w[1]); e4m3x4_f16(x.y, w[2], w[3]);
            e4m3x4_f16(x.z, w[4], w[5]); e4m3x4_f16(x.w, w[6], w[7]);
            const int hh = ch >> 2, i = ch & 3;     // head, 16-dim chunk of the head
            const uint32_t d = vdst + hh * (VT * 128) + tau * 128;
            sts128(d + (((2 * i) ^ (tau & 7)) << 4), w[0], w[1], w[2], w[3]);
            sts128(d + (((2 * i + 1) ^ (tau & 7)) << 4), w[4], w[5], w[6], w[7]);
          }
          }
          fence_async();                           // f16 V (generic stores) -> visible to the PV wgmma (async proxy)
          mb_arrive((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)));
        };
      constexpr int LA = VDK - 1;   // the conversion runs LA tiles behind the issue, across segment boundaries
      for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
        const Seg sg = seg_of(hd, b, t0, t1);
        const int* ptb = p.page_table + (size_t)b * p.pt_stride;
        // page-table entries: lane holds the entry of row 32 warp + lane of tile it + d (register ring)
        auto ld_pt = [&](int it) -> int {
          const int pos = sg.pos_s + it * VT + RPW * warp + (lane & (RPW - 1));
          return pos < sg.pos_e ? __ldg(ptb + (pos >> sh)) : 0;
        };
        // issue tile it (LA = VDK - 1 tiles ahead of the conversion), convert tile it - LA
        auto issue = [&](int it, int e_pt) {
          const int t = tg + it, s = t % (unsigned)VDK;
          if (t >= VDK) mb_wait((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), ((t / (unsigned)VDK) + 1) & 1);   // both heads' QK of tile t - VDK done
          const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
          const int tp = sg.pos_s + it * VT;
          // this lane's row (32 warp + lane) -> its cache offset in 16 B units, once per tile; the issuing lanes fetch
          // it by shuffle and form each address with one wide multiply-add (no per-copy 64-bit address math)
          const int pl = tp + RPW * warp + (lane & (RPW - 1));
          const uint32_t o16 = (uint32_t)((e_pt << sh) + (pl & ((1 << sh) - 1))) * rb16 + hp8;
          const int lim = min(sg.pos_e, sg.seq) - (tp + RPW * warp + (lane >> 3));   // row 4u + (lane >> 3) valid iff 4u < lim
          #pragma unroll
          for (int u = 0; u < RPW / 4; ++u) {
            const int r = RPW * warp + 4 * u + (lane >> 3), ch = lane & 7;
            const uint32_t e16 = __shfl_sync(0xffffffffu, o16, 4 * u + (lane >> 3));
            const int nb = (4 * u < lim) ? 16 : 0;   // beyond the segment / new tokens (consumers' mini-tile): zero-fill
            const uint32_t off = r * 128 + ((ch ^ (r & 7)) << 4);
            const uint8_t* ka = madw16(e16, kb16);   // one IMAD.WIDE.U32
            const uint8_t* va; asm("add.s64 %0, %1, %2;" : "=l"(va) : "l"(ka), "l"(dkv));   // V row = K row + (v - k)
            cp_async16(kst + off, ka, nb);
            cp_async16(vst + off, va, nb);
          }
          cp_arrive(__shfl_sync(0xffffffffu, hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s), 0));
        };
        if constexpr (PTR) {
          // ring slot = (global tile) % PRING, 1 KB: [warp][lane] entries; every lane fetches and reads back its own entry
          // (lanes >= RPW duplicate lanes 0..RPW-1), so cp.async.wait_group alone makes it visible to that lane
          const uint32_t ptw = recvo + (uint32_t)(warp * 32 + lane) * 4u;
          auto pt_cp = [&](int it) {   // one commit group per call: this lane's entry of tile it (if a real row)
            const int pos = sg.pos_s + it * VT + RPW * warp + (lane & (RPW - 1));
            if (it < sg.ntile && pos < sg.pos_e)
              cp_async4(ptw + (uint32_t)(((tg + it) % PRING) * 1024), ptb + (pos >> sh), 4);
            cp_commit();
          };
          #pragma unroll 1
          for (int d = 0; d < PDP; ++d) pt_cp(d);
          #pragma unroll 1
          for (int i = 0; i < sg.ntile; ++i) {
            cp_wait<PDP - 1>();   // the group of tile i's entry (and older: the gathers of tile i - PDP) completed
            int e_pt;
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(e_pt) : "r"(ptw + (uint32_t)(((tg + i) % PRING) * 1024)) : "memory");
            issue(i, e_pt);
            pt_cp(i + PDP);
            if (tg + i >= LA) convert(tg + i - LA);
          }
        } else {
        int ptr[PD];   // ptr[k] = this lane's page-table entry of tile i + k (rotated every step)
        #pragma unroll
        for (int d = 0; d < PD; ++d) ptr[d] = ld_pt(d);
        // step i: issue tile i, then convert global tile tg + i - LA (possibly the previous segment's)
        #pragma unroll 1
        for (int i = 0; i < sg.ntile; ++i) {
          issue(i, ptr[0]);
          #pragma unroll
          for (int d = 0; d < PD - 1; ++d) ptr[d] = ptr[d + 1];
          ptr[PD - 1] = ld_pt(i + PD);
          if (tg + i >= LA) convert(tg + i - LA);
        }
        }
        tg += sg.ntile;
      }
      for (int g = max(tg - LA, 0); g < tg; ++g) convert(g);   // the unit's last LA tiles
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    if (KC) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // (completes the start barrier)
    if (MODE == 4) {   // the loader warps take combine rows ri = 8 + warp + 12 j of this CTA's part
      asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: the gates are read from qkv
      const int b = blockIdx.x / KC, part = blockIdx.x % KC, RPM = (RV + KC - 1) / KC;
      const int rb = part * RV / KC, re = (part + 1) * RV / KC;
      const float vsc = *p.v_scale;
      uint32_t gq[6];   // KC >= 2: at most 64 rows -> at most 6 per warp
      #pragma unroll
      for (int j = 0; j < 6; ++j) { const int ri = 8 + warp + 12 * j; gq[j] = (rb + ri < re) ? gate_ld(p, hp, b, rb + ri, lane) : 0u; }
      mb_wait((hdb + (uint32_t)offsetof(VHdr, rcv)), 0);   // all KC sources' rows for this CTA landed
      #pragma unroll 1
      for (int j = 0; j < 6; ++j) {
        const int ri = 8 + warp + 12 * j, r = rb + ri;
        if (r >= re) break;
        const uint32_t gu = j == 0 ? gq[0] : j == 1 ? gq[1] : j == 2 ? gq[2] : j == 3 ? gq[3] : j == 4 ? gq[4] : gq[5];
        float mk[4], lk[4], ox[4], oy[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          mk[k] = -INFINITY; lk[k] = 0.f; ox[k] = oy[k] = 0.f;
          if (k < KC) {
            const uint32_t so = (uint32_t)(k * RPM + ri);
            asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
            asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ox[k]), "=f"(oy[k]) : "r"(recvo + so * 256u + 8 * lane));
          }
        }
        float M = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 4; ++k) M = fmaxf(M, mk[k]);
        float a0 = 0.f, a1 = 0.f, den = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float w = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - M);
          a0 += w * ox[k]; a1 += w * oy[k]; den += w * lk[k];
        }
        finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
      }
    }
    return;
  }

  // ============================ consumers ============================
  if constexpr (MODE == 2 && NLDW2 == 8) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CNREG));
  const int ct = tid - NLDK;             // 0..255
  // KV head, thread / warp within the warpgroup; hk / cw broadcast so that ptxas knows they are warp-uniform (the
  // wgmma descriptors derived from them then live in uniform registers: no R2UR + 13-cycle stall per wgmma)
  const int hk = __shfl_sync(0xffffffffu, ct >> 7, 0), wt = ct & 127, cw = __shfl_sync(0xffffffffu, wt >> 5, 0);
  // the ones block of the PV B operand (each warpgroup writes all of it, identical values; made visible to the async
  // proxy by the Q-tile fence + barrier before any wgmma)
  sts128(ones + 16 * wt, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
  if (F8)   // rows 64..71 of this head's two V^T buffers: E4M3 1.0 (the PV's row-sum columns)
    sts128(v16b + ((wt >> 6) * 2 + hk) * VT8 + 8192 + 16 * (wt & 63), 0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  const int g = lane >> 2, q = lane & 3;
  VCo& co = *reinterpret_cast<VCo*>(dsm + VHDR_BYTES + hk * VCOB);
  const int wgbar = 3 + hk;              // named barrier of this consumer warpgroup
  const float qk_log2 = p.qk_log2 * (*p.k_scale);
  const float vsc = *p.v_scale;
  // softmax ping-pong: head hk waits on barrier 5 + hk for its turn; the other head releases it after its own softmax
  int ntot = 0;   // tiles of this unit (both heads see the same sequence)
  if (t0 < t1) {
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) ntot += seg_of(hd, b, t0, t1).ntile;
  }
  if (hk == 1 && ntot > 0) nbar_arrive(5, 256);
  asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: qkv (the primary's output) is complete and visible
  if (KC) {   // gate values of this CTA's combine rows -> smem (row i of the CTA: WG i & 1, slot i >> 1)
    const int bq = blockIdx.x / KC, part = blockIdx.x % KC;
    const int rb = part * RV / KC, re = (part + 1) * RV / KC;
    uint32_t gv[8];   // all loads first (one DRAM round trip), then the stores
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = hk + 2 * (wt >> 5) + 8 * k;
      gv[k] = (rb + i < re) ? gate_ld(p, hp, bq, rb + i, lane) : 0u;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = hk + 2 * (wt >> 5) + 8 * k;
      if (rb + i < re) co.gate[(i >> 1) * 32 + lane] = gv[k];
    }
  }
  const uint32_t vnew = knew + 2048 + hk * 2048;   // this head's f16 V rows of the new tokens [16][128 B]
  float o[9][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};   // o[8]: row sums (ones columns)
  float lacc[2] = {0.f, 0.f};   // FP8 PV: row sums promoted to fp32 each tile
  #pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  if (t0 < t1 || KC) {
    int tg = 0;
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
      const Seg sg = seg_of(hd, b, t0, t1);
      const int segid = c + b;
      float* po = p.part_o + ((size_t)hp * (U + B) + segid) * RV * 64;
      float2* pml = p.part_ml + ((size_t)hp * (U + B) + segid) * RV;
      const int j0 = max(sg.pos_s, sg.seq) - sg.seq, j1 = min(sg.pos_e, sg.seq + 8) - sg.seq;
      // RoPE table and Q fragments of this KV head (stored in A-fragment order, reloaded every tile)
      if (p.rope) {
        for (int t = wt; t < 256; t += 128) co.cs[t] = rope_cs(sg.seq + (t >> 5), p.inv_freq[t & 31]);
      }
      nbar(wgbar, 128);
      if (j1 > j0) {
        // this head's new rows: thread = (token j = wt >> 4, dims 4 (wt & 15) .. + 3); cache + smem mini-tile
        const int j = wt >> 4, d4 = 4 * (wt & 15), kvh = 2 * hp + hk;
        const bool act = j >= j0 && j < j1;
        const int trow = b * 8 + j;
        const __nv_bfloat16* base = p.qkv + (size_t)trow * p.qkv_stride;
        uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
        int64_t crow = 0;
        if (act) {
          kk = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + kvh) * 64 + d4));          // PDL: bypass L1
          vv = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + p.Hkv + kvh) * 64 + d4));
          crow = p.cache_loc[trow];
        }
        const float ks = *p.k_scale, vs = *p.v_scale;
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
        x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
        if (p.rope) {
          const float2 c0 = co.cs[j * 32 + 2 * (wt & 15)], c1 = co.cs[j * 32 + 2 * (wt & 15) + 1];
          const float y0 = x0 * c0.x - x1 * c0.y, y1 = x0 * c0.y + x1 * c0.x;
          const float y2 = x2 * c1.x - x3 * c1.y, y3 = x2 * c1.y + x3 * c1.x;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        uint32_t kb = pack4(x0 / ks, x1 / ks, x2 / ks, x3 / ks);
        uint32_t vb = pack4(__low2float(v2[0]) / vs, __high2float(v2[0]) / vs, __low2float(v2[1]) / vs,
                            __high2float(v2[1]) / vs);
        if (act) {
          *reinterpret_cast<uint32_t*>(p.k_cache + crow * p.row_bytes + kvh * 64 + d4) = kb;
          *reinterpret_cast<uint32_t*>(p.v_cache + crow * p.row_bytes + kvh * 64 + d4) = vb;
        } else {
          kb = 0u; vb = 0u;
        }
        uint32_t vlo, vhi;
        e4m3x4_f16(vb, vlo, vhi);
        {
          const int kbyte = 64 * hk + d4, vbyte = 2 * d4;
          const uint32_t ka = knew + j * 128 + (((kbyte >> 4) ^ (j & 7)) << 4) + (kbyte & 15);
          const uint32_t kz = knew + (8 + j) * 128 + (((kbyte >> 4) ^ ((8 + j) & 7)) << 4) + (kbyte & 15);
          const uint32_t va = vnew + j * 128 + (((vbyte >> 4) ^ (j & 7)) << 4) + (vbyte & 15);
          const uint32_t vz = vnew + (8 + j) * 128 + (((vbyte >> 4) ^ ((8 + j) & 7)) << 4) + (vbyte & 15);
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(kz), "r"(0u) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(vz), "r"(0u), "r"(0u) : "memory");
        }
        fence_async();   // the mini-tile's smem -> visible to this warpgroup's wgmma (after the barrier below)
      }
      {
        // Q tile rows: M-row r = 16 w + 8 u + g' <-> (token 2 w + u, q-head g'); thread wt: row wt >> 1, half wt & 1
        const int r = wt >> 1, jq = 2 * (r >> 4) + ((r >> 3) & 1);
        q_row32(p, b * 8 + jq, 16 * hp + 8 * hk + (r & 7), jq, wt & 1, co.cs, qt, r, hk);
        fence_async();       // generic-proxy Q stores -> visible to the async proxy (wgmma) after the barrier
        nbar(wgbar, 128);    // the whole Q tile written before any of this warpgroup's wgmmas read it
      }
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f; lacc[0] = lacc[1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      uint32_t ap[F8 ? 4 : 8][4];
      #pragma unroll
      for (int i = 0; i < (F8 ? 4 : 8); ++i) ap[i][0] = ap[i][1] = ap[i][2] = ap[i][3] = 0u;
      const int qp0 = sg.seq + 2 * cw, qp1 = qp0 + 1;
      const int tgu = __shfl_sync(0xffffffffu, tg, 0), ntu = __shfl_sync(0xffffffffu, sg.ntile, 0);   // warp-uniform
      float sc[16][4];
      #pragma unroll
      for (int i = 0; i < 16; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
      bool full_ok = false;   // full(t) already seen complete by the early test during softmax(t - 1)
      #pragma unroll 1
      for (int it = 0; it < ntu; ++it) {
        const int t = tgu + it, s = t % (unsigned)VDK;
        if (!full_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);
        fence_async();   // the cp.async writes (generic proxy) -> visible to this thread's wgmma (async proxy)
        const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
        uint64_t kd0, kd1, qd0, qd1;
        desc2(kst + 64 * hk, 2, kd0, kd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        // QK(t) goes out while PV(t - 1) may still run (S, P and O stay in distinct registers); one wait for both
        fence_regs(sc);
        wgmma_fence();
        wgmma_qk128ss_z(sc, qd0, kd0);
        wgmma_qk128ss(sc, qd1, kd1);
        wgmma_commit();
        wgmma_wait<0>();    // QK(t) done, and PV(t - 1) before it: ap / its f16 V buffer are free
        fence_regs(sc); fence_regs(o); fence_regs(ap);
        if constexpr (F8) {   // PV(t - 1) retired: its row sums -> fp32 (the tensor core's FP8 sums keep ~14 bits)
          lacc[0] += o[8][0]; lacc[1] += o[8][2];
          o[8][0] = o[8][1] = o[8][2] = o[8][3] = 0.f;
        }
        if (it > 0) {
          __syncwarp();
          if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((t - 1) % (unsigned)NVB)));
        }
        const int vb0 = t % (unsigned)NVB;
        const bool v_ok = mb_test((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb0)), (t / (unsigned)NVB) & 1);
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)));   // this warp's QK read of the stage's K is done
        const int tp = sg.pos_s + it * VT;
        const bool edge = (tp + VT > sg.pos_e) || (tp + VT > sg.seq) || (p.window && tp < sg.lo + 8);
        if (edge) {
          // gathered keys are < seq <= every query position: only the column bound (segment end / seq) and, on the
          // request's first tile, the window start (first n8 block only) can mask
          const int base = tp + 2 * q;
          const int H = min(sg.pos_e, sg.seq) - base;      // column c = 8 nt + e valid iff c < H
          #pragma unroll
          for (int nt = 0; nt < 16; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (8 * nt + e >= H) { sc[nt][e] = -INFINITY; sc[nt][2 + e] = -INFINITY; }
            }
          }
          if (p.window && tp < sg.lo + 8) {
            const int L0 = sg.seq - p.window + 1 + 2 * cw - base;   // row g: c >= L0; row g+8: c >= L0 + 1
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (e < L0) sc[0][e] = -INFINITY;
              if (e < L0 + 1) sc[0][2 + e] = -INFINITY;
            }
          }
        }
        nbar(5 + hk, 256);                      // my turn (the other head finished its previous softmax)
        {
          const int tn = t + 1;
          full_ok = (it + 1 < ntu) &&
                    mb_test((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(tn % (unsigned)VDK)), (tn / (unsigned)VDK) & 1);
        }
        softmax_rows<16, F8>(sc, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        if (hk == 0 || tg + it + 1 < ntot) nbar_arrive(6 - hk, 256);   // hand over (head 1: not after the last tile)
        const int vb = t % (unsigned)NVB;
        if constexpr (F8) {
          // k-step j (keys 32 j .. 32 j + 31): a0 = row g, kk 4q..4q+3 <-> keys 32 j + {2q, 2q+1, 8+2q, 9+2q} = S blocks
          // 4j / 4j+1 (cols 2q, 2q+1); a1 = row g+8; a2 / a3 = keys + 16 (blocks 4j+2 / 4j+3); E4M3 (P <= 2^8.75)
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            ap[j][0] = pack4(sc[4 * j][0], sc[4 * j][1], sc[4 * j + 1][0], sc[4 * j + 1][1]);
            ap[j][1] = pack4(sc[4 * j][2], sc[4 * j][3], sc[4 * j + 1][2], sc[4 * j + 1][3]);
            ap[j][2] = pack4(sc[4 * j + 2][0], sc[4 * j + 2][1], sc[4 * j + 3][0], sc[4 * j + 3][1]);
            ap[j][3] = pack4(sc[4 * j + 2][2], sc[4 * j + 2][3], sc[4 * j + 3][2], sc[4 * j + 3][3]);
          }
          const uint32_t vt = v16b + vb * (2 * VT8) + hk * VT8;
          uint64_t vd[4];
          desc2(vt, 2, vd[0], vd[1]);
          desc2(vt + 64, 2, vd[2], vd[3]);
          if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);   // the loaders transposed this tile's V
          fence_regs(o); fence_regs(ap);
          wgmma_fence();
          #pragma unroll
          for (int j = 0; j < 4; ++j) wgmma_pv72e(o, ap[j][0], ap[j][1], ap[j][2], ap[j][3], vd[j]);
        } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          ap[ks][0] = pack_h2(sc[2 * ks][0], sc[2 * ks][1]);
          ap[ks][1] = pack_h2(sc[2 * ks][2], sc[2 * ks][3]);
          ap[ks][2] = pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]);
          ap[ks][3] = pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3]);
        }
        const uint32_t v16 = v16b + vb * (2 * VT * 128) + hk * (VT * 128);
        uint64_t vd[8];
        desc4v(v16, ones, vd[0], vd[1], vd[2], vd[3]);
        desc4v(v16 + 4 * 2048, ones, vd[4], vd[5], vd[6], vd[7]);
        if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);   // the loaders converted this tile's V
        fence_regs(o); fence_regs(ap);
        wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) wgmma_pv72(o, ap[ks][0], ap[ks][1], ap[ks][2], ap[ks][3], vd[ks]);
        }
        wgmma_commit();
        fence_regs(o);
      }
      wgmma_wait<0>();
      fence_regs(o); fence_regs(ap);
      if (sg.ntile > 0) {
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((tg + sg.ntile - 1) % (unsigned)NVB)));
      }
      if (j1 > j0) {
        // ---- the block's new tokens j0 .. j1-1 (causal) from the smem mini-tile ----
        nbar(wgbar, 128);   // every thread's new rows are in smem (each fenced its own stores)
        uint64_t nd0, nd1, qd0, qd1, vn0, vn1, vn2, vn3;
        desc2(knew + 64 * hk, 2, nd0, nd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        desc4v(vnew, ones, vn0, vn1, vn2, vn3);
        float sn[2][4];
        fence_regs(o);
        wgmma_fence();
        wgmma_qk16ss_0(sn, qd0, nd0);
        wgmma_qk16ss(sn, qd1, nd1);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(sn);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int jp = 8 * nt + 2 * q + e;
            const bool ok = jp >= j0 && jp < j1;
            if (!(ok && jp <= 2 * cw)) sn[nt][e] = -INFINITY;
            if (!(ok && jp <= 2 * cw + 1)) sn[nt][2 + e] = -INFINITY;
          }
        }
        softmax_rows(sn, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        const uint32_t pa0 = pack_h2(sn[0][0], sn[0][1]), pa1 = pack_h2(sn[0][2], sn[0][3]);
        const uint32_t pa2 = pack_h2(sn[1][0], sn[1][1]), pa3 = pack_h2(sn[1][2], sn[1][3]);
        fence_regs(o);
        wgmma_fence();
        wgmma_pv72(o, pa0, pa1, pa2, pa3, vn0);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(o);
      }
      // ---- this segment's partial: rows r = token * 16 + 8 hk + g ----
      l[0] = o[8][0]; l[1] = o[8][2];   // row sums from the ones columns (already complete over the quad)
      if (F8) { l[0] += lacc[0]; l[1] += lacc[1]; }   // + the part promoted to fp32
      const int r0 = (2 * cw) * 16 + 8 * hk + g, r1 = r0 + 16;
      if (KC) {   // cluster path: the partial stays in registers until the push below
        tg += sg.ntile;
        continue;
      }
      #pragma unroll
      for (int jn = 0; jn < 8; ++jn) {
        const int d = 8 * jn + 2 * q;
        *reinterpret_cast<float2*>(po + r0 * 64 + d) = make_float2(o[jn][0], o[jn][1]);
        *reinterpret_cast<float2*>(po + r1 * 64 + d) = make_float2(o[jn][2], o[jn][3]);
      }
      if (q == 0) { pml[r0] = make_float2(m[0], l[0]); pml[r1] = make_float2(m[1], l[1]); }
      nbar(2, 256);   // both heads' partial rows written (also: co.* reuse for the next segment)
      if (ct == 0) {
        __threadfence();
        atomicAdd(p.cnt + hp * B + b, 1);
      }
      tg += sg.ntile;
    }

    if (KC) {
      // ---------------- cluster combine: push partial rows to their owner CTA, combine locally ----------------
      const int b = blockIdx.x / KC, part = blockIdx.x % KC, cwarp = ct >> 5;
      const int RPM = (RV + KC - 1) / KC;              // rows per owner (receive slots per source)
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's receive mbarrier is initialized
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = (2 * cw + rr) * 16 + 8 * hk + g;
        const int owner = ((r + 1) * KC - 1) / RV, rbo = owner * RV / KC;
        const uint32_t sl = (uint32_t)(part * RPM + (r - rbo));
        uint32_t ro, rml, rmb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ro) : "r"(recvo + sl * 256u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rml) : "r"(recvml + sl * 8u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(hdb + (uint32_t)offsetof(VHdr, rcv)), "r"(owner));
        // lane q holds dims 8 jn + 2q, +1; pairs (q, q^1) swap halves so each lane stores 4 consecutive dims
        #pragma unroll
        for (int jp = 0; jp < 8; jp += 2) {
          const float x0 = o[jp][2 * rr], x1 = o[jp][2 * rr + 1], y0 = o[jp + 1][2 * rr], y1 = o[jp + 1][2 * rr + 1];
          const float s0 = (q & 1) ? x0 : y0, s1 = (q & 1) ? x1 : y1;
          const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          const int jn = (q & 1) ? jp + 1 : jp, d = 8 * jn + 2 * (q & 2);
          const float v0 = (q & 1) ? r0 : x0, v1 = (q & 1) ? r1 : x1, v2 = (q & 1) ? y0 : r0, v3 = (q & 1) ? y1 : r1;
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(ro + d * 4), "r"(__float_as_uint(v0)), "r"(__float_as_uint(v1)), "r"(__float_as_uint(v2)),
                          "r"(__float_as_uint(v3)), "r"(rmb) : "memory");
        }
        if (q == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(rml), "r"(__float_as_uint(m[rr])), "r"(__float_as_uint(l[rr])), "r"(rmb) : "memory");
      }
      const int rb = part * RV / KC, re = (part + 1) * RV / KC;
      nbar(2, 256);   // the gate prefetches of both warpgroups are in smem
      mb_wait((hdb + (uint32_t)offsetof(VHdr, rcv)), 0);   // all KC sources' rows for this CTA landed
      CT(0);
      if (MODE == 4) {
        #pragma unroll 1
        for (int j = 0; j < 6; ++j) {
          const int ri = cwarp + 12 * j, r = rb + ri;
          if (r >= re) break;
          const uint32_t gu = reinterpret_cast<const VCo*>(dsm + VHDR_BYTES + (ri & 1) * VCO_BYTES)->gate[(ri >> 1) * 32 + lane];
          float mk[4], lk[4], ox[4], oy[4];
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            mk[k] = -INFINITY; lk[k] = 0.f; ox[k] = oy[k] = 0.f;
            if (k < KC) {
              const uint32_t so = (uint32_t)(k * RPM + ri);
              asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
              asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ox[k]), "=f"(oy[k]) : "r"(recvo + so * 256u + 8 * lane));
            }
          }
          float M = -INFINITY;
          #pragma unroll
          for (int k = 0; k < 4; ++k) M = fmaxf(M, mk[k]);
          float a0 = 0.f, a1 = 0.f, den = 0.f;
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float w = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - M);
            a0 += w * ox[k]; a1 += w * oy[k]; den += w * lk[k];
          }
          finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
        }
        CT(99);
        return;
      }
      #pragma unroll 1
      for (int i = 0; i < 16; i += 2) {
        if (rb + cwarp + 8 * i >= re) break;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {   // rows ri0 = cwarp + 8 i and ri1 = ri0 + 8 (if inside the part)
          const int ri = cwarp + 8 * (i + h), r = rb + ri;
          if (h == 0 || r < re) {
            const uint32_t gu = reinterpret_cast<const VCo*>(dsm + VHDR_BYTES + (ri & 1) * VCO_BYTES)->gate[(ri >> 1) * 32 + lane];
            float mk[8], lk[8], ox[8], oy[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
              mk[k] = -INFINITY; lk[k] = 0.f; ox[k] = oy[k] = 0.f;
              if (k < KC) {
                const uint32_t so = (uint32_t)(k * RPM + ri);
                asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
                asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ox[k]), "=f"(oy[k]) : "r"(recvo + so * 256u + 8 * lane));
              }
            }
            float M = -INFINITY;
            #pragma unroll
            for (int k = 0; k < 8; ++k) M = fmaxf(M, mk[k]);
            float a0 = 0.f, a1 = 0.f, den = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
              const float w = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - M);
              a0 += w * ox[k]; a1 += w * oy[k]; den += w * lk[k];
            }
            finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
          }
        }
      }
      CT(99);
      return;
    }
    // ---------------- combine: this unit's share of each of its requests' rows (8 consumer warps) ----------------
    float* scratch = reinterpret_cast<float*>(dsm + (v16b - d0));   // the f16 V tiles are free now (loaders done)
    const int cwarp = ct >> 5;   // 0..7
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
      const int x0 = hd.pref[b];
      int nseg, k, clo = 0, ncomb;
      if (dense) {
        clo = (int)(((long long)(x0 + hd.xph + 1) * U - 1) / N);   // the CTA holding the request's first real token
        const int chi = (int)(((long long)hd.pref[b + 1] * U - 1) / N);
        nseg = chi - clo + 1; k = c - clo;
        ncomb = nseg;
        // the request's rows are combined by the CTAs whose last real request it is: CTA chi drops out when it also
        // holds real tokens of request b + 1 (it combines b + 1); a request inside one CTA keeps that CTA
        if (MODE == 2 && chi > clo && (int)((long long)(chi + 1) * N / U) > hd.pref[b + 1] + hd.xph) ncomb = nseg - 1;
      } else { nseg = hd.pref[b + 1] - x0; k = t0 - x0; ncomb = nseg; }
      const int nco = min(ncomb, RV);   // the request's combiners that own rows (k < RV)
      if (k >= nco) continue;            // not a combiner of this request
      int* cntb = p.cnt + hp * B + b;
      int* doneb = p.cnt + (p.HP + hp) * B + b;
      int dold = 0;
      if (ct == 0) {
        while (ld_relaxed(cntb) < nseg) { }
        (void)ld_acquire(cntb);   // one acquire: the segments' partials are visible
        dold = atomicAdd(doneb, 1);   // checked after this CTA's rows (the round trip overlaps them)
      }
      nbar(2, 256);
      auto rows = [&]() {
      const int nr = (k < RV) ? (RV - k + ncomb - 1) / ncomb : 0;   // rows k, k + ncomb, ...
      const int P = (nr >= 8 || nr == 0) ? 1 : 8 / nr;
      const int items = nr * P;
      const size_t sbase = (size_t)hp * (U + B) + b;
      // fast path: R rows per warp at a time (rows i0 + 8 u), every load of all of them issued before any merge
      auto fastp = [&](auto RT, auto ST) {
        constexpr int R = decltype(RT)::value, S = decltype(ST)::value;
        for (int i0 = cwarp; i0 < nr; i0 += 8 * R) {
          float2 ml[R][S], ov[R][S];
          uint32_t gu[R];
          #pragma unroll
          for (int u = 0; u < R; ++u) {
            const int ri = i0 + 8 * u, r = k + ri * ncomb;
            const bool ok = ri < nr;
            gu[u] = ok ? gate_ld(p, hp, b, r, lane) : 0u;
            #pragma unroll
            for (int t = 0; t < S; ++t) {
              ml[u][t] = make_float2(-INFINITY, 0.f); ov[u][t] = make_float2(0.f, 0.f);
              if (ok && t < nseg) {
                const size_t sidx = sbase + clo + t;
                ml[u][t] = __ldcg(p.part_ml + sidx * RV + r);
                ov[u][t] = __ldcg(reinterpret_cast<const float2*>(p.part_o + (sidx * RV + r) * 64) + lane);
              }
            }
          }
          #pragma unroll
          for (int u = 0; u < R; ++u) {
            const int ri = i0 + 8 * u, r = k + ri * ncomb;
            if (ri < nr) {
              float M = -INFINITY;
              #pragma unroll
              for (int t = 0; t < S; ++t) M = fmaxf(M, ml[u][t].x);
              float a0 = 0.f, a1 = 0.f, den = 0.f;
              #pragma unroll
              for (int t = 0; t < S; ++t) {
                const float w = (ml[u][t].x == -INFINITY) ? 0.f : ex2(ml[u][t].x - M);
                a0 += w * ov[u][t].x; a1 += w * ov[u][t].y; den += w * ml[u][t].y;
              }
              finish_row(p, hp, b, r, a0, a1, den, lane, gu[u], vsc);
            }
          }
        }
      };
      if (MODE == 2 && dense && P == 1 && nseg <= 6) { fastp(std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{}); return; }
      if (MODE == 2 && dense && P == 1 && nseg <= 12) { fastp(std::integral_constant<int, 2>{}, std::integral_constant<int, 12>{}); return; }
      // generic path: the max first (lanes over the partials), then batches of 8 partials; P > 1: the gate of
      // the row this warp finishes after the cross-warp merge is prefetched
      const uint32_t gpre = (P > 1 && cwarp < nr) ? gate_ld(p, hp, b, k + cwarp * ncomb, lane) : 0u;
      if (MODE == 1 && dense && nr == 1) {
        // row-parallel combine of this CTA's one row: half-warp h takes partials h, h + 16, ...; lane l16 holds dims
        // 4 l16 .. +3; a pass keeps 9 partials per half-warp in flight (online merge across passes)
        const int h = 2 * cwarp + (lane >> 4), l16 = lane & 15, r = k;
        float Mh = -INFINITY, dh = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int tq = h; tq < nseg; tq += 16 * 9) {
          float2 ml[9];
          float4 ov[9];
          #pragma unroll
          for (int u = 0; u < 9; ++u) {
            const int t = tq + 16 * u;
            ml[u] = make_float2(-INFINITY, 0.f); ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < nseg) {
              const size_t sidx = sbase + clo + t;
              ml[u] = __ldcg(p.part_ml + sidx * RV + r);
              ov[u] = __ldcg(reinterpret_cast<const float4*>(p.part_o + (sidx * RV + r) * 64) + l16);
            }
          }
          float Mn = Mh;
          #pragma unroll
          for (int u = 0; u < 9; ++u) Mn = fmaxf(Mn, ml[u].x);
          if (Mn > Mh) {   // uniform per half-warp
            const float s = (Mh == -INFINITY) ? 0.f : ex2(Mh - Mn);
            acc.x *= s; acc.y *= s; acc.z *= s; acc.w *= s; dh *= s; Mh = Mn;
          }
          #pragma unroll
          for (int u = 0; u < 9; ++u) {
            const float w = (ml[u].x == -INFINITY) ? 0.f : ex2(ml[u].x - Mh);
            acc.x += w * ov[u].x; acc.y += w * ov[u].y; acc.z += w * ov[u].z; acc.w += w * ov[u].w;
            dh += w * ml[u].y;
          }
        }
        float* sh16 = scratch + h * 68;   // [16 half-warps][64 dims, M, den]
        *reinterpret_cast<float4*>(sh16 + 4 * l16) = acc;
        if (l16 == 0) { sh16[64] = Mh; sh16[65] = dh; }
        nbar(2, 256);
        if (cwarp == 0) {
          float M = -INFINITY;
          #pragma unroll
          for (int j = 0; j < 16; ++j) M = fmaxf(M, scratch[j * 68 + 64]);
          float a0 = 0.f, a1 = 0.f, den = 0.f;
          #pragma unroll
          for (int j = 0; j < 16; ++j) {
            const float mj = scratch[j * 68 + 64];
            const float w = (mj == -INFINITY) ? 0.f : ex2(mj - M);
            const float2 x = *reinterpret_cast<const float2*>(scratch + j * 68 + 2 * lane);
            a0 += w * x.x; a1 += w * x.y; den += w * scratch[j * 68 + 65];
          }
          finish_row(p, hp, b, r, a0, a1, den, lane, gpre, vsc);
        }
        nbar(2, 256);
        return;
      }
      for (int it = cwarp; it < items; it += 8) {
        const int ri = it / P, pc = it % P, r = k + ri * ncomb;
        const int tb = pc * nseg / P, te = (pc + 1) * nseg / P;
        const uint32_t gu = (P == 1) ? gate_ld(p, hp, b, r, lane) : 0u;
        float M = -INFINITY;
        for (int t = tb + lane; t < te; t += 32) {
          const int cc = dense ? clo + t : (int)(((long long)(x0 + t + 1) * U - 1) / N);
          M = fmaxf(M, __ldcg(p.part_ml + (sbase + cc) * RV + r).x);
        }
        M = warp_max(M);
        float a0 = 0.f, a1 = 0.f, den = 0.f;
        for (int t8 = tb; t8 < te; t8 += 8) {
          float2 ml[8], ov[8];
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            ml[u] = make_float2(-INFINITY, 0.f); ov[u] = make_float2(0.f, 0.f);
            if (t8 + u < te) {
              const int t = t8 + u;
              const int cc = dense ? clo + t : (int)(((long long)(x0 + t + 1) * U - 1) / N);
              const size_t sidx = sbase + cc;
              ml[u] = __ldcg(p.part_ml + sidx * RV + r);
              ov[u] = __ldcg(reinterpret_cast<const float2*>(p.part_o + (sidx * RV + r) * 64) + lane);
            }
          }
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const float w = (ml[u].x == -INFINITY) ? 0.f : ex2(ml[u].x - M);
            a0 += w * ov[u].x; a1 += w * ov[u].y; den += w * ml[u].y;
          }
        }
        if (P == 1) {
          finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
        } else {
          float* sc = scratch + it * 68;
          sc[2 * lane] = a0; sc[2 * lane + 1] = a1;
          if (lane == 0) { sc[64] = M; sc[65] = den; }
        }
      }
      if (P > 1) {
        nbar(2, 256);
        for (int ri = cwarp; ri < nr; ri += 8) {
          const uint32_t gu = (ri == cwarp) ? gpre : gate_ld(p, hp, b, k + ri * ncomb, lane);
          float M = -INFINITY;
          for (int pc = 0; pc < P; ++pc) M = fmaxf(M, scratch[(ri * P + pc) * 68 + 64]);
          float a0 = 0.f, a1 = 0.f, den = 0.f;
          for (int pc = 0; pc < P; ++pc) {
            const float* sc = scratch + (ri * P + pc) * 68;
            const float w = (sc[64] == -INFINITY) ? 0.f : ex2(sc[64] - M);
            a0 += w * sc[2 * lane]; a1 += w * sc[2 * lane + 1]; den += w * sc[65];
          }
          finish_row(p, hp, b, k + ri * ncomb, a0, a1, den, lane, gu, vsc);
        }
        nbar(2, 256);
      }
      };
      rows();
      if (ct == 0 && dold == nco - 1) {   // the last combiner: every combiner is past its poll -> reset (next launch)
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(cntb), "r"(0) : "memory");
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(doneb), "r"(0) : "memory");
      }
    }
  }
  // exit: the counters were reset by each request's last combiner (graph-replay safe)
}

static int vsmem_cl();
int64_t max_clusters(int64_t kc) {
  const int smem = vsmem_cl();
  cudaFuncSetAttribute(kc <= 4 ? vkernel<4> : vkernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(kc * 16), 1, 1); cfg.blockDim = dim3(VTHR); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)kc; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, kc <= 4 ? vkernel<4> : vkernel<0>, &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}

int64_t vsmem_bytes() { return VHDR_BYTES + 2 * VCO_BYTES + 1024 + 8192 + VD * VSTAGE + NVB * 2 * VT * 128 + 4 * 2048; }
static int vsmem_f8() { return VHDR_BYTES + 2 * 2048 + 1024 + 8192 + VD2 * VSTAGE + NVB * 2 * VT8 + 4 * 2048 + PRING * 1024; }
static int vsmem_cl() { return VHDR_BYTES + 2 * VCO_BYTES + 1024 + 8192 + VDC * VSTAGE + NVB * 2 * VT * 128 + 4 * 2048 + RCVS * 264; }

void verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                    torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                    int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t xph) {
  Params prm = {};
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.pt_stride = (int)page_table.size(1);
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.row_bytes = (int)(Hkv * 64);
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.part_o = part_o.data_ptr<float>();
  prm.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  prm.cnt = cnt.data_ptr<int>();
  prm.B = (int)B; prm.Hq = (int)Hq; prm.Hkv = (int)Hkv; prm.HP = (int)(Hkv / 2);
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.G = (int)G; prm.KC = (int)KC;
  prm.xph = (int)xph;
  prm.qk_log2 = (float)qk_log2;
  const int smem = KC ? vsmem_cl() : (B >= 2 ? vsmem_f8() : (int)vsmem_bytes());
  void (*kfn)(const Params) = KC ? (KC <= 4 ? vkernel<4> : vkernel<0>) : (B >= 2 ? vkernel<2> : vkernel<1>);
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  dim3 grid(prm.G, prm.HP);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = dim3((!KC && B >= 2) ? NLDW2 * 32 + 256 : VTHR); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  int na = 0;
  if (KC) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)KC; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, kfn, prm);
}

}  // namespace wv

int64_t w_max_clusters(int64_t kc) { return wv::max_clusters(kc); }
void w_verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                         torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                         int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t xph) {
  wv::verify_forward(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq, out,
                       part_o, part_ml, cnt, B, Hq, Hkv, page_size, window, rope, G, KC, qk_log2, xph);
}
"""


_W_CPP_SRC = r"""
#include <torch/extension.h>
int64_t w_max_clusters(int64_t kc);
void w_verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                         torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                         int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t xph);
"""


# ======== verify (q_len 8), full layers, batch >= 2, long per-CTA ranges: the D3 extension (vkernel<2> only) ========
# 256 keys per consumer iteration as two S sets (one row-max update per 256 keys, one 8-k-step FP8 PV), ping-pong
# turn around the row max, 8 loader warps, 4 K / V stages, 3 V^T buffers, odd segments padded with one masked tile.
_W8_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>

namespace w8 {
#include <stddef.h>
#include <type_traits>
#define MAXB 256
#define RMS_EPS 1e-5f

struct Params {
  const __nv_bfloat16* qkv; int qkv_stride;
  const int* seq_lens;
  const int64_t* cache_loc;
  const int* page_table; int pt_stride;
  uint8_t* k_cache; uint8_t* v_cache; int row_bytes;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* part_o; float2* part_ml; int* cnt;
  int B, Hq, Hkv, HP, page_shift, window, rope, G;   // G CTAs per KV-head pair
  int KC;          // cluster size (CTAs per request) on the cluster path, 0 = flattened split-K path
  int xph;         // flattened path: phantom tokens at the start of every request's range
  float qk_log2;  // sm_scale * qk_scale_factor * log2(e)
  long long* trace;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}
__device__ __forceinline__ void wgmma_qk128(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
// first k-step: D = A B (write-only outputs: no undefined accumulator inputs reach ptxas)
__device__ __forceinline__ void wgmma_qk128_0(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]), "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]), "=f"(d[14][0]), "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3]), "=f"(d[15][0]), "=f"(d[15][1]), "=f"(d[15][2]), "=f"(d[15][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_qk16(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_qk16_0(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void fence_regs(float (&d)[2][4]) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
// PV with the row-sum column block: B = [V (64 dims) | ones (8)] (the ones atom at LBO from each k-step's V rows)
__device__ __forceinline__ void wgmma_pv72(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
// PV with an E4M3 P (registers) and B = [V^T (64 dims) | ones (8 rows)] K-major in smem (128B swizzle, SBO 1024)
__device__ __forceinline__ void wgmma_pv72e(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
// compiler-side fences on wgmma operand registers (CUTLASS warpgroup_fence_operand)
__device__ __forceinline__ void fence_regs(float (&d)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[9][4]) {
  #pragma unroll
  for (int i = 0; i < 9; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[16][4]) {
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void desc2(uint32_t saddr, uint32_t step, uint64_t& d0, uint64_t& d1) {
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step);
}
// 4 PV B descriptors (V rows base + 2048 ks, MN-major 128B swizzle) whose LBO (the next 64-column atom) is the ones block
__device__ __forceinline__ void desc4v(uint32_t vaddr, uint32_t ones, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3) {
  const uint32_t lo = ((vaddr & 0x3FFFFu) >> 4) | (((ones - vaddr) >> 4) << 16);
  const uint32_t step = 128u - (128u << 16);   // start += 2048 B, LBO -= 2048 B (fields never cross)
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step); d2 = hi | (lo + 2 * step); d3 = hi | (lo + 3 * step);
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// cos / sin of fl(pos * inv_freq) (fp32 product, as the reference), reduced mod 2 pi in double.
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}

#define VT 128             // tokens per tile
#define VD 4               // stages in the ring (FP8 K + V)
#define VD2 4              // MODE 2 (FP8 PV, flattened B >= 2): stages in the ring
#define VDM (VD > VD2 ? VD : VD2)   // mbarrier slots per ring (>= every instance's stage count)
#define NVB 3              // V^T buffers (two per 256-key iteration)
#define NLDW 4             // loader warps (a 512-thread CTA would compile every role at 128 registers)
#define NLD (NLDW * 32)
#define VTHR (NLD + 256)   // + 2 consumer warpgroups (one per KV head of the pair)
#define NLDW2 8            // MODE 2: loader warps (setmaxnreg D3LDREG / D3CNREG)
#define D3LDREG 48
#define D3CNREG 208
#define RV 128             // partial rows per (unit, request): 8 tokens x 16 q-heads of a KV-head pair
#define VSTAGE (VT * 256)  // one stage: K [128 tok][128 B] + V [128 tok][128 B], 128B-swizzled rows
#define PDP 4              // MODE 2: page-table prefetch distance (tiles) of the cp.async smem ring
#define PRING (PDP + 2)    // MODE 2: ring slots (1 KB each: 8 warps x 32 lanes x 4 B)
#define RCVS 133           // receive slots: max over KC of KC x ceil(128 / KC)
#define VT8 9216           // FP8 PV: one head's V^T buffer: 64 dim rows + 8 ones rows (E4M3 1.0) of 128 B (128 keys)
#define LAZY8 0.75f        // FP8 P: lazy rescale threshold (log2 units): P <= 2^(8 + LAZY8) < 448 (E4M3 max)
#define LAZY 6.f           // lazy rescale threshold (log2 units): P <= 2^(8 + LAZY) in f16

struct VHdr {
  int t0, t1, xph;   // xph: phantom tokens at the start of every request's range (flattened path)
  int pref[MAXB + 1];
  int lo[MAXB];
  int seq[MAXB];
  __align__(8) uint64_t rcv;          // cluster path: this CTA's combine rows received (tx bytes of all KC pushes)
  __align__(8) uint64_t full[VDM];    // the stage's K / V rows landed (NLD async cp.async arrivals)
  __align__(8) uint64_t kfree[VDM];   // consumers -> loaders: K of the stage read by both heads' QK (8 warp arrivals)
  __align__(8) uint64_t vready[NVB]; // loaders -> consumers: f16 V tile converted + fenced (NLD arrivals)
  __align__(8) uint64_t vfree[NVB];  // consumers -> loaders: f16 V tile read by both heads' PV (8 warp arrivals)
};
struct VCo {                          // per consumer warpgroup (KV head)
  __align__(16) float2 cs[8 * 32];    // cos / sin of the block's 8 positions x 32 pairs
  __align__(16) uint32_t gate[32 * 32];   // cluster path: this CTA's combine rows' gate values (half of them per WG)
};
#define VHDR_BYTES ((int)((sizeof(VHdr) + 127) & ~127))

__device__ __forceinline__ void mb_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
// non-blocking: has the phase with this parity completed? (acquire, like the wait)
__device__ __forceinline__ bool mb_test(uint32_t a, int ph) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mb_wait(uint32_t a, int ph) {
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
// arrive on the mbarrier when all of this thread's prior cp.async complete (the count was preset: .noinc)
// base + 16 * i in one IMAD.WIDE.U32 (the loader's per-copy global address)
__device__ __forceinline__ const uint8_t* madw16(uint32_t i, const uint8_t* base) {
  const uint8_t* r; asm("mad.wide.u32 %0, %1, 16, %2;" : "=l"(r) : "r"(i), "l"(base)); return r;
}
__device__ __forceinline__ void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// Q tile row r (SS-form A operand: 64 rows x 128 B, both heads side by side, 128B-swizzled): this thread writes dims
// 32 h .. 32 h + 31 of q-head qh of token row trow (block token j), RMS-normalized over the head (the other half is in
// lane ^ 1), RoPE'd (interleaved pairs, cs = the block's cos / sin table), rounded to E4M3.
__device__ __forceinline__ void q_row32(const Params& p, int trow, int qh, int j, int h, const float2* cs, uint32_t qt,
                                        int r, int hk) {
  const __nv_bfloat16* src = p.qkv + (size_t)trow * p.qkv_stride + qh * 64 + 32 * h;
  float x[32];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 u = __ldcg(reinterpret_cast<const uint4*>(src + 8 * i));   // PDL: the primary's output -> bypass L1
    const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = __low2float(v[k]); x[8 * i + 2 * k + 1] = __high2float(v[k]); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 32; ++k) x[k] *= rr;
  if (p.rope) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 c = cs[j * 32 + 16 * h + k];
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * c.x - x1 * c.y;
      x[2 * k + 1] = x0 * c.y + x1 * c.x;
    }
  }
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t a = qt + r * 128 + (((4 * hk + 2 * h + c) ^ (r & 7)) << 4);
    sts128(a, pack4(x[16 * c], x[16 * c + 1], x[16 * c + 2], x[16 * c + 3]),
           pack4(x[16 * c + 4], x[16 * c + 5], x[16 * c + 6], x[16 * c + 7]),
           pack4(x[16 * c + 8], x[16 * c + 9], x[16 * c + 10], x[16 * c + 11]),
           pack4(x[16 * c + 12], x[16 * c + 13], x[16 * c + 14], x[16 * c + 15]));
  }
}

template <int NT, bool F8P = false>
__device__ __forceinline__ void softmax_rows(float (&s)[NT][4], float qk_log2, float (&m)[2], float (&o)[9][4],
                                             int ho_id = -1, float* la = nullptr) {
  // row maxima by trees (depth log2(2 NT) instead of a 2 NT-long dependent chain)
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define TSTEP(W, OP) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = OP(t0[n], t0[n + (W)]); t1[n] = OP(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) TSTEP(8, fmaxf)
  if constexpr (NT >= 8) TSTEP(4, fmaxf)
  if constexpr (NT >= 4) TSTEP(2, fmaxf)
  if constexpr (NT >= 2) TSTEP(1, fmaxf)
  float mx0 = t0[0], mx1 = t1[0];
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  // lazy rescale (FA4): keep a stale row max until a row's max grew by more than LAZY (log2 units); P then reaches at
  // most 2^(8 + LAZY) < 65504 (f16), the row sums / O are fp32: same P precision, no overflow
  constexpr float LZ = F8P ? (LAZY8) : (LAZY);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + LZ) | (mn1 > m[1] + LZ))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }   // incl. the row sums
    if (la) { la[0] *= a0; la[1] *= a1; }   // the row sums already promoted to fp32
    m[0] = mn0; m[1] = mn1;
  }
  float b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  float b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
  #pragma unroll
  for (int n = 0; n < NT; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
#undef TSTEP
  // row sums: the PV wgmma's ones column block (O columns 64..71)
}

// ---------------- MODE-2 softmax pieces: two 128-key S sets per iteration ----------------
template <int NT>
__device__ __forceinline__ void d3_rowmax(const float (&s)[NT][4], float& r0, float& r1) {
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define D3STEP(W) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = fmaxf(t0[n], t0[n + (W)]); t1[n] = fmaxf(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) D3STEP(8)
  if constexpr (NT >= 8) D3STEP(4)
  if constexpr (NT >= 4) D3STEP(2)
  if constexpr (NT >= 2) D3STEP(1)
#undef D3STEP
  r0 = t0[0]; r1 = t1[0];
}
// the lazy update (softmax_rows with F8P): quad max, rescale O / promoted row sums only when a row max grew by
// more than LAZY8 (P <= 2^(8 + LAZY8) < 448), biases b = m - 8 (FA3's 2^8 offset)
__device__ __forceinline__ void d3_max_update(float mx0, float mx1, float qk_log2, float (&m)[2], float (&o)[9][4],
                                              float (&la)[2], float& b0, float& b1) {
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + LAZY8) | (mn1 > m[1] + LAZY8))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }   // incl. the row sums
    la[0] *= a0; la[1] *= a1;
    m[0] = mn0; m[1] = mn1;
  }
  b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
}
__device__ __forceinline__ void d3_exps(float (&s)[16][4], float qk_log2, float b0, float b1) {
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
}
// P of one 128-key S set -> 4 k-steps of E4M3 A fragments (keys permuted inside each 16-key group, as in softmax_rows:
// a0 = row g, keys 32 j + {2q, 2q+1, 8+2q, 9+2q}; a1 = row g+8; a2 / a3 = keys + 16)
__device__ __forceinline__ void d3_pack(const float (&sc)[16][4], uint32_t (*ap)[4]) {
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    ap[j][0] = pack4(sc[4 * j][0], sc[4 * j][1], sc[4 * j + 1][0], sc[4 * j + 1][1]);
    ap[j][1] = pack4(sc[4 * j][2], sc[4 * j][3], sc[4 * j + 1][2], sc[4 * j + 1][3]);
    ap[j][2] = pack4(sc[4 * j + 2][0], sc[4 * j + 2][1], sc[4 * j + 3][0], sc[4 * j + 3][1]);
    ap[j][3] = pack4(sc[4 * j + 2][2], sc[4 * j + 2][3], sc[4 * j + 3][2], sc[4 * j + 3][3]);
  }
}
// column bound: column c = 8 nt + e of this thread's 128-key tile is a key iff c < H
__device__ __forceinline__ void d3_mask(float (&sc)[16][4], int H) {
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (8 * nt + e >= H) { sc[nt][e] = -INFINITY; sc[nt][2 + e] = -INFINITY; }
    }
  }
}
#define D3_MB(f, s) (hdb + (uint32_t)offsetof(VHdr, f) + 8u * (uint32_t)(s))

// Finish one output row (request b, row r = j*16 + local q-head) from merged sums (lane: dims 2l, 2l+1).
__device__ __forceinline__ uint32_t gate_ld(const Params& p, int hp, int b, int r, int lane) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  return __ldcg(reinterpret_cast<const unsigned int*>(
      p.qkv + ((size_t)b * 8 + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + 2 * lane));
}
__device__ __forceinline__ void finish_row(const Params& p, int hp, int b, int r, float a0, float a1, float den, int lane,
                                           uint32_t gu, float vsc) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  const size_t trow = (size_t)b * 8 + j;
  const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gu);
  const float inv = vsc * __frcp_rn(den);
  a0 *= inv; a1 *= inv;
  const float ss = warp_sum(a0 * a0 + a1 * a1);
  const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float g0 = __frcp_rn(1.f + __expf(-__low2float(gt))), g1 = __frcp_rn(1.f + __expf(-__high2float(gt)));
  *reinterpret_cast<__nv_bfloat162*>(p.out + trow * (p.Hq * 64) + qh * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rn * g0, a1 * rn * g1);
}

// segment of request b within this unit's range [t0, t1) of the batch-flattened token space
struct Seg { int seq, lo, pos_s, pos_e, ntile; };
__device__ __forceinline__ Seg seg_of(const VHdr& hd, int b, int t0, int t1) {
  Seg s;
  s.seq = hd.seq[b]; s.lo = hd.lo[b];
  s.pos_s = max(0, max(t0, hd.pref[b]) - hd.pref[b] - hd.xph) + s.lo;   // the first xph tokens of the range: phantom
  s.pos_e = max(0, min(t1, hd.pref[b + 1]) - hd.pref[b] - hd.xph) + s.lo;
  s.ntile = (max(0, min(s.pos_e, s.seq) - s.pos_s) + VT - 1) / VT;   // gathered tiles: positions < seq only
  return s;
}

// tiles of a segment as the loaders issue them: MODE 2 pads an odd count with one zero-filled tile
__device__ __forceinline__ int ntk_of(const Seg& s) { return (s.ntile + 1) & ~1; }
// flattened split over all requests' tokens, B >= 2
template <int MODE>
__global__ void __launch_bounds__(NLDW2 * 32 + 256, 1) vkernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  VHdr& hd = *reinterpret_cast<VHdr*>(dsm);
  const uint32_t hdb = smem_u32(&hd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t d0 = smem_u32(dsm);
  constexpr int VDK = VD2;   // stages
  constexpr int VCOB = 2048;   // per-head scratch: the RoPE table only (no gates)
  constexpr int NLDWK = NLDW2, NLDK = NLDWK * 32;   // loader warps / threads
  constexpr int RPW = VT / NLDWK, GPW = RPW / 16;   // rows and 16-key groups per loader warp per tile
  const uint32_t qt = (d0 + VHDR_BYTES + 2 * VCOB + 1023) & ~1023u;   // Q tile [64 rows][128 B] (both heads)
  const uint32_t st0 = qt + 64 * 128;                                       // stage ring (1024-aligned)
  const uint32_t v16b = st0 + VDK * VSTAGE;   // NVB f16 V buffers, each [head][128 tok][128 B]
  const uint32_t knew = v16b + NVB * 2 * VT8;   // new tokens: K FP8 [16][128 B] (both heads), then f16 V per head
  const uint32_t ones = knew + 3 * 2048;              // 16 rows x 128 B of f16 1.0: the PV B operand's columns 64..71
  const uint32_t recvo = ones + 2048, recvml = recvo + RCVS * 256;   // cluster path: [KC][RPM] O rows / (m, l)
  const int c = blockIdx.x, hp = blockIdx.y, B = p.B, U = p.G;
  const int sh = p.page_shift;

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may launch (PDL)

  if (warp == 0) {
    const int xph = p.xph;   // phantom tokens per request (host: shapes only)
    if (lane == 0) hd.xph = xph;
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
        n = seq + 8 - lo + xph;
        hd.lo[b] = lo; hd.seq[b] = seq;
      }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) hd.pref[b + 1] = run + x;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) {
      hd.pref[0] = 0;
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  __syncthreads();
  const int N = hd.pref[B];
  const bool dense = N >= U;
  const int t0 = (int)((long long)c * N / U), t1 = (int)((long long)(c + 1) * N / U);
  int bfirst = 0;
  if (t0 < t1) { while (hd.pref[bfirst + 1] <= t0) ++bfirst; }

  if (warp < NLDWK) {
    // ============================ loaders ============================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(D3LDREG));
    // per-thread copy bases: this lane's 16 B chunk (lane & 7) of a row; row offsets in 16 B units (< 2^32: caches up to 64 GB)
    const uint8_t* kb16 = p.k_cache + (lane & 7) * 16;
    const uint8_t* vb16 = p.v_cache + (lane & 7) * 16;
    const uint32_t rb16 = (uint32_t)p.row_bytes >> 4, hp8 = (uint32_t)hp * 8u;
    const long long dkv = (long long)(p.v_cache - p.k_cache);
    // FP8 PV transpose roles: LDSM.T source row (key 16 g + 8 (mi & 1) + rr, chunk 2 warp + (mi >> 1)); STSM destination
    // row (matrix mi, row c: dim nrow of head warp >> 1); PRMT selectors by the data role (row cd = lane >> 2)
    // (each warp: its own key rows 32 warp .. + 31 = 16-key groups 2 warp + gg; all 4 chunk pairs cp of both heads)
    const int tmi = lane >> 3, trr = lane & 7, tcd = lane >> 2;
    uint32_t tsrc[GPW], tgx[GPW];
    // source row: key 16 g + 8 (mi & 1) + rr of the stage's V half; chunk 2 cp + (mi >> 1) at swizzled slot chunk ^ rr:
    // ((2 cp + x) ^ rr) << 4 = ((2 cp) << 4) ^ tsw with tsw = ((x ^ rr) << 4) (x = mi >> 1; 2 cp even)
    const uint32_t tsw = (uint32_t)(((tmi >> 1) ^ trr) << 4);
    const int nrow = 16 * (tmi >> 1) + 2 * trr + (((trr >> 2) ^ tmi) & 1);   // + 32 (cp & 1): the dim row
    const uint32_t tdst = (uint32_t)(nrow * 128), tn7 = (uint32_t)(nrow & 7) << 4;
    #pragma unroll
    for (int gg = 0; gg < GPW; ++gg) {
      const int g = GPW * warp + gg;
      tsrc[gg] = (uint32_t)((16 * g + 8 * (tmi & 1) + trr) * 128);
      tgx[gg] = ((uint32_t)g << 4) ^ tn7;
    }
    const uint32_t selA = tcd < 4 ? 0x6420u : 0x7531u, selB = tcd < 4 ? 0x7531u : 0x6420u;
    if (t0 < t1) {
      int tg = 0;   // global tile counter (stage / phase)
      auto convert = [&](int t) {   // global tile t of the unit
          const int s = t % (unsigned)VDK, vb = t % (unsigned)NVB;
          mb_wait((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);                       // every loader's rows landed
          if (t >= NVB) mb_wait((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(vb)), ((t / (unsigned)NVB) + 1) & 1); // PV of tile t - NVB done
          const uint32_t vst = st0 + s * VSTAGE + VT * 128, vdst = v16b + vb * (2 * VT * 128);
          // V^T of both heads (K-major, 128B swizzle): row n = dim, the 16 B chunk g of a row = keys 16 g .. 16 g + 15
          // in the order kk = 4 q + 2 h + b <-> key 8 h + 2 q + b (the S accumulator's order of thread q's keys);
          // per (16-key group, 32 dims): one LDSM.T, 4 PRMT, one STSM (4 x 8 rows of 16 B, bank-conflict free).
          // A warp transposes only the 32 key rows it gathered itself (groups 2 warp, 2 warp + 1): its own program order
          // then keeps these reads before its next cp.async into the stage (issue(t + VD) waits only for kfree).
          const uint32_t vtb = v16b + vb * (2 * VT8) + tdst;
          #pragma unroll
          for (int gg = 0; gg < GPW; ++gg) {
            #pragma unroll
            for (int cp = 0; cp < 4; ++cp) {   // chunks 2 cp, 2 cp + 1 = head cp >> 1, dims 32 (cp & 1) .. + 31
              uint32_t r0, r1, r2, r3;
              ldsm4t(vst + tsrc[gg] + (((uint32_t)(2 * cp) << 4) ^ tsw), r0, r1, r2, r3);
              const uint32_t w0 = prmt(r0, r1, selA), w1 = prmt(r0, r1, selB);
              const uint32_t w2 = prmt(r2, r3, selA), w3 = prmt(r2, r3, selB);
              stsm4((vtb + (uint32_t)((cp >> 1) * VT8 + (cp & 1) * 32 * 128)) | tgx[gg], w0, w1, w2, w3);
            }
          }

          fence_async();                           // f16 V (generic stores) -> visible to the PV wgmma (async proxy)
          mb_arrive((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)));
        };
      constexpr int LA = 3;   // the conversion runs LA tiles behind the issue, across segment boundaries
      for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
        const Seg sg = seg_of(hd, b, t0, t1);
        const int* ptb = p.page_table + (size_t)b * p.pt_stride;
        // page-table entries: lane holds the entry of row 32 warp + lane of tile it + d (register ring)
        auto ld_pt = [&](int it) -> int {
          const int pos = sg.pos_s + it * VT + RPW * warp + (lane & (RPW - 1));
          return pos < sg.pos_e ? __ldg(ptb + (pos >> sh)) : 0;
        };
        // issue tile it (LA = VDK - 1 tiles ahead of the conversion), convert tile it - LA
        auto issue = [&](int it, int e_pt) {
          const int t = tg + it, s = t % (unsigned)VDK;
          if (t >= VDK) mb_wait((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), ((t / (unsigned)VDK) + 1) & 1);   // both heads' QK of tile t - VDK done
          const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
          const int tp = sg.pos_s + it * VT;
          // this lane's row (32 warp + lane) -> its cache offset in 16 B units, once per tile; the issuing lanes fetch
          // it by shuffle and form each address with one wide multiply-add (no per-copy 64-bit address math)
          const int pl = tp + RPW * warp + (lane & (RPW - 1));
          const uint32_t o16 = (uint32_t)((e_pt << sh) + (pl & ((1 << sh) - 1))) * rb16 + hp8;
          const int lim = min(sg.pos_e, sg.seq) - (tp + RPW * warp + (lane >> 3));   // row 4u + (lane >> 3) valid iff 4u < lim
          #pragma unroll
          for (int u = 0; u < RPW / 4; ++u) {
            const int r = RPW * warp + 4 * u + (lane >> 3), ch = lane & 7;
            const uint32_t e16 = __shfl_sync(0xffffffffu, o16, 4 * u + (lane >> 3));
            const int nb = (4 * u < lim) ? 16 : 0;   // beyond the segment / new tokens (consumers' mini-tile): zero-fill
            const uint32_t off = r * 128 + ((ch ^ (r & 7)) << 4);
            const uint8_t* ka = madw16(e16, kb16);   // one IMAD.WIDE.U32
            const uint8_t* va; asm("add.s64 %0, %1, %2;" : "=l"(va) : "l"(ka), "l"(dkv));   // V row = K row + (v - k)
            cp_async16(kst + off, ka, nb);
            cp_async16(vst + off, va, nb);
          }
          cp_arrive(__shfl_sync(0xffffffffu, hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s), 0));
        };
        // ring slot = (global tile) % PRING, 1 KB: [warp][lane] entries; every lane fetches and reads back its own entry
        // (lanes >= RPW duplicate lanes 0..RPW-1), so cp.async.wait_group alone makes it visible to that lane
        const uint32_t ptw = recvo + (uint32_t)(warp * 32 + lane) * 4u;
        auto pt_cp = [&](int it) {   // one commit group per call: this lane's entry of tile it (if a real row)
          const int pos = sg.pos_s + it * VT + RPW * warp + (lane & (RPW - 1));
          if (it < sg.ntile && pos < sg.pos_e)
            cp_async4(ptw + (uint32_t)(((tg + it) % PRING) * 1024), ptb + (pos >> sh), 4);
          cp_commit();
        };
        #pragma unroll 1
        for (int d = 0; d < PDP; ++d) pt_cp(d);
        #pragma unroll 1
        for (int i = 0; i < ntk_of(sg); ++i) {
          cp_wait<PDP - 1>();   // the group of tile i's entry (and older: the gathers of tile i - PDP) completed
          int e_pt;
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(e_pt) : "r"(ptw + (uint32_t)(((tg + i) % PRING) * 1024)) : "memory");
          issue(i, e_pt);
          pt_cp(i + PDP);
          if (tg + i >= LA) convert(tg + i - LA);
        }

        tg += ntk_of(sg);
      }
      for (int g = max(tg - LA, 0); g < tg; ++g) convert(g);   // the unit's last LA tiles
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }

  // ============================ consumers ============================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(D3CNREG));
  const int ct = tid - NLDK;             // 0..255
  // KV head, thread / warp within the warpgroup; hk / cw broadcast so that ptxas knows they are warp-uniform (the
  // wgmma descriptors derived from them then live in uniform registers: no R2UR + 13-cycle stall per wgmma)
  const int hk = __shfl_sync(0xffffffffu, ct >> 7, 0), wt = ct & 127, cw = __shfl_sync(0xffffffffu, wt >> 5, 0);
  // the ones block of the PV B operand (each warpgroup writes all of it, identical values; made visible to the async
  // proxy by the Q-tile fence + barrier before any wgmma)
  sts128(ones + 16 * wt, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
 // rows 64..71 of this head's NVB V^T buffers: E4M3 1.0 (the PV's row-sum columns)
  for (int vb = wt >> 6; vb < NVB; vb += 2)
    sts128(v16b + (vb * 2 + hk) * VT8 + 8192 + 16 * (wt & 63), 0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);

  const int g = lane >> 2, q = lane & 3;
  VCo& co = *reinterpret_cast<VCo*>(dsm + VHDR_BYTES + hk * VCOB);
  const int wgbar = 3 + hk;              // named barrier of this consumer warpgroup
  const float qk_log2 = p.qk_log2 * (*p.k_scale);
  const float vsc = *p.v_scale;
  // softmax ping-pong: head hk waits on barrier 5 + hk for its turn; the other head releases it after its own softmax
  int ntot = 0;   // tiles of this unit (both heads see the same sequence)
  if (t0 < t1) {
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) ntot += ntk_of(seg_of(hd, b, t0, t1));
  }
  if (hk == 1 && ntot > 0) nbar_arrive(5, 256);
  asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: qkv (the primary's output) is complete and visible
  const uint32_t vnew = knew + 2048 + hk * 2048;   // this head's f16 V rows of the new tokens [16][128 B]
  float o[9][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};   // o[8]: row sums (ones columns)
  float lacc[2] = {0.f, 0.f};   // FP8 PV: row sums promoted to fp32 each tile
  #pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  if (t0 < t1) {
    int tg = 0;
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
      const Seg sg = seg_of(hd, b, t0, t1);
      const int segid = c + b;
      float* po = p.part_o + ((size_t)hp * (U + B) + segid) * RV * 64;
      float2* pml = p.part_ml + ((size_t)hp * (U + B) + segid) * RV;
      const int j0 = max(sg.pos_s, sg.seq) - sg.seq, j1 = min(sg.pos_e, sg.seq + 8) - sg.seq;
      // RoPE table and Q fragments of this KV head (stored in A-fragment order, reloaded every tile)
      if (p.rope) {
        for (int t = wt; t < 256; t += 128) co.cs[t] = rope_cs(sg.seq + (t >> 5), p.inv_freq[t & 31]);
      }
      nbar(wgbar, 128);
      if (j1 > j0) {
        // this head's new rows: thread = (token j = wt >> 4, dims 4 (wt & 15) .. + 3); cache + smem mini-tile
        const int j = wt >> 4, d4 = 4 * (wt & 15), kvh = 2 * hp + hk;
        const bool act = j >= j0 && j < j1;
        const int trow = b * 8 + j;
        const __nv_bfloat16* base = p.qkv + (size_t)trow * p.qkv_stride;
        uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
        int64_t crow = 0;
        if (act) {
          kk = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + kvh) * 64 + d4));          // PDL: bypass L1
          vv = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + p.Hkv + kvh) * 64 + d4));
          crow = p.cache_loc[trow];
        }
        const float ks = *p.k_scale, vs = *p.v_scale;
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
        x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
        if (p.rope) {
          const float2 c0 = co.cs[j * 32 + 2 * (wt & 15)], c1 = co.cs[j * 32 + 2 * (wt & 15) + 1];
          const float y0 = x0 * c0.x - x1 * c0.y, y1 = x0 * c0.y + x1 * c0.x;
          const float y2 = x2 * c1.x - x3 * c1.y, y3 = x2 * c1.y + x3 * c1.x;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        uint32_t kb = pack4(x0 / ks, x1 / ks, x2 / ks, x3 / ks);
        uint32_t vb = pack4(__low2float(v2[0]) / vs, __high2float(v2[0]) / vs, __low2float(v2[1]) / vs,
                            __high2float(v2[1]) / vs);
        if (act) {
          *reinterpret_cast<uint32_t*>(p.k_cache + crow * p.row_bytes + kvh * 64 + d4) = kb;
          *reinterpret_cast<uint32_t*>(p.v_cache + crow * p.row_bytes + kvh * 64 + d4) = vb;
        } else {
          kb = 0u; vb = 0u;
        }
        uint32_t vlo, vhi;
        e4m3x4_f16(vb, vlo, vhi);
        {
          const int kbyte = 64 * hk + d4, vbyte = 2 * d4;
          const uint32_t ka = knew + j * 128 + (((kbyte >> 4) ^ (j & 7)) << 4) + (kbyte & 15);
          const uint32_t kz = knew + (8 + j) * 128 + (((kbyte >> 4) ^ ((8 + j) & 7)) << 4) + (kbyte & 15);
          const uint32_t va = vnew + j * 128 + (((vbyte >> 4) ^ (j & 7)) << 4) + (vbyte & 15);
          const uint32_t vz = vnew + (8 + j) * 128 + (((vbyte >> 4) ^ ((8 + j) & 7)) << 4) + (vbyte & 15);
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(kz), "r"(0u) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(vz), "r"(0u), "r"(0u) : "memory");
        }
        fence_async();   // the mini-tile's smem -> visible to this warpgroup's wgmma (after the barrier below)
      }
      uint32_t qa[2][4];   // (QRS) Q A fragments in registers
      {
        // Q tile rows: M-row r = 16 w + 8 u + g' <-> (token 2 w + u, q-head g'); thread wt: row wt >> 1, half wt & 1
        const int r = wt >> 1, jq = 2 * (r >> 4) + ((r >> 3) & 1);
        q_row32(p, b * 8 + jq, 16 * hp + 8 * hk + (r & 7), jq, wt & 1, co.cs, qt, r, hk);
        fence_async();       // generic-proxy Q stores -> visible to the async proxy (wgmma) after the barrier
        nbar(wgbar, 128);    // the whole Q tile written before any of this warpgroup's wgmmas read it
        // (QRS) this thread's A fragments of its head's Q (wgmma m64nNk32 e4m3 register layout: warp w rows 16 w + g /
        // + 8, k-step ks bytes 4 q .. + 3 / 16 + 4 q .. + 3 of the step), read once from the swizzled tile
        const int qw = wt >> 5, qg = (wt & 31) >> 2, qq = wt & 3, qr0 = 16 * qw + qg, qr1 = qr0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int c0 = 4 * hk + 2 * ks;
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][0]) : "r"(qt + qr0 * 128 + ((c0 ^ (qr0 & 7)) << 4) + 4 * qq));
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][1]) : "r"(qt + qr1 * 128 + ((c0 ^ (qr1 & 7)) << 4) + 4 * qq));
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][2]) : "r"(qt + qr0 * 128 + (((c0 + 1) ^ (qr0 & 7)) << 4) + 4 * qq));
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][3]) : "r"(qt + qr1 * 128 + (((c0 + 1) ^ (qr1 & 7)) << 4) + 4 * qq));
        }
      }
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f; lacc[0] = lacc[1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      // ---- two 128-key tiles per iteration held as two S sets: QK(t0), wait 0 (also retires the
      // previous PV), QK(t1), the S_a half of the max tree, wait 0, one row-max update / rescale check per 256 keys,
      // the exponentials and E4M3 packs of both sets, one 8-k-step PV. An odd segment is padded by the loaders with a
      // zero-filled tile (masked: its columns are >= lim). ----
      uint32_t ap[8][4];
      #pragma unroll
      for (int i = 0; i < 8; ++i) ap[i][0] = ap[i][1] = ap[i][2] = ap[i][3] = 0u;
      float sa[16][4], sb[16][4];
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        sa[i][0] = sa[i][1] = sa[i][2] = sa[i][3] = 0.f;
        sb[i][0] = sb[i][1] = sb[i][2] = sb[i][3] = 0.f;
      }
      const int tgu = __shfl_sync(0xffffffffu, tg, 0), ntu = __shfl_sync(0xffffffffu, (sg.ntile + 1) >> 1, 0);
      const int klim = min(sg.pos_e, sg.seq);   // gathered keys are the positions < klim of this segment
      bool full_ok = false;   // both tiles of the next iteration already seen landed (early test)
      if (ntu > 0) {
        int it = 0;
        #pragma unroll 1
        do {
          const int t0 = tgu + 2 * it, t1 = t0 + 1, s0 = t0 % (unsigned)VDK, s1 = t1 % (unsigned)VDK;
          if (!full_ok) {
            mb_wait(D3_MB(full, s0), (t0 / (unsigned)VDK) & 1);
            mb_wait(D3_MB(full, s1), (t1 / (unsigned)VDK) & 1);
          }
          fence_async();   // the cp.async writes (generic proxy) -> visible to this thread's wgmma (async proxy)
          uint64_t ka0, ka1, kb0, kb1, qd0, qd1;
          desc2(st0 + s0 * VSTAGE + 64 * hk, 2, ka0, ka1);
          desc2(st0 + s1 * VSTAGE + 64 * hk, 2, kb0, kb1);
          desc2(qt + 64 * hk, 2, qd0, qd1);
          fence_regs(sa); fence_regs(sb);
          wgmma_fence();
          wgmma_qk128_0(sa, qa[0][0], qa[0][1], qa[0][2], qa[0][3], ka0);   // (QRS) A = Q from registers
          wgmma_qk128(sa, qa[1][0], qa[1][1], qa[1][2], qa[1][3], ka1);
          wgmma_commit();
          wgmma_wait<0>();   // QK(t0) done, and the previous iteration's PV before it: ap / its V^T buffers are free
          fence_regs(sa); fence_regs(o); fence_regs(ap); fence_regs(sb);
          wgmma_fence();
          wgmma_qk128_0(sb, qa[0][0], qa[0][1], qa[0][2], qa[0][3], kb0);
          wgmma_qk128(sb, qa[1][0], qa[1][1], qa[1][2], qa[1][3], kb1);
          wgmma_commit();
          lacc[0] += o[8][0]; lacc[1] += o[8][2];   // the previous PV's row sums -> fp32 (FP8 tensor-core sums: ~14 bits)
          o[8][0] = o[8][1] = o[8][2] = o[8][3] = 0.f;
          if (it > 0) {
            __syncwarp();
            if (lane == 0) {
              mb_arrive(D3_MB(vfree, (t0 - 2) % (unsigned)NVB));
              mb_arrive(D3_MB(vfree, (t1 - 2) % (unsigned)NVB));
            }
          }
          const int va = t0 % (unsigned)NVB, vbb = t1 % (unsigned)NVB;
          const bool v_ok = mb_test(D3_MB(vready, va), (t0 / (unsigned)NVB) & 1) &&
                            mb_test(D3_MB(vready, vbb), (t1 / (unsigned)NVB) & 1);
          const int tp = sg.pos_s + 2 * it * VT;
          const bool edge = (tp + 2 * VT > klim) || (p.window && tp < sg.lo + 8);
          if (edge) {
            // gathered keys are < seq <= every query position: only the column bound (segment end / seq) and, on
            // the request's first tile (always t0 of an iteration), the window start (first n8 block only) can mask
            d3_mask(sa, klim - (tp + 2 * q));
            if (p.window && tp < sg.lo + 8) {
              const int L0 = sg.seq - p.window + 1 + 2 * cw - (tp + 2 * q);   // row g: c >= L0; row g+8: c >= L0 + 1
              #pragma unroll
              for (int e = 0; e < 2; ++e) {
                if (e < L0) sa[0][e] = -INFINITY;
                if (e < L0 + 1) sa[0][2 + e] = -INFINITY;
              }
            }
          }
          float ra0, ra1;
          d3_rowmax(sa, ra0, ra1);
          wgmma_wait<0>();   // QK(t1)
          fence_regs(sb);
          __syncwarp();
          if (lane == 0) { mb_arrive(D3_MB(kfree, s0)); mb_arrive(D3_MB(kfree, s1)); }   // this warp's K reads done
          if (edge) d3_mask(sb, klim - (tp + VT + 2 * q));
          nbar(5 + hk, 256);                      // my turn (the other head finished its previous row max)
          full_ok = (it + 1 < ntu) && mb_test(D3_MB(full, (t0 + 2) % (unsigned)VDK), ((t0 + 2) / (unsigned)VDK) & 1) &&
                    mb_test(D3_MB(full, (t1 + 2) % (unsigned)VDK), ((t1 + 2) / (unsigned)VDK) & 1);
          float rb0 = -INFINITY, rb1 = -INFINITY, b0, b1;
          d3_rowmax(sb, rb0, rb1);
          d3_max_update(fmaxf(ra0, rb0), fmaxf(ra1, rb1), qk_log2, m, o, lacc, b0, b1);
          if (hk == 0 || (tgu >> 1) + it + 1 < (ntot >> 1))   // hand over (head 1: not after its last iteration)
            asm volatile("bar.arrive %2, 256;\n" : "+f"(b0), "+f"(b1) : "r"(6 - hk) : "memory");
          d3_exps(sa, qk_log2, b0, b1);
          d3_exps(sb, qk_log2, b0, b1);
          d3_pack(sa, &ap[0]);
          d3_pack(sb, &ap[4]);
          const uint32_t vta = v16b + va * (2 * VT8) + hk * VT8, vtb = v16b + vbb * (2 * VT8) + hk * VT8;
          uint64_t vd[8];
          desc2(vta, 2, vd[0], vd[1]);
          desc2(vta + 64, 2, vd[2], vd[3]);
          desc2(vtb, 2, vd[4], vd[5]);
          desc2(vtb + 64, 2, vd[6], vd[7]);
          if (!v_ok) {   // the loaders transposed both tiles' V
            mb_wait(D3_MB(vready, va), (t0 / (unsigned)NVB) & 1);
            mb_wait(D3_MB(vready, vbb), (t1 / (unsigned)NVB) & 1);
          }
          fence_regs(o); fence_regs(ap);
          wgmma_fence();
          #pragma unroll
          for (int j = 0; j < 8; ++j) wgmma_pv72e(o, ap[j][0], ap[j][1], ap[j][2], ap[j][3], vd[j]);
          wgmma_commit();
          fence_regs(o);
        } while (++it < ntu);
        wgmma_wait<0>();
        fence_regs(o); fence_regs(ap);
        __syncwarp();
        if (lane == 0) {   // the last iteration's V^T buffers
          mb_arrive(D3_MB(vfree, (tgu + 2 * ntu - 2) % (unsigned)NVB));
          mb_arrive(D3_MB(vfree, (tgu + 2 * ntu - 1) % (unsigned)NVB));
        }
      }

      if (j1 > j0) {
        // ---- the block's new tokens j0 .. j1-1 (causal) from the smem mini-tile ----
        nbar(wgbar, 128);   // every thread's new rows are in smem (each fenced its own stores)
        uint64_t nd0, nd1, qd0, qd1, vn0, vn1, vn2, vn3;
        desc2(knew + 64 * hk, 2, nd0, nd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        desc4v(vnew, ones, vn0, vn1, vn2, vn3);
        float sn[2][4];
        fence_regs(o);
        wgmma_fence();
        wgmma_qk16_0(sn, qa[0][0], qa[0][1], qa[0][2], qa[0][3], nd0);   // (QRS)
        wgmma_qk16(sn, qa[1][0], qa[1][1], qa[1][2], qa[1][3], nd1);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(sn);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int jp = 8 * nt + 2 * q + e;
            const bool ok = jp >= j0 && jp < j1;
            if (!(ok && jp <= 2 * cw)) sn[nt][e] = -INFINITY;
            if (!(ok && jp <= 2 * cw + 1)) sn[nt][2 + e] = -INFINITY;
          }
        }
        softmax_rows(sn, qk_log2, m, o, -1, lacc);
        const uint32_t pa0 = pack_h2(sn[0][0], sn[0][1]), pa1 = pack_h2(sn[0][2], sn[0][3]);
        const uint32_t pa2 = pack_h2(sn[1][0], sn[1][1]), pa3 = pack_h2(sn[1][2], sn[1][3]);
        fence_regs(o);
        wgmma_fence();
        wgmma_pv72(o, pa0, pa1, pa2, pa3, vn0);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(o);
      }
      // ---- this segment's partial: rows r = token * 16 + 8 hk + g ----
      l[0] = o[8][0]; l[1] = o[8][2];   // row sums from the ones columns (already complete over the quad)
 l[0] += lacc[0]; l[1] += lacc[1];
      const int r0 = (2 * cw) * 16 + 8 * hk + g, r1 = r0 + 16;
      #pragma unroll
      for (int jn = 0; jn < 8; ++jn) {
        const int d = 8 * jn + 2 * q;
        *reinterpret_cast<float2*>(po + r0 * 64 + d) = make_float2(o[jn][0], o[jn][1]);
        *reinterpret_cast<float2*>(po + r1 * 64 + d) = make_float2(o[jn][2], o[jn][3]);
      }
      if (q == 0) { pml[r0] = make_float2(m[0], l[0]); pml[r1] = make_float2(m[1], l[1]); }
      nbar(2, 256);   // both heads' partial rows written (also: co.* reuse for the next segment)
      if (ct == 0) {
        __threadfence();
        atomicAdd(p.cnt + hp * B + b, 1);
      }
      tg += ntk_of(sg);
    }

    // ---------------- combine: this unit's share of each of its requests' rows (8 consumer warps) ----------------
    float* scratch = reinterpret_cast<float*>(dsm + (v16b - d0));   // the f16 V tiles are free now (loaders done)
    const int cwarp = ct >> 5;   // 0..7
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
      const int x0 = hd.pref[b];
      int nseg, k, clo = 0, ncomb;
      if (dense) {
        clo = (int)(((long long)(x0 + hd.xph + 1) * U - 1) / N);   // the CTA holding the request's first real token
        const int chi = (int)(((long long)hd.pref[b + 1] * U - 1) / N);
        nseg = chi - clo + 1; k = c - clo;
        ncomb = nseg;
        // the request's rows are combined by the CTAs whose last real request it is: CTA chi drops out when it also
        // holds real tokens of request b + 1 (it combines b + 1); a request inside one CTA keeps that CTA
        if (chi > clo && (int)((long long)(chi + 1) * N / U) > hd.pref[b + 1] + hd.xph) ncomb = nseg - 1;
      } else { nseg = hd.pref[b + 1] - x0; k = t0 - x0; ncomb = nseg; }
      const int nco = min(ncomb, RV);   // the request's combiners that own rows (k < RV)
      if (k >= nco) continue;            // not a combiner of this request
      int* cntb = p.cnt + hp * B + b;
      int* doneb = p.cnt + (p.HP + hp) * B + b;
      int dold = 0;
      if (ct == 0) {
        while (ld_relaxed(cntb) < nseg) { }
        (void)ld_acquire(cntb);   // one acquire: the segments' partials are visible
        dold = atomicAdd(doneb, 1);   // checked after this CTA's rows (the round trip overlaps them)
      }
      nbar(2, 256);
      auto rows = [&]() {
      const int nr = (k < RV) ? (RV - k + ncomb - 1) / ncomb : 0;   // rows k, k + ncomb, ...
      const int P = (nr >= 8 || nr == 0) ? 1 : 8 / nr;
      const int items = nr * P;
      const size_t sbase = (size_t)hp * (U + B) + b;
      // fast path: R rows per warp at a time (rows i0 + 8 u), every load of all of them issued before any merge
      auto fastp = [&](auto RT, auto ST) {
        constexpr int R = decltype(RT)::value, S = decltype(ST)::value;
        for (int i0 = cwarp; i0 < nr; i0 += 8 * R) {
          float2 ml[R][S], ov[R][S];
          uint32_t gu[R];
          #pragma unroll
          for (int u = 0; u < R; ++u) {
            const int ri = i0 + 8 * u, r = k + ri * ncomb;
            const bool ok = ri < nr;
            gu[u] = ok ? gate_ld(p, hp, b, r, lane) : 0u;
            #pragma unroll
            for (int t = 0; t < S; ++t) {
              ml[u][t] = make_float2(-INFINITY, 0.f); ov[u][t] = make_float2(0.f, 0.f);
              if (ok && t < nseg) {
                const size_t sidx = sbase + clo + t;
                ml[u][t] = __ldcg(p.part_ml + sidx * RV + r);
                ov[u][t] = __ldcg(reinterpret_cast<const float2*>(p.part_o + (sidx * RV + r) * 64) + lane);
              }
            }
          }
          #pragma unroll
          for (int u = 0; u < R; ++u) {
            const int ri = i0 + 8 * u, r = k + ri * ncomb;
            if (ri < nr) {
              float M = -INFINITY;
              #pragma unroll
              for (int t = 0; t < S; ++t) M = fmaxf(M, ml[u][t].x);
              float a0 = 0.f, a1 = 0.f, den = 0.f;
              #pragma unroll
              for (int t = 0; t < S; ++t) {
                const float w = (ml[u][t].x == -INFINITY) ? 0.f : ex2(ml[u][t].x - M);
                a0 += w * ov[u][t].x; a1 += w * ov[u][t].y; den += w * ml[u][t].y;
              }
              finish_row(p, hp, b, r, a0, a1, den, lane, gu[u], vsc);
            }
          }
        }
      };
      if (dense && P == 1 && nseg <= 6) { fastp(std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{}); return; }
      if (dense && P == 1 && nseg <= 12) { fastp(std::integral_constant<int, 2>{}, std::integral_constant<int, 12>{}); return; }
      // generic path: the max first (lanes over the partials), then batches of 8 partials; P > 1: the gate of
      // the row this warp finishes after the cross-warp merge is prefetched
      const uint32_t gpre = (P > 1 && cwarp < nr) ? gate_ld(p, hp, b, k + cwarp * ncomb, lane) : 0u;
      for (int it = cwarp; it < items; it += 8) {
        const int ri = it / P, pc = it % P, r = k + ri * ncomb;
        const int tb = pc * nseg / P, te = (pc + 1) * nseg / P;
        const uint32_t gu = (P == 1) ? gate_ld(p, hp, b, r, lane) : 0u;
        float M = -INFINITY;
        for (int t = tb + lane; t < te; t += 32) {
          const int cc = dense ? clo + t : (int)(((long long)(x0 + t + 1) * U - 1) / N);
          M = fmaxf(M, __ldcg(p.part_ml + (sbase + cc) * RV + r).x);
        }
        M = warp_max(M);
        float a0 = 0.f, a1 = 0.f, den = 0.f;
        for (int t8 = tb; t8 < te; t8 += 8) {
          float2 ml[8], ov[8];
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            ml[u] = make_float2(-INFINITY, 0.f); ov[u] = make_float2(0.f, 0.f);
            if (t8 + u < te) {
              const int t = t8 + u;
              const int cc = dense ? clo + t : (int)(((long long)(x0 + t + 1) * U - 1) / N);
              const size_t sidx = sbase + cc;
              ml[u] = __ldcg(p.part_ml + sidx * RV + r);
              ov[u] = __ldcg(reinterpret_cast<const float2*>(p.part_o + (sidx * RV + r) * 64) + lane);
            }
          }
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const float w = (ml[u].x == -INFINITY) ? 0.f : ex2(ml[u].x - M);
            a0 += w * ov[u].x; a1 += w * ov[u].y; den += w * ml[u].y;
          }
        }
        if (P == 1) {
          finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
        } else {
          float* sc = scratch + it * 68;
          sc[2 * lane] = a0; sc[2 * lane + 1] = a1;
          if (lane == 0) { sc[64] = M; sc[65] = den; }
        }
      }
      if (P > 1) {
        nbar(2, 256);
        for (int ri = cwarp; ri < nr; ri += 8) {
          const uint32_t gu = (ri == cwarp) ? gpre : gate_ld(p, hp, b, k + ri * ncomb, lane);
          float M = -INFINITY;
          for (int pc = 0; pc < P; ++pc) M = fmaxf(M, scratch[(ri * P + pc) * 68 + 64]);
          float a0 = 0.f, a1 = 0.f, den = 0.f;
          for (int pc = 0; pc < P; ++pc) {
            const float* sc = scratch + (ri * P + pc) * 68;
            const float w = (sc[64] == -INFINITY) ? 0.f : ex2(sc[64] - M);
            a0 += w * sc[2 * lane]; a1 += w * sc[2 * lane + 1]; den += w * sc[65];
          }
          finish_row(p, hp, b, k + ri * ncomb, a0, a1, den, lane, gu, vsc);
        }
        nbar(2, 256);
      }
      };
      rows();
      if (ct == 0 && dold == nco - 1) {   // the last combiner: every combiner is past its poll -> reset (next launch)
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(cntb), "r"(0) : "memory");
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(doneb), "r"(0) : "memory");
      }
    }
  }
  // exit: the counters were reset by each request's last combiner (graph-replay safe)
}

static int vsmem_f8() { return VHDR_BYTES + 2 * 2048 + 1024 + 8192 + VD2 * VSTAGE + NVB * 2 * VT8 + 4 * 2048 + PRING * 1024; }

void verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                    torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                    int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t xph) {
  Params prm = {};
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.pt_stride = (int)page_table.size(1);
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.row_bytes = (int)(Hkv * 64);
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.part_o = part_o.data_ptr<float>();
  prm.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  prm.cnt = cnt.data_ptr<int>();
  prm.B = (int)B; prm.Hq = (int)Hq; prm.Hkv = (int)Hkv; prm.HP = (int)(Hkv / 2);
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.G = (int)G; prm.KC = (int)KC;
  prm.xph = (int)xph;
  prm.qk_log2 = (float)qk_log2;
  TORCH_CHECK(KC == 0 && B >= 2, "D3 verify extension: flattened B >= 2 (MODE 2) only");
  const int smem = vsmem_f8();
  void (*kfn)(const Params) = vkernel<2>;
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  dim3 grid(prm.G, prm.HP);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = dim3((!KC && B >= 2) ? NLDW2 * 32 + 256 : VTHR); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  int na = 0;
  cfg.attrs = at; cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, kfn, prm);
}

}  // namespace w8

void w8_verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                         torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                         int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t xph) {
  w8::verify_forward(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq, out,
                       part_o, part_ml, cnt, B, Hq, Hkv, page_size, window, rope, G, KC, qk_log2, xph);
}
"""


_W8_CPP_SRC = r"""
#include <torch/extension.h>
void w8_verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                         torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                         int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t xph);
"""


def _w8_ext():
    return _load("w8", _W8_CPP_SRC, _W8_CUDA_SRC, ["w8_verify_forward"])


def _w_ext():
    return _load("w", _W_CPP_SRC, _W_CUDA_SRC, ["w_verify_forward", "w_max_clusters"])


_W_WS = {}
_W_VT = 128
_W_MAXCL = {}


def _w_cluster_size(B, HP, window, nsm):
    """Sliding layers: CTAs per request (a cluster of <= 8 sharing partials through DSMEM), the largest size whose
    B * HP clusters are all co-resident; 0 = flattened path."""
    if not window:
        return 0
    ext = _w_ext()
    kc = min(8, nsm // (B * HP), -(-(window + 7) // _W_VT))
    while kc >= 2:   # (>= 2: a CTA's combine rows fit the 64-row gate buffer)
        if kc not in _W_MAXCL:
            _W_MAXCL[kc] = int(ext.w_max_clusters(kc))
        if _W_MAXCL[kc] >= B * HP:
            return kc
        kc -= 1
    return 0


_W_FULL_CL_SHORT = 4608   # full layers whose page table spans at most this many tokens always take the cluster path
_W_XPH = 384              # phantom tokens per request in the flattened split (~ a segment start's cost)
_W_XPH_LONG = 544         # ... when every CTA's range is long (B max_tokens >= _W_XPH_LONG_MIN G)
_W_XPH_LONG_MIN = 3072
_W8_MIN_TOK = 6144        # the D3 extension serves flattened B >= 2 calls with B x per-request tokens >= this x G
_W8_XPH_LONG = 672        # the long-range phantom tokens on the D3 path (544 + odd-segment padding)


def _w_full_cluster_size(B, HP, max_tokens, nsm):
    """Full layers: the per-request cluster path (keys [0, seq)) when the contexts are short or its tiles per CTA stay
    within 3 of the flattened split's; 0 = flattened."""
    kc = _w_cluster_size(B, HP, max(max_tokens, 2 * _W_VT), nsm)
    if not kc:
        return 0
    T = -(-max_tokens // _W_VT)
    cl = -(-T // kc)
    gf = _w_grid_size(B, HP, 0, max_tokens, nsm)
    fl = -(-(B * T) // gf)
    return kc if (max_tokens <= _W_FULL_CL_SHORT or cl <= fl + 3) else 0


def _w_grid_size(B, HP, window, max_tokens, nsm):
    """CTAs per KV-head pair; one split-K unit of >= _W_VT tokens per CTA."""
    per_req = (window - 1 + 8) if window else max_tokens
    return max(1, min(max(1, nsm // HP), -(-(B * per_req) // _W_VT)))


def attn_verify_431(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, batch, q_len,
                    num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, out=None):
    """Verify block (q_len 8), general path: warp-specialized wgmma kernel (8 loader warps + 2 consumer warpgroups),
    per-request clusters (sliding / short full layers) or a flattened split with a global combine; flattened calls
    at B >= 2 with long per-CTA ranges take the D3 extension. Returns bf16 [B*8, Hq*64]."""
    B, L, Hq, Hkv = batch, q_len, num_q_heads, num_kv_heads
    assert L == 8 and Hq == 8 * Hkv and Hkv % 2 == 0 and B <= 256
    dev = qkv.device
    HP = Hkv // 2
    max_tokens = page_table.shape[1] * page_size
    nsm = _num_sms(dev)
    KC = _w_cluster_size(B, HP, window, nsm)
    if not KC and not window:
        KC = _w_full_cluster_size(B, HP, max_tokens, nsm)
    G = B * KC if KC else _w_grid_size(B, HP, window, max_tokens, nsm)
    use_d3 = not KC and B >= 2 and B * ((window - 1 + 8) if window else max_tokens) >= _W8_MIN_TOK * G
    # flattened split: phantom tokens at each request's start (its segment overheads), shapes only
    xph = 0 if (KC or B < 2) else \
        min((_W8_XPH_LONG if use_d3 else _W_XPH_LONG) if B * max_tokens >= _W_XPH_LONG_MIN * G else _W_XPH,
            (B * max_tokens) // (4 * G))
    key = (str(dev), B, HP, G)
    ws = _W_WS.get(key)
    if ws is None:
        ws = _W_WS[key] = (torch.empty((HP, G + B, 128, 64), dtype=torch.float32, device=dev),
                           torch.empty((HP, G + B, 128, 2), dtype=torch.float32, device=dev),
                           torch.zeros(2 * HP * B + HP, dtype=torch.int32, device=dev))
    if out is None:
        out = torch.empty((B * L, Hq * 64), dtype=torch.bfloat16, device=dev)
    qk_log2 = sm_scale * qk_scale_factor * 1.4426950408889634
    fwd = _w8_ext().w8_verify_forward if use_d3 else _w_ext().w_verify_forward
    fwd(qkv.view(B * L, -1), seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale,
        _inv_freq(rope_theta, dev), out, ws[0], ws[1], ws[2], B, Hq, Hkv, page_size, window, 1 if rope_theta else 0,
        G, KC, qk_log2, xph)
    return out


# ======== batch-1 sliding layers (tp8 heads): verify block (slide_kernel) and decode step (slide1_kernel) ========
_B1_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>

namespace b1 {

#define RMS_EPS 1e-5f

struct Params {
  const __nv_bfloat16* qkv; int qkv_stride;
  const int* seq_lens;
  const int64_t* cache_loc;
  const int* page_table;
  uint8_t* k_cache; uint8_t* v_cache;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  int Hq, Hkv, page_shift, window, rope, pdl;
  long long cap;            // full: page-table capacity in tokens (static key split)
  uint32_t* part_o; float2* part_ml; unsigned long long* cnt;   // full: global combine workspace
  float qk_log2;   // sm_scale * qk_scale_factor * log2(e) (times k_scale in the kernel)
  long long* trace;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }

// O (64 x 64) += P (64 x 16, f16 registers) V (16 x 64, f16 smem, MN-major)
__device__ __forceinline__ void wgmma_pv(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> __device__ __forceinline__ void fence_regs(float (&d)[N][4]) {
  #pragma unroll
  for (int i = 0; i < N; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ void desc4(uint32_t saddr, uint32_t step, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3) {
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  uint32_t l0, l1, l2, l3;
  asm volatile("add.u32 %0, %4, 0;\n add.u32 %1, %4, %5;\n add.u32 %2, %1, %5;\n add.u32 %3, %2, %5;\n"
               : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "r"(lo), "r"(step));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d0) : "r"(l0), "r"(0x40000040u));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d1) : "r"(l1), "r"(0x40000040u));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d2) : "r"(l2), "r"(0x40000040u));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d3) : "r"(l3), "r"(0x40000040u));
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// cos / sin of fl(pos * inv_freq) (fp32 product, as the reference), reduced mod 2 pi in double.
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}
// ---- mbarrier / cluster ----
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_wait_par0(uint32_t a) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void fence_mbar_init_cluster() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r;
}
__device__ __forceinline__ void st_async4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(__float_as_uint(y)), "r"(bar) : "memory");
}

// ======================= sliding layers, batch 1: 4 clusters (KV head x token half) x CS CTAs =======================
// Cluster cl = (h = cl / 2, t2 = cl % 2): KV head h, block tokens 4 t2 .. 4 t2 + 3 (32 real rows: warp w = token
// 4 t2 + w, row g = q-head 8 h + g; the wgmma's rows g + 8 are zero padding: Q = 0, P = 0, never read).
// CTA rank r: cached keys [c0, c0 + len), c0 = lo + r n / CS (len <= 128) in tile columns 0..len-1; the last CTA
// also the block's 8 new keys in columns 128..135 (computed here, never gathered); QK m64n136k32, PV 9 x m64n64k16.
// smem (from a 1024-aligned base): K tile [144][128 B] (128B swizzle, head h's 64 B half), f16 V [144][128 B]
// (128B swizzle), V staging [128][64 B], RoPE table [8][32] float2, receive slots [CS][2 rows][144 B], mbarrier.
constexpr int OFF_KT = 0, OFF_V16 = 18432, OFF_V8 = 36864, OFF_CS = 45056, OFF_RECV = 47104, RSLOT = 256;
// (MRG / MLP) receive: data [CS][RPO][128 B] (CS RPO = 32), then ML [CS][RPO][m, l], W [RPO][CS] f32
constexpr int OFF_RECV_ML = OFF_RECV + 32 * RSLOT, OFF_RECV_W = OFF_RECV_ML + 256;   // (MLP) ML [CS][RPO][m, l]
constexpr int OFF_MBAR = OFF_RECV_W + 128, SL_USED = OFF_MBAR + 16;
constexpr int SL_SMEM = 120 * 1024;   // > 114 KB: one CTA per SM
static_assert(SL_USED + 1024 <= SL_SMEM, "smem");
__device__ __forceinline__ void wgmma_qk136_0(float (&d)[17][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, %72, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]), "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]), "=f"(d[14][0]), "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3]), "=f"(d[15][0]), "=f"(d[15][1]), "=f"(d[15][2]), "=f"(d[15][3]), "=f"(d[16][0]), "=f"(d[16][1]), "=f"(d[16][2]), "=f"(d[16][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_qk136(float (&d)[17][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, %72, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]), "+f"(d[16][0]), "+f"(d[16][1]), "+f"(d[16][2]), "+f"(d[16][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ uint64_t desc1(uint32_t saddr) {
  uint64_t d;
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d) : "r"(lo), "r"(0x40000040u));
  return d;
}

// (BSW) owner word `lane` of a receive slot of row index ri holds dims d0, d0 + 1 (writer: chunk u of lane q at
// 16 B position (4 u + q + 4 (ri & 3)) & 15; slide1 passes ri 0)
__device__ __forceinline__ int bsw_d0(int lane, int ri) {
  const int v = ((lane >> 1) - 4 * (ri & 3)) & 15;
  return 8 * (2 * (v >> 2) + (lane & 1)) + 2 * (v & 3);
}
template <int CS>
__global__ void __launch_bounds__(128, 1) slide_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm_raw[];
  const uint32_t raw = smem_u32(dsm_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* dsm = dsm_raw + (base - raw);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  constexpr int RPO = 32 / CS;                  // real rows owned per CTA
  const int cl = blockIdx.x / CS, h = cl >> 1, t2 = cl & 1;
  const int r = (int)cluster_rank();            // == blockIdx.x % CS
  const int j = 4 * t2 + w;                     // this warp's block token
  const uint32_t KT = base + OFF_KT, V16 = base + OFF_V16, V8 = base + OFF_V8;
  float2* cs = reinterpret_cast<float2*>(dsm + OFF_CS);
  const uint32_t RECV = base + OFF_RECV, MBAR = base + OFF_MBAR;
  const uint32_t RECV_ML = base + OFF_RECV_ML, RECV_W = base + OFF_RECV_W;   // (MLP)
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(p.seq_lens));   // first: heads the dependent chain
  if (tid == 0) {
    mbar_init(MBAR, 1);
    mbar_arrive_expect_tx(MBAR, (uint32_t)(RPO * CS * 256));   // (EML) data only
    mbar_init(MBAR + 8, 1);   // (EML) MLBAR: the partial maxima / sums
    mbar_arrive_expect_tx(MBAR + 8, (uint32_t)(RPO * CS * 8));
    fence_mbar_init_cluster();
  }
  cluster_arrive_relaxed();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // ---- qkv (the previous kernel's output): standalone = issued first; PDL secondary = only after
  // griddepcontrol.wait (below, after the gathers). L2-coherent loads only (never the .nc / L1 path). ----
  const bool nk = (r == CS - 1);   // this CTA also attends the block's 8 new keys
  const int jn = tid >> 4, d4 = 4 * (tid & 15);
  uint2 qv[4];
  uint32_t gu = 0u;
  uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
  long long crow = 0;
  auto load_qkv = [&]() {
    const __nv_bfloat16* src = p.qkv + (size_t)j * p.qkv_stride + (8 * h + g) * 64 + 4 * q;
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __ldcg(reinterpret_cast<const uint2*>(src + 16 * i));
    if (w < RPO) {   // (MRG) owner lane: row RPO r + w, dims d0, d0 + 1 (f16x2 word `lane`: 8 q + k2)
      const int rho = RPO * r + w;
      const int d0 = bsw_d0(lane, w);   // (BSW)
      const unsigned int* gp = reinterpret_cast<const unsigned int*>(p.qkv + (size_t)(4 * t2 + (rho >> 3)) * p.qkv_stride +
                                                                     (p.Hq + 2 * p.Hkv) * 64 + (8 * h + (rho & 7)) * 64 + d0);
      gu = __ldcg(gp);
    }
    if (nk) {
      const __nv_bfloat16* rp = p.qkv + (size_t)jn * p.qkv_stride;
      kk = __ldcg(reinterpret_cast<const uint2*>(rp + (p.Hq + h) * 64 + d4));
      vv = __ldcg(reinterpret_cast<const uint2*>(rp + (p.Hq + p.Hkv + h) * 64 + d4));
    }
  };
  // ---- inputs that the PDL primary does not write ----
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  if (nk) crow = __ldg(reinterpret_cast<const long long*>(p.cache_loc) + jn);
  if (!p.pdl) load_qkv();
  const int lo = max(0, seq - (p.window - 1));
  const int n = seq - lo;
  const int c0 = lo + (r * n) / CS, len = lo + ((r + 1) * n) / CS - c0;   // <= 128 keys
  const bool nke = nk && !p.pdl;
  // the new-key block as a lambda: standalone (no PDL), the last CTA runs it inside its page-table
  // wait, before the gathers issue (qkv was read at the start), so it no longer extends its post-gather path
  auto nk_build = [&]() {
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
    float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
    if (p.rope) {
      const float2 e0 = cs[jn * 32 + 2 * (tid & 15)], e1 = cs[jn * 32 + 2 * (tid & 15) + 1];
      const float y0 = x0 * e0.x - x1 * e0.y, y1 = x0 * e0.y + x1 * e0.x;
      const float y2 = x2 * e1.x - x3 * e1.y, y3 = x2 * e1.y + x3 * e1.x;
      x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }
    const float iks = 1.f / ks, ivs = 1.f / vs;
    const uint32_t kb = pack4(x0 * iks, x1 * iks, x2 * iks, x3 * iks);
    const uint32_t vb = pack4(__low2float(v2[0]) * ivs, __high2float(v2[0]) * ivs, __low2float(v2[1]) * ivs,
                              __high2float(v2[1]) * ivs);
    if (t2 == 0) {
      *reinterpret_cast<uint32_t*>(p.k_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = kb;
      *reinterpret_cast<uint32_t*>(p.v_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = vb;
    }
    uint32_t vlo, vhi;
    e4m3x4_f16(vb, vlo, vhi);
    const int kr = 128 + jn, kbyte = 64 * h + d4, vbyte = 2 * d4;
    const uint32_t ka = KT + kr * 128 + (((kbyte >> 4) ^ (kr & 7)) << 4) + (kbyte & 15);
    const uint32_t va = V16 + kr * 128 + (((vbyte >> 4) ^ (kr & 7)) << 4) + (vbyte & 15);
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
  };
  {
    // warp w: keys [32 w, 32 w + 32): page-table entry of key 32 w + lane, then 4 rounds of 8 keys x 4 lanes x 16 B
    // for K and for V (one warp instruction covers 8 rows: coalesced 64 B pieces)
    const int sh = p.page_shift;
    const int e = (32 * w + lane < len) ? __ldg(p.page_table + ((c0 + 32 * w + lane) >> sh)) : 0;
    if (nke) {   // CTA-uniform: standalone launch, last CTA of the cluster
      if (p.rope) { cs[tid] = rope_cs(seq + (tid >> 5), invf); cs[tid + 128] = rope_cs(seq + 4 + (tid >> 5), invf); }
      __syncthreads();   // RoPE table (the new keys' positions)
      nk_build();
    }
    const int c = lane & 3;
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int kl = 8 * jj + (lane >> 2), key = 32 * w + kl, pos = c0 + key;
      const int ee = __shfl_sync(0xffffffffu, e, kl);
      if (key < len) {
        const size_t row = sh ? (((size_t)ee << sh) + (size_t)(pos & ((1 << sh) - 1))) : (size_t)ee;
        const size_t go = row * (size_t)(p.Hkv * 64) + (size_t)h * 64 + 16 * c;
        cp_async16(KT + key * 128 + (((4 * h + c) ^ (key & 7)) << 4), p.k_cache + go, 16);
        cp_async16(V8 + key * 64 + 16 * c, p.v_cache + go, 16);
      }
    }
    cp_commit();
  }
  // RoPE table: cos / sin of the block's 8 positions x 32 frequencies (Q rows and new keys), under the gathers
  if (p.rope && !nke) { cs[tid] = rope_cs(seq + (tid >> 5), invf); cs[tid + 128] = rope_cs(seq + 4 + (tid >> 5), invf); }
  if (p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    load_qkv();
  }
  __syncthreads();   // RoPE table

  // ---- Q of the real row (token j, q-head 8 h + g): RMS-normalized, RoPE'd, E4M3 A fragments (rows g + 8 = 0) ----
  uint32_t fq[4];
  {
    float x[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].x);
      const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].y);
      x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(b); x[4 * i + 3] = __high2float(b);
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = fmaf(x[4 * k], x[4 * k], s0); s1 = fmaf(x[4 * k + 1], x[4 * k + 1], s1);
      s2 = fmaf(x[4 * k + 2], x[4 * k + 2], s2); s3 = fmaf(x[4 * k + 3], x[4 * k + 3], s3);
    }
    float ss = (s0 + s1) + (s2 + s3);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    #pragma unroll
    for (int k = 0; k < 16; ++k) x[k] *= rn;
    if (p.rope) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const float2 cc = cs[j * 32 + 8 * i + 2 * q + pp];
          const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
          x[4 * i + 2 * pp] = x0 * cc.x - x1 * cc.y;
          x[4 * i + 2 * pp + 1] = x0 * cc.y + x1 * cc.x;
        }
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) fq[i] = pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
  }
  float gs0 = 0.f, gs1 = 0.f;
  if (w < RPO) {   // sigmoid of the owned row's gates now (off the tail)
    const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gu);
    gs0 = __frcp_rn(1.f + __expf(-__low2float(gt)));
    gs1 = __frcp_rn(1.f + __expf(-__high2float(gt)));
  }
  const float qk_log2 = p.qk_log2 * ks;

  // ---- the block's new keys (last CTA): normalize / RoPE / quantize, write the cache (token half 0's cluster),
  // tile rows 128 + jn; V16 rows that no key fills are zeroed (P = 0 there, but 0 x NaN = NaN) ----
  if (nk && !nke) nk_build();
  {
    // zero V16 rows [len, 128) (no gathered key), 128..135 (no new key here), 136..143 (PV padding)
    const uint32_t z = 0u;   // (VCV) rows [len, 128): zeros from the conversion in the softmax
    if (tid < 16 && (tid >= 8 || !nk)) {
      #pragma unroll
      for (int c = 0; c < 8; ++c) sts128(V16 + (128 + tid) * 128 + c * 16, z, z, z, z);
    }
  }

  // ---- the tile: QK (K landed), V FP8 -> f16 while it runs, softmax of the real row, PV ----
  cp_wait_all();
  fence_async();     // this thread's cp.async K rows / st.shared rows -> visible to the async proxy (after the barrier)
  __syncthreads();
  float sc[17][4];
  {
    uint64_t kd0, kd1, kd2, kd3;
    desc4(KT + 64 * h, 2, kd0, kd1, kd2, kd3);
    wgmma_fence();
    wgmma_qk136_0(sc, fq[0], 0u, fq[1], 0u, kd0);
    wgmma_qk136(sc, fq[2], 0u, fq[3], 0u, kd1);
    wgmma_commit();
  }
  wgmma_wait<0>();
  fence_regs(sc);
  // masks (real row: token j): cached column c < len (and, on the window's first keys, position c0 + c >=
  // seq + j - (window - 1)); new key i = c - 128 (last CTA) visible iff i <= j
  float m, l;
  uint32_t pa[17];
  {
    const int H = len - 2 * q;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) if (8 * nt + e >= H) sc[nt][e] = -INFINITY;
    }
    const int L0 = seq + j - (p.window - 1) - c0 - 2 * q;   // column 2q + e masked iff e < L0
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (e < L0) sc[0][e] = -INFINITY;
      if (!nk || 2 * q + e > j) sc[16][e] = -INFINITY;
    }
    float t[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) t[nt] = fmaxf(sc[nt][0], sc[nt][1]);
    t[0] = fmaxf(t[0], t[16]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) t[nt] = fmaxf(t[nt], t[nt + 8]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) t[nt] = fmaxf(t[nt], t[nt + 4]);
    t[0] = fmaxf(fmaxf(t[0], t[2]), fmaxf(t[1], t[3]));
    float mx = fmaxf(t[0], __shfl_xor_sync(0xffffffffu, t[0], 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    m = mx * qk_log2;   // -inf if every column is masked
    const float b = (mx == -INFINITY) ? 0.f : m - 8.f;
    {   // (VCV) V row tid FP8 -> f16 (zeros past len), branch-free, interleavable with the exps below
      const bool vrow = tid < len;
      const uint4* vp = reinterpret_cast<const uint4*>(dsm + OFF_V8 + tid * 64);
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        uint4 x = vp[cc];
        if (!vrow) x = make_uint4(0u, 0u, 0u, 0u);
        uint32_t ww[8];
        e4m3x4_f16(x.x, ww[0], ww[1]); e4m3x4_f16(x.y, ww[2], ww[3]);
        e4m3x4_f16(x.z, ww[4], ww[5]); e4m3x4_f16(x.w, ww[6], ww[7]);
        sts128(V16 + tid * 128 + (((2 * cc) ^ (tid & 7)) << 4), ww[0], ww[1], ww[2], ww[3]);
        sts128(V16 + tid * 128 + (((2 * cc + 1) ^ (tid & 7)) << 4), ww[4], ww[5], ww[6], ww[7]);
      }
    }
    float u[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) {
      const float p0 = ex2(fmaf(sc[nt][0], qk_log2, -b)), p1 = ex2(fmaf(sc[nt][1], qk_log2, -b));
      u[nt] = p0 + p1;
      pa[nt] = pack_h2(p0, p1);
    }
    u[0] += u[16];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) u[nt] += u[nt + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) u[nt] += u[nt + 4];
    l = (u[0] + u[2]) + (u[1] + u[3]);
  }
  fence_async();   // (VCV) this thread's f16 V row -> the async proxy (PV after the barrier below)
  l += __shfl_xor_sync(0xffffffffu, l, 1);   // (MRG) the row sum and its inverse before the PV, off the push path
  l += __shfl_xor_sync(0xffffffffu, l, 2);
  const float linv = l > 0.f ? __fdividef(1.f, l) : 0.f;
  const uint32_t MLBAR = MBAR + 8;
  cluster_wait();   // every CTA's mbarriers are initialized (long done): remote st.async from here on
  {   // (EML) m, l of the row pair (i even, i + 1 = row g + 1: lane + 4) into the owner's ML now, before the PV
    const int rho = 8 * w + g, ow = rho / RPO, i = rho % RPO;
    const float m1 = __shfl_down_sync(0xffffffffu, m, 4), l1 = __shfl_down_sync(0xffffffffu, l, 4);
    if (q == 0 && (g & 1) == 0)
      st_async4(mapa_u32(RECV_ML + (uint32_t)((r * RPO + i) * 8), (uint32_t)ow), __float_as_uint(m), __float_as_uint(l),
                __float_as_uint(m1), __float_as_uint(l1), mapa_u32(MLBAR, (uint32_t)ow));
  }
  // (EML) the owner row's source weights l 2^(m - M) and their sum (lane s < CS computes source s's weight once)
  float wv[CS], wden = 0.f;
  bool wdone = false;
  auto weights = [&]() {
    const int ri = w, sl = lane & (CS - 1);
    const uint32_t rw = RECV_W + (uint32_t)(ri * CS * 4);
    float mv[CS];   // (MLP) the row's CS partial maxima: ML [s][ri].m
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(mv[s2]) : "r"(RECV_ML + (uint32_t)((s2 * RPO + ri) * 8)));
    float ms, ls;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ms), "=f"(ls) : "r"(RECV_ML + (uint32_t)((sl * RPO + ri) * 8)));
    // tree levels written out (constant trips: registers, no local memory); CS is 8 or 16
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) mv[k] = fmaxf(mv[k], mv[k + 8]);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) mv[k] = fmaxf(mv[k], mv[k + 4]);
    mv[0] = fmaxf(fmaxf(mv[0], mv[2]), fmaxf(mv[1], mv[3]));
    const float wsl = (ms == -INFINITY) ? 0.f : ls * ex2(ms - mv[0]);
    if (lane < CS) asm volatile("st.shared.f32 [%0], %1;" :: "r"(rw + 4u * lane), "f"(wsl) : "memory");
    __syncwarp();
    float dv[CS];
    #pragma unroll
    for (int k = 0; k < CS / 4; ++k)
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(wv[4 * k]), "=f"(wv[4 * k + 1]), "=f"(wv[4 * k + 2]), "=f"(wv[4 * k + 3]) : "r"(rw + 16u * k) : "memory");
    #pragma unroll
    for (int k = 0; k < CS; ++k) dv[k] = wv[k];
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) dv[k] += dv[k + 8];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) dv[k] += dv[k + 4];
    dv[0] = (dv[0] + dv[2]) + (dv[1] + dv[3]);
    wden = dv[0];
  };
  float o[8][4];
  {
    uint64_t vd[9];
    desc4(V16, 128, vd[0], vd[1], vd[2], vd[3]);
    desc4(V16 + 4 * 2048, 128, vd[4], vd[5], vd[6], vd[7]);
    vd[8] = desc1(V16 + 8 * 2048);
    __syncthreads();   // every thread's f16 V row is written and fenced
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    fence_regs(o);
    wgmma_fence();
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) wgmma_pv(o, pa[2 * k2], 0u, pa[2 * k2 + 1], 0u, vd[k2]);
    wgmma_pv(o, pa[16], 0u, 0u, 0u, vd[8]);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(o);
  }

  // ---- push the real row's partial (O / l as f16, m, l) to its owner (row rho = 8 w + g, owner rho / RPO) ----
  {
    const int rho = 8 * w + g, ow = rho / RPO, i = rho % RPO;
    const uint32_t slot = RECV + (uint32_t)((r * RPO + i) * RSLOT);
    const uint32_t ra = mapa_u32(slot, (uint32_t)ow), rb = mapa_u32(MBAR, (uint32_t)ow);
    float ff[16];   // fp32 O / l: lane q's pairs jn = 0..7 (dims 8 jn + 2q, +1) -> bytes 64 q .. 64 q + 63
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) { ff[2 * k2] = o[k2][0] * linv; ff[2 * k2 + 1] = o[k2][1] * linv; }
    #pragma unroll
    for (int u = 0; u < 4; ++u)
      st_async4(ra + 16u * ((4u * u + q + 4u * (i & 3)) & 15u), __float_as_uint(ff[4 * u]), __float_as_uint(ff[4 * u + 1]), __float_as_uint(ff[4 * u + 2]), __float_as_uint(ff[4 * u + 3]), rb);
  }

  // ---- owner: merge the CS partials of each owned row, weights l 2^(m - M) (M = the row's largest partial max,
  // finite: the last CTA's partial covers new key 0, visible to every token), rmsnorm * sigmoid(gate).
  // (MRG) warp w < RPO: row ri = w; lane: f16x2 word `lane` (dims d0, d0 + 1) of every source's row; every lane reads
  // the CS maxima (CS / 4 vector loads, tree max), lane s < CS computes source s's weight once, the weights go through
  // shared memory; tree sum for the denominator; 4 FMA chains of CS / 2 ----
  if (w < RPO) {
    mbar_wait_par0(MLBAR);   // (EMW) the maxima / sums landed long ago: weights under the drain
    weights();
    mbar_wait_par0(MBAR);
    const int ri = w, rho = RPO * r + ri;
    float2 ov[CS];
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ov[s2].x), "=f"(ov[s2].y) : "r"(RECV + (uint32_t)((s2 * RPO + ri) * RSLOT + 8 * lane)));
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    #pragma unroll
    for (int s2 = 0; s2 < CS; s2 += 2) {
      const float2 f0 = ov[s2], f1 = ov[s2 + 1];   // fp32
      a0 = fmaf(wv[s2], f0.x, a0); a1 = fmaf(wv[s2], f0.y, a1);
      b0 = fmaf(wv[s2 + 1], f1.x, b0); b1 = fmaf(wv[s2 + 1], f1.y, b1);
    }
    const float inv = __fdividef(vs, wden);   // dv[0] >= 256: the row's largest partial has l >= 2^8
    a0 = (a0 + b0) * inv; a1 = (a1 + b1) * inv;
    float ss = fmaf(a0, a0, a1 * a1);
    #pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const int d0 = bsw_d0(lane, w);   // (BSW)   // word lane = 8 q + k2: dims 8 k2 + 2 q, + 1
    __nv_bfloat16* op = p.out + (size_t)(4 * t2 + (rho >> 3)) * (p.Hq * 64) + (8 * h + (rho & 7)) * 64 + d0;
    *reinterpret_cast<__nv_bfloat162*>(op) = __floats2bfloat162_rn(a0 * rn * gs0, a1 * rn * gs1);
  }
}

template <int CS>
cudaLaunchConfig_t slide_cfg(cudaLaunchAttribute* at, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4 * CS, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = SL_SMEM;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return cfg;
}

template <int CS> void slide_attr() {
  static bool done = false;
  if (done) return;
  cudaFuncSetAttribute(slide_kernel<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SL_SMEM);
  if (CS > 8) cudaFuncSetAttribute(slide_kernel<CS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  done = true;
}

// ============ sliding layers, batch 1, DECODE (q_len 1): 2 clusters (KV head) x CS CTAs =============
// CTA rank r: cached keys [c0, c0 + len) (c0 = lo + r n / CS, len <= 128) in tile columns 0..len-1; the last CTA also
// the new key (position seq) in column 128. Warp 0 row g = q-head 8 h + g (real), rows g + 8 and warps 1..3 = padding.
template <int CS>
__global__ void __launch_bounds__(128, 1) slide1_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm_raw[];
  const uint32_t raw = smem_u32(dsm_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* dsm = dsm_raw + (base - raw);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int h = blockIdx.x / CS;                // KV head
  const int r = (int)cluster_rank();            // == blockIdx.x % CS
  const bool own = r < 8;                       // CTA r owns row r (q-head 8 h + r)
  const uint32_t KT = base + OFF_KT, V16 = base + OFF_V16, V8 = base + OFF_V8;
  float2* cs = reinterpret_cast<float2*>(dsm + OFF_CS);
  const uint32_t RECV = base + OFF_RECV, MBAR = base + OFF_MBAR, MLBAR = MBAR + 8;
  const uint32_t RECV_ML = base + OFF_RECV_ML, RECV_W = base + OFF_RECV_W;
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(p.seq_lens));   // first: heads the dependent chain
  if (tid == 0) {
    mbar_init(MBAR, 1);
    if (own) mbar_arrive_expect_tx(MBAR, (uint32_t)(CS * 256));   // the row's CS partials (f16 O / l)
    mbar_init(MLBAR, 1);
    if (own) mbar_arrive_expect_tx(MLBAR, (uint32_t)(CS * 8));    // their (m, l)
    fence_mbar_init_cluster();
  }
  cluster_arrive_relaxed();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // ---- qkv (the previous kernel's output): standalone = issued first; PDL secondary = after griddepcontrol.wait ----
  const bool nk = (r == CS - 1);   // this CTA also attends the new key
  const int d4 = 4 * (tid & 15);
  uint2 qv[4] = {make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};
  uint32_t gu = 0u;
  uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
  long long crow = 0;
  auto load_qkv = [&]() {
    if (w == 0) {
      const __nv_bfloat16* src = p.qkv + (8 * h + g) * 64 + 4 * q;
      #pragma unroll
      for (int i = 0; i < 4; ++i) qv[i] = __ldcg(reinterpret_cast<const uint2*>(src + 16 * i));
      if (own) {   // owner lane: row r, dims d0, d0 + 1 (f16x2 word `lane`: 8 q + k2)
        const int d0 = bsw_d0(lane, 0);   // (BSW)
        gu = __ldcg(reinterpret_cast<const unsigned int*>(p.qkv + (p.Hq + 2 * p.Hkv) * 64 + (8 * h + r) * 64 + d0));
      }
      if (nk && lane < 16) {
        kk = __ldcg(reinterpret_cast<const uint2*>(p.qkv + (p.Hq + h) * 64 + d4));
        vv = __ldcg(reinterpret_cast<const uint2*>(p.qkv + (p.Hq + p.Hkv + h) * 64 + d4));
      }
    }
  };
  // ---- inputs that the PDL primary does not write ----
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  if (nk && tid < 16) crow = __ldg(reinterpret_cast<const long long*>(p.cache_loc));
  if (!p.pdl) load_qkv();
  const int lo = max(0, seq - (p.window - 1));
  const int n = seq - lo;
  const int c0 = lo + (r * n) / CS, len = lo + ((r + 1) * n) / CS - c0;   // <= 128 keys
  const bool nke = nk && !p.pdl;
  // the new key (warp 0, lanes 0..15: 4 dims each): RMS norm, RoPE, E4M3, cache write, tile row 128
  auto nk_build = [&]() {
    if (w == 0) {
      const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
      float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
      float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
      if (p.rope) {
        const float2 e0 = cs[2 * (lane & 15)], e1 = cs[2 * (lane & 15) + 1];
        const float y0 = x0 * e0.x - x1 * e0.y, y1 = x0 * e0.y + x1 * e0.x;
        const float y2 = x2 * e1.x - x3 * e1.y, y3 = x2 * e1.y + x3 * e1.x;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
      }
      const float iks = 1.f / ks, ivs = 1.f / vs;
      const uint32_t kb = pack4(x0 * iks, x1 * iks, x2 * iks, x3 * iks);
      const uint32_t vb = pack4(__low2float(v2[0]) * ivs, __high2float(v2[0]) * ivs, __low2float(v2[1]) * ivs,
                                __high2float(v2[1]) * ivs);
      if (lane < 16) {
        *reinterpret_cast<uint32_t*>(p.k_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = kb;
        *reinterpret_cast<uint32_t*>(p.v_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = vb;
        uint32_t vlo, vhi;
        e4m3x4_f16(vb, vlo, vhi);
        const int kr = 128, kbyte = 64 * h + d4, vbyte = 2 * d4;
        const uint32_t ka = KT + kr * 128 + (((kbyte >> 4) ^ (kr & 7)) << 4) + (kbyte & 15);
        const uint32_t va = V16 + kr * 128 + (((vbyte >> 4) ^ (kr & 7)) << 4) + (vbyte & 15);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
      }
    }
  };
  {
    // warp w: keys [32 w, 32 w + 32): page-table entry of key 32 w + lane, then 4 rounds of 8 keys x 4 lanes x 16 B
    const int sh = p.page_shift;
    const int e = (32 * w + lane < len) ? __ldg(p.page_table + ((c0 + 32 * w + lane) >> sh)) : 0;
    if (nke) {   // CTA-uniform: standalone launch, last CTA of the cluster: RoPE row + new key inside the page-table wait
      if (p.rope && tid < 32) cs[tid] = rope_cs(seq, invf);
      __syncthreads();
      nk_build();
    }
    const int c = lane & 3;
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int kl = 8 * jj + (lane >> 2), key = 32 * w + kl, pos = c0 + key;
      const int ee = __shfl_sync(0xffffffffu, e, kl);
      if (key < len) {
        const size_t row = sh ? (((size_t)ee << sh) + (size_t)(pos & ((1 << sh) - 1))) : (size_t)ee;
        const size_t go = row * (size_t)(p.Hkv * 64) + (size_t)h * 64 + 16 * c;
        cp_async16(KT + key * 128 + (((4 * h + c) ^ (key & 7)) << 4), p.k_cache + go, 16);
        cp_async16(V8 + key * 64 + 16 * c, p.v_cache + go, 16);
      }
    }
    cp_commit();
  }
  if (p.rope && !nke && tid < 32) cs[tid] = rope_cs(seq, invf);   // RoPE row of position seq, under the gathers
  if (p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    load_qkv();
  }
  __syncthreads();   // RoPE row

  // ---- Q of warp 0's row g (q-head 8 h + g): RMS-normalized, RoPE'd, E4M3 A fragments (warps 1..3: zero) ----
  uint32_t fq[4] = {0u, 0u, 0u, 0u};
  if (w == 0) {
    float x[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].x);
      const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].y);
      x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(b); x[4 * i + 3] = __high2float(b);
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = fmaf(x[4 * k], x[4 * k], s0); s1 = fmaf(x[4 * k + 1], x[4 * k + 1], s1);
      s2 = fmaf(x[4 * k + 2], x[4 * k + 2], s2); s3 = fmaf(x[4 * k + 3], x[4 * k + 3], s3);
    }
    float ss = (s0 + s1) + (s2 + s3);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    #pragma unroll
    for (int k = 0; k < 16; ++k) x[k] *= rn;
    if (p.rope) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const float2 cc = cs[8 * i + 2 * q + pp];
          const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
          x[4 * i + 2 * pp] = x0 * cc.x - x1 * cc.y;
          x[4 * i + 2 * pp + 1] = x0 * cc.y + x1 * cc.x;
        }
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) fq[i] = pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
  }
  float gs0 = 0.f, gs1 = 0.f;
  if (w == 0 && own) {   // sigmoid of the owned row's gates now (off the tail)
    const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gu);
    gs0 = __frcp_rn(1.f + __expf(-__low2float(gt)));
    gs1 = __frcp_rn(1.f + __expf(-__high2float(gt)));
  }
  const float qk_log2 = p.qk_log2 * ks;
  if (nk && !nke) nk_build();
  {
    // zero V16 rows 128..143 that hold no key (the last CTA's row 128 holds the new key); rows [len, 128) get zeros
    // from the conversion below (P = 0 there, but 0 x NaN = NaN)
    const uint32_t z = 0u;
    if (tid < 16 && (tid >= 1 || !nk)) {
      #pragma unroll
      for (int c = 0; c < 8; ++c) sts128(V16 + (128 + tid) * 128 + c * 16, z, z, z, z);
    }
  }

  // ---- the tile: QK, softmax of warp 0's rows (V FP8 -> f16 conversion beside it, all warps), PV ----
  cp_wait_all();
  fence_async();
  __syncthreads();
  float sc[17][4];
  {
    uint64_t kd0, kd1, kd2, kd3;
    desc4(KT + 64 * h, 2, kd0, kd1, kd2, kd3);
    wgmma_fence();
    wgmma_qk136_0(sc, fq[0], 0u, fq[1], 0u, kd0);
    wgmma_qk136(sc, fq[2], 0u, fq[3], 0u, kd1);
    wgmma_commit();
  }
  wgmma_wait<0>();
  fence_regs(sc);
  float m = -INFINITY, l = 0.f;
  uint32_t pa[17];
  #pragma unroll
  for (int nt = 0; nt < 17; ++nt) pa[nt] = 0u;
  if (w > 0) {   // V FP8 -> f16 (zeros past len) by warps 1..3: 512 items (row, 16 B chunk), item i = row 4 + chunk
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int i = (tid - 32) + 96 * j;
      if (i < 512) {
        const int vr = i >> 2, cc = i & 3;
        uint4 x = *reinterpret_cast<const uint4*>(dsm + OFF_V8 + vr * 64 + cc * 16);
        if (vr >= len) x = make_uint4(0u, 0u, 0u, 0u);
        uint32_t ww[8];
        e4m3x4_f16(x.x, ww[0], ww[1]); e4m3x4_f16(x.y, ww[2], ww[3]);
        e4m3x4_f16(x.z, ww[4], ww[5]); e4m3x4_f16(x.w, ww[6], ww[7]);
        sts128(V16 + vr * 128 + (((2 * cc) ^ (vr & 7)) << 4), ww[0], ww[1], ww[2], ww[3]);
        sts128(V16 + vr * 128 + (((2 * cc + 1) ^ (vr & 7)) << 4), ww[4], ww[5], ww[6], ww[7]);
      }
    }
  }
  if (w == 0) {   // masks: cached column c < len (and c0 + c >= seq - (window - 1)); new key (col 128) on the last CTA
    const int H = len - 2 * q;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) if (8 * nt + e >= H) sc[nt][e] = -INFINITY;
    }
    const int L0 = seq - (p.window - 1) - c0 - 2 * q;   // column 2q + e masked iff e < L0
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (e < L0) sc[0][e] = -INFINITY;
      if (!nk || 2 * q + e > 0) sc[16][e] = -INFINITY;
    }
    float t[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) t[nt] = fmaxf(sc[nt][0], sc[nt][1]);
    t[0] = fmaxf(t[0], t[16]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) t[nt] = fmaxf(t[nt], t[nt + 8]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) t[nt] = fmaxf(t[nt], t[nt + 4]);
    t[0] = fmaxf(fmaxf(t[0], t[2]), fmaxf(t[1], t[3]));
    float mx = fmaxf(t[0], __shfl_xor_sync(0xffffffffu, t[0], 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    m = mx * qk_log2;   // -inf if every column is masked
    const float b = (mx == -INFINITY) ? 0.f : m - 8.f;
    float u[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) {
      const float p0 = ex2(fmaf(sc[nt][0], qk_log2, -b)), p1 = ex2(fmaf(sc[nt][1], qk_log2, -b));
      u[nt] = p0 + p1;
      pa[nt] = pack_h2(p0, p1);
    }
    u[0] += u[16];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) u[nt] += u[nt + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) u[nt] += u[nt + 4];
    l = (u[0] + u[2]) + (u[1] + u[3]);
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
  }
  fence_async();   // this thread's f16 V row -> the async proxy (PV after the barrier below)
  const float linv = l > 0.f ? __fdividef(1.f, l) : 0.f;
  cluster_wait();   // every CTA's mbarriers are initialized (long done): remote st.async from here on
  if (w == 0 && q == 0)   // (m, l) of row g into owner g's ML [source r], before the PV
    st_async2(mapa_u32(RECV_ML + (uint32_t)(r * 8), (uint32_t)g), m, l, mapa_u32(MLBAR, (uint32_t)g));
  // the owner row's source weights l 2^(m - M) and their sum (lane s < CS computes source s's weight once)
  float wv[CS], wden = 0.f;
  auto weights = [&]() {
    const int sl = lane & (CS - 1);
    float mv[CS];
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(mv[s2]) : "r"(RECV_ML + (uint32_t)(s2 * 8)));
    float ms, ls;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ms), "=f"(ls) : "r"(RECV_ML + (uint32_t)(sl * 8)));
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) mv[k] = fmaxf(mv[k], mv[k + 8]);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) mv[k] = fmaxf(mv[k], mv[k + 4]);
    mv[0] = fmaxf(fmaxf(mv[0], mv[2]), fmaxf(mv[1], mv[3]));
    const float wsl = (ms == -INFINITY) ? 0.f : ls * ex2(ms - mv[0]);
    if (lane < CS) asm volatile("st.shared.f32 [%0], %1;" :: "r"(RECV_W + 4u * lane), "f"(wsl) : "memory");
    __syncwarp();
    float dv[CS];
    #pragma unroll
    for (int k = 0; k < CS / 4; ++k)
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(wv[4 * k]), "=f"(wv[4 * k + 1]), "=f"(wv[4 * k + 2]), "=f"(wv[4 * k + 3]) : "r"(RECV_W + 16u * k) : "memory");
    #pragma unroll
    for (int k = 0; k < CS; ++k) dv[k] = wv[k];
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) dv[k] += dv[k + 8];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) dv[k] += dv[k + 4];
    dv[0] = (dv[0] + dv[2]) + (dv[1] + dv[3]);
    wden = dv[0];
  };
  float o[8][4];
  {
    uint64_t vd[9];
    desc4(V16, 128, vd[0], vd[1], vd[2], vd[3]);
    desc4(V16 + 4 * 2048, 128, vd[4], vd[5], vd[6], vd[7]);
    vd[8] = desc1(V16 + 8 * 2048);
    __syncthreads();   // every thread's f16 V row is written and fenced
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    fence_regs(o);
    wgmma_fence();
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) wgmma_pv(o, pa[2 * k2], 0u, pa[2 * k2 + 1], 0u, vd[k2]);
    wgmma_pv(o, pa[16], 0u, 0u, 0u, vd[8]);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(o);
  }
  // ---- push warp 0's row g partial (O / l as f16) to owner g: slot [source r] ----
  if (w == 0) {
    const uint32_t ra = mapa_u32(RECV + (uint32_t)(r * 256), (uint32_t)g), rb = mapa_u32(MBAR, (uint32_t)g);
    float ff[16];   // fp32 O / l: lane q's pairs jn = 0..7 (dims 8 jn + 2q, +1) -> bytes 64 q .. 64 q + 63
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) { ff[2 * k2] = o[k2][0] * linv; ff[2 * k2 + 1] = o[k2][1] * linv; }
    #pragma unroll
    for (int u = 0; u < 4; ++u)
      st_async4(ra + 16u * (4u * u + q), __float_as_uint(ff[4 * u]), __float_as_uint(ff[4 * u + 1]), __float_as_uint(ff[4 * u + 2]), __float_as_uint(ff[4 * u + 3]), rb);
  }
  // ---- owner CTA r < 8, warp 0: merge the CS partials of row r (q-head 8 h + r), rmsnorm * sigmoid(gate) ----
  if (own && w == 0) {
    mbar_wait_par0(MLBAR);   // the maxima / sums landed long ago: weights under the drain
    weights();
    mbar_wait_par0(MBAR);
    float2 ov[CS];
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ov[s2].x), "=f"(ov[s2].y) : "r"(RECV + (uint32_t)(s2 * 256 + 8 * lane)));
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    #pragma unroll
    for (int s2 = 0; s2 < CS; s2 += 2) {
      const float2 f0 = ov[s2], f1 = ov[s2 + 1];   // fp32
      a0 = fmaf(wv[s2], f0.x, a0); a1 = fmaf(wv[s2], f0.y, a1);
      b0 = fmaf(wv[s2 + 1], f1.x, b0); b1 = fmaf(wv[s2 + 1], f1.y, b1);
    }
    const float inv = __fdividef(vs, wden);   // >= 256: the row's largest partial has l >= 2^8
    a0 = (a0 + b0) * inv; a1 = (a1 + b1) * inv;
    float ss = fmaf(a0, a0, a1 * a1);
    #pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const int d0 = bsw_d0(lane, 0);   // (BSW)   // word lane = 8 q + k2: dims 8 k2 + 2 q, + 1
    __nv_bfloat16* op = p.out + (8 * h + r) * 64 + d0;
    *reinterpret_cast<__nv_bfloat162*>(op) = __floats2bfloat162_rn(a0 * rn * gs0, a1 * rn * gs1);
  }
}

template <int CS>
cudaLaunchConfig_t slide1_cfg(cudaLaunchAttribute* at, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * CS, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = SL_SMEM;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return cfg;
}

template <int CS> void slide1_attr() {
  static bool done = false;
  if (done) return;
  cudaFuncSetAttribute(slide1_kernel<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SL_SMEM);
  if (CS > 8) cudaFuncSetAttribute(slide1_kernel<CS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  done = true;
}
}  // namespace b1

using namespace b1;

int64_t b1_max_clusters(int64_t cs) {
  cudaLaunchAttribute at[1];
  int n = 0;
  if (cs == 16) {
    slide_attr<16>();
    cudaLaunchConfig_t cfg = slide_cfg<16>(at, 0);
    cfg.gridDim = dim3(16 * 4);
    if (cudaOccupancyMaxActiveClusters(&n, slide_kernel<16>, &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  } else if (cs == 8) {
    slide_attr<8>();
    cudaLaunchConfig_t cfg = slide_cfg<8>(at, 0);
    cfg.gridDim = dim3(8 * 8);
    if (cudaOccupancyMaxActiveClusters(&n, slide_kernel<8>, &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  }
  return n;
}

void b1_slide_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                   int64_t window, int64_t rope, double qk_log2, int64_t cs) {
  Params prm = {};
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.Hq = (int)Hq; prm.Hkv = (int)Hkv;
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope;
  prm.qk_log2 = (float)qk_log2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  if (cs == 16) {
    slide_attr<16>();
    cudaLaunchConfig_t cfg = slide_cfg<16>(at, st);
    cudaLaunchKernelEx(&cfg, slide_kernel<16>, prm);
  } else {
    slide_attr<8>();
    cudaLaunchConfig_t cfg = slide_cfg<8>(at, st);
    cudaLaunchKernelEx(&cfg, slide_kernel<8>, prm);
  }
}

void b1_slide1_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                   int64_t window, int64_t rope, double qk_log2) {
  Params prm = {};
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.Hq = (int)Hq; prm.Hkv = (int)Hkv;
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope;
  prm.qk_log2 = (float)qk_log2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  slide1_attr<16>();
  cudaLaunchConfig_t cfg = slide1_cfg<16>(at, st);
  cudaLaunchKernelEx(&cfg, slide1_kernel<16>, prm);
}
"""


_B1_CPP_SRC = r"""
#include <torch/extension.h>
int64_t b1_max_clusters(int64_t cs);
void b1_slide1_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                   int64_t window, int64_t rope, double qk_log2);
void b1_slide_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                   int64_t window, int64_t rope, double qk_log2, int64_t cs);
"""


def _b1_ext():
    return _load("b1", _B1_CPP_SRC, _B1_CUDA_SRC, ["b1_slide_forward", "b1_max_clusters", "b1_slide1_forward"])


_B1_CS = {}


def b1_cluster_size(dev):
    """CTAs per KV head's cluster: 16 when two clusters of 16 are co-resident at 1 CTA/SM, else 8."""
    key = str(dev)
    if key not in _B1_CS:
        _B1_CS[key] = 16 if int(_b1_ext().b1_max_clusters(16)) >= 4 else 8
    return _B1_CS[key]


def b1_usable(batch, q_len, num_q_heads, num_kv_heads, window, device):
    """Batch-1 sliding verify block, tp8 heads, window <= 2048 (windows > 1025 need two co-resident clusters of 16)."""
    if not (batch == 1 and q_len == 8 and num_q_heads == 16 and num_kv_heads == 2 and 0 < window <= 2048):
        return False
    return window - 1 <= 8 * 128 or b1_cluster_size(device) == 16


def b1_attn_verify(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, num_q_heads,
                   num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, out=None, **_):
    """Batch-1 sliding verify block: 2 KV heads x 2 token halves = 4 clusters of 8 / 16 CTAs, one 128-key tile per
    CTA, the new keys as a causal mini-tile, owner merge by st.async. Returns bf16 [8, Hq*64]."""
    dev = qkv.device
    if out is None:
        out = torch.empty((8, num_q_heads * 64), dtype=torch.bfloat16, device=dev)
    _b1_ext().b1_slide_forward(qkv.view(8, -1), seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale,
                                   v_scale, _inv_freq(rope_theta, dev), out, num_q_heads, num_kv_heads, page_size,
                                   window, 1 if rope_theta else 0, sm_scale * qk_scale_factor * 1.4426950408889634,
                                   b1_cluster_size(dev))
    return out


def b1d_usable(batch, num_q_heads, num_kv_heads, window, device):
    """Batch-1 sliding DECODE through the T = 1 port of the slide kernel: tp8 heads, window <= 2048, two co-resident
    clusters of 16 (else the decode extension's clusters)."""
    if not (batch == 1 and num_q_heads == 16 and num_kv_heads == 2 and 0 < window <= 2048):
        return False
    return b1_cluster_size(device) == 16


def b1_attn_decode1(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, num_q_heads,
                    num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, out=None):
    """Batch-1 sliding decode step: 2 clusters (KV head) x 16 CTAs x <= 128 cached keys. Returns bf16 [1, Hq*64]."""
    dev = qkv.device
    if out is None:
        out = torch.empty((1, num_q_heads * 64), dtype=torch.bfloat16, device=dev)
    _b1_ext().b1_slide1_forward(qkv.view(1, -1), seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale,
                                    v_scale, _inv_freq(rope_theta, dev), out, num_q_heads, num_kv_heads, page_size,
                                    window, 1 if rope_theta else 0, sm_scale * qk_scale_factor * 1.4426950408889634)
    return out


# ======== verify (q_len 8), sliding layers, batch >= 2: the s6 extension ========
# The w kernel's cluster instances with single-segment consumer code, FP8 PV, fp32 partials pushed to the row owners
# straight from the accumulator fragments, and an owner combine with 4 rows per warp.
_S6_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>
#include <stddef.h>
#include <type_traits>

namespace s6 {

#define MAXB 256
#define RMS_EPS 1e-5f

struct Params {
  // constant line 1 (c[0x0][0x210 .. 0x23f]): the first instructions' operands (seq_lens, the split) and the
  // consumers' first loads
  const int* seq_lens;
  const __nv_bfloat16* qkv;
  int qkv_stride, KC;   // KC: cluster size (CTAs per request)
  int window, rope;
  int Hq, Hkv;
  int pdl, page_shift;   // pdl: launched as a PDL secondary (qkv only after griddepcontrol.wait)
  // constant line 2 (0x240 ..): the loaders' and the consumers' next operands
  const int* page_table;
  uint8_t* k_cache; uint8_t* v_cache;
  const float* inv_freq;
  const int64_t* cache_loc;
  const float* k_scale; const float* v_scale;
  int pt_stride, row_bytes;
  // line 3
  __nv_bfloat16* out;
  int B, HP, G, xph;   // G CTAs per KV-head pair; xph = 0 (cluster path)
  float qk_log2;  // sm_scale * qk_scale_factor * log2(e)
  long long* trace;
  float* part_o; float2* part_ml; int* cnt;   // (unused on the cluster path)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
// 4 e4m3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
// SS form: A = Q tile (smem descriptor, K-major, 128B swizzle), B = K rows (smem descriptor); _0 = first k-step (D = A B)
__device__ __forceinline__ void wgmma_qk128ss(float (&d)[16][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk128ss_z(float (&d)[16][4], uint64_t da, uint64_t db) {   // D = A B, "+f"
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss_0(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void fence_regs(float (&d)[2][4]) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
// PV with the row-sum column block: B = [V (64 dims) | ones (8)] (the ones atom at LBO from each k-step's V rows)
__device__ __forceinline__ void wgmma_pv72(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
// compiler-side fences on wgmma operand registers (CUTLASS warpgroup_fence_operand)
__device__ __forceinline__ void fence_regs(float (&d)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[9][4]) {
  #pragma unroll
  for (int i = 0; i < 9; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[16][4]) {
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void desc2(uint32_t saddr, uint32_t step, uint64_t& d0, uint64_t& d1) {
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step);
}
// 4 PV B descriptors (V rows base + 2048 ks, MN-major 128B swizzle) whose LBO (the next 64-column atom) is the ones block
__device__ __forceinline__ void desc4v(uint32_t vaddr, uint32_t ones, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3) {
  const uint32_t lo = ((vaddr & 0x3FFFFu) >> 4) | (((ones - vaddr) >> 4) << 16);
  const uint32_t step = 128u - (128u << 16);   // start += 2048 B, LBO -= 2048 B (fields never cross)
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step); d2 = hi | (lo + 2 * step); d3 = hi | (lo + 3 * step);
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// cos / sin of fl(pos * inv_freq) (fp32 product, as the reference), reduced mod 2 pi in double.
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}

#define VT 128             // tokens per tile
#define VD 4               // stages in the ring (FP8 K + V)
#define NVB 2              // f16 V tiles (both heads, 128 tok x 256 B), double-buffered
#define NLDW 4             // loader warps (a 512-thread CTA would compile every role at 128 registers)
#define NLD (NLDW * 32)
#define VTHR (NLD + 256)   // + 2 consumer warpgroups (one per KV head of the pair)
#define RV 128             // partial rows per (unit, request): 8 tokens x 16 q-heads of a KV-head pair
#define VSTAGE (VT * 256)  // one stage: K [128 tok][128 B] + V [128 tok][128 B], 128B-swizzled rows
#define PD 4               // page-table prefetch distance (tiles), loader register ring
#define VDC 3              // cluster instance: stages in the ring (frees 32 KB for the receive buffer)
#define RCVS 133           // receive slots: max over KC of KC x ceil(128 / KC)
#define VT8 9216           // one head's V^T buffer: 64 dim rows + 8 ones rows (E4M3 1.0) of 128 B (128 keys)
#define LAZY8 0.75f        // FP8 P: lazy rescale threshold (log2 units): P <= 2^(8 + LAZY8) < 448 (E4M3 max)
#define LAZY 6.f           // lazy rescale threshold (log2 units): P <= 2^(8 + LAZY) in f16

struct VHdr {
  int t0, t1, xph;   // xph: phantom tokens at the start of every request's range (flattened path)
  int pref[MAXB + 1];
  int lo[MAXB];
  int seq[MAXB];
  __align__(8) uint64_t rcv;          // cluster path: this CTA's combine rows received (tx bytes of all KC pushes)
  __align__(8) uint64_t full[VD];    // the stage's K / V rows landed (NLD async cp.async arrivals)
  __align__(8) uint64_t fullk[VD];   // (KF) the stage's K rows landed (NLD async cp.async arrivals): the consumers' QK
  __align__(8) uint64_t kfree[VD];   // consumers -> loaders: K of the stage read by both heads' QK (8 warp arrivals)
  __align__(8) uint64_t vready[NVB]; // loaders -> consumers: f16 V tile converted + fenced (NLD arrivals)
  __align__(8) uint64_t vfree[NVB];  // consumers -> loaders: f16 V tile read by both heads' PV (8 warp arrivals)
};
struct VCo {                          // per consumer warpgroup (KV head)
  __align__(16) float2 cs[8 * 32];    // cos / sin of the block's 8 positions x 32 pairs
};
#define VHDR_BYTES ((int)((sizeof(VHdr) + 127) & ~127))
#define VCO_BYTES ((int)((sizeof(VCo) + 127) & ~127))

__device__ __forceinline__ void mb_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
// non-blocking: has the phase with this parity completed? (acquire, like the wait)
__device__ __forceinline__ bool mb_test(uint32_t a, int ph) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mb_wait(uint32_t a, int ph) {
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
// arrive on the mbarrier when all of this thread's prior cp.async complete (the count was preset: .noinc)
// base + 16 * i in one IMAD.WIDE.U32 (the loader's per-copy global address)
__device__ __forceinline__ const uint8_t* madw16(uint32_t i, const uint8_t* base) {
  const uint8_t* r; asm("mad.wide.u32 %0, %1, 16, %2;" : "=l"(r) : "r"(i), "l"(base)); return r;
}
__device__ __forceinline__ void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// Q tile row r (SS-form A operand: 64 rows x 128 B, both heads side by side, 128B-swizzled): this thread writes dims
// 32 h .. 32 h + 31 of q-head qh of token row trow (block token j), RMS-normalized over the head (the other half is in
// lane ^ 1), RoPE'd (interleaved pairs, cs = the block's cos / sin table), rounded to E4M3.
__device__ __forceinline__ void q_row32(const Params& p, int trow, int qh, int j, int h, const float2* cs, uint32_t qt,
                                        int r, int hk) {
  const __nv_bfloat16* src = p.qkv + (size_t)trow * p.qkv_stride + qh * 64 + 32 * h;
  float x[32];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 u = __ldcg(reinterpret_cast<const uint4*>(src + 8 * i));   // PDL: the primary's output -> bypass L1
    const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = __low2float(v[k]); x[8 * i + 2 * k + 1] = __high2float(v[k]); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 32; ++k) x[k] *= rr;
  if (p.rope) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 c = cs[j * 32 + 16 * h + k];
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * c.x - x1 * c.y;
      x[2 * k + 1] = x0 * c.y + x1 * c.x;
    }
  }
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t a = qt + r * 128 + (((4 * hk + 2 * h + c) ^ (r & 7)) << 4);
    sts128(a, pack4(x[16 * c], x[16 * c + 1], x[16 * c + 2], x[16 * c + 3]),
           pack4(x[16 * c + 4], x[16 * c + 5], x[16 * c + 6], x[16 * c + 7]),
           pack4(x[16 * c + 8], x[16 * c + 9], x[16 * c + 10], x[16 * c + 11]),
           pack4(x[16 * c + 12], x[16 * c + 13], x[16 * c + 14], x[16 * c + 15]));
  }
}

// q_row32 on preloaded data (u: the 32 dims of the row half, 4 x 16 B)
__device__ __forceinline__ void q_row32u(const Params& p, const uint4 (&u)[4], int j, int h, const float2* cs, uint32_t qt,
                                         int r, int hk) {
  float x[32];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&u[i]);
    #pragma unroll
    for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = __low2float(v[k]); x[8 * i + 2 * k + 1] = __high2float(v[k]); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 32; ++k) x[k] *= rr;
  if (p.rope) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 c = cs[j * 32 + 16 * h + k];
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * c.x - x1 * c.y;
      x[2 * k + 1] = x0 * c.y + x1 * c.x;
    }
  }
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t a = qt + r * 128 + (((4 * hk + 2 * h + c) ^ (r & 7)) << 4);
    sts128(a, pack4(x[16 * c], x[16 * c + 1], x[16 * c + 2], x[16 * c + 3]),
           pack4(x[16 * c + 4], x[16 * c + 5], x[16 * c + 6], x[16 * c + 7]),
           pack4(x[16 * c + 8], x[16 * c + 9], x[16 * c + 10], x[16 * c + 11]),
           pack4(x[16 * c + 12], x[16 * c + 13], x[16 * c + 14], x[16 * c + 15]));
  }
}

// ---- FP8 PV helpers ----
__device__ __forceinline__ void wgmma_pv72e(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}

template <int NT, bool F8P = false>
__device__ __forceinline__ void softmax_rows(float (&s)[NT][4], float qk_log2, float (&m)[2], float (&o)[9][4],
                                             int ho_id = -1, float* la = nullptr) {
  // row maxima by trees (depth log2(2 NT) instead of a 2 NT-long dependent chain)
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define TSTEP(W, OP) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = OP(t0[n], t0[n + (W)]); t1[n] = OP(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) TSTEP(8, fmaxf)
  if constexpr (NT >= 8) TSTEP(4, fmaxf)
  if constexpr (NT >= 4) TSTEP(2, fmaxf)
  if constexpr (NT >= 2) TSTEP(1, fmaxf)
  float mx0 = t0[0], mx1 = t1[0];
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  // lazy rescale (FA4): keep a stale row max until a row's max grew by more than LAZY (log2 units); P then reaches at
  // most 2^(8 + LAZY) < 65504 (f16), the row sums / O are fp32: same P precision, no overflow
  constexpr float LZ = F8P ? (LAZY8) : (LAZY);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + LZ) | (mn1 > m[1] + LZ))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }   // incl. the row sums
    if (la) { la[0] *= a0; la[1] *= a1; }   // the row sums already promoted to fp32
    m[0] = mn0; m[1] = mn1;
  }
  float b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  float b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
  #pragma unroll
  for (int n = 0; n < NT; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
#undef TSTEP
  // row sums: the PV wgmma's ones column block (O columns 64..71)
}

// (PPR) the softmax split in two: softmax_pre (row max, rescale, bias: before the ping-pong turn) and softmax_exp (the
// 64 exponentials: the MUFU stream, inside the turn). Same arithmetic as softmax_rows.
template <int NT>
__device__ __forceinline__ void softmax_pre(const float (&s)[NT][4], float qk_log2, float (&m)[2], float (&o)[9][4],
                                            float& b0, float& b1) {
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define TSTEP(W, OP) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = OP(t0[n], t0[n + (W)]); t1[n] = OP(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) TSTEP(8, fmaxf)
  if constexpr (NT >= 8) TSTEP(4, fmaxf)
  if constexpr (NT >= 4) TSTEP(2, fmaxf)
  if constexpr (NT >= 2) TSTEP(1, fmaxf)
#undef TSTEP
  float mx0 = t0[0], mx1 = t1[0];
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + (LAZY)) | (mn1 > m[1] + (LAZY)))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }   // incl. the row sums
    m[0] = mn0; m[1] = mn1;
  }
  b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
}
template <int NT>
__device__ __forceinline__ void softmax_exp(float (&s)[NT][4], float qk_log2, float b0, float b1) {
  #pragma unroll
  for (int n = 0; n < NT; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
}

// Owner combine of this CTA's rows on the cluster path: combine warp cw8 of nw takes rows ri = 4 cw8 + (lane >> 3)
// (+ 4 nw per extra pass); lane l8 = lane & 7 holds the 16 B of each source's f16 row written by fragment lane
// q8 = l8 >> 1, half h8 = l8 & 1: words jn = 4 h8 .. 4 h8 + 3 = dims 8 jn + 2 q8, +1. Every source of the row is
// loaded at once; weights l 2^(m - M) (M = the row's largest partial max: finite, every row sees its own new token);
// rmsnorm over the 8 lanes of the row; sigmoid(gate) computed before the receive wait.
template <int KMAX>
__device__ __forceinline__ void cl_combine(const Params& p, int hp, int b, int part, int KC, int cw8, int nw, int lane,
                                           uint32_t recvo, uint32_t recvml, uint32_t rcvbar, float vsc,
                                           const uint32_t (&g0)[4], bool pre) {
  const int RPM = (RV + KC - 1) / KC;
  const int rb = part * RV / KC, nrow = (part + 1) * RV / KC - rb;
  const int l8 = lane & 7, q8 = l8 >> 1, h8 = l8 & 1;
  #pragma unroll 1
  for (int ri0 = 4 * cw8; ri0 < nrow; ri0 += 4 * nw) {
    const int ri = ri0 + (lane >> 3);
    const bool ok = ri < nrow;
    const int r = rb + (ok ? ri : 0);           // the part's row: token r >> 4, local q-head r & 15
    const int j = r >> 4, qh = 16 * hp + (r & 15);
    const size_t trow = (size_t)b * 8 + j;
    float sg[8];
    {
      const __nv_bfloat16* gp = p.qkv + trow * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + 2 * q8;
      uint32_t gw[4];
      if (pre && ri0 == 4 * cw8) {   // (GPF) the first pass's gate words, loaded by the consumer with its qkv rows
        #pragma unroll
        for (int u = 0; u < 4; ++u) gw[u] = g0[u];
      } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) gw[u] = __ldcg(reinterpret_cast<const unsigned int*>(gp + 8 * (4 * h8 + u)));   // (PDL: after the wait)
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gw[u]);
        sg[2 * u] = __fdividef(1.f, 1.f + __expf(-__low2float(gt)));
        sg[2 * u + 1] = __fdividef(1.f, 1.f + __expf(-__high2float(gt)));
      }
    }
    mb_wait(rcvbar, 0);   // all KC sources' rows for this CTA landed (completed phase: later passes return at once)
    float mk[KMAX], lk[KMAX];
    uint4 ov[KMAX], ow[KMAX];   // fp32: 8 words per source
    #pragma unroll
    for (int k = 0; k < KMAX; ++k) {
      mk[k] = -INFINITY; lk[k] = 0.f; ov[k] = make_uint4(0u, 0u, 0u, 0u); ow[k] = ov[k];
      if (k < KC) {
        const uint32_t so = (uint32_t)(k * RPM + ri);
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
        {   // chunk c = 4 q8 + 2 h8 (+1): position (4 (c & 3) + (c >> 2) + 4 (so & 3)) & 15
          const uint32_t c0 = 4 * q8 + 2 * h8, rot = 4u * (so & 3u);
          ov[k] = lds128(recvo + so * 256u + 16u * ((4u * (c0 & 3u) + (c0 >> 2) + rot) & 15u));
          ow[k] = lds128(recvo + so * 256u + 16u * ((4u * ((c0 + 1) & 3u) + ((c0 + 1) >> 2) + rot) & 15u));
        }
      }
    }
    float M = mk[0];
    #pragma unroll
    for (int k = 1; k < KMAX; ++k) M = fmaxf(M, mk[k]);
    float a[8], den = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.f;
    #pragma unroll
    for (int k = 0; k < KMAX; ++k) {
      const float w = (mk[k] == -INFINITY) ? 0.f : lk[k] * ex2(mk[k] - M);
      den += w;
      const uint32_t wv[8] = {ov[k].x, ov[k].y, ov[k].z, ov[k].w, ow[k].x, ow[k].y, ow[k].z, ow[k].w};
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 f = make_float2(__uint_as_float(wv[2 * u]), __uint_as_float(wv[2 * u + 1]));
        a[2 * u] = fmaf(w, f.x, a[2 * u]); a[2 * u + 1] = fmaf(w, f.y, a[2 * u + 1]);
      }
    }
    const float inv = __fdividef(vsc, den);
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] *= inv; ss = fmaf(a[i], a[i], ss); }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    if (ok) {
      __nv_bfloat16* op = p.out + trow * (p.Hq * 64) + qh * 64 + 2 * q8;
      #pragma unroll
      for (int u = 0; u < 4; ++u)
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * (4 * h8 + u)) =
            __floats2bfloat162_rn(a[2 * u] * rn * sg[2 * u], a[2 * u + 1] * rn * sg[2 * u + 1]);
    }
  }
}

// segment of request b within this unit's range [t0, t1) of the batch-flattened token space
struct Seg { int seq, lo, pos_s, pos_e, ntile; };
__device__ __forceinline__ Seg seg_of(const VHdr& hd, int b, int t0, int t1) {
  Seg s;
  s.seq = hd.seq[b]; s.lo = hd.lo[b];
  s.pos_s = max(0, max(t0, hd.pref[b]) - hd.pref[b] - hd.xph) + s.lo;   // the first xph tokens of the range: phantom
  s.pos_e = max(0, min(t1, hd.pref[b + 1]) - hd.pref[b] - hd.xph) + s.lo;
  s.ntile = (max(0, min(s.pos_e, s.seq) - s.pos_s) + VT - 1) / VT;   // gathered tiles: positions < seq only
  return s;
}

template <int MODE>   // instantiated for 0 (clusters of KC <= 8) and 4 (KC <= 4: the idle loader warps take combine rows)
__global__ void __launch_bounds__(VTHR, 1) vkernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  VHdr& hd = *reinterpret_cast<VHdr*>(dsm);
  const uint32_t hdb = smem_u32(&hd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t d0 = smem_u32(dsm);
  constexpr int VDK = (MODE == 0 || MODE == 4) ? VDC : VD;   // stages of this instance
  const uint32_t qt = (d0 + VHDR_BYTES + 2 * VCO_BYTES + 1023) & ~1023u;   // Q tile [64 rows][128 B] (both heads)
  const uint32_t st0 = qt + 64 * 128;                                       // stage ring (1024-aligned)
  const uint32_t v16b = st0 + VDK * VSTAGE;   // NVB f16 V buffers, each [head][128 tok][128 B]
  constexpr bool F8 = true;    // FP8 PV: E4M3 P, V^T transposed by the loaders
  const uint32_t knew = v16b + (F8 ? NVB * 2 * VT8 : NVB * 2 * VT * 128);   // new tokens: K FP8 [16][128 B] (both heads), then f16 V per head
  const uint32_t ones = knew + 3 * 2048;              // 16 rows x 128 B of f16 1.0: the PV B operand's columns 64..71
  const uint32_t recvo = ones + 2048, recvml = recvo + RCVS * 256;   // fp32   // [KC][RPM] f16 O / l rows (fragment order) / (m, l)
  const int c = blockIdx.x, hp = blockIdx.y, B = p.B, U = p.G;
  const int sh = p.page_shift;

  const int KC = (MODE == 0 || MODE == 4) ? max(p.KC, 1) : 0;   // compile-time zero / non-zero per instance
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may launch (PDL)

  if (KC) {
    // cluster path: request b = blockIdx.x / KC, part = cluster rank; tile-aligned parts of [lo, seq + 8)
    if (warp == 0 && lane == 0) {
      const int b = blockIdx.x / KC, part = blockIdx.x % KC;
      const int seq = p.seq_lens[b];
      const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
      const int n = seq + 8 - lo, nm = seq - lo, T = (nm + VT - 1) / VT;   // gathered tiles cover [lo, seq)
      hd.lo[b] = lo; hd.seq[b] = seq; hd.pref[b] = 0; hd.pref[b + 1] = n; hd.xph = 0;
      // T tiles over KC parts, the T % KC spare tiles on the FIRST parts: the last part also runs the new tokens
      const int q0 = T / KC, r0 = T % KC;
      hd.t0 = min(nm, (part * q0 + min(part, r0)) * VT);
      hd.t1 = (part == KC - 1) ? n : min(nm, ((part + 1) * q0 + min(part + 1, r0)) * VT);
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      mb_init((hdb + (uint32_t)offsetof(VHdr, rcv)), 1 + 8);   // + the 8 consumer warps' local-row arrivals
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      {   // every OTHER source pushes this CTA's rows [rb, re): (KC - 1) x rows x (256 + 8) bytes; own rows: st.shared
        const int rows = (part + 1) * RV / KC - part * RV / KC;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(hdb + (uint32_t)offsetof(VHdr, rcv)),
                     "r"((KC - 1) * rows * 264) : "memory");
      }
    }
  } else if (warp == 0) {
    const int xph = (MODE == 2) ? p.xph : 0;   // phantom tokens per request (host: shapes only)
    if (lane == 0) hd.xph = xph;
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
        n = seq + 8 - lo + xph;
        hd.lo[b] = lo; hd.seq[b] = seq;
      }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) hd.pref[b + 1] = run + x;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) {
      hd.pref[0] = 0;
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  // (LSEQ) cluster path: each loader thread reads seq_lens (one request per warp), derives its part's segment as warp
  // 0 lane 0 does above, and issues its first PD page-table loads now, before the CTA barrier
  int ls_ptr[PD];
  Seg ls_sg;
  if (KC && warp < NLDW) {
    const int b = blockIdx.x / KC, part = blockIdx.x % KC;
    const int seq = p.seq_lens[b];
    const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
    const int n = seq + 8 - lo, nm = seq - lo, T = (nm + VT - 1) / VT;
    const int q0 = T / KC, r0 = T % KC;
    const int lt0 = min(nm, (part * q0 + min(part, r0)) * VT);
    const int lt1 = (part == KC - 1) ? n : min(nm, ((part + 1) * q0 + min(part + 1, r0)) * VT);
    ls_sg.seq = seq; ls_sg.lo = lo;
    ls_sg.pos_s = lt0 + lo; ls_sg.pos_e = min(lt1, n) + lo;   // seg_of with pref = 0, xph = 0
    ls_sg.ntile = (max(0, min(ls_sg.pos_e, seq) - ls_sg.pos_s) + VT - 1) / VT;
    const int* ptb = p.page_table + (size_t)b * p.pt_stride;
    #pragma unroll
    for (int d = 0; d < PD; ++d) {
      const int pos = ls_sg.pos_s + d * VT + 32 * warp + lane;
      ls_ptr[d] = pos < ls_sg.pos_e ? __ldg(ptb + (pos >> sh)) : 0;
    }
  }
  // (KSF) the consumers' scalar inputs now (none is written by a PDL primary): their warps idle at the barrier below
  float e_ks = 1.f, e_vs = 1.f, e_invf = 0.f;
  int64_t e_crow = 0;
  if (warp >= NLDW) {
    const int c_wt0 = (tid - NLD) & 127;
    e_ks = *p.k_scale; e_vs = *p.v_scale;
    if (p.rope) e_invf = __ldg(p.inv_freq + (c_wt0 & 31));
    if (KC && (int)(blockIdx.x % KC) == KC - 1) e_crow = p.cache_loc[(blockIdx.x / KC) * 8 + (c_wt0 >> 4)];
  }
  __syncthreads();
  // receive mbarriers initialized: fence.mbarrier_init.release.cluster (the initializing thread) + a relaxed arrive
  // here + the acquire wait before the first push (CUTLASS's cluster pipeline init pattern)
  if (KC) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int N = KC ? 0 : hd.pref[B];
  const bool dense = N >= U;
  const int t0 = KC ? hd.t0 : (int)((long long)c * N / U), t1 = KC ? hd.t1 : (int)((long long)(c + 1) * N / U);
  int bfirst = KC ? (int)(blockIdx.x / KC) : 0;
  if (!KC && t0 < t1) { while (hd.pref[bfirst + 1] <= t0) ++bfirst; }

  if (warp < NLDW) {
    // ============================ loaders ============================
    // per-thread copy bases: this lane's 16 B chunk (lane & 7) of a row; row offsets in 16 B units (< 2^32: caches up to 64 GB)
    const uint8_t* kb16 = p.k_cache + (lane & 7) * 16;
    const uint8_t* vb16 = p.v_cache + (lane & 7) * 16;
    const uint32_t rb16 = (uint32_t)p.row_bytes >> 4, hp8 = (uint32_t)hp * 8u;
    const long long dkv = (long long)(p.v_cache - p.k_cache);
    // PV transpose roles : LDSM.T source row (key 16 g + 8 (mi & 1) + rr, chunk 2 warp + (mi >> 1));
    // STSM destination row (matrix mi, row c: dim nrow of head warp >> 1); PRMT selectors by the data role (cd = lane >> 2)
    // (each warp: its own key rows 32 warp .. + 31 = 16-key groups 2 warp + gg; all 4 chunk pairs cp of both heads)
    constexpr int GPW = (VT / NLDW) / 16;   // 16-key groups per loader warp per tile (2)
    const int tmi = lane >> 3, trr = lane & 7, tcd = lane >> 2;
    uint32_t tsrc[GPW], tgx[GPW];
    const uint32_t tsw = (uint32_t)(((tmi >> 1) ^ trr) << 4);
    const int nrow = 16 * (tmi >> 1) + 2 * trr + (((trr >> 2) ^ tmi) & 1);   // + 32 (cp & 1): the dim row
    const uint32_t tdst = (uint32_t)(nrow * 128), tn7 = (uint32_t)(nrow & 7) << 4;
    #pragma unroll
    for (int gg = 0; gg < GPW; ++gg) {
      const int g = GPW * warp + gg;
      tsrc[gg] = (uint32_t)((16 * g + 8 * (tmi & 1) + trr) * 128);
      tgx[gg] = ((uint32_t)g << 4) ^ tn7;
    }
    const uint32_t selA = tcd < 4 ? 0x6420u : 0x7531u, selB = tcd < 4 ? 0x7531u : 0x6420u;
    (void)tsrc; (void)tgx; (void)selA; (void)selB; (void)tdst;
    if (t0 < t1) {
      int tg = 0;   // global tile counter (stage / phase)
      auto convert = [&](int t) {   // global tile t of the unit
          const int s = t % (unsigned)VDK, vb = t % (unsigned)NVB;
          mb_wait((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);                       // every loader's rows landed
          if (t >= NVB) mb_wait((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(vb)), ((t / (unsigned)NVB) + 1) & 1); // PV of tile t - NVB done
          const uint32_t vst = st0 + s * VSTAGE + VT * 128, vdst = v16b + vb * (2 * VT * 128);
          if constexpr (F8) {
            // V^T of both heads (K-major, 128B swizzle): row n = dim, the 16 B chunk g of a row = keys 16 g .. 16 g
            // + 15 in the order kk = 4 q + 2 h + b <-> key 8 h + 2 q + b (the S accumulator's order of thread q's keys);
            // per (16-key group, 32 dims): one LDSM.T, 4 PRMT, one STSM. A warp transposes only the 32 key rows it
            // gathered itself: its program order keeps these reads before its next cp.async into the stage.
            const uint32_t vtb = v16b + vb * (2 * VT8) + tdst;
            #pragma unroll
            for (int gg = 0; gg < GPW; ++gg) {
              #pragma unroll
              for (int cp = 0; cp < 4; ++cp) {   // chunks 2 cp, 2 cp + 1 = head cp >> 1, dims 32 (cp & 1) .. + 31
                uint32_t r0, r1, r2, r3;
                ldsm4t(vst + tsrc[gg] + (((uint32_t)(2 * cp) << 4) ^ tsw), r0, r1, r2, r3);
                const uint32_t w0 = prmt(r0, r1, selA), w1 = prmt(r0, r1, selB);
                const uint32_t w2 = prmt(r2, r3, selA), w3 = prmt(r2, r3, selB);
                stsm4((vtb + (uint32_t)((cp >> 1) * VT8 + (cp & 1) * 32 * 128)) | tgx[gg], w0, w1, w2, w3);
              }
            }
            (void)vdst;
          } else {
          // thread: token row tau = tid (0..127), both heads: 8 x 16 B in, 16 x 16 B out
          const int tau = tid;
          #pragma unroll
          for (int ch = 0; ch < 8; ++ch) {
            const uint4 x = lds128(vst + tau * 128 + ((ch ^ (tau & 7)) << 4));   // lanes hit 8 distinct banks
            uint32_t w[8];
            e4m3x4_f16(x.x, w[0], w[1]); e4m3x4_f16(x.y, w[2], w[3]);
            e4m3x4_f16(x.z, w[4], w[5]); e4m3x4_f16(x.w, w[6], w[7]);
            const int hh = ch >> 2, i = ch & 3;     // head, 16-dim chunk of the head
            const uint32_t d = vdst + hh * (VT * 128) + tau * 128;
            sts128(d + (((2 * i) ^ (tau & 7)) << 4), w[0], w[1], w[2], w[3]);
            sts128(d + (((2 * i + 1) ^ (tau & 7)) << 4), w[4], w[5], w[6], w[7]);
          }
          }   // else
          fence_async();                           // f16 V (generic stores) -> visible to the PV wgmma (async proxy)
          mb_arrive((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)));
        };
      constexpr int LA = VDK - 1;   // the conversion runs LA tiles behind the issue, across segment boundaries
      for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
        const Seg sg = KC ? ls_sg : seg_of(hd, b, t0, t1);
        const int* ptb = p.page_table + (size_t)b * p.pt_stride;
        // page-table entries: lane holds the entry of row 32 warp + lane of tile it + d (register ring)
        auto ld_pt = [&](int it) -> int {
          const int pos = sg.pos_s + it * VT + 32 * warp + lane;
          return pos < sg.pos_e ? __ldg(ptb + (pos >> sh)) : 0;
        };
        // issue tile it (LA = VDK - 1 tiles ahead of the conversion), convert tile it - LA
        auto issue = [&](int it, int e_pt) {
          const int t = tg + it, s = t % (unsigned)VDK;
          if (t >= VDK) mb_wait((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), ((t / (unsigned)VDK) + 1) & 1);   // both heads' QK of tile t - VDK done
          const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
          const int tp = sg.pos_s + it * VT;
          // this lane's row (32 warp + lane) -> its cache offset in 16 B units, once per tile; the issuing lanes fetch
          // it by shuffle and form each address with one wide multiply-add (no per-copy 64-bit address math)
          const int pl = tp + 32 * warp + lane;
          const uint32_t o16 = (uint32_t)((e_pt << sh) + (pl & ((1 << sh) - 1))) * rb16 + hp8;
          const int lim = min(sg.pos_e, sg.seq) - (tp + 32 * warp + (lane >> 3));   // row 4u + (lane >> 3) valid iff 4u < lim
          // (KF) the tile's K rows first, arrive on fullk[s]; then its V rows, arrive on full[s] (below)
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = 32 * warp + 4 * u + (lane >> 3), ch = lane & 7;
            const uint32_t e16 = __shfl_sync(0xffffffffu, o16, 4 * u + (lane >> 3));
            const int nb = (4 * u < lim) ? 16 : 0;   // beyond the segment / new tokens (consumers' mini-tile): zero-fill
            const uint32_t off = r * 128 + ((ch ^ (r & 7)) << 4);
            cp_async16(kst + off, madw16(e16, kb16), nb);   // one IMAD.WIDE.U32
          }
          cp_arrive(__shfl_sync(0xffffffffu, hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s), 0));
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = 32 * warp + 4 * u + (lane >> 3), ch = lane & 7;
            const uint32_t e16 = __shfl_sync(0xffffffffu, o16, 4 * u + (lane >> 3));
            const int nb = (4 * u < lim) ? 16 : 0;
            const uint32_t off = r * 128 + ((ch ^ (r & 7)) << 4);
            const uint8_t* ka = madw16(e16, kb16);
            const uint8_t* va; asm("add.s64 %0, %1, %2;" : "=l"(va) : "l"(ka), "l"(dkv));   // V row = K row + (v - k)
            cp_async16(vst + off, va, nb);
          }
          cp_arrive(__shfl_sync(0xffffffffu, hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s), 0));
        };
        int ptr[PD];   // ptr[k] = this lane's page-table entry of tile i + k (rotated every step)
        #pragma unroll
        for (int d = 0; d < PD; ++d) ptr[d] = KC ? ls_ptr[d] : ld_pt(d);
        // step i: issue tile i, then convert global tile tg + i - LA (possibly the previous segment's)
        #pragma unroll 1
        for (int i = 0; i < sg.ntile; ++i) {
          issue(i, ptr[0]);
          #pragma unroll
          for (int d = 0; d < PD - 1; ++d) ptr[d] = ptr[d + 1];
          ptr[PD - 1] = ld_pt(i + PD);
          if (tg + i >= LA) convert(tg + i - LA);
        }
        tg += sg.ntile;
      }
      for (int g = max(tg - LA, 0); g < tg; ++g) convert(g);   // the unit's last LA tiles
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    if (KC) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // (completes the start barrier)
    if (MODE == 4) {   // the loader warps take combine slots 8 .. 11 (of 12 combine warps) of this CTA's part
      asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: the gates are read from qkv
      const uint32_t gz[4] = {0u, 0u, 0u, 0u};
      cl_combine<4>(p, hp, blockIdx.x / KC, blockIdx.x % KC, KC, 8 + warp, 12, lane, recvo, recvml,
                    hdb + (uint32_t)offsetof(VHdr, rcv), *p.v_scale, gz, false);
    }
    return;
  }

  // ============================ consumers ============================
  // ---- the consumers' first global loads: inv_freq / cache_loc, and the qkv rows (Q, the new tokens' K / V) now when
  // standalone, right after griddepcontrol.wait when a PDL secondary ----
  const int c_ct = tid - NLD, c_hk = c_ct >> 7, c_wt = c_ct & 127;
  const int c_b = blockIdx.x / KC, c_part = blockIdx.x % KC;
  const bool c_last = (c_part == KC - 1);   // the cluster split's last part holds the block's 8 new tokens
  uint4 e_q[4];
  uint2 e_kk = make_uint2(0u, 0u), e_vv = make_uint2(0u, 0u);
  uint32_t e_g[4] = {0u, 0u, 0u, 0u};
  auto ld_qkv = [&]() {
    {   // this thread's Q row half (token jq, q-head 16 hp + 8 hk + (r & 7), dims 32 (wt & 1) ..)
      const int r = c_wt >> 1, jq = 2 * (r >> 4) + ((r >> 3) & 1);
      const __nv_bfloat16* src = p.qkv + (size_t)(c_b * 8 + jq) * p.qkv_stride + (16 * hp + 8 * c_hk + (r & 7)) * 64 +
                                 32 * (c_wt & 1);
      #pragma unroll
      for (int i = 0; i < 4; ++i) e_q[i] = __ldcg(reinterpret_cast<const uint4*>(src + 8 * i));   // L2-coherent (PDL)
    }
    if (c_last) {   // the new tokens' K / V rows: thread = (token wt >> 4, dims 4 (wt & 15) .. + 3) of KV head 2 hp + hk
      const __nv_bfloat16* base = p.qkv + (size_t)(c_b * 8 + (c_wt >> 4)) * p.qkv_stride;
      const int kvh = 2 * hp + c_hk, d4 = 4 * (c_wt & 15);
      e_kk = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + kvh) * 64 + d4));
      e_vv = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + p.Hkv + kvh) * 64 + d4));
    }
  };
  if (!p.pdl) ld_qkv();
  const int ct = tid - NLD;              // 0..255
  // KV head, thread / warp within the warpgroup; hk / cw broadcast so that ptxas knows they are warp-uniform (the
  // wgmma descriptors derived from them then live in uniform registers: no R2UR + 13-cycle stall per wgmma)
  const int hk = __shfl_sync(0xffffffffu, ct >> 7, 0), wt = ct & 127, cw = __shfl_sync(0xffffffffu, wt >> 5, 0);
  // the ones block of the PV B operand (each warpgroup writes all of it, identical values; made visible to the async
  // proxy by the Q-tile fence + barrier before any wgmma)
  sts128(ones + 16 * wt, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
  if (F8)   // rows 64..71 of this head's two V^T buffers: E4M3 1.0 (the PV's row-sum columns)
    sts128(v16b + ((wt >> 6) * 2 + hk) * VT8 + 8192 + 16 * (wt & 63), 0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  const int g = lane >> 2, q = lane & 3;
  VCo& co = *reinterpret_cast<VCo*>(dsm + VHDR_BYTES + hk * VCO_BYTES);
  const int wgbar = 3 + hk;              // named barrier of this consumer warpgroup
  const float qk_log2 = p.qk_log2 * e_ks;   // (KSF) loaded at kernel start
  const float vsc = e_vs;
  // softmax ping-pong: head hk waits on barrier 5 + hk for its turn; the other head releases it after its own softmax
  int ntot = 0;   // tiles of this unit (both heads see the same sequence)
  if (t0 < t1) {
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) ntot += seg_of(hd, b, t0, t1).ntile;
  }
  if (hk == 1 && ntot > 0) nbar_arrive(5, 256);
  asm volatile("griddepcontrol.wait;" ::: "memory");   // PDL: qkv (the primary's output) is complete and visible
  if (p.pdl) ld_qkv();   // (standalone: issued before the CTA barrier)
  const uint32_t vnew = knew + 2048 + hk * 2048;   // this head's f16 V rows of the new tokens [16][128 B]
  float o[9][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};   // o[8]: row sums (ones columns)
  float lacc[2] = {0.f, 0.f};   // row sums promoted to fp32 after every PV (the FP8 tensor-core sums keep ~14 bits)
  #pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  if (t0 < t1 || KC) {
    int tg = 0;
    {   // the cluster path: exactly one segment (request bfirst = blockIdx.x / KC)
      const int b = bfirst;
      const Seg sg = seg_of(hd, b, t0, t1);
      const int segid = c + b;
      float* po = p.part_o + ((size_t)hp * (U + B) + segid) * RV * 64;
      float2* pml = p.part_ml + ((size_t)hp * (U + B) + segid) * RV;
      const int j0 = max(sg.pos_s, sg.seq) - sg.seq, j1 = min(sg.pos_e, sg.seq + 8) - sg.seq;
      // RoPE table and Q fragments of this KV head (stored in A-fragment order, reloaded every tile)
      if (p.rope) {
        for (int t = wt; t < 256; t += 128) co.cs[t] = rope_cs(sg.seq + (t >> 5), e_invf);   // (t & 31 = wt & 31)
      }
      nbar(wgbar, 128);
      if (j1 > j0) {
        // this head's new rows: thread = (token j = wt >> 4, dims 4 (wt & 15) .. + 3); cache + smem mini-tile
        const int j = wt >> 4, d4 = 4 * (wt & 15), kvh = 2 * hp + hk;
        const bool act = j >= j0 && j < j1;
        const int trow = b * 8 + j;
        const __nv_bfloat16* base = p.qkv + (size_t)trow * p.qkv_stride;
        (void)base; (void)trow;
        uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
        int64_t crow = 0;
        if (act) { kk = e_kk; vv = e_vv; crow = e_crow; }   // (preloaded: the last part's rows)
        const float ks = e_ks, vs = e_vs;
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
        x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
        if (p.rope) {
          const float2 c0 = co.cs[j * 32 + 2 * (wt & 15)], c1 = co.cs[j * 32 + 2 * (wt & 15) + 1];
          const float y0 = x0 * c0.x - x1 * c0.y, y1 = x0 * c0.y + x1 * c0.x;
          const float y2 = x2 * c1.x - x3 * c1.y, y3 = x2 * c1.y + x3 * c1.x;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        uint32_t kb = pack4(x0 / ks, x1 / ks, x2 / ks, x3 / ks);
        uint32_t vb = pack4(__low2float(v2[0]) / vs, __high2float(v2[0]) / vs, __low2float(v2[1]) / vs,
                            __high2float(v2[1]) / vs);
        if (act) {
          *reinterpret_cast<uint32_t*>(p.k_cache + crow * p.row_bytes + kvh * 64 + d4) = kb;
          *reinterpret_cast<uint32_t*>(p.v_cache + crow * p.row_bytes + kvh * 64 + d4) = vb;
        } else {
          kb = 0u; vb = 0u;
        }
        uint32_t vlo, vhi;
        e4m3x4_f16(vb, vlo, vhi);
        {
          const int kbyte = 64 * hk + d4, vbyte = 2 * d4;
          const uint32_t ka = knew + j * 128 + (((kbyte >> 4) ^ (j & 7)) << 4) + (kbyte & 15);
          const uint32_t kz = knew + (8 + j) * 128 + (((kbyte >> 4) ^ ((8 + j) & 7)) << 4) + (kbyte & 15);
          const uint32_t va = vnew + j * 128 + (((vbyte >> 4) ^ (j & 7)) << 4) + (vbyte & 15);
          const uint32_t vz = vnew + (8 + j) * 128 + (((vbyte >> 4) ^ ((8 + j) & 7)) << 4) + (vbyte & 15);
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(kz), "r"(0u) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(vz), "r"(0u), "r"(0u) : "memory");
        }
        fence_async();   // the mini-tile's smem -> visible to this warpgroup's wgmma (after the barrier below)
      }
      {
        // Q tile rows: M-row r = 16 w + 8 u + g' <-> (token 2 w + u, q-head g'); thread wt: row wt >> 1, half wt & 1
        const int r = wt >> 1, jq = 2 * (r >> 4) + ((r >> 3) & 1);
        q_row32u(p, e_q, jq, wt & 1, co.cs, qt, r, hk);
        fence_async();       // generic-proxy Q stores -> visible to the async proxy (wgmma) after the barrier
        nbar(wgbar, 128);    // the whole Q tile written before any of this warpgroup's wgmmas read it
      }
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      uint32_t ap[F8 ? 4 : 8][4];   // E4M3 P: 4 k32 steps x 4 words
      #pragma unroll
      for (int i = 0; i < (F8 ? 4 : 8); ++i) ap[i][0] = ap[i][1] = ap[i][2] = ap[i][3] = 0u;
      const int qp0 = sg.seq + 2 * cw, qp1 = qp0 + 1;
      const int tgu = __shfl_sync(0xffffffffu, tg, 0), ntu = __shfl_sync(0xffffffffu, sg.ntile, 0);   // warp-uniform
      float sc[16][4];
      #pragma unroll
      for (int i = 0; i < 16; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
      bool full_ok = false;   // full(t) already seen complete by the early test during softmax(t - 1)
      #pragma unroll 1
      for (int it = 0; it < ntu; ++it) {
        const int t = tgu + it, s = t % (unsigned)VDK;
        if (!full_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);   // (KF) K only
        fence_async();   // the cp.async writes (generic proxy) -> visible to this thread's wgmma (async proxy)
        const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
        uint64_t kd0, kd1, qd0, qd1;
        desc2(kst + 64 * hk, 2, kd0, kd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        // QK(t) goes out while PV(t - 1) may still run (S, P and O stay in distinct registers); one wait for both
        fence_regs(sc);
        wgmma_fence();
        wgmma_qk128ss_z(sc, qd0, kd0);
        wgmma_qk128ss(sc, qd1, kd1);
        wgmma_commit();
        wgmma_wait<0>();    // QK(t) done, and PV(t - 1) before it: ap / its f16 V buffer are free
        fence_regs(sc); fence_regs(o); fence_regs(ap);
        if constexpr (F8) {   // PV(t - 1) retired: its row sums -> fp32
          lacc[0] += o[8][0]; lacc[1] += o[8][2];
          o[8][0] = o[8][1] = o[8][2] = o[8][3] = 0.f;
        }
        if (it > 0) {
          __syncwarp();
          if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((t - 1) % (unsigned)NVB)));
        }
        const int vb0 = t % (unsigned)NVB;
        const bool v_ok = mb_test((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb0)), (t / (unsigned)NVB) & 1);
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)));   // this warp's QK read of the stage's K is done
        const int tp = sg.pos_s + it * VT;
        const bool edge = (tp + VT > sg.pos_e) || (tp + VT > sg.seq) || (p.window && tp < sg.lo + 8);
        if (edge) {
          // gathered keys are < seq <= every query position: only the column bound (segment end / seq) and, on the
          // request's first tile, the window start (first n8 block only) can mask
          const int base = tp + 2 * q;
          const int H = min(sg.pos_e, sg.seq) - base;      // column c = 8 nt + e valid iff c < H
          #pragma unroll
          for (int nt = 0; nt < 16; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (8 * nt + e >= H) { sc[nt][e] = -INFINITY; sc[nt][2 + e] = -INFINITY; }
            }
          }
          if (p.window && tp < sg.lo + 8) {
            const int L0 = sg.seq - p.window + 1 + 2 * cw - base;   // row g: c >= L0; row g+8: c >= L0 + 1
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (e < L0) sc[0][e] = -INFINITY;
              if (e < L0 + 1) sc[0][2 + e] = -INFINITY;
            }
          }
        }
        nbar(5 + hk, 256);                      // my turn (the other head finished its previous softmax)
        {
          const int tn = t + 1;
          full_ok = (it + 1 < ntu) &&
                    mb_test((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(tn % (unsigned)VDK)), (tn / (unsigned)VDK) & 1);
        }
        softmax_rows<16, F8>(sc, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        if (hk == 0 || tg + it + 1 < ntot) nbar_arrive(6 - hk, 256);   // hand over (head 1: not after the last tile)
        const int vb = t % (unsigned)NVB;
        if constexpr (F8) {
          // k-step j (keys 32 j .. 32 j + 31): a0 = row g, kk 4q..4q+3 <-> keys 32 j + {2q, 2q+1, 8+2q, 9+2q} =
          // S blocks 4j / 4j+1 (cols 2q, 2q+1); a1 = row g+8; a2 / a3 = keys + 16 (blocks 4j+2 / 4j+3); E4M3
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            ap[j][0] = pack4(sc[4 * j][0], sc[4 * j][1], sc[4 * j + 1][0], sc[4 * j + 1][1]);
            ap[j][1] = pack4(sc[4 * j][2], sc[4 * j][3], sc[4 * j + 1][2], sc[4 * j + 1][3]);
            ap[j][2] = pack4(sc[4 * j + 2][0], sc[4 * j + 2][1], sc[4 * j + 3][0], sc[4 * j + 3][1]);
            ap[j][3] = pack4(sc[4 * j + 2][2], sc[4 * j + 2][3], sc[4 * j + 3][2], sc[4 * j + 3][3]);
          }
          const uint32_t vt = v16b + vb * (2 * VT8) + hk * VT8;
          uint64_t vd[4];
          desc2(vt, 2, vd[0], vd[1]);
          desc2(vt + 64, 2, vd[2], vd[3]);
          if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);   // the loaders transposed this tile's V
          fence_regs(o); fence_regs(ap);
          wgmma_fence();
          #pragma unroll
          for (int j = 0; j < 4; ++j) wgmma_pv72e(o, ap[j][0], ap[j][1], ap[j][2], ap[j][3], vd[j]);
        } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          ap[ks][0] = pack_h2(sc[2 * ks][0], sc[2 * ks][1]);
          ap[ks][1] = pack_h2(sc[2 * ks][2], sc[2 * ks][3]);
          ap[ks][2] = pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]);
          ap[ks][3] = pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3]);
        }
        const uint32_t v16 = v16b + vb * (2 * VT * 128) + hk * (VT * 128);
        uint64_t vd[8];
        desc4v(v16, ones, vd[0], vd[1], vd[2], vd[3]);
        desc4v(v16 + 4 * 2048, ones, vd[4], vd[5], vd[6], vd[7]);
        if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);   // the loaders converted this tile's V
        fence_regs(o); fence_regs(ap);
        wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) wgmma_pv72(o, ap[ks][0], ap[ks][1], ap[ks][2], ap[ks][3], vd[ks]);
        }   // else
        wgmma_commit();
        fence_regs(o);
      }
      wgmma_wait<0>();
      fence_regs(o); fence_regs(ap);
      if (sg.ntile > 0) {
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((tg + sg.ntile - 1) % (unsigned)NVB)));
      }
      if (j1 > j0) {
        // ---- the block's new tokens j0 .. j1-1 (causal) from the smem mini-tile ----
        nbar(wgbar, 128);   // every thread's new rows are in smem (each fenced its own stores)
        uint64_t nd0, nd1, qd0, qd1, vn0, vn1, vn2, vn3;
        desc2(knew + 64 * hk, 2, nd0, nd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        desc4v(vnew, ones, vn0, vn1, vn2, vn3);
        float sn[2][4];
        fence_regs(o);
        wgmma_fence();
        wgmma_qk16ss_0(sn, qd0, nd0);
        wgmma_qk16ss(sn, qd1, nd1);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(sn);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int jp = 8 * nt + 2 * q + e;
            const bool ok = jp >= j0 && jp < j1;
            if (!(ok && jp <= 2 * cw)) sn[nt][e] = -INFINITY;
            if (!(ok && jp <= 2 * cw + 1)) sn[nt][2 + e] = -INFINITY;
          }
        }
        softmax_rows(sn, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        const uint32_t pa0 = pack_h2(sn[0][0], sn[0][1]), pa1 = pack_h2(sn[0][2], sn[0][3]);
        const uint32_t pa2 = pack_h2(sn[1][0], sn[1][1]), pa3 = pack_h2(sn[1][2], sn[1][3]);
        fence_regs(o);
        wgmma_fence();
        wgmma_pv72(o, pa0, pa1, pa2, pa3, vn0);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(o);
      }
      // ---- this segment's partial: rows r = token * 16 + 8 hk + g ----
      l[0] = o[8][0]; l[1] = o[8][2];   // row sums from the ones columns (already complete over the quad)
      if (F8) { l[0] += lacc[0]; l[1] += lacc[1]; }   // + the part promoted to fp32
      const int r0 = (2 * cw) * 16 + 8 * hk + g, r1 = r0 + 16;
      (void)r0; (void)r1; (void)po; (void)pml;
      // cluster path: the partial stays in registers until the push below
      tg += sg.ntile;
    }

    if (KC) {
      // ---------------- cluster combine: push partial rows to their owner CTA, combine locally ----------------
      const int b = blockIdx.x / KC, part = blockIdx.x % KC, cwarp = ct >> 5;
      const int RPM = (RV + KC - 1) / KC;              // rows per owner (receive slots per source)
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's receive mbarrier is initialized
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = (2 * cw + rr) * 16 + 8 * hk + g;
        const int owner = ((r + 1) * KC - 1) / RV, rbo = owner * RV / KC;
        const uint32_t sl = (uint32_t)(part * RPM + (r - rbo));
        if (owner == part) {   // own row: local smem, no DSMEM
          const float inv = l[rr] > 0.f ? __fdividef(1.f, l[rr]) : 0.f;
          const uint32_t lo8 = recvo + sl * 256u;
          #pragma unroll
          for (int u = 0; u < 4; ++u)
            sts128(lo8 + 16u * ((4u * u + q + 4u * (sl & 3u)) & 15u), __float_as_uint(o[2 * u][2 * rr] * inv), __float_as_uint(o[2 * u][2 * rr + 1] * inv),
                   __float_as_uint(o[2 * u + 1][2 * rr] * inv), __float_as_uint(o[2 * u + 1][2 * rr + 1] * inv));
          if (q == 0)
            asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(recvml + sl * 8u), "r"(__float_as_uint(m[rr])),
                         "r"(__float_as_uint(l[rr])) : "memory");
          continue;
        }
        uint32_t ro, rml, rmb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ro) : "r"(recvo + sl * 256u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rml) : "r"(recvml + sl * 8u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(hdb + (uint32_t)offsetof(VHdr, rcv)), "r"(owner));
        // O / l as f16 in fragment order: lane q's words jn = 0..7 (dims 8 jn + 2q, +1) -> bytes 32 q .. 32 q + 31
        const float inv = l[rr] > 0.f ? __fdividef(1.f, l[rr]) : 0.f;   // (l = 0: a row without visible keys here)
        uint32_t w[16];   // fp32 O / l: pairs jn = 0..7 -> bytes 64 q .. 64 q + 63
        #pragma unroll
        for (int jn = 0; jn < 8; ++jn) { w[2 * jn] = __float_as_uint(o[jn][2 * rr] * inv); w[2 * jn + 1] = __float_as_uint(o[jn][2 * rr + 1] * inv); }
        #pragma unroll
        for (int u = 0; u < 4; ++u)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(ro + 16u * ((4u * u + q + 4u * (sl & 3u)) & 15u)), "r"(w[4 * u]), "r"(w[4 * u + 1]), "r"(w[4 * u + 2]), "r"(w[4 * u + 3]), "r"(rmb) : "memory");
        if (q == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(rml), "r"(__float_as_uint(m[rr])), "r"(__float_as_uint(l[rr])), "r"(rmb) : "memory");
      }
      __syncwarp();
      if (lane == 0) mb_arrive(hdb + (uint32_t)offsetof(VHdr, rcv));   // this warp's local rows stored
      constexpr bool GPRE = false;
      if (MODE == 4) cl_combine<4>(p, hp, b, part, KC, cwarp, 12, lane, recvo, recvml, hdb + (uint32_t)offsetof(VHdr, rcv), vsc, e_g, GPRE);
      else cl_combine<8>(p, hp, b, part, KC, cwarp, 8, lane, recvo, recvml, hdb + (uint32_t)offsetof(VHdr, rcv), vsc, e_g, GPRE);
      return;
    }
  }
  // exit: the counters were reset by each request's last combiner (graph-replay safe)
}

}  // namespace s6
using namespace s6;

static int vsmem_cl();
int64_t s6_max_clusters(int64_t kc) {
  const int smem = vsmem_cl();
  cudaFuncSetAttribute(kc <= 4 ? vkernel<4> : vkernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(kc * 16), 1, 1); cfg.blockDim = dim3(VTHR); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)kc; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, kc <= 4 ? vkernel<4> : vkernel<0>, &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}

static int vsmem_cl() { return VHDR_BYTES + 2 * VCO_BYTES + 1024 + 8192 + VDC * VSTAGE + NVB * 2 * VT8 + 4 * 2048 + RCVS * 264; }

void s6_verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                       torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                       torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv,
                       int64_t page_size, int64_t window, int64_t rope, int64_t KC, double qk_log2) {
  TORCH_CHECK(KC >= 1 && KC <= 8, "cluster path only");
  const int64_t G = B * KC, xph = 0;
  Params prm = {};
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.pt_stride = (int)page_table.size(1);
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.row_bytes = (int)(Hkv * 64);
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.B = (int)B; prm.Hq = (int)Hq; prm.Hkv = (int)Hkv; prm.HP = (int)(Hkv / 2);
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.G = (int)G; prm.KC = (int)KC;
  prm.xph = (int)xph;
  prm.qk_log2 = (float)qk_log2;
  const int smem = vsmem_cl();
  void (*kfn)(const Params) = KC <= 4 ? vkernel<4> : vkernel<0>;
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  dim3 grid(prm.G, prm.HP);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = dim3(VTHR); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  int na = 0;
  if (KC) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)KC; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, kfn, prm);
}
"""


_S6_CPP_SRC = r"""
#include <torch/extension.h>
int64_t s6_max_clusters(int64_t kc);
void s6_verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                       torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                       torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv,
                       int64_t page_size, int64_t window, int64_t rope, int64_t KC, double qk_log2);
"""


def _s6_ext():
    return _load("s6", _S6_CPP_SRC, _S6_CUDA_SRC, ["s6_verify_forward", "s6_max_clusters"])


_S6_MAXCL = {}


def s6_cluster_size(B, HP, window, nsm):
    """Sliding layers: CTAs per request (a cluster of <= 8 sharing partials through DSMEM), the largest size whose
    B * HP clusters are all co-resident; 0 = not served here."""
    kc = min(8, nsm // (B * HP), -(-(window + 7) // 128))
    while kc >= 2:   # (>= 2: a CTA's combine rows fit the 64-row gate buffer)
        if kc not in _S6_MAXCL:
            _S6_MAXCL[kc] = int(_s6_ext().s6_max_clusters(kc))
        if _S6_MAXCL[kc] >= B * HP:
            return kc
        kc -= 1
    return 0


def s6_attn_verify(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, batch, num_q_heads,
                   num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, KC, out=None, **_):
    """Sliding verify block, batch >= 2: one cluster of KC CTAs per request. Returns bf16 [B*8, Hq*64]."""
    dev = qkv.device
    if out is None:
        out = torch.empty((batch * 8, num_q_heads * 64), dtype=torch.bfloat16, device=dev)
    _s6_ext().s6_verify_forward(qkv.view(batch * 8, -1), seq_lens, cache_loc, page_table, k_cache, v_cache,
                                    k_scale, v_scale, _inv_freq(rope_theta, dev), out, batch, num_q_heads,
                                    num_kv_heads, page_size, window, 1 if rope_theta else 0, KC,
                                    sm_scale * qk_scale_factor * 1.4426950408889634)
    return out


def attn_verify(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, batch, q_len,
                num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, out=None):
    """Verify block (q_len 8): the batch-1 sliding kernel, the s6 sliding kernel at batch >= 2, else the general one."""
    kw = dict(batch=batch, q_len=q_len, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, page_size=page_size,
              window=window, rope_theta=rope_theta, qk_scale_factor=qk_scale_factor, sm_scale=sm_scale, out=out)
    args = (qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale)
    if batch > _LAUNCH_MAXB:
        return _attn_chunks(attn_verify, *args, **kw)
    if b1_usable(batch, q_len, num_q_heads, num_kv_heads, window, qkv.device):
        return b1_attn_verify(*args, **kw)
    if (batch >= 2 and window and batch <= 256 and num_q_heads == 8 * num_kv_heads and num_kv_heads % 2 == 0
            and page_size >= 1 and (page_size & (page_size - 1)) == 0):
        KC = s6_cluster_size(batch, num_kv_heads // 2, window, _num_sms(qkv.device))
        if KC:
            return s6_attn_verify(*args, KC=KC, **kw)
    return attn_verify_431(*args, **kw)


# ---- SGLang's path (FA3), used per shape where it is faster (same modules and calls as baseline.py) ----
try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as _fa3
    from sglang.kernels.ops.kvcache.kvcache import store_cache as _store_cache
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm as _FusedQKNorm
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate as _rms_norm_gate
    _HAVE_SGL = True
except Exception:  # dev nodes without SGLang
    _HAVE_SGL = False


_SGL_NORMS = {}
_SGL_ROPE = {}


def _sgl_cos_sin(theta, d, device):
    cache = _SGL_ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float, device=device), inv_freq)
        cache = _SGL_ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


def _sgl_kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    key = (hq, hkv, d)
    if key not in _SGL_NORMS:
        _SGL_NORMS[key] = _FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=1e-5)
    norm = _SGL_NORMS[key]
    if cfg["rope_theta"]:
        q, k = norm(qkv, data["positions"], _sgl_cos_sin(cfg["rope_theta"], d, qkv.device))
    else:
        q, k = norm(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    fp8 = torch.float8_e4m3fn
    _store_cache(k.to(fp8).view(torch.uint8), v.to(fp8).view(torch.uint8),
                 k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                 data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = _fa3(q=q.view(tokens, hq, d).to(fp8), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
               cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
               softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
               window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
               **descale)
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = _rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5,
                       has_norm=True)
    return o.view(batch, length, hq * d)


def path_for(cfg) -> str:
    """'own' (decode kernels), 'verify' (q_len 8 kernels) or 'sgl' (SGLang's FA3 path)."""
    ps = cfg["page_size"]
    if _HAVE_SGL and (ps < 1 or (ps & (ps - 1)) != 0):
        # every kernel here maps positions to cache rows with page_shift = ceil(log2(page_size)): a page size that is
        # not a power of two would read wrong rows; SGLang's FA3 path handles any size
        return "sgl"
    if cfg["q_len"] == 1:
        return "own"
    if cfg["q_len"] == 8:
        return "verify"
    return "sgl" if _HAVE_SGL else "own"


# ======== keell0renz engine: every FULL layer at batch 1 / 16 / 32 and sliding decode at batch 32 ========
# Adapted from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0, (c) keell0renz), which contains
# vjeux/okc-2026 muse_attention_decode.py and Madhavan113/ParadigmKernelChallenge code (Apache-2.0): TMA bulk-reduction
# merge (cp.reduce.async.bulk) and 72-float workspace rows (c0f3460 dab77b3 012d92b); ZhimaoL/sglang okc/x-vfgpdl
# okc_patch/_cuda_src_wst.py, _cuda_src_vfg.py (Apache-2.0). Modified: extension name, Python names prefixed _kl_,
# its verify kernels and PyTorch fallback removed.
# One CTA per (request, KV-head pair, split) streams its range of the paged FP8 cache in 64-key tiles; QK on FP8
# tensor cores, PV on FP16 MMAs (q_len 8: FP8 wgmma, P in E4M3 as FA3); splits merged with fp32 atomics against a
# fixed reference (QK-norm bounds the logits), the last CTA normalizes and gates. Launch modes: per-request split-KV,
# a flat kernel over all requests' keys (full layers, batch > 1), and a cooperative finalize for resident grids.
_KL_CUDA_SRC = r"""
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
  int cs, ncl;          // cluster mode (not built here): 0, 1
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
// TMA bulk reduction: global[dst .. dst + bytes) += shared[src ..] (fp32 add), tracked by the thread's bulk async-group
    __device__ __forceinline__ void bulk_red_add_f32(float* dst, const void* src, int bytes) {
      asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
                   ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
    }
    __device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
    __device__ __forceinline__ void bulk_wait_all() {   // every bulk op of this thread complete (writes performed)
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    }
    __device__ __forceinline__ void fence_proxy_async_global() {   // async-proxy global writes ordered before generic ones
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    // 16 zero bytes into shared memory through the same cp.async path (no global read)
    __device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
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

template <bool PW>
struct WSR {   // workspace row layout: PW = padded rows (the q_len 1 per-request kernels that are not one-tile-per-split builds)
  static constexpr int STR = PW ? 72 : 64;   // row stride (floats); padded: the row sum in column 64 (else the separate ws_l vector)
};
constexpr int WSL = 64;                      // padded rows: the row sum's column
// the workspace row sum of row `row` (padded rows: column 64 of the row; else the separate ws_l vector)
#define WSL_AT(PW, row) ((PW) ? (p.ws_acc + (long long)(row) * 72 + WSL) : (p.ws_l + row))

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
  __nv_bfloat16 gst[L * 4 * 64];    // (cluster mode, not built here)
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

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L, bool PW>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
    }
    return;
  }
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh));
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh) = 0.f;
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
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh));
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh) = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
template <int L, bool PW, int NT>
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
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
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
  // the in-loop copies and the first-tile tests fold at compile time
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  constexpr bool PADWS = L == 1 && !FLAT && !ONE;   // padded workspace rows + bulk-reduction merge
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

        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }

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
    // copies (or out of the speculative retry loop to the kernel top)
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
  if (split == 0) {  // warm L2 with the gate rows for whichever CTA finishes last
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
    // pipeline's group count expects
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);

          // branch-free:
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
      // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (quad order 0,2,1,3)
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
    // (chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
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
    for (int nt = 0; nt < 4; ++nt) {   // (unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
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
      if constexpr (ONE) {   // (the only tile: o = 0 and l = 0, alpha would only multiply zeros)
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
  }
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
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (the exps segment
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
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (off1 == off0 ^ 32)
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

      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;

  }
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
  // BULKRED (q_len 1 per-request kernels, not the one-tile-per-split builds): the partial goes to shared memory (the V
      // stages; the K stages hold the exchange) in the workspace's own row layout ([16][72]: dims, the row sum in column 64,
      // pad) and one TMA bulk reduction adds it into the workspace below
      constexpr bool BULKRED = PADWS;
      constexpr int PSTR = WSR<PADWS>::STR;                        // smem partial row stride (floats)
      float* pbuf = reinterpret_cast<float*>(S.v);
      if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
    #pragma unroll
      for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * WSR<PADWS>::STR;
        if constexpr (BULKRED) {   // permuted dims (see below): float4 of n-tiles t4..t4+3 at dim 16*tig + 8*c + t4
    #pragma unroll
          for (int c = 0; c < 2; ++c)
    #pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(pbuf + hh * PSTR + 16 * tig + 8 * c + t4) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
          if (tig == 0) {   // the row sum in column 64, the pad zeroed (the bulk op adds whole rows)
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL) = make_float4(lsum * f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
          continue;
        } else if constexpr (L == 1) {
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
    if (tig == 0) red_f32(WSL_AT(PADWS, ((bp * p.nc + copy) * L + j) * 16 + hh), lsum * f);
      }
      }
      if constexpr (BULKRED) {
        fence_proxy_async();   // the partial's st.shared, visible to the async proxy
        csync<WS, NT>();
        if (tid == 0) {
          bulk_red_add_f32(p.ws_acc + ((ix_t)((bp * p.nc + copy) * L) * 16) * WSR<PADWS>::STR, pbuf,
                           L * 16 * WSR<PADWS>::STR * 4);
          bulk_commit();
          bulk_wait_all();
          fence_proxy_async_global();   // ... performed, and ordered (through the CTA barrier) before the ticket's release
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
    // they are first used: found them after the poll); volatile asm keeps program order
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
      sum_copies<L, PADWS>(p, bp, j, hh, part, act, y, lsum);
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
    fin_nc1<L, PADWS, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      // gate row in flight with the copies (one L2 round trip per row instead of two)
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L, PADWS>(p, bp, j, hh, part, true, y, lsum);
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
    sum_copies<L, false>(p, bp, j, hh, part, act, y, lsum);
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
    const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
    // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
    // of the ~20-instruction fdiv_i on the once-path
    chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;

    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)

    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (an empty split only on the real length)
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
void launch(const Params& p0, dim3 grid, cudaStream_t stream) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode ([1] plain split-KV, [3] cooperative finalize): kn general,
  // kn1 one tile per split, ksp / ksp1 the speculative-length builds of kn / kn1
  static const KernFn kn[4] = {0, attn_kernel<L, false, 1>, 0, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(kn1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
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
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[q.coop ? 3 : 1];
  if (!p.flat) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (the kernel verifies and falls back)
  if (!p.flat && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat) {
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
  kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// [rows, row_bytes] byte view of a cache, boxes of one 128-byte row (one KV pair), 128-byte swizzle

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2, int64_t coop) {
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
  p.dbg = nullptr;
  p.cs = 0; p.ncl = 1;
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
  p.coop = (int)coop;
  if (L == 1) launch<1>(p, grid, stream);
  else launch<8>(p, grid, stream);
}
"""


_KL_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2, int64_t coop);
"""


_KL_FULL = {(1, 1), (1, 8), (16, 1), (16, 8), (32, 1), (32, 8)}   # (batch, q_len) of full layers served here
_KL_SLIDE = {(32, 1)}                                             # ... and of sliding layers
_KL_WS_ROW = 72   # floats per workspace row (the q_len 1 per-request kernels pad their rows to 72; the others use 64)
_KL_WS = {}


def _kl_ext():
    return _load("kl", _KL_CPP_SRC, _KL_CUDA_SRC, ["run"])


def _kl_use(data):
    cfg = data["config"]
    if (cfg["batch"], cfg["q_len"]) not in (_KL_SLIDE if cfg["window"] else _KL_FULL):
        return False
    P, hkv = cfg["page_size"], cfg["num_kv_heads"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * hkv and hkv % 2 == 0 and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (hkv // 2) <= 4096 and data["qkv"].numel() < 1 << 31
            and data["page_table"].numel() < 1 << 31 and cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * 64 < 1 << 31)


def _kl_workspace(n_rows, device):
    """Persistent fp32 accumulators, zero between calls (the last CTA resets them)."""
    key = str(device)
    ws = _KL_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * _KL_WS_ROW:
        n = max(n_rows, 1 << 15)
        ws = _KL_WS[key] = (torch.zeros(n * _KL_WS_ROW, dtype=torch.float32, device=device),
                            torch.zeros(n, dtype=torch.float32, device=device),
                            torch.zeros(n, dtype=torch.int32, device=device))
    return ws


def _kl_plan(B, pairs, L, window, max_pages, P, nsm):
    """(n_splits, flat, nc, coop) for the shapes served here: n_splits CTAs per (request, KV pair) or, flat, per KV
    pair over all requests; nc workspace copies; coop = cooperative finalize (every CTA normalizes a slice)."""
    target = 2 * nsm
    if not window and B > 1:   # full layer, several requests: equal shares of all keys, one CTA pass per SM pair
        n = max(1, target // pairs)
        return n, 1, 1, int(L == 8 and n * pairs <= target)
    if not window and L == 1 and pairs == 1:   # measured on the judge's H200
        return 252, 0, 8, 1
    keys_max = min(window, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if window:   # batch 32 decode: plain split-KV
        return max(1, min(tiles, target // reqs)), 0, 1, 0
    if L == 8:   # one long request: split-KV slightly below the CTA target (headroom for the finalize tail)
        n = max(1, min(tiles, (target * 21 // 22) // reqs))
        return n, 0, max(1, min(n, 8)), int(n >= 64 and n * reqs <= target)
    n = max(1, min(tiles, target // reqs))
    return n, 0, max(1, min(n, 4)), 0


def _kl_kernel_fn(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    n_splits, flat, nc, coop = _kl_plan(B, pairs, L, window, page_table.shape[1], P, _num_sms(dev))
    ws_acc, ws_l, ws_cnt = _kl_workspace(B * pairs * nc * L * 16, dev)
    _kl_ext().run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], dev), out, ws_acc, ws_l, ws_cnt,
                  B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc,
                  cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, coop)
    return out


_PREBUILT = False


def _prebuild():
    """Build every extension at once, one thread each (nvcc runs in subprocesses, so the builds overlap). Failures
    are left to the call that needs the module."""
    global _PREBUILT
    _PREBUILT = True
    from concurrent.futures import ThreadPoolExecutor
    fns = [_ext, _b1_ext, _s6_ext, _w8_ext, _w_ext, _kl_ext]
    with ThreadPoolExecutor(len(fns)) as ex:
        for f in [ex.submit(fn) for fn in fns]:
            try:
                f.result()
            except Exception:
                pass


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if not _PREBUILT:
        _prebuild()
    if _kl_use(data):
        return _kl_kernel_fn(data)
    path = path_for(cfg)
    if path == "sgl":
        return _sgl_kernel_fn(data)
    B, L = cfg["batch"], cfg["q_len"]
    fn = attn_verify if path == "verify" else attn_decode
    out = fn(
        data["qkv"], data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], batch=B, q_len=L, num_q_heads=cfg["num_q_heads"],
        num_kv_heads=cfg["num_kv_heads"], page_size=cfg["page_size"], window=cfg["window"],
        rope_theta=cfg["rope_theta"], qk_scale_factor=cfg["qk_scale_factor"], sm_scale=cfg["sm_scale"])
    return out.view(B, L, cfg["num_q_heads"] * 64)

# rerun 4
