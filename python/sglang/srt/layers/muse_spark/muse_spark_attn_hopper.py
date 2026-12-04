"""Fused gated attention for Muse Spark decode and speculative verify on Hopper (FA3 backend, FP8 KV cache).

Stock SGLang runs, per attention layer and step: FusedQKNorm (Triton: per-head RMSNorm of q/k, interleaved RoPE on
RoPE layers) -> k/v cast to FP8 + store_cache -> q cast to FP8 (prepare_paged_mha_query) -> FA3
flash_attn_with_kvcache (+ its split-KV combine) -> rms_norm_gate. This module replaces that chain, between the QKV
and output projections, with three kernels of one CUDA extension:

  prep    one CTA per new token: RMSNorm (+ RoPE from the layer's own cos/sin cache) of the 16 query heads and 2 key
          heads, rounded to BF16 exactly where the stock kernels round, then cast to FP8 E4M3: queries into a
          scratch buffer, keys / values into the KV pool rows at the step's cache locations (the same bytes stock
          stores, up to rounding ties).
  attn    split-KV flash attention over the paged FP8 cache (page size 1) with FP8 E4M3 Q x K tensor-core products
          (stock FA3 also rounds q to FP8 for an FP8 cache) and an exact F16 P x V product (FA3 uses FP8 P), online
          softmax in FP32. Decode (q_len 1): 4-warp mma.sync kernel, both KV heads per CTA (full 128-byte rows).
          Verify (q_len 8): one-warpgroup wgmma kernel, one KV head per CTA. Every key is attended: the whole
          context on full layers, the whole (window) on sliding layers, causal inside the verify block.
  merge   one warp (one block when there are many splits) per output row: exact log-sum-exp merge of the
          splits, BF16 rounding (as FA3's output), then RMSNorm * sigmoid(gate) -> BF16 [tokens, 1024] for o_proj.

The split count is fixed per (batch, q_len) on the host (CUDA-graph safe); each request's chunk length is derived
on the device from its own cache_seqlens, and CTAs past the request's last chunk exit at once, so a graph captured
at the 128K-page-table width costs nothing extra for short contexts. Nothing reads a host value of a device tensor.

Supported: Hopper (sm_90), TP8 shapes (16 q heads, 2 kv heads, head_dim 64), FlashAttentionBackend (FA3) with an
unscaled FP8 E4M3 KV cache, page size 1, normal decode or uniform target_verify with 8 draft tokens (topk 1), full
and sliding-window layers (separate SWA pool supported). Anything else returns None and the caller runs the stock
path. SGLANG_MUSE_SPARK_HOPPER_ATTN=0 disables it.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("SGLANG_MUSE_SPARK_HOPPER_ATTN", "1") not in ("0", "false", "False", "")

_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
constexpr int HQ = 16, HKV = 2, HD = 64;
constexpr int ROWB = HKV * HD;    // bytes per FP8 cache row (both kv heads)
constexpr int BN = 64;            // keys per tile
constexpr int WIDE_MERGE_SPLITS = 16;   // block-per-row merge from this many splits
constexpr float RESCALE_SLACK = 8.f;   // lazy rescale: keep the running max until a row grows past it by 2^8

// ---------------------------------------------------------------------------------------------------------------
// split plan, identical in the attention and merge kernels: keys [kstart, seq + L) of request b, in nact chunks
DEV void plan(int cs, int L, int win, int nsplit, int minchunk, int& seq, int& kstart, int& chunk, int& nact) {
  seq = max(cs - L, 0);                       // cached tokens before the block (cache_seqlens includes it)
  kstart = win > 0 ? max(0, seq + 1 - win) : 0;
  const int span = seq + L - kstart;
  int c = (span + nsplit - 1) / nsplit;
  c = (c + BN - 1) / BN * BN;
  chunk = max(c, minchunk);
  nact = (span + chunk - 1) / chunk;
}

DEV float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// ---------------------------------------------------------------------------------------------------------------
// prep: one CTA (8 warps) per new token; warp w handles heads w, w + 8, w + 16 of [16 q | 2 k | 2 v]; lane l holds
// dims (2l, 2l + 1), which is exactly an interleaved RoPE pair.
template <bool ROPE>
__global__ void __launch_bounds__(256) prep_kernel(const __nv_bfloat16* __restrict__ qkv, int sq,
                                                   const int64_t* __restrict__ pos, const float* __restrict__ cs,
                                                   const int64_t* __restrict__ loc, uint8_t* __restrict__ kc,
                                                   uint8_t* __restrict__ vc, uint8_t* __restrict__ qb, float eps) {
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const __nv_bfloat16* row = qkv + (long)t * sq;
  float c = 1.f, s = 0.f;
  if (ROPE) {
    const long p = pos[t];
    c = cs[p * HD + lane];
    s = cs[p * HD + HD / 2 + lane];
  }
  const long dst = loc[t] * ROWB;
  for (int h = warp; h < HQ + 2 * HKV; h += 8) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + h * HD + 2 * lane));
    float y0 = f.x, y1 = f.y;
    if (h < HQ + HKV) {                       // q / k: RMSNorm (+ RoPE), BF16 as the stock Triton kernel stores it
      float ss = f.x * f.x + f.y * f.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float r = rsqrtf(ss / (float)HD + eps);
      y0 = f.x * r;
      y1 = f.y * r;
      if (ROPE) {
        const float a0 = bf16r(y0), a1 = bf16r(y1);
        y0 = a0 * c - a1 * s;
        y1 = a0 * s + a1 * c;
      }
      y0 = bf16r(y0);
      y1 = bf16r(y1);
    }
    const __nv_fp8x2_storage_t v8 = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
    uint8_t* d;
    if (h < HQ) d = qb + (long)t * (HQ * HD) + h * HD;
    else if (h < HQ + HKV) d = kc + dst + (h - HQ) * HD;
    else d = vc + dst + (h - HQ - HKV) * HD;
    *reinterpret_cast<__nv_fp8x2_storage_t*>(d + 2 * lane) = v8;
  }
}

// ---------------------------------------------------------------------------------------------------------------
DEV void cp16(uint32_t dst, const void* src, bool valid) {   // zero-fills when !valid
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV void mma_fp8(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma_f16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV uint32_t pack_h2(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
DEV uint32_t e4m3x2_to_h2(uint16_t v) { uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v)); return r; }   // exact
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV uint32_t ex2h2(float a, float b) { uint32_t x = pack_h2(a, b), y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }

// ---------------------------------------------------------------------------------------------------------------
// attn_mma: split-KV partials for one (split, request), mma.sync. 4 warps: warp w -> kv head h = w & 1, part
// p = w >> 1: for L = 8, p picks rows [32p, 32p+32) of the head's 64 (l * 8 + g) rows; for L = 1, p picks the key
// half of each tile. Partial rows r = h * 8L + l * 8 + g: acc [16L][64] fp32 (unnormalized), m (log2 units), l.
template <int L, int ST, int MINB>
__global__ void __launch_bounds__(128, MINB)
attn_mma(const uint8_t* __restrict__ Qb, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
         const int* __restrict__ pt, int pts, int win, const int* __restrict__ cseq, float sc, int nsplit,
         int minchunk, float* __restrict__ po, float* __restrict__ pml) {
  constexpr int MT = L == 8 ? 2 : 1;          // m16 tiles per warp
  constexpr int M = 16 * L;                   // partial rows (both heads)
  extern __shared__ __align__(128) uint8_t sm[];
  const int sp = blockIdx.x, b = blockIdx.y;
  int seq, kstart, chunk, nact;
  plan(cseq[b], L, win, nsplit, minchunk, seq, kstart, chunk, nact);
  if (sp >= nact) return;
  uint8_t* Ks = sm;
  uint8_t* Vs = sm + ST * BN * ROWB;
  uint8_t* Vh = sm + 2 * ST * BN * ROWB;      // [64 keys][16 chunks of 8 f16], chunk ^ (key & 7)
  const uint32_t sKs = (uint32_t)__cvta_generic_to_shared(Ks);
  const uint32_t sVh = (uint32_t)__cvta_generic_to_shared(Vh);
  const uint32_t sVs = (uint32_t)__cvta_generic_to_shared(Vs);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int h = warp & 1, p = warp >> 1;
  const int nkeys = seq + L;
  const int lo = kstart + sp * chunk, hi = min(lo + chunk, nkeys);
  const int ntiles = (hi - lo + BN - 1) / BN;
  const int* ptb = pt + (long)b * pts;

  const int lr = tid >> 3, lc = tid & 7;      // loader: rows lr + 16 j, 16-B chunk lc
  auto load_idx = [&](int tt, int idx[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int pos = lo + tt * BN + lr + 16 * j;
      idx[j] = (tt < ntiles && pos < hi) ? __ldg(ptb + pos) : -1;
    }
  };
  auto issue = [&](int tt, const int idx[4]) {
    const int slot = tt % ST;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = lr + 16 * j;
      const bool v = idx[j] >= 0;
      const long src = (long)(v ? idx[j] : 0) * ROWB + lc * 16;
      cp16(sKs + slot * BN * ROWB + r * ROWB + ((lc ^ (r & 7)) << 4), kc + src, v);
      cp16(sVs + slot * BN * ROWB + r * ROWB + (lc << 4), vc + src, v);
    }
  };

  uint32_t qa[MT][2][4];                      // FP8 queries: A fragments per m-tile and 32-dim k-step
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int R = (L == 8 ? p * 32 + mt * 16 : 0) + g + 8 * hf;
      const bool rv = R < 8 * L;
      const uint8_t* qrow = Qb + ((long)(b * L + (R >> 3)) * HQ + h * 8 + (R & 7)) * HD;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        qa[mt][s][hf] = rv ? __ldg(reinterpret_cast<const uint32_t*>(qrow + 32 * s + 4 * t)) : 0u;
        qa[mt][s][2 + hf] = rv ? __ldg(reinterpret_cast<const uint32_t*>(qrow + 32 * s + 16 + 4 * t)) : 0u;
      }
    }

  float acc[MT][8][4], accl[MT][4], mrow[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][n][e] = 0.f;
    mrow[mt][0] = mrow[mt][1] = -INFINITY;
#pragma unroll
    for (int e = 0; e < 4; ++e) accl[mt][e] = 0.f;
  }
  {
    int idx[4];
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_idx(s, idx); issue(s, idx); cp_commit(); }
  }
  int idxn[4];
  load_idx(ST - 1, idxn);

  for (int tt = 0; tt < ntiles; ++tt) {
    cp_wait<ST - 2>();
    __syncthreads();
    issue(tt + ST - 1, idxn);
    cp_commit();
    load_idx(tt + ST, idxn);
    const int slot = tt % ST;
#pragma unroll
    for (int j = 0; j < 4; ++j) {               // V tile (fp8) -> Vh (f16), swizzled for ldmatrix.trans
      const int qd = tid + 128 * j;
      const int k = qd >> 3, c = qd & 7;
      const uint4 v = *reinterpret_cast<const uint4*>(Vs + slot * BN * ROWB + k * ROWB + c * 16);
      uint4 lo4, hi4;
      lo4.x = e4m3x2_to_h2((uint16_t)(v.x & 0xffff)); lo4.y = e4m3x2_to_h2((uint16_t)(v.x >> 16));
      lo4.z = e4m3x2_to_h2((uint16_t)(v.y & 0xffff)); lo4.w = e4m3x2_to_h2((uint16_t)(v.y >> 16));
      hi4.x = e4m3x2_to_h2((uint16_t)(v.z & 0xffff)); hi4.y = e4m3x2_to_h2((uint16_t)(v.z >> 16));
      hi4.z = e4m3x2_to_h2((uint16_t)(v.w & 0xffff)); hi4.w = e4m3x2_to_h2((uint16_t)(v.w >> 16));
      *reinterpret_cast<uint4*>(Vh + k * 256 + (((2 * c) ^ (k & 7)) << 4)) = lo4;
      *reinterpret_cast<uint4*>(Vh + k * 256 + (((2 * c + 1) ^ (k & 7)) << 4)) = hi4;
    }
    __syncthreads();
    const int base = lo + tt * BN;
    const bool need_mask = base + BN > seq || base + BN > hi || (win > 0 && base < seq + L + 1 - win);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      if (L == 1 && kh != p) continue;
      float s[MT][4][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) s[mt][j][e] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int k = kh * 32 + j * 8 + g;
          const uint32_t ka = sKs + slot * BN * ROWB + k * ROWB;
          const uint32_t b0 = lds32(ka + (((h * 4 + 2 * ks) ^ (k & 7)) << 4) + 4 * t);
          const uint32_t b1 = lds32(ka + (((h * 4 + 2 * ks + 1) ^ (k & 7)) << 4) + 4 * t);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma_fp8(s[mt][j], qa[mt][ks], b0, b1);
        }
      float mx[MT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mx[mt][0] = mx[mt][1] = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float x = s[mt][j][e] * sc;
            if (need_mask) {
              const int pos = base + kh * 32 + j * 8 + 2 * t + (e & 1);
              const int R = (L == 8 ? p * 32 + mt * 16 : 0) + g + 8 * (e >> 1);
              const bool vis = pos < hi && pos <= seq + (R >> 3) && (win <= 0 || pos > seq + (R >> 3) - win);
              x = vis ? x : -INFINITY;
            }
            s[mt][j][e] = x;
            mx[mt][e >> 1] = fmaxf(mx[mt][e >> 1], x);
          }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          mx[mt][hf] = fmaxf(mx[mt][hf], __shfl_xor_sync(0xffffffffu, mx[mt][hf], 1));
          mx[mt][hf] = fmaxf(mx[mt][hf], __shfl_xor_sync(0xffffffffu, mx[mt][hf], 2));
        }
      }
      bool need = false;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) need |= mx[mt][hf] > mrow[mt][hf] + RESCALE_SLACK;
      if (__any_sync(0xffffffffu, need)) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const float mn = mx[mt][hf] > mrow[mt][hf] + RESCALE_SLACK ? mx[mt][hf] : mrow[mt][hf];
            const float al = mn == mrow[mt][hf] ? 1.f : ex2(mrow[mt][hf] - mn);   // -inf -> 0
            mrow[mt][hf] = mn;
#pragma unroll
            for (int n = 0; n < 8; ++n) { acc[mt][n][2 * hf] *= al; acc[mt][n][2 * hf + 1] *= al; }
            accl[mt][2 * hf] *= al; accl[mt][2 * hf + 1] *= al;
          }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {          // O += P V, P = 2^(x - m) in f16, row sums on the tensor core
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const float m0 = mrow[mt][0] == -INFINITY ? 0.f : mrow[mt][0];
          const float m1 = mrow[mt][1] == -INFINITY ? 0.f : mrow[mt][1];
          pa[mt][0] = ex2h2(s[mt][2 * kk][0] - m0, s[mt][2 * kk][1] - m0);
          pa[mt][1] = ex2h2(s[mt][2 * kk][2] - m1, s[mt][2 * kk][3] - m1);
          pa[mt][2] = ex2h2(s[mt][2 * kk + 1][0] - m0, s[mt][2 * kk + 1][1] - m0);
          pa[mt][3] = ex2h2(s[mt][2 * kk + 1][2] - m1, s[mt][2 * kk + 1][3] - m1);
          mma_f16(accl[mt], pa[mt], 0x3C003C00u, 0x3C003C00u);
        }
        const int krow = kh * 32 + kk * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
        for (int nd = 0; nd < 4; ++nd) {
          const int ci = h * 8 + nd * 2 + (lane >> 4);
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(sVh + krow * 256 + ((ci ^ (krow & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma_f16(acc[mt][2 * nd], pa[mt], r0, r1);
            mma_f16(acc[mt][2 * nd + 1], pa[mt], r2, r3);
          }
        }
      }
    }
  }
  cp_wait<0>();
  float lrow[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { lrow[mt][0] = accl[mt][0]; lrow[mt][1] = accl[mt][2]; }
  const long pidx = (long)b * nsplit + sp;
  float* pob = po + pidx * (M * 64);
  float* pmb = pml + pidx * (2 * M);
  if (L == 1) {   // merge the two key halves (p = 0, 1) of each head through smem; rows 0..7 are real
    __syncthreads();
    float* scr = reinterpret_cast<float*>(sm) + h * (8 * 64 + 16);
    if (p == 1) {
#pragma unroll
      for (int n = 0; n < 8; ++n) { scr[g * 64 + n * 8 + 2 * t] = acc[0][n][0]; scr[g * 64 + n * 8 + 2 * t + 1] = acc[0][n][1]; }
      if (t == 0) { scr[512 + g] = mrow[0][0]; scr[520 + g] = lrow[0][0]; }
    }
    __syncthreads();
    if (p == 0) {
      const float m1 = scr[512 + g], l1 = scr[520 + g];
      const float mn = fmaxf(mrow[0][0], m1);
      const float mu = mn == -INFINITY ? 0.f : mn;
      const float a0 = ex2(mrow[0][0] - mu), a1 = ex2(m1 - mu);
      const int r = h * 8 + g;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const float2 o = make_float2(acc[0][n][0] * a0 + scr[g * 64 + n * 8 + 2 * t] * a1,
                                     acc[0][n][1] * a0 + scr[g * 64 + n * 8 + 2 * t + 1] * a1);
        *reinterpret_cast<float2*>(pob + r * 64 + n * 8 + 2 * t) = o;
      }
      if (t == 0) { pmb[r] = mn; pmb[M + r] = lrow[0][0] * a0 + l1 * a1; }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int r = h * 8 * L + p * 32 + mt * 16 + g + 8 * hf;
#pragma unroll
        for (int n = 0; n < 8; ++n)
          *reinterpret_cast<float2*>(pob + r * 64 + n * 8 + 2 * t) = make_float2(acc[mt][n][2 * hf], acc[mt][n][2 * hf + 1]);
        if (t == 0) { pmb[r] = mrow[mt][hf]; pmb[M + r] = lrow[mt][hf]; }
      }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// attn_wg: verify (q_len 8) split-KV partials on Hopper warpgroup MMAs, one kv head per CTA (blockIdx.z), one
// warpgroup; its 64 rows R = l * 8 + g. K tile [64 keys][64 B] (64 B swizzle) gathered by cp.async from the head's
// half of each cache row; V converted to f16 [key][64 dims] (128 B swizzle) as the MN-major B of P x V.
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV uint64_t sdesc(uint32_t saddr, uint32_t sbo, uint32_t mode) {   // swizzled layouts: mode 1 = 128 B, 2 = 64 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)((sbo & 0x3FFFF) >> 4) << 32) | ((uint64_t)mode << 62);
}
DEV void wg_s(float d[32], uint64_t da, uint64_t db, int scale_d) {   // D (+)= A[64x32 e4m3] * B[64x32 e4m3]^T
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db), "r"(scale_d));
}
DEV void wg_pv(float d[32], const uint32_t a[4], uint64_t db) {   // D += A[64x16 f16, registers] * B[16x64 f16, MN-major smem]
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

template <int ST, int MINB>
__global__ void __launch_bounds__(128, MINB)
attn_wg(const uint8_t* __restrict__ Qb, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
        const int* __restrict__ pt, int pts, int win, const int* __restrict__ cseq, float sc, int nsplit,
        int minchunk, float* __restrict__ po, float* __restrict__ pml) {
  constexpr int L = 8, M = 128, KST = 4096;
  extern __shared__ __align__(1024) uint8_t sm[];
  const int sp = blockIdx.x, b = blockIdx.y, h = blockIdx.z;
  int seq, kstart, chunk, nact;
  plan(cseq[b], L, win, nsplit, minchunk, seq, kstart, chunk, nact);
  if (sp >= nact) return;
  uint8_t* Ks = sm;                              // ST x 4 KB [64 keys][64 B] 64 B swizzle
  uint8_t* Vs = sm + ST * KST;                   // ST x 4 KB raw [key][64 B], chunk ^ ((key >> 1) & 3)
  uint8_t* VT = sm + 2 * ST * KST;               // 8 KB f16 [key][64 dims] 128 B swizzle
  uint8_t* Qs = VT + 8192;                       // 4 KB
  const uint32_t sKs = (uint32_t)__cvta_generic_to_shared(Ks), sVT = (uint32_t)__cvta_generic_to_shared(VT);
  const uint32_t sQs = (uint32_t)__cvta_generic_to_shared(Qs);
  const int tid = threadIdx.x, lane = tid & 31, wq = tid >> 5, g = lane >> 2, t = lane & 3;
  const int nkeys = seq + L;
  const int lo = kstart + sp * chunk, hi = min(lo + chunk, nkeys);
  const int ntiles = (hi - lo + BN - 1) / BN;
  const int* ptb = pt + (long)b * pts;
  const int lr = tid >> 2, lc = tid & 3;         // rows lr + 32 j (j < 2), 16-B chunk lc of this head's 64 B
  auto load_idx = [&](int tt, int idx[2]) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int pos = lo + tt * BN + lr + 32 * j;
      idx[j] = (tt < ntiles && pos < hi) ? __ldg(ptb + pos) : -1;
    }
  };
  auto issue = [&](int tt, const int idx[2]) {
    const int slot = tt % ST;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = lr + 32 * j;
      const bool v = idx[j] >= 0;
      const long src = (long)(v ? idx[j] : 0) * ROWB + h * 64 + lc * 16;
      cp16(sKs + slot * KST + r * 64 + ((lc ^ ((r >> 1) & 3)) << 4), kc + src, v);
      cp16((uint32_t)__cvta_generic_to_shared(Vs) + slot * KST + r * 64 + ((lc ^ ((r >> 1) & 3)) << 4), vc + src, v);
    }
  };
  {
    int idx[2];
#pragma unroll
    for (int s2 = 0; s2 < ST - 1; ++s2) { load_idx(s2, idx); issue(s2, idx); cp_commit(); }
  }
  int idxn[2];
  load_idx(ST - 1, idxn);
  for (int i = tid; i < 64 * 4; i += 128) {
    const int R = i >> 2, kb = i & 3;
    const uint4 v = *reinterpret_cast<const uint4*>(Qb + ((long)(b * L + (R >> 3)) * HQ + h * 8 + (R & 7)) * HD + kb * 16);
    *reinterpret_cast<uint4*>(Qs + R * 64 + ((kb ^ ((R >> 1) & 3)) << 4)) = v;
  }
  fence_async();
  __syncthreads();
  float o[32], sv[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.f, 0.f};
  const int R0 = 16 * wq + g;
  for (int tt = 0; tt < ntiles; ++tt) {
    cp_wait<ST - 2>();
    __syncthreads();
    issue(tt + ST - 1, idxn);
    cp_commit();
    load_idx(tt + ST, idxn);
    const int slot = tt % ST;
#pragma unroll
    for (int j = 0; j < 2; ++j) {                // 64 keys x 4 chunks of 16 fp8 -> f16
      const int item = tid + 128 * j;
      const int k = item & 63, c = item >> 6, nb0 = c * 2;
      const uint4 v = *reinterpret_cast<const uint4*>(Vs + slot * KST + k * 64 + ((c ^ ((k >> 1) & 3)) << 4));
      uint4 a4, b4;
      a4.x = e4m3x2_to_h2((uint16_t)(v.x & 0xffff)); a4.y = e4m3x2_to_h2((uint16_t)(v.x >> 16));
      a4.z = e4m3x2_to_h2((uint16_t)(v.y & 0xffff)); a4.w = e4m3x2_to_h2((uint16_t)(v.y >> 16));
      b4.x = e4m3x2_to_h2((uint16_t)(v.z & 0xffff)); b4.y = e4m3x2_to_h2((uint16_t)(v.z >> 16));
      b4.z = e4m3x2_to_h2((uint16_t)(v.w & 0xffff)); b4.w = e4m3x2_to_h2((uint16_t)(v.w >> 16));
      *reinterpret_cast<uint4*>(VT + k * 128 + ((nb0 ^ (k & 7)) << 4)) = a4;
      *reinterpret_cast<uint4*>(VT + k * 128 + (((nb0 + 1) ^ (k & 7)) << 4)) = b4;
    }
    fence_async();
    __syncthreads();
    const uint32_t kbase = sKs + slot * KST;
    wg_fence();
    wg_s(sv, sdesc(sQs, 512, 2), sdesc(kbase, 512, 2), 0);
    wg_s(sv, sdesc(sQs + 32, 512, 2), sdesc(kbase + 32, 512, 2), 1);
    wg_commit();
    wg_wait0();
    const int base = lo + tt * BN;
    const bool need_mask = base + BN > hi || base + BN > seq || (win > 0 && base < seq + L + 1 - win);
    if (need_mask) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int pos = base + 8 * j + 2 * t + (e & 1);
          const int l = 2 * wq + (e >> 1);
          if (!(pos < hi && pos <= seq + l && (win <= 0 || pos > seq + l - win))) sv[4 * j + e] = -INFINITY;
        }
    }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mx[0] = fmaxf(mx[0], fmaxf(sv[4 * j], sv[4 * j + 1]));
      mx[1] = fmaxf(mx[1], fmaxf(sv[4 * j + 2], sv[4 * j + 3]));
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      mx[hf] = fmaxf(mx[hf], __shfl_xor_sync(0xffffffffu, mx[hf], 1));
      mx[hf] = fmaxf(mx[hf], __shfl_xor_sync(0xffffffffu, mx[hf], 2));
      mx[hf] *= sc;
    }
    const bool need = mx[0] > mrow[0] + RESCALE_SLACK || mx[1] > mrow[1] + RESCALE_SLACK;
    if (__any_sync(0xffffffffu, need)) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float mn = mx[hf] > mrow[hf] + RESCALE_SLACK ? mx[hf] : mrow[hf];
        const float al = mn == mrow[hf] ? 1.f : ex2(mrow[hf] - mn);
        mrow[hf] = mn;
        lsum[hf] *= al;
#pragma unroll
        for (int j = 0; j < 8; ++j) { o[4 * j + 2 * hf] *= al; o[4 * j + 2 * hf + 1] *= al; }
      }
    }
    const float m0 = mrow[0] == -INFINITY ? 0.f : mrow[0], m1 = mrow[1] == -INFINITY ? 0.f : mrow[1];
    uint32_t pa[4][4];
    __half2 ls0 = __float2half2_rn(0.f), ls1 = ls0;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      pa[kk][0] = ex2h2(fmaf(sv[8 * kk + 0], sc, -m0), fmaf(sv[8 * kk + 1], sc, -m0));
      pa[kk][1] = ex2h2(fmaf(sv[8 * kk + 2], sc, -m1), fmaf(sv[8 * kk + 3], sc, -m1));
      pa[kk][2] = ex2h2(fmaf(sv[8 * kk + 4], sc, -m0), fmaf(sv[8 * kk + 5], sc, -m0));
      pa[kk][3] = ex2h2(fmaf(sv[8 * kk + 6], sc, -m1), fmaf(sv[8 * kk + 7], sc, -m1));
      ls0 = __hadd2(ls0, __hadd2(*reinterpret_cast<const __half2*>(&pa[kk][0]), *reinterpret_cast<const __half2*>(&pa[kk][2])));
      ls1 = __hadd2(ls1, __hadd2(*reinterpret_cast<const __half2*>(&pa[kk][1]), *reinterpret_cast<const __half2*>(&pa[kk][3])));
    }
    { const float2 f0 = __half22float2(ls0), f1 = __half22float2(ls1); lsum[0] += f0.x + f0.y; lsum[1] += f1.x + f1.y; }
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wg_pv(o, pa[kk], sdesc(sVT + kk * 2048, 1024, 1));
    wg_commit();
    wg_wait0();
  }
  cp_wait<0>();
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    lsum[hf] += __shfl_xor_sync(0xffffffffu, lsum[hf], 1);
    lsum[hf] += __shfl_xor_sync(0xffffffffu, lsum[hf], 2);
  }
  const long pidx = (long)b * nsplit + sp;
  float* pob = po + pidx * (M * 64);
  float* pmb = pml + pidx * (2 * M);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int r = h * 64 + R0 + 8 * hf;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      *reinterpret_cast<float2*>(pob + r * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2 * hf], o[4 * j + 2 * hf + 1]);
    if (t == 0) { pmb[r] = mrow[hf]; pmb[M + r] = lsum[hf]; }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// merge: one warp per (request, partial row r = h * 8L + l * 8 + g); exact LSE merge of the request's active splits,
// BF16 rounding (FA3's output dtype), then RMSNorm * sigmoid(gate) -> out [tokens, 16 * 64].
template <int L>
__global__ void __launch_bounds__(256) merge_kernel(const __nv_bfloat16* __restrict__ qkv, int sq,
                                                    const float* __restrict__ po, const float* __restrict__ pml,
                                                    const int* __restrict__ cseq, int win, int nsplit, int minchunk,
                                                    float eps, int nrows, __nv_bfloat16* __restrict__ out) {
  constexpr int M = 16 * L;
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (gw >= nrows) return;
  const int b = gw / M, r = gw % M;
  int seq, kstart, chunk, nact;
  plan(cseq[b], L, win, nsplit, minchunk, seq, kstart, chunk, nact);
  const float* pm = pml + (long)b * nsplit * (2 * M);
  float gm = -INFINITY;
  for (int s = lane; s < nact; s += 32) gm = fmaxf(gm, pm[s * 2 * M + r]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
  if (gm == -INFINITY) gm = 0.f;
  const float* pb = po + (long)b * nsplit * (M * 64) + r * 64 + 2 * lane;
  float den = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll 4
  for (int s = 0; s < nact; ++s) {
    const float w = exp2f(pm[s * 2 * M + r] - gm);
    const float2 v = *reinterpret_cast<const float2*>(pb + (long)s * (M * 64));
    den = fmaf(w, pm[s * 2 * M + M + r], den);
    a0 = fmaf(w, v.x, a0);
    a1 = fmaf(w, v.y, a1);
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
  const float o0 = bf16r(a0 * inv), o1 = bf16r(a1 * inv);
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rs = rsqrtf(ss / (float)HD + eps);
  const int hk = r / (8 * L), rr = r % (8 * L), l = rr >> 3, head = hk * 8 + (rr & 7);
  const long tok = (long)b * L + l;
  const float2 gt = __bfloat1622float2(
      *reinterpret_cast<const __nv_bfloat162*>(qkv + tok * sq + (HQ + 2 * HKV) * HD + head * HD + 2 * lane));
  const float y0 = o0 * rs / (1.f + __expf(-gt.x)), y1 = o1 * rs / (1.f + __expf(-gt.y));
  *reinterpret_cast<__nv_bfloat162*>(out + tok * (HQ * HD) + head * HD + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

// merge_wide: the same merge with one 256-thread block per row, for many splits (small batches on full layers):
// thread (split lane s0 = tid >> 3, 8-dim chunk c = tid & 7) walks splits s0, s0 + 32, ...; block reduction.
template <int L>
__global__ void __launch_bounds__(256) merge_wide(const __nv_bfloat16* __restrict__ qkv, int sq,
                                                  const float* __restrict__ po, const float* __restrict__ pml,
                                                  const int* __restrict__ cseq, int win, int nsplit, int minchunk,
                                                  float eps, __nv_bfloat16* __restrict__ out) {
  constexpr int M = 16 * L;
  __shared__ float red[8][64], sden[8], smax[8];
  const int b = blockIdx.x / M, r = blockIdx.x % M, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int seq, kstart, chunk, nact;
  plan(cseq[b], L, win, nsplit, minchunk, seq, kstart, chunk, nact);
  const float* pm = pml + (long)b * nsplit * (2 * M);
  float gm = -INFINITY;
  for (int s = tid; s < nact; s += 256) gm = fmaxf(gm, pm[s * 2 * M + r]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
  if (lane == 0) smax[warp] = gm;
  __syncthreads();
  gm = smax[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) gm = fmaxf(gm, smax[w]);
  if (gm == -INFINITY) gm = 0.f;
  const int c = tid & 7;
  const float* pb = po + (long)b * nsplit * (M * 64) + r * 64 + c * 8;
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, den = 0.f;
#pragma unroll 2
  for (int s = tid >> 3; s < nact; s += 32) {
    const float w = exp2f(pm[s * 2 * M + r] - gm);
    if (c == 0) den = fmaf(w, pm[s * 2 * M + M + r], den);
    const float4 x = *reinterpret_cast<const float4*>(pb + (long)s * (M * 64));
    const float4 y = *reinterpret_cast<const float4*>(pb + (long)s * (M * 64) + 4);
    a[0] = fmaf(w, x.x, a[0]); a[1] = fmaf(w, x.y, a[1]); a[2] = fmaf(w, x.z, a[2]); a[3] = fmaf(w, x.w, a[3]);
    a[4] = fmaf(w, y.x, a[4]); a[5] = fmaf(w, y.y, a[5]); a[6] = fmaf(w, y.z, a[6]); a[7] = fmaf(w, y.w, a[7]);
  }
#pragma unroll
  for (int o = 8; o < 32; o <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] += __shfl_xor_sync(0xffffffffu, a[i], o);
    den += __shfl_xor_sync(0xffffffffu, den, o);
  }
  if (lane < 8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp][lane * 8 + i] = a[i];
    if (lane == 0) sden[warp] = den;
  }
  __syncthreads();
  if (warp != 0) return;
  float a0 = 0.f, a1 = 0.f, dd = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) { a0 += red[w][2 * lane]; a1 += red[w][2 * lane + 1]; dd += sden[w]; }
  const float inv = dd > 0.f ? 1.f / dd : 0.f;
  const float o0 = bf16r(a0 * inv), o1 = bf16r(a1 * inv);
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rs = rsqrtf(ss / (float)HD + eps);
  const int hk = r / (8 * L), rr = r % (8 * L), l = rr >> 3, head = hk * 8 + (rr & 7);
  const long tok = (long)b * L + l;
  const float2 gt = __bfloat1622float2(
      *reinterpret_cast<const __nv_bfloat162*>(qkv + tok * sq + (HQ + 2 * HKV) * HD + head * HD + 2 * lane));
  const float y0 = o0 * rs / (1.f + __expf(-gt.x)), y1 = o1 * rs / (1.f + __expf(-gt.y));
  *reinterpret_cast<__nv_bfloat162*>(out + tok * (HQ * HD) + head * HD + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

// ---------------------------------------------------------------------------------------------------------------
template <typename K>
static void smem_attr(K kern, int bytes) {
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess,
              "muse hopper attn: smem attribute");
}

// One fused gated-attention call: prep -> split-KV attention -> merge + norm-gate. kind: 0 = auto (q_len 1 ->
// mma kernel, q_len 8 -> wgmma kernel), 1 = mma kernel for q_len 8 too.
torch::Tensor muse_hopper_attn(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor loc,
                               torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor cseq, int64_t L,
                               int64_t win, double sc_log2, double eps, int64_t nsplit, int64_t minchunk,
                               int64_t kind) {
  const int T = (int)qkv.size(0), B = (int)cseq.size(0), sq = (int)qkv.stride(0);
  TORCH_CHECK((L == 1 || L == 8) && T == B * L, "muse hopper attn: shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  auto qb = torch::empty({T, HQ * HD}, qkv.options().dtype(torch::kUInt8));
  uint8_t* kcp = reinterpret_cast<uint8_t*>(kc.data_ptr());
  uint8_t* vcp = reinterpret_cast<uint8_t*>(vc.data_ptr());
  const auto* qkvp = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  if (cos_sin.numel() > 0)
    prep_kernel<true><<<T, 256, 0, stream>>>(qkvp, sq, positions.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
                                             loc.data_ptr<int64_t>(), kcp, vcp, qb.data_ptr<uint8_t>(), (float)eps);
  else
    prep_kernel<false><<<T, 256, 0, stream>>>(qkvp, sq, nullptr, nullptr, loc.data_ptr<int64_t>(), kcp, vcp,
                                              qb.data_ptr<uint8_t>(), (float)eps);
  const int M = 16 * (int)L;
  auto f32 = qkv.options().dtype(torch::kFloat32);
  auto po = torch::empty({(long)B * nsplit * M * 64}, f32);
  auto pml = torch::empty({(long)B * nsplit * 2 * M}, f32);
  const int pts = (int)pt.stride(0);
  if (L == 1) {
    constexpr int ST = 3, SMEM = 2 * ST * BN * ROWB + BN * 256;
    static bool init = false;
    if (!init) { smem_attr(attn_mma<1, ST, 3>, SMEM); init = true; }
    attn_mma<1, ST, 3><<<dim3((unsigned)nsplit, (unsigned)B), 128, SMEM, stream>>>(
        qb.data_ptr<uint8_t>(), kcp, vcp, pt.data_ptr<int>(), pts, (int)win, cseq.data_ptr<int>(), (float)sc_log2,
        (int)nsplit, (int)minchunk, po.data_ptr<float>(), pml.data_ptr<float>());
  } else if (kind == 1) {
    constexpr int ST = 3, SMEM = 2 * ST * BN * ROWB + BN * 256;
    static bool init = false;
    if (!init) { smem_attr(attn_mma<8, ST, 2>, SMEM); init = true; }
    attn_mma<8, ST, 2><<<dim3((unsigned)nsplit, (unsigned)B), 128, SMEM, stream>>>(
        qb.data_ptr<uint8_t>(), kcp, vcp, pt.data_ptr<int>(), pts, (int)win, cseq.data_ptr<int>(), (float)sc_log2,
        (int)nsplit, (int)minchunk, po.data_ptr<float>(), pml.data_ptr<float>());
  } else {
    constexpr int ST = 3, SMEM = 2 * ST * 4096 + 8192 + 4096;
    static bool init = false;
    if (!init) { smem_attr(attn_wg<ST, 2>, SMEM); init = true; }
    attn_wg<ST, 2><<<dim3((unsigned)nsplit, (unsigned)B, 2), 128, SMEM, stream>>>(
        qb.data_ptr<uint8_t>(), kcp, vcp, pt.data_ptr<int>(), pts, (int)win, cseq.data_ptr<int>(), (float)sc_log2,
        (int)nsplit, (int)minchunk, po.data_ptr<float>(), pml.data_ptr<float>());
  }
  auto out = torch::empty({T, HQ * HD}, qkv.options());
  const int nrows = B * M;
  auto* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (nsplit >= WIDE_MERGE_SPLITS) {
    if (L == 1)
      merge_wide<1><<<nrows, 256, 0, stream>>>(qkvp, sq, po.data_ptr<float>(), pml.data_ptr<float>(),
                                               cseq.data_ptr<int>(), (int)win, (int)nsplit, (int)minchunk, (float)eps,
                                               outp);
    else
      merge_wide<8><<<nrows, 256, 0, stream>>>(qkvp, sq, po.data_ptr<float>(), pml.data_ptr<float>(),
                                               cseq.data_ptr<int>(), (int)win, (int)nsplit, (int)minchunk, (float)eps,
                                               outp);
  } else if (L == 1)
    merge_kernel<1><<<(nrows + 7) / 8, 256, 0, stream>>>(qkvp, sq, po.data_ptr<float>(), pml.data_ptr<float>(),
                                                         cseq.data_ptr<int>(), (int)win, (int)nsplit, (int)minchunk,
                                                         (float)eps, nrows, outp);
  else
    merge_kernel<8><<<(nrows + 7) / 8, 256, 0, stream>>>(qkvp, sq, po.data_ptr<float>(), pml.data_ptr<float>(),
                                                         cseq.data_ptr<int>(), (int)win, (int)nsplit, (int)minchunk,
                                                         (float)eps, nrows, outp);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "muse hopper attn: launch failed");
  return out;
}
"""

_CPP_SRC = (
    "torch::Tensor muse_hopper_attn(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, "
    "torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor cseq, int64_t L, "
    "int64_t win, double sc_log2, double eps, int64_t nsplit, int64_t minchunk, int64_t kind);"
)

_EXT = None
_FAILED = False
_NSM = None
_EMPTY = {}
_LOGGED = set()

HQ, HKV, HD = 16, 2, 64
LOG2E = 1.4426950408889634
# Split knobs, from H200 sweeps: (CTAs per SM target, min keys per split) for (q_len, sliding).
KNOBS = {(1, False): (3, 256), (1, True): (3, 128), (8, False): (2, 256), (8, True): (2, 64)}


def _ext():
    """Build (once per process) and return the CUDA extension; None if it cannot be built."""
    global _EXT, _FAILED
    if _EXT is None and not _FAILED:
        try:
            from torch.utils.cpp_extension import load_inline

            _EXT = load_inline(
                name="muse_spark_attn_hopper_v2",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=["muse_hopper_attn"],
                verbose=False,
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            )
        except Exception as e:  # noqa: BLE001 - any build failure means "use the stock path"
            _FAILED = True
            logger.warning("Muse Spark Hopper attention disabled: extension build failed: %s", e)
    return _EXT


def hopper_attn_available() -> bool:
    """Enabled, on an sm_90 GPU, and the extension builds. Call it outside CUDA-graph capture (model init)."""
    if not _ENABLED or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    return _ext() is not None


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _num_sms(device) -> int:
    global _NSM
    if _NSM is None:
        _NSM = torch.cuda.get_device_properties(device).multi_processor_count
    return _NSM


def _empty(device) -> torch.Tensor:
    t = _EMPTY.get(device)
    if t is None:
        t = _EMPTY[device] = torch.empty(0, dtype=torch.float32, device=device)
    return t


def plan_splits(batch: int, q_len: int, window: int, page_width: int, device) -> tuple[int, int]:
    """(nsplit, min keys per split) from shapes only; per-request chunks are set on the device."""
    per_sm, minchunk = KNOBS[(q_len, window > 0)]
    nsplit = max(1, per_sm * _num_sms(device) // batch)
    span = (window + q_len) if window > 0 else (page_width + q_len)
    return max(1, min(nsplit, -(-span // minchunk))), minchunk


def fused_gated_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: Optional[torch.Tensor],
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    q_len: int,
    window: int,
    softmax_scale: float,
    eps: float,
    kind: int = 0,
) -> torch.Tensor:
    """Raw op. qkv bf16 [B * q_len, 2304] (q | k | v | gate); positions int64 [T]; cos_sin fp32 [P, 64] or None (no
    RoPE); cache_loc int64 [>= T]; k/v_cache FP8 E4M3 with 128-byte rows, written at cache_loc; page_table int32
    [B, W] (page size 1, contains the block's own rows); cache_seqlens int32 [B] (cached + block); window 0 = full,
    else keys a token attends incl. itself. Returns bf16 [T, 1024] = rmsnorm(attn) * sigmoid(gate)."""
    batch = cache_seqlens.shape[0]
    nsplit, minchunk = plan_splits(batch, q_len, window, page_table.shape[1], qkv.device)
    cs = cos_sin if cos_sin is not None else _empty(qkv.device)
    pos = positions if cos_sin is not None else cs
    return _ext().muse_hopper_attn(
        qkv, pos, cs, cache_loc, k_cache, v_cache, page_table, cache_seqlens, q_len, window,
        softmax_scale * LOG2E, eps, nsplit, minchunk, kind,
    )


def _reject(reason: str):
    _log_once("reject:" + reason, "Muse Spark Hopper attention: stock path (%s)", reason)
    return None


def muse_spark_hopper_attention(attn_module, qkv: torch.Tensor, positions: torch.Tensor, forward_batch):
    """MuseSpark1xAttention hook: qkv -> gated attention output [T, 16 * 64], or None to run the stock path."""
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    mode = forward_batch.forward_mode
    backend = get_attn_backend()
    if type(backend) is not FlashAttentionBackend:
        return _reject(f"backend {type(backend).__name__}")
    if mode.is_decode():
        if forward_batch.spec_info is not None:
            return None  # draft decode
        q_len = 1
    elif mode.is_target_verify():
        if backend.topk > 1 or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None:
            return _reject("tree / ragged verify")
        q_len = backend.speculative_num_draft_tokens
        if q_len != 8:
            return _reject(f"{q_len} draft tokens")
    else:
        return None
    layer = attn_module.attn
    if not (
        backend.fa_impl_ver == 3
        and backend.page_size == 1
        and not backend.use_mla
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and not backend.kv_cache_is_mxfp8
        and not backend.is_prefill_aware_swa
        and backend.local_attn_builder is None
        and backend._kv_shard_pool is None
        and not backend.kv_index_translator.is_translating
        and not backend.fa_skip_kv_cache
        and layer.k_scale is None
        and layer.v_scale is None
        and not layer.logit_cap
        and not layer.is_cross_attention
        and layer.tp_q_head_num == HQ
        and layer.tp_k_head_num == HKV
        and layer.head_dim == HD
        and forward_batch.dcp_kv_mask is None
        and not is_cp_active(forward_batch)
        and getattr(forward_batch, "_attn_output", None) is None
    ):
        return _reject("unsupported configuration")
    md = backend.forward_metadata
    swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    if swa and backend.use_sliding_window_kv_pool:
        page_table, cache_loc = md.swa_page_table, md.swa_out_cache_loc
    else:
        page_table, cache_loc = md.page_table, forward_batch.out_cache_loc
    seqlens = md.cache_seqlens_int32
    if page_table is None or cache_loc is None or seqlens is None or getattr(md, "swa_spec_metadata", None) is not None:
        return _reject("metadata")
    tokens = qkv.shape[0]
    if (
        tokens != seqlens.shape[0] * q_len
        or cache_loc.shape[0] < tokens
        or page_table.shape[0] < seqlens.shape[0]
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
        or cache_loc.dtype != torch.int64
        or qkv.dtype != torch.bfloat16
        or qkv.stride(1) != 1
        or qkv.shape[1] != (2 * HQ + 2 * HKV) * HD
    ):
        return _reject("shapes")
    rope = attn_module.rotary_emb
    cos_sin = None
    if rope is not None:
        cos_sin = rope.cos_sin_cache
        if (
            cos_sin.dtype != torch.float32
            or cos_sin.shape[-1] != HD
            or not cos_sin.is_contiguous()
            or positions.dtype != torch.int64
            or not positions.is_contiguous()
        ):
            return _reject("rope cache")
    pool = get_token_to_kv_pool()
    k_cache = pool.get_key_buffer(layer.layer_id)
    v_cache = pool.get_value_buffer(layer.layer_id)
    if not (
        k_cache.dtype == torch.float8_e4m3fn
        and v_cache.dtype == torch.float8_e4m3fn
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.numel() // k_cache.shape[0] == HKV * HD
        and v_cache.numel() // v_cache.shape[0] == HKV * HD
    ):
        return _reject("kv pool layout")
    _log_once("on:%d:%d" % (q_len, swa), "Muse Spark Hopper attention active (q_len %d, %s layers)", q_len,
              "sliding" if swa else "full")
    return fused_gated_attention(
        qkv,
        positions,
        cos_sin,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        seqlens,
        q_len,
        layer.sliding_window_size + 1 if swa else 0,
        layer.scaling,
        attn_module.norm_eps,
    )
