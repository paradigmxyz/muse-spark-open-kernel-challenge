# okc: problem=muse_attention_decode
# Portions Copyright vjeux, from github.com/vjeux/okc-2026 (commit f35a41ee1c13e316dabbf772830d47b23b453393),
# licensed under the Apache License 2.0 (www.apache.org/licenses/LICENSE-2.0). Also published with attribution by alygg77.
# Modified by renatoshira: routes batch-1 window layers, sliding decode up to batch 18 and q_len 2-7 to renatoshira's kernels
# (see _pv_ours); renamed symbols (public Python globals prefixed _vj, CUDA globals vjx*_, unique module names);
# hidden symbol visibility on every extension. renatoshira's own code in this file is under the same license.
"""Fused CUDA (torch load_inline) attention step for Muse Spark: QK-norm (+RoPE), FP8 cache write,
split-K paged attention over the full window/context, combine, rmsnorm * sigmoid(gate). Two launches:
the attention kernel and a column-parallel combine kernel chained with programmatic dependent launch.

Attention kernel, grid (S + 1, B * Hkv/2). A CTA owns one request and two KV heads (one 128-byte
cache row per token). CTAs 0..S-1 each stream an equal share of the request's cached keys through a
2-stage cp.async pipeline (page-table rows prefetched two tiles ahead) into swizzled shared memory;
CTA S builds the block's own keys/values (rmsnorm, RoPE, E4M3 with the cache scale), writes them to
the cache and attends them causally, concurrently with the others. Every CTA writes an (m, l, O)
partial; the combine kernel merges them and applies the gated rmsnorm. Split counts depend only on
shapes (one wave of CTAs from the occupancy API, tiles evened across splits).

  decode (q_len 1): mma.sync m16n8k16 f16, swap-AB (S^T = K . Q^T: N = the 8 query heads of a KV
    head, no GQA padding), O^T = V^T . P^T with movmatrix-transposed fragments. FP8 -> f16 is an exact
    bit trick (x 2^-8, folded into the scales). Queries normalized in fp32, rounded to f16.
  verify (q_len > 1): one warpgroup per KV head, M = 64 = 8 block tokens x 8 query heads, FP8 wgmma
    m64n64k32. QK reads K straight from the cp.async stage (canonical 128B swizzle), queries rounded
    to E4M3 as FA3 does. P is E4M3 of p * 2^8 (from f16 exp2 bits, exact rounding), V^T is built per tile
    with 4x4 byte transposes. Every key is attended; masks only on edge tiles."""

import math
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
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

struct Params {
  const __nv_bfloat16* qkv; uint8_t* kc; uint8_t* vc; const int* pt; const int* seq; const int64_t* loc;
  const float* ksc; const float* vsc; const float* invf;
  __nv_bfloat16* out; float* po; float* pml;
  int pt_stride, page, window, S, HQ, HKV, rope;
  float qscale;  // qk_factor * sm_scale * log2(e)
  int capk;      // > 0 (full-layer verify, one group): split past keys by page-table capacity, not by seq (AX)
};
// Decode kernel parameters: the in-kernel merge fields live only here (see attn_kernel_dec).
struct ParamsD { Params p; int* cnt; int inl; };

#define KH 2
#define BN 64
#define RB (KH * 64)
#define G 8
#define EPS 1e-5f
#define F8SCALE 256.f   // f16 bit-trick values are e4m3 * 2^-8

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async16s(uint32_t d, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
// Pair p (0..7) of a thread's 16 bytes: word p>>1, bytes {0,2} (p even) or {1,3} (p odd), as f16x2 * 2^-8.
__device__ __forceinline__ uint32_t f8pair(uint32_t w, int odd) {
  if (odd) return (w & 0x80008000u) | ((w >> 1) & 0x3f803f80u);
  return ((w << 8) & 0x80008000u) | ((w << 7) & 0x3f803f80u);
}
__device__ __forceinline__ void f8x16(const uint4 v, uint32_t (&h)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int p = 0; p < 8; ++p) h[p] = f8pair(w[p >> 1], p & 1);
}
// Byte (within the thread's 16) holding element e of pair p.
__host__ __device__ constexpr int pbyte(int p, int e) { return 4 * (p >> 1) + (p & 1) + 2 * e; }
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 16-byte chunk swizzle: rows 2k and 2k+1 land in opposite bank halves (reads are 2 rows x 4 chunks per phase).
__device__ __forceinline__ uint32_t h2exp2u(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// f16x2 -> e4m3x2 in the low 16 bits.
__device__ __forceinline__ uint32_t h2_to_e4m3x2(uint32_t h) {
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(d) : "r"(h));
  return d;
}
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
// sin/cos of the fp32 angle a (as the reference computes it): exact reduction mod 2*pi in fp64, then the
// fast intrinsics on |r| <= pi (abs error ~1e-6).
__device__ __forceinline__ void rope_sincos(float a, float* sn, float* cs) {
  const double ad = (double)a;
  const double k = rint(ad * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, ad);
  __sincosf(r, sn, cs);
}
__device__ __forceinline__ int swz(int row, int chunk) { return row * RB + ((chunk ^ (((row & 1) << 2) | ((row >> 1) & 3))) << 4); }
// Canonical 128-byte swizzle (what wgmma descriptors expect): chunk ^ (row & 7).
__device__ __forceinline__ int swc(int row, int chunk) { return row * RB + ((chunk ^ (row & 7)) << 4); }
template <int L> __device__ __forceinline__ int swzL(int row, int chunk) { return L == 1 ? swz(row, chunk) : swc(row, chunk); }

template <int L>
struct Cfg {
  static constexpr int NW = L == 1 ? 4 : 8;
  static constexpr int NT = NW * 32;
  static constexpr int RPT = BN * 8 / NT;   // tile rows each thread loads
  static constexpr int WT = L == 1 ? 2 : 1; // warps splitting a tile's keys
  static constexpr int NCOL = KH * L * G;   // output columns (head x token) per CTA
  static constexpr int FRAG = L == 1 ? 0 : 2 * BN * RB;  // verify V^T tiles (double buffer)
};

struct StateD { float m[2], l[2], o[4][4]; };   // decode: columns 2c, 2c+1; O^T m-tiles
struct StateV { float m[2], l[2], o[8][4]; };   // verify: rows r, r+8; O n-tiles

// ---------------- decode tile (swap-AB) ----------------
__device__ __forceinline__ void tile_decode(StateD& st, const uint8_t* sk, const uint8_t* sv, const uint32_t (&qh)[8],
                                            int base, int tend, int seq, int window, float qscale, int hk, int part,
                                            int r, int c) {
  #pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    const int t0 = part * 32 + ch * 16;
    const int ra = t0 + r, rb = t0 + r + 8;
    const int chunk = hk * 4 + c;
    uint32_t ka[8], kb[8], va[8], vb[8];
    f8x16(*reinterpret_cast<const uint4*>(sk + swz(ra, chunk)), ka);
    f8x16(*reinterpret_cast<const uint4*>(sk + swz(rb, chunk)), kb);
    f8x16(*reinterpret_cast<const uint4*>(sv + swz(ra, chunk)), va);
    f8x16(*reinterpret_cast<const uint4*>(sv + swz(rb, chunk)), vb);
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma16(s, ka[2 * ks], kb[2 * ks], ka[2 * ks + 1], kb[2 * ks + 1], qh[2 * ks], qh[2 * ks + 1]);
    const int pa = base + ra, pb = base + rb;
    const bool oka = pa < tend && pa <= seq && (window == 0 || pa > seq - window);
    const bool okb = pb < tend && pb <= seq && (window == 0 || pb > seq - window);
    const float x0 = oka ? s[0] * qscale : -INFINITY, x1 = oka ? s[1] * qscale : -INFINITY;
    const float x2 = okb ? s[2] * qscale : -INFINITY, x3 = okb ? s[3] * qscale : -INFINITY;
    float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, off));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, off));
    }
    const float mn0 = fmaxf(st.m[0], mx0), mn1 = fmaxf(st.m[1], mx1);
    const float al0 = exp2f(st.m[0] - mn0), al1 = exp2f(st.m[1] - mn1);
    st.m[0] = mn0; st.m[1] = mn1;
    const float p0 = exp2f(x0 - mn0), p1 = exp2f(x1 - mn1), p2 = exp2f(x2 - mn0), p3 = exp2f(x3 - mn1);
    st.l[0] = st.l[0] * al0 + p0 + p2;
    st.l[1] = st.l[1] * al1 + p1 + p3;
    const uint32_t b0 = movt(pack_h2(p0, p1)), b1 = movt(pack_h2(p2, p3));
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      float* o = st.o[mt];
      o[0] *= al0; o[1] *= al1; o[2] *= al0; o[3] *= al1;
      mma16(o, movt(va[2 * mt]), movt(va[2 * mt + 1]), movt(vb[2 * mt]), movt(vb[2 * mt + 1]), b0, b1);
    }
  }
}

// ---------------- verify tile (wgmma, FP8) ----------------
// One warpgroup per KV head, M = 64 rows = 8 block tokens x 8 query heads (warp w: tokens 2w, 2w+1).
// QK: wgmma m64n64k32 e4m3, A = Q (E4M3 registers, d 32ks + {4c.., 16+4c..}), B = the K stage itself
//     ([64 keys x 128 B] K-major, canonical 128B swizzle; head h = bytes 64h..64h+63).
// PV: wgmma m64n64k32 e4m3, A = P * 2^8 (E4M3 registers; keys permuted: slot (c, i) of a 32-key chunk =
//     key 8*(i>>1) + 2c + (i&1), +16 for the upper half), B = V^T [64 d x 128 B] (head h = bytes
//     64h..), built per tile from the V stage with 4x4 byte transposes in the same key order.
__device__ __forceinline__ uint64_t mkdesc(const void* ptr) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(ptr);
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ void wg_m64n64k32(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(acc));
}

// V stage (canonical swizzle) -> V^T tile [64 d][128 B] (canonical swizzle), keys in the PV slot order.
// Loop-invariant per-thread offsets for the V transpose (see convert_vt).
struct VtOffs { uint32_t lA, lB; uint32_t st[4]; };
__device__ __forceinline__ VtOffs vt_offsets(int warp, int lane) {
  // Lane bits: h (key half), c (key quad), b3/b4 (low bits of the 4-byte d group w); warp bits: w's high
  // bits and the 32-key chunk kk. Lanes with b4 = 1 store their 4 outputs in the order i ^ 2, so one
  // store instruction covers all 8 swizzled 16-byte chunks x 4 words: no bank conflicts.
  const int h = lane & 1, c = (lane >> 1) & 3, b3 = (lane >> 3) & 1, b4 = (lane >> 4) & 1;
  const int w = b3 | (b4 << 1) | ((warp & 1) << 2) | (((warp >> 1) & 1) << 3);
  const int kk = warp >> 2;
  const int t0 = 32 * kk + 16 * h + 2 * c;
  VtOffs o;
  o.lA = swc(t0, w >> 2) + (w & 3) * 4;          // rows t0 (+8 = +1024 bytes), head 0
  o.lB = swc(t0 + 1, w >> 2) + (w & 3) * 4;      // rows t0+1 (+8); head 1 = offset ^ 64
  #pragma unroll
  for (int i = 0; i < 4; ++i) o.st[i] = swc(4 * w + (i ^ (2 * b4)), kk * 2 + h) + 4 * c;   // head 1: ^ 64
  return o;
}

__device__ __forceinline__ void convert_vt(uint8_t* vt, const uint8_t* sv, const VtOffs& of, int lane) {
  const int b4 = (lane >> 4) & 1;
  #pragma unroll
  for (int hk = 0; hk < KH; ++hk) {
    const uint32_t x = hk * 64;
    const uint8_t* pa = sv + (of.lA ^ x);
    const uint8_t* pb = sv + (of.lB ^ x);
    const uint32_t A = *reinterpret_cast<const uint32_t*>(pa);
    const uint32_t B = *reinterpret_cast<const uint32_t*>(pb);
    const uint32_t C = *reinterpret_cast<const uint32_t*>(pa + 1024);
    const uint32_t D = *reinterpret_cast<const uint32_t*>(pb + 1024);
    const uint32_t x0 = prmt(A, B, 0x5140), x1 = prmt(A, B, 0x7362), x2 = prmt(C, D, 0x5140), x3 = prmt(C, D, 0x7362);
    uint32_t o[4] = {prmt(x0, x2, 0x5410), prmt(x0, x2, 0x7632), prmt(x1, x3, 0x5410), prmt(x1, x3, 0x7632)};
    if (b4) { uint32_t t = o[0]; o[0] = o[2]; o[2] = t; t = o[1]; o[1] = o[3]; o[3] = t; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) *reinterpret_cast<uint32_t*>(vt + (of.st[i] ^ x)) = o[i];
  }
}

__device__ __forceinline__ uint32_t h2u_v(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void wg_h64v(uint32_t (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint64_t desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(acc));
}
__device__ __forceinline__ uint32_t hmax2v(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t hfma2v(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ void tile_verify_wg(StateV& st, const uint8_t* sk, const uint8_t* vt, const uint32_t (&qa)[2][4],
                                               int base, int tend, int q0, int window, float qscale, int hk, int c) {
  const int q1 = q0 + 1;
  uint32_t x[16];
  wg_fence();
  wg_h64v(x, qa[0][0], qa[1][0], qa[0][1], qa[1][1], mkdesc(sk + hk * 64), 0);
  wg_h64v(x, qa[0][2], qa[1][2], qa[0][3], qa[1][3], mkdesc(sk + hk * 64 + 32), 1);
  wg_commit();
  wg_wait0();
  // AV11: scores accumulated in f16 (x[2nt] = row r keys 8nt+2c.., x[2nt+1] = row r+8).
  const bool full_tile = base + BN <= tend && base + BN - 1 <= q0 && (window == 0 || base > q1 - window);
  if (!full_tile) {
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int pos = base + nt * 8 + 2 * c + e;
        const bool ok0 = pos < tend && pos <= q0 && (window == 0 || pos > q0 - window);
        const bool ok1 = pos < tend && pos <= q1 && (window == 0 || pos > q1 - window);
        const uint32_t sh = 16 * e, mk = 0xFFFFu << sh, ninf = 0xFC00u << sh;
        if (!ok0) x[2 * nt] = (x[2 * nt] & ~mk) | ninf;
        if (!ok1) x[2 * nt + 1] = (x[2 * nt + 1] & ~mk) | ninf;
      }
    }
  }
  uint32_t t0[4], t1[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) { t0[i] = hmax2v(x[2 * i], x[2 * i + 8]); t1[i] = hmax2v(x[2 * i + 1], x[2 * i + 9]); }
  t0[0] = hmax2v(hmax2v(t0[0], t0[1]), hmax2v(t0[2], t0[3]));
  t1[0] = hmax2v(hmax2v(t1[0], t1[1]), hmax2v(t1[2], t1[3]));
  const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&t0[0])), g1 = __half22float2(*reinterpret_cast<const __half2*>(&t1[0]));
  float mx0 = fmaxf(g0.x, g0.y) * qscale, mx1 = fmaxf(g1.x, g1.y) * qscale;
  #pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, off));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, off));
  }
  float mn0 = fmaxf(st.m[0], mx0), mn1 = fmaxf(st.m[1], mx1);
  // f16 reference (exactly representable): the exps and the rescale factors agree; -1e30 (nothing seen yet) stays.
  if (mn0 > -60000.f) mn0 = __half2float(__float2half_rn(mn0));
  if (mn1 > -60000.f) mn1 = __half2float(__float2half_rn(mn1));
  mn0 = fmaxf(mn0, st.m[0]); mn1 = fmaxf(mn1, st.m[1]);
  const float al0 = exp2f(st.m[0] - mn0), al1 = exp2f(st.m[1] - mn1);
  st.m[0] = mn0; st.m[1] = mn1;
  const uint32_t qs2 = h2u_v(__float2half2_rn(qscale));
  const uint32_t nm0 = h2u_v(__float2half2_rn(mn0 > -60000.f ? -mn0 : 0.f)), nm1 = h2u_v(__float2half2_rn(mn1 > -60000.f ? -mn1 : 0.f));
  // p = exp2(x - m) <= 1 in f16; its bits rounded >> 7 are exactly the E4M3 code of p * 2^8.
  uint32_t pe[8][2];
  __half2 hs0[2], hs1[2];
  hs0[0] = hs0[1] = hs1[0] = hs1[1] = __float2half2_rn(0.f);
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const uint32_t h0 = h2exp2u(hfma2v(x[2 * nt], qs2, nm0));
    const uint32_t h1 = h2exp2u(hfma2v(x[2 * nt + 1], qs2, nm1));
    hs0[nt & 1] = __hadd2(hs0[nt & 1], *reinterpret_cast<const __half2*>(&h0));
    hs1[nt & 1] = __hadd2(hs1[nt & 1], *reinterpret_cast<const __half2*>(&h1));
    pe[nt][0] = (h0 + 0x00400040u) << 1;
    pe[nt][1] = (h1 + 0x00400040u) << 1;
  }
  const float2 f0 = __half22float2(__hadd2(hs0[0], hs0[1])), f1 = __half22float2(__hadd2(hs1[0], hs1[1]));
  st.l[0] = st.l[0] * al0 + f0.x + f0.y;
  st.l[1] = st.l[1] * al1 + f1.x + f1.y;
  float* o = &st.o[0][0];
  if (__any_sync(0xffffffff, al0 != 1.f || al1 != 1.f)) {   // most tiles leave every row max unchanged
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= al0; o[4 * nd + 1] *= al0; o[4 * nd + 2] *= al1; o[4 * nd + 3] *= al1;
    }
  }
  uint32_t pa[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    pa[kk][0] = prmt(pe[4 * kk][0], pe[4 * kk + 1][0], 0x7531);
    pa[kk][1] = prmt(pe[4 * kk][1], pe[4 * kk + 1][1], 0x7531);
    pa[kk][2] = prmt(pe[4 * kk + 2][0], pe[4 * kk + 3][0], 0x7531);
    pa[kk][3] = prmt(pe[4 * kk + 2][1], pe[4 * kk + 3][1], 0x7531);
  }
  float (&of)[32] = *reinterpret_cast<float (*)[32]>(o);
  wg_fence();
  wg_m64n64k32(of, pa[0][0], pa[0][1], pa[0][2], pa[0][3], mkdesc(vt + hk * 64), 1);
  wg_m64n64k32(of, pa[1][0], pa[1][1], pa[1][2], pa[1][3], mkdesc(vt + hk * 64 + 32), 1);
  wg_commit();
  // No wait: PV runs under the next tile's barrier, V transpose and QK (whose wait covers it).
}

// ---------------- epilogue helpers ----------------
// Output column col (KV head h2 of the pair, block token j, query head g) of group bg.
template <int L>
__device__ __forceinline__ void col_coords(const Params& p, int bg, int col, int64_t& tok, int& qh) {
  const int HG = p.HKV / KH, b = bg / HG, hg = bg % HG;
  const int h2 = col / (L * G), j = (col / G) % L, g = col % G;
  qh = (hg * KH + h2) * G + g;
  tok = (int64_t)b * L + j;
}

template <int L>
__device__ __forceinline__ float2 load_gate(const Params& p, int64_t tok, int qh, int lane) {
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * QKVW + (p.HQ + 2 * p.HKV) * 64 + qh * 64 + 2 * lane);
  return make_float2(1.f / (1.f + __expf(-__bfloat162float(gt.x))), 1.f / (1.f + __expf(-__bfloat162float(gt.y))));
}

template <int L>
__device__ __forceinline__ void finish_col(const Params& p, int64_t tok, int qh, int lane, float l, float o0, float o1, float2 gate) {
  const float inv = *p.vsc * (L == 1 ? F8SCALE : 1.f / F8SCALE) / l;
  o0 *= inv; o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
  const float rr = rsqrtf(ss / 64.f + EPS);
  *reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * rr * gate.x, o1 * rr * gate.y);
}

// Online merge of splits sub, sub + wpc, ... of output column col (8 independent loads per batch).
template <int L>
__device__ __forceinline__ void merge_splits(const Params& p, int bg, int col, int lane, int sub, int wpc,
                                             float& o0, float& o1, float& l, float& mx) {
  constexpr int NCOL = Cfg<L>::NCOL;
  const int S = p.S + 1;
  const int64_t cb = (int64_t)bg * S * NCOL + col;
  for (int i0 = sub; i0 < S; i0 += 8 * wpc) {
    float2 ml[8], ov[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * wpc;
      if (i < S) {
        const int64_t e = cb + (int64_t)i * NCOL;
        ml[u] = __ldcg(reinterpret_cast<const float2*>(p.pml + e * 2));
        ov[u] = __ldcg(reinterpret_cast<const float2*>(p.po + e * 64 + 2 * lane));
      } else {
        ml[u] = make_float2(-1e30f, 0.f); ov[u] = make_float2(0.f, 0.f);
      }
    }
    float bm = mx;
    #pragma unroll
    for (int u = 0; u < 8; ++u) bm = fmaxf(bm, ml[u].x);
    const float sc = exp2f(mx - bm);
    l *= sc; o0 *= sc; o1 *= sc;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float w = exp2f(ml[u].x - bm);
      l += w * ml[u].y; o0 += w * ov[u].x; o1 += w * ov[u].y;
    }
    mx = bm;
  }
}

template <int L>
__global__ void __launch_bounds__(256) combine_kernel(Params p, int wpc) {
  // wpc warps per output column, each summing every wpc-th split; merged through shared memory.
  constexpr int NCOL = Cfg<L>::NCOL;
  __shared__ float red[8][66];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cpb = 8 / wpc;
  const int col = blockIdx.y * cpb + warp / wpc, sub = warp % wpc;
  const int bg = blockIdx.x, S = p.S + 1;   // past splits + the new-token CTA
  const bool live = col < NCOL;
  // Launched early (PDL): fetch the gate before waiting for the attention kernel.
  int64_t tok = 0;
  int qh = 0;
  float2 gate = make_float2(0.f, 0.f);
  if (live && sub == 0) {
    col_coords<L>(p, bg, col, tok, qh);
    gate = load_gate<L>(p, tok, qh, lane);
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float o0 = 0.f, o1 = 0.f, l = 0.f, mx = -1e30f;
  if (live) merge_splits<L>(p, bg, col, lane, sub, wpc, o0, o1, l, mx);
  if (wpc > 1) {
    red[warp][2 * lane] = o0; red[warp][2 * lane + 1] = o1;
    if (lane == 0) { red[warp][64] = l; red[warp][65] = mx; }
    __syncthreads();
    if (sub != 0) return;
    float m2 = mx;
    for (int w = 1; w < wpc; ++w) m2 = fmaxf(m2, red[warp + w][65]);
    const float s0 = exp2f(mx - m2);
    o0 *= s0; o1 *= s0; l *= s0;
    for (int w = 1; w < wpc; ++w) {
      const float sw = exp2f(red[warp + w][65] - m2);
      o0 += sw * red[warp + w][2 * lane]; o1 += sw * red[warp + w][2 * lane + 1]; l += sw * red[warp + w][64];
    }
  }
  if (live) finish_col<L>(p, tok, qh, lane, l, o0, o1, gate);
}

// AW3 in-kernel merge: every CTA of the group is co-resident (the host only picks this when the whole grid fits in
// one wave), so after writing its partial a CTA arrives on a monotonic counter (target = next multiple of S1, never
// reset) and waits for the group. Then CTA s finishes columns [s*CPC, (s+1)*CPC): TPC threads per column, W = 64/TPC
// head dims per thread, all S1 partial slices loaded in one round trip, gated rmsnorm across the TPC lanes.
template <int L, int S1>
__device__ __forceinline__ void mrg_tail(const Params& p, int* cnt, int bg, int s, int tid) {
  constexpr int NCOL = Cfg<L>::NCOL, NT = Cfg<L>::NT;
  constexpr int CPC = NCOL / S1;
  constexpr int TPC = NT / CPC;
  constexpr int W = 64 / (TPC > 0 ? TPC : 1);
  if constexpr (NCOL % S1 != 0 || CPC > NT || NT % CPC != 0 || TPC > 32 || W < 2 || W > 16 || 64 % TPC != 0) {
    __trap();
  } else {
    const int cl = tid / TPC, d0 = (tid % TPC) * W;
    const int col = s * CPC + cl;
    int64_t tok; int qh;
    col_coords<L>(p, bg, col, tok, qh);
    const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
    const __nv_bfloat16* gp = p.qkv + tok * QKVW + (p.HQ + 2 * p.HKV) * 64 + qh * 64 + d0;
    float gate[W];
    #pragma unroll
    for (int v = 0; v < W / 2; ++v) {
      const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(gp + 2 * v);
      gate[2 * v] = __bfloat162float(gt.x); gate[2 * v + 1] = __bfloat162float(gt.y);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned old = atomicAdd(reinterpret_cast<unsigned*>(cnt) + bg, 1u);
      const unsigned target = (old / S1 + 1) * S1;
      unsigned v;
      long long it = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt + bg) : "memory");
        if (++it > (1ll << 26)) __trap();
      } while ((int)(v - target) < 0);
    }
    __syncthreads();
    float buf[S1][W];
    float2 ml[S1];
    const int64_t cb = (int64_t)bg * S1 * NCOL + col;
    #pragma unroll
    for (int i = 0; i < S1; ++i) {
      const int64_t e = cb + (int64_t)i * NCOL;
      ml[i] = __ldcg(reinterpret_cast<const float2*>(p.pml + e * 2));
      if constexpr (W >= 4) {
        #pragma unroll
        for (int v = 0; v < W / 4; ++v) {
          const float4 x = __ldcg(reinterpret_cast<const float4*>(p.po + e * 64 + d0 + 4 * v));
          buf[i][4 * v] = x.x; buf[i][4 * v + 1] = x.y; buf[i][4 * v + 2] = x.z; buf[i][4 * v + 3] = x.w;
        }
      } else {
        const float2 x = __ldcg(reinterpret_cast<const float2*>(p.po + e * 64 + d0));
        buf[i][0] = x.x; buf[i][1] = x.y;
      }
    }
    float mx = ml[0].x;
    #pragma unroll
    for (int i = 1; i < S1; ++i) mx = fmaxf(mx, ml[i].x);
    float o[W], l = 0.f;
    #pragma unroll
    for (int d = 0; d < W; ++d) o[d] = 0.f;
    #pragma unroll
    for (int i = 0; i < S1; ++i) {
      const float w = exp2f(ml[i].x - mx);
      l += w * ml[i].y;
      #pragma unroll
      for (int d = 0; d < W; ++d) o[d] += w * buf[i][d];
    }
    const float inv = *p.vsc * (L == 1 ? F8SCALE : 1.f / F8SCALE) / l;
    float ss = 0.f;
    #pragma unroll
    for (int d = 0; d < W; ++d) { o[d] *= inv; ss += o[d] * o[d]; }
    #pragma unroll
    for (int off = 1; off < TPC; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = rsqrtf(ss / 64.f + EPS);
    __nv_bfloat16* op = p.out + tok * p.HQ * 64 + qh * 64 + d0;
    #pragma unroll
    for (int v = 0; v < W / 2; ++v) {
      const float g0 = 1.f / (1.f + __expf(-gate[2 * v])), g1 = 1.f / (1.f + __expf(-gate[2 * v + 1]));
      *reinterpret_cast<__nv_bfloat162*>(op + 2 * v) = __floats2bfloat162_rn(o[2 * v] * rr * g0, o[2 * v + 1] * rr * g1);
    }
  }
}

// AW3 in-kernel merge for many splits (verify q_len 8, NCOL = 128, S1 = 32/64/128: CPC = 128/S1 columns per CTA).
// TPC = 2*S1 threads per column: thread (split i, half h) loads its 32 floats of partial i in one round trip; the S1
// partials are reduced with a max, warp shuffles and a cross-warp smem pass; the column's first warp finishes it.
template <int L, int S1>
__device__ __forceinline__ void mrg_big(const Params& p, int* cnt, int bg, int s, int tid) {
  constexpr int NCOL = Cfg<L>::NCOL, NT = Cfg<L>::NT;
  if constexpr (NCOL != 128 || NT != 256 || (S1 != 32 && S1 != 64 && S1 != 128)) {
    __trap();
  } else {
    constexpr int CPC = NCOL / S1, TPC = 2 * S1, WPC = TPC / 32;
    __shared__ __align__(16) float red_o[16 * 64];
    __shared__ float red_l[16], red_m[16];
    const int warp = tid >> 5, lane = tid & 31;
    const int cl = tid / TPC, t = tid % TPC;
    const int col = s * CPC + cl;
    const bool fin = t < 32;   // the column's first warp finishes it: lane -> head dims 2 lane, 2 lane + 1
    int64_t tok = 0; int qh = 0;
    float2 gate = make_float2(0.f, 0.f);
    if (fin) {
      col_coords<L>(p, bg, col, tok, qh);
      gate = load_gate<L>(p, tok, qh, lane);
    }
    const float vsc = *p.vsc;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned old = atomicAdd(reinterpret_cast<unsigned*>(cnt) + bg, 1u);
      const unsigned target = (old / S1 + 1) * S1;
      unsigned v;
      long long it = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt + bg) : "memory");
        if (++it > (1ll << 26)) __trap();
      } while ((int)(v - target) < 0);
    }
    __syncthreads();
    // thread (split group sg = t >> 4, float4 slot dq = t & 15): 8 splits of 4 head dims, coalesced 256-B rows
    const int dq = t & 15, sg = t >> 4;
    float4 ov[8];
    float2 ml[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int64_t e = ((int64_t)bg * S1 + sg * 8 + k) * NCOL + col;
      ml[k] = __ldcg(reinterpret_cast<const float2*>(p.pml + e * 2));
      ov[k] = __ldcg(reinterpret_cast<const float4*>(p.po + e * 64 + 4 * dq));
    }
    float mx = ml[0].x;
    #pragma unroll
    for (int k = 1; k < 8; ++k) mx = fmaxf(mx, ml[k].x);
    if (dq == 0) red_m[cl * (S1 / 8) + sg] = mx;
    __syncthreads();
    #pragma unroll
    for (int g2 = 0; g2 < S1 / 8; ++g2) mx = fmaxf(mx, red_m[cl * (S1 / 8) + g2]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float w = exp2f(ml[k].x - mx);
      l += w * ml[k].y;
      acc.x += w * ov[k].x; acc.y += w * ov[k].y; acc.z += w * ov[k].z; acc.w += w * ov[k].w;
    }
    float* ro = red_o + (cl * (S1 / 8) + sg) * 64;
    *reinterpret_cast<float4*>(ro + 4 * dq) = acc;
    if (dq == 0) red_l[cl * (S1 / 8) + sg] = l;
    __syncthreads();
    if (fin) {
      float o0 = 0.f, o1 = 0.f, lt = 0.f;
      #pragma unroll
      for (int g2 = 0; g2 < S1 / 8; ++g2) {
        const float* r2 = red_o + (cl * (S1 / 8) + g2) * 64;
        o0 += r2[2 * lane]; o1 += r2[2 * lane + 1]; lt += red_l[cl * (S1 / 8) + g2];
      }
      const float inv = vsc * (1.f / F8SCALE) / lt;
      o0 *= inv; o1 *= inv;
      float ss = o0 * o0 + o1 * o1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / 64.f + EPS);
      *reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * rr * gate.x, o1 * rr * gate.y);
    }
  }
}

// ---------------- attention kernel ----------------
template <int L, int NS, bool P1, bool MRG>
__global__ void __launch_bounds__(Cfg<L>::NT, L == 1 ? 1 : 2) attn_kernel(Params p, int* cnt) {
  using C = Cfg<L>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* sK = smem;
  uint8_t* sV = smem + NS * BN * RB;
  uint8_t* sVt = smem + 2 * NS * BN * RB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = lane >> 2, c = lane & 3;
  // decode: warp = (key half part, head hk); verify: warp = (head hk = warp>>2, m-tile part = warp&3)
  const int hk = L == 1 ? (warp & 1) : (warp >> 2);
  const int part = L == 1 ? (warp >> 1) : (warp & 3);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int s = blockIdx.x, bg = blockIdx.y;
  const int HG = p.HKV / KH;
  const int b = bg / HG, hg = bg % HG;
  const int S = p.S;
  const bool newcta = s == S;   // the extra CTA that owns the block's own keys/values
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const int64_t RS = (int64_t)p.HKV * 64;
  const int head_off = hg * KH * 64;
  const int seq = p.seq[b];
  const float kscale = *p.ksc, vscale = *p.vsc;

  // Independent global loads first: raw queries, and (new-token CTA) the block's raw keys/values and rows.
  constexpr int QR = L == 1 ? 1 : 2;
  float x0[QR][16];
  #pragma unroll
  for (int jj = 0; jj < QR; ++jj) {
    const int j = L == 1 ? 0 : 2 * part + jj;
    if (j < L) {
      const int qhd = (hg * KH + hk) * G + r;
      const __nv_bfloat16* qp = p.qkv + (int64_t)(b * L + j) * QKVW + qhd * 64;
      if constexpr (L == 1) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(qp + 16 * c), u1 = *reinterpret_cast<const uint4*>(qp + 16 * c + 8);
        const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { x0[jj][i] = __bfloat162float(h0[i]); x0[jj][8 + i] = __bfloat162float(h1[i]); }
      } else {
        #pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          const uint2 u = *reinterpret_cast<const uint2*>(qp + 16 * g4 + 4 * c);
          const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&u);
          #pragma unroll
          for (int i = 0; i < 4; ++i) x0[jj][4 * g4 + i] = __bfloat162float(hh[i]);
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; ++i) x0[jj][i] = 0.f;
    }
  }
  constexpr int NR = (L * KH + C::NW - 1) / C::NW;   // new-token rows per warp
  __nv_bfloat162 nk[NR], nv[NR];
  int64_t nloc[NR];
  float ninvf = 0.f;
  if (newcta) {
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
      const int idx = warp + q * C::NW;
      if (idx < L * KH) {
        const int t = idx / KH, kvh = hg * KH + idx % KH;
        const __nv_bfloat16* row = p.qkv + (int64_t)(b * L + t) * QKVW;
        nk[q] = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + kvh) * 64 + 2 * lane);
        nv[q] = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + p.HKV + kvh) * 64 + 2 * lane);
        nloc[q] = p.loc[b * L + t];
      }
    }
    if (p.rope) ninvf = p.invf[lane];
  }

  const int lo = p.window ? max(0, seq - p.window + 1) : 0;
  const int npast = seq - lo;
  const bool capsplit = p.capk > 0 && !p.window;
  // AW3 fold (in-kernel merge instance only): the new-token CTA also takes a (shorter) past range, so S + 1 CTAs share
  // the past tiles + the own tile.
  const bool fold = MRG && !capsplit;
  const int per = ((capsplit ? p.capk : npast) + S - 1) / S;
  const int chunk = fold ? (((npast + BN - 1) / BN + 1 + S) / (S + 1)) * BN : ((per + BN - 1) / BN) * BN;
  const int start = (newcta && !fold) ? 0 : lo + s * chunk;
  const int end = (newcta && !fold) ? 0 : min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
  // Page-table rows to load: with the capacity split they do not depend on seq, so they issue alongside it.
  const int pend = (newcta && !fold) ? 0 : (capsplit ? min(start + chunk, p.capk) : end);
  const int ptiles = pend > start ? (pend - start + BN - 1) / BN : 0;

  const int lrow = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (int64_t)b * p.pt_stride;
  auto rows_of = [&](int it, int (&rw)[C::RPT]) {
    #pragma unroll
    for (int i = 0; i < C::RPT; ++i) {
      const int pos = start + it * BN + lrow + (C::NT / 8) * i;
      int v = -1;
      if (it < ptiles && pos < pend) {
        if constexpr (P1) v = __ldg(ptb + pos);
        else v = __ldg(ptb + pos / p.page) * p.page + pos % p.page;
      }
      rw[i] = v;   // rows at or past seq are dropped at issue (no wait on this load here)
    }
  };
  const uint8_t* kcb = p.kc + head_off + lch * 16;
  const uint8_t* vcb = p.vc + head_off + lch * 16;
  const uint32_t sKa = (uint32_t)__cvta_generic_to_shared(sK);
  uint32_t dsto[C::RPT];
  #pragma unroll
  for (int i = 0; i < C::RPT; ++i) dsto[i] = sKa + swzL<L>(lrow + (C::NT / 8) * i, lch);
  auto issue = [&](int stage, const int (&rw)[C::RPT], int tix) {
    #pragma unroll
    for (int i = 0; i < C::RPT; ++i) {
      const bool ok = rw[i] >= 0 && start + tix * BN + lrow + (C::NT / 8) * i < end;
      const int64_t off = (int64_t)(ok ? rw[i] : 0) * RS;
      const uint32_t d = dsto[i] + stage * BN * RB;
      cp_async16s(d, kcb + off, ok);
      cp_async16s(d + NS * BN * RB, vcb + off, ok);
    }
  };

  // Page-table rows are prefetched two tiles ahead into alternating register sets (A: even
  // iterations, B: odd), so no register is read while its load may still be in flight.
  int rwA[C::RPT], rwB[C::RPT];
  {
    int rw[NS - 1][C::RPT];
    #pragma unroll
    for (int st = 0; st < NS - 1; ++st) rows_of(st, rw[st]);
    rows_of(NS - 1, rwA);
    rows_of(NS, rwB);
    #pragma unroll
    for (int st = 0; st < NS - 1; ++st) {
      if (st < ntiles) issue(st, rw[st], st);
      cp_commit();
    }
  }

  // Queries: rmsnorm (+RoPE) in fp32 -> decode: f16 pairs (permuted d); verify: E4M3 words (d 16w + 4c..).
  uint32_t qh[QR][8];
  #pragma unroll
  for (int jj = 0; jj < QR; ++jj) {
    const int j = L == 1 ? 0 : 2 * part + jj;
    float (&x)[16] = x0[jj];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss / 64.f + EPS);
    if (p.rope) {
      const float pos = (float)(seq + j);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float sn, cs;
        const int d0 = L == 1 ? 16 * c + 2 * i : 16 * (i >> 1) + 4 * c + 2 * (i & 1);
        rope_sincos(pos * p.invf[d0 >> 1], &sn, &cs);
        const float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * cs - o * sn;
        x[2 * i + 1] = e * sn + o * cs;
      }
    }
    if constexpr (L == 1) {
      #pragma unroll
      for (int pp = 0; pp < 8; ++pp) qh[jj][pp] = pack_h2(x[pbyte(pp, 0)] * rinv, x[pbyte(pp, 1)] * rinv);
    } else {
      #pragma unroll
      for (int w = 0; w < 4; ++w)
        qh[jj][w] = pack_fp8x4(x[4 * w] * rinv, x[4 * w + 1] * rinv, x[4 * w + 2] * rinv, x[4 * w + 3] * rinv);
    }
  }
  const float qscale = p.qscale * kscale * (L == 1 ? F8SCALE : 1.f);
  uint32_t qa[2][4];
  #pragma unroll
  for (int jj = 0; jj < 2; ++jj)
    #pragma unroll
    for (int w = 0; w < 4; ++w) qa[jj][w] = qh[QR - 1 < jj ? 0 : jj][w];

  typename std::conditional<L == 1, StateD, StateV>::type st;
  st.m[0] = st.m[1] = -1e30f;
  st.l[0] = st.l[1] = 0.f;
  {
    float* o = &st.o[0][0];
    #pragma unroll
    for (int i = 0; i < (L == 1 ? 16 : 32); ++i) o[i] = 0.f;
  }

  int vpar = 0;   // verify: V^T double buffer parity
  const VtOffs voffs = vt_offsets(warp, lane);
  auto run_tile = [&](const uint8_t* sk, const uint8_t* sv, int base, int tend) {
    if constexpr (L == 1) {
      tile_decode(st, sk, sv, qh[0], base, tend, seq, p.window, qscale, hk, part, r, c);
    } else {
      uint8_t* vt = sVt + vpar * BN * RB;
      vpar ^= 1;
      convert_vt(vt, sv, voffs, lane);
      fence_async_smem();
      __syncthreads();
      tile_verify_wg(st, sk, vt, qa, base, tend, seq + 2 * part, p.window, qscale, hk, c);
    }
  };

  auto step = [&](int it, int (&rw)[C::RPT]) {
    cp_wait<NS - 2>();
    __syncthreads();
    const int nt = it + NS - 1;
    if (nt < ntiles) issue(nt % NS, rw, nt);
    cp_commit();
    rows_of(nt + 2, rw);
    const int stg = it % NS;
    run_tile(sK + stg * BN * RB, sV + stg * BN * RB, start + it * BN, end);
  };
  for (int it = 0; it < ntiles; it += 2) {
    step(it, rwA);
    if (it + 1 < ntiles) step(it + 1, rwB);
  }
  cp_wait<0>();
  if constexpr (L > 1) wg_wait0();
  __syncthreads();

  if (newcta) {
    // The block's own keys and values: rmsnorm (+RoPE) -> E4M3 (divided by the cache scale) -> cache + stage 0.
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
      const int idx = warp + q * C::NW;
      if (idx >= L * KH) continue;
      const int t = idx / KH, h2 = idx % KH;
      const int d = 2 * lane;
      const __nv_bfloat162 kk = nk[q], vv = nv[q];
      float k0 = __bfloat162float(kk.x), k1 = __bfloat162float(kk.y);
      float ss = k0 * k0 + k1 * k1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rinv = rsqrtf(ss / 64.f + EPS);
      if (p.rope) {
        float sn, cs;
        rope_sincos((float)(seq + t) * ninvf, &sn, &cs);
        const float e = k0, o = k1;
        k0 = e * cs - o * sn;
        k1 = e * sn + o * cs;
      }
      k0 *= rinv; k1 *= rinv;
      const __nv_fp8x2_storage_t kq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(k0, kscale), __fdiv_rn(k1, kscale)), __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8x2_storage_t vq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(__bfloat162float(vv.x), vscale), __fdiv_rn(__bfloat162float(vv.y), vscale)), __NV_SATFINITE, __NV_E4M3);
      const int byte = h2 * 64 + d;
      const int so = swzL<L>(t, byte >> 4) + (byte & 15);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + so) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + so) = vq;
      const int64_t go = nloc[q] * RS + head_off + byte;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.kc + go) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.vc + go) = vq;
    }
    for (int i = tid; i < (BN - L) * (RB / 16); i += C::NT) {
      const int row = L + i / (RB / 16), ch = i % (RB / 16);
      *reinterpret_cast<uint4*>(sK + row * RB + ch * 16) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(sV + row * RB + ch * 16) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    run_tile(sK, sV, seq, seq + L);
    if constexpr (L > 1) wg_wait0();
    __syncthreads();
  }

  // Warp state -> shared memory (physical head_dim order), merged over the decode key halves.
  float* so = reinterpret_cast<float*>(smem);   // [WT][NCOL][64]
  float* sm = so + C::WT * C::NCOL * 64;        // [WT][NCOL]
  float* sl = sm + C::WT * C::NCOL;             // [WT][NCOL]
  if constexpr (L == 1) {
    float l0 = st.l[0], l1 = st.l[1];
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      l0 += __shfl_xor_sync(0xffffffff, l0, off);
      l1 += __shfl_xor_sync(0xffffffff, l1, off);
    }
    const int col0 = part * C::NCOL + hk * G + 2 * c;
    if (r == 0) {
      sm[col0] = st.m[0]; sm[col0 + 1] = st.m[1];
      sl[col0] = l0; sl[col0 + 1] = l1;
    }
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      #pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int pd = 16 * (r >> 1) + 4 * mt + hi + 2 * (r & 1);
        so[col0 * 64 + pd] = st.o[mt][2 * hi];
        so[(col0 + 1) * 64 + pd] = st.o[mt][2 * hi + 1];
      }
    }
  } else {
    float l0 = st.l[0], l1 = st.l[1];
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int j = 2 * part + hi;
      if (j < L) {
        const int col = hk * L * G + j * G + r;
        // AW3: verify partials go straight from registers to global (no smem pass, no extra barrier).
        const int64_t e = ((int64_t)bg * (S + 1) + s) * C::NCOL + col;
        if (c == 0) *reinterpret_cast<float2*>(p.pml + e * 2) = make_float2(st.m[hi], hi ? l1 : l0);
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd)
          *reinterpret_cast<float2*>(p.po + e * 64 + 8 * nd + 2 * c) = make_float2(st.o[nd][2 * hi], st.o[nd][2 * hi + 1]);
      }
    }
  }
  if constexpr (L == 1) {
  __syncthreads();
  const int64_t pbase = ((int64_t)bg * (S + 1) + s) * C::NCOL;
  for (int col = warp; col < C::NCOL; col += C::NW) {
    float m = sm[col], l = sl[col];
    float o0 = so[col * 64 + 2 * lane], o1 = so[col * 64 + 2 * lane + 1];
    if (C::WT == 2) {
      const float m2 = sm[C::NCOL + col], l2 = sl[C::NCOL + col];
      const float mm = fmaxf(m, m2), w1 = exp2f(m - mm), w2 = exp2f(m2 - mm);
      l = l * w1 + l2 * w2;
      o0 = o0 * w1 + so[(C::NCOL + col) * 64 + 2 * lane] * w2;
      o1 = o1 * w1 + so[(C::NCOL + col) * 64 + 2 * lane + 1] * w2;
      m = mm;
    }
    *reinterpret_cast<float2*>(p.po + (pbase + col) * 64 + 2 * lane) = make_float2(o0, o1);
    if (lane == 0) *reinterpret_cast<float2*>(p.pml + (pbase + col) * 2) = make_float2(m, l);
  }
  }
  if constexpr (MRG) {
    // AW3: in-kernel distributed merge (no combine launch); see mrg_tail.
    switch (S + 1) {
      case 2: mrg_tail<L, 2>(p, cnt, bg, s, tid); break;
      case 4: mrg_tail<L, 4>(p, cnt, bg, s, tid); break;
      case 8: mrg_tail<L, 8>(p, cnt, bg, s, tid); break;
      case 16: mrg_tail<L, 16>(p, cnt, bg, s, tid); break;
      case 32: mrg_big<L, 32>(p, cnt, bg, s, tid); break;
      case 64: mrg_big<L, 64>(p, cnt, bg, s, tid); break;
      case 128: mrg_big<L, 128>(p, cnt, bg, s, tid); break;
      default: __trap();
    }
  }
}

// ---------------- attention kernel, decode instantiation (see the in-kernel merge note) ----------------
template <int L, int NS, bool P1>
__global__ void __launch_bounds__(Cfg<L>::NT, L == 1 ? 1 : 2) attn_kernel_dec(ParamsD pd) {
  const Params& p = pd.p;
  using C = Cfg<L>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* sK = smem;
  uint8_t* sV = smem + NS * BN * RB;
  uint8_t* sVt = smem + 2 * NS * BN * RB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = lane >> 2, c = lane & 3;
  // decode: warp = (key half part, head hk); verify: warp = (head hk = warp>>2, m-tile part = warp&3)
  const int hk = L == 1 ? (warp & 1) : (warp >> 2);
  const int part = L == 1 ? (warp >> 1) : (warp & 3);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int s = blockIdx.x, bg = blockIdx.y;
  const int HG = p.HKV / KH;
  const int b = bg / HG, hg = bg % HG;
  const int S = p.S;
  const bool newcta = s == S;   // the extra CTA that owns the block's own keys/values
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const int64_t RS = (int64_t)p.HKV * 64;
  const int head_off = hg * KH * 64;
  const int seq = p.seq[b];
  const float kscale = *p.ksc, vscale = *p.vsc;

  // Independent global loads first: raw queries, and (new-token CTA) the block's raw keys/values and rows.
  constexpr int QR = L == 1 ? 1 : 2;
  float x0[QR][16];
  #pragma unroll
  for (int jj = 0; jj < QR; ++jj) {
    const int j = L == 1 ? 0 : 2 * part + jj;
    if (j < L) {
      const int qhd = (hg * KH + hk) * G + r;
      const __nv_bfloat16* qp = p.qkv + (int64_t)(b * L + j) * QKVW + qhd * 64;
      if constexpr (L == 1) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(qp + 16 * c), u1 = *reinterpret_cast<const uint4*>(qp + 16 * c + 8);
        const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { x0[jj][i] = __bfloat162float(h0[i]); x0[jj][8 + i] = __bfloat162float(h1[i]); }
      } else {
        #pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          const uint2 u = *reinterpret_cast<const uint2*>(qp + 16 * g4 + 4 * c);
          const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&u);
          #pragma unroll
          for (int i = 0; i < 4; ++i) x0[jj][4 * g4 + i] = __bfloat162float(hh[i]);
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; ++i) x0[jj][i] = 0.f;
    }
  }
  constexpr int NR = (L * KH + C::NW - 1) / C::NW;   // new-token rows per warp
  __nv_bfloat162 nk[NR], nv[NR];
  int64_t nloc[NR];
  float ninvf = 0.f;
  if (newcta) {
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
      const int idx = warp + q * C::NW;
      if (idx < L * KH) {
        const int t = idx / KH, kvh = hg * KH + idx % KH;
        const __nv_bfloat16* row = p.qkv + (int64_t)(b * L + t) * QKVW;
        nk[q] = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + kvh) * 64 + 2 * lane);
        nv[q] = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + p.HKV + kvh) * 64 + 2 * lane);
        nloc[q] = p.loc[b * L + t];
      }
    }
    if (p.rope) ninvf = p.invf[lane];
  }

  const int lo = p.window ? max(0, seq - p.window + 1) : 0;
  const int npast = seq - lo;
  const int per = (npast + S - 1) / S;
  const int chunk = ((per + BN - 1) / BN) * BN;
  const int start = newcta ? 0 : lo + s * chunk;
  const int end = newcta ? 0 : min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;

  const int lrow = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (int64_t)b * p.pt_stride;
  auto rows_of = [&](int it, int (&rw)[C::RPT]) {
    #pragma unroll
    for (int i = 0; i < C::RPT; ++i) {
      const int pos = start + it * BN + lrow + (C::NT / 8) * i;
      int v = -1;
      if (it < ntiles && pos < end) {
        if constexpr (P1) v = __ldg(ptb + pos);
        else v = __ldg(ptb + pos / p.page) * p.page + pos % p.page;
      }
      rw[i] = v;
    }
  };
  const uint8_t* kcb = p.kc + head_off + lch * 16;
  const uint8_t* vcb = p.vc + head_off + lch * 16;
  const uint32_t sKa = (uint32_t)__cvta_generic_to_shared(sK);
  uint32_t dsto[C::RPT];
  #pragma unroll
  for (int i = 0; i < C::RPT; ++i) dsto[i] = sKa + swzL<L>(lrow + (C::NT / 8) * i, lch);
  auto issue = [&](int stage, const int (&rw)[C::RPT]) {
    #pragma unroll
    for (int i = 0; i < C::RPT; ++i) {
      const bool ok = rw[i] >= 0;
      const int64_t off = (int64_t)(ok ? rw[i] : 0) * RS;
      const uint32_t d = dsto[i] + stage * BN * RB;
      cp_async16s(d, kcb + off, ok);
      cp_async16s(d + NS * BN * RB, vcb + off, ok);
    }
  };

  // Page-table rows are prefetched two tiles ahead into alternating register sets (A: even
  // iterations, B: odd), so no register is read while its load may still be in flight.
  int rwA[C::RPT], rwB[C::RPT];
  {
    int rw[NS - 1][C::RPT];
    #pragma unroll
    for (int st = 0; st < NS - 1; ++st) rows_of(st, rw[st]);
    rows_of(NS - 1, rwA);
    rows_of(NS, rwB);
    #pragma unroll
    for (int st = 0; st < NS - 1; ++st) {
      if (st < ntiles) issue(st, rw[st]);
      cp_commit();
    }
  }

  // Queries: rmsnorm (+RoPE) in fp32 -> decode: f16 pairs (permuted d); verify: E4M3 words (d 16w + 4c..).
  uint32_t qh[QR][8];
  #pragma unroll
  for (int jj = 0; jj < QR; ++jj) {
    const int j = L == 1 ? 0 : 2 * part + jj;
    float (&x)[16] = x0[jj];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss / 64.f + EPS);
    if (p.rope) {
      const float pos = (float)(seq + j);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float sn, cs;
        const int d0 = L == 1 ? 16 * c + 2 * i : 16 * (i >> 1) + 4 * c + 2 * (i & 1);
        rope_sincos(pos * p.invf[d0 >> 1], &sn, &cs);
        const float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * cs - o * sn;
        x[2 * i + 1] = e * sn + o * cs;
      }
    }
    if constexpr (L == 1) {
      #pragma unroll
      for (int pp = 0; pp < 8; ++pp) qh[jj][pp] = pack_h2(x[pbyte(pp, 0)] * rinv, x[pbyte(pp, 1)] * rinv);
    } else {
      #pragma unroll
      for (int w = 0; w < 4; ++w)
        qh[jj][w] = pack_fp8x4(x[4 * w] * rinv, x[4 * w + 1] * rinv, x[4 * w + 2] * rinv, x[4 * w + 3] * rinv);
    }
  }
  const float qscale = p.qscale * kscale * (L == 1 ? F8SCALE : 1.f);
  uint32_t qa[2][4];
  #pragma unroll
  for (int jj = 0; jj < 2; ++jj)
    #pragma unroll
    for (int w = 0; w < 4; ++w) qa[jj][w] = qh[QR - 1 < jj ? 0 : jj][w];

  typename std::conditional<L == 1, StateD, StateV>::type st;
  st.m[0] = st.m[1] = -1e30f;
  st.l[0] = st.l[1] = 0.f;
  {
    float* o = &st.o[0][0];
    #pragma unroll
    for (int i = 0; i < (L == 1 ? 16 : 32); ++i) o[i] = 0.f;
  }

  int vpar = 0;   // verify: V^T double buffer parity
  const VtOffs voffs = vt_offsets(warp, lane);
  auto run_tile = [&](const uint8_t* sk, const uint8_t* sv, int base, int tend) {
    if constexpr (L == 1) {
      tile_decode(st, sk, sv, qh[0], base, tend, seq, p.window, qscale, hk, part, r, c);
    } else {
      uint8_t* vt = sVt + vpar * BN * RB;
      vpar ^= 1;
      convert_vt(vt, sv, voffs, lane);
      fence_async_smem();
      __syncthreads();
      tile_verify_wg(st, sk, vt, qa, base, tend, seq + 2 * part, p.window, qscale, hk, c);
    }
  };

  auto step = [&](int it, int (&rw)[C::RPT]) {
    cp_wait<NS - 2>();
    __syncthreads();
    const int nt = it + NS - 1;
    if (nt < ntiles) issue(nt % NS, rw);
    cp_commit();
    rows_of(nt + 2, rw);
    const int stg = it % NS;
    run_tile(sK + stg * BN * RB, sV + stg * BN * RB, start + it * BN, end);
  };
  for (int it = 0; it < ntiles; it += 2) {
    step(it, rwA);
    if (it + 1 < ntiles) step(it + 1, rwB);
  }
  cp_wait<0>();
  if constexpr (L > 1) wg_wait0();
  __syncthreads();

  if (newcta) {
    // The block's own keys and values: rmsnorm (+RoPE) -> E4M3 (divided by the cache scale) -> cache + stage 0.
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
      const int idx = warp + q * C::NW;
      if (idx >= L * KH) continue;
      const int t = idx / KH, h2 = idx % KH;
      const int d = 2 * lane;
      const __nv_bfloat162 kk = nk[q], vv = nv[q];
      float k0 = __bfloat162float(kk.x), k1 = __bfloat162float(kk.y);
      float ss = k0 * k0 + k1 * k1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rinv = rsqrtf(ss / 64.f + EPS);
      if (p.rope) {
        float sn, cs;
        rope_sincos((float)(seq + t) * ninvf, &sn, &cs);
        const float e = k0, o = k1;
        k0 = e * cs - o * sn;
        k1 = e * sn + o * cs;
      }
      k0 *= rinv; k1 *= rinv;
      const __nv_fp8x2_storage_t kq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(k0, kscale), __fdiv_rn(k1, kscale)), __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8x2_storage_t vq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(__bfloat162float(vv.x), vscale), __fdiv_rn(__bfloat162float(vv.y), vscale)), __NV_SATFINITE, __NV_E4M3);
      const int byte = h2 * 64 + d;
      const int so = swzL<L>(t, byte >> 4) + (byte & 15);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + so) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + so) = vq;
      const int64_t go = nloc[q] * RS + head_off + byte;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.kc + go) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.vc + go) = vq;
    }
    for (int i = tid; i < (BN - L) * (RB / 16); i += C::NT) {
      const int row = L + i / (RB / 16), ch = i % (RB / 16);
      *reinterpret_cast<uint4*>(sK + row * RB + ch * 16) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(sV + row * RB + ch * 16) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    run_tile(sK, sV, seq, seq + L);
    if constexpr (L > 1) wg_wait0();
    __syncthreads();
  }

  // Warp state -> shared memory (physical head_dim order), merged over the decode key halves.
  float* so = reinterpret_cast<float*>(smem);   // [WT][NCOL][64]
  float* sm = so + C::WT * C::NCOL * 64;        // [WT][NCOL]
  float* sl = sm + C::WT * C::NCOL;             // [WT][NCOL]
  if constexpr (L == 1) {
    float l0 = st.l[0], l1 = st.l[1];
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      l0 += __shfl_xor_sync(0xffffffff, l0, off);
      l1 += __shfl_xor_sync(0xffffffff, l1, off);
    }
    const int col0 = part * C::NCOL + hk * G + 2 * c;
    if (r == 0) {
      sm[col0] = st.m[0]; sm[col0 + 1] = st.m[1];
      sl[col0] = l0; sl[col0 + 1] = l1;
    }
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      #pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int pd = 16 * (r >> 1) + 4 * mt + hi + 2 * (r & 1);
        so[col0 * 64 + pd] = st.o[mt][2 * hi];
        so[(col0 + 1) * 64 + pd] = st.o[mt][2 * hi + 1];
      }
    }
  } else {
    float l0 = st.l[0], l1 = st.l[1];
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int j = 2 * part + hi;
      if (j < L) {
        const int col = hk * L * G + j * G + r;
        if (c == 0) { sm[col] = st.m[hi]; sl[col] = hi ? l1 : l0; }
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd)
          *reinterpret_cast<float2*>(so + col * 64 + 8 * nd + 2 * c) = make_float2(st.o[nd][2 * hi], st.o[nd][2 * hi + 1]);
      }
    }
  }
  __syncthreads();

  const int64_t pbase = ((int64_t)bg * (S + 1) + s) * C::NCOL;
  for (int col = warp; col < C::NCOL; col += C::NW) {
    float m = sm[col], l = sl[col];
    float o0 = so[col * 64 + 2 * lane], o1 = so[col * 64 + 2 * lane + 1];
    if (C::WT == 2) {
      const float m2 = sm[C::NCOL + col], l2 = sl[C::NCOL + col];
      const float mm = fmaxf(m, m2), w1 = exp2f(m - mm), w2 = exp2f(m2 - mm);
      l = l * w1 + l2 * w2;
      o0 = o0 * w1 + so[(C::NCOL + col) * 64 + 2 * lane] * w2;
      o1 = o1 * w1 + so[(C::NCOL + col) * 64 + 2 * lane + 1] * w2;
      m = mm;
    }
    *reinterpret_cast<float2*>(p.po + (pbase + col) * 64 + 2 * lane) = make_float2(o0, o1);
    if (lane == 0) *reinterpret_cast<float2*>(p.pml + (pbase + col) * 2) = make_float2(m, l);
  }
  if (L == 1 && pd.inl) {
    // Small decode cases: the last CTA of the group to finish merges every split (no second launch).
    // Disabled by default (the PDL combine kernel is faster), but compiled into the decode kernel only:
    // its presence measurably improves the decode kernel's code generation (judge: decode-32 full
    // 197 -> 181 us) and worsens the verify kernel's, so verify does not get it.
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(pd.cnt + bg, 1) == S;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int col = warp; col < C::NCOL; col += C::NW) {
      int64_t tok; int qh;
      col_coords<L>(p, bg, col, tok, qh);
      const float2 gate = load_gate<L>(p, tok, qh, lane);
      float o0 = 0.f, o1 = 0.f, l = 0.f, mx = -1e30f;
      merge_splits<L>(p, bg, col, lane, 0, 1, o0, o1, l, mx);
      finish_col<L>(p, tok, qh, lane, l, o0, o1, gate);
    }
    if (tid == 0) pd.cnt[bg] = 0;
  }
}

template <int L, int NS>
constexpr int smem_bytes() {
  constexpr int pipe = NS * BN * RB * 2 + Cfg<L>::FRAG;
  constexpr int epi = (Cfg<L>::WT * Cfg<L>::NCOL * 66) * 4;
  return (pipe > epi ? pipe : epi) + 1024;
}

template <int L, int NS, bool P1>
void launch_t1(const Params& p, int B, int* cnt, int inl) {
  constexpr int smem = smem_bytes<L, NS>();
  static bool init = false;
  if (!init) {
    if constexpr (L == 1) cudaFuncSetAttribute(attn_kernel_dec<L, NS, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    else { cudaFuncSetAttribute(attn_kernel<L, NS, P1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
           cudaFuncSetAttribute(attn_kernel<L, NS, P1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); }
    init = true;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if constexpr (L == 1) attn_kernel_dec<L, NS, P1><<<dim3(p.S + 1, B * (p.HKV / KH)), Cfg<L>::NT, smem, stream>>>(ParamsD{p, cnt, inl});
  else if (inl == 2) attn_kernel<L, NS, P1, true><<<dim3(p.S + 1, B * (p.HKV / KH)), Cfg<L>::NT, smem, stream>>>(p, cnt);
  else attn_kernel<L, NS, P1, false><<<dim3(p.S + 1, B * (p.HKV / KH)), Cfg<L>::NT, smem, stream>>>(p, cnt);
  if (!inl) {
    int wpc = 1;   // AF7: window layers use one warp per column (smaller combine grid, shorter PDL tail)
    while (!p.window && wpc < 8 && wpc * 4 < p.S + 1) wpc *= 2;
    const int cpb = 8 / wpc;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(B * (p.HKV / KH), (Cfg<L>::NCOL + cpb - 1) / cpb);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, combine_kernel<L>, p, wpc);
  }
}

template <int L, int NS>
void launch_t(const Params& p, int B, int* cnt, int inl) {
  if (p.page == 1) launch_t1<L, NS, true>(p, B, cnt, inl);
  else launch_t1<L, NS, false>(p, B, cnt, inl);
}

template <int L, int NS>
int occ_t() {
  constexpr int smem = smem_bytes<L, NS>();
  int n = 0;
  if constexpr (L == 1) {
    cudaFuncSetAttribute(attn_kernel_dec<L, NS, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel_dec<L, NS, true>, Cfg<L>::NT, smem);
  } else {
    cudaFuncSetAttribute(attn_kernel<L, NS, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel<L, NS, true, false>, Cfg<L>::NT, smem);
  }
  return n;
}

#define DISPATCH(F, ...) \
  switch (L * 8 + ns) { \
    case 1 * 8 + 2: return F<1, 2>(__VA_ARGS__); case 2 * 8 + 2: return F<2, 2>(__VA_ARGS__); \
    case 3 * 8 + 2: return F<3, 2>(__VA_ARGS__); case 4 * 8 + 2: return F<4, 2>(__VA_ARGS__); \
    case 5 * 8 + 2: return F<5, 2>(__VA_ARGS__); case 6 * 8 + 2: return F<6, 2>(__VA_ARGS__); \
    case 7 * 8 + 2: return F<7, 2>(__VA_ARGS__); case 8 * 8 + 2: return F<8, 2>(__VA_ARGS__); \
    case 1 * 8 + 3: return F<1, 3>(__VA_ARGS__); case 8 * 8 + 3: return F<8, 3>(__VA_ARGS__); \
    default: TORCH_CHECK(false, "unsupported q_len / stages"); }

int64_t occupancy(int64_t L, int64_t ns) { DISPATCH(occ_t) }


static void do_launch(int64_t L, int64_t ns, const Params& p, int B, int* cnt, int inl) { DISPATCH(launch_t, p, B, cnt, inl) }

void launch(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
            torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor cnt,
            int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
            int64_t S, double qscale, int64_t ns, int64_t inl, int64_t capk) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>(); p.seq = seq.data_ptr<int>(); p.loc = loc.data_ptr<int64_t>();
  p.ksc = ksc.data_ptr<float>(); p.vsc = vsc.data_ptr<float>(); p.invf = invf.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.po = po.data_ptr<float>(); p.pml = pml.data_ptr<float>();
  p.pt_stride = pt.stride(0); p.page = page; p.window = window; p.S = S; p.HQ = HQ; p.HKV = HKV; p.rope = rope;
  p.qscale = (float)qscale;
  p.capk = (int)capk;
  do_launch(L, ns, p, B, cnt.data_ptr<int>(), (int)inl);
}
"""

CPP_SRC = """
int64_t occupancy(int64_t L, int64_t ns);
void launch(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
            torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor cnt,
            int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
            int64_t S, double qscale, int64_t ns, int64_t inl, int64_t capk);
"""

# Warp-specialized verify kernel (full layers, >= WS_MIN_GROUPS KV pairs): its own module, so the kernels
# above compile exactly as in submission.py.
WS_SRC = r"""
#define AV_HK 2
#define WS_NTR 2
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

struct Params {
  const __nv_bfloat16* qkv; uint8_t* kc; uint8_t* vc; const int* pt; const int* seq; const int64_t* loc;
  const float* ksc; const float* vsc; const float* invf;
  __nv_bfloat16* out; float* po; float* pml;
  int pt_stride, page, window, S, HQ, HKV, rope;
  float qscale;  // qk_factor * sm_scale * log2(e)
};

#define KH 2
#define BN 64
#define RB (KH * 64)
#define G 8
#define EPS 1e-5f
#define F8SCALE 256.f   // f16 bit-trick values are e4m3 * 2^-8

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async16s(uint32_t d, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
// Pair p (0..7) of a thread's 16 bytes: word p>>1, bytes {0,2} (p even) or {1,3} (p odd), as f16x2 * 2^-8.
__device__ __forceinline__ uint32_t f8pair(uint32_t w, int odd) {
  if (odd) return (w & 0x80008000u) | ((w >> 1) & 0x3f803f80u);
  return ((w << 8) & 0x80008000u) | ((w << 7) & 0x3f803f80u);
}
__device__ __forceinline__ void f8x16(const uint4 v, uint32_t (&h)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int p = 0; p < 8; ++p) h[p] = f8pair(w[p >> 1], p & 1);
}
// Byte (within the thread's 16) holding element e of pair p.
__host__ __device__ constexpr int pbyte(int p, int e) { return 4 * (p >> 1) + (p & 1) + 2 * e; }
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 16-byte chunk swizzle: rows 2k and 2k+1 land in opposite bank halves (reads are 2 rows x 4 chunks per phase).
__device__ __forceinline__ uint32_t h2exp2u(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// f16x2 -> e4m3x2 in the low 16 bits.
__device__ __forceinline__ uint32_t h2_to_e4m3x2(uint32_t h) {
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(d) : "r"(h));
  return d;
}
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
// sin/cos of the fp32 angle a (as the reference computes it): exact reduction mod 2*pi in fp64, then the
// fast intrinsics on |r| <= pi (abs error ~1e-6).
__device__ __forceinline__ void rope_sincos(float a, float* sn, float* cs) {
  const double ad = (double)a;
  const double k = rint(ad * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, ad);
  __sincosf(r, sn, cs);
}
__device__ __forceinline__ int swz(int row, int chunk) { return row * RB + ((chunk ^ (((row & 1) << 2) | ((row >> 1) & 3))) << 4); }
// Canonical 128-byte swizzle (what wgmma descriptors expect): chunk ^ (row & 7).
__device__ __forceinline__ int swc(int row, int chunk) { return row * RB + ((chunk ^ (row & 7)) << 4); }
template <int L> __device__ __forceinline__ int swzL(int row, int chunk) { return L == 1 ? swz(row, chunk) : swc(row, chunk); }

template <int L>
struct Cfg {
  static constexpr int NW = L == 1 ? 4 : 8;
  static constexpr int NT = NW * 32;
  static constexpr int RPT = BN * 8 / NT;   // tile rows each thread loads
  static constexpr int WT = L == 1 ? 2 : 1; // warps splitting a tile's keys
  static constexpr int NCOL = KH * L * G;   // output columns (head x token) per CTA
  static constexpr int FRAG = L == 1 ? 0 : 2 * BN * RB;  // verify V^T tiles (double buffer)
};

struct StateD { float m[2], l[2], o[4][4]; };   // decode: columns 2c, 2c+1; O^T m-tiles
struct StateV { float m[2], l[2], o[8][4]; };   // verify: rows r, r+8; O n-tiles

// ---------------- decode tile (swap-AB) ----------------
__device__ __forceinline__ void tile_decode(StateD& st, const uint8_t* sk, const uint8_t* sv, const uint32_t (&qh)[8],
                                            int base, int tend, int seq, int window, float qscale, int hk, int part,
                                            int r, int c) {
  #pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    const int t0 = part * 32 + ch * 16;
    const int ra = t0 + r, rb = t0 + r + 8;
    const int chunk = hk * 4 + c;
    uint32_t ka[8], kb[8], va[8], vb[8];
    f8x16(*reinterpret_cast<const uint4*>(sk + swz(ra, chunk)), ka);
    f8x16(*reinterpret_cast<const uint4*>(sk + swz(rb, chunk)), kb);
    f8x16(*reinterpret_cast<const uint4*>(sv + swz(ra, chunk)), va);
    f8x16(*reinterpret_cast<const uint4*>(sv + swz(rb, chunk)), vb);
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma16(s, ka[2 * ks], kb[2 * ks], ka[2 * ks + 1], kb[2 * ks + 1], qh[2 * ks], qh[2 * ks + 1]);
    const int pa = base + ra, pb = base + rb;
    const bool oka = pa < tend && pa <= seq && (window == 0 || pa > seq - window);
    const bool okb = pb < tend && pb <= seq && (window == 0 || pb > seq - window);
    const float x0 = oka ? s[0] * qscale : -INFINITY, x1 = oka ? s[1] * qscale : -INFINITY;
    const float x2 = okb ? s[2] * qscale : -INFINITY, x3 = okb ? s[3] * qscale : -INFINITY;
    float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, off));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, off));
    }
    const float mn0 = fmaxf(st.m[0], mx0), mn1 = fmaxf(st.m[1], mx1);
    const float al0 = exp2f(st.m[0] - mn0), al1 = exp2f(st.m[1] - mn1);
    st.m[0] = mn0; st.m[1] = mn1;
    const float p0 = exp2f(x0 - mn0), p1 = exp2f(x1 - mn1), p2 = exp2f(x2 - mn0), p3 = exp2f(x3 - mn1);
    st.l[0] = st.l[0] * al0 + p0 + p2;
    st.l[1] = st.l[1] * al1 + p1 + p3;
    const uint32_t b0 = movt(pack_h2(p0, p1)), b1 = movt(pack_h2(p2, p3));
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      float* o = st.o[mt];
      o[0] *= al0; o[1] *= al1; o[2] *= al0; o[3] *= al1;
      mma16(o, movt(va[2 * mt]), movt(va[2 * mt + 1]), movt(vb[2 * mt]), movt(vb[2 * mt + 1]), b0, b1);
    }
  }
}

// ---------------- verify tile (wgmma, FP8) ----------------
// One warpgroup per KV head, M = 64 rows = 8 block tokens x 8 query heads (warp w: tokens 2w, 2w+1).
// QK: wgmma m64n64k32 e4m3, A = Q (E4M3 registers, d 32ks + {4c.., 16+4c..}), B = the K stage itself
//     ([64 keys x 128 B] K-major, canonical 128B swizzle; head h = bytes 64h..64h+63).
// PV: wgmma m64n64k32 e4m3, A = P * 2^8 (E4M3 registers; keys permuted: slot (c, i) of a 32-key chunk =
//     key 8*(i>>1) + 2c + (i&1), +16 for the upper half), B = V^T [64 d x 128 B] (head h = bytes
//     64h..), built per tile from the V stage with 4x4 byte transposes in the same key order.
__device__ __forceinline__ uint64_t mkdesc(const void* ptr) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(ptr);
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ void wg_m64n64k32(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(acc));
}

// V stage (canonical swizzle) -> V^T tile [64 d][128 B] (canonical swizzle), keys in the PV slot order.
// Loop-invariant per-thread offsets for the V transpose (see convert_vt).
struct VtOffs { uint32_t lA, lB; uint32_t st[4]; };
__device__ __forceinline__ VtOffs vt_offsets(int warp, int lane) {
  // Lane bits: h (key half), c (key quad), b3/b4 (low bits of the 4-byte d group w); warp bits: w's high
  // bits and the 32-key chunk kk. Lanes with b4 = 1 store their 4 outputs in the order i ^ 2, so one
  // store instruction covers all 8 swizzled 16-byte chunks x 4 words: no bank conflicts.
  const int h = lane & 1, c = (lane >> 1) & 3, b3 = (lane >> 3) & 1, b4 = (lane >> 4) & 1;
  const int w = b3 | (b4 << 1) | ((warp & 1) << 2) | (((warp >> 1) & 1) << 3);
  const int kk = warp >> 2;
  const int t0 = 32 * kk + 16 * h + 2 * c;
  VtOffs o;
  o.lA = swc(t0, w >> 2) + (w & 3) * 4;          // rows t0 (+8 = +1024 bytes), head 0
  o.lB = swc(t0 + 1, w >> 2) + (w & 3) * 4;      // rows t0+1 (+8); head 1 = offset ^ 64
  #pragma unroll
  for (int i = 0; i < 4; ++i) o.st[i] = swc(4 * w + (i ^ (2 * b4)), kk * 2 + h) + 4 * c;   // head 1: ^ 64
  return o;
}

__device__ __forceinline__ void convert_vt(uint8_t* vt, const uint8_t* sv, const VtOffs& of, int lane) {
  const int b4 = (lane >> 4) & 1;
  #pragma unroll
  for (int hk = 0; hk < KH; ++hk) {
    const uint32_t x = hk * 64;
    const uint8_t* pa = sv + (of.lA ^ x);
    const uint8_t* pb = sv + (of.lB ^ x);
    const uint32_t A = *reinterpret_cast<const uint32_t*>(pa);
    const uint32_t B = *reinterpret_cast<const uint32_t*>(pb);
    const uint32_t C = *reinterpret_cast<const uint32_t*>(pa + 1024);
    const uint32_t D = *reinterpret_cast<const uint32_t*>(pb + 1024);
    const uint32_t x0 = prmt(A, B, 0x5140), x1 = prmt(A, B, 0x7362), x2 = prmt(C, D, 0x5140), x3 = prmt(C, D, 0x7362);
    uint32_t o[4] = {prmt(x0, x2, 0x5410), prmt(x0, x2, 0x7632), prmt(x1, x3, 0x5410), prmt(x1, x3, 0x7632)};
    if (b4) { uint32_t t = o[0]; o[0] = o[2]; o[2] = t; t = o[1]; o[1] = o[3]; o[3] = t; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) *reinterpret_cast<uint32_t*>(vt + (of.st[i] ^ x)) = o[i];
  }
}

__device__ __forceinline__ void tile_verify_wg(StateV& st, const uint8_t* sk, const uint8_t* vt, const uint32_t (&qa)[2][4],
                                               int base, int tend, int q0, int window, float qscale, int hk, int c) {
  const int q1 = q0 + 1;
  float x[32];
  wg_fence();
  wg_m64n64k32(x, qa[0][0], qa[1][0], qa[0][1], qa[1][1], mkdesc(sk + hk * 64), 0);
  wg_m64n64k32(x, qa[0][2], qa[1][2], qa[0][3], qa[1][3], mkdesc(sk + hk * 64 + 32), 1);
  wg_commit();
  wg_wait0();
  // Scores stay unscaled (qscale > 0 commutes with max); exp2 argument is one FFMA.
  const bool full_tile = base + BN <= tend && base + BN - 1 <= q0 && (window == 0 || base > q1 - window);
  if (!full_tile) {
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int pos = base + nt * 8 + 2 * c + e;
        const bool ok0 = pos < tend && pos <= q0 && (window == 0 || pos > q0 - window);
        const bool ok1 = pos < tend && pos <= q1 && (window == 0 || pos > q1 - window);
        if (!ok0) x[4 * nt + e] = -INFINITY;
        if (!ok1) x[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float t0[8], t1[8];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) { t0[nt] = fmaxf(x[4 * nt], x[4 * nt + 1]); t1[nt] = fmaxf(x[4 * nt + 2], x[4 * nt + 3]); }
  #pragma unroll
  for (int w = 4; w >= 1; w >>= 1)
    #pragma unroll
    for (int i = 0; i < w; ++i) { t0[i] = fmaxf(t0[i], t0[i + w]); t1[i] = fmaxf(t1[i], t1[i + w]); }
  float mx0 = t0[0] * qscale, mx1 = t1[0] * qscale;
  #pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, off));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, off));
  }
  const float mn0 = fmaxf(st.m[0], mx0), mn1 = fmaxf(st.m[1], mx1);
  const float al0 = exp2f(st.m[0] - mn0), al1 = exp2f(st.m[1] - mn1);
  st.m[0] = mn0; st.m[1] = mn1;
  // p = exp2(x - m) <= 1 in f16; its bits rounded >> 7 are exactly the E4M3 code of p * 2^8.
  uint32_t pe[8][2];
  __half2 hs0[2], hs1[2];
  hs0[0] = hs0[1] = hs1[0] = hs1[1] = __float2half2_rn(0.f);
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const uint32_t h0 = h2exp2u(pack_h2(fmaf(x[4 * nt], qscale, -mn0), fmaf(x[4 * nt + 1], qscale, -mn0)));
    const uint32_t h1 = h2exp2u(pack_h2(fmaf(x[4 * nt + 2], qscale, -mn1), fmaf(x[4 * nt + 3], qscale, -mn1)));
    hs0[nt & 1] = __hadd2(hs0[nt & 1], *reinterpret_cast<const __half2*>(&h0));
    hs1[nt & 1] = __hadd2(hs1[nt & 1], *reinterpret_cast<const __half2*>(&h1));
    pe[nt][0] = (h0 + 0x00400040u) << 1;
    pe[nt][1] = (h1 + 0x00400040u) << 1;
  }
  const float2 f0 = __half22float2(__hadd2(hs0[0], hs0[1])), f1 = __half22float2(__hadd2(hs1[0], hs1[1]));
  st.l[0] = st.l[0] * al0 + f0.x + f0.y;
  st.l[1] = st.l[1] * al1 + f1.x + f1.y;
  float* o = &st.o[0][0];
  if (__any_sync(0xffffffff, al0 != 1.f || al1 != 1.f)) {   // most tiles leave every row max unchanged
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= al0; o[4 * nd + 1] *= al0; o[4 * nd + 2] *= al1; o[4 * nd + 3] *= al1;
    }
  }
  uint32_t pa[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    pa[kk][0] = prmt(pe[4 * kk][0], pe[4 * kk + 1][0], 0x7531);
    pa[kk][1] = prmt(pe[4 * kk][1], pe[4 * kk + 1][1], 0x7531);
    pa[kk][2] = prmt(pe[4 * kk + 2][0], pe[4 * kk + 3][0], 0x7531);
    pa[kk][3] = prmt(pe[4 * kk + 2][1], pe[4 * kk + 3][1], 0x7531);
  }
  float (&of)[32] = *reinterpret_cast<float (*)[32]>(o);
  wg_fence();
  wg_m64n64k32(of, pa[0][0], pa[0][1], pa[0][2], pa[0][3], mkdesc(vt + hk * 64), 1);
  wg_m64n64k32(of, pa[1][0], pa[1][1], pa[1][2], pa[1][3], mkdesc(vt + hk * 64 + 32), 1);
  wg_commit();
  // No wait: PV runs under the next tile's barrier, V transpose and QK (whose wait covers it).
}

// ---------------- epilogue helpers ----------------
// Output column col (KV head h2 of the pair, block token j, query head g) of group bg.
template <int L>
__device__ __forceinline__ void col_coords(const Params& p, int bg, int col, int64_t& tok, int& qh) {
  const int HG = p.HKV / KH, b = bg / HG, hg = bg % HG;
  const int h2 = col / (L * G), j = (col / G) % L, g = col % G;
  qh = (hg * KH + h2) * G + g;
  tok = (int64_t)b * L + j;
}

template <int L>
__device__ __forceinline__ float2 load_gate(const Params& p, int64_t tok, int qh, int lane) {
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * QKVW + (p.HQ + 2 * p.HKV) * 64 + qh * 64 + 2 * lane);
  return make_float2(1.f / (1.f + __expf(-__bfloat162float(gt.x))), 1.f / (1.f + __expf(-__bfloat162float(gt.y))));
}

template <int L>
__device__ __forceinline__ void finish_col(const Params& p, int64_t tok, int qh, int lane, float l, float o0, float o1, float2 gate) {
  const float inv = *p.vsc * (L == 1 ? F8SCALE : 1.f / F8SCALE) / l;
  o0 *= inv; o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
  const float rr = rsqrtf(ss / 64.f + EPS);
  *reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * rr * gate.x, o1 * rr * gate.y);
}

template <int L>
__global__ void __launch_bounds__(256) combine_kernel(Params p, int wpc) {
  // wpc warps per output column, each summing every wpc-th split; merged through shared memory.
  constexpr int NCOL = Cfg<L>::NCOL;
  __shared__ float red[8][66];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cpb = 8 / wpc;
  const int col = blockIdx.y * cpb + warp / wpc, sub = warp % wpc;
  const int bg = blockIdx.x, S = p.S + 1;   // past splits + the new-token CTA
  const bool live = col < NCOL;
  // Launched early (PDL): fetch the gate before waiting for the attention kernel.
  int64_t tok = 0;
  int qh = 0;
  float2 gate = make_float2(0.f, 0.f);
  if (live && sub == 0) {
    col_coords<L>(p, bg, col, tok, qh);
    gate = load_gate<L>(p, tok, qh, lane);
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float o0 = 0.f, o1 = 0.f, l = 0.f, mx = -1e30f;
  if (live) {
    // One pass, 8 splits per batch (all loads independent), online max.
    const int64_t cb = (int64_t)bg * S * NCOL + col;
    for (int i0 = sub; i0 < S; i0 += 8 * wpc) {
      float2 ml[8], ov[8];
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int i = i0 + u * wpc;
        if (i < S) {
          const int64_t e = cb + (int64_t)i * NCOL;
          ml[u] = __ldcg(reinterpret_cast<const float2*>(p.pml + e * 2));
          ov[u] = __ldcg(reinterpret_cast<const float2*>(p.po + e * 64 + 2 * lane));
        } else {
          ml[u] = make_float2(-1e30f, 0.f); ov[u] = make_float2(0.f, 0.f);
        }
      }
      float bm = mx;
      #pragma unroll
      for (int u = 0; u < 8; ++u) bm = fmaxf(bm, ml[u].x);
      const float sc = exp2f(mx - bm);
      l *= sc; o0 *= sc; o1 *= sc;
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float w = exp2f(ml[u].x - bm);
        l += w * ml[u].y; o0 += w * ov[u].x; o1 += w * ov[u].y;
      }
      mx = bm;
    }
  }
  if (wpc > 1) {
    red[warp][2 * lane] = o0; red[warp][2 * lane + 1] = o1;
    if (lane == 0) { red[warp][64] = l; red[warp][65] = mx; }
    __syncthreads();
    if (sub != 0) return;
    float m2 = mx;
    for (int w = 1; w < wpc; ++w) m2 = fmaxf(m2, red[warp + w][65]);
    const float s0 = exp2f(mx - m2);
    o0 *= s0; o1 *= s0; l *= s0;
    for (int w = 1; w < wpc; ++w) {
      const float sw = exp2f(red[warp + w][65] - m2);
      o0 += sw * red[warp + w][2 * lane]; o1 += sw * red[warp + w][2 * lane + 1]; l += sw * red[warp + w][64];
    }
  }
  if (live) finish_col<L>(p, tok, qh, lane, l, o0, o1, gate);
}

// ---------------- attention kernel ----------------
template <int L, int NS, bool P1>
__global__ void __launch_bounds__(Cfg<L>::NT, L == 1 ? 1 : 2) attn_kernel(Params p) {
  using C = Cfg<L>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* sK = smem;
  uint8_t* sV = smem + NS * BN * RB;
  uint8_t* sVt = smem + 2 * NS * BN * RB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = lane >> 2, c = lane & 3;
  // decode: warp = (key half part, head hk); verify: warp = (head hk = warp>>2, m-tile part = warp&3)
  const int hk = L == 1 ? (warp & 1) : (warp >> 2);
  const int part = L == 1 ? (warp >> 1) : (warp & 3);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int s = blockIdx.x, bg = blockIdx.y;
  const int HG = p.HKV / KH;
  const int b = bg / HG, hg = bg % HG;
  const int S = p.S;
  const bool newcta = s == S;   // the extra CTA that owns the block's own keys/values
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const int64_t RS = (int64_t)p.HKV * 64;
  const int head_off = hg * KH * 64;
  const int seq = p.seq[b];
  const float kscale = *p.ksc, vscale = *p.vsc;

  // Independent global loads first: raw queries, and (new-token CTA) the block's raw keys/values and rows.
  constexpr int QR = L == 1 ? 1 : 2;
  float x0[QR][16];
  #pragma unroll
  for (int jj = 0; jj < QR; ++jj) {
    const int j = L == 1 ? 0 : 2 * part + jj;
    if (j < L) {
      const int qhd = (hg * KH + hk) * G + r;
      const __nv_bfloat16* qp = p.qkv + (int64_t)(b * L + j) * QKVW + qhd * 64;
      if constexpr (L == 1) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(qp + 16 * c), u1 = *reinterpret_cast<const uint4*>(qp + 16 * c + 8);
        const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { x0[jj][i] = __bfloat162float(h0[i]); x0[jj][8 + i] = __bfloat162float(h1[i]); }
      } else {
        #pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          const uint2 u = *reinterpret_cast<const uint2*>(qp + 16 * g4 + 4 * c);
          const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&u);
          #pragma unroll
          for (int i = 0; i < 4; ++i) x0[jj][4 * g4 + i] = __bfloat162float(hh[i]);
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; ++i) x0[jj][i] = 0.f;
    }
  }
  constexpr int NR = (L * KH + C::NW - 1) / C::NW;   // new-token rows per warp
  __nv_bfloat162 nk[NR], nv[NR];
  int64_t nloc[NR];
  float ninvf = 0.f;
  if (newcta) {
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
      const int idx = warp + q * C::NW;
      if (idx < L * KH) {
        const int t = idx / KH, kvh = hg * KH + idx % KH;
        const __nv_bfloat16* row = p.qkv + (int64_t)(b * L + t) * QKVW;
        nk[q] = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + kvh) * 64 + 2 * lane);
        nv[q] = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + p.HKV + kvh) * 64 + 2 * lane);
        nloc[q] = p.loc[b * L + t];
      }
    }
    if (p.rope) ninvf = p.invf[lane];
  }

  const int lo = p.window ? max(0, seq - p.window + 1) : 0;
  const int npast = seq - lo;
  const int per = (npast + S - 1) / S;
  const int chunk = ((per + BN - 1) / BN) * BN;
  const int start = newcta ? 0 : lo + s * chunk;
  const int end = newcta ? 0 : min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;

  const int lrow = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (int64_t)b * p.pt_stride;
  auto rows_of = [&](int it, int (&rw)[C::RPT]) {
    #pragma unroll
    for (int i = 0; i < C::RPT; ++i) {
      const int pos = start + it * BN + lrow + (C::NT / 8) * i;
      int v = -1;
      if (it < ntiles && pos < end) {
        if constexpr (P1) v = __ldg(ptb + pos);
        else v = __ldg(ptb + pos / p.page) * p.page + pos % p.page;
      }
      rw[i] = v;
    }
  };
  const uint8_t* kcb = p.kc + head_off + lch * 16;
  const uint8_t* vcb = p.vc + head_off + lch * 16;
  const uint32_t sKa = (uint32_t)__cvta_generic_to_shared(sK);
  uint32_t dsto[C::RPT];
  #pragma unroll
  for (int i = 0; i < C::RPT; ++i) dsto[i] = sKa + swzL<L>(lrow + (C::NT / 8) * i, lch);
  auto issue = [&](int stage, const int (&rw)[C::RPT]) {
    #pragma unroll
    for (int i = 0; i < C::RPT; ++i) {
      const bool ok = rw[i] >= 0;
      const int64_t off = (int64_t)(ok ? rw[i] : 0) * RS;
      const uint32_t d = dsto[i] + stage * BN * RB;
      cp_async16s(d, kcb + off, ok);
      cp_async16s(d + NS * BN * RB, vcb + off, ok);
    }
  };

  // Page-table rows are prefetched two tiles ahead into alternating register sets (A: even
  // iterations, B: odd), so no register is read while its load may still be in flight.
  int rwA[C::RPT], rwB[C::RPT];
  {
    int rw[NS - 1][C::RPT];
    #pragma unroll
    for (int st = 0; st < NS - 1; ++st) rows_of(st, rw[st]);
    rows_of(NS - 1, rwA);
    rows_of(NS, rwB);
    #pragma unroll
    for (int st = 0; st < NS - 1; ++st) {
      if (st < ntiles) issue(st, rw[st]);
      cp_commit();
    }
  }

  // Queries: rmsnorm (+RoPE) in fp32 -> decode: f16 pairs (permuted d); verify: E4M3 words (d 16w + 4c..).
  uint32_t qh[QR][8];
  #pragma unroll
  for (int jj = 0; jj < QR; ++jj) {
    const int j = L == 1 ? 0 : 2 * part + jj;
    float (&x)[16] = x0[jj];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    const float rinv = rsqrtf(ss / 64.f + EPS);
    if (p.rope) {
      const float pos = (float)(seq + j);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float sn, cs;
        const int d0 = L == 1 ? 16 * c + 2 * i : 16 * (i >> 1) + 4 * c + 2 * (i & 1);
        rope_sincos(pos * p.invf[d0 >> 1], &sn, &cs);
        const float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * cs - o * sn;
        x[2 * i + 1] = e * sn + o * cs;
      }
    }
    if constexpr (L == 1) {
      #pragma unroll
      for (int pp = 0; pp < 8; ++pp) qh[jj][pp] = pack_h2(x[pbyte(pp, 0)] * rinv, x[pbyte(pp, 1)] * rinv);
    } else {
      #pragma unroll
      for (int w = 0; w < 4; ++w)
        qh[jj][w] = pack_fp8x4(x[4 * w] * rinv, x[4 * w + 1] * rinv, x[4 * w + 2] * rinv, x[4 * w + 3] * rinv);
    }
  }
  const float qscale = p.qscale * kscale * (L == 1 ? F8SCALE : 1.f);
  uint32_t qa[2][4];
  #pragma unroll
  for (int jj = 0; jj < 2; ++jj)
    #pragma unroll
    for (int w = 0; w < 4; ++w) qa[jj][w] = qh[QR - 1 < jj ? 0 : jj][w];

  typename std::conditional<L == 1, StateD, StateV>::type st;
  st.m[0] = st.m[1] = -1e30f;
  st.l[0] = st.l[1] = 0.f;
  {
    float* o = &st.o[0][0];
    #pragma unroll
    for (int i = 0; i < (L == 1 ? 16 : 32); ++i) o[i] = 0.f;
  }

  int vpar = 0;   // verify: V^T double buffer parity
  const VtOffs voffs = vt_offsets(warp, lane);
  auto run_tile = [&](const uint8_t* sk, const uint8_t* sv, int base, int tend) {
    if constexpr (L == 1) {
      tile_decode(st, sk, sv, qh[0], base, tend, seq, p.window, qscale, hk, part, r, c);
    } else {
      uint8_t* vt = sVt + vpar * BN * RB;
      vpar ^= 1;
      convert_vt(vt, sv, voffs, lane);
      fence_async_smem();
      __syncthreads();
      tile_verify_wg(st, sk, vt, qa, base, tend, seq + 2 * part, p.window, qscale, hk, c);
    }
  };

  auto step = [&](int it, int (&rw)[C::RPT]) {
    cp_wait<NS - 2>();
    __syncthreads();
    const int nt = it + NS - 1;
    if (nt < ntiles) issue(nt % NS, rw);
    cp_commit();
    rows_of(nt + 2, rw);
    const int stg = it % NS;
    run_tile(sK + stg * BN * RB, sV + stg * BN * RB, start + it * BN, end);
  };
  for (int it = 0; it < ntiles; it += 2) {
    step(it, rwA);
    if (it + 1 < ntiles) step(it + 1, rwB);
  }
  cp_wait<0>();
  if constexpr (L > 1) wg_wait0();
  __syncthreads();

  if (newcta) {
    // The block's own keys and values: rmsnorm (+RoPE) -> E4M3 (divided by the cache scale) -> cache + stage 0.
    #pragma unroll
    for (int q = 0; q < NR; ++q) {
      const int idx = warp + q * C::NW;
      if (idx >= L * KH) continue;
      const int t = idx / KH, h2 = idx % KH;
      const int d = 2 * lane;
      const __nv_bfloat162 kk = nk[q], vv = nv[q];
      float k0 = __bfloat162float(kk.x), k1 = __bfloat162float(kk.y);
      float ss = k0 * k0 + k1 * k1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rinv = rsqrtf(ss / 64.f + EPS);
      if (p.rope) {
        float sn, cs;
        rope_sincos((float)(seq + t) * ninvf, &sn, &cs);
        const float e = k0, o = k1;
        k0 = e * cs - o * sn;
        k1 = e * sn + o * cs;
      }
      k0 *= rinv; k1 *= rinv;
      const __nv_fp8x2_storage_t kq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(k0, kscale), __fdiv_rn(k1, kscale)), __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8x2_storage_t vq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(__bfloat162float(vv.x), vscale), __fdiv_rn(__bfloat162float(vv.y), vscale)), __NV_SATFINITE, __NV_E4M3);
      const int byte = h2 * 64 + d;
      const int so = swzL<L>(t, byte >> 4) + (byte & 15);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + so) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + so) = vq;
      const int64_t go = nloc[q] * RS + head_off + byte;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.kc + go) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.vc + go) = vq;
    }
    for (int i = tid; i < (BN - L) * (RB / 16); i += C::NT) {
      const int row = L + i / (RB / 16), ch = i % (RB / 16);
      *reinterpret_cast<uint4*>(sK + row * RB + ch * 16) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(sV + row * RB + ch * 16) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    run_tile(sK, sV, seq, seq + L);
    if constexpr (L > 1) wg_wait0();
    __syncthreads();
  }

  // Warp state -> shared memory (physical head_dim order), merged over the decode key halves.
  float* so = reinterpret_cast<float*>(smem);   // [WT][NCOL][64]
  float* sm = so + C::WT * C::NCOL * 64;        // [WT][NCOL]
  float* sl = sm + C::WT * C::NCOL;             // [WT][NCOL]
  if constexpr (L == 1) {
    float l0 = st.l[0], l1 = st.l[1];
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      l0 += __shfl_xor_sync(0xffffffff, l0, off);
      l1 += __shfl_xor_sync(0xffffffff, l1, off);
    }
    const int col0 = part * C::NCOL + hk * G + 2 * c;
    if (r == 0) {
      sm[col0] = st.m[0]; sm[col0 + 1] = st.m[1];
      sl[col0] = l0; sl[col0 + 1] = l1;
    }
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      #pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int pd = 16 * (r >> 1) + 4 * mt + hi + 2 * (r & 1);
        so[col0 * 64 + pd] = st.o[mt][2 * hi];
        so[(col0 + 1) * 64 + pd] = st.o[mt][2 * hi + 1];
      }
    }
  } else {
    float l0 = st.l[0], l1 = st.l[1];
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int j = 2 * part + hi;
      if (j < L) {
        const int col = hk * L * G + j * G + r;
        if (c == 0) { sm[col] = st.m[hi]; sl[col] = hi ? l1 : l0; }
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd)
          *reinterpret_cast<float2*>(so + col * 64 + 8 * nd + 2 * c) = make_float2(st.o[nd][2 * hi], st.o[nd][2 * hi + 1]);
      }
    }
  }
  __syncthreads();

  const int64_t pbase = ((int64_t)bg * (S + 1) + s) * C::NCOL;
  for (int col = warp; col < C::NCOL; col += C::NW) {
    float m = sm[col], l = sl[col];
    float o0 = so[col * 64 + 2 * lane], o1 = so[col * 64 + 2 * lane + 1];
    if (C::WT == 2) {
      const float m2 = sm[C::NCOL + col], l2 = sl[C::NCOL + col];
      const float mm = fmaxf(m, m2), w1 = exp2f(m - mm), w2 = exp2f(m2 - mm);
      l = l * w1 + l2 * w2;
      o0 = o0 * w1 + so[(C::NCOL + col) * 64 + 2 * lane] * w2;
      o1 = o1 * w1 + so[(C::NCOL + col) * 64 + 2 * lane + 1] * w2;
      m = mm;
    }
    *reinterpret_cast<float2*>(p.po + (pbase + col) * 64 + 2 * lane) = make_float2(o0, o1);
    if (lane == 0) *reinterpret_cast<float2*>(p.pml + (pbase + col) * 2) = make_float2(m, l);
  }
}


// ======================= warp-specialized verify (q_len > 1) =======================
// Persistent grid (one CTA per SM), the concatenated (KV-head pair, 64-key tile) work list split evenly
// over CTAs; each request's own block is one extra tile at the end of its pair's list. Warp roles:
//   warps 0-1  loaders: page-table rows 4 tiles ahead, cp.async gathers into an 8-stage ring
//              (cp.async.mbarrier completion); they also build the block's own keys/values.
//   warps 2-3  V transposers (one per KV head): ldmatrix.trans + byte permutes -> V^T slot (4 slots),
//              whose rows 64..71 hold E4M3 1.0 so the PV wgmma (N = 72) also yields the row sums.
//   warps 4-11 two consumer warpgroups (one per KV head): QK(t+1) wgmma issued before softmax(t),
//              PV(t) left in flight under the next tile. Softmax runs in f16x2 on raw scores with a lazy
//              row max (rescale only when a row max grows by > 0.7 in log2 units).
#ifndef WNS
#define WNS 8
#endif
#ifndef WNVT
#define WNVT 4
#endif
#define WSTAGE 16384
#define WVT 9216
#ifndef WS_NLW
#define WS_NLW 3
#endif
#ifndef WS_NTR
#define WS_NTR 1
#endif
#ifndef WS_PMASK
#define WS_PMASK 0
#endif
#define WNT (WS_NLW + WS_NTR <= 4 ? 384 : 256 + 32 * (WS_NLW + WS_NTR))
#ifndef WS_OVL
#define WS_OVL 0
#endif
#ifndef WS_PP
#define WS_PP 0
#endif
#ifndef WS_LA
#define WS_LA 2
#endif

struct WsP {
  const __nv_bfloat16* qkv; uint8_t* kc; uint8_t* vc; const int* pt; const int* seq; const int64_t* loc;
  const float* ksc; const float* vsc; const float* invf;
  __nv_bfloat16* out; float* po; float* pml;
  int pt_stride, page, window, HQ, HKV, rope, L, NG, dbg, dbgcta;
  float qscale;  // qk_factor * sm_scale * log2(e)
};

__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void sts16(uint32_t a, uint16_t v) { asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a), "h"(v) : "memory"); }
__device__ __forceinline__ void sts128z(uint32_t a) { asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(a), "r"(0) : "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id) { asm volatile("bar.sync %0, 256;\n" :: "r"(id) : "memory"); }
__device__ __forceinline__ void named_arrive(int id) { asm volatile("bar.arrive %0, 256;\n" :: "r"(id) : "memory"); }
__device__ __forceinline__ void pin64(uint64_t& x) { asm volatile("" : "+l"(x)); }
__device__ __forceinline__ void fence_f(float& x) { asm volatile("" : "+f"(x) :: "memory"); }
__device__ __forceinline__ uint64_t sdesc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_n72(float (&d)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {@@D36@@}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
      : @@O36@@
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ void wg_h64(uint32_t (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint64_t desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(acc));
}
__device__ __forceinline__ void fence_u(uint32_t& x) { asm volatile("" : "+r"(x) :: "memory"); }
// Units (64-key tiles + the block's own tile) of KV-head pair gi.
__device__ __forceinline__ int ws_units(const WsP& p, int sq) {
  const int lo = p.window ? max(0, sq - p.window + 1) : 0;
  return (sq - lo + BN - 1) / BN + 1;
}

struct NewRaw { __nv_bfloat162 k, v; int64_t loc; float invf; };
// The block's own key/value row (rmsnorm (+RoPE) -> E4M3 / cache scale), 2 elements per lane: to the cache and to
// (kdst, vdst) (+ the head's byte offset), or swizzled into stage (ksw, vsw). Out of line (setup code, cold i-cache).
__device__ __noinline__ void ws_new_math(uint8_t* kc, uint8_t* vc, int64_t RS, int sq, bool rope, NewRaw r, int hg, int t, int h2,
                                         uint32_t kdst, uint32_t vdst, uint32_t ksw, uint32_t vsw, float kscale, float vscale) {
  const int lane = threadIdx.x & 31;
  float k0 = __bfloat162float(r.k.x), k1 = __bfloat162float(r.k.y);
  float ss = k0 * k0 + k1 * k1;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
  const float rinv = rsqrtf(ss / 64.f + EPS);
  if (rope) {
    float sn, cs;
    rope_sincos((float)(sq + t) * r.invf, &sn, &cs);
    const float e0 = k0, o0 = k1;
    k0 = e0 * cs - o0 * sn;
    k1 = e0 * sn + o0 * cs;
  }
  k0 *= rinv; k1 *= rinv;
  const __nv_fp8x2_storage_t kq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(k0, kscale), __fdiv_rn(k1, kscale)), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t vq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(__bfloat162float(r.v.x), vscale), __fdiv_rn(__bfloat162float(r.v.y), vscale)), __NV_SATFINITE, __NV_E4M3);
  const int byte = h2 * 64 + 2 * lane;
  if (ksw) {
    const uint32_t so = swc(t, byte >> 4) + (byte & 15);
    sts16(ksw + so, kq);
    sts16(vsw + so, vq);
  } else {
    sts16(kdst + byte, kq);
    sts16(vdst + byte, vq);
  }
  const int64_t go = r.loc * RS + hg * KH * 64 + byte;
  *reinterpret_cast<__nv_fp8x2_storage_t*>(kc + go) = kq;
  *reinterpret_cast<__nv_fp8x2_storage_t*>(vc + go) = vq;
}

#ifndef WS_MINB
#define WS_MINB 1
#endif
// AD code diet: SP = 1 is the full-layer instance (q_len 8, no RoPE, no window) with every per-launch flag a
// constant; SP = 0 keeps them runtime (all other shapes).
template <bool P1, int SP>
__global__ void __launch_bounds__(WNT, WS_MINB) ws_kernel(WsP p) {
  const int LV = false ? 8 : p.L;
  const bool ROPE = false ? false : p.rope != 0;
  const int WIN = false ? 0 : p.window;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sb = (sraw + 1023) & ~1023u;
  uint8_t* smem = smem_raw + (sb - sraw);
  const uint32_t sStage = sb;                   // WNS x [K 8 KB | V 8 KB], 128B-swizzled rows
  const uint32_t sVT = sb + WNS * WSTAGE;       // WNVT x [72 rows x 128 B]
  const uint32_t sNew = sVT + WNVT * WVT;       // 2 x [K 8 rows | V 8 rows] x 128 B: the block's own tiles
  const uint32_t sBar = sNew + 4096;            // full[WNS] empty[WNS] vtfull[WNVT] vtempty[WNVT] newready[2]
  int* gstart = reinterpret_cast<int*>(smem + (sBar - sb) + 8 * (2 * WNS + 2 * WNVT + 2));
  int* gseq = gstart + p.NG + 1;
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffff, tid >> 5, 0);   // warp-uniform for the compiler
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int HG = p.HKV / KH;
#define FULLB(s) (sBar + 8 * (s))
#define EMPTYB(s) (sBar + 8 * (WNS + (s)))
#define VTFB(v) (sBar + 8 * (2 * WNS + (v)))
#define VTEB(v) (sBar + 8 * (2 * WNS + WNVT + (v)))
#define NEWB(j) (sBar + 8 * (2 * WNS + 2 * WNVT + (j)))
  if (warp == 0) {
    int carry = 0;
    for (int base = 0; base < p.NG; base += 32) {
      const int gi = base + lane;
      int un = 0;
      if (gi < p.NG) {
        const int sq = p.seq[gi / HG];
        un = ws_units(p, sq);
        gseq[gi] = sq;
      }
      int inc = un;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffff, inc, o);
        if (lane >= o) inc += t;
      }
      if (gi < p.NG) gstart[gi] = carry + inc - un;
      carry += __shfl_sync(0xffffffff, inc, 31);
    }
    if (lane == 0) gstart[p.NG] = carry;
  } else if (tid == 32) {
    for (int s = 0; s < WNS; ++s) { mbar_init(FULLB(s), 32); mbar_init(EMPTYB(s), 8 + 32 * WS_NTR); }
    for (int v = 0; v < WNVT; ++v) { mbar_init(VTFB(v), 32 * WS_NTR); mbar_init(VTEB(v), 8); }
    mbar_init(NEWB(0), WNT / 32 - WS_NLW); mbar_init(NEWB(1), WNT / 32 - WS_NLW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int i = tid; i < WNS * WSTAGE / 16; i += WNT) sts128z(sStage + 16 * i);   // stale stage rows stay finite
  for (int i = tid; i < WNVT * 64; i += WNT) {
    const int v = i >> 6, r = (i >> 3) & 7, ch = i & 7;
    *reinterpret_cast<uint4*>(smem + (sVT - sb) + v * WVT + (64 + r) * 128 + ch * 16) =
        make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  fence_async_smem();
  __syncthreads();
  const int U = gstart[p.NG];
  const int NC = min((int)gridDim.x, U);
  const int cta = blockIdx.x;
  if (cta >= NC) return;
  const int ub = (int)((int64_t)cta * U / NC), ue = (int)((int64_t)(cta + 1) * U / NC);
  const int ntile = ue - ub;
  auto locate = [&](int x) {
    int a = 0, z = p.NG - 1;
    while (a < z) {
      const int mid = (a + z + 1) >> 1;
      if (gstart[mid] <= x) a = mid; else z = mid - 1;
    }
    return a;
  };
  const int64_t RS = (int64_t)p.HKV * 64;
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  // The block's own keys/values (rmsnorm (+RoPE) -> E4M3 / cache scale): row (gi, t, h2), 2 elements per lane,
  // written to the cache and to (kdst, vdst) (byte offset of the row's head within a 128-B row is added here).
  auto new_load = [&](int gi, int t, int h2) {
    NewRaw r;
    const int hg = gi % HG, b = gi / HG, kvh = hg * KH + h2;
    const __nv_bfloat16* row = p.qkv + (int64_t)(b * LV + t) * QKVW;
    r.k = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + kvh) * 64 + 2 * lane);
    r.v = *reinterpret_cast<const __nv_bfloat162*>(row + (p.HQ + p.HKV + kvh) * 64 + 2 * lane);
    r.loc = p.loc[b * LV + t];
    r.invf = ROPE ? p.invf[lane] : 0.f;
    return r;
  };
  // The block's own keys/values (rmsnorm (+RoPE) -> E4M3 / cache scale) of row (gi, t, h2), 2 elements per lane:
  // to the cache and to (kdst, vdst) (+ the head's byte offset), or swizzled into stage (ksw, vsw).
  auto new_math = [&](const NewRaw& r, int gi, int t, int h2, uint32_t kdst, uint32_t vdst, uint32_t ksw, uint32_t vsw, float kscale, float vscale) {
    ws_new_math(p.kc, p.vc, RS, gseq[gi], ROPE, r, gi % HG, t, h2, kdst, vdst, ksw, vsw, kscale, vscale);
  };
  auto new_row = [&](int gi, int t, int h2, uint32_t kdst, uint32_t vdst, uint32_t ksw = 0, uint32_t vsw = 0) {
    const NewRaw r = new_load(gi, t, h2);
    new_math(r, gi, t, h2, kdst, vdst, ksw, vsw, *p.ksc, *p.vsc);
  };
  // Up to two own-block tiles in this CTA's range are built up front by the 10 non-loader warps (cw 0..9).
  auto build_new = [&](int cw) {
    const int g0 = locate(ub);
    int nnew = 0;
    while (nnew < 2 && g0 + nnew < p.NG && gstart[g0 + nnew + 1] - 1 < ue) ++nnew;
    const int per = LV * KH, NCW = WNT / 32 - WS_NLW;
    // Up to 4 rows per warp: all loads first (one round trip), then the math.
    constexpr int MJ = 4;
    NewRaw raw[MJ];
    if (nnew > 0) {
    const float kscale = *p.ksc, vscale = *p.vsc;
    #pragma unroll
    for (int q = 0; q < MJ; ++q) {
      const int job = cw + q * NCW;
      if (job < nnew * per) { const int j = job / per, r = job % per; raw[q] = new_load(g0 + j, r / KH, r % KH); }
    }
    #pragma unroll
    for (int q = 0; q < MJ; ++q) {
      const int job = cw + q * NCW;
      if (job < nnew * per) {
        const int j = job / per, r = job % per, t = r / KH, h2 = r % KH;
        new_math(raw[q], g0 + j, t, h2, sNew + j * 2048 + t * 128, sNew + j * 2048 + 1024 + t * 128, 0, 0, kscale, vscale);
      }
    }
    }
    for (int job = cw + MJ * NCW; job < nnew * per; job += NCW) {
      const int j = job / per, r = job % per;
      new_row(g0 + j, r / KH, r % KH, sNew + j * 2048 + (r / KH) * 128, sNew + j * 2048 + 1024 + (r / KH) * 128);
    }
    __syncwarp();
    if (lane == 0) { mbar_arrive(NEWB(0)); mbar_arrive(NEWB(1)); }
  };

  if (warp >= WS_NLW) build_new(warp - WS_NLW);   // loaders start fetching right away
  if (warp < WS_NLW) {
    // ---------------- loaders: warp lw owns tiles k = lw, lw + NLW, ... (all 64 rows of K and V) ----------------
    const int lw = warp;
    uint32_t dsto[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) dsto[i] = swc((lane >> 3) + 4 * i, lane & 7);
    auto fetch = [&](int x) -> int2 {
      int2 r = make_int2(-1, -1);
      if (x >= ue) return r;
      const int gi = locate(x);
      const int u = x - gstart[gi];
      const int sq = gseq[gi];
      const int lo = WIN ? max(0, sq - WIN + 1) : 0;
      const int pos = lo + u * BN + lane;
      const int* ptb = p.pt + (int64_t)(gi / HG) * p.pt_stride;
      if constexpr (P1) {
        if (pos < sq) r.x = __ldg(ptb + pos);
        if (pos + 32 < sq) r.y = __ldg(ptb + pos + 32);
      } else {
        if (pos < sq) r.x = __ldg(ptb + pos / p.page) * p.page + pos % p.page;
        if (pos + 32 < sq) r.y = __ldg(ptb + (pos + 32) / p.page) * p.page + (pos + 32) % p.page;
      }
      return r;
    };
    auto step = [&](int x, int2 e) {
      const int k = x - ub, s = k & (WNS - 1);
      mbar_wait(EMPTYB(s), ((k / WNS) & 1) ^ 1);
      const int gi = locate(x);
      const int u = x - gstart[gi];
      const int ntl = gstart[gi + 1] - gstart[gi] - 1;
      const uint32_t sk = sStage + s * WSTAGE, sv = sk + 8192;
      const int hg = gi % HG, b = gi / HG;
      if (u < ntl) {
        const uint8_t* kcb = p.kc + hg * KH * 64 + (lane & 7) * 16;
        const uint8_t* vcb = p.vc + hg * KH * 64 + (lane & 7) * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int ent = __shfl_sync(0xffffffff, i < 8 ? e.x : e.y, ((lane >> 3) + 4 * i) & 31);
          const bool ok = ent >= 0;
          const int64_t off = (int64_t)(ok ? ent : 0) * RS;
          cp_async16s(sk + dsto[i], kcb + off, ok);
          cp_async16s(sv + dsto[i], vcb + off, ok);
        }
        cp_arrive_noinc(FULLB(s));
      } else if (gi - locate(ub) < 2) {
        const int j = gi - locate(ub);
        mbar_wait(NEWB(j), 0);
        for (int i = lane; i < LV * 16; i += 32) {
          const int tens = i / (LV * 8), rem = i % (LV * 8), t = rem >> 3, ch = rem & 7;
          const uint4 val = *reinterpret_cast<const uint4*>(smem + (sNew - sb) + j * 2048 + tens * 1024 + t * 128 + ch * 16);
          const uint32_t dst = (tens ? sv : sk) + swc(t, ch);
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
        }
        fence_async_smem();
        mbar_arrive(FULLB(s));
      } else {
        // Fallback (a third own-block tile in this range): built here row by row.
        for (int idx = 0; idx < LV * KH; ++idx) new_row(gi, idx / KH, idx % KH, 0, 0, sk, sv);
        for (int i = lane; i < (BN - LV) * 8; i += 32) {
          const int r = LV + (i >> 3), ch = i & 7;
          sts128z(sk + r * 128 + ch * 16);
          sts128z(sv + r * 128 + ch * 16);
        }
        fence_async_smem();
        mbar_arrive(FULLB(s));
      }
    };
    constexpr int LA = WS_LA;   // page-table lookahead (own tiles)
    int2 ev[LA];
    #pragma unroll
    for (int i = 0; i < LA; ++i) ev[i] = fetch(ub + lw + i * WS_NLW);
    for (int x = ub + lw; x < ue; x += LA * WS_NLW) {
      #pragma unroll
      for (int i = 0; i < LA; ++i) {
        const int xi = x + i * WS_NLW;
        if (xi < ue) { step(xi, ev[i]); ev[i] = fetch(xi + LA * WS_NLW); }
      }
    }
    cp_wait<0>();
  } else if (warp < 4 || warp >= 12) {
    // ---------------- V transposers (warps 2/12: head 0, 3/13: head 1) ----------------
    const int h = WS_NTR == 1 ? 0 : (warp & 1);
    const int g = lane >> 2, cq = lane & 3, mi = lane >> 3, r8 = lane & 7;
    uint32_t srco[8], dsto[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q = j >> 1, dcp = j & 1;
      const int a = 2 * q + (mi & 1), dc = 2 * dcp + (mi >> 1);
      srco[j] = swc(8 * a + r8, 4 * h + dc);
      const int kk = q >> 1, hh = q & 1, ch = 4 * h + 2 * kk + hh;
      dsto[j] = (16 * (2 * dcp) + g) * 128 + ((ch ^ g) << 4) + 4 * cq;   // row n = 16 dc + 8 par + g
    }
    for (int k = 0; k < ntile; ++k) {
      const int s = k & (WNS - 1), v = k & (WNVT - 1);
      mbar_wait(FULLB(s), (k / WNS) & 1);
      mbar_wait(VTEB(v), ((k / WNVT) & 1) ^ 1);
      const uint32_t sv = sStage + s * WSTAGE + 8192, vt = sVT + v * WVT;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(sv + srco[j], r0, r1, r2, r3);
        const uint32_t d = vt + dsto[j];
        sts32(d, prmt(r0, r1, 0x6420));
        sts32(d + 8 * 128, prmt(r0, r1, 0x7531));
        sts32(d + 16 * 128, prmt(r2, r3, 0x6420));
        sts32(d + 24 * 128, prmt(r2, r3, 0x7531));
      }
      if (WS_NTR == 1) {   // one transposer warp: head 1 is head 0's offsets ^ 64 (chunk ^ 4)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t r0, r1, r2, r3;
          ldsm4t(sv + (srco[j] ^ 64), r0, r1, r2, r3);
          const uint32_t d = vt + (dsto[j] ^ 64);
          sts32(d, prmt(r0, r1, 0x6420));
          sts32(d + 8 * 128, prmt(r0, r1, 0x7531));
          sts32(d + 16 * 128, prmt(r2, r3, 0x6420));
          sts32(d + 24 * 128, prmt(r2, r3, 0x7531));
        }
      }
      fence_async_smem();
      mbar_arrive(VTFB(v));
      mbar_arrive(EMPTYB(s));
    }
  } else {
    // ---------------- consumers: warpgroup wg = KV head of the pair ----------------
    const int wg = (warp - 4) >> 2, wq = warp & 3;
    const int g = lane >> 2, cq = lane & 3;
    const float qs = p.qscale * *p.ksc;
    const float iqs = 1.f / qs;
    const uint32_t qs2 = h2u(__float2half2_rn(qs));
    const uint32_t PC_A = h2u(__float2half2_rn(0.22574158f)), PC_B = h2u(__float2half2_rn(-0.66667766f)), PC_C = h2u(__float2half2_rn(1.43449686f));
    const uint64_t kdesc = sdesc(sStage) + ((wg * 64) >> 4);
    const uint64_t vdesc = sdesc(sVT) + ((wg * 64) >> 4);
    const int L = LV;
    const int jA = 2 * wq, jB = 2 * wq + 1;
    const int NCOL = 2 * L * G;
#if WS_PP
    if (wg == 1) named_arrive(1);
#endif
    // Queries of pair gi: rmsnorm (+RoPE) in fp32 -> E4M3 A fragments (rows: token 2wq / 2wq+1, query head g).
    auto prep_q = [&](int gi, uint32_t (&qa)[2][4]) {
      const int sq = gseq[gi], b = gi / HG, hg = gi % HG;
      #pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = 2 * wq + jj;
        float xv[16];
        if (j < L) {
          const int qhd = (hg * KH + wg) * G + g;
          const __nv_bfloat16* qp = p.qkv + (int64_t)(b * L + j) * QKVW + qhd * 64;
          #pragma unroll
          for (int g4 = 0; g4 < 4; ++g4) {
            const uint2 uu = *reinterpret_cast<const uint2*>(qp + 16 * g4 + 4 * cq);
            const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uu);
            #pragma unroll
            for (int i = 0; i < 4; ++i) xv[4 * g4 + i] = __bfloat162float(hh[i]);
          }
        } else {
          #pragma unroll
          for (int i = 0; i < 16; ++i) xv[i] = 0.f;
        }
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) ss += xv[i] * xv[i];
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        const float rinv = rsqrtf(ss / 64.f + EPS);
        if (ROPE) {
          const float pos = (float)(sq + j);
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            float sn, cs;
            const int d0 = 16 * (i >> 1) + 4 * cq + 2 * (i & 1);
            rope_sincos(pos * p.invf[d0 >> 1], &sn, &cs);
            const float e = xv[2 * i], o = xv[2 * i + 1];
            xv[2 * i] = e * cs - o * sn;
            xv[2 * i + 1] = e * sn + o * cs;
          }
        }
        #pragma unroll
        for (int w4 = 0; w4 < 4; ++w4)
          qa[jj][w4] = pack_fp8x4(xv[4 * w4] * rinv, xv[4 * w4 + 1] * rinv, xv[4 * w4 + 2] * rinv, xv[4 * w4 + 3] * rinv);
      }
    };
    int x = ub, gi = locate(ub), k0 = 0;
    uint32_t qn[2][4];
    prep_q(gi, qn);
    while (x < ue) {
      const int xe = min(ue, gstart[gi + 1]);
      const int n = xe - x;
      const int u0 = x - gstart[gi];
      const int ntl = gstart[gi + 1] - gstart[gi] - 1;
      const int sq = gseq[gi], b = gi / HG, hg = gi % HG;
      const int lo = WIN ? max(0, sq - WIN + 1) : 0;
      const int lim0 = sq - WIN + 1;   // window: token j sees positions >= lim0 + j
      uint32_t qa[2][4];
      #pragma unroll
      for (int i = 0; i < 8; ++i) qa[i >> 2][i & 3] = qn[i >> 2][i & 3];
      if (gi + 1 < p.NG && gstart[gi + 1] < ue) prep_q(gi + 1, qn);   // next segment's queries
      float O[36];
      #pragma unroll
      for (int i = 0; i < 36; ++i) O[i] = 0.f;
      // Row state (rows A = token jA, B = token jB): running max m (log2 units), exp offset cc = f16(8 - m),
      // raw-score threshold for the lazy rescale.
      float mA = -200.f, mB = -200.f;
      __half ccA = __float2half_rn(200.f), ccB = ccA;
      uint32_t thr = h2u(__floats2half2_rn((mA + 0.7f) * iqs, (mB + 0.7f) * iqs));
#if WS_OVL
      float S[32], Sn[32];
      uint32_t P[2][4];
      {
        const int s = k0 & (WNS - 1);
        uint64_t d = kdesc + (uint64_t)(s * (WSTAGE >> 4)), d2 = d + 2;
        pin64(d); pin64(d2);
        mbar_wait(FULLB(s), (k0 / WNS) & 1);
        fence_async_smem();
        wg_fence();
        wg_m64n64k32(Sn, qa[0][0], qa[1][0], qa[0][1], qa[1][1], d, 0);
        wg_m64n64k32(Sn, qa[0][2], qa[1][2], qa[0][3], qa[1][3], d2, 1);
        wg_commit();
        wg_wait<0>();
        #pragma unroll
        for (int i2 = 0; i2 < 32; ++i2) fence_f(Sn[i2]);
        if (lane == 0) mbar_arrive(EMPTYB(s));
        wg_commit();   // empty group: every iteration sees [PV(t-1), QK(t+1)] pending at the rescale point
      }
      // Tile t: S = QK(t) (retired) -> issue QK(t+1) -> softmax(t) under it -> PV(t) -> retire QK(t+1).
      for (int i = 0; i < n; ++i) {
        const int kq = k0 + i;
        const bool more = i + 1 < n;
        #pragma unroll
        for (int i2 = 0; i2 < 32; ++i2) S[i2] = Sn[i2];
        {
          const int s1 = (kq + (more ? 1 : 0)) & (WNS - 1);   // last tile: throwaway QK of the same stage
          uint64_t d = kdesc + (uint64_t)(s1 * (WSTAGE >> 4)), d2 = d + 2;
          pin64(d); pin64(d2);
          if (more) mbar_wait(FULLB(s1), ((kq + 1) / WNS) & 1);
          fence_async_smem();
          wg_fence();
          wg_m64n64k32(Sn, qa[0][0], qa[1][0], qa[0][1], qa[1][1], d, 0);
          wg_m64n64k32(Sn, qa[0][2], qa[1][2], qa[0][3], qa[1][3], d2, 1);
          wg_commit();
        }
        const int u = u0 + i;
        const bool newt = u == ntl;
        const int base = lo + u * BN;
        if (newt || base + BN > sq || (WIN && base < lim0 + L - 1)) {
          // valid keys of row j: kn in [lo_j, hi_j) (branch-free)
          const int hiP = sq - base, loA = WIN ? lim0 + jA - base : -1000000, loB = WIN ? lim0 + jB - base : -1000000;
          const int hA = newt ? jA + 1 : hiP, hB = newt ? jB + 1 : hiP;
          const int lA = newt ? 0 : loA, lB = newt ? 0 : loB;
          #pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int kn = nt * 8 + 2 * cq + e;
              S[4 * nt + e] = (kn >= lA && kn < hA) ? S[4 * nt + e] : -INFINITY;
              S[4 * nt + 2 + e] = (kn >= lB && kn < hB) ? S[4 * nt + 2 + e] : -INFINITY;
            }
          }
        }
        uint32_t hA[8], hB[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { hA[nt] = pack_h2(S[4 * nt], S[4 * nt + 1]); hB[nt] = pack_h2(S[4 * nt + 2], S[4 * nt + 3]); }
        uint32_t ta[4], tb[4];
        #pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) { ta[i2] = hmax2u(hA[i2], hA[i2 + 4]); tb[i2] = hmax2u(hB[i2], hB[i2 + 4]); }
        ta[0] = hmax2u(ta[0], ta[2]); ta[1] = hmax2u(ta[1], ta[3]); tb[0] = hmax2u(tb[0], tb[2]); tb[1] = hmax2u(tb[1], tb[3]);
        ta[0] = hmax2u(ta[0], ta[1]); tb[0] = hmax2u(tb[0], tb[1]);
        uint32_t tm = hmax2u(prmt(ta[0], tb[0], 0x5410), prmt(ta[0], tb[0], 0x7632));   // [max A, max B]
        const bool need = !__hble2(u2h(tm), u2h(thr));
        if (__any_sync(0xffffffff, need)) {
          tm = hmax2u(tm, __shfl_xor_sync(0xffffffff, tm, 1));
          tm = hmax2u(tm, __shfl_xor_sync(0xffffffff, tm, 2));
          wg_wait<0>();   // rare: retire everything (PV(t-1) and QK(t+1)) before touching O
          #pragma unroll
          for (int i2 = 0; i2 < 36; ++i2) fence_f(O[i2]);
          #pragma unroll
          for (int i2 = 0; i2 < 32; ++i2) fence_f(Sn[i2]);
          const float2 tf = __half22float2(u2h(tm));
          const float nA = fmaxf(mA, tf.x * qs), nB = fmaxf(mB, tf.y * qs);
          const __half cA = __float2half_rn(-nA), cB = __float2half_rn(-nB);
          const float aA = exp2f(__half2float(cA) - __half2float(ccA)), aB = exp2f(__half2float(cB) - __half2float(ccB));
          #pragma unroll
          for (int nt = 0; nt < 9; ++nt) { O[4 * nt] *= aA; O[4 * nt + 1] *= aA; O[4 * nt + 2] *= aB; O[4 * nt + 3] *= aB; }
          mA = nA; mB = nB; ccA = cA; ccB = cB;
          thr = h2u(__floats2half2_rn((nA + 0.7f) * iqs, (nB + 0.7f) * iqs));
        }
        const uint32_t cA2 = h2u(__half2half2(ccA)), cB2 = h2u(__half2half2(ccB));
        uint32_t eA[8], eB[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          eA[nt] = (h2exp2u(hfma2u(hA[nt], qs2, cA2)) + 0x00400040u) << 1;   // E4M3 of p * 2^8 in bytes 1, 3
          eB[nt] = (h2exp2u(hfma2u(hB[nt], qs2, cB2)) + 0x00400040u) << 1;
        }
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          P[kk][0] = prmt(eA[4 * kk], eA[4 * kk + 1], 0x7531);
          P[kk][1] = prmt(eB[4 * kk], eB[4 * kk + 1], 0x7531);
          P[kk][2] = prmt(eA[4 * kk + 2], eA[4 * kk + 3], 0x7531);
          P[kk][3] = prmt(eB[4 * kk + 2], eB[4 * kk + 3], 0x7531);
        }

        const int v = kq & (WNVT - 1);
        uint64_t vd = vdesc + (uint64_t)(v * (WVT >> 4)), vd2 = vd + 2;
        pin64(vd); pin64(vd2);
        mbar_wait(VTFB(v), (kq / WNVT) & 1);
        if (lane == 0 && i > 0) mbar_arrive(VTEB((kq - 1) & (WNVT - 1)));   // PV(t-1) retired at the rescale point
        wg_fence();
        wg_n72(O, P[0][0], P[0][1], P[0][2], P[0][3], vd);
        wg_n72(O, P[1][0], P[1][1], P[1][2], P[1][3], vd2);
        wg_commit();
        wg_wait<1>();   // retire QK(t+1); PV(t) stays in flight
        #pragma unroll
        for (int i2 = 0; i2 < 32; ++i2) fence_f(Sn[i2]);
        if (lane == 0 && more) mbar_arrive(EMPTYB((kq + 1) & (WNS - 1)));
      }
      wg_wait<0>();
      #pragma unroll
      for (int i2 = 0; i2 < 36; ++i2) fence_f(O[i2]);
      if (lane == 0) mbar_arrive(VTEB((k0 + n - 1) & (WNVT - 1)));
#else
      uint32_t S[16];
      uint32_t Pa[2][4];
      auto qk2 = [&](uint64_t d, uint64_t d2) {
        wg_h64(S, qa[0][0], qa[1][0], qa[0][1], qa[1][1], d, 0);
        wg_h64(S, qa[0][2], qa[1][2], qa[0][3], qa[1][3], d2, 1);
      };
      auto qk = [&](uint64_t d) {
        wg_h64(S, qa[0][0], qa[1][0], qa[0][1], qa[1][1], d, 0);
        wg_h64(S, qa[0][2], qa[1][2], qa[0][3], qa[1][3], d + 2, 1);
      };
      {
        const int s = k0 & (WNS - 1);
        const uint64_t d = kdesc + (uint64_t)(s * (WSTAGE >> 4));
        mbar_wait(FULLB(s), (k0 / WNS) & 1);
        fence_async_smem();
        wg_fence();
        qk(d);
        wg_commit();
        wg_wait<0>();
        #pragma unroll
        for (int i = 0; i < 16; ++i) fence_u(S[i]);
        if (lane == 0) mbar_arrive(EMPTYB(s));
      }
      // Per tile t: softmax(t) (PV(t-1) still in flight) -> retire PV(t-1) -> issue QK(t+1), PV(t) as two
      // groups -> wait for QK(t+1) only. No wgmma input is defined while a wgmma is in flight.
      auto citer = [&](uint32_t (&P)[2][4], int i) {
        const int kq = k0 + i;
        const bool more = i + 1 < n;
#if WS_PP == 2
        named_sync(1 + wg);   // softmax token: the two warpgroups take turns on the MUFU/conversion pipe
#endif
        const int u = u0 + i;
        const bool newt = u == ntl;
        const int base = lo + u * BN;
        if (newt || base + BN > sq || (WIN && base < lim0 + L - 1)) {
          // valid keys of row j: kn in [lo_j, hi_j) (branch-free)
          const int hiP = sq - base, loA = WIN ? lim0 + jA - base : -1000000, loB = WIN ? lim0 + jB - base : -1000000;
          const int hA = newt ? jA + 1 : hiP, hB = newt ? jB + 1 : hiP;
          const int lA = newt ? 0 : loA, lB = newt ? 0 : loB;
          #pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int kn = nt * 8 + 2 * cq + e;
              const uint32_t sh = 16 * e, mk = 0xFFFFu << sh, ninf = 0xFC00u << sh;
              if (!(kn >= lA && kn < hA)) S[2 * nt] = (S[2 * nt] & ~mk) | ninf;
              if (!(kn >= lB && kn < hB)) S[2 * nt + 1] = (S[2 * nt + 1] & ~mk) | ninf;
            }
          }
        }
        uint32_t hA[8], hB[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { hA[nt] = S[2 * nt]; hB[nt] = S[2 * nt + 1]; }
        uint32_t ta[4], tb[4];
        #pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) { ta[i2] = hmax2u(hA[i2], hA[i2 + 4]); tb[i2] = hmax2u(hB[i2], hB[i2 + 4]); }
        ta[0] = hmax2u(ta[0], ta[2]); ta[1] = hmax2u(ta[1], ta[3]); tb[0] = hmax2u(tb[0], tb[2]); tb[1] = hmax2u(tb[1], tb[3]);
        ta[0] = hmax2u(ta[0], ta[1]); tb[0] = hmax2u(tb[0], tb[1]);
        uint32_t tm = hmax2u(prmt(ta[0], tb[0], 0x5410), prmt(ta[0], tb[0], 0x7632));   // [max A, max B]
        const bool need = !__hble2(u2h(tm), u2h(thr));
        if (__any_sync(0xffffffff, need)) {
          tm = hmax2u(tm, __shfl_xor_sync(0xffffffff, tm, 1));
          tm = hmax2u(tm, __shfl_xor_sync(0xffffffff, tm, 2));
          wg_wait<0>();   // PV(t-1) must be done before O is touched
          #pragma unroll
          for (int i2 = 0; i2 < 36; ++i2) fence_f(O[i2]);
          const float2 tf = __half22float2(u2h(tm));
          const float nA = fmaxf(mA, tf.x * qs), nB = fmaxf(mB, tf.y * qs);
          const __half cA = __float2half_rn(-nA - (float)AV_HK), cB = __float2half_rn(-nB - (float)AV_HK);
          const float aA = exp2f(__half2float(cA) - __half2float(ccA)), aB = exp2f(__half2float(cB) - __half2float(ccB));
          #pragma unroll
          for (int nt = 0; nt < 9; ++nt) { O[4 * nt] *= aA; O[4 * nt + 1] *= aA; O[4 * nt + 2] *= aB; O[4 * nt + 3] *= aB; }
          mA = nA; mB = nB; ccA = cA; ccB = cB;
          thr = h2u(__floats2half2_rn((nA + 0.7f + (float)AV_HK) * iqs, (nB + 0.7f + (float)AV_HK) * iqs));

        }
        const uint32_t cA2 = h2u(__half2half2(ccA)), cB2 = h2u(__half2half2(ccB));
        uint32_t eA[8], eB[8];
        // FMA-pipe exp2 for the nt in WS_PMASK: one FFMA gives the f16 bits 1024 (y + 15) of the linear
        // (Schraudolph) 2^y in the low half (magic 1.5 * 2^23), FMNMX flushes y < -15 / masked to 0, and
        // h(w) = 2^(w-1) / w (w = 1 + mantissa, quadratic, 0.7%) corrects the curvature. E4M3 needs only 3 bits.
        const float qs1024 = qs * 1024.f;
        const float kA = 1024.f * (__half2float(ccA) + 15.f) + 12582912.f, kB = 1024.f * (__half2float(ccB) + 15.f) + 12582912.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#ifdef WS_NOEXP
          eA[nt] = (hfma2u(hA[nt], qs2, cA2) + 0x00400040u) << 1;
          eB[nt] = (hfma2u(hB[nt], qs2, cB2) + 0x00400040u) << 1;
#else
          eA[nt] = (h2exp2u(hfma2u(hA[nt], qs2, cA2)) + 0x00400040u) << 1;   // E4M3 of p * 2^8 in bytes 1, 3
          eB[nt] = (h2exp2u(hfma2u(hB[nt], qs2, cB2)) + 0x00400040u) << 1;
#endif
        }
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          P[kk][0] = prmt(eA[4 * kk], eA[4 * kk + 1], 0x7531);
          P[kk][1] = prmt(eB[4 * kk], eB[4 * kk + 1], 0x7531);
          P[kk][2] = prmt(eA[4 * kk + 2], eA[4 * kk + 3], 0x7531);
          P[kk][3] = prmt(eB[4 * kk + 2], eB[4 * kk + 3], 0x7531);
        }
        const int v = kq & (WNVT - 1);
        const int s1 = (kq + 1) & (WNS - 1);
#if WS_PP == 2
        named_arrive(2 - wg);
#endif
        uint64_t vd = vdesc + (uint64_t)(v * (WVT >> 4)), vd2 = vd + 2;
        uint64_t kd = kdesc + (uint64_t)(s1 * (WSTAGE >> 4));
        uint64_t kd2 = kd + 2;
        pin64(vd); pin64(vd2); pin64(kd); pin64(kd2);
        // AV12: V^T(t+1) done implies K(t+1) landed (the transposer waited FULL(t+1)) and V^T(t) done (in order).
        if (more) mbar_wait(VTFB((kq + 1) & (WNVT - 1)), ((kq + 1) / WNVT) & 1);
        else mbar_wait(VTFB(v), (kq / WNVT) & 1);
        wg_wait<0>();   // retire PV(t-1)

        if (lane == 0 && i > 0) mbar_arrive(VTEB((kq - 1) & (WNVT - 1)));
#if WS_PP == 1
        named_sync(1 + wg);   // ping-pong: GEMM issue alternates between the two warpgroups
#endif
        fence_async_smem();
        wg_fence();
        if (more) { qk2(kd, kd2); wg_commit(); }
        wg_n72(O, P[0][0], P[0][1], P[0][2], P[0][3], vd);
        wg_n72(O, P[1][0], P[1][1], P[1][2], P[1][3], vd2);
        wg_commit();
#if WS_PP == 1
        named_arrive(2 - wg);
#endif
        if (more) {
          wg_wait<1>();
          #pragma unroll
          for (int i2 = 0; i2 < 16; ++i2) fence_u(S[i2]);
          if (lane == 0) mbar_arrive(EMPTYB(s1));
        } else {
          wg_wait<0>();
          #pragma unroll
          for (int i2 = 0; i2 < 36; ++i2) fence_f(O[i2]);
          if (lane == 0) mbar_arrive(VTEB(v));
        }
      };
      for (int i = 0; i < n; ++i) citer(Pa, i);
#endif
      // partial (m, l, O) of this pair's columns: O column n <-> d = 16 (n>>4) + 2 (n&7) + ((n>>3)&1)
      const int slot = cta + gi;
      #pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int j = 2 * wq + hi;
        if (j < L) {
          const int col = wg * L * G + j * G + g;
          float* dst = p.po + ((int64_t)slot * NCOL + col) * 64;
          #pragma unroll
          for (int ntp = 0; ntp < 4; ++ntp)
            #pragma unroll
            for (int e = 0; e < 2; ++e)
              *reinterpret_cast<float2*>(dst + 16 * ntp + 4 * cq + 2 * e) = make_float2(O[8 * ntp + 2 * hi + e], O[8 * ntp + 4 + 2 * hi + e]);
          if (cq == 0)
            *reinterpret_cast<float2*>(p.pml + ((int64_t)slot * NCOL + col) * 2) =
                make_float2(-__half2float(hi ? ccB : ccA), O[32 + 2 * hi]);
        }
      }
      k0 += n; x = xe; ++gi;
    }
#if WS_PP
    if (wg == 0) named_sync(1);
#endif
  }
#undef FULLB
#undef EMPTYB
#undef VTFB
#undef VTEB
#undef NEWB
}

__global__ void __launch_bounds__(256) ws_combine(WsP p, int ncta, int wpc) {
  __shared__ float red[8][66];
  __shared__ int sred[3][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gi = blockIdx.x, HG = p.HKV / KH, L = p.L, NCOL = 2 * L * G;
  const int cpb = 8 / wpc;
  const int col = blockIdx.y * cpb + warp / wpc, sub = warp % wpc;
  const bool live = col < NCOL;
  int64_t tok = 0;
  int qh = 0;
  float2 gate = make_float2(0.f, 0.f);
  if (live && sub == 0) {
    const int b = gi / HG, hg = gi % HG;
    const int h2 = col / (L * G), j = (col / G) % L, g = col % G;
    qh = (hg * KH + h2) * G + g;
    tok = (int64_t)b * L + j;
    const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
    const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * QKVW + (p.HQ + 2 * p.HKV) * 64 + qh * 64 + 2 * lane);
    gate = make_float2(1.f / (1.f + __expf(-__bfloat162float(gt.x))), 1.f / (1.f + __expf(-__bfloat162float(gt.y))));
  }
  // The same work split as ws_kernel: this pair's units and the CTAs that covered them.
  int tot = 0, before = 0, mine = 0;
  for (int t = threadIdx.x; t < p.NG; t += 256) {
    const int un = ws_units(p, p.seq[t / HG]);
    tot += un;
    if (t < gi) before += un;
    if (t == gi) mine = un;
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1) {
    tot += __shfl_xor_sync(0xffffffff, tot, off);
    before += __shfl_xor_sync(0xffffffff, before, off);
    mine += __shfl_xor_sync(0xffffffff, mine, off);
  }
  if (lane == 0) { sred[0][warp] = tot; sred[1][warp] = before; sred[2][warp] = mine; }
  __syncthreads();
  tot = before = mine = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) { tot += sred[0][w]; before += sred[1][w]; mine += sred[2][w]; }
  const int NC = min(ncta, tot);
  const int cf = (int)(((int64_t)(before + 1) * NC - 1) / tot);
  const int cl = (int)(((int64_t)(before + mine) * NC - 1) / tot);
  const int S = cl - cf + 1;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float o0 = 0.f, o1 = 0.f, l = 0.f, mx = -1e30f;
  if (live) {
    const int64_t cb = (int64_t)(cf + gi) * NCOL + col;
    for (int i0 = sub; i0 < S; i0 += 8 * wpc) {
      float2 ml[8], ov[8];
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int i = i0 + u * wpc;
        if (i < S) {
          const int64_t e = cb + (int64_t)i * NCOL;
          ml[u] = __ldcg(reinterpret_cast<const float2*>(p.pml + e * 2));
          ov[u] = __ldcg(reinterpret_cast<const float2*>(p.po + e * 64 + 2 * lane));
        } else {
          ml[u] = make_float2(-1e30f, 0.f); ov[u] = make_float2(0.f, 0.f);
        }
      }
      float bm = mx;
      #pragma unroll
      for (int u = 0; u < 8; ++u) bm = fmaxf(bm, ml[u].x);
      const float sc = exp2f(mx - bm);
      l *= sc; o0 *= sc; o1 *= sc;
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float w = exp2f(ml[u].x - bm);
        l += w * ml[u].y; o0 += w * ov[u].x; o1 += w * ov[u].y;
      }
      mx = bm;
    }
  }
  if (wpc > 1) {
    red[warp][2 * lane] = o0; red[warp][2 * lane + 1] = o1;
    if (lane == 0) { red[warp][64] = l; red[warp][65] = mx; }
    __syncthreads();
    if (sub != 0) return;
    float m2 = mx;
    for (int w = 1; w < wpc; ++w) m2 = fmaxf(m2, red[warp + w][65]);
    const float s0 = exp2f(mx - m2);
    o0 *= s0; o1 *= s0; l *= s0;
    for (int w = 1; w < wpc; ++w) {
      const float sw = exp2f(red[warp + w][65] - m2);
      o0 += sw * red[warp + w][2 * lane]; o1 += sw * red[warp + w][2 * lane + 1]; l += sw * red[warp + w][64];
    }
  }
  if (live) {
    const float inv = *p.vsc / l;
    o0 *= inv; o1 *= inv;
    float ss = o0 * o0 + o1 * o1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = rsqrtf(ss / 64.f + EPS);
    *reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * rr * gate.x, o1 * rr * gate.y);
  }
}

template <bool P1, int SP>
void launch_ws_t(const WsP& p, int ncta, int wpc) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(ws_kernel<P1, SP>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    init = true;
  }
  const int smem = 1024 + WNS * WSTAGE + WNVT * WVT + 4096 + 8 * (2 * WNS + 2 * WNVT + 2) + 8 * (p.NG + 1);
  TORCH_CHECK(smem <= 227 * 1024, "too many KV-head groups");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  ws_kernel<P1, SP><<<ncta, WNT, smem, stream>>>(p);
  const int cpb = 8 / wpc;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.NG, (2 * p.L * G + cpb - 1) / cpb);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, ws_combine, p, ncta, wpc);
}

void launch_ws(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
               torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
               int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
               int64_t ncta, double qscale, int64_t wpc, int64_t dbg) {
  WsP p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>(); p.seq = seq.data_ptr<int>(); p.loc = loc.data_ptr<int64_t>();
  p.ksc = ksc.data_ptr<float>(); p.vsc = vsc.data_ptr<float>(); p.invf = invf.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.po = po.data_ptr<float>(); p.pml = pml.data_ptr<float>();
  p.pt_stride = pt.stride(0); p.page = page; p.window = window; p.HQ = HQ; p.HKV = HKV; p.rope = rope;
  p.L = L; p.NG = B * (HKV / KH);
  p.qscale = (float)qscale;
  p.dbg = (int)(dbg & 255); p.dbgcta = (int)(dbg >> 8);
  if (page == 1 && L == 8 && !rope && window == 0) launch_ws_t<true, 1>(p, ncta, wpc);
  else if (page == 1) launch_ws_t<true, 0>(p, ncta, wpc);
  else launch_ws_t<false, 0>(p, ncta, wpc);
}
"""

WS_CPP = """
void launch_ws(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
               torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
               int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
               int64_t ncta, double qscale, int64_t wpc, int64_t dbg);
"""

_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = load_inline("muse_pvv4_v7", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["launch", "occupancy"],
                           extra_cflags=["-fvisibility=hidden"], extra_cuda_cflags=["-Xcompiler", "-fvisibility=hidden", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                           verbose=False)
    return _MOD


_WSMOD = None
OVERRIDE = {}
WS_MIN_GROUPS = 8


def _wsmod():
    global _WSMOD
    if _WSMOD is None:
        d36 = ",".join(f"%{i}" for i in range(36))
        o36 = ", ".join(f'"+f"(d[{i}])' for i in range(36))
        _WSMOD = load_inline("muse_pvv4_ws", cpp_sources=WS_CPP,
                             cuda_sources=WS_SRC.replace("@@D36@@", d36).replace("@@O36@@", o36),
                             functions=["launch_ws"],
                             extra_cflags=["-fvisibility=hidden"], extra_cuda_cflags=["-Xcompiler", "-fvisibility=hidden", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                             verbose=False)
    return _WSMOD


LOG2E = 1.4426950408889634
_INVF = {}
_NSM = {}
_OCC = {}


def _inv_freq(theta, d, device):
    key = (theta, d, device)
    if key not in _INVF:
        if theta:
            _INVF[key] = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        else:
            _INVF[key] = torch.zeros(d // 2, dtype=torch.float, device=device)
    return _INVF[key]


_CNT = {}


def _counters(n, device):
    """Self-resetting arrival counters for the in-kernel merge (the last CTA zeroes its slot)."""
    buf = _CNT.get(device)
    if buf is None or buf.numel() < n:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(n, dtype=torch.int32, device=device)
        buf = _CNT[device] = torch.zeros(max(n, 4096), dtype=torch.int32, device=device)
    return buf


AW3_MRG = True
AW3_MRGBIG = True
_MCNT = {}


def _mcounters(groups, n, device):
    """AW3: monotonic arrival counters of the in-kernel merge, one buffer per (groups, CTAs per group): never reset."""
    key = (groups, n, device)
    buf = _MCNT.get(key)
    if buf is None:
        buf = torch.zeros(max(groups, 1024), dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _MCNT[key] = buf
    return buf


def _slots(length, ns, device):
    """CTAs that fit on the GPU at once."""
    key = (length, ns, device)
    if key not in _OCC:
        if device not in _NSM:
            _NSM[device] = torch.cuda.get_device_properties(device).multi_processor_count
        _OCC[key] = max(1, _mod().occupancy(length, ns)) * _NSM[device]
    return _OCC[key]


def _stages(length):
    return 2


def _splits(cfg, max_tokens, slots, nsm=None):
    """Past-key splits per (request, KV-head pair), from shapes only: as many as fit in one wave of
    CTAs (sliding layers keep a slot for the new-token CTA, whose work is tiny on full layers), at
    least `min_chunk` keys each, then evened out so every split gets the same number of 64-key
    tiles."""
    groups = cfg["batch"] * cfg["num_kv_heads"] // 2
    window = cfg["window"]
    span = min(window, max_tokens) if window else max_tokens
    min_chunk = 128 if window else 256
    reserve = 1 if window else 0
    cap = slots
    if window and cfg["q_len"] > 1 and nsm:
        # Verify on a window layer is latency-bound: two CTAs sharing an SM run at about half speed and the
        # combine grows with the split count, so keep at most one CTA per SM (AX2).
        cap = nsm
    budget = max(1, min(cap // groups - reserve, math.ceil(span / min_chunk), 256))
    if window and cfg["q_len"] > 1 and nsm and budget <= AXV2:
        # AX: with <= 4 CTAs per group at one per SM, each CTA runs a long serial tile chain; two CTAs per SM
        # (the kernel's occupancy) halve the chain and the SM overlaps them.
        budget = max(1, min(2 * nsm // groups - reserve, math.ceil(span / min_chunk), 256))
    tiles = math.ceil(span / 64)
    return math.ceil(tiles / math.ceil(tiles / budget))


# ---- batch-1 latency path (AB nodes): spliced into a copy of submission.py by attn_b1_build.py ----
# Window layers, small batches. One kernel, no combine launch: a thread-block cluster of C CTAs per (request,
# KV-head pair, block token j) attends key positions [max(0, seq + j + 1 - window), seq + j], split from the
# end into C ranges of <= 128 keys, so the block's own (new) keys always land in the cluster's last CTA. A CTA
# loads its whole range at once (one cp.async wave), builds the new keys/values straight into the same tile
# (rmsnorm, RoPE, E4M3; token j's row also goes to the cache), and its 16 warps each attend one 16-key chunk of
# one KV head (swap-AB mma.sync, f16 bit-trick FP8 -> f16, one softmax pass, no rescaling chain). The 8 chunk
# partials of each output column are merged in shared memory, pushed with st.async to the column's owner CTA
# in the cluster (mbarrier complete_tx), and the owner merges the C partials and applies the gated rmsnorm.
# Latency notes (H200, cold L2 as the judge times it): the L2 flush also evicts this kernel's code, and every
# instruction-cache miss then costs DRAM latency, so the code on the critical path is kept short and shared by
# all warps (one chunk per warp, rolled merge loops); every load that does not depend on seq_lens is issued
# at t = 0.
B1_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#ifndef AL_Z
#define AL_Z 1
#endif
#ifndef AL_PF
#define AL_PF 1
#endif
#ifndef AL_CM
#define AL_CM 1
#endif
#ifndef AL_QF8
#define AL_QF8 1
#endif
#define QF8S 16.f
#ifndef AL_FX
#define AL_FX 1
#endif
#ifndef AL_MB
#define AL_MB 1
#endif
#ifndef AL_TR
#define AL_TR 1
#endif
#ifndef AL_PRO
#define AL_PRO 1
#endif
#ifndef AL_FM
#define AL_FM 1
#endif
#ifndef AL_FF
#define AL_FF 1
#endif
#ifndef AL_FPF
#define AL_FPF 1
#endif
#ifndef AL_VHW
#define AL_VHW 1
#endif
#ifndef AL_OL
#define AL_OL 1
#endif
#ifndef AL_OM
#define AL_OM 1
#endif

struct B1P {
  const __nv_bfloat16* qkv; uint8_t* kc; uint8_t* vc; const int* pt; const int* seq; const int64_t* loc;
  const float* ksc; const float* vsc; const float* invf; __nv_bfloat16* out;
  int pt_stride, page, window, HQ, HKV, L, rope, pfn;
  float qscale;
};

#define RB 128
#define ROWS 128      // keys per CTA (16 warps x 16-key chunks... 8 chunks x 2 KV heads)
#define NCOL 16
#define NW 16
#define WOS 68      // warp-partial column stride (floats): padding against bank conflicts
#define RSLOTS 32     // owner receive slots: ceil(16 / C) local columns x C sources <= 31
#define EPS 1e-5f
#define F8SCALE 256.f
#define B1PROF 0
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#if B1PROF
#define PS(i) if (prof) pc[i] = clk();
#else
#define PS(i)
#endif

__device__ __forceinline__ void cp_async16z(uint32_t d, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async16s(uint32_t d, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}
__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t f8pair(uint32_t w, int odd) {
  if (odd) return (w & 0x80008000u) | ((w >> 1) & 0x3f803f80u);
  return ((w << 8) & 0x80008000u) | ((w << 7) & 0x3f803f80u);
}
__device__ __forceinline__ void f8x16(const uint4 v, uint32_t (&h)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int p = 0; p < 8; ++p) h[p] = f8pair(w[p >> 1], p & 1);
}
__host__ __device__ constexpr int pbyte(int p, int e) { return 4 * (p >> 1) + (p & 1) + 2 * e; }
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void rope_sincos(float a, float* sn, float* cs) {
  const double ad = (double)a;
  const double k = rint(ad * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, ad);
  __sincosf(r, sn, cs);
}
__device__ __forceinline__ int swz(int row, int chunk) { return row * RB + ((chunk ^ (((row & 1) << 2) | ((row >> 1) & 3))) << 4); }
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
// Loads pinned at their program point (volatile): the compiler otherwise sinks t = 0 loads to their first use,
// after the dependent seq -> page-table chain, which puts a DRAM round trip on the critical path.
__device__ __forceinline__ uint4 ldv4(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
__device__ __forceinline__ uint32_t ldv1(const void* a) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ uint64_t ldv8(const void* a) {
  uint64_t v;
  asm volatile("ld.global.nc.u64 %0, [%1];\n" : "=l"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ float u2f(uint32_t x) { return __uint_as_float(x); }
__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t x) { return *reinterpret_cast<__nv_bfloat162*>(&x); }
__device__ __forceinline__ long long clk() { long long t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async2(uint32_t raddr, float a, float b, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rmbar) : "memory");
}
template <int N> __device__ __forceinline__ float tmax(const float2* m) {
  if constexpr (N == 1) return m[0].x;
  else return fmaxf(tmax<N / 2>(m), tmax<N / 2>(m + N / 2));
}
#if AL_FM
__device__ __forceinline__ float frcpa(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float frsqa(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float sigm(float x) {
  float e; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * x)); return frcpa(1.f + e);
}
#else
__device__ __forceinline__ float frcpa(float x) { return __frcp_rn(x); }
__device__ __forceinline__ float frsqa(float x) { return rsqrtf(x); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
#endif
// hardware FP8 -> f16 for the mma fragment byte pairs {0,2} / {1,3} of each word (exact values, no 2^-8 scale)
__device__ __forceinline__ void f8x16hw(const uint4 v, uint32_t (&h)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t t = __byte_perm(w[q], 0, 0x3120);
    uint32_t lo, hi;
    asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(t));
    h[2 * q] = lo; h[2 * q + 1] = hi;
  }
}
__device__ __forceinline__ float ex2f(float x) {
#if AL_FX
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return exp2f(x);
#endif
}
__device__ __forceinline__ void mbar_wait_cta(uint32_t mbar) {
  for (int it = 0;; ++it) {
    uint32_t done;
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(mbar), "r"(0) : "memory");
    if (done) break;
    if (it > (1 << 22)) __trap();   // bounded: never spin forever on a shared GPU
  }
}
__device__ __forceinline__ void mbar_wait0(uint32_t mbar) {
  for (int it = 0;; ++it) {
    uint32_t done;
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(mbar), "r"(0) : "memory");
    if (done) break;
    if (it > (1 << 22)) __trap();   // bounded: never spin forever on a shared GPU
  }
}

#ifndef ALPROF
#define ALPROF 0
#endif
#if ALPROF
// probe build only (tools/al/tl.py): thread 0 of every CTA stamps clock64 at each point; slot 0 / 15 = globaltimer.
#define ALSLOT (dbg + 64 + (((uint64_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 64)
#define AP0 unsigned long long* const alslot_ = ALSLOT; if (threadIdx.x == 0) { alslot_[0] = gtime(); alslot_[16] = clk(); }
#define AP(i) if (threadIdx.x == 0) { alslot_[16 + (i)] = clk(); }
#define APD(i, v) if (threadIdx.x == 0) { if ((v) == -123456789) asm volatile("trap;"); alslot_[16 + (i)] = clk(); }
#define APEND if (threadIdx.x == 0) { alslot_[63] = clk(); alslot_[15] = gtime(); alslot_[14] = blockIdx.x; unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); alslot_[13] = sm; }
__global__ void al_stamp_k(unsigned long long* t, int k) { unsigned long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); t[k] = v; }
void al_stamp(torch::Tensor t, int64_t k) { al_stamp_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)t.data_ptr(), (int)k); }
#else
#define AP0
#define AP(i)
#define APD(i, v)
#define APEND
#endif
// KHN = 2: 16 warps' partials; KHN = 1: 8 (smaller smem -> more resident clusters).
#define B1_SMEM_K(KHN) B1_SMEM_KN(KHN, 1)
#define B1_NWK(KHN, NCH) (((KHN) == 2 || (NCH) > 1) ? 16 : 8)
#define B1_NWKC(KHN, NCH, CPW) ((CPW) >= 2 ? 4 : B1_NWK(KHN, NCH))
#define B1_SMEM_KNC(KHN, NCH, CPW) (2 * B1_TB(KHN, NCH) + (B1_NWKC(KHN, NCH, CPW) * 8 * WOS + B1_NWKC(KHN, NCH, CPW) * 8 * 2 + RSLOTS * 64 + RSLOTS * 2) * 4 + 16 + NCOL * 32 * 4 + 1024)
#define B1_TB(KHN, NCH) (((KHN) == 1 && (NCH) > 1 ? 64 : 128) * 128 * (NCH))
#define B1_SMEM_KN(KHN, NCH) (2 * B1_TB(KHN, NCH) + (B1_NWK(KHN, NCH) * 8 * WOS + B1_NWK(KHN, NCH) * 8 * 2 + RSLOTS * 64 + RSLOTS * 2) * 4 + 16 + NCOL * 32 * 4 + 1024)
constexpr int B1_SMEM = 2 * ROWS * RB + (NW * 8 * WOS + NW * 8 * 2 + RSLOTS * 64 + RSLOTS * 2) * 4 + 16 + NCOL * 32 * 4 + 1024;

// KHN = KV heads per CTA: 2 (16 warps, both heads of a 128-byte cache row) or 1 (8 warps, one head: decode, so the
// window's work spreads over twice as many SMs).
// KHN 1 / NCH 1 (batch-1 window decode + verify): <= 80 registers, so 3 CTAs fit per SM (verify needs 16 resident clusters)
// CPW = 16-key chunks per warp (>= 2: 4 warps per CTA, KHN 1, CPW = 2 NCH).
template <bool P1, int KHN, int NCH, int CPW = 1>
__global__ void __launch_bounds__(B1_NWKC(KHN, NCH, CPW) * 32, CPW >= 4 ? 4 : ((KHN == 1 && NCH == 1) ? 3 : 1)) b1_kernel(B1P p, unsigned long long* dbg) {
  constexpr int RW = 128 * NCH;   // keys per CTA: NCH 128-key slabs, each warp one 16-key chunk per slab
  constexpr int NWK = B1_NWKC(KHN, NCH, CPW);        // warps
  static_assert(CPW == 1 || (KHN == 1 && CPW == 2 * NCH), "CPW >= 2: one head, 4 warps x CPW chunks");
  constexpr int XPW = CPW >= 2 ? 2 : 1;   // query heads / new rows / merge columns per warp
  constexpr bool PK = KHN == 1 && NCH > 1;           // one KV head: two keys' 64-byte halves per 128-byte smem row
  constexpr int TB = B1_TB(KHN, NCH);
  constexpr int SPW = (KHN == 1 && NWK == 16) ? 2 : 1;   // slab stride per warp (16 warps on one head: 2 slab sets)
  constexpr int NP = KHN == 2 ? 8 : NWK;             // warp partials per output column
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* sK = smem;                                     // [ROWS][128 B]: both KV heads of one key per row
  uint8_t* sV = smem + TB;
  float* wo = reinterpret_cast<float*>(smem + 2 * TB);   // warp partials [warp][8 query heads][64]
  float* wml = wo + NWK * 8 * WOS;                                // [warp][8][2] (m, l)
  float* ro = wml + NWK * 8 * 2;                                 // owner receive slots [RSLOTS][64]
  float* rml = ro + RSLOTS * 64;                                // [RSLOTS][2]
  uint64_t* rbar = reinterpret_cast<uint64_t*>(rml + RSLOTS * 2);
  uint32_t* sQ = reinterpret_cast<uint32_t*>(rml + RSLOTS * 2 + 4);   // [16 heads][32 f16 pairs]

#if AL_Z
  const int seq = (int)ldv1(p.seq + blockIdx.z);   // first: the head of the dependent chain (grid z = request)
#else
  const int seq = (int)ldv1(p.seq + blockIdx.y / p.L / (p.HKV / KHN));   // first: the head of the dependent chain
#endif
  const int C = gridDim.x, rank = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int L = p.L, j = blockIdx.y % L, bh = blockIdx.y / L;
#if AL_Z
  const int NKV = p.HKV / KHN, kvb = bh * KHN, b = blockIdx.z;   // first KV head of this CTA
#else
  const int NKV = p.HKV / KHN, kvb = (bh % NKV) * KHN, b = bh / NKV;   // first KV head of this CTA
#endif
#if AL_PF
  // Batch 1: the page-table row (its full shape-sized extent: seq is not known yet) goes to L2 while seq loads,
  // so the dependent page-table hop below hits L2 instead of DRAM.
  if (p.pfn > 0) {
    const int nct = gridDim.x * gridDim.y, gi = blockIdx.y * gridDim.x + blockIdx.x;
    for (int e = (gi * (NWK * 32) + tid) * 32; e < p.pfn; e += nct * NWK * 32 * 32)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.pt + e));
  }
#endif
  const int hg = kvb >> 1;                                              // 128-byte cache row (KV pair)
  const int hk = KHN == 2 ? (warp & 1) : (kvb & 1), ch = KHN == 2 ? (warp >> 1) : (warp & 7);
  const int slab0 = SPW == 2 ? (warp >> 3) : 0;
  const int r = lane >> 2, c = lane & 3;
  const int qb = kvb * 8, ncol = 8 * KHN;                               // first query head, output columns
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const int64_t RS = (int64_t)p.HKV * 64;
  const int tok = b * L + j;
  const bool last = rank == C - 1;
  AP0

  // ---- t = 0: every load that does not depend on seq ----
  // Query head qb + warp, dims 2 lane, 2 lane + 1 (each warp prepares one head; shared through smem).
  const __nv_bfloat162 qraw = u2b(ldv1(p.qkv + (int64_t)tok * QKVW + (qb + (warp & (ncol - 1))) * 64 + 2 * lane));
  const __nv_bfloat162 qraw2 = CPW >= 2 ? u2b(ldv1(p.qkv + (int64_t)tok * QKVW + (qb + warp + 4) * 64 + 2 * lane)) : qraw;
  const float qinvf = p.rope ? u2f(ldv1(p.invf + lane)) : 0.f;
  const float kscale = u2f(ldv1(p.ksc)), vscale = u2f(ldv1(p.vsc));
  const int nown = (ncol - rank + C - 1) / C;        // output columns this CTA finalizes: fc = lc * C + rank
  const int fc = warp * C + rank;
  __nv_bfloat162 graw = __float2bfloat162_rn(0.f);
  if (warp < nown) graw = u2b(ldv1(p.qkv + (int64_t)tok * QKVW + (p.HQ + 2 * p.HKV) * 64 + (qb + fc) * 64 + 2 * lane));
  // New rows (last CTA): warp w < 2 (j + 1) builds token w >> 1, KV head w & 1.
  const int nh = KHN == 2 ? warp & 1 : (kvb & 1);   // row half
  bool newrowa[XPW];
  int nta[XPW];
  __nv_bfloat162 nka[XPW], nva[XPW];
  int64_t nloca[XPW];
  #pragma unroll
  for (int ni = 0; ni < XPW; ++ni) {
    nta[ni] = (KHN == 2 ? warp >> 1 : warp) + 4 * ni;   // token
    newrowa[ni] = last && (CPW >= 2 ? nta[ni] <= j : warp < KHN * (j + 1));
    nka[ni] = __float2bfloat162_rn(0.f); nva[ni] = nka[ni]; nloca[ni] = 0;
    if (newrowa[ni]) {
      const __nv_bfloat16* row = p.qkv + (int64_t)(b * L + nta[ni]) * QKVW + (p.HQ + hg * 2 + nh) * 64 + 2 * lane;
      nka[ni] = u2b(ldv1(row));
      nva[ni] = u2b(ldv1(row + p.HKV * 64));
      if (nta[ni] == j) nloca[ni] = (int64_t)ldv8(p.loc + tok);
    }
  }
  // Receive mbarrier armed with every owned slot's bytes; the cluster barrier (arrive now, wait before the
  // push) makes sure every CTA has armed its own before anyone pushes.
  const uint32_t rbar_a = smem_u32(rbar);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(rbar_a), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(rbar_a), "r"(nown * C * 264) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // ---- key range: rows [0, nvalid) are positions start + row; rows < npast come from the cache ----
  APD(1, seq)
  const int hi = seq + j + 1;
  const int lo = p.window ? max(0, hi - p.window) : 0;
#if AL_PRO
  const int span = ((C == 16 ? (hi - lo + 15) >> 4 : (hi - lo + C - 1) / C) + 63) & ~63;
#else
  const int span = (((hi - lo + C - 1) / C) + 63) & ~63;
#endif
  const int rend = hi - (C - 1 - rank) * span;
  const int start = max(lo, rend - span);
  const int nvalid = rend - start;                    // <= 0: empty CTA
  const int npast = min(rend, seq) - start;
  {
    constexpr int RPP = NWK * 32 / (KHN == 2 ? 8 : 4), NPASS = RW / RPP;   // rows per pass
    const int lr = KHN == 2 ? tid >> 3 : tid >> 2, lch = KHN == 2 ? tid & 7 : (tid & 3) + 4 * hk;
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#if AL_PRO
    uint32_t dk[NPASS];
    #pragma unroll
    for (int i = 0; i < NPASS; ++i) {
      const int row = lr + RPP * i;
      dk[i] = smem_u32(sK) + (PK ? swz(row >> 1, ((row & 1) << 2) | (tid & 3)) : swz(row, lch));
    }
    const uint8_t* kcb0 = p.kc + hg * 128 + lch * 16;
    const uint8_t* vcb0 = p.vc + hg * 128 + lch * 16;
#endif
    int pg[NPASS];
    #pragma unroll
    for (int i = 0; i < NPASS; ++i) {
      const int row = lr + RPP * i, pos = start + row;
      pg[i] = -1;
      if (row < npast) pg[i] = P1 ? __ldg(ptb + pos) : __ldg(ptb + pos / p.page) * p.page + pos % p.page;
    }
    APD(2, pg[0])
#if AL_PRO
    #pragma unroll
    for (int i = 0; i < NPASS; ++i) {
      const int row = lr + RPP * i;
      if (row < npast || row >= nvalid) cp_async16z(dk[i], kcb0 + (int64_t)max(pg[i], 0) * RS, pg[i] >= 0 ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    #pragma unroll
    for (int i = 0; i < NPASS; ++i) {
      const int row = lr + RPP * i;
      if (row < npast || row >= nvalid) cp_async16z(dk[i] + TB, vcb0 + (int64_t)max(pg[i], 0) * RS, pg[i] >= 0 ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
#else
    const uint8_t* kcb = p.kc + hg * 128 + lch * 16;
    const uint8_t* vcb = p.vc + hg * 128 + lch * 16;
    #pragma unroll
    for (int i = 0; i < NPASS; ++i) {
      const int row = lr + RPP * i;
      const uint32_t d = smem_u32(sK) + (PK ? swz(row >> 1, ((row & 1) << 2) | (tid & 3)) : swz(row, lch));
      if (pg[i] >= 0) cp_async16s(d, kcb + (int64_t)pg[i] * RS);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    #pragma unroll
    for (int i = 0; i < NPASS; ++i) {
      const int row = lr + RPP * i;
      const uint32_t d = smem_u32(sV) + (PK ? swz(row >> 1, ((row & 1) << 2) | (tid & 3)) : swz(row, lch));
      if (pg[i] >= 0) cp_async16s(d, vcb + (int64_t)pg[i] * RS);
    }
    asm volatile("cp.async.commit_group;\n" ::);
#endif
  }
  AP(3)

  // ---- queries (while the rows load): warp w = query head w: rmsnorm (+RoPE) in fp32 -> f16 -> smem ----
  #pragma unroll
  for (int qi = 0; qi < XPW; ++qi) {
    const __nv_bfloat162 qrw = qi ? qraw2 : qraw;
    const int qw = warp + 4 * qi;   // query head prepared by this warp
    float x0 = __bfloat162float(qrw.x), x1 = __bfloat162float(qrw.y);
    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rinv = frsqa(ss * (1.f / 64.f) + EPS);
    if (p.rope) {
      float sn, cs;
      rope_sincos((float)(seq + j) * qinvf, &sn, &cs);
      const float e = x0, o = x1;
      x0 = e * cs - o * sn;
      x1 = e * sn + o * cs;
    }
#if AL_QF8
    if (qw < ncol) reinterpret_cast<__nv_fp8x2_storage_t*>(sQ)[qw * 32 + lane] =
        __nv_cvt_float2_to_fp8x2(make_float2(x0 * rinv * QF8S, x1 * rinv * QF8S), __NV_SATFINITE, __NV_E4M3);
#else
    if (qw < ncol) sQ[qw * 32 + lane] = pack_h2(x0 * rinv, x1 * rinv);
#endif
  }

  AP(4)
  // ---- the block's own key/value rows, straight into the tile (+ token j's row into the cache) ----
  #pragma unroll
  for (int ni = 0; ni < XPW; ++ni) if (newrowa[ni]) {
    const int nt = nta[ni];
    const __nv_bfloat162 nk = nka[ni], nv = nva[ni];
    const int64_t nloc = nloca[ni];
    float k0 = __bfloat162float(nk.x), k1 = __bfloat162float(nk.y);
    float ss = k0 * k0 + k1 * k1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rinv = frsqa(ss * (1.f / 64.f) + EPS);
    if (p.rope) {
      float sn, cs;
      rope_sincos((float)(seq + nt) * qinvf, &sn, &cs);
      const float e = k0, o = k1;
      k0 = e * cs - o * sn;
      k1 = e * sn + o * cs;
    }
    k0 *= rinv; k1 *= rinv;
    const float rk = frcpa(kscale), rv = frcpa(vscale);
    const __nv_fp8x2_storage_t kq = __nv_cvt_float2_to_fp8x2(make_float2(k0 * rk, k1 * rk), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t vq = __nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(nv.x) * rv, __bfloat162float(nv.y) * rv), __NV_SATFINITE, __NV_E4M3);
    const int byte = nh * 64 + 2 * lane, nrow = seq + nt - start;
    const int so = (PK ? swz(nrow >> 1, ((nrow & 1) << 2) | ((byte >> 4) & 3)) : swz(nrow, byte >> 4)) + (byte & 15);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + so) = kq;
    *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + so) = vq;
    if (nt == j) {
      const int64_t go = nloc * RS + hg * 128 + byte;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.kc + go) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.vc + go) = vq;
    }
  }
  AP(5)
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
  __syncthreads();
  AP(6)

  // ---- one 16-key chunk (rows 16 ch ..) of KV head hk: S^T = K Q^T, softmax, O^T = V^T P^T ----
  // B fragments: pair p of thread c = d 16 c + pbyte(p, 0..1) of query head hk * 8 + r.
#if AL_QF8
  uint4 qf;
  {
    const int qr = (KHN == 2 ? hk * 8 : 0) + r;
    qf = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(sQ) + qr * 64 + 16 * c);
  }
#else
  uint32_t qh[8];
  {
    const int qr = (KHN == 2 ? hk * 8 : 0) + r;
    const uint4 w0 = *reinterpret_cast<const uint4*>(sQ + qr * 32 + 8 * c);
    const uint4 w1 = *reinterpret_cast<const uint4*>(sQ + qr * 32 + 8 * c + 4);
    const uint32_t W[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    #pragma unroll
    for (int pp = 0; pp < 8; ++pp) qh[pp] = __byte_perm(W[2 * (pp >> 1)], W[2 * (pp >> 1) + 1], (pp & 1) ? 0x7632 : 0x5410);
  }
#endif
  float o[4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  {
    const int chunk = KHN == 2 ? hk * 4 + c : c;
#if AL_QF8
    const float qscale = p.qscale * kscale * (1.f / QF8S);
#else
    const float qscale = p.qscale * kscale * F8SCALE;
#endif
    constexpr int NS = CPW >= 2 ? CPW : NCH / SPW;
    auto ko = [&](int row) { return PK ? swz(row >> 1, ((row & 1) << 2) | chunk) : swz(row, KHN == 2 ? chunk : chunk + 4 * hk); };
    float x[NS][4];
    #pragma unroll
    for (int ii = 0; ii < NS; ++ii) {
      const int ra = (CPW >= 2 ? (warp + 4 * ii) * 16 : 128 * (slab0 + SPW * ii) + ch * 16) + r, rb = ra + 8;
      float s[4] = {0.f, 0.f, 0.f, 0.f}, s2[4] = {0.f, 0.f, 0.f, 0.f};
#if AL_QF8
      // thread (r, c) holds bytes d = 16c .. 16c + 15 of key rows ra, rb: k32 block 0 = d {16c..+3 | 16c+4..+7},
      // block 1 = d {16c+8..+11 | 16c+12..+15}; the query fragment qf uses the same permutation of d.
      const uint4 ku = *reinterpret_cast<const uint4*>(sK + ko(ra));
      const uint4 kw = *reinterpret_cast<const uint4*>(sK + ko(rb));
      mma8(s, ku.x, kw.x, ku.y, kw.y, qf.x, qf.y);
      mma8(s2, ku.z, kw.z, ku.w, kw.w, qf.z, qf.w);
#else
      uint32_t ka[8], kb[8];
      f8x16(*reinterpret_cast<const uint4*>(sK + ko(ra)), ka);
      f8x16(*reinterpret_cast<const uint4*>(sK + ko(rb)), kb);
      mma16(s, ka[0], kb[0], ka[1], kb[1], qh[0], qh[1]);
      mma16(s2, ka[2], kb[2], ka[3], kb[3], qh[2], qh[3]);
      mma16(s, ka[4], kb[4], ka[5], kb[5], qh[4], qh[5]);
      mma16(s2, ka[6], kb[6], ka[7], kb[7], qh[6], qh[7]);
#endif
      const bool oka = ra < nvalid, okb = rb < nvalid;
      x[ii][0] = oka ? (s[0] + s2[0]) * qscale : -INFINITY; x[ii][1] = oka ? (s[1] + s2[1]) * qscale : -INFINITY;
      x[ii][2] = okb ? (s[2] + s2[2]) * qscale : -INFINITY; x[ii][3] = okb ? (s[3] + s2[3]) * qscale : -INFINITY;
      m0 = fmaxf(m0, fmaxf(x[ii][0], x[ii][2])); m1 = fmaxf(m1, fmaxf(x[ii][1], x[ii][3]));
    }
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, off));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, off));
    }
    AP(7)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    AP(8)
    #pragma unroll
    for (int ii = 0; ii < NS; ++ii) {
      const int ra = (CPW >= 2 ? (warp + 4 * ii) * 16 : 128 * (slab0 + SPW * ii) + ch * 16) + r, rb = ra + 8;
      const float p0 = ex2f(x[ii][0] - m0), p1 = ex2f(x[ii][1] - m1), p2 = ex2f(x[ii][2] - m0), p3 = ex2f(x[ii][3] - m1);
      l0 += p0 + p2; l1 += p1 + p3;
      const uint32_t b0 = movt(pack_h2(p0, p1)), b1 = movt(pack_h2(p2, p3));
      uint32_t va[8], vb[8];
#if AL_VHW
      f8x16hw(*reinterpret_cast<const uint4*>(sV + ko(ra)), va);
      f8x16hw(*reinterpret_cast<const uint4*>(sV + ko(rb)), vb);
#else
      f8x16(*reinterpret_cast<const uint4*>(sV + ko(ra)), va);
      f8x16(*reinterpret_cast<const uint4*>(sV + ko(rb)), vb);
#endif
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        mma16(o[mt], movt(va[2 * mt]), movt(va[2 * mt + 1]), movt(vb[2 * mt]), movt(vb[2 * mt + 1]), b0, b1);
    }
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      l0 += __shfl_xor_sync(0xffffffff, l0, off);
      l1 += __shfl_xor_sync(0xffffffff, l1, off);
    }
  }
  AP(9)
  // warp partial -> smem: columns g = 2c, 2c + 1 of KV head hk
  {
    float* w = wo + warp * 8 * WOS;
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        *reinterpret_cast<float2*>(w + (2 * c + e) * WOS + 16 * (r >> 1) + 4 * mt + 2 * (r & 1)) = make_float2(o[mt][e], o[mt][2 + e]);
    }
    if (r == 0) *reinterpret_cast<float4*>(wml + warp * 16 + 4 * c) = make_float4(m0, l0, m1, l1);
  }
  __syncthreads();
  AP(10)

  // ---- CTA partial of column warp (KV head warp >> 3, query head warp & 7): merge its 8 chunk warps; push ----
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  AP(11)
  #pragma unroll
  for (int ci = 0; ci < XPW; ++ci) if (CPW >= 2 || warp < ncol) {
    const int col = warp + 4 * ci, h = col >> 3, g = col & 7;
#if AL_CM
    // lane-local weights: every lane reads all NP (m, l) pairs (smem broadcast), no shuffles on the chain
    float2 mlk[NP];
    #pragma unroll
    for (int k = 0; k < NP; ++k) mlk[k] = *reinterpret_cast<const float2*>(wml + (KHN == 2 ? k * 2 + h : k) * 16 + 2 * g);
    float2 v[NP];
    #pragma unroll
    for (int k = 0; k < NP; ++k) v[k] = *reinterpret_cast<const float2*>(wo + ((KHN == 2 ? k * 2 + h : k) * 8 + g) * WOS + 2 * lane);
#if AL_TR
    const float M = tmax<NP>(mlk);
    APD(23, M)
    float A0[4] = {0.f, 0.f, 0.f, 0.f}, A1[4] = {0.f, 0.f, 0.f, 0.f}, LS[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < NP; ++k) {
      const float wk = ex2f(mlk[k].x - M);
      LS[k & 3] = fmaf(wk, mlk[k].y, LS[k & 3]); A0[k & 3] = fmaf(wk, v[k].x, A0[k & 3]); A1[k & 3] = fmaf(wk, v[k].y, A1[k & 3]);
    }
    const float a0 = (A0[0] + A0[1]) + (A0[2] + A0[3]), a1 = (A1[0] + A1[1]) + (A1[2] + A1[3]), ls = (LS[0] + LS[1]) + (LS[2] + LS[3]);
#else
    float M = mlk[0].x;
    #pragma unroll
    for (int k = 1; k < NP; ++k) M = fmaxf(M, mlk[k].x);
    APD(23, M)
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll
    for (int k = 0; k < NP; ++k) {
      const float wk = ex2f(mlk[k].x - M);
      ls = fmaf(wk, mlk[k].y, ls); a0 = fmaf(wk, v[k].x, a0); a1 = fmaf(wk, v[k].y, a1);
    }
#endif
#else
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < NP) ml = *reinterpret_cast<const float2*>(wml + (KHN == 2 ? lane * 2 + h : lane) * 16 + 2 * g);
    float M = ml.x;
    #pragma unroll
    for (int off = 1; off < NP; off <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, off));
    const float wgt = lane < NP ? exp2f(ml.x - M) : 0.f;
    float ls = ml.y * wgt;
    #pragma unroll
    for (int off = 1; off < NP; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    float2 v[NP];
    #pragma unroll
    for (int k = 0; k < NP; ++k) v[k] = *reinterpret_cast<const float2*>(wo + ((KHN == 2 ? k * 2 + h : k) * 8 + g) * WOS + 2 * lane);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int k = 0; k < NP; ++k) {
      const float wk = __shfl_sync(0xffffffff, wgt, k);
      a0 = fmaf(wk, v[k].x, a0); a1 = fmaf(wk, v[k].y, a1);
    }
#endif
    const int owner = C == 16 ? col & 15 : col % C, slot = (C == 16 ? col & ~15 : (col / C) * C) + rank;
    const uint32_t rb_r = mapa_u32(rbar_a, owner);
    st_async2(mapa_u32(smem_u32(ro), owner) + slot * 256 + lane * 8, a0, a1, rb_r);
    if (lane == 0) st_async2(mapa_u32(smem_u32(rml), owner) + slot * 8, M, ls, rb_r);
  }
  AP(12)

  // ---- owned columns: merge the C CTA partials, gated rmsnorm, store ----
  if (warp < nown) {
#if AL_OM
    float g0 = sigm(__bfloat162float(graw.x)), g1 = sigm(__bfloat162float(graw.y));
    asm volatile("" : "+f"(g0), "+f"(g1));   // computed now, off the post-wait chain
#if AL_MB
    mbar_wait_cta(rbar_a);
#else
    mbar_wait0(rbar_a);
#endif
    AP(13)
    const int e0 = warp * C;
    float2 mlk[16], v[16];
#if AL_TR
    if (C == 16) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        mlk[k] = *reinterpret_cast<const float2*>(rml + (e0 + k) * 2);
        v[k] = *reinterpret_cast<const float2*>(ro + (e0 + k) * 64 + 2 * lane);
      }
    } else {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        mlk[k] = k < C ? *reinterpret_cast<const float2*>(rml + (e0 + k) * 2) : make_float2(-1e30f, 0.f);
        v[k] = k < C ? *reinterpret_cast<const float2*>(ro + (e0 + k) * 64 + 2 * lane) : make_float2(0.f, 0.f);
      }
    }
    const float M = tmax<16>(mlk);
    APD(20, M)
    float A0[4] = {0.f, 0.f, 0.f, 0.f}, A1[4] = {0.f, 0.f, 0.f, 0.f}, LS[4] = {0.f, 0.f, 0.f, 0.f};
#if AL_OL
    // lane k (mod 16) computes source k's weight once; everyone gets all 16 by shuffle
    const float2 myml = *reinterpret_cast<const float2*>(rml + (e0 + ((lane & 15) < C ? (lane & 15) : 0)) * 2);
    const float wme = (lane & 15) < C ? ex2f(myml.x - M) : 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float wk = __shfl_sync(0xffffffff, wme, k);
      LS[k & 3] = fmaf(wk, mlk[k].y, LS[k & 3]); A0[k & 3] = fmaf(wk, v[k].x, A0[k & 3]); A1[k & 3] = fmaf(wk, v[k].y, A1[k & 3]);
    }
#else
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float wk = ex2f(mlk[k].x - M);
      LS[k & 3] = fmaf(wk, mlk[k].y, LS[k & 3]); A0[k & 3] = fmaf(wk, v[k].x, A0[k & 3]); A1[k & 3] = fmaf(wk, v[k].y, A1[k & 3]);
    }
#endif
    float a0 = (A0[0] + A0[1]) + (A0[2] + A0[3]), a1 = (A1[0] + A1[1]) + (A1[2] + A1[3]);
    const float ls = (LS[0] + LS[1]) + (LS[2] + LS[3]);
#else
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      mlk[k] = k < C ? *reinterpret_cast<const float2*>(rml + (e0 + k) * 2) : make_float2(-1e30f, 0.f);
      v[k] = k < C ? *reinterpret_cast<const float2*>(ro + (e0 + k) * 64 + 2 * lane) : make_float2(0.f, 0.f);
    }
    float M = mlk[0].x;
    #pragma unroll
    for (int k = 1; k < 16; ++k) M = fmaxf(M, mlk[k].x);
    APD(20, M)
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float wk = ex2f(mlk[k].x - M);
      ls = fmaf(wk, mlk[k].y, ls); a0 = fmaf(wk, v[k].x, a0); a1 = fmaf(wk, v[k].y, a1);
    }
#endif
    APD(21, a0 + a1 + ls)
#if AL_VHW
    const float inv = vscale * frcpa(ls);
#else
    const float inv = vscale * F8SCALE * frcpa(ls);
#endif
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = frsqa(ss * (1.f / 64.f) + EPS);
    APD(22, rr)
    *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)tok * p.HQ * 64 + (qb + fc) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rr * g0, a1 * rr * g1);
#else
    mbar_wait0(rbar_a);
    AP(13)
    const int e0 = warp * C;
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < C) ml = *reinterpret_cast<const float2*>(rml + (e0 + lane) * 2);
    float M = ml.x;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, off));
    const float wgt = lane < C ? exp2f(ml.x - M) : 0.f;
    float ls = ml.y * wgt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    float2 v[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = k < C ? *reinterpret_cast<const float2*>(ro + (e0 + k) * 64 + 2 * lane) : make_float2(0.f, 0.f);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float wk = __shfl_sync(0xffffffff, wgt, k);
      a0 = fmaf(wk, v[k].x, a0); a1 = fmaf(wk, v[k].y, a1);
    }
#if AL_VHW
    const float inv = vscale / ls;
#else
    const float inv = vscale * F8SCALE / ls;
#endif
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = rsqrtf(ss / 64.f + EPS);
    const float g0 = 1.f / (1.f + __expf(-__bfloat162float(graw.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(graw.y)));
    *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)tok * p.HQ * 64 + (qb + fc) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rr * g0, a1 * rr * g1);
#endif
  }
  AP(14)
  AP(24)
  AP(25)
  APEND

}

template <bool P1, int KHN, int NCH, int CPW = 1>
void b1_launch_t(const B1P& p, int C, int ncl, unsigned long long* dbg, int B) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(b1_kernel<P1, KHN, NCH, CPW>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(b1_kernel<P1, KHN, NCH, CPW>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1_SMEM_KNC(KHN, NCH, CPW));
    init = true;
  }
  cudaLaunchConfig_t lc = {};
#if AL_Z
  lc.gridDim = dim3(C, ncl / B, B);
#else
  lc.gridDim = dim3(C, ncl);
#endif
  lc.blockDim = dim3(B1_NWKC(KHN, NCH, CPW) * 32);
  lc.dynamicSmemBytes = B1_SMEM_KNC(KHN, NCH, CPW);
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = C; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la;
  lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, b1_kernel<P1, KHN, NCH, CPW>, p, dbg);
}

template <int KHN, int NCH, int CPW = 1>
int64_t b1_cocc_t(int64_t C) {
  cudaFuncSetAttribute(b1_kernel<true, KHN, NCH, CPW>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(b1_kernel<true, KHN, NCH, CPW>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1_SMEM_KNC(KHN, NCH, CPW));
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(C, 1);
  lc.blockDim = dim3(B1_NWKC(KHN, NCH, CPW) * 32);
  lc.dynamicSmemBytes = B1_SMEM_KNC(KHN, NCH, CPW);
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = C; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la;
  lc.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, b1_kernel<true, KHN, NCH, CPW>, &lc) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}
int64_t b1_cluster_occupancy(int64_t C, int64_t khn, int64_t nch) {
  if (nch == -2) return b1_cocc_t<1, 1, 2>(C);
  if (nch == -4) return b1_cocc_t<1, 2, 4>(C);
  if (nch == -8) return b1_cocc_t<1, 4, 8>(C);
  if (nch == 8) return khn == 1 ? b1_cocc_t<1, 8>(C) : 0;
  if (nch == 4) return khn == 2 ? b1_cocc_t<2, 4>(C) : 0;
  if (nch != 1) return 0;
  return khn == 1 ? b1_cocc_t<1, 1>(C) : b1_cocc_t<2, 1>(C);
}

void b1_launch(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
               torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out,
               int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
               int64_t C, double qscale, int64_t khn, int64_t nch, torch::Tensor dbg) {
  B1P p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>(); p.seq = seq.data_ptr<int>(); p.loc = loc.data_ptr<int64_t>();
  p.ksc = ksc.data_ptr<float>(); p.vsc = vsc.data_ptr<float>(); p.invf = invf.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.pt_stride = pt.stride(0); p.page = page; p.window = window; p.HQ = HQ; p.HKV = HKV; p.L = L; p.rope = rope;
  p.qscale = (float)qscale;
  p.pfn = B == 1 ? (int)(pt.size(1)) : 0;
  unsigned long long* d = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr()) : nullptr;
  const int ncl = B * (HKV / khn) * L;
#define B1L(KH, NC) { if (page == 1) b1_launch_t<true, KH, NC>(p, (int)C, ncl, d, (int)B); else b1_launch_t<false, KH, NC>(p, (int)C, ncl, d, (int)B); }
  if (nch == -2) { if (page == 1) b1_launch_t<true, 1, 1, 2>(p, (int)C, ncl, d, (int)B); else b1_launch_t<false, 1, 1, 2>(p, (int)C, ncl, d, (int)B); }
  else if (nch == -4) { if (page == 1) b1_launch_t<true, 1, 2, 4>(p, (int)C, ncl, d, (int)B); else b1_launch_t<false, 1, 2, 4>(p, (int)C, ncl, d, (int)B); }
  else if (nch == -8) { if (page == 1) b1_launch_t<true, 1, 4, 8>(p, (int)C, ncl, d, (int)B); else b1_launch_t<false, 1, 4, 8>(p, (int)C, ncl, d, (int)B); }
  else if (nch == 8) B1L(1, 8)
  else if (nch == 4) B1L(2, 4)
  else { if (khn == 1) B1L(1, 1) else B1L(2, 1) }
}
// ======================= full layers (window 0), q_len 1: G clusters x C CTAs per (request, KV pair) =======================
// Positions [0, seq] split from the end into G * C ranges (the new key lands in the very last CTA); each CTA streams its
// range in rounds of 128 keys through an FNS-stage cp.async ring (16 warps, one 16-key chunk of one head each, online
// softmax per warp), merges in the CTA and the cluster (as the window kernel), and with G > 1 the column's owners write
// cluster partials to global memory: the last cluster to arrive (self-resetting counter) merges them and finishes.
#ifndef FNS
#define FNS 3
#endif
#define PTS 2048   // page-table slice cached in smem (keys of this CTA's range)
constexpr int B1F_SMEM = FNS * 2 * ROWS * RB + (NW * 8 * 2 + RSLOTS * 64 + RSLOTS * 2) * 4 + 16 + NCOL * 32 * 4 + PTS * 4 + 1024;
struct B1FX { float* gpart; int* cnt; int G; unsigned long long* dbg; };

template <bool P1>
__global__ void __launch_bounds__(NW * 32, 1) b1f_kernel(B1P p, B1FX fx) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  float* wo = reinterpret_cast<float*>(smem);                          // aliases the stages after the loop
  float* wml = reinterpret_cast<float*>(smem + FNS * 2 * ROWS * RB);   // [warp][8][2]
  float* ro = wml + NW * 8 * 2;
  float* rml = ro + RSLOTS * 64;
  uint64_t* rbar = reinterpret_cast<uint64_t*>(rml + RSLOTS * 2);
  uint32_t* sQ = reinterpret_cast<uint32_t*>(rml + RSLOTS * 2 + 4);
  int* sPT = reinterpret_cast<int*>(sQ + NCOL * 32);

  const int G = fx.G;
  unsigned long long T[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (fx.dbg) T[0] = gtime();
  const int tcl = blockIdx.y / G, g = blockIdx.y % G;           // tcl = (b, hg, j)
  const int seq = (int)ldv1(p.seq + tcl / p.L / (p.HKV >> 1));
#if AL_FPF
  if (p.pfn > 0) {
    const int nct = gridDim.x * gridDim.y, gi = blockIdx.y * gridDim.x + blockIdx.x;
    for (int e = (gi * (NW * 32) + (int)threadIdx.x) * 32; e < p.pfn; e += nct * NW * 32 * 32)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.pt + e));
  }
#endif
  const int C = gridDim.x, rank = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int hk = warp & 1, ch = warp >> 1, r = lane >> 2, c = lane & 3;
  const int L = p.L, j = tcl % L, bh = tcl / L;
  const int HG = p.HKV >> 1, hg = bh % HG, b = bh / HG;
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const int64_t RS = (int64_t)p.HKV * 64;
  const int tok = b * L + j;
  const int P = G * C, part = g * C + rank;
  const bool lastp = part == P - 1;

  const __nv_bfloat162 qraw = u2b(ldv1(p.qkv + (int64_t)tok * QKVW + (hg * 16 + warp) * 64 + 2 * lane));
  const float qinvf = p.rope ? u2f(ldv1(p.invf + lane)) : 0.f;
  const float kscale = u2f(ldv1(p.ksc)), vscale = u2f(ldv1(p.vsc));
  const int nown = (NCOL - rank + C - 1) / C;
  const int fc = warp * C + rank;
  __nv_bfloat162 graw = __float2bfloat162_rn(0.f);
  if (warp < nown) graw = u2b(ldv1(p.qkv + (int64_t)tok * QKVW + (p.HQ + 2 * p.HKV) * 64 + (hg * 16 + fc) * 64 + 2 * lane));
  const bool newrow = lastp && warp < 2 * (j + 1);
  const int nt = warp >> 1, nh = warp & 1;
  __nv_bfloat162 nk = __float2bfloat162_rn(0.f), nv = nk;
  int64_t nloc = 0;
  if (newrow) {
    const __nv_bfloat16* row = p.qkv + (int64_t)(b * L + nt) * QKVW + (p.HQ + hg * 2 + nh) * 64 + 2 * lane;
    nk = u2b(ldv1(row));
    nv = u2b(ldv1(row + p.HKV * 64));
    if (nt == j) nloc = (int64_t)ldv8(p.loc + tok);
  }
  const uint32_t rbar_a = smem_u32(rbar);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(rbar_a), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(rbar_a), "r"(nown * C * 264) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  const int hi = seq + j + 1;
  const int lo = p.window ? max(0, hi - p.window) : 0;
  const int span = (((hi - lo + P - 1) / P) + 63) & ~63;
  const int rend = hi - (P - 1 - part) * span;
  const int start = max(lo, rend - span);
  const int nvalid = rend - start;
  const int npast = min(rend, seq) - start;
  const int R = nvalid > 0 ? (nvalid + ROWS - 1) / ROWS : 0;
  const int rlast = R - 1;

  const int lr = tid >> 3, lch = tid & 7;
  const int* ptb = p.pt + (int64_t)b * p.pt_stride;
  // The first PTS page-table entries of the range go to smem at once (one dependent hop for every round).
  const int npt = min(npast, PTS);
  {
    int v[PTS / (NW * 32)];
    #pragma unroll
    for (int k = 0; k < PTS / (NW * 32); ++k) {
      const int i = tid + k * NW * 32, pos = start + i;
      v[k] = 0;
      if (i < npt) v[k] = P1 ? __ldg(ptb + pos) : __ldg(ptb + pos / p.page) * p.page + pos % p.page;
    }
    #pragma unroll
    for (int k = 0; k < PTS / (NW * 32); ++k) if (tid + k * NW * 32 < npt) sPT[tid + k * NW * 32] = v[k];
  }
  auto ptl = [&](int rr, int (&pg)[2]) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = rr * ROWS + lr + 64 * i, pos = start + row;
      pg[i] = -1;
      if (rr < R && row < npast) pg[i] = row < PTS ? sPT[row] : (P1 ? __ldg(ptb + pos) : __ldg(ptb + pos / p.page) * p.page + pos % p.page);
    }
  };
  const uint8_t* kcb = p.kc + hg * 128 + lch * 16;
  const uint8_t* vcb = p.vc + hg * 128 + lch * 16;
  const uint32_t s0 = smem_u32(smem);
  auto issue = [&](int rr, const int (&pg)[2]) {
    const uint32_t sb = s0 + (rr % FNS) * 2 * ROWS * RB;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (pg[i] >= 0) {
        const uint32_t d = sb + swz(lr + 64 * i, lch);
        cp_async16s(d, kcb + (int64_t)pg[i] * RS);
        cp_async16s(d + ROWS * RB, vcb + (int64_t)pg[i] * RS);
      }
    }
  };
  // New key/value rows: built now (registers), stored into their stage when round rlast is issued.
  __nv_fp8x2_storage_t kq = 0, vq = 0;
  if (newrow) {
    float k0 = __bfloat162float(nk.x), k1 = __bfloat162float(nk.y);
    float ss = k0 * k0 + k1 * k1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rinv = rsqrtf(ss / 64.f + EPS);
    if (p.rope) {
      float sn, cs;
      rope_sincos((float)(seq + nt) * qinvf, &sn, &cs);
      const float e = k0, o = k1;
      k0 = e * cs - o * sn;
      k1 = e * sn + o * cs;
    }
    k0 *= rinv; k1 *= rinv;
    const float rk = 1.f / kscale, rv = 1.f / vscale;
    kq = __nv_cvt_float2_to_fp8x2(make_float2(k0 * rk, k1 * rk), __NV_SATFINITE, __NV_E4M3);
    vq = __nv_cvt_float2_to_fp8x2(make_float2(__bfloat162float(nv.x) * rv, __bfloat162float(nv.y) * rv), __NV_SATFINITE, __NV_E4M3);
    if (nt == j) {
      const int64_t go = nloc * RS + hg * 128 + nh * 64 + 2 * lane;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.kc + go) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(p.vc + go) = vq;
    }
  }
  auto put_new = [&](int rr) {
    if (newrow && rr == rlast) {
      uint8_t* st = smem + (rr % FNS) * 2 * ROWS * RB;
      const int byte = nh * 64 + 2 * lane;
      const int so = swz(seq + nt - start - rr * ROWS, byte >> 4) + (byte & 15);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(st + so) = kq;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(st + ROWS * RB + so) = vq;
    }
  };
  __syncthreads();
  {
    int pga[FNS - 1][2];
    #pragma unroll
    for (int s = 0; s < FNS - 1; ++s) ptl(s, pga[s]);
    #pragma unroll
    for (int s = 0; s < FNS - 1; ++s) {
      issue(s, pga[s]);
      put_new(s);
      asm volatile("cp.async.commit_group;\n" ::);
    }
  }
  int pgn[2];
  ptl(FNS - 1, pgn);
  if (fx.dbg) T[1] = gtime();

  {
    float x0 = __bfloat162float(qraw.x), x1 = __bfloat162float(qraw.y);
    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rinv = rsqrtf(ss / 64.f + EPS);
    if (p.rope) {
      float sn, cs;
      rope_sincos((float)(seq + j) * qinvf, &sn, &cs);
      const float e = x0, o = x1;
      x0 = e * cs - o * sn;
      x1 = e * sn + o * cs;
    }
    sQ[warp * 32 + lane] = pack_h2(x0 * rinv, x1 * rinv);
  }
  __syncthreads();
  uint32_t qh[8];
  {
    const uint4 w0 = *reinterpret_cast<const uint4*>(sQ + (hk * 8 + r) * 32 + 8 * c);
    const uint4 w1 = *reinterpret_cast<const uint4*>(sQ + (hk * 8 + r) * 32 + 8 * c + 4);
    const uint32_t W[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    #pragma unroll
    for (int pp = 0; pp < 8; ++pp) qh[pp] = __byte_perm(W[2 * (pp >> 1)], W[2 * (pp >> 1) + 1], (pp & 1) ? 0x7632 : 0x5410);
  }
  const float qscale = p.qscale * kscale * F8SCALE;
  float o[4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int ra = ch * 16 + r, rb = ra + 8, chunk = hk * 4 + c;

  #pragma unroll 1
  for (int rr = 0; rr < R; ++rr) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(FNS - 2) : "memory");
    __syncthreads();
    if (fx.dbg && rr == 0) T[2] = gtime();
    const int rn = rr + FNS - 1;
    issue(rn, pgn);
    put_new(rn);
    asm volatile("cp.async.commit_group;\n" ::);
    ptl(rn + 1, pgn);
    const uint8_t* sK = smem + (rr % FNS) * 2 * ROWS * RB;
    const uint8_t* sV = sK + ROWS * RB;
    uint32_t ka[8], kb[8];
    f8x16(*reinterpret_cast<const uint4*>(sK + swz(ra, chunk)), ka);
    f8x16(*reinterpret_cast<const uint4*>(sK + swz(rb, chunk)), kb);
    float s[4] = {0.f, 0.f, 0.f, 0.f}, s2[4] = {0.f, 0.f, 0.f, 0.f};
    mma16(s, ka[0], kb[0], ka[1], kb[1], qh[0], qh[1]);
    mma16(s2, ka[2], kb[2], ka[3], kb[3], qh[2], qh[3]);
    mma16(s, ka[4], kb[4], ka[5], kb[5], qh[4], qh[5]);
    mma16(s2, ka[6], kb[6], ka[7], kb[7], qh[6], qh[7]);
    const bool oka = rr * ROWS + ra < nvalid, okb = rr * ROWS + rb < nvalid;
    const float x0 = oka ? (s[0] + s2[0]) * qscale : -INFINITY, x1 = oka ? (s[1] + s2[1]) * qscale : -INFINITY;
    const float x2 = okb ? (s[2] + s2[2]) * qscale : -INFINITY, x3 = okb ? (s[3] + s2[3]) * qscale : -INFINITY;
    float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, off));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, off));
    }
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
    m0 = mn0; m1 = mn1;
    const float p0 = exp2f(x0 - mn0), p1 = exp2f(x1 - mn1), p2 = exp2f(x2 - mn0), p3 = exp2f(x3 - mn1);
    l0 = l0 * al0 + p0 + p2;
    l1 = l1 * al1 + p1 + p3;
    const uint32_t b0 = movt(pack_h2(p0, p1)), b1 = movt(pack_h2(p2, p3));
    uint32_t va[8], vb[8];
    f8x16(*reinterpret_cast<const uint4*>(sV + swz(ra, chunk)), va);
    f8x16(*reinterpret_cast<const uint4*>(sV + swz(rb, chunk)), vb);
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      o[mt][0] *= al0; o[mt][1] *= al1; o[mt][2] *= al0; o[mt][3] *= al1;
      mma16(o[mt], movt(va[2 * mt]), movt(va[2 * mt + 1]), movt(vb[2 * mt]), movt(vb[2 * mt + 1]), b0, b1);
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  #pragma unroll
  for (int off = 4; off < 32; off <<= 1) {
    l0 += __shfl_xor_sync(0xffffffff, l0, off);
    l1 += __shfl_xor_sync(0xffffffff, l1, off);
  }
  if (fx.dbg) T[3] = gtime();
  __syncthreads();   // every warp is done with the stages before wo (aliased) is written
  {
    float* w = wo + warp * 8 * WOS;
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        *reinterpret_cast<float2*>(w + (2 * c + e) * WOS + 16 * (r >> 1) + 4 * mt + 2 * (r & 1)) = make_float2(o[mt][e], o[mt][2 + e]);
    }
    if (r == 0) *reinterpret_cast<float4*>(wml + warp * 16 + 4 * c) = make_float4(m0, l0, m1, l1);
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  {
    const int col = warp, h = col >> 3, gq = col & 7;
#if AL_FF
    float2 mlk[8], v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      mlk[k] = *reinterpret_cast<const float2*>(wml + (k * 2 + h) * 16 + 2 * gq);
      v[k] = *reinterpret_cast<const float2*>(wo + ((k * 2 + h) * 8 + gq) * WOS + 2 * lane);
    }
    const float M = tmax<8>(mlk);
    float A0[4] = {0.f, 0.f, 0.f, 0.f}, A1[4] = {0.f, 0.f, 0.f, 0.f}, LS[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float wk = ex2f(mlk[k].x - M);
      LS[k & 3] = fmaf(wk, mlk[k].y, LS[k & 3]); A0[k & 3] = fmaf(wk, v[k].x, A0[k & 3]); A1[k & 3] = fmaf(wk, v[k].y, A1[k & 3]);
    }
    const float a0 = (A0[0] + A0[1]) + (A0[2] + A0[3]), a1 = (A1[0] + A1[1]) + (A1[2] + A1[3]), ls = (LS[0] + LS[1]) + (LS[2] + LS[3]);
#else
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < 8) ml = *reinterpret_cast<const float2*>(wml + (lane * 2 + h) * 16 + 2 * gq);
    float M = ml.x;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, off));
    const float wgt = lane < 8 ? exp2f(ml.x - M) : 0.f;
    float ls = ml.y * wgt;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    float2 v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = *reinterpret_cast<const float2*>(wo + ((k * 2 + h) * 8 + gq) * WOS + 2 * lane);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float wk = __shfl_sync(0xffffffff, wgt, k);
      a0 = fmaf(wk, v[k].x, a0); a1 = fmaf(wk, v[k].y, a1);
    }
#endif
    const int owner = C == 16 ? col & 15 : col % C, slot = (C == 16 ? col & ~15 : (col / C) * C) + rank;
    const uint32_t rb_r = mapa_u32(rbar_a, owner);
    st_async2(mapa_u32(smem_u32(ro), owner) + slot * 256 + lane * 8, a0, a1, rb_r);
    if (lane == 0) st_async2(mapa_u32(smem_u32(rml), owner) + slot * 8, M, ls, rb_r);
  }
  if (fx.dbg) T[4] = gtime();
  if (warp < nown) {
#if AL_FF
    float g0 = sigm(__bfloat162float(graw.x)), g1 = sigm(__bfloat162float(graw.y));
    asm volatile("" : "+f"(g0), "+f"(g1));   // computed now, off the post-wait chain
    mbar_wait_cta(rbar_a);
    if (fx.dbg) T[5] = gtime();
    const int e0 = warp * C;
    float M, ls, a0, a1;
    {
      float2 mlk[16], v[16];
      if (C == 16) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
          mlk[k] = *reinterpret_cast<const float2*>(rml + (e0 + k) * 2);
          v[k] = *reinterpret_cast<const float2*>(ro + (e0 + k) * 64 + 2 * lane);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
          mlk[k] = k < C ? *reinterpret_cast<const float2*>(rml + (e0 + k) * 2) : make_float2(-1e30f, 0.f);
          v[k] = k < C ? *reinterpret_cast<const float2*>(ro + (e0 + k) * 64 + 2 * lane) : make_float2(0.f, 0.f);
        }
      }
      M = tmax<16>(mlk);
      float A0[4] = {0.f, 0.f, 0.f, 0.f}, A1[4] = {0.f, 0.f, 0.f, 0.f}, LS[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float wk = ex2f(mlk[k].x - M);
        LS[k & 3] = fmaf(wk, mlk[k].y, LS[k & 3]); A0[k & 3] = fmaf(wk, v[k].x, A0[k & 3]); A1[k & 3] = fmaf(wk, v[k].y, A1[k & 3]);
      }
      a0 = (A0[0] + A0[1]) + (A0[2] + A0[3]); a1 = (A1[0] + A1[1]) + (A1[2] + A1[3]); ls = (LS[0] + LS[1]) + (LS[2] + LS[3]);
    }
    float wgt = 0.f;
#else
    mbar_wait0(rbar_a);
    if (fx.dbg) T[5] = gtime();
    const int e0 = warp * C;
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < C) ml = *reinterpret_cast<const float2*>(rml + (e0 + lane) * 2);
    float M = ml.x;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, off));
    float wgt = lane < C ? exp2f(ml.x - M) : 0.f;
    float ls = ml.y * wgt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    float2 v[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = k < C ? *reinterpret_cast<const float2*>(ro + (e0 + k) * 64 + 2 * lane) : make_float2(0.f, 0.f);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float wk = __shfl_sync(0xffffffff, wgt, k);
      a0 = fmaf(wk, v[k].x, a0); a1 = fmaf(wk, v[k].y, a1);
    }
#endif
    bool fin = true;
    if (G > 1) {
      // Cross-cluster: publish this cluster's partial; the last of the G clusters to arrive merges them.
      const int colg = tcl * NCOL + fc;
      float* gp = fx.gpart + ((int64_t)colg * G + g) * 66;
      *reinterpret_cast<float2*>(gp + 2 * lane) = make_float2(a0, a1);
      if (lane == 0) *reinterpret_cast<float2*>(gp + 64) = make_float2(M, ls);
      __syncwarp();
      int old = 0;
      if (lane == 0) {
        // acq_rel: releases this warp's partial (fence.acq_rel cumulativity via the warp barrier) and acquires the others'.
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(fx.cnt + colg) : "memory");
      }
      old = __shfl_sync(0xffffffff, old, 0);
      fin = old == G - 1;
      if (fin) {
        const float* gb = fx.gpart + (int64_t)colg * G * 66;
#if AL_FF
        float2 gk[16], u[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
          gk[k] = k < G ? __ldcg(reinterpret_cast<const float2*>(gb + k * 66 + 64)) : make_float2(-1e30f, 0.f);
          u[k] = k < G ? __ldcg(reinterpret_cast<const float2*>(gb + k * 66 + 2 * lane)) : make_float2(0.f, 0.f);
        }
        M = tmax<16>(gk);
        float A0[4] = {0.f, 0.f, 0.f, 0.f}, A1[4] = {0.f, 0.f, 0.f, 0.f}, LS[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float wk = ex2f(gk[k].x - M);
          LS[k & 3] = fmaf(wk, gk[k].y, LS[k & 3]); A0[k & 3] = fmaf(wk, u[k].x, A0[k & 3]); A1[k & 3] = fmaf(wk, u[k].y, A1[k & 3]);
        }
        a0 = (A0[0] + A0[1]) + (A0[2] + A0[3]); a1 = (A1[0] + A1[1]) + (A1[2] + A1[3]); ls = (LS[0] + LS[1]) + (LS[2] + LS[3]);
        (void)wgt;
        if (lane == 0) fx.cnt[colg] = 0;   // self-resetting for the next call
      }
      if (false) {
        const float* gb = fx.gpart + (int64_t)colg * G * 66;
#endif
        float2 gml = make_float2(-1e30f, 0.f);
        if (lane < G) gml = __ldcg(reinterpret_cast<const float2*>(gb + lane * 66 + 64));
        M = gml.x;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, off));
        wgt = lane < G ? exp2f(gml.x - M) : 0.f;
        ls = gml.y * wgt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
        float2 u[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) u[k] = k < G ? __ldcg(reinterpret_cast<const float2*>(gb + k * 66 + 2 * lane)) : make_float2(0.f, 0.f);
        a0 = 0.f; a1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float wk = __shfl_sync(0xffffffff, wgt, k);
          a0 = fmaf(wk, u[k].x, a0); a1 = fmaf(wk, u[k].y, a1);
        }
        if (lane == 0) fx.cnt[colg] = 0;   // self-resetting for the next call
      }
    }
    if (fin) {
#if AL_FF
      const float inv = vscale * F8SCALE * frcpa(ls);
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = frsqa(ss * (1.f / 64.f) + EPS);
#else
      const float inv = vscale * F8SCALE / ls;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / 64.f + EPS);
      const float g0 = 1.f / (1.f + __expf(-__bfloat162float(graw.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(graw.y)));
#endif
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)tok * p.HQ * 64 + (hg * 16 + fc) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rr * g0, a1 * rr * g1);
    }
  }
  if (fx.dbg && tid == 0) {
    T[6] = gtime(); T[7] = R;
    unsigned long long* d = fx.dbg + 8 * (blockIdx.y * C + rank);
    for (int i = 0; i < 8; ++i) d[i] = T[i];
  }
}

template <bool P1>
void b1f_launch_t(const B1P& p, const B1FX& fx, int C, int ncl) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(b1f_kernel<P1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(b1f_kernel<P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1F_SMEM);
    init = true;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(C, ncl * fx.G);
  lc.blockDim = dim3(NW * 32);
  lc.dynamicSmemBytes = B1F_SMEM;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = C; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la;
  lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, b1f_kernel<P1>, p, fx);
}

int64_t b1f_cluster_occupancy(int64_t C) {
  cudaFuncSetAttribute(b1f_kernel<true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(b1f_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1F_SMEM);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(C, 1);
  lc.blockDim = dim3(NW * 32);
  lc.dynamicSmemBytes = B1F_SMEM;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = C; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la;
  lc.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, b1f_kernel<true>, &lc) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}

void b1f_launch(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
                torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor gpart, torch::Tensor cnt,
                int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
                int64_t C, int64_t G, double qscale, torch::Tensor dbg) {
  B1P p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>(); p.seq = seq.data_ptr<int>(); p.loc = loc.data_ptr<int64_t>();
  p.ksc = ksc.data_ptr<float>(); p.vsc = vsc.data_ptr<float>(); p.invf = invf.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.pt_stride = pt.stride(0); p.page = page; p.window = window; p.HQ = HQ; p.HKV = HKV; p.L = L; p.rope = rope;
  p.qscale = (float)qscale;
  p.pfn = B == 1 ? (int)(pt.size(1)) : 0;
  B1FX fx;
  fx.gpart = gpart.data_ptr<float>(); fx.cnt = cnt.data_ptr<int>(); fx.G = (int)G;
  fx.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr()) : nullptr;
  const int ncl = B * (HKV / 2) * L;
  if (page == 1) b1f_launch_t<true>(p, fx, (int)C, ncl);
  else b1f_launch_t<false>(p, fx, (int)C, ncl);
}
"""

B1_CPP = """
int64_t b1_cluster_occupancy(int64_t C, int64_t khn, int64_t nch);
int64_t b1f_cluster_occupancy(int64_t C);
void b1f_launch(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
                torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor gpart, torch::Tensor cnt,
                int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
                int64_t C, int64_t G, double qscale, torch::Tensor dbg);
void b1_launch(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
               torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out,
               int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t rope,
               int64_t C, double qscale, int64_t khn, int64_t nch, torch::Tensor dbg);
"""

import os as _os
import os as _os_
_B1MOD = None
B1FLAGS = [f"-D{f}" for f in _os_.environ.get("OKC_ALFLAGS", "").split()]
B1NAME = "muse_%s_b1" % "pvv4" + "".join("_" + f[2:].replace("=", "") for f in B1FLAGS)
B1 = {"C": 16, "on": 1, "full": 1, "G": 16, "Cf": 16, "minf": 96, "vcap": 1, "khn1": 2,
      "cpw_v": int(_os_.environ.get("AL_CPWV", "1")), "cpw_d": int(_os_.environ.get("AL_CPWD", "1")),
      "cpwx": [int(x) for x in _os_.environ.get("AL_CPWX", "2,4,8").split(",") if x]}
_B1DBG = {}
# AX: batched window decode in one cluster wave: (KV heads per CTA, 128-key slabs per CTA), tried in order.
AXOPTS = [(2, 4), (1, 8)]
AXCAP = int(_os.environ.get("AXCAP", "1"))
AXV2 = int(_os.environ.get("AXV2", "3"))
AXWSW = int(_os.environ.get("AXWSW", "0"))
_B1OCC = {}


def _b1mod():
    global _B1MOD
    if _B1MOD is None:
        _B1MOD = load_inline(B1NAME, cpp_sources=B1_CPP, cuda_sources=B1_SRC,
                             functions=["b1_launch", "b1_cluster_occupancy", "b1f_launch", "b1f_cluster_occupancy"],
                             extra_cflags=["-fvisibility=hidden"], extra_cuda_cflags=["-Xcompiler", "-fvisibility=hidden", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + B1FLAGS,
                             verbose=False)
    return _B1MOD


def _b1_plan(cfg, max_tokens, device):
    """Cluster size C for the batch-1 path, or None. Shapes only: window layers (<= 16 x 128 keys), as many
    clusters as fit on the GPU at once."""
    window = cfg["window"]
    if B1["on"] and B1["full"] and not window and cfg["q_len"] == 1 and cfg["batch"] == 1 and cfg["num_kv_heads"] % 2 == 0 and \
            cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]:
        ncl = cfg["batch"] * cfg["num_kv_heads"] // 2
        Cf = B1["Cf"]
        key = ("f", Cf, device)
        if key not in _B1OCC:
            _B1OCC[key] = int(_b1mod().b1f_cluster_occupancy(Cf))
        G = min(B1["G"], _B1OCC[key] // ncl)
        if G >= 1 and ncl * G * Cf >= B1["minf"] and max_tokens >= 16 * 128:
            return ("f", Cf, G)
        return None
    if not B1["on"] or not window or window > 16 * 128 or cfg["num_kv_heads"] % 2 or \
            cfg["num_q_heads"] != 8 * cfg["num_kv_heads"]:
        return None
    span = min(window, max_tokens + cfg["q_len"])
    # Decode: one KV head per cluster (twice the SMs) when those clusters fit at once; else KV pairs; then
    # (AX) longer per-CTA ranges (nch 128-key slabs per CTA) so batched window decode fits in one cluster wave.
    opts = [(1, 1), (2, 1)] if B1["khn1"] and (cfg["q_len"] == 1 or B1["khn1"] == 2) else [(2, 1)]
    if B1["cpw_v" if cfg["q_len"] > 1 else "cpw_d"] and opts[0] == (1, 1):
        # AL: 4-warp CTAs (CPW chunks per warp, 64 CPW keys per CTA); verify keeps CPW 2 (C 16)
        opts = [(1, -c) for c in (B1["cpwx"] if cfg["q_len"] == 1 else [2])] + opts
    if cfg["q_len"] == 1:
        opts += AXOPTS
    for khn, nch in opts:
        rw = 128 * (max(nch, 1) if nch > 0 else -nch // 2)
        C = max(1, min(B1["C"], math.ceil(span / rw)))
        while C < 16 and math.ceil(span / C / 64) * 64 > rw:
            C += 1
        if nch < 0 and C < 2:
            continue   # CPW 2 (4 warps) owns at most 4 columns per CTA: needs C >= 2
        ncl = cfg["batch"] * cfg["num_kv_heads"] // khn * cfg["q_len"]
        key = (C, khn, nch, device)
        if key not in _B1OCC:
            _B1OCC[key] = int(_b1mod().b1_cluster_occupancy(C, khn, nch))
        if ncl <= _B1OCC[key]:
            return ("s", C, khn, nch)
    return None


_B1CNT = {}


_splits_base = _splits


def _splits(cfg, max_tokens, slots, nsm=None):
    """As before, except a full-layer verify block of a single (request, KV pair) group keeps one CTA per SM (AB6):
    the default two-per-SM split makes ~250 partials of 128 columns, whose combine costs more than it saves."""
    s = _splits_base(cfg, max_tokens, slots, nsm)
    groups = cfg["batch"] * cfg["num_kv_heads"] // 2
    if B1["vcap"] and nsm and cfg["q_len"] > 1 and not cfg["window"] and groups == 1 and s + 1 > nsm:
        tiles = math.ceil(max_tokens / 64)
        s = math.ceil(tiles / math.ceil(tiles / (nsm - 1)))
    return s


def _b1(data, cfg, qkv, C):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    device = qkv.device
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    if C[0] == "s":
        _, C, khn, nch = C
    else:
        _, C, G = C
        ncol = batch * hkv // 2 * length * 16
        gpart = torch.empty(ncol * G * 66, dtype=torch.float32, device=device)
        cnt = _B1CNT.get(device)
        if cnt is None or cnt.numel() < ncol:
            # Self-resetting arrival counters (the last cluster zeroes its slot); allocated outside graph capture.
            cnt = _B1CNT[device] = torch.zeros(max(ncol, 4096), dtype=torch.int32, device=device)
        _b1mod().b1f_launch(qkv, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["cache_loc"],
                            data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out, gpart, cnt,
                            batch, length, hq, hkv, page, cfg["window"], int(bool(cfg["rope_theta"])), C, G,
                            cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E,
                            _B1DBG.get("buf", _B1DBG.setdefault("none", torch.empty(1, dtype=torch.int64, device=device))))
        return out
    dbg = _B1DBG.get("buf")
    if dbg is None:
        dbg = _B1DBG.setdefault("none", torch.empty(1, dtype=torch.int64, device=device))
    _b1mod().b1_launch(qkv, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["cache_loc"],
                       data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out,
                       batch, length, hq, hkv, page, cfg["window"], int(bool(cfg["rope_theta"])), C,
                       cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, khn, nch, dbg)
    return out
# ---- end batch-1 path ----



# ---- AG: work-stealing decode kernel for full layers, batch >= 2 (tools/ag/df_src.cu, CH=4) ----
DF_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// AG decode-full kernel (q_len 1, full layers, batch >= 2): dynamic work stealing.
// A group = (request, KV-head pair). Its past keys [0, seq) are cut into chunks of CH 64-key tiles; chunk tickets
// come from a per-group atomic counter. CTA c starts in home group c * NG / ncta and takes chunks there; when the
// group runs dry it migrates to the group with the most chunks left (scan of all counters). The CTA keeps one online
// softmax state per group it works on and flushes it as one partial (slot from a per-group counter) when it leaves
// the group; the CTA whose flush completes the group's tile count (+1 for the new token) merges the partials and
// writes the output. The CTA that takes chunk 0 of a group also builds the new token's K/V (cache write) and attends
// it. All counters are reset by the last CTA to exit. No CTA ever waits for another one (no co-residency needed).
// Pipeline (per CTA, 2 stages): iteration t waits for tile t (K/V + page-table entries of tile t + 1 + the group's
// raw queries if t starts a group), issues tile t + 1's K/V from those entries and tile t + 2's entries, computes t.
// Warp 0 runs the scheduler (tile descriptors 3 ahead, in shared memory).

#define KH 2
#define BN 64
#define RB 128
#define G 8
#define EPS 1e-5f
#define F8SCALE 256.f
#define NT 128
#define NTC 128
#define SW 0
#define NS 2
#define NCOL 16
#define STASH 2688
#define MAXB 256
#define DFTL 0
#define DFCH 4
#ifndef MRGU
#define MRGU 8
#endif
#ifndef DFCVT
#define DFCVT 1
#endif
#ifndef DFLO
#define DFLO 0
#endif
#ifndef DFLB
#define DFLB 4
#endif
#ifndef DFSTATIC
#define DFSTATIC 0
#endif

struct DFP {
  const __nv_bfloat16* qkv; uint8_t* kc; uint8_t* vc; const int* pt; const int* seq; const int64_t* loc;
  const float* ksc; const float* vsc; const float* invf;
  __nv_bfloat16* out; float* po; float* pml; int* ctr; unsigned long long* dbg;
  int pt_stride, page, HQ, HKV, rope, B, NG, slotcap;
  float qscale;
};

constexpr int SM_PIPE = 2 * NS * BN * RB;          // K + V stages
constexpr int SM_N = 2 * BN * RB;                  // new-token tile (K, V) / flush scratch
constexpr int SM_PT = NS * BN * 4;
constexpr int SM_TOTAL = SM_PIPE + SM_N + SM_PT + 2 * STASH + MAXB * 4 + 4 * 16 + 16;

__device__ __forceinline__ void cp_async16s(uint32_t d, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async16a(uint32_t d, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }

__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t f8pair(uint32_t w, int odd) {
  if (odd) return (w & 0x80008000u) | ((w >> 1) & 0x3f803f80u);
  return ((w << 8) & 0x80008000u) | ((w << 7) & 0x3f803f80u);
}
__device__ __forceinline__ void f8x16(const uint4 v, uint32_t (&h)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int p = 0; p < 8; ++p) h[p] = f8pair(w[p >> 1], p & 1);
}
__host__ __device__ constexpr int pbyte(int p, int e) { return 4 * (p >> 1) + (p & 1) + 2 * e; }
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void rope_sincos(float a, float* sn, float* cs) {
  const double ad = (double)a;
  const double k = rint(ad * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, ad);
  __sincosf(r, sn, cs);
}
__device__ __forceinline__ int swz(int row, int chunk) { return row * RB + ((chunk ^ (((row & 1) << 2) | ((row >> 1) & 3))) << 4); }

#if DFCVT
// exact E4M3 -> f16 (hardware cvt): pair p = bytes {2p, 2p + 1}
__device__ __forceinline__ void f8x16c(const uint4 v, uint32_t (&h)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
        : "=r"(h[2 * i]), "=r"(h[2 * i + 1]) : "r"(w[i]));
}
__host__ __device__ constexpr int qbyte(int p, int e) { return 2 * p + e; }
#define QSCALE_F8 1.f
#else
#define f8x16c f8x16
__host__ __device__ constexpr int qbyte(int p, int e) { return pbyte(p, e); }
#define QSCALE_F8 F8SCALE
#endif
struct StateD { float m[2], l[2], o[4][4]; };

// Same tile math as submission.py's tile_decode (window 0).
__device__ __forceinline__ void tile_decode(StateD& st, const uint8_t* sk, const uint8_t* sv, const uint32_t (&qh)[8],
                                            int base, int tend, int seq, float qscale, int hk, int part, int r, int c) {
  #pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    const int t0 = part * 32 + ch * 16;
    const int ra = t0 + r, rb = t0 + r + 8;
    const int chunk = hk * 4 + c;
    uint32_t ka[8], kb[8], va[8], vb[8];
    f8x16c(*reinterpret_cast<const uint4*>(sk + swz(ra, chunk)), ka);
    f8x16c(*reinterpret_cast<const uint4*>(sk + swz(rb, chunk)), kb);
    f8x16c(*reinterpret_cast<const uint4*>(sv + swz(ra, chunk)), va);
    f8x16c(*reinterpret_cast<const uint4*>(sv + swz(rb, chunk)), vb);
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma16(s, ka[2 * ks], kb[2 * ks], ka[2 * ks + 1], kb[2 * ks + 1], qh[2 * ks], qh[2 * ks + 1]);
    const int pa = base + ra, pb = base + rb;
    const bool oka = pa < tend && pa <= seq;
    const bool okb = pb < tend && pb <= seq;
    const float x0 = oka ? s[0] * qscale : -INFINITY, x1 = oka ? s[1] * qscale : -INFINITY;
    const float x2 = okb ? s[2] * qscale : -INFINITY, x3 = okb ? s[3] * qscale : -INFINITY;
    float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, off));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, off));
    }
    const float mn0 = fmaxf(st.m[0], mx0), mn1 = fmaxf(st.m[1], mx1);
    const float al0 = exp2f(st.m[0] - mn0), al1 = exp2f(st.m[1] - mn1);
    st.m[0] = mn0; st.m[1] = mn1;
    const float p0 = exp2f(x0 - mn0), p1 = exp2f(x1 - mn1), p2 = exp2f(x2 - mn0), p3 = exp2f(x3 - mn1);
    st.l[0] = st.l[0] * al0 + p0 + p2;
    st.l[1] = st.l[1] * al1 + p1 + p3;
    const uint32_t b0 = movt(pack_h2(p0, p1)), b1 = movt(pack_h2(p2, p3));
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      float* o = st.o[mt];
      o[0] *= al0; o[1] *= al1; o[2] *= al0; o[3] *= al1;
      mma16(o, movt(va[2 * mt]), movt(va[2 * mt + 1]), movt(vb[2 * mt]), movt(vb[2 * mt + 1]), b0, b1);
    }
  }
}

__device__ __forceinline__ int tiles_of(int sq) { const int t = (sq + BN - 1) / BN; return t > 0 ? t : 1; }
__device__ __forceinline__ int nch_of(int sq) { return (tiles_of(sq) + DFCH - 1) / DFCH; }

template <bool P1>
__global__ void __launch_bounds__(NT, DFLB) df_kernel(DFP p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sK = smem;
  uint8_t* sV = smem + NS * BN * RB;
  uint8_t* sN = smem + SM_PIPE;
  int* ptsm = reinterpret_cast<int*>(sN + SM_N);
  uint8_t* stash = reinterpret_cast<uint8_t*>(ptsm + NS * BN);
  int* sseq = reinterpret_cast<int*>(stash + 2 * STASH);
  int4* sdesc = reinterpret_cast<int4*>(sseq + MAXB);
  int* sflag = reinterpret_cast<int*>(sdesc + 4);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = lane >> 2, c = lane & 3, hk = warp & 1, part = warp >> 1;
  const int HG = p.HKV / KH, NG = p.NG;
  int* tick = p.ctr;
  const int OPD = (NG + 1) & ~1, OEX = OPD + 2 * NG;   // pd2 must be 8-byte aligned (v2 load): pad after tick[]
  int* pd2 = p.ctr + OPD;   // per group {partial count, done tiles} (adjacent: one 8-byte acquire load reads both)
  int* exitc = p.ctr + OEX;
  const int QKVW = (2 * p.HQ + 2 * p.HKV) * 64;
  const int64_t RS = (int64_t)p.HKV * 64;
  const int ncta = gridDim.x, cta = blockIdx.x;
  const int g0 = (int)(((int64_t)cta * NG) / ncta);
#if DFTL
  unsigned long long T0 = gtime(), T1 = 0, T2 = 0, TS = 0;
  int NTL = 0, NFL = 0, NMG = 0;
  unsigned long long TWC = 0, TWB = 0, TCC = 0, tcl = 0;
#endif

  // ---- scheduler state (warp SW; every lane holds the same values) ----
  // Tickets are tile indices: a grab takes k tiles (atomicAdd k), k = 4 while the group has plenty left, then 2, then 1,
  // so the last tiles of every group are handed out one by one (short tail). Grabs are synchronous (scheduler warp only).
  int s_job = 0;
  int s_cg = -1, s_t0 = 0, s_cj = 0, s_cn = 0, s_ng = g0, s_last = -1, s_slot = 0, s_bh = 0, s_k = DFCH, s_tk = 0;
  if (warp == SW && lane == 0) s_tk = atomicAdd(tick + g0, DFCH);   // grabs are requested one grab ahead
  const int cpg = max(1, ncta / NG);
  for (int i = tid; i < p.B; i += NT) sseq[i] = __ldg(p.seq + i);
  const float kscale = __ldg(p.ksc), vscale = __ldg(p.vsc);
  const float qscale = p.qscale * kscale * QSCALE_F8;
  __syncthreads();

  auto sched = [&]() -> int4 {
    while (true) {
      if (s_cg >= 0 && s_cj < s_cn) {
        int4 d;
        d.x = s_cg;
        d.y = (s_t0 + s_cj) * BN;
        d.z = ((s_t0 + s_cj == 0) ? 1 : 0) | (s_cg != s_last ? 2 : 0) | s_bh;
        d.w = s_slot;
        s_last = s_cg;
        ++s_cj;
        return d;
      }
      if (s_ng < 0) return make_int4(-1, 0, 0, 0);
      const int T = tiles_of(sseq[s_ng / HG]);
      const int t = __shfl_sync(0xffffffff, s_tk, 0);
      if (t < T) {
        if (s_ng != s_cg) {
          int sl = 0;
          if (lane == 0) sl = atomicAdd(pd2 + 2 * s_ng, 1);
          s_slot = __shfl_sync(0xffffffff, sl, 0);
          s_bh = ((s_ng / HG) << 2) | ((s_ng % HG) << 14);
        }
        s_cg = s_ng; s_t0 = t; s_cj = 0;
        s_cn = min(s_k, T - t);
        const int rem = T - t - s_cn;
        s_k = rem > 2 * cpg * DFCH ? DFCH : (rem > cpg * DFCH / 2 ? (DFCH + 1) / 2 : 1);
        if (lane == 0) s_tk = atomicAdd(tick + s_cg, s_k);
        continue;
      }
      // group s_ng ran dry: move to the group with the most tiles left (ties rotated by CTA)
      long long best = -1;
      for (int g = lane; g < NG; g += 32) {
        const int rem = tiles_of(sseq[g / HG]) - __ldcg(tick + g);
        if (rem > 0) {
          int rot = g - cta % NG; if (rot < 0) rot += NG;
          const long long key = ((long long)rem << 32) | ((long long)(NG - rot) << 12) | g;
          if (key > best) best = key;
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const long long o = __shfl_xor_sync(0xffffffff, best, off);
        if (o > best) best = o;
      }
      if (best < 0) { s_ng = -1; if (lane == 0) s_job = atomicAdd(p.ctr + OEX + 1, 1); continue; }
      s_ng = (int)(best & 4095);
      const int rem = (int)(best >> 32);
      s_k = rem > 2 * cpg * DFCH ? DFCH : (rem > cpg * DFCH / 2 ? (DFCH + 1) / 2 : 1);
      if (lane == 0) s_tk = atomicAdd(tick + s_ng, s_k);
    }
  };

  if (warp == SW) {
    const int4 d0 = sched(), d1 = sched(), d2 = sched();
    if (lane == 0) { sdesc[0] = d0; sdesc[1] = d1; sdesc[2] = d2; }
  }
  __syncthreads();

  const int lrow = tid >> 3, lch = tid & 7;
  const uint32_t sKa = (uint32_t)__cvta_generic_to_shared(sK);
  const uint32_t stA = (uint32_t)__cvta_generic_to_shared(stash);
  uint32_t dsto[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) dsto[i] = sKa + swz(lrow + 16 * i, lch);

  auto pt_issue = [&](int t, const int4 d) {
    if (tid < BN) {
      int* slot = ptsm + (t % NS) * BN + tid;
      const int pos = d.y + tid;
      const int b = (d.z >> 2) & 4095;
      if (d.x >= 0 && pos < sseq[b]) {
        const int* src = p.pt + (int64_t)b * p.pt_stride + (P1 ? pos : pos / p.page);
        const uint32_t sa = (uint32_t)__cvta_generic_to_shared(slot);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sa), "l"(src) : "memory");
      } else {
        *slot = -1;
      }
    }
  };
  auto ring_issue = [&](int t) {
    const int4 d = sdesc[t & 3];
    if (d.x >= 0 && tid < NTC) {
      const int b = (d.z >> 2) & 4095, hg = d.z >> 14;
      const uint8_t* kcb = p.kc + hg * KH * 64 + lch * 16;
      const uint8_t* vcb = p.vc + hg * KH * 64 + lch * 16;
      const int stg = t % NS;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = lrow + 16 * i;
        const int v = ptsm[stg * BN + row];
        const bool ok = v >= 0;
        const int64_t rid = ok ? (P1 ? (int64_t)v : (int64_t)v * p.page + (d.y + row) % p.page) : 0;
        const uint32_t dd = dsto[i] + stg * BN * RB;
        cp_async16s(dd, kcb + rid * RS, ok);
        cp_async16s(dd + NS * BN * RB, vcb + rid * RS, ok);
      }
      if (d.z & 3) {   // group start: raw queries (+ new token's raw K/V and cache row) into stash t % 2
        const uint32_t sb = stA + (t & 1) * STASH;
        const __nv_bfloat16* row = p.qkv + (int64_t)b * QKVW;
        cp_async16a(sb + tid * 16, row + hg * KH * G * 64 + tid * 8);
        if (d.z & 1) {
          if (tid < 16) cp_async16a(sb + 2048 + tid * 16, row + (p.HQ + hg * KH) * 64 + tid * 8);
          else if (tid < 32) cp_async16a(sb + 2304 + (tid - 16) * 16, row + (p.HQ + p.HKV + hg * KH) * 64 + (tid - 16) * 8);
          else if (tid == 32) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sb + 2560), "l"(p.loc + b) : "memory");
        }
      }
    }
    pt_issue(t + 1, sdesc[(t + 1) & 3]);
    cp_commit();
  };

  // prologue: tile 0's page-table entries directly, then the ring
  {
    const int4 d = sdesc[0];
    if (tid < BN) {
      const int pos = d.y + tid;
      int v = -1;
      const int b = (d.z >> 2) & 4095;
      if (d.x >= 0 && pos < sseq[b])
        v = __ldg(p.pt + (int64_t)b * p.pt_stride + (P1 ? pos : pos / p.page));
      ptsm[tid] = v;
    }
  }
  __syncthreads();
  ring_issue(0);

  StateD st;
  uint32_t qh[8];
  int gcur = -1, cslot = 0, units = 0, cseq = 0, cb = 0, chg = 0;

  auto flush = [&]() {
    float* so = reinterpret_cast<float*>(sN);   // [2][NCOL][64]
    float* sm = so + 2 * NCOL * 64;             // [2][NCOL]
    float* sl = sm + 2 * NCOL;
    float l0 = st.l[0], l1 = st.l[1];
    #pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      l0 += __shfl_xor_sync(0xffffffff, l0, off);
      l1 += __shfl_xor_sync(0xffffffff, l1, off);
    }
    const int col0 = part * NCOL + hk * G + 2 * c;
    if (warp < 4) {
    if (r == 0) {
      sm[col0] = st.m[0]; sm[col0 + 1] = st.m[1];
      sl[col0] = l0; sl[col0 + 1] = l1;
    }
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      #pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int pd = DFCVT ? 16 * (r >> 1) + 4 * mt + 2 * hi + (r & 1) : 16 * (r >> 1) + 4 * mt + hi + 2 * (r & 1);
        so[col0 * 64 + pd] = st.o[mt][2 * hi];
        so[(col0 + 1) * 64 + pd] = st.o[mt][2 * hi + 1];
      }
    }
    }
    __syncthreads();
    const int64_t pbase = ((int64_t)gcur * p.slotcap + cslot) * NCOL;
    for (int col = warp; col < NCOL && warp < 4; col += 4) {
      float m = sm[col], l = sl[col];
      float o0 = so[col * 64 + 2 * lane], o1 = so[col * 64 + 2 * lane + 1];
      const float m2 = sm[NCOL + col], l2 = sl[NCOL + col];
      const float mm = fmaxf(m, m2), w1 = exp2f(m - mm), w2 = exp2f(m2 - mm);
      l = l * w1 + l2 * w2;
      o0 = o0 * w1 + so[(NCOL + col) * 64 + 2 * lane] * w2;
      o1 = o1 * w1 + so[(NCOL + col) * 64 + 2 * lane + 1] * w2;
      __stcg(reinterpret_cast<float2*>(p.po + (pbase + col) * 64 + 2 * lane), make_float2(o0, o1));
      if (lane == 0) __stcg(reinterpret_cast<float2*>(p.pml + (pbase + col) * 2), make_float2(mm, l));
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(pd2 + 2 * gcur + 1, units);
#if DFTL
    ++NFL;
#endif
  };

  for (int it = 0;; ++it) {
    const int4 d = sdesc[it & 3];
    if (d.x < 0) break;
#if DFTL
    const unsigned long long tw0 = clock64();
#endif
    cp_wait<0>();
#if DFTL
    const unsigned long long tw1 = clock64();
#endif
    __syncthreads();
#if DFTL
    const unsigned long long tw2 = clock64();
    if (it > 0) { TWC += tw1 - tw0; TWB += tw2 - tw1; TCC += tw0 - tcl; }
#endif
#if DFTL
    if (it == 0) T1 = gtime();
#endif
    ring_issue(it + 1);
    const uint8_t* sb = stash + (it & 1) * STASH;
    if (d.z & 2) {
      if (gcur >= 0) flush();
      gcur = d.x; cslot = d.w; units = 0;
      cb = (d.z >> 2) & 4095; chg = d.z >> 14; cseq = sseq[cb];
      st.m[0] = st.m[1] = -1e30f;
      st.l[0] = st.l[1] = 0.f;
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int e = 0; e < 4; ++e) st.o[mt][e] = 0.f;
      // queries: rmsnorm (+RoPE) -> f16 pairs (permuted d), as submission.py
      if (warp < 4) {
      const int head = hk * G + r;
      const uint4 u0 = *reinterpret_cast<const uint4*>(sb + head * 128 + 32 * c);
      const uint4 u1 = *reinterpret_cast<const uint4*>(sb + head * 128 + 32 * c + 16);
      const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
      const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
      float x[16];
      #pragma unroll
      for (int i = 0; i < 8; ++i) { x[i] = __bfloat162float(h0[i]); x[8 + i] = __bfloat162float(h1[i]); }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      const float rinv = rsqrtf(ss / 64.f + EPS);
      if (p.rope) {
        const float pos = (float)cseq;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          float sn, cs;
          const int d0 = 16 * c + 2 * i;
          rope_sincos(pos * p.invf[d0 >> 1], &sn, &cs);
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
      #pragma unroll
      for (int pp = 0; pp < 8; ++pp) qh[pp] = pack_h2(x[qbyte(pp, 0)] * rinv, x[qbyte(pp, 1)] * rinv);
      }
    }
    if (d.z & 1) {
      // the group's own key/value: rmsnorm (+RoPE) -> E4M3 (/ cache scale) -> cache + row 0 of the new-token tile
      if (warp < KH) {
        const int h2 = warp;
        const __nv_bfloat162 kk = *reinterpret_cast<const __nv_bfloat162*>(sb + 2048 + h2 * 128 + 4 * lane);
        const __nv_bfloat162 vv = *reinterpret_cast<const __nv_bfloat162*>(sb + 2304 + h2 * 128 + 4 * lane);
        const int64_t nloc = *reinterpret_cast<const int64_t*>(sb + 2560);
        float k0 = __bfloat162float(kk.x), k1 = __bfloat162float(kk.y);
        float ss = k0 * k0 + k1 * k1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
        const float rinv = rsqrtf(ss / 64.f + EPS);
        if (p.rope) {
          float sn, cs;
          rope_sincos((float)cseq * p.invf[lane], &sn, &cs);
          const float e = k0, o = k1;
          k0 = e * cs - o * sn;
          k1 = e * sn + o * cs;
        }
        k0 *= rinv; k1 *= rinv;
        const __nv_fp8x2_storage_t kq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(k0, kscale), __fdiv_rn(k1, kscale)), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t vq = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(__bfloat162float(vv.x), vscale), __fdiv_rn(__bfloat162float(vv.y), vscale)), __NV_SATFINITE, __NV_E4M3);
        const int byte = h2 * 64 + 2 * lane;
        const int so = swz(0, byte >> 4) + (byte & 15);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(sN + so) = kq;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(sN + BN * RB + so) = vq;
        const int64_t go = nloc * RS + chg * KH * 64 + byte;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(p.kc + go) = kq;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(p.vc + go) = vq;
      }
      // rows 1..63 of the new-token V tile must hold finite values (0 * NaN = NaN in the PV mma)
      for (int i = tid; i < (BN - 1) * (RB / 16); i += NT)
        *reinterpret_cast<uint4*>(sN + BN * RB + RB + 16 * i) = make_uint4(0, 0, 0, 0);
      __syncthreads();
      if (warp < 4) tile_decode(st, sN, sN + BN * RB, qh, cseq, cseq + 1, cseq, qscale, hk, part, r, c);
      ++units;
    }
    const int stg = it % NS;
    if (!DFLO && warp < 4) tile_decode(st, sK + stg * BN * RB, sV + stg * BN * RB, qh, d.y, cseq, cseq, qscale, hk, part, r, c);
    ++units;
#if DFTL
    tcl = clock64();
    ++NTL;
    const unsigned long long ts0 = clock64();
#endif
    if (warp == SW) {
      const int4 dn = sched();
      if (lane == 0) sdesc[(it + 3) & 3] = dn;
    }
#if DFTL
    TS += clock64() - ts0;
#endif
  }
  cp_wait<0>();
  __syncthreads();
#if DFTL
  T2 = gtime();
#endif
  if (gcur >= 0) flush();
  // ---- merge jobs: (group, column) pairs claimed in order; wait for the group's tile count, merge one column.
  // Every CTA is resident (grid = one wave), so waiting here cannot block the CTAs that still stream tiles.
  {
    int* jobc = p.ctr + OEX + 1;
    float* red_o = reinterpret_cast<float*>(sN);   // [8][64]
    float* red_m = red_o + 8 * 64;
    float* red_l = red_m + 8;
    if (tid == 0) sflag[2] = s_job;   // claimed by the scheduler when the work ran out
    for (int jn = 0;; ++jn) {
      if (tid == 0 && jn > 0) sflag[2] = atomicAdd(jobc, 1);
      __syncthreads();
      const int job = sflag[2];
      if (job >= NG * NCOL) break;
      const int g = job / NCOL, col = job % NCOL;
      const int b = g / HG, hg = g % HG;
      if (tid == 0) {
        const int total = tiles_of(sseq[b]) + 1;
        int v, nn;
        long long itn = 0;
        while (true) {
          asm volatile("ld.acquire.gpu.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(nn), "=r"(v) : "l"(pd2 + 2 * g) : "memory");
          if (v >= total) break;
          __nanosleep(32);
          if (++itn > (1ll << 26)) __trap();
        }
        sflag[3] = nn;
#if DFTL
        ++NMG;
#endif
      }
      __syncthreads();
      if (tid < NTC) {
        const int n = sflag[3];
        const int sg = tid >> 4, dq = tid & 15;
        const int64_t gb = (int64_t)g * p.slotcap * NCOL + col;
        float mx = -1e30f, l = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll 1
        for (int i0 = sg; i0 < n; i0 += 8 * MRGU) {
          float2 ml[MRGU]; float4 ov[MRGU];
          #pragma unroll
          for (int k = 0; k < MRGU; ++k) {
            const int i = i0 + 8 * k;
            if (i < n) {
              const int64_t e = gb + (int64_t)i * NCOL;
              ml[k] = __ldcg(reinterpret_cast<const float2*>(p.pml + e * 2));
              ov[k] = __ldcg(reinterpret_cast<const float4*>(p.po + e * 64 + 4 * dq));
            } else {
              ml[k] = make_float2(-1e30f, 0.f);
              ov[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
          float bm = mx;
          #pragma unroll
          for (int k = 0; k < MRGU; ++k) bm = fmaxf(bm, ml[k].x);
          const float sc = exp2f(mx - bm);
          l *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
          #pragma unroll
          for (int k = 0; k < MRGU; ++k) {
            const float w = exp2f(ml[k].x - bm);
            l += w * ml[k].y;
            acc.x += w * ov[k].x; acc.y += w * ov[k].y; acc.z += w * ov[k].z; acc.w += w * ov[k].w;
          }
          mx = bm;
        }
        if (dq == 0) red_m[sg] = mx;
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        float M = red_m[0];
        #pragma unroll
        for (int k = 1; k < 8; ++k) M = fmaxf(M, red_m[k]);
        const float sc = exp2f(mx - M);
        acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
        *reinterpret_cast<float4*>(red_o + sg * 64 + 4 * dq) = acc;
        if (dq == 0) red_l[sg] = l * sc;
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        if (tid < 32) {
          float o0 = 0.f, o1 = 0.f, lt = 0.f;
          #pragma unroll
          for (int k = 0; k < 8; ++k) { o0 += red_o[k * 64 + 2 * lane]; o1 += red_o[k * 64 + 2 * lane + 1]; lt += red_l[k]; }
          const float inv = vscale * QSCALE_F8 / lt;
          o0 *= inv; o1 *= inv;
          float ss = o0 * o0 + o1 * o1;
          #pragma unroll
          for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
          const float rr = rsqrtf(ss / 64.f + EPS);
          const int qhd = hg * KH * G + col;
          const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (int64_t)b * QKVW + (p.HQ + 2 * p.HKV) * 64 + qhd * 64 + 2 * lane);
          const float ga = 1.f / (1.f + __expf(-__bfloat162float(gt.x))), gb2 = 1.f / (1.f + __expf(-__bfloat162float(gt.y)));
          *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.HQ * 64 + qhd * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * rr * ga, o1 * rr * gb2);
        }
      }
      __syncthreads();
    }
  }
#if DFTL
  if (p.dbg && tid == 0) {
    unsigned long long* g = p.dbg + 32768 + (int64_t)cta * 4;
    g[0] = TWC; g[1] = TWB; g[2] = TCC; g[3] = NTL;
  }
  if (p.dbg && tid == SW * 32) {
    unsigned long long* g = p.dbg + (int64_t)cta * 8;
    g[0] = T0; g[1] = T1; g[2] = T2; g[3] = gtime(); g[4] = NTL; g[5] = NFL; g[6] = NMG; g[7] = TS;
  }
#endif
  if (tid == 0) {
    __threadfence();
    sflag[1] = atomicAdd(exitc, 1) == ncta - 1;
  }
  __syncthreads();
  if (sflag[1]) {
    __threadfence();
    for (int i = tid; i < OEX + 2; i += NT) if (i != OEX) p.ctr[i] = 0;
    __syncthreads();
    if (tid == 0) *exitc = 0;
  }
}

int64_t df_occupancy() {
  int n = 0, n2 = 0;
  cudaFuncSetAttribute(df_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL);
  cudaFuncSetAttribute(df_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, df_kernel<true>, NT, SM_TOTAL);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n2, df_kernel<false>, NT, SM_TOTAL);
  return n < n2 ? n : n2;
}

void launch_df(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
               torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
               torch::Tensor ctr, torch::Tensor dbg, int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t rope,
               int64_t ncta, int64_t slotcap, double qscale) {
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(df_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL);
               cudaFuncSetAttribute(df_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL); init = true; }
  DFP p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>(); p.seq = seq.data_ptr<int>(); p.loc = loc.data_ptr<int64_t>();
  p.ksc = ksc.data_ptr<float>(); p.vsc = vsc.data_ptr<float>(); p.invf = invf.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.po = po.data_ptr<float>(); p.pml = pml.data_ptr<float>(); p.ctr = ctr.data_ptr<int>();
  p.dbg = dbg.numel() ? reinterpret_cast<unsigned long long*>(dbg.data_ptr()) : nullptr;
  p.pt_stride = pt.stride(0); p.page = page; p.HQ = HQ; p.HKV = HKV; p.rope = rope; p.B = B;
  p.NG = B * (HKV / KH); p.slotcap = slotcap; p.qscale = (float)qscale;
  if (page == 1) df_kernel<true><<<(int)ncta, NT, SM_TOTAL, at::cuda::getCurrentCUDAStream()>>>(p);
  else df_kernel<false><<<(int)ncta, NT, SM_TOTAL, at::cuda::getCurrentCUDAStream()>>>(p);
}

"""

DF_CPP = """
int64_t df_occupancy();
void launch_df(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc,
               torch::Tensor ksc, torch::Tensor vsc, torch::Tensor invf, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
               torch::Tensor ctr, torch::Tensor dbg, int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t rope,
               int64_t ncta, int64_t slotcap, double qscale);
"""

_DFMOD = None
AGDF = True
AG_DBG = {}
AG_CH = 4
# measured crossover (tools/scr/sweep.py q_len 1, ctx 80k): the split-K path is level below ~14 reqs, the
# work-stealing kernel wins above (b16 +3%, b24 +5%, b32 +6%, b64 +6%)
AG_DF_MINB = 14


def _dfmod():
    global _DFMOD
    if _DFMOD is None:
        _DFMOD = load_inline("muse_pvv4_df", cpp_sources=DF_CPP, cuda_sources=DF_SRC,
                             functions=["launch_df", "df_occupancy"],
                             extra_cflags=["-fvisibility=hidden"], extra_cuda_cflags=["-Xcompiler", "-fvisibility=hidden", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                             verbose=False)
    return _DFMOD


_DFOCC = {}
_DFCTR = {}


def _df_counters(n, device):
    """Work-stealing counters (tickets, partial slots, done tiles per group + exit count): the last CTA to exit
    zeroes them, so one buffer serves every launch."""
    buf = _DFCTR.get(device)
    if buf is None or buf.numel() < n:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(n, dtype=torch.int32, device=device)
        buf = _DFCTR[device] = torch.zeros(max(n, 8192), dtype=torch.int32, device=device)
    return buf


def _decfull(data, cfg, qkv, pt):
    batch = cfg["batch"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    device = qkv.device
    if device not in _NSM:
        _NSM[device] = torch.cuda.get_device_properties(device).multi_processor_count
    if device not in _DFOCC:
        _DFOCC[device] = max(1, int(_dfmod().df_occupancy()))
    ng = batch * hkv // 2
    tiles = max(1, -(-(pt.shape[1] * page) // 64))
    nchmax = -(-tiles // AG_CH)
    ncta = max(1, min(_DFOCC[device] * _NSM[device], ng * nchmax))
    slotcap = min(ncta, nchmax)
    out = torch.empty((batch, 1, hq * d), dtype=torch.bfloat16, device=device)
    po = torch.empty(ng * slotcap * 16 * 64, dtype=torch.float32, device=device)
    pml = torch.empty(ng * slotcap * 16 * 2, dtype=torch.float32, device=device)
    dbg = AG_DBG.get("buf")
    if dbg is None:
        dbg = torch.empty(0, dtype=torch.int64, device=device)
    _dfmod().launch_df(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                       data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out, po, pml,
                       _df_counters(3 * ng + 4, device), dbg, batch, hq, hkv, page, int(bool(cfg["rope_theta"])),
                       ncta, slotcap, cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E)
    return out

def _ours_kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq // hkv == 8 and hkv % 2 == 0 and 1 <= length <= 8
    qkv = data["qkv"].contiguous()
    device = qkv.device
    pt = data["page_table"]
    plan = _b1_plan(cfg, pt.shape[1] * page, device)
    if plan is not None:
        return _b1(data, cfg, qkv, plan)
    if AGDF and length == 1 and not cfg["window"] and hq == 8 * hkv and hkv % 2 == 0 and AG_DF_MINB <= batch <= 256:
        return _decfull(data, cfg, qkv, pt)
    if length > 1 and (not cfg["window"] or AXWSW) and batch * hkv // 2 >= WS_MIN_GROUPS:
        return _verify(data, cfg, qkv, pt)
    ns = _stages(length)
    s = _splits(cfg, pt.shape[1] * page, _slots(length, ns, device), _NSM.get(device))
    groups = batch * hkv // 2
    s1 = s + 1
    slots = _slots(length, ns, device)
    if AW3_MRGBIG and length == 8 and not cfg["window"] and 16 < s1 <= 128:
        # AW3: many splits (verify-1 full): round S + 1 up to a power of two the big merge handles, if it still fits
        # in one wave (co-residency of the whole group is what makes the spin safe).
        b = next(x for x in (32, 64, 128) if x >= s1)
        if b * groups <= slots:
            s, s1 = b - 1, b
    ncol = 2 * length * 8
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    po = torch.empty(groups * (s + 1) * ncol * 64, dtype=torch.float32, device=device)
    pml = torch.empty(groups * (s + 1) * ncol * 2, dtype=torch.float32, device=device)
    mrg = AW3_MRG and length > 1 and s1 * groups <= slots and (
        (s1 in (2, 4, 8, 16) and (16 * length) % s1 == 0 and 16 * length // s1 in (8, 16, 32, 64))
        or (AW3_MRGBIG and length == 8 and not cfg["window"] and s1 in (32, 64, 128)))
    _mod().launch(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                  data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out,
                  po, pml, _mcounters(groups, s + 1, device) if mrg else _counters(groups, device),
                  batch, length, hq, hkv, page, cfg["window"], int(bool(cfg["rope_theta"])), s,
                  cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, ns,
                  2 if mrg else int((s + 1) * ncol <= 0),
                  pt.shape[1] * page if (AXCAP and length > 1 and not cfg["window"] and groups == 1) else 0)
    return out


def _verify(data, cfg, qkv, pt):
    """q_len > 1: warp-specialized persistent kernel (one CTA per SM) + combine."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    device = qkv.device
    if device not in _NSM:
        _NSM[device] = torch.cuda.get_device_properties(device).multi_processor_count
    ncta = _NSM[device] * OVERRIDE.get("cps", 1)
    groups = batch * hkv // 2
    ncol = 2 * length * 8
    est = ncta / groups + 2
    wpc = OVERRIDE.get("wpc", 1)   # AF7: one warp per output column (fewer combine CTAs: smaller PDL tail)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    po = torch.empty(max((ncta + groups) * ncol * 64, 2 * 667648 + 8192 if OVERRIDE.get("dbg") else 0), dtype=torch.float32, device=device)
    pml = torch.empty((ncta + groups) * ncol * 2, dtype=torch.float32, device=device)
    global _LAST_PO
    _LAST_PO = po
    _wsmod().launch_ws(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                     data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out, po, pml,
                     batch, length, hq, hkv, page, cfg["window"], int(bool(cfg["rope_theta"])), ncta,
                     cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, wpc, OVERRIDE.get("dbg", 0))
    return out


# ====================================================================================================
# Public kernel (renamed copy, see header)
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
  reduction), a flat kernel (one CTA pass over all reqs' keys, for full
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

from typing import TypedDict

import torch


# ---- shapes the kernel supports (see _supported) ----
_vj_HEAD_DIM = 64            # head_dim of the supported layout
_vj_Q_HEADS_PER_PAIR = 16    # query heads per KV-head pair (the kernel's unit of work)
_vj_SUPPORTED_Q_LENS = (1, 8)
_vj_MAX_BATCH = 512
_vj_MAX_REQUEST_PAIRS = 4096  # batch * (num_kv_heads // 2)

# ---- indexing ----
_vj_TILE_KEYS = 64            # keys per pipeline tile
_vj_INDEX_LIMIT = 1 << 31    # 32-bit indexing bound checked by _fits

# ---- scratch buffers ----
_vj_WORKSPACE_MIN_ROWS = 1 << 15  # _workspace grows to at least this many rows

_vj_LOG2E = 1.4426950408889634  # log2(e), to full double precision

# ---- packed kernel-mode bitfield (the `tma` argument to run) ----
# bit 1: cooperative finalize; bit 16: PDL.
_vj_COOP_BIT = 1   # bit 1: cooperative finalize
_vj_PDL_BIT = 16   # bit 16: programmatic dependent launch

# ---- per-(request, KV pair) launch grid: the per-request grids run slightly
# below the CTA target, leaving headroom for the finalize tail ----
_vj_PLAN_HEADROOM_NUM = 21
_vj_PLAN_HEADROOM_DEN = 22


class _vj_Config(TypedDict):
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


class _vj_Inputs(TypedDict):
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
    config: _vj_Config


_vj_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
#define attn_kernel vjxv4_attn_kernel
#define Params vjxv4_Params
#define Cfg vjxv4_Cfg
#define Smem vjxv4_Smem
#define launch vjxv4_launch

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
constexpr int MAXB = 512;               // flat partition: reqs per call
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
// each CTA finalizes its own slice of all reqs' rows (sum the copies, normalize, rmsnorm * gate, store,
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
  
  
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all reqs' keys laid end to end (equal work)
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
    if (fpart && p.B > 32) {   // many reqs: the generic partition by lane 0 (after the whole prefix sum)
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
      // segment list: the reqs with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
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


_vj_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""


_vj_MOD = None
_vj_INV_FREQ = {}
_vj_WS = {}
_vj_NUM_SMS = {}


def _vj_cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


# Per-shape launch overrides measured on the judge's H200:
# (batch, q_len, sliding, kv pairs) -> plan fields.
_vj_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}



def _vj_build(tag="", flags=()):
    # Fixed build: sm_90a only.
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=f"okc_attn_pvv4_v298{tag}_90a",
        cpp_sources=_vj_CPP_SRC,
        cuda_sources=_vj_CUDA_SRC,
        functions=["run"],
        extra_cflags=["-fvisibility=hidden"],
        extra_cuda_cflags=["-Xcompiler", "-fvisibility=hidden", "-O3", "-gencode=arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", *flags],
        verbose=False,
    )


def _vj_module():
    global _vj_MOD
    if _vj_MOD is None:
        _vj_MOD = _vj_build()
    return _vj_MOD


def _vj_inv_freq(theta, device, n_pairs=_vj_HEAD_DIM // 2):
    """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair."""

    def make():
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
        else:
            t = torch.zeros(n_pairs, device=device)
        return t.float().contiguous()

    return _vj_cached(_vj_INV_FREQ, (float(theta), str(device), n_pairs), make)


def _vj_workspace(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them)."""
    key = str(device)
    ws = _vj_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * _vj_HEAD_DIM:
        n = max(n_rows, _vj_WORKSPACE_MIN_ROWS)
        ws = (torch.zeros(n * _vj_HEAD_DIM, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        _vj_WS[key] = ws
    return ws


def _vj_num_sms(device):
    return _vj_cached(_vj_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)


def _vj_splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def _vj_copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def _vj_headroom(target):
    """The per-request grids run slightly below the CTA target."""
    return (target * _vj_PLAN_HEADROOM_NUM) // _vj_PLAN_HEADROOM_DEN


def _vj_plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    reqs; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = _vj_num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= _vj_MAX_BATCH:
        # Full layer, several reqs: equal shares of all reqs' keys, one CTA pass per SM pair.
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + _vj_TILE_KEYS - 1) // _vj_TILE_KEYS)
    reqs = B * pairs
    if not window:
        # One long request: plain split-KV over 2 CTAs per SM (clusters slower here).
        if L == 8:
            n = _vj_splits(tiles, _vj_headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_vj_copies(n, 8))
        n = _vj_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_vj_copies(n, 4), coop=0)
    if L == 1 and reqs < 24:
        # Few reqs, sliding: plain split-KV with one tile per CTA and a single workspace copy.
        n = _vj_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        # q_len 8, few reqs: plain split-KV with one tile per CTA and the cooperative finalize
        # (every CTA normalizes a slice of the rows) beats clusters.
        n = _vj_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        # q_len 8, many reqs: plain split-KV with about one CTA per SM, plus the cooperative finalize.
        n = _vj_splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        # Many reqs: clusters no longer fit one CTA per SM, so plain split-KV spreads evenly.
        n = _vj_splits(tiles, target // reqs)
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
        n = _vj_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_vj_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_vj_copies(ncl, 4))


def _vj_launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _vj_plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = _vj_TUNED.get((B, L, bool(window), pairs))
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
                plan["nc"] = _vj_copies(plan["ncl"], 4)
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else _vj_copies(plan["n_splits"], 4)
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    # Cooperative finalize (all CTAs resident): only for the long single-request grids, whose last-CTA
    # finalize reads and zeroes tens of KB from one SM; the short sliding grids finalize faster in one CTA.
    if flat:   # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(L == 8 and
                                        n_splits * pairs <= 2 * _vj_num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * _vj_num_sms(device))))
    use_pdl = bool(pdl)
    # tma packs the kernel-mode bitfield: bit 1 = cooperative finalize, bit 16 = PDL.
    tma = int(plan.get("tma", 0)) | (coop << _vj_COOP_BIT) | (int(use_pdl) << _vj_PDL_BIT)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _vj_workspace(B * pairs * nc * L * _vj_Q_HEADS_PER_PAIR, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _vj_LOG2E
    (_mod or _vj_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _vj_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, tma)
    return out


def _vj_supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == _vj_HEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in _vj_SUPPORTED_Q_LENS and cfg["batch"] <= _vj_MAX_BATCH and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= _vj_MAX_REQUEST_PAIRS)


def _vj_rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _vj_rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = _vj_inv_freq(theta, x.device, d // 2)
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _vj_fallback(data):
    """Plain PyTorch path for shapes the CUDA kernel does not cover (other q_len / head layouts)."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _vj_rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _vj_rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _vj_rope(q, pos, cfg["rope_theta"]), _vj_rope(k, pos, cfg["rope_theta"])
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
    out = _vj_rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _vj_fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < _vj_INDEX_LIMIT and data["page_table"].numel() < _vj_INDEX_LIMIT
            and out_elems < _vj_INDEX_LIMIT)


def _vj_kernel_fn(data: _vj_Inputs) -> torch.Tensor:
    if not _vj_supported(data["config"]) or not _vj_fits(data):
        return _vj_fallback(data)
    return _vj_launch(data)


def _pv_ours(cfg):
    B, L, W = cfg["batch"], cfg["q_len"], bool(cfg["window"])
    return bool((L not in (1, 8)) or (W and ((L == 1 and B <= 18) or (L == 8 and B == 1))))


def kernel_fn(data: Inputs) -> torch.Tensor:
    if _pv_ours(data["config"]):
        return _ours_kernel_fn(data)
    return _vj_kernel_fn(data)
