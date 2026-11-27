// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 gauravjain14 (Open Kernel Challenge entry "okc-kernels")
// SPDX-FileCopyrightText: 2026 SGLang contributors
//
// Ported from https://github.com/gauravjain14/okc-kernels, muse_attention_decode,
// milestone 10 build.py: the q_len-8 full-context kernel `xd_v8f` (module XD,
// XC_END = 0) and its helpers.
// FA3 contract: page size 1; lengths include the block;
// Q/K round at fused QK-norm's BF16 boundaries; cache bytes use torch float8_e4m3fn rounding;
// BF16 output uses rms_norm_gate. Scores/state/accumulators are FP32;
// MUFU exp2, RNE E4M3 P, exact row maxima and pre-rounding FP32 row sums match FA3 FP8 (two tiles per QK pair).
// Per KV-head pair: 1024 start units, past tokens, 512 new-block units per request; G equal slices.
// Two 256-thread lanes use 64-token tiles; split requests publish normalized FP32 partials;
// the last K arrivals combine row slices.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#include "verify_attention_norm_gate.cuh"

namespace sglang {
namespace muse_verify_full {

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
#define HD 64
#define NEG_INF __int_as_float(0xff800000)

/// \brief Kernel arguments. `cache_seqlens[b]` counts the block's 8 tokens; `page_table[b]` holds token slots.
struct Params {
  const u16* qkv;             // [B * 8, qkv_stride] bf16: q | k | v | gate
  const long long* cache_loc; // [B * 8] cache rows of the new tokens
  const int* cache_seqlens;   // [B] past tokens + 8
  unsigned char* k_cache;
  unsigned char* v_cache;
  const int* page_table;
  u16* out;
  float* ws;                  // [hp][G][2] partial slots of SLOT floats
  int* counters;              // [hp][2048] self-resetting arrival counters, zero between calls
  long long B, pt_stride, hkv, hq, qkv_stride, G, ptn, nu32;
  float sm_scale_log2, qk_norm_eps, o_norm_eps;
  int comb_bytes;
  bool norm_wide;             // rms_norm_gate's row split for this batch: 8 threads of 8 columns (else 16 of 4)
};

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
/// \brief Two floats to E4M3 (round to nearest even, saturating), `lo` in the low byte.
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
/// \brief torch's bfloat16 -> float8_e4m3fn on Hopper in CUDA 13 builds (ATen Copy.cu): this cvt
/// of the widened value with a zero high lane (`__nv_cvt_bfloat16raw_to_fp8`, `__NV_SATFINITE`).
__device__ __forceinline__ u32 e4m3_torch(float x) { return e4m3x2(x, 0.f); }
__device__ __forceinline__ u32 e4m3x4_torch(float a, float b, float c, float d) {
  return e4m3_torch(a) | (e4m3_torch(b) << 8) | (e4m3_torch(c) << 16) | (e4m3_torch(d) << 24);
}
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf16_round(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
/// \brief wgmma shared-memory matrix descriptor (addr, leading / stride byte offsets, swizzle mode).
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
#define WG_ACC32 "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
    "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
    "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), \
    "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define WG_REGS32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23," \
    "%24,%25,%26,%27,%28,%29,%30,%31}"
/// \brief D[64 x 64] (+)= A[64 x 32] E4M3 (registers) * B (smem descriptor), FP32 accumulate.
template <int ACC> __device__ __forceinline__ void wg_n64(float (&d)[32], const u32 (&a)[4], u64 desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_REGS32 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : WG_ACC32 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(ACC));
}
#undef WG_ACC32
#undef WG_REGS32
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ int xd_atom_relaxed(int* p, int v) {
  int old; asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
__device__ __forceinline__ void xd_fence_acqrel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ int xd_ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ long long xd_fdiv(long long a, long long d) { return (long long)((double)a / (double)d); }
__device__ __forceinline__ void xd_prefetch_l2_last(const void* a) {
  asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(a));
}
/// \brief A predicated 16-B cp.async with an L2 cache-hint policy (the K/V stream is read once: evict first).
__device__ __forceinline__ void cp16zp(u32 dst, const void* src, bool v, unsigned long long pol) {
  asm volatile("{\n.reg .pred q;\nsetp.eq.b32 q, %2, 0;\ncp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, q, %3;\n}\n"
               :: "r"(dst), "l"(src), "r"((int)v), "l"(pol) : "memory");
}
__device__ __forceinline__ unsigned long long w11_pol() {
  unsigned long long p_; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p_)); return p_;
}

#define WG_VTB 2048   // bytes of one V^T block: 32 tokens x 64 columns of fp8 (wgmma B operand, N = 64)
#define P_LOG2 8.f    // P is stored as 2^8 * 2^(s*c - m): a power-of-two scale that keeps small weights in E4M3
#define XD_L 8
#define XD_R 128      // rows of a (KV-head pair, request): 8 tokens x 16 query heads
#define XD_TT 64      // tokens per tile
#define XD_STG 16384  // bytes per K | V stage
#define XD_PFS 8      // page-table ring depth (tiles)
#define XD_PTW 80     // ints per page-table ring entry (64 + the 4-int alignment shift)
#define XD_NVB 2      // V^T blocks per warpgroup
#define XD_SLOT (XD_R * (HD + 2))   // floats of one partial slot: O / l [128][64] | m [128] | l [128]
#define XD_DST 5      // K/V ring depth per lane (stages)
#define XD_NEWW 512   // split units of a request's new block
#define XD_OVH 1024   // split units at a request's start (paid by the CTA whose range crosses into it)
#define XD_KMAX 5     // combiners per split request

/// \brief One warpgroup's running softmax state: O [64 rows x 64], this thread's share of its two row sums
/// (a quad of threads holds a row's keys), row maxes (log2 units, scaled).
struct WGS { float o[32]; float l[2]; float m[2]; };
struct WGC { u64 kd; u64 vd; u32 ldsm; u32 stsm; };
__device__ __forceinline__ void wg_setup(WGS& w, WGC& c, u32 rb, u32 vb, int h, int wgw, int lane) {
#pragma unroll
  for (int i = 0; i < 32; ++i) w.o[i] = 0.f;
  w.l[0] = w.l[1] = 0.f;
  w.m[0] = w.m[1] = NEG_INF;
  const int k = lane >> 3, r = lane & 7;
  c.kd = gdesc(rb + h * 64, 16, 1024, 1);
  c.vd = gdesc(vb, 128, 256, 0);
  c.ldsm = rb + 8192 + (8 * k + r) * 128 + (((h * 4 + wgw) ^ r) << 4);
  c.stsm = vb + (2 * wgw + (k & 1)) * 256 + (k >> 1) * 128 + r * 16;
}
/// \brief 64-token QK/softmax/PV tile; FP32 scores/state/accumulators.
/// FA3 row sums use MUFU exp2 weights before RNE E4M3 P rounding.
/// \param st    byte offset of the K | V stage inside the ring
/// \param lo,hi per row-half: keys [lo, hi) of the tile are attended when `need_mask`
__device__ __forceinline__ void xd_tile(WGS& w, const WGC& c, const u32 (&qa)[2][4], u32 st, int q, int barid,
                                        bool need_mask, const int (&lo)[2], const int (&hi)[2], float sc) {
  float s[32];
  const u64 dk = c.kd + (st >> 4);
  wg_fence();
  wg_n64<0>(s, qa[0], dk);
  wg_n64<1>(s, qa[1], dk + 2);
  wg_commit();
  {   // V rows of the stage -> V^T (fp8 pairs transposed by ldmatrix / stmatrix)
    u32 x[2][4];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) ldsm4t(c.ldsm + st + nb * 4096, x[nb][0], x[nb][1], x[nb][2], x[nb][3]);
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
      stsm4(c.stsm + nb * WG_VTB, prmt(x[nb][0], x[nb][1], 0x6420), prmt(x[nb][0], x[nb][1], 0x7531),
            prmt(x[nb][2], x[nb][3], 0x6420), prmt(x[nb][2], x[nb][3], 0x7531));
  }
  wg_wait<0>();
  reg_fence(s);
  if (need_mask) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tt = 8 * i + 2 * q + e;
          if (tt < lo[rh] || tt >= hi[rh]) s[4 * i + 2 * rh + e] = NEG_INF;
        }
  }
  float alpha[2], ms[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float m0 = NEG_INF;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      m0 = fmaxf(m0, fmaxf(fmaxf(s[8 * i + 2 * rh], s[8 * i + 2 * rh + 1]), fmaxf(s[8 * i + 4 + 2 * rh], s[8 * i + 5 + 2 * rh])));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    const float mnew = fmaxf(w.m[rh], m0 * sc);
    ms[rh] = mnew == NEG_INF ? 0.f : mnew;
    alpha[rh] = ex2(w.m[rh] - ms[rh]);
    w.m[rh] = mnew;
  }
  u32 pa[2][4];
  float ls[2] = {0.f, 0.f};
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    float e[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) e[i] = ex2(fmaf(s[16 * nb + i], sc, P_LOG2 - ms[(i >> 1) & 1]));
#pragma unroll
    for (int i = 0; i < 16; ++i) ls[(i >> 1) & 1] += e[i];
    pa[nb][0] = e4m3x4(e[0], e[1], e[4], e[5]);
    pa[nb][1] = e4m3x4(e[2], e[3], e[6], e[7]);
    pa[nb][2] = e4m3x4(e[8], e[9], e[12], e[13]);
    pa[nb][3] = e4m3x4(e[10], e[11], e[14], e[15]);
  }
  fence_async();
  bar_sync(barid, 128);
  float t[32];
  wg_fence();
  wg_n64<0>(t, pa[0], c.vd);
  wg_n64<1>(t, pa[1], c.vd + (WG_VTB >> 4));
  wg_commit();
  wg_wait<0>();
  reg_fence(t);
#pragma unroll
  for (int i = 0; i < 32; ++i) w.o[i] = fmaf(w.o[i], alpha[(i >> 1) & 1], t[i]);
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) w.l[rh] = fmaf(w.l[rh], alpha[rh], ls[rh]);
}

__device__ __forceinline__ uint2 xd_gate(const Params& p, int hp, int b, int r, int c4) {
  const int j = r >> 4, hl = r & 15;
  return __ldg((const uint2*)(p.qkv + ((long long)b * XD_L + j) * p.qkv_stride + (long long)(p.hq + 2 * p.hkv) * HD
                              + (long long)(hp * 16 + hl) * HD + c4 * 4));
}
/// \brief Epilogue of row r (token r >> 4, head r & 15), columns 4 c4 .. +3, from its accumulators and row sum l:
/// FA3's BF16 output, then rms_norm_gate over the row's 16 lanes.
__device__ __forceinline__ void xc_epi16(const Params& p, int hp, int b, int r, int c4, float4 acc, float l, uint2 gr,
                                         bool store) {
  const float inv = muse_verify::fa3_inv_sum(l);
  const float a0 = muse_verify::fa3_out(acc.x, inv), a1 = muse_verify::fa3_out(acc.y, inv);
  const float a2 = muse_verify::fa3_out(acc.z, inv), a3 = muse_verify::fa3_out(acc.w, inv);
  const float rs = muse_verify::rms_rstd(muse_verify::row_sum_sq_x16(a0, a1, a2, a3, p.norm_wide), p.o_norm_eps);
  if (!store) return;
  const float y0 = muse_verify::norm_gate_out(a0, rs, sigmoid_gate(bf2f(gr.x & 0xffff)));
  const float y1 = muse_verify::norm_gate_out(a1, rs, sigmoid_gate(bf2f(gr.x >> 16)));
  const float y2 = muse_verify::norm_gate_out(a2, rs, sigmoid_gate(bf2f(gr.y & 0xffff)));
  const float y3 = muse_verify::norm_gate_out(a3, rs, sigmoid_gate(bf2f(gr.y >> 16)));
  const int j = r >> 4, hl = r & 15;
  *(uint2*)(p.out + ((long long)b * XD_L + j) * (p.hq * HD) + (long long)(hp * 16 + hl) * HD + c4 * 4) =
      make_uint2((u32)f2bf(y0) | ((u32)f2bf(y1) << 16), (u32)f2bf(y2) | ((u32)f2bf(y3) << 16));
}

/// \brief Dynamic shared memory of `verify_full`: slack, 2 lanes x DST stages, 4 x 2 V^T blocks, the page-table
/// ring, the new-token rows, the reduction scratch, the unit prefix, the lengths and the misc words.
SGL_DEVICE_HOST constexpr int smem_bytes() {
  return 1024 + 2 * XD_DST * XD_STG + 4 * XD_NVB * WG_VTB + 2 * XD_PFS * XD_PTW * 4 + 2048 + 512 * 4 + 257 * 8 + 256 * 4 + 64 * 4;
}

/// \brief CTA c = blockIdx.x of G takes units [c NU / G, (c + 1) NU / G) of KV-head pair blockIdx.y.
__device__ __forceinline__ void verify_full(const Params& p) {
  constexpr int L = XD_L, R = XD_R, TT = XD_TT, STG = XD_STG, PFS = XD_PFS, PTW = XD_PTW, NVB = XD_NVB;
  constexpr int NEWW = XD_NEWW, OVH = XD_OVH, DST = XD_DST, PD = DST, SLOT = XD_SLOT;
  static_assert(DST >= 4 && PFS >= PD + 2, "ring / page-table ring");
  extern __shared__ __align__(1024) unsigned char smx[];
  const u32 rb = (smem_u32(smx) + 1023u) & ~1023u;
  unsigned char* ring = smx + (rb - smem_u32(smx));                  // [2 lanes][DST][STG]
  unsigned char* vtb = ring + 2 * DST * STG;                         // [4 warpgroups][NVB][WG_VTB]
  int* ptq = (int*)(vtb + 4 * NVB * WG_VTB);                         // [2][PFS][PTW]
  unsigned char* newraw = (unsigned char*)(ptq + 2 * PFS * PTW);     // [K 1 KB | V 1 KB]: 8 new rows, stage swizzle
  float* red8 = (float*)(newraw + 2048);                             // [512] per-thread reduction partials
  long long* pre = (long long*)(red8 + 512);                         // [B + 1] unit prefix
  int* sq = (int*)(pre + 257);                                       // [256] past lengths
  int* misc = sq + 256;                                              // [64]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int li = warp >> 3, wl = warp & 7, h = wl >> 2, mt = wl & 3;   // lane li, head h, warp mt of the warpgroup
  const int wg = li * 2 + h;
  const int hp = blockIdx.y, c = blockIdx.x;
  const int B = (int)p.B, G = (int)p.G, hq = (int)p.hq;
  const int rowbytes = (int)p.hkv * HD;
  const int qh = hp * 16 + h * 8 + g;
  const u32 lring = rb + li * DST * STG;
  const u32 vt0 = smem_u32(vtb) + wg * NVB * WG_VTB;
  if (warp == 0) {   // unit prefix over the requests: pre[b] = sum of (past + NEWW + OVH) before b
    long long run_ = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      long long u = 0;
      if (b < B) {
        const int s = max(0, __ldg(p.cache_seqlens + b) - L);
        sq[b] = s;
        u = (long long)s + NEWW + OVH;
      }
      long long x = u;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const long long y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) pre[b] = run_ + x - u;
      run_ += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) pre[B] = run_;
  }
  __syncthreads();
  const long long NU = pre[B];
  long long c0, c1;
  if (NU <= p.nu32) {   // 32-bit exact split (the products fit; bound from the host)
    c0 = (long long)(((u32)c * (u32)NU) / (u32)G); c1 = (long long)(((u32)(c + 1) * (u32)NU) / (u32)G);
  } else { c0 = (long long)c * NU / G; c1 = (long long)(c + 1) * NU / G; }
  int b_begin = 0;
  if (c0 < c1) {   // count pre[b] <= c0 over b in [1, B) (strictly increasing) with ballots
    for (int b0 = 1; b0 < B; b0 += 32) {
      const int bb = b0 + lane;
      b_begin += __popc(__ballot_sync(0xffffffffu, bb < B && pre[bb] <= c0));
    }
  } else b_begin = B;
  const int cch = lane & 7, cisv = (lane >> 3) & 1, tsel = lane >> 4;   // copy role: chunk cch of K or V, token tq0 + 16 k
  const int tq0 = wl + 8 * tsel;
  const unsigned long long csrc = (unsigned long long)(cisv ? p.v_cache : p.k_cache) + hp * 128 + cch * 16;
  const u32 cdst0 = lring + cisv * (TT * 128) + tq0 * 128 + ((cch ^ wl) << 4);
  const u32 ptq_l = smem_u32(ptq + li * PFS * PTW);
  const unsigned long long w11p = w11_pol();
  int partial_cnt = 0, first_seg = 1;
  const float sc = p.sm_scale_log2;
  for (int b = b_begin; b < B; ++b) {
    if (pre[b] >= c1) break;
    const long long P0 = pre[b];
    const int seq = sq[b];
    const long long NUb = (long long)seq + NEWW;
    const long long u0 = max(max(c0, P0) - P0 - OVH, 0LL), u1 = min(c1, P0 + OVH + NUb) - P0 - OVH;
    const int npast = (int)max(0LL, min(u1, (long long)seq) - u0);
    const bool has_new = u1 == NUb;
    const bool complete = max(c0, P0) == P0 && has_new;   // covers the request's first unit and its new block
    const int ntp = (npast + TT - 1) / TT;
    const int my_n = ntp > li ? (ntp - li + 1) >> 1 : 0;   // lane li takes tiles li, li + 2, ...
    const long long eb = (long long)b * p.pt_stride + u0;   // page-table int index of segment token 0
    const int shift = (int)(eb & 3);
    const int* ptA = p.page_table + (eb - shift);
    const long long ptlim = p.ptn - (eb - shift);
    const u32 ptrd0 = ptq_l + (shift + tq0) * 4;
    auto pt_issue = [&](int t) {   // page-table chunks of lane-local tile t (warp t & 7 of the lane)
      if (t < my_n && wl == (t & 7) && lane < 17) {
        const long long off = (long long)(li + 2 * t) * TT + 4 * lane;
        const bool ok = off + 4 <= ptlim;
        cp16(ptq_l + ((t & (PFS - 1)) * PTW + 4 * lane) * 4, ok ? (const void*)(ptA + off) : (const void*)p.page_table, ok ? 16 : 0);
      }
    };
    auto issue_kv = [&](int t, int sl) {   // K/V rows of lane-local tile t into slot sl (4 copies per thread)
      if (t < my_n) {
        const u32 rd = ptrd0 + (t & (PFS - 1)) * (PTW * 4);
        int e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) asm volatile("ld.shared.b32 %0, [%1];" : "=r"(e[k]) : "r"(rd + 64 * k) : "memory");
        const u32 d = cdst0 + sl * STG;
        const int lim = npast - (li + 2 * t) * TT - tq0;   // tokens 16 k < lim are valid
#pragma unroll
        for (int k = 0; k < 4; ++k)
          cp16zp(d + 2048 * k, (const void*)(csrc + (unsigned long long)(u32)e[k] * (u32)rowbytes), 16 * k < lim, w11p);
      }
    };
    int prow[DST - 2][4];   // the prologue's page-table rows, by direct loads
#pragma unroll
    for (int t = 0; t < DST - 2; ++t)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int x = (li + 2 * t) * TT + tq0 + 16 * k;
        prow[t][k] = (t < my_n && x < npast) ? __ldg(p.page_table + eb + x) : 0;
      }
    auto kv_prologue = [&]() {
#pragma unroll
      for (int t = 0; t < DST - 2; ++t) {
        if (t < my_n) {
          const u32 d = cdst0 + t * STG;
          const int lim = npast - (li + 2 * t) * TT - tq0;
#pragma unroll
          for (int k = 0; k < 4; ++k)
            cp16zp(d + 2048 * k, (const void*)(csrc + (unsigned long long)(u32)prow[t][k] * (u32)rowbytes), 16 * k < lim, w11p);
        }
        if (t == 0) { for (int t2 = 0; t2 < PD; ++t2) pt_issue(t2); }
        pt_issue(t + PD);
        cp_commit();
      }
    };
    uint2 qx[2][4];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint2* src = (const uint2*)(p.qkv + ((long long)b * L + 2 * mt + rh) * p.qkv_stride + (long long)qh * HD);
#pragma unroll
      for (int cg = 0; cg < 4; ++cg) qx[rh][cg] = __ldg(src + 4 * cg + tig);
    }
    const int ntid = tid - 256 * (ntp & 1);   // the lane with fewer tiles builds the new block
    const bool nown = ntid >= 0 && ntid < 256;
    const int ni = (ntid >> 5) & 7, nhh = (ntid >> 4) & 1, nq4 = ntid & 15;
    uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
    long long crow = 0;
    if (has_new && nown) {
      const u16* row = p.qkv + ((long long)b * L + ni) * p.qkv_stride;
      const int kvg = hp * 2 + nhh;
      kraw = __ldg((const uint2*)(row + (long long)(hq + kvg) * HD + nq4 * 4));
      vraw = __ldg((const uint2*)(row + (long long)(hq + p.hkv + kvg) * HD + nq4 * 4));
      crow = __ldg(p.cache_loc + (long long)b * L + ni);
    }
    if (tid < 128) {   // gate rows of this request (8 tokens x 16 lines of 128 B) -> L2, kept through the K/V stream
      const int j = tid >> 4, ln = tid & 15;
      xd_prefetch_l2_last(p.qkv + ((long long)b * L + j) * p.qkv_stride + (long long)(hq + 2 * p.hkv) * HD + (long long)hp * 16 * HD + ln * 64);
    }
    if (has_new) {   // the new K rows: RMS norm, BF16 rounding, then K and V to the cache as torch would round them
      float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
      red8[tid] = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      __syncwarp();
      float ss = 0.f;
      const float4* rq = (const float4*)(red8 + (tid & ~15));
#pragma unroll
      for (int i = 0; i < 4; ++i) { const float4 x = rq[i]; ss += (x.x + x.y) + (x.z + x.w); }
      __syncwarp();
      if (nown) {
        const float rs = rsqrtf(ss * (1.0f / HD) + p.qk_norm_eps);
        const u32 kq = e4m3x4_torch(bf16_round(k0 * rs), bf16_round(k1 * rs), bf16_round(k2 * rs), bf16_round(k3 * rs));
        const u32 vq = e4m3x4_torch(bf2f(vraw.x & 0xffff), bf2f(vraw.x >> 16), bf2f(vraw.y & 0xffff), bf2f(vraw.y >> 16));
        const int kvg = hp * 2 + nhh;
        *(u32*)(p.k_cache + crow * rowbytes + kvg * HD + nq4 * 4) = kq;
        *(u32*)(p.v_cache + crow * rowbytes + kvg * HD + nq4 * 4) = vq;
        const int ch = nhh * 4 + (nq4 >> 2), wi = (nq4 & 3) * 4;
        *(u32*)(newraw + ni * 128 + ((ch ^ ni) << 4) + wi) = kq;
        *(u32*)(newraw + 1024 + ni * 128 + ((ch ^ ni) << 4) + wi) = vq;
      }
    }
    u32 qa[2][4];   // Q rows (token 2 mt + rh, head qh): RMS norm, BF16 rounding, E4M3, as wgmma A fragments
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float f[16];
#pragma unroll
      for (int cg = 0; cg < 4; ++cg) {
        const uint2 x = qx[rh][cg];
        f[4 * cg] = bf2f(x.x & 0xffff); f[4 * cg + 1] = bf2f(x.x >> 16);
        f[4 * cg + 2] = bf2f(x.y & 0xffff); f[4 * cg + 3] = bf2f(x.y >> 16);
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += f[e] * f[e];
      __syncwarp();
      red8[tid] = ss;
      __syncwarp();
      const float4 x4 = *(const float4*)(red8 + (tid & ~3));
      ss = (x4.x + x4.y) + (x4.z + x4.w);
      const float rs = rsqrtf(ss * (1.0f / HD) + p.qk_norm_eps);
      u32 w[4];
#pragma unroll
      for (int e = 0; e < 4; ++e)
        w[e] = e4m3x4(bf16_round(f[4 * e] * rs), bf16_round(f[4 * e + 1] * rs), bf16_round(f[4 * e + 2] * rs), bf16_round(f[4 * e + 3] * rs));
      qa[0][rh] = w[0]; qa[0][2 + rh] = w[1];
      qa[1][rh] = w[2]; qa[1][2 + rh] = w[3];
    }
    kv_prologue();
    if (tid == 256 && !complete) {   // combine parameters of this partial (after the burst: off the start path)
      const int q = partial_cnt;
      const long long cfl = xd_fdiv((pre[b] + 1) * G - 1, NU);
      const int P = (int)(xd_fdiv(pre[b + 1] * G - 1, NU) - cfl) + 1;
      misc[16 + 4 * q] = P;                                          // contributors
      misc[17 + 4 * q] = (int)cfl;                                   // the first contributor's CTA
      misc[18 + 4 * q] = xd_fdiv(cfl * NU, G) < pre[b] ? 1 : 0;      // its slot: b is not its first segment
      misc[19 + 4 * q] = max(max(max(1, min(R, p.comb_bytes / (P * HD * 4))), (R + P - 1) / P), (R + XD_KMAX - 1) / XD_KMAX);   // rows per combiner
    }
    WGS ws;
    WGC wc;
    wg_setup(ws, wc, rb, vt0, h, mt, lane);
    int scur = 0, siss = DST - 2;
    const int npair = (my_n + 1) >> 1;
    const int lo2[2] = {0, 0};
#pragma unroll 1
    for (int pp = 0; pp < npair - 1; ++pp) {
      cp_wait<DST - 4>();
      fence_async();
      bar_sync(1 + li, 256);
#pragma unroll
      for (int x = 0; x < 2; ++x) {   // refill: tiles 2 pp + DST - 2 (+ 1) into the two freed stages
        const int t = 2 * pp + DST - 2 + x;
        issue_kv(t, siss);
        pt_issue(t + PD);
        cp_commit();
        siss = siss == DST - 1 ? 0 : siss + 1;
      }
      const u32 st0 = (u32)((li * DST + scur) * STG);
      scur = scur == DST - 1 ? 0 : scur + 1;
      const u32 st1 = (u32)((li * DST + scur) * STG);
      scur = scur == DST - 1 ? 0 : scur + 1;
      const int hi0 = npast - (li + 4 * pp) * TT, hi1 = hi0 - 2 * TT;
      const int hia[2] = {hi0, hi0}, hib[2] = {hi1, hi1};
      xd_tile(ws, wc, qa, st0, tig, 3 + wg, false, lo2, hia, sc);
      xd_tile(ws, wc, qa, st1, tig, 3 + wg, hi1 < TT, lo2, hib, sc);
    }
    if (npair > 0) {   // last pair: no refills exist (t >= my_n): wait for everything
      const int pp = npair - 1;
      const bool two = 2 * pp + 1 < my_n;
      if (two) cp_wait<2>(); else cp_wait<0>();
      fence_async();
      bar_sync(1 + li, 256);
      const u32 st0 = (u32)((li * DST + scur) * STG);
      scur = scur == DST - 1 ? 0 : scur + 1;
      const u32 st1 = two ? (u32)((li * DST + scur) * STG) : st0;
      scur = scur == DST - 1 ? 0 : scur + 1;
      const int hi0 = npast - (li + 4 * pp) * TT;
      const int hi1 = two ? hi0 - 2 * TT : 0;
#pragma unroll 1
      for (int k2 = 0; k2 < (two ? 2 : 1); ++k2) {
        if (k2) { cp_wait<0>(); fence_async(); bar_sync(1 + li, 256); }
        const int hk = k2 ? hi1 : hi0;
        const int hi2[2] = {hk, hk};
        xd_tile(ws, wc, qa, k2 ? st1 : st0, tig, 3 + wg, hk < TT, lo2, hi2, sc);
      }
    }
    cp_wait<0>();
    if (has_new && li == (ntp & 1)) {   // the new block: K | V rows 0..7 of stage 0, the rest zero, causal mask
      bar_sync(1 + li, 256);   // both warpgroups of the lane are done with their last pair (slot 0 / V^T reuse)
      const int tl = tid & 255;
      if (tl < 128) {
        const uint4 v = ((const uint4*)newraw)[tl];
        *(uint4*)(ring + li * DST * STG + (tl >> 6) * (TT * 128) + (tl & 63) * 16) = v;
      }
      for (int i = tl; i < 56 * 8; i += 256)   // V rows 8..63 -> 0 (finite: multiplied by P = 0)
        *(uint4*)(ring + li * DST * STG + TT * 128 + 1024 + i * 16) = make_uint4(0, 0, 0, 0);
      fence_async();
      bar_sync(1 + li, 256);
      int hi[2];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) hi[rh] = 2 * mt + rh + 1;
      xd_tile(ws, wc, qa, (u32)(li * DST * STG), tig, 3 + wg, true, lo2, hi, sc);
    }
    __syncthreads();   // ring idle: merge area
    float4* xch = (float4*)ring;   // [9][256] float4: lane 1's O, then (m, l)
    const int tt = tid & 255;
    float lq[2];   // the row sums of this lane, reduced over the quad as FA3 does at the end
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      lq[rh] = ws.l[rh] + __shfl_xor_sync(0xffffffffu, ws.l[rh], 2);
      lq[rh] += __shfl_xor_sync(0xffffffffu, lq[rh], 1);
    }
    if (li == 1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) xch[k * 256 + tt] = make_float4(ws.o[4 * k], ws.o[4 * k + 1], ws.o[4 * k + 2], ws.o[4 * k + 3]);
      xch[8 * 256 + tt] = make_float4(ws.m[0], ws.m[1], lq[0], lq[1]);
    }
    __syncthreads();
    if (li == 0) {   // lane 0 folds lane 1 in, then stores the output (complete) or the partial (split request)
      const float4 ml = xch[8 * 256 + tt];
      const float m1[2] = {ml.x, ml.y}, l1[2] = {ml.z, ml.w};
      float a0[2], a1[2], M[2], Ls[2];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        M[rh] = fmaxf(ws.m[rh], m1[rh]);
        const float ms = M[rh] == NEG_INF ? 0.f : M[rh];
        a0[rh] = ex2(ws.m[rh] - ms); a1[rh] = ex2(m1[rh] - ms);
        Ls[rh] = lq[rh] * a0[rh] + l1[rh] * a1[rh];
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 x = xch[k * 256 + tt];
        ws.o[4 * k] = ws.o[4 * k] * a0[0] + x.x * a1[0];
        ws.o[4 * k + 1] = ws.o[4 * k + 1] * a0[0] + x.y * a1[0];
        ws.o[4 * k + 2] = ws.o[4 * k + 2] * a0[1] + x.z * a1[1];
        ws.o[4 * k + 3] = ws.o[4 * k + 3] * a0[1] + x.w * a1[1];
      }
      if (complete) {   // rows of this thread: r = (2 mt + rh) 16 + h 8 + g; d = 16 m + 4 tig + {0, 1, 2, 3}
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r = (2 * mt + rh) * 16 + h * 8 + g;
          const float inv = muse_verify::fa3_inv_sum(Ls[rh]);
          float v[16];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            v[4 * m] = muse_verify::fa3_out(ws.o[8 * m + 2 * rh], inv);
            v[4 * m + 1] = muse_verify::fa3_out(ws.o[8 * m + 4 + 2 * rh], inv);
            v[4 * m + 2] = muse_verify::fa3_out(ws.o[8 * m + 2 * rh + 1], inv);
            v[4 * m + 3] = muse_verify::fa3_out(ws.o[8 * m + 4 + 2 * rh + 1], inv);
          }
          const float rs = muse_verify::rms_rstd(muse_verify::row_sum_sq_x4(v, p.norm_wide), p.o_norm_eps);
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int c4 = 4 * m + tig;
            const uint2 gr = xd_gate(p, hp, b, r, c4);
            const float y0 = muse_verify::norm_gate_out(v[4 * m], rs, sigmoid_gate(bf2f(gr.x & 0xffff)));
            const float y1 = muse_verify::norm_gate_out(v[4 * m + 1], rs, sigmoid_gate(bf2f(gr.x >> 16)));
            const float y2 = muse_verify::norm_gate_out(v[4 * m + 2], rs, sigmoid_gate(bf2f(gr.y & 0xffff)));
            const float y3 = muse_verify::norm_gate_out(v[4 * m + 3], rs, sigmoid_gate(bf2f(gr.y >> 16)));
            const int j = r >> 4, hl = r & 15;
            *(uint2*)(p.out + ((long long)b * L + j) * (hq * HD) + (long long)(hp * 16 + hl) * HD + c4 * 4) =
                make_uint2((u32)f2bf(y0) | ((u32)f2bf(y1) << 16), (u32)f2bf(y2) | ((u32)f2bf(y3) << 16));
          }
        }
      } else {   // partial: O / l rows, then m and l, in slot 0 (the CTA's first segment) or 1
        const int slot = first_seg ? 0 : 1;
        float* dst = p.ws + (((long long)hp * G + c) * 2 + slot) * SLOT;
        float* dml = dst + R * HD;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r = (2 * mt + rh) * 16 + h * 8 + g;
          const float inv = muse_verify::fa3_inv_sum(Ls[rh]);   // FP32 rows of O / l, as FA3's split partials
          auto o_l = [&](int i) { return muse_verify::fa3_scale(ws.o[i], inv); };
#pragma unroll
          for (int m = 0; m < 4; ++m)
            *(float4*)(dst + r * HD + 16 * m + 4 * tig) =
                make_float4(o_l(8 * m + 2 * rh), o_l(8 * m + 4 + 2 * rh), o_l(8 * m + 2 * rh + 1), o_l(8 * m + 4 + 2 * rh + 1));
          if (tig == 0) { dml[r] = M[rh]; dml[R + r] = Ls[rh]; }
        }
      }
    }
    if (!complete) { if (tid == 0) misc[24 + partial_cnt] = b; ++partial_cnt; }
    first_seg = 0;
    __syncthreads();
  }
  if (partial_cnt == 0) return;
  // ---- end chain: arrive at each split request; the last K arrivals combine row slices of its partials ----
  int* cnt = p.counters + hp * 2048;
  if (tid == 0) {
    xd_fence_acqrel();
    int old[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) old[q] = q < partial_cnt ? xd_atom_relaxed(cnt + misc[24 + q], 1) : 0;
    xd_fence_acqrel();
#pragma unroll
    for (int q = 0; q < 2; ++q)
      if (q < partial_cnt) {
        const int P = misc[16 + 4 * q], rpc = misc[19 + 4 * q], K = (R + rpc - 1) / rpc;
        misc[3 * q] = old[q] >= P - K ? old[q] - (P - K) : -1;   // my combiner index, or none
        misc[3 * q + 2] = old[q] == P - 1;                       // the last arrival: every partial is stored
      }
  }
  __syncthreads();
  const int qfirst = (partial_cnt == 2 && !misc[2] && misc[5]) ? 1 : 0;   // the request we need not wait for first
#pragma unroll 1
  for (int qi = 0; qi < partial_cnt; ++qi) {
    const int q = qi ^ qfirst;
    const int ci = misc[3 * q];
    if (ci < 0) continue;
    const int bb = misc[24 + q];
    const int P = misc[16 + 4 * q], cf = misc[17 + 4 * q], sl0 = misc[18 + 4 * q], rpc = misc[19 + 4 * q];
    const int K = (R + rpc - 1) / rpc;
    if (tid == 0 && !misc[3 * q + 2]) { while (xd_ld_acquire(cnt + bb) < P) __nanosleep(20); }
    __syncthreads();
    const int r0 = ci * rpc, r1 = min(R, r0 + rpc);
    const int items = (r1 - r0) * 16;   // (row, 4-column chunk) items of my slice
#pragma unroll 1
    for (int i0 = 0; i0 < items; i0 += blockDim.x) {
      const int nitem = min((int)blockDim.x, items - i0);
      const int it_ = tid % nitem;
      const int r = r0 + ((i0 + it_) >> 4), c4 = (i0 + it_) & 15;
      const uint2 gr = tid < nitem ? xd_gate(p, hp, bb, r, c4) : make_uint2(0, 0);
      float wsum = 0.f, Mx = NEG_INF;
      float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
      const bool act = tid < nitem;
      const int lr = lane & 16;
      if (tid < ((nitem + 31) & ~31)) {
#pragma unroll 1
        for (int q0 = 0; q0 < P; q0 += 16) {   // 16 partials per pass: lane c4 holds (m, l) of partial q0 + c4
          const int pu = q0 + c4;
          float mu = NEG_INF, lu = 0.f;
          if (act && pu < P) {
            const float* wml = p.ws + (((long long)hp * G + cf + pu) * 2 + (pu == 0 ? sl0 : 0)) * SLOT + R * HD;
            mu = __ldcg(wml + r); lu = __ldcg(wml + R + r);
          }
          float4 o4[16];
#pragma unroll
          for (int u = 0; u < 16; ++u) {
            const int pq = q0 + u;
            o4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (act && pq < P)
              o4[u] = __ldcg((const float4*)(p.ws + (((long long)hp * G + cf + pq) * 2 + (pq == 0 ? sl0 : 0)) * SLOT + r * HD + c4 * 4));
          }
          float mx = mu;
#pragma unroll
          for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
          const float Mn = fmaxf(Mx, mx);
          const float ms = Mn == NEG_INF ? 0.f : Mn;
          const float sc0 = ex2(Mx - ms);
          const float wt = lu * ex2(mu - ms);   // x = O / l: the weight carries l
          float wsl = wt;
#pragma unroll
          for (int off = 1; off < 16; off <<= 1) wsl += __shfl_xor_sync(0xffffffffu, wsl, off);
          wsum = wsum * sc0 + wsl;
          a4.x *= sc0; a4.y *= sc0; a4.z *= sc0; a4.w *= sc0;
#pragma unroll
          for (int u = 0; u < 16; ++u) {
            const float w = __shfl_sync(0xffffffffu, wt, lr + u);
            a4.x += w * o4[u].x; a4.y += w * o4[u].y; a4.z += w * o4[u].z; a4.w += w * o4[u].w;
          }
          Mx = Mn;
        }
        xc_epi16(p, hp, bb, r, c4, a4, wsum, gr, act);
      }
      __syncthreads();
    }
    if (tid == 0) {   // the last combiner of bb resets its counters for the next call
      if (K == 1) { cnt[bb] = 0; }
      else {
        const int d = atomicAdd(cnt + 1024 + bb, 1);
        if (d == K - 1) { cnt[bb] = 0; cnt[1024 + bb] = 0; }
      }
    }
  }
}

__global__ void __launch_bounds__(512, 1) verify_full_kernel(const Params p) { verify_full(p); }

/// \brief Floats of the partial-slot workspace for `num_kv_heads` KV heads on `num_sms` SMs.
inline int64_t workspace_floats(int64_t num_kv_heads, int64_t num_sms) {
  return (num_kv_heads / 2) * num_sms * 2 * XD_SLOT;
}
/// \brief Ints of the counter workspace (zeroed once by the caller; the kernel resets what it uses).
inline int64_t counter_ints(int64_t num_kv_heads) { return (num_kv_heads / 2) * 2048; }

/// \brief Verify attention of one full-context layer: see the file comment.
void run(tvm::ffi::TensorView qkv,
         tvm::ffi::TensorView cache_loc,
         tvm::ffi::TensorView cache_seqlens,
         tvm::ffi::TensorView k_cache,
         tvm::ffi::TensorView v_cache,
         tvm::ffi::TensorView page_table,
         tvm::ffi::TensorView workspace,
         tvm::ffi::TensorView counters,
         tvm::ffi::TensorView out,
         double sm_scale_log2,
         double qk_norm_eps,
         double o_norm_eps) {
  using namespace host;
  auto B = SymbolicSize{"batch"};
  auto T = SymbolicSize{"tokens"};
  auto W = SymbolicSize{"qkv_width"};
  auto R = SymbolicSize{"cache_rows"};
  auto H = SymbolicSize{"num_kv_heads"};
  auto PW = SymbolicSize{"page_table_width"};
  auto PS = SymbolicSize{"page_table_stride"};
  auto NW = SymbolicSize{"workspace_floats"};
  auto NC = SymbolicSize{"counter_ints"};
  auto O = SymbolicSize{"out_width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({T, W}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({T}).with_dtype<int64_t>().with_device(device).verify(cache_loc);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
  TensorMatcher({R, H, 64}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache).verify(v_cache);
  TensorMatcher({B, PW}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
  TensorMatcher({NW}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(workspace);   // float4 rows
  TensorMatcher({NC}).with_dtype<int32_t>().with_device(device).verify(counters);
  TensorMatcher({T, O}).with_dtype<bf16_t>().with_device(device).verify(out);
  const int64_t batch = B.unwrap(), hkv = H.unwrap(), hq = hkv * 8;
  CHECK_HOST(T.unwrap() == batch * 8) << "verify blocks of 8 tokens: tokens " << T.unwrap() << " batch " << batch;
  CHECK_HOST(hkv % 2 == 0 && hkv >= 2) << "KV heads come in pairs, got " << hkv;
  CHECK_HOST(W.unwrap() == hq * 64 + 2 * hkv * 64 + hq * 64) << "qkv width " << W.unwrap();
  CHECK_HOST(O.unwrap() == hq * 64) << "out width " << O.unwrap();
  CHECK_HOST(batch >= 1 && batch <= 256) << "batch " << batch << " outside the kernel's 1..256";
  const DLDevice dev = device.unwrap();
  const int64_t num_sms = runtime::get_sm_count(dev.device_id);
  CHECK_HOST(NW.unwrap() >= workspace_floats(hkv, num_sms)) << "workspace too small";
  CHECK_HOST(NC.unwrap() >= counter_ints(hkv)) << "counter buffer too small";
  Params p;
  p.qkv = static_cast<const u16*>(qkv.data_ptr());
  p.cache_loc = static_cast<const long long*>(cache_loc.data_ptr());
  p.cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.k_cache = static_cast<unsigned char*>(k_cache.data_ptr());
  p.v_cache = static_cast<unsigned char*>(v_cache.data_ptr());
  p.page_table = static_cast<const int*>(page_table.data_ptr());
  p.out = static_cast<u16*>(out.data_ptr());
  p.ws = static_cast<float*>(workspace.data_ptr());
  p.counters = static_cast<int*>(counters.data_ptr());
  p.B = batch;
  p.pt_stride = PS.unwrap();
  p.hkv = hkv;
  p.hq = hq;
  p.qkv_stride = W.unwrap();
  p.G = num_sms;   // the grid is baked into CUDA graphs: its size never depends on the lengths
  p.ptn = batch * PS.unwrap();
  p.nu32 = 0xffffffffLL / (num_sms + 1);
  p.sm_scale_log2 = static_cast<float>(sm_scale_log2);
  p.qk_norm_eps = static_cast<float>(qk_norm_eps);
  p.o_norm_eps = static_cast<float>(o_norm_eps);
  p.comb_bytes = 32768;   // partial bytes one combiner folds per pass; sets the combiners per request
  p.norm_wide = muse_verify::norm_gate_wide(batch * 8, hq, dev.device_id);
  constexpr int smem = smem_bytes();
  static bool attrs_set = false;
  if (!attrs_set) {
    CHECK_CUDA(cudaFuncSetAttribute(verify_full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrs_set = true;
  }
  LaunchKernel(dim3(static_cast<unsigned>(num_sms), static_cast<unsigned>(hkv / 2)), 512, dev, smem)(verify_full_kernel, p);
}

#undef HD
#undef NEG_INF
#undef WG_VTB
#undef P_LOG2
#undef XD_L
#undef XD_R
#undef XD_TT
#undef XD_STG
#undef XD_PFS
#undef XD_PTW
#undef XD_NVB
#undef XD_SLOT
#undef XD_DST
#undef XD_NEWW
#undef XD_OVH
#undef XD_KMAX

}  // namespace muse_verify_full
}  // namespace sglang
