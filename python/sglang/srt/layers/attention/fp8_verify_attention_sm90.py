"""Split-KV attention for speculative verify blocks on SM90 (FlashAttention backend fast path).

Covers 8-token verify blocks over a paged FP8 (E4M3) KV cache with page size 1, 16 query and 2 KV heads of dim 64
per rank, causal inside the block, optionally a left window. Two producer warps gather whole 128-byte K/V rows with
cp.async (page-table entries prefetched into shared memory) into a 128-byte-swizzled ring and decode V exactly to FP16;
one consumer warpgroup per KV head computes QK^T on FP8 tensor cores from the E4M3 query (cast as the FP8
FlashAttention-3 path casts it) and the raw E4M3 keys with FP32 accumulation, keeps softmax statistics in FP32 and
runs PV with P in FP16 (FlashAttention-3 rounds P to E4M3) and FP32 accumulation.
``verify_attention_supported`` is the eligibility check; callers keep FlashAttention for everything else.
"""
from typing import Optional

import torch

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {
constexpr int D = 64, QL = 8, HQ = 16, HKV = 2, TT = 64, STAGES = 4, NT = 256, PADE = 72;
#ifndef VH_LBO
#define VH_LBO 1024
#define VH_SBO 128
#endif
constexpr int ROWS = QL * HQ;                 // 128 query rows per request (token-major, head-minor)
constexpr int RAW_STAGE = 2 * TT * HKV * D;  // K + V bytes per tile
constexpr int SM_RAW = 0;
constexpr int SM_Q = SM_RAW + STAGES * RAW_STAGE;
constexpr int SM_VH = SM_Q + ROWS * D;     // FP8 Q, one 64-row A operand per KV head
constexpr int VNT = 2, VTD = 2;  // FP16 V ring slots; the producers decode tile t - VTD at iteration t
constexpr int SM_BAR = SM_VH + VNT * HKV * TT * D * 2;  // FP16 V ring [slot][head]
constexpr int VPD = 6, VIR = 8;  // page-table prefetch distance and ring tiles
constexpr int SM_IDX = SM_BAR + 2 * STAGES * 8 + 4 * VNT * 8;
constexpr int SM_TOTAL = SM_IDX + VIR * TT * 4 + 1024;  // + alignment slack
constexpr int NCONS = 256, NPROD = 2, NTHR = NCONS + 32 * NPROD;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp16l2(uint32_t dst, uint64_t src, int bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint32_t cvt2(uint16_t x) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(x));
  return r;
}
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
  uint16_t a, b;
  asm("mov.b32 {%0,%1}, %2;" : "=h"(a), "=h"(b) : "r"(w));
  lo = cvt2(a);
  hi = cvt2(b);
}
__device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
// K-major, no swizzle: 8 rows x 16 bytes core matrices; the two 16-byte K halves of a k32 step are 128 bytes apart
// (leading byte offset), consecutive 8-row groups 512 bytes apart (stride byte offset)
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32);
}
// smem byte offset of (row, 16-byte chunk) in a 64-row x 64-byte operand of that layout
__device__ __forceinline__ int core_off(int row, int chunk) { return ((row >> 3) * 4 + chunk) * 128 + (row & 7) * 16; }
__device__ __forceinline__ void wgmma_e4m3_n64(float (&d)[8][4], uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
                 "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
                 "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                 "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
               : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ uint64_t make_desc2(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}
// O += P V: A (P, FP16) from registers, B (V, FP16) MN-major in smem (transposed operand), FP32 accumulate
__device__ __forceinline__ void wgmma_f16_rs_n64_tb(float (&d)[8][4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
                 "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
                 "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                 "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

struct Params {
  const uint8_t* q;           // [B * 8, 16, 64] FP8 E4M3
  const uint8_t* kc;          // FP8 rows: slot * row_stride + head * 64
  const uint8_t* vc;
  const int* page_table;      // [B, max_pages]
  const int* seq_lens;        // [B]: cached tokens including this block's 8
  float* opart;               // [B, nsplit, 128, 64] unnormalized
  float* ml;                  // [B, nsplit, 128, 2] (row max in log2 units, row sum)
  __nv_bfloat16* out;         // [B * 8, 16, 64]
  long kv_row_stride;
  int max_pages, nsplit, window_left;
  float scale2;               // softmax scale * log2(e)
};

__device__ __forceinline__ void mbar_init(uint32_t a, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra LAB_WAIT%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
}
// K-major, 128-byte swizzle: 8 rows x 128 bytes atoms (stride byte offset 1024)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

__global__ void __launch_bounds__(NTHR, 2) verify_attn_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);  // SW128 atoms need 1024-byte alignment
  const int s = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int seq = p.seq_lens[b];
  const int wl = p.window_left;
  const int r0 = wl >= 0 ? max(0, seq - QL - wl) : 0;
  const int base = r0 & ~(TT - 1);
  const int ntot = seq > base ? (seq - base + TT - 1) / TT : 0;
  const int t_begin = (int)((long)s * ntot / p.nsplit), t_end = (int)((long)(s + 1) * ntot / p.nsplit);
  const int ntiles = t_end - t_begin;
  const uint32_t bar0 = smem_u32(smem + SM_BAR);  // full[st] = bar0 + 8 st, empty[st] = bar0 + 8 (STAGES + st)
  if (tid == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      mbar_init(bar0 + 8 * st, 32 * NPROD);
      mbar_init(bar0 + 8 * (STAGES + st), HKV);
    }
#pragma unroll
    for (int v = 0; v < VNT; ++v) {
      mbar_init(bar0 + 8 * (2 * STAGES + v), NPROD);        // vfull[v]
      mbar_init(bar0 + 8 * (2 * STAGES + VNT + v), HKV);    // vempty[v]
    }
  }
  __syncthreads();

  if (warp >= NCONS / 32) {
    // producer warp pw: keys 32 pw .. 32 pw + 31 of each tile; lane = (16-byte chunk c of a 128-byte row, row group)
    const int pw = warp - NCONS / 32;
    const int* ptab = p.page_table + (size_t)b * p.max_pages;
    const uint32_t ring = smem_u32(smem + SM_IDX);
    auto issue_idx = [&](int t) {  // 64 page-table entries of tile t -> ring slot t % VIR (zero beyond seq)
      if (t < ntiles) {
        const int pos = base + (t_begin + t) * TT + pw * 32 + lane;
        cp4(ring + ((t % VIR) * TT + pw * 32 + lane) * 4, ptab + (pos < seq ? pos : 0), pos < seq ? 4 : 0);
      }
    };
#pragma unroll
    for (int t = 0; t < VPD; ++t) {
      issue_idx(t);
      cp_commit();
    }
    const int c = lane & 7, rsub = pw * 4 + (lane >> 3);  // rows rsub * 8 + i, i < 8
    const uint64_t kb = reinterpret_cast<uint64_t>(p.kc) + c * 16, vb = reinterpret_cast<uint64_t>(p.vc) + c * 16;
    const uint32_t rb = (uint32_t)p.kv_row_stride;
    // V of tile tc -> FP16 ring slot tc % VNT: this lane decodes token row pw * 32 + lane (both heads)
    auto decode_v = [&](int tc) {
      const int vs = tc % VNT;
      if (tc >= VNT) mbar_wait(bar0 + 8 * (2 * STAGES + VNT + vs), ((tc / VNT) - 1) & 1);
      mbar_wait(bar0 + 8 * (tc % STAGES), (tc / STAGES) & 1);
      const int tok = pw * 32 + lane;
      const uint32_t src = smem_u32(smem + SM_RAW + (tc % STAGES) * RAW_STAGE + TT * HKV * D) + tok * 128;
      const uint32_t dst = smem_u32(smem + SM_VH + vs * (HKV * TT * D * 2)) + (tok >> 3) * 1024 + (tok & 7) * 16;
#pragma unroll
      for (int jc = 0; jc < 8; ++jc) {
        uint32_t w0, w1, w2, w3;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "r"(src + ((jc ^ (tok & 7)) << 4)));
        uint32_t h[8];
        cvt4(w0, h[0], h[1]);
        cvt4(w1, h[2], h[3]);
        cvt4(w2, h[4], h[5]);
        cvt4(w3, h[6], h[7]);
        const uint32_t d = dst + (jc >> 2) * (TT * D * 2) + 2 * (jc & 3) * 128;
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(d), "r"(h[0]), "r"(h[1]), "r"(h[2]), "r"(h[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(d + 128), "r"(h[4]), "r"(h[5]), "r"(h[6]), "r"(h[7]) : "memory");
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar0 + 8 * (2 * STAGES + vs));
    };
    for (int t = 0; t < ntiles; ++t) {
      const int st = t % STAGES;
      if (t >= STAGES) mbar_wait(bar0 + 8 * (STAGES + st), ((t / STAGES) - 1) & 1);
      issue_idx(t + VPD);
      cp_commit();
      cp_wait<VPD>();  // this tile's entries landed (each warp loaded its own 32)
      __syncwarp();
      const int* rt = reinterpret_cast<const int*>(smem + SM_IDX) + (t % VIR) * TT + rsub * 8;
      const int4 r0 = *reinterpret_cast<const int4*>(rt), r1 = *reinterpret_cast<const int4*>(rt + 4);
      const int rows[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      const int pos0 = base + (t_begin + t) * TT + rsub * 8;
      const uint32_t kso = smem_u32(smem + SM_RAW + st * RAW_STAGE) + rsub * 1024;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint64_t ka, va;
        asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rows[i]), "r"(rb), "l"(kb));
        asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rows[i]), "r"(rb), "l"(vb));
        const uint32_t d = kso + i * 128 + ((c ^ i) << 4);
        const int nb = pos0 + i < seq ? 16 : 0;
        cp16l2(d, ka, nb);
        cp16l2(d + TT * HKV * D, va, nb);
      }
      cp_arrive_noinc(bar0 + 8 * st);
      if (t >= VTD) decode_v(t - VTD);
    }
    for (int tc = max(0, ntiles - VTD); tc < ntiles; ++tc) decode_v(tc);
    cp_wait<0>();
    return;
  }

  // consumers: warpgroup kh owns KV head kh (query heads 8 kh .. 8 kh + 7)
  const int g = lane >> 2, c = lane & 3;
  const int kh = warp >> 2, ctid = tid & 127;
  const int j0 = (warp & 3) * 2;  // block token of rows g (j0) and g + 8 (j0 + 1)
  {
    // FP8 Q -> smem: A operand row R = block token (R >> 3), query head kh * 8 + (R & 7)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = ctid + k * 128, R = i >> 2, part = i & 3;
      const int row = (R >> 3) * HQ + kh * 8 + (R & 7);
      *reinterpret_cast<uint4*>(smem + SM_Q + kh * (64 * D) + core_off(R, part)) =
          *reinterpret_cast<const uint4*>(p.q + ((size_t)b * ROWS + row) * D + part * 16);
    }
  }
  fence_async_smem();
  named_bar(1 + kh, 128);
  const uint64_t qdesc = make_desc(smem_u32(smem + SM_Q + kh * (64 * D)));
  uint8_t* vh = smem + SM_VH + kh * (TT * D * 2);

  float O[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int pos0 = seq - QL + j0, pos1 = pos0 + 1;  // query positions of rows g and g + 8
  const int kmin0 = wl >= 0 ? pos0 - wl : 0, kmin1 = wl >= 0 ? pos1 - wl : 0;

  for (int t = 0; t < ntiles; ++t) {
    const int st = t % STAGES;
    mbar_wait(bar0 + 8 * st, (t / STAGES) & 1);
    fence_async_smem();  // gathered K/V (generic proxy, other warps) -> wgmma (async proxy)
    const uint8_t* stage = smem + SM_RAW + st * RAW_STAGE;
    const int tb = base + (t_begin + t) * TT;
    float S[8][4];
    {
      const uint64_t kdesc = make_desc_sw128(smem_u32(stage) + kh * D);
      wg_fence();
      wgmma_e4m3_n64(S, qdesc, kdesc, 0);
      wgmma_e4m3_n64(S, qdesc + 16, kdesc + 2, 1);  // second k32 step: Q +256 bytes, K +32 bytes
      wg_commit();
    }
    wg_wait<0>();  // QK done: this warpgroup no longer reads the raw stage
    if (ctid == 0) mbar_arrive(bar0 + 8 * (STAGES + st));
    // mask (causal inside the block, left window, cache end) and online softmax in log2 units
    if (tb < kmin1 || tb + TT - 1 > pos0) {  // the tile crosses a row's key range
#pragma unroll
      for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kp = tb + n * 8 + 2 * c + e;
          if (!(kp >= kmin0 && kp <= pos0)) S[n][e] = -INFINITY;
          if (!(kp >= kmin1 && kp <= pos1)) S[n][2 + e] = -INFINITY;
        }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      mx0 = fmaxf(mx0, fmaxf(S[n][0], S[n][1]));
      mx1 = fmaxf(mx1, fmaxf(S[n][2], S[n][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    mx0 *= p.scale2;  // scale2 > 0: the max commutes with the scaling
    mx1 *= p.scale2;
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float al0 = mn0 == -INFINITY ? 1.f : ex2(m0 - mn0), al1 = mn1 == -INFINITY ? 1.f : ex2(m1 - mn1);
    const float of0 = mn0 == -INFINITY ? 0.f : mn0, of1 = mn1 == -INFINITY ? 0.f : mn1;
    m0 = mn0;
    m1 = mn1;
    float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      S[n][0] = ex2(fmaf(S[n][0], p.scale2, -of0));
      S[n][1] = ex2(fmaf(S[n][1], p.scale2, -of0));
      S[n][2] = ex2(fmaf(S[n][2], p.scale2, -of1));
      S[n][3] = ex2(fmaf(S[n][3], p.scale2, -of1));
      ls0 += S[n][0] + S[n][1];
      ls1 += S[n][2] + S[n][3];
    }
    l0 = l0 * al0 + ls0;
    l1 = l1 * al1 + ls1;
    if (__any_sync(0xffffffffu, (al0 != 1.f) | (al1 != 1.f))) {  // the running max moved for some row
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        O[i][0] *= al0; O[i][1] *= al0; O[i][2] *= al1; O[i][3] *= al1;
      }
    }
    {
      // P (FP16) as register A fragments: k16 step kt = tokens 16kt .. 16kt + 15 = score n-tiles 2kt, 2kt + 1
      uint32_t a[4][4];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        a[kt][0] = pack_h2(S[2 * kt][0], S[2 * kt][1]);
        a[kt][1] = pack_h2(S[2 * kt][2], S[2 * kt][3]);
        a[kt][2] = pack_h2(S[2 * kt + 1][0], S[2 * kt + 1][1]);
        a[kt][3] = pack_h2(S[2 * kt + 1][2], S[2 * kt + 1][3]);
      }
      const int vs = t % VNT;
      mbar_wait(bar0 + 8 * (2 * STAGES + vs), (t / VNT) & 1);  // FP16 V of this tile decoded by the producers
      const uint32_t vh = smem_u32(smem + SM_VH + vs * (HKV * TT * D * 2) + kh * (TT * D * 2));
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) wgmma_f16_rs_n64_tb(O, a[kt], make_desc2(vh + kt * 2048, VH_LBO, VH_SBO));
      wg_commit();
      wg_wait<0>();
      if (ctid == 0) mbar_arrive(bar0 + 8 * (2 * STAGES + VNT + vs));
    }
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const int qrow0 = j0 * HQ + kh * 8 + g, qrow1 = qrow0 + HQ;  // row g + 8 is the next block token
  const size_t pb = ((size_t)b * p.nsplit + s) * ROWS;
  float* op = p.opart + pb * D;
#pragma unroll
  for (int i = 0; i < 8; ++i) {  // n-tile i: d = 8i + 2c, 8i + 2c + 1
    *reinterpret_cast<float2*>(op + qrow0 * D + 8 * i + 2 * c) = make_float2(O[i][0], O[i][1]);
    *reinterpret_cast<float2*>(op + qrow1 * D + 8 * i + 2 * c) = make_float2(O[i][2], O[i][3]);
  }
  if (c == 0) {
    *reinterpret_cast<float2*>(p.ml + (pb + qrow0) * 2) = make_float2(m0, l0);
    *reinterpret_cast<float2*>(p.ml + (pb + qrow1) * 2) = make_float2(m1, l1);
  }
}

// one block per (request, query row), one thread per channel
__global__ void __launch_bounds__(64) verify_attn_combine(Params p) {
  const int b = blockIdx.y, row = blockIdx.x, d = threadIdx.x;
  const size_t pb = (size_t)b * p.nsplit * ROWS;
  float M = -INFINITY;
  for (int s = 0; s < p.nsplit; ++s) M = fmaxf(M, p.ml[(pb + (size_t)s * ROWS + row) * 2]);
  float num = 0.f, den = 0.f;
  if (M != -INFINITY) {
    for (int s = 0; s < p.nsplit; ++s) {
      const size_t r = pb + (size_t)s * ROWS + row;
      const float m = p.ml[r * 2];
      if (m == -INFINITY) continue;
      const float w = ex2(m - M);
      den += w * p.ml[r * 2 + 1];
      num += w * p.opart[r * D + d];
    }
  }
  p.out[((size_t)b * ROWS + row) * D + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
}
}  // namespace

void verify_attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
                 torch::Tensor seq_lens, torch::Tensor out, torch::Tensor opart, torch::Tensor ml,
                 int64_t kv_row_stride, int64_t window_left, double sm_scale, int64_t nsplit) {
  const int B = (int)seq_lens.size(0);
  Params p;
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.opart = opart.data_ptr<float>();
  p.ml = ml.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.kv_row_stride = kv_row_stride;
  p.max_pages = (int)page_table.stride(0);
  p.nsplit = (int)nsplit;
  p.window_left = (int)window_left;
  p.scale2 = (float)(sm_scale * 1.4426950408889634);
  auto stream = at::cuda::getCurrentCUDAStream();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL);
    attr = true;
  }
  verify_attn_kernel<<<dim3((unsigned)nsplit, B), NTHR, SM_TOTAL, stream>>>(p);
  verify_attn_combine<<<dim3(ROWS, B), D, 0, stream>>>(p);
}
"""

CPP_SRC = """
void verify_attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
                 torch::Tensor seq_lens, torch::Tensor out, torch::Tensor opart, torch::Tensor ml,
                 int64_t kv_row_stride, int64_t window_left, double sm_scale, int64_t nsplit);
"""

_EXT = None


def _load():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline(
            name="fp8_verify_attention_sm90",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["verify_attn"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
            verbose=False,
        )
    return _EXT


_QLEN, _HQ, _HKV, _D = 8, 16, 2, 64
# Query tokens per request this kernel takes (one speculative verify block).
VERIFY_BLOCK_TOKENS = _QLEN
_NUM_SMS = {}


def _num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS:
        _NUM_SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS[idx]


def num_splits(batch: int, window_left: int, num_sms: int) -> int:
    if window_left >= 0:
        # A sliding window spans at most 33 tiles of 64 tokens: about one CTA per SM
        # in all, each with a few tiles (H200: 16 / 8 / 4 splits were fastest at up
        # to 8 / 16 / 32 requests; more only add partials for the combine to read).
        return max(4, min(16, num_sms // batch))
    # full attention: one wave of 2 CTA(s) per SM
    return max(1, 2 * num_sms // batch)


def verify_attention_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_size: int,
    batch: int,
    max_seqlen_q,
    window_left: int,
) -> bool:
    """Shapes this kernel covers and is faster than FA3 on (H200, measured): >= 3
    requests, or any number of them on a sliding-window layer."""
    return (
        q.is_cuda
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and q.dtype == torch.float8_e4m3fn
        and k_cache.dtype == torch.float8_e4m3fn
        and v_cache.dtype == torch.float8_e4m3fn
        and page_size == 1
        and (batch >= 3 or (batch >= 1 and window_left >= 0))
        and isinstance(max_seqlen_q, int)
        and max_seqlen_q == _QLEN
        and q.numel() == batch * _QLEN * _HQ * _D
        and k_cache.shape[-2:] == (_HKV, _D)
        and v_cache.shape[-2:] == (_HKV, _D)
        and k_cache.stride(-1) == 1
        and k_cache.stride(-2) == _D
        and v_cache.stride() == k_cache.stride()
        and k_cache.stride(0) == v_cache.stride(0)
    )


def verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """q [B*8, 16, 64] E4M3; k/v_cache E4M3 [slots, 1, 2, 64]; page_table [B, P] int32 slot per position;
    cache_seqlens [B] int32 including this block. Same masking as FA3 (bottom-right causal, left window)."""
    batch = cache_seqlens.shape[0]
    nsplit = num_splits(batch, window_left, _num_sms(q.device))
    if page_table.stride(-1) != 1:
        page_table = page_table.contiguous()
    q = q.reshape(batch * _QLEN, _HQ, _D)
    if out is None:
        out = torch.empty(batch * _QLEN, _HQ, _D, dtype=torch.bfloat16, device=q.device)
    opart = torch.empty(batch, nsplit, _QLEN * _HQ, _D, dtype=torch.float32, device=q.device)
    ml = torch.empty(batch, nsplit, _QLEN * _HQ, 2, dtype=torch.float32, device=q.device)
    _load().verify_attn(
        q.contiguous(),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        cache_seqlens,
        out.view(batch * _QLEN, _HQ, _D),
        opart,
        ml,
        k_cache.stride(0),
        window_left,
        softmax_scale,
        nsplit,
    )
    return out
