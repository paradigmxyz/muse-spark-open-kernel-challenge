// Muse Spark Open gated attention for SGLang's target-verify steps: one fused CUDA kernel per layer.
//
// Adapted by Patrick White and Claude (Anthropic), 2026-11, from vjeux/okc-2026 muse_attention_decode.py
// (commit f35a41e), Apache-2.0.
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
// licensed under the Apache License 2.0.
// Licensed under the Apache License 2.0.

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>
namespace {
template <int L, bool F>
struct Cfg {
  static constexpr int NT = 256;  // consumer threads per CTA
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;  // producer threads
  static constexpr int NTX = NT + NP;      // threads per CTA
  static constexpr int MINB = 2;           // CTAs per SM the registers must allow
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248
                                   : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = F ? 4 : 3;
  static_assert(
      !WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
      "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                 // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;  // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;   // flat partition: requests per call
constexpr int MAXSEG = 64;  // flat partition: segments per CTA
struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* cos_sin;      // SGLang's RoPE cos/sin cache [max_pos, 64] fp32: cos in [0, 32), sin in [32, 64)
  const int64_t* positions;  // [B * L] the tokens' RoPE positions (forward_batch.positions)
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  int seq_off;  // seq_lens holds FA3's cache_seqlens (seq + q_len); subtract this
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int lp;             // log2(page size)
  int lrb;            // log2(row bytes of a cache row: Hkv * 64)
  int off32;          // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;  // ceil(2^32 / n_splits) (0: n_splits == 1)
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n" ::"r"(dst),
      "l"(src),
      "r"(src_bytes),
      "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile(
      "{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive_n(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS)
    asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else
    __syncthreads();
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
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float rb(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float pr8(float x) {
  return rb(x);  // FA3 writes O in BF16: round it the same way
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) {
  return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ uint2 lds64(const uint8_t* p) {
  return *reinterpret_cast<const uint2*>(p);
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
      : "memory");
}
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
__device__ __forceinline__ void reg_fence(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// Four FP32 P values -> e4m3, after adding them to their row's FP32 sum (FA3 sums P before its FP8 conversion).
__device__ __forceinline__ uint32_t p4(float x0, float x1, float x2, float x3, float& sum) {
  sum += (x0 + x1) + (x2 + x3);
  return e4m3x4f(x0, x1, x2, x3);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu);
  a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu);
  b.y = (unsigned short)(h23 >> 16);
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
template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];              // not used by these builds (64 bytes: the members after it stay 16-byte aligned)
  uint64_t pbar[4];              // not used by these builds
  int pgc;                       // not used by these builds
  int vidx;                      // not used by these builds
  alignas(128) int pidx[4][80];  // not used by these builds
  uint64_t full[8];              // producer warps: stage landed (one arrival per producer lane as its copies complete)
  uint64_t empty[8];             // producer warps: stage consumed (one arrival per consumer thread)
  uint64_t vtf[2];               // not used by these builds
  uint64_t vte[2];               // not used by these builds
  uint64_t qdone;                // not used by these builds
  int claim[2];                  // not used by these builds
  int nxt[4][2];                 // not used by these builds
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  alignas(1024) uint8_t kvq[18432];
  alignas(1024) uint8_t q8s[8192];
  __device__ __forceinline__ __nv_bfloat16* qst() {
    return reinterpret_cast<__nv_bfloat16*>(kvq);
  }
  __nv_bfloat16 kvst[L * 4 * 64];  // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];   // not used by these builds
  uint8_t kn[L * ROWB];            // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float scl[4];       // k_scale, v_scale
  long long cloc[L];  // cache rows of the block's tokens
  int flag;
  int sense;  // not used by these builds
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;  // this CTA's key range (warp 0 -> everyone)
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};
template <int L>
__device__ __forceinline__ void sum_copies(
    const Params& p,
    const int bp,
    const int j,
    const int hh,
    const int part,
    const bool act,
    float (&y)[8],
    float& lsum) {
  if (p.nc == 1) {  // one copy (the common case): no copy loop, no per-copy branches
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x;
      y[1] += xa.y;
      y[2] += xa.z;
      y[3] += xa.w;
      y[4] += xb.x;
      y[5] += xb.y;
      y[6] += xb.z;
      y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (p.nc == 8) {  // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {      // (the rolled 4-copy loop below took two dependent L2 round trips)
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
        y[0] += xa[c].x;
        y[1] += xa[c].y;
        y[2] += xa[c].z;
        y[3] += xa[c].w;
        y[4] += xb[c].x;
        y[5] += xb[c].y;
        y[6] += xb[c].z;
        y[7] += xb[c].w;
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
        y[0] += xa[u].x;
        y[1] += xa[u].y;
        y[2] += xa[u].z;
        y[3] += xa[u].w;
        y[4] += xb[u].x;
        y[5] += xb[u].y;
        y[6] += xb[u].z;
        y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}
template <int L, int NT>
__device__ __forceinline__ void
fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale, const int dry) {
  const int tid = threadIdx.x;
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
      graw[u] = *reinterpret_cast<const uint4*>(
          p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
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
      float y[8] = {
          pr8(xa[u].x * inv),
          pr8(xa[u].y * inv),
          pr8(xa[u].z * inv),
          pr8(xa[u].w * inv),
          pr8(xb[u].x * inv),
          pr8(xb[u].y * inv),
          pr8(xb[u].z * inv),
          pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        ss += y[e] * y[e];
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
      if (!dry)
        *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
          *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
          *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    fence_proxy_async();
  }
  return lo < hi;
}
template <int L, bool FLAT, int ROLE, bool ONE_TILE = false>
__device__ __forceinline__ bool segment(
    const Params& p,
    Smem<L, FLAT>& S,
    const int b_,
    const int pair_,
    const bool first,
    const int start_,
    const int end_,
    const int seq_,
    const int n_keys_,
    const int copy_,
    const int chunk_,
    const int tb_ = 0,
    const int seq_real_ = 0,
    const bool skip_init_ = false) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  constexpr bool ONE = !FLAT && ONE_TILE;  // split-KV with exactly one 64-key tile per CTA
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;  // (ONE: a CTA without keys returned earlier)
  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;      // rows per producer pass
    constexpr int PK = TILE / PR;   // passes per tile
    if (!skip_init_) {              // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {  // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);  // every consumer thread releases the stage
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      load_pages(0, pg);
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        load_pages(x + 1, pgn);  // in flight while this tile's copies issue
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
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
              if (p.off32) {  // caches below 4 GB: 32-bit offsets (uniform branch)
                const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                     (uint32_t)(pair * 128 + ch * 16);
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              } else {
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
#pragma unroll
        for (int k = 0; k < PK; ++k)
          pg[k] = pgn[k];
      }
      cp_wait<0>();
      __syncthreads();  // matches the consumers' end-of-segment barrier
      return true;
    }
  }
  if constexpr (ROLE != 1) {
    const int prow = tid >> 1, phalf = tid & 1;
    const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
    const int part = tid & 7;
    const int cchunk = tid & 7, crow0 = tid >> 3;
    constexpr int RPP = NT / 8;  // rows per pass
    auto issue_kv = [&](int x, bool with_new) {
      const int st = x % STAGES;
      const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
      bool generic = false;  // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
      if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {  // (in-loop issues only: the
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
          if (p.off32) {  // caches below 4 GB: 32-bit offsets (uniform branch)
            const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                 (uint32_t)(pair * 128 + cchunk * 16);
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          } else {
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
        } else {  // past the range: masked out of S; V must be finite (P = 0 times V)
          *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
        }
      }
      if (generic) fence_proxy_async();
    };
    auto issue_idx = [&](int y) {
      if (phalf == 0 && prow < TILE && y < ntiles) {
        const int pos = start + y * TILE + prow;
        if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
      }
    };
    auto ws_patch = [&](int i, int st) {  // the block's own new rows (positions >= seq) into tile i's stage
      const int t0 = start + i * TILE;
      const int lo = max(t0, seq), hi = min(t0 + TILE, end);
      if (lo < hi) {  // same for every consumer thread
        for (int e = tid; e < (hi - lo) * 8; e += NT) {
          const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        fence_proxy_async();
      }
      return lo < hi;
    };
    auto ws_acquire = [&](int i, int st) {
      mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
      const int t0 = start + i * TILE;
      const int lo = max(t0, seq), hi = min(t0 + TILE, end);
      if (lo < hi) {  // same for every consumer thread
        for (int e = tid; e < (hi - lo) * 8; e += NT) {
          const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        fence_proxy_async();
      }
      return lo < hi;
    };
    int tidL = tid, partL = part;        // (re-read after the page-index copies are issued)
    constexpr int QPASS = L * 16 / RPP;  // L*16 rows, RPP rows per pass
    const bool has_new = end > seq;
    constexpr int KPASS = (L * 4 + RPP - 1) / RPP;  // L*4 rows (k, v of 2 heads), RPP rows per pass
    constexpr bool QDIR = !WS;
    constexpr bool IDXF = !WS;
    {
      if constexpr (!WS) {
#pragma unroll
        for (int y = 0; y < STAGES - 1; ++y)
          issue_idx(y);
      }
      cp_commit();
      pdl_wait();  // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
      tfor<L * 16 * 8, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
        const int rr = e >> 3, ch = e & 7;
        const int j = rr >> 4, hh = rr & 15;
        cp_async16(
            smem_u32(&S.qst()[rr * 64 + ch * 8]),
            p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8,
            16);
      });
      if (has_new) {
        tfor<L * 4 * 8, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
          const int rr = e >> 3, ch = e & 7;
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
          cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
        });
      }
      if (tidL == 8)
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      else if (tidL == 9)
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      else if (tidL >= 16 && tidL < 16 + L) {
        const int jj = tidL - 16;
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
      }
      cp_commit();
      if (split == 0) {                      // warm L2 with the gate rows for whichever CTA finishes last
        tfor<L * 16, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
          const __nv_bfloat16* gp =
              p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
        });
      }
      cp_wait<IDXF ? 1 : 0>();
      csync<WS, NT>();
      if constexpr (!WS) {
        constexpr int PRE = STAGES - 1;  // two streams: one cp.async group per tile, the loop issues pairs
        bool one = false;
        if (ONE && p.off32 && p.lp == 0) {
          one = true;
          const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
          const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
          const int cend = min(end, seq);
#pragma unroll
          for (int k = 0; k < TILE / RPP; ++k) {
            const int r = crow0 + RPP * k;
            const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
            const int pr = start + r;
            const bool cached = pr < cend;
            const bool doit = cached || pr >= end;
            const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;  // (zero-filled index past the cached rows)
            cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
            cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
          }
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k)
            cp_commit();
        }
        if (!one) {
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k) {  // (unrolled: no loop branches; rolled: one copy of the issue code)
            if (k < PRE && k < ntiles) issue_kv(k, false);
            issue_idx(k + STAGES - 1);
            if (k < PRE - 1 || k == STAGES - 2) cp_commit();
          }
        }
      }
    }
    if constexpr (IDXF) {  // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
      cp_wait<STAGES - 1>();
      csync<WS, NT>();
    }
    if (p.rope) {
      tfor<L * 32, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
        const int j = e >> 5, i = e & 31;
        const float* row = p.cos_sin + __ldg(p.positions + b * L + j) * 64;  // the row stock's RoPE reads
        S.cs[e] = __ldg(row + i);
        S.sn[e] = __ldg(row + 32 + i);
      });
    }
    csync<WS, NT>();
    const float kscale = S.scl[0], vscale = S.scl[1];
    const float sl2 = p.scale_log2 * kscale;
    if constexpr (QDIR) {
      constexpr int RP4 = NT / 4;  // rows per pass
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
          x[2 * e] = fa.x;
          x[2 * e + 1] = fa.y;
          x[8 + 2 * e] = fb.x;
          x[8 + 2 * e + 1] = fb.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e)
          ss += x[e] * x[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          x[e] *= r;
          if (p.rope) x[e] = rb(x[e]);
        }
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
#pragma unroll
        for (int e = 0; e < 16; ++e)
          x[e] = rb(x[e]);
        const int hk4 = hh >> 3, gg4 = hh & 7;
        const int r4 = j * 8 + gg4, kb = q4 * 16;
        *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) = make_uint4(
            e4m3x4f(x[0], x[1], x[2], x[3]),
            e4m3x4f(x[4], x[5], x[6], x[7]),
            e4m3x4f(x[8], x[9], x[10], x[11]),
            e4m3x4f(x[12], x[13], x[14], x[15]));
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
        for (int e = 0; e < 8; ++e)
          ss += x[e] * x[e];
        ss = oct_sum(ss);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          x[e] *= r;
          if (p.rope) x[e] = rb(x[e]);
        }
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
#pragma unroll
        for (int e = 0; e < 8; ++e)
          x[e] = rb(x[e]);
        uint4 qw;
        uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
        const float qsc = 1.f;
        const int hk = hh >> 3, gg = hh & 7;
        if constexpr (QDIR) {
          const int r = j * 8 + gg, kb = partL * 8;
          *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
              make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
          continue;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
          qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
        if constexpr (WS) {  // in place over the raw row (same thread, same 16 bytes)
          *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
        } else {
          uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
          *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
        }
      }
    if constexpr (QDIR)
      fence_proxy_async();  // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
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
        for (int e = 0; e < 8; ++e)
          ss += x[e] * x[e];
        ss = oct_sum(ss);  // every lane of the warp (rows of both kinds share warps)
        float sc;
        if (kind == 0) {
          const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            x[e] *= r;
            if (p.rope) x[e] = rb(x[e]);
          }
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
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] = rb(x[e]);
          sc = __fdividef(1.f, kscale);  // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
        } else {                         // exact for the power-of-two scales)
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
            uint8_t* g8 = const_cast<uint8_t*>(
                cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
            *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
          }
        }
      }
    }
    csync<WS, NT>();
    if (!WS && has_new) {
      for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
        const int st = x % STAGES;
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const int pos = start + x * TILE + r;
          if (pos >= seq && pos < end) {
            const int sw = ((cchunk ^ (r & 7)) << 4);
            *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          }
        }
      }
      fence_proxy_async();  // new keys written with st.shared, read by the QK wgmma
    }
    constexpr int MT = 1;                                         // m-tiles per warp
    constexpr int NROW = 2;                                       // rows per thread
    const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0);  // warpgroup = KV head
    const int wsub = __shfl_sync(0xffffffffu, warp & 3, 0);       // m-tile (tokens 2*wsub, 2*wsub+1)
    const int wgi = hk;                                           // named barrier of this warpgroup
    float o[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          o[mt][t][e] = 0.f;
    float m_r[NROW], l_r[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      m_r[r] = -INFINITY;
      l_r[r] = 0.f;
    }
    const int lo_all = !p.window ? start : max(start, seq + (L - 1) - p.window + 1);
    const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
    {  // q_len 8
      uint8_t* V16 = S.kvq;
      uint32_t qa8[2][4];  // e4m3 A fragments, k-steps of 32 dims
      if constexpr (!QDIR) {
        const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;  // f16 staging, row = j*8 + g
        const int r0 = 16 * wsub + g, r1 = r0 + 8;
        const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
        const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {  // dims 32*ks + 16*hf + 4*tig .. +3
            const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
            const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
            const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
            qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
            qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
          }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int kb = 32 * ks + 16 * hf + 4 * tig;
            *reinterpret_cast<uint32_t*>(
                S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) = qa8[ks][2 * hf];
            *reinterpret_cast<uint32_t*>(
                S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) = qa8[ks][2 * hf + 1];
          }
        fence_proxy_async();  // read by the wgmma after the loop's first barrier
      }
      // FA3's FP8 softmax: P = 2^(s - m + 8) (its Max_offset), so a row's largest P is 256. Here the reference max cr
      // may lag the running max by less than kPLag < log2(448 / 256): every P is >= FA3's P for the same score and
      // <= 448 (never saturated), so it keeps at least FA3's precision with fewer rescales.
      constexpr float kPOff = 8.f, kPLag = 0.8f;
      float cr[2] = {0.f, 0.f};  // per-row reference maxima (log2 units), rows g and g+8; P offsets are cr - kPOff
      const float ssc = sl2;     // raw score -> log2 units
      float thr[2] = {0.f, 0.f};
      float lrow[2] = {0.f, 0.f};  // rows g / g+8: this thread's FP32 sum of P before its e4m3 rounding (as FA3)
      bool first = true;
      float* oz = &o[0][0][0];  // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
      for (int e = 0; e < 32; ++e)
        reg_fence(oz[e]);
      const int ckey = tid >> 2, cq = tid & 3;                  // V conversion: key, two 16-byte chunks
      const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;  // (warp: uniform)
      const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
      const int vr0 = (vw >= 4) ? 1 : 0;  // rows d + vr0 then d + 1 - vr0 (bank spread)
      const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
      const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
      const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
      const int stj = lane & 7, stm = lane >> 3;
      const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
      constexpr bool STSM_ON = !FLAT;
      uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
      constexpr bool LSYNCN = !WS && !FLAT;
      constexpr bool LSYNC = WS;
      int st_c = tb % STAGES;
      uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
      const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
      const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
      const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
      const uint32_t vsrc0 = smem_u32(S.v);
      uint8_t* vtb_c = S.kvq + hk * 4608;
      const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
      uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
      const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
      const int i_new = seq > start ? (seq - start) / TILE : 0;  // first tile that can hold the block's new rows
      uint32_t i_lo = 0, i_span = 0;
      uint32_t r_lo = 0x7fffffffu, r_span = 0u;
      if constexpr (WS) {
        const int hi2 = min(end - 1, seq - 1);
        const int a = (lo_all - start + TILE - 1) / TILE;
        const int z = hi2 - (TILE - 1) - start;
        const int bz = z >= 0 ? z / TILE : -1;
        r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
        r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
      }
      const int nit = ntiles;
      constexpr int UNR8 = WS ? 2 : 1;  // (a constant: pragma arguments are not macro-expanded)
#pragma unroll(UNR8)
      for (int jj = 0; jj < nit; ++jj) {
        const int i = jj;  // this iteration's tile
        if constexpr (WS) {
          bool patched;
          mbar_wait_full(&S.full[st_c], ph_c);
          patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) &&
                    ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
          if (patched || i == 0) csync<WS, NT>();
        } else {
          cp_wait<STAGES - 2>();  // only the later tiles' copy groups may still be in flight
          __syncthreads();        // tile i landed; previous tile's PV done (V16 free)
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
        if constexpr (!WS) {  // the copies for tile i + STAGES - 1
          if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
          issue_idx(i + 2 * STAGES - 2);
          cp_commit();
        }
        if constexpr (FLAT) {
          wgmma_wait<1>();
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          float* od0 = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e)
            reg_fence(od0[e]);
        }
        uint8_t* V16t = V16 + 0;  // PV reads it asynchronously: double buffer
        uint8_t* vtb = vtb_c;
        const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);  // (second half: off0 ^ 32)
          if constexpr (STSM_ON) {
            stsm_x4(
                smem_u32(vtb) + vst_off + 2048 * u,
                prmt(r0, r1, vsel0),
                prmt(r0, r1, vsel1),
                prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
          } else {
#pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
              const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
              const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
              *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;  // row 16(2u+g2) + 2vw + vr0
              *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;  // row 16(2u+g2) + 2vw + 1 - vr0
            }
          }
        }
        if (!LSYNC && !LSYNCN) fence_proxy_async();  // V^T written with st.shared, read by the PV wgmma
        if (LSYNC || LSYNCN) {                       // (/ N: fence + barrier just before the PV)
        } else
          wgsync(wgi);  // this head's V16 / V^T ready
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(s[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (WS) {  // K (wgmma) and V (conversion) of the stage are consumed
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
        if (!chk) {
          mlo *= ssc;  // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
          mhi *= ssc;
        }
        float dlo, dhi;  // the P offsets, cr - kPOff
        if (first) {
          mlo = quad_max(mlo);
          mhi = quad_max(mhi);
          cr[0] = (mlo == -INFINITY) ? 0.f : mlo;
          cr[1] = (mhi == -INFINITY) ? 0.f : mhi;
          dlo = cr[0] - kPOff;
          dhi = cr[1] - kPOff;
          first = false;
        } else {
          dlo = cr[0] - kPOff;
          dhi = cr[1] - kPOff;
          if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + kPLag || mhi > cr[1] + kPLag))) {
            mlo = quad_max(mlo);
            mhi = quad_max(mhi);  // (warp-uniform branch: full-mask shuffles)
            const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
            const float a_lo = ex2(cr[0] - nlo), a_hi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= a_lo;
              o[0][t][1] *= a_lo;
              o[0][t][2] *= a_hi;
              o[0][t][3] *= a_hi;
            }
            lrow[0] *= a_lo;
            lrow[1] *= a_hi;
            cr[0] = nlo;
            cr[1] = nhi;
            dlo = nlo - kPOff;
            dhi = nhi - kPOff;
          }
        }
        constexpr bool PK2 = PCHK;
        if constexpr (PK2) {
          float plo, phi;       // this tile's FP32 P sums (rows g / g+8), added to lrow once the pack stands
          auto pack2 = [&]() {  // both halves of P from the scores (32 independent chains)
            plo = 0.f;
            phi = 0.f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              const float* sv = s + 16 * kk;
              pa[kk][0] =
                  p4(ex2(fmaf(sv[0], ssc, -dlo)),
                     ex2(fmaf(sv[1], ssc, -dlo)),
                     ex2(fmaf(sv[4], ssc, -dlo)),
                     ex2(fmaf(sv[5], ssc, -dlo)),
                     plo);
              pa[kk][1] =
                  p4(ex2(fmaf(sv[2], ssc, -dhi)),
                     ex2(fmaf(sv[3], ssc, -dhi)),
                     ex2(fmaf(sv[6], ssc, -dhi)),
                     ex2(fmaf(sv[7], ssc, -dhi)),
                     phi);
              pa[kk][2] =
                  p4(ex2(fmaf(sv[8], ssc, -dlo)),
                     ex2(fmaf(sv[9], ssc, -dlo)),
                     ex2(fmaf(sv[12], ssc, -dlo)),
                     ex2(fmaf(sv[13], ssc, -dlo)),
                     plo);
              pa[kk][3] =
                  p4(ex2(fmaf(sv[10], ssc, -dhi)),
                     ex2(fmaf(sv[11], ssc, -dhi)),
                     ex2(fmaf(sv[14], ssc, -dhi)),
                     ex2(fmaf(sv[15], ssc, -dhi)),
                     phi);
            }
          };
          pack2();
          if (chk) {
            constexpr uint32_t PB = 0x02020202u;  // byte + 2 has bit 7 set iff it is 448 (maybe saturated) or NaN
            const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                                 (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) &
                                0x80808080u;
            if (__any_sync(0xffffffffu, ov != 0u)) {
              float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
              for (int nt = 0; nt < 8; ++nt) {
                hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
                hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
              }
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float a_lo = ex2(cr[0] - nlo), a_hi = ex2(cr[1] - nhi);
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                o[0][t][0] *= a_lo;
                o[0][t][1] *= a_lo;
                o[0][t][2] *= a_hi;
                o[0][t][3] *= a_hi;
              }
              lrow[0] *= a_lo;
              lrow[1] *= a_hi;
              cr[0] = nlo;
              cr[1] = nhi;
              dlo = nlo - kPOff;
              dhi = nhi - kPOff;
              pack2();
            }
          }
          lrow[0] += plo;
          lrow[1] += phi;
          float* odk = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e)
            reg_fence(odk[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          if constexpr (LSYNC) {  // every warp's V^T for this tile written (and visible to the async proxy)
            fence_proxy_async();
            wgsync(wgi);
          }
          wgmma_fence();
          wgmma_m64n64k32_e4m3(odk, pa[0], vdesc_c);
          wgmma_m64n64k32_e4m3(odk, pa[1], vdesc_c + 2);
          wgmma_commit();
        }
#pragma unroll
        for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
          const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
          bool rchk = chk;  // one retry at most: after the offset move every finite P is <= 256 (NaN / garbage scores
          float plo, phi;   // this half's FP32 P sums (rows g / g+8), added to lrow once the pack stands
#pragma unroll 1
          for (;;) {  // (repeated once after a rare offset move; otherwise a single pass)
            plo = 0.f;
            phi = 0.f;
            pa[kk][0] =
                p4(EXQ(fmaf(sv[0], ssc, -dlo), 0),
                   EXQ(fmaf(sv[1], ssc, -dlo), 1),
                   EXQ(fmaf(sv[4], ssc, -dlo), 2),
                   EXQ(fmaf(sv[5], ssc, -dlo), 3),
                   plo);
            pa[kk][1] =
                p4(EXQ(fmaf(sv[2], ssc, -dhi), 0),
                   EXQ(fmaf(sv[3], ssc, -dhi), 1),
                   EXQ(fmaf(sv[6], ssc, -dhi), 2),
                   EXQ(fmaf(sv[7], ssc, -dhi), 3),
                   phi);
            pa[kk][2] =
                p4(EXQ(fmaf(sv[8], ssc, -dlo), 0),
                   EXQ(fmaf(sv[9], ssc, -dlo), 1),
                   EXQ(fmaf(sv[12], ssc, -dlo), 2),
                   EXQ(fmaf(sv[13], ssc, -dlo), 3),
                   plo);
            pa[kk][3] =
                p4(EXQ(fmaf(sv[10], ssc, -dhi), 0),
                   EXQ(fmaf(sv[11], ssc, -dhi), 1),
                   EXQ(fmaf(sv[14], ssc, -dhi), 2),
                   EXQ(fmaf(sv[15], ssc, -dhi), 3),
                   phi);
            if constexpr (!PCHK)
              break;
            else {
              if (!rchk) break;
              {
                constexpr uint32_t PB = 0x02020202u;  // byte + 2 has bit 7 set iff it is 448 (maybe saturated) or NaN
                const uint32_t ov =
                    ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
                if (!__any_sync(0xffffffffu, ov != 0u)) break;
                {
                  float hlo = fmaxf(
                      fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])),
                      fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
                  float hhi = fmaxf(
                      fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])),
                      fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
                  hlo = quad_max(hlo) * ssc;
                  hhi = quad_max(hhi) * ssc;
                  const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
                  const float a_lo = ex2(cr[0] - nlo), a_hi = ex2(cr[1] - nhi);
                  if ((kk == 1)) {  // (a PV wgmma may still accumulate into o)
                    wgmma_wait<0>();
                    float* odw = &o[0][0][0];
#pragma unroll
                    for (int e = 0; e < 32; ++e)
                      reg_fence(odw[e]);
                  }
#pragma unroll
                  for (int t = 0; t < 8; ++t) {
                    o[0][t][0] *= a_lo;
                    o[0][t][1] *= a_lo;
                    o[0][t][2] *= a_hi;
                    o[0][t][3] *= a_hi;
                  }
                  lrow[0] *= a_lo;
                  lrow[1] *= a_hi;
                  cr[0] = nlo;
                  cr[1] = nhi;
                  dlo = nlo - kPOff;
                  dhi = nhi - kPOff;
                  rchk = false;
                }
              }
            }
          }  // (pack / check loop)
#undef EXQ
          lrow[0] += plo;
          lrow[1] += phi;
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {  // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e)
              reg_fence(od[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e)
            asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n64k32_e4m3(od, pa[kk], vdesc_c + 2 * kk);
          wgmma_commit();
        }
        float* od = &o[0][0][0];
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if (++st_c == STAGES) {
          st_c = 0;
          ph_c ^= 1u;
        }
        vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
        vdesc_c ^= vdesc_x;
      }
      pdl_launch_dependents();
      wgmma_wait<0>();
#pragma unroll
      for (int e = 0; e < 8; ++e)
        asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      {
        float* od = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(od[e]);
      }
      m_r[0] = first ? -INFINITY : cr[0] - kPOff;  // o and l are relative to 2^(cr - kPOff)
      m_r[1] = first ? -INFINITY : cr[1] - kPOff;
      l_r[0] = lrow[0];  // the epilogue quad-sums
      l_r[1] = lrow[1];
    }
    {  // this split's outputs and row sums into the workspace, scaled to the common 2^0 reference
#pragma unroll
      for (int r = 0; r < NROW; ++r) {
        const int mt = r >> 1, hf = r & 1;
        const int j = 2 * (wsub + mt) + hf;
        const int hh = hk * 8 + g;
        const float lsum = quad_sum(l_r[r]);
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
        {  // q_len 8: natural dims, n-tile t, column c <-> dim 8*t + 2*tig + c
          const bool odd = tig & 1;
#pragma unroll
          for (int t = 0; t < 8; t += 2) {
            const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
            const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
            const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
            const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
            red_v4(
                acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1),
                odd ? r0 : a0,
                odd ? r1 : a1,
                odd ? b0 : r0,
                odd ? b1 : r1);
          }
        }
        if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
    csync<WS, NT>();
    {
      if (tid == 0) {
        const int mine = end - start;
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                     : "=r"(old)
                     : "l"(p.ws_cnt + bp), "r"(mine)
                     : "memory");
        S.flag = (old + mine == n_keys);
      }
      csync<WS, NT>();
      if (S.flag) {
        if (p.nc == 1) {
          fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
        } else {
          const int part = tid & 7;
          for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
            const int j = rr >> 4, hh = rr & 15;
            float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float lsum = 0.f;
            const uint4 graw = *reinterpret_cast<const uint4*>(
                p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
            sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
            const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              y[e] = pr8(y[e] * inv);
              ss += y[e] * y[e];
            }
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
      }
    }
    __syncthreads();  // shared memory is reused by the next segment
  }
  return true;
}
template <int L, bool FLAT, bool ONE_TILE = false>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    const int split = blockIdx.x, b = blockIdx.y;
    const int seq_ld = (__ldg(p.seq_lens + b) - p.seq_off);
    int seq = seq_ld;
    for (;;) {
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;  // whole 64-key tiles per split
      const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      int start = lo + split * chunk;
      int end = min(seq + L, start + chunk);
      if (start >= end) {
        return;
      }
      if (segment<L, FLAT, 0, ONE_TILE>(
              p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc, chunk, 0, seq))
        return;
      seq = seq_ld;  // (miss: today's path with the real length)
    }
  }
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = (__ldg(p.seq_lens + b) - p.seq_off);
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
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  constexpr int SEGK = 600;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  const int cpart = c;
  int cs, ce;
  cs = (int)((int64_t)cpart * T / G);
  ce = (int)((int64_t)(cpart + 1) * T / G);
  int vc = c;
  {  // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;  // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v)
          lo_b = mid;
        else
          hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    return;
  }
  if (threadIdx.x == 0) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs)
      ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  __syncthreads();  // (warp 0 wrote the list before the barrier above)
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = (__ldg(p.seq_lens + b) - p.seq_off);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0, 0, 0, false);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
    }
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
  }
}
}  // namespace
// The three builds a verify step uses: flat (several requests, full layer), split-KV, and split-KV with one tile per
// CTA. The original kernel's cluster, cooperative-finalize and speculative-length builds are not instantiated.
template <int L>
void launch(const Params& p, dim3 grid, cudaStream_t stream) {
  using Kernel = void (*)(const Params);
  constexpr Kernel kFlat = attn_kernel<L, true>, kSplit = attn_kernel<L, false>,
                   kSplitOne = attn_kernel<L, false, true>;
  const int smem_flat = (int)sizeof(Smem<L, true>) + 1024, smem_split = (int)sizeof(Smem<L, false>) + 1024;
  static const bool attributes_set = [&] {
    using sglang::host::RuntimeDeviceCheck;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kFlat, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_flat));
    RuntimeDeviceCheck(cudaFuncSetAttribute(kSplit, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_split));
    RuntimeDeviceCheck(cudaFuncSetAttribute(kSplitOne, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_split));
    return true;
  }();
  (void)attributes_set;
  Kernel kernel = kFlat;
  if (!p.flat) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    kernel = (long long)p.n_splits * 64 >= kmax ? kSplitOne : kSplit;
  }
  sglang::host::LaunchKernel(
      grid, dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX), stream, p.flat ? smem_flat : smem_split)(kernel, p);
}

// One verify step of a Muse Spark attention layer: QK-norm, RoPE, the FP8 KV store, split-KV attention over the
// paged cache and the gated output norm. Instantiated for 8-token verify blocks, the Muse Spark DFlash drafter's block
// size; muse_spark_verify_attention.py sends other block lengths to the default attention path. Shapes and the launch
// plan come from that file.
void muse_spark_verify_attention(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView cache_loc,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView v_scale,
    tvm::ffi::TensorView cos_sin,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ws_acc,
    tvm::ffi::TensorView ws_l,
    tvm::ffi::TensorView ws_cnt,
    int64_t B,
    int64_t L,
    int64_t Hq,
    int64_t Hkv,
    int64_t P,
    int64_t window,
    int64_t rope,
    int64_t n_splits,
    int64_t flat,
    int64_t nc,
    double scale_log2,
    int64_t seq_off) {
  using sglang::host::RuntimeCheck;
  Params p;
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = static_cast<int*>(seq_lens.data_ptr());
  p.cache_loc = static_cast<int64_t*>(cache_loc.data_ptr());
  p.k_cache = static_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = static_cast<int*>(page_table.data_ptr());
  p.k_scale = static_cast<float*>(k_scale.data_ptr());
  p.v_scale = static_cast<float*>(v_scale.data_ptr());
  p.cos_sin = static_cast<const float*>(cos_sin.data_ptr());
  p.positions = static_cast<const int64_t*>(positions.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = static_cast<float*>(ws_acc.data_ptr());
  p.ws_l = static_cast<float*>(ws_l.data_ptr());
  p.ws_cnt = static_cast<int*>(ws_cnt.data_ptr());
  p.B = (int)B;
  p.Hq = (int)Hq;
  p.Hkv = (int)Hkv;
  p.P = (int)P;
  RuntimeCheck(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  RuntimeCheck(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P)
    ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window;
  p.rope = (int)rope;
  RuntimeCheck(!flat || B <= MAXSEG, "a flat CTA lists at most MAXSEG requests: more would drop keys");
  RuntimeCheck(
      !rope || (cos_sin.dtype().code == kDLFloat && cos_sin.dtype().bits == 32 && cos_sin.ndim() == 2 &&
                cos_sin.size(1) == 64 && cos_sin.is_contiguous() && positions.dtype().code == kDLInt &&
                positions.dtype().bits == 64 && positions.numel() >= B * L),
      "RoPE needs the fp32 [max_pos, 64] cos/sin cache and int64 positions for every token");
  p.n_splits = (int)n_splits;
  p.flat = (int)flat;
  p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024)
                   ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits)
                   : 0u;
  RuntimeCheck(n_splits <= 1024, "n_splits <= 1024");
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  RuntimeCheck((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes)
    ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;  // larger caches: 64-bit offsets
  RuntimeCheck(ws_acc.numel() < (1LL << 31), "workspace too large");
  RuntimeCheck(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  RuntimeCheck(qkv.numel() < (1LL << 31), "qkv too large");
  RuntimeCheck((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  p.seq_off = (int)seq_off;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = sglang::host::LaunchKernel::resolve_device(qkv.device());
  RuntimeCheck(L == 8 && seq_off == L, "instantiated for 8-token verify blocks only");
  launch<8>(p, grid, stream);
}
