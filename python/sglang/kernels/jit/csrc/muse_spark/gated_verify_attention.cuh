/*
 * Fused gated attention for MuseSpark speculative verify on Hopper (sm_90a).
 *
 * Adapted from vjeux/okc-2026@f35a41ee1c13e316dabbf772830d47b23b453393 (muse_attention_decode.py),
 * licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
 * Changes from the original: q_len 8 and page size 1 only (decode, clusters, the speculative-length
 * builds and the PyTorch fallback are dropped); RoPE reads the model's cos/sin cache at the step's
 * positions; lengths come from FA3's cache_seqlens; page-table rows may be strided; q/k are rounded
 * to BF16 after the norm (and before RoPE) and the attention output before the output norm, where
 * the unfused SGLang path keeps BF16; tvm-ffi host wrapper.
 *
 * One TARGET_VERIFY step of one layer, for B requests of L = 8 tokens (causal inside the block):
 *
 *   q, k, v, gate = split(qkv[t])                      // fused projection output, BF16
 *   q = rms_norm(q); k = rms_norm(k)                    // per head, no weight
 *   q, k = rope(q, pos[t]), rope(k, pos[t])             // RoPE layers only (interleaved pairs)
 *   cache[cache_loc[t]] = e4m3(k / k_scale), e4m3(v / v_scale)   // not slot 0 (CUDA-graph padding)
 *   o = softmax(e4m3(q) K^T * scale) V                  // window keys on sliding layers
 *   out[t] = rms_norm(o) * sigmoid(gate)
 *
 * Design: one CTA per (request, KV-head pair, split of the request's keys). A pair is two KV heads
 * and 16 query heads, one warpgroup per KV head; each warpgroup's 64 rows are 8 tokens x 8 heads.
 * Each CTA normalizes the block's q (rounded to e4m3, as FA3's FP8 path), builds the block's new K/V
 * (stored to the cache by the CTA whose key range holds them), streams its keys through shared memory
 * in 64-key tiles, and runs QK^T and PV as FP8 wgmmas (P in e4m3, row sums from a ones column of V^T).
 * Splits merge into an FP32 workspace with atomics after rescaling to a fixed reference (QK-norm bounds
 * the logits); the finalize normalizes, applies rms_norm * sigmoid(gate) and re-zeroes the workspace,
 * so one workspace serves every stream-ordered launch. Launch shapes:
 *   - per-request split-KV (sliding layers, and full layers with one request), with a cooperative
 *     finalize (every split normalizes a slice of the rows) when the whole grid is resident;
 *   - flat (full layers, several requests): the grid cuts all requests' keys into equal shares, with a
 *     producer warpgroup feeding the K/V pipeline, and a grid-wide finalize.
 * No host syncs: lengths are read on the device, so the launch can be captured in a CUDA graph.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace sglang {
namespace muse_gated_verify {

constexpr int L = 8;       // query tokens per request
constexpr int TILE = 64;   // keys per pipeline tile
constexpr int ROWB = 128;  // bytes of one cache row slice: 2 KV heads x 64 e4m3
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int MAXB = 512;   // flat kernel: requests per launch
constexpr int MAXSEG = 64;  // flat kernel: segments per CTA
// Flat kernel: every request boundary costs a CTA that crosses it a whole extra segment (q staging,
// pipeline refill, merge), so the shares are cut in a virtual key space with SEGK keys before each
// request after the first.
constexpr int SEGK = 600;
// int32 counter workspace layout
constexpr int CNT_KEYS = 0;     // [B * pairs] keys merged (last-CTA finalize)
constexpr int CNT_COOP = 8192;  // two [B * pairs] arrival counters, alternating per launch
constexpr int CNT_COOP_OTHER = 12288;
constexpr int CNT_COOP_EPOCH = 24576;  // [B * pairs] launch epoch of the per-request barrier
constexpr int CNT_GRID = 30020;        // two grid arrival counters (flat kernel)
constexpr int CNT_GRID_EPOCH = 30022;
constexpr int CNT_SIZE = 32768;
constexpr int MAX_REQUEST_PAIRS = 4096;
// kernel MODE bits (per-request kernel): 1 plain split-KV, 3 cooperative finalize, | 4: every split
// holds at most one tile
constexpr int MODE_PLAIN = 1, MODE_COOP = 3, MODE_ONE = 4;

#define MUSE_GVA_SPIN_T0 unsigned _spin_n = 0
#define MUSE_GVA_SPIN_CHECK                  \
  do {                                       \
    if (++_spin_n > (1u << 24)) spin_fail(); \
  } while (0)

__device__ __noinline__ void spin_fail() {
  __trap();
}  // a co-residency barrier that never completes

template <bool F>
struct Cfg {
  static constexpr int NT = 256;  // consumer threads per CTA
  // flat kernel: one producer warpgroup issues every K/V copy (warp specialization), handing the
  // stages over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = 2;  // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / NT) / 8 * 8 > 248
                                   ? 248
                                   : ((BASEREGS * NTX - PREGS * NP) / NT) / 8 * 8;
  // cp.async pipeline depth: deeper for the long flat runs
  static constexpr int STAGES = F ? 4 : 3;
  static_assert(!WS || (NP % 8 == 0 && 64 % (NP / 8) == 0), "producer threads must cover a tile in whole passes");
};

struct Params {
  const __nv_bfloat16* qkv;  // [B * L, ld_qkv]: q (Hq * 64) | k (Hkv * 64) | v (Hkv * 64) | gate (Hq * 64)
  const int64_t* positions;  // [B * L]
  const float* cos_sin;      // [max_position, 64]: cos (32) | sin (32); read when rope
  const int* cache_seqlens;  // [B]: cached tokens + L
  const int64_t* cache_loc;  // [B * L]: cache rows of the block's tokens
  uint8_t* k_cache;          // [rows, Hkv, 64] e4m3
  uint8_t* v_cache;
  const int* page_table;  // [B, pt_stride]: cache row of each position (page size 1)
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;  // [B * L, Hq * 64]
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, pt_stride, window, rope, n_splits, nc;
  int ld_qkv, row_bytes;
  float scale_log2;  // softmax scale * log2(e)
  float eps;
  int coop;           // every CTA of the grid is resident: cooperative finalize
  int lrb;            // log2(row_bytes)
  int off32;          // both caches below 4 GB: 32-bit cache offsets
  unsigned ns_magic;  // ceil(2^32 / n_splits) (0: n_splits == 1)
};

// 32-bit offsets for qkv, the workspace and the page table (the host checks the sizes)
typedef int ix_t;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
// predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n" ::"r"(dst),
      "l"(src),
      "r"(src_bytes),
      "r"((int)pred));
}
// 16 zero bytes through the cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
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
// one arrival on the mbarrier once all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
// barrier over the NT consumer threads (named barrier 1) when a producer warpgroup exists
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
// the BF16 boundaries of the unfused path (q / k after the norm and after RoPE, the attention output)
__device__ __forceinline__ float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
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
// four 8x8 b16 matrices from registers to shared memory (lanes 8m..8m+7 give the row addresses of matrix m)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
      : "memory");
}

// ---- sm_90 warpgroup MMA ----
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
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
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
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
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
        "+f"(d[31]),
        "+f"(e[0]),
        "+f"(e[1]),
        "+f"(e[2]),
        "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step)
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
__device__ __forceinline__ uint8_t* cache_row(uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated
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
// rms_norm(y) * sigmoid(gate) of 8 dims of a 64-dim row (8 consecutive lanes hold the row) -> 8 BF16
__device__ __forceinline__ uint4 norm_gate8(const float (&y)[8], const uint4 graw, const float eps) {
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e)
    ss += y[e] * y[e];
  ss = oct_sum(ss);
  const float rn = rsqrtf(ss * (1.f / 64.f) + eps);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * sigm(gt.x), y[2 * e + 1] * rn * sigm(gt.y));
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
  }
  return ov;
}
__device__ __forceinline__ const __nv_bfloat16* gate_row(const Params& p, int b, int j, int pair, int hh) {
  return p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64;
}
__device__ __forceinline__ __nv_bfloat16* out_row(const Params& p, int b, int j, int pair, int hh) {
  return p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64;
}
// cached tokens of request b (the block starts at this position)
__device__ __forceinline__ int cached_len(const Params& p, int b) {
  return max(__ldg(p.cache_seqlens + b) - L, 0);
}

template <bool F>
struct Smem {
  uint8_t k[Cfg<F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<F>::STAGES * STAGE_BYTES];
  uint64_t full[8];   // producer mode: stage landed
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  int idx[2 * Cfg<F>::STAGES * TILE];
  // the block's raw q rows (bf16; producer mode: then the f16 normalized q in place), then, per tile (double
  // buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys, K-major, 64B swizzle
  alignas(1024) uint8_t kvq[18432];
  // the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[8192];
  __device__ __forceinline__ __nv_bfloat16* qst() {
    return reinterpret_cast<__nv_bfloat16*>(kvq);
  }
  alignas(16) __nv_bfloat16 kvst[L * 4 * 64];  // raw k (2 heads) then v (2 heads) rows per token
  alignas(16) uint8_t kn[L * ROWB];            // new keys of the block, [j][2 heads x 64] e4m3
  alignas(16) uint8_t vn[L * ROWB];
  alignas(16) float cs[L * 32];  // RoPE cos / sin of the block's positions
  alignas(16) float sn[L * 32];
  float scl[4];       // k_scale, v_scale
  long long cloc[L];  // cache rows of the block's tokens
  int flag;
  int sense;  // the cooperative barrier's epoch, read early
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
};

// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them
__device__ __forceinline__ void sum_copies(
    const Params& p,
    const int bp,
    const int j,
    const int hh,
    const int part,
    const bool act,
    float (&y)[8],
    float& lsum) {
  if (p.nc == 1) {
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
  if (p.nc == 8) {  // every copy's loads in one round trip
    if (act) {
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

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rms_norm * sigmoid(gate), store,
// reset the workspace. Loads of a group of passes first (one L2 round trip per group).
template <int NT>
__device__ __forceinline__ void
fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale) {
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
      graw[u] = *reinterpret_cast<const uint4*>(gate_row(p, b, j, pair, hh) + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      const float y[8] = {
          bf16r(xa[u].x * inv),
          bf16r(xa[u].y * inv),
          bf16r(xa[u].z * inv),
          bf16r(xa[u].w * inv),
          bf16r(xb[u].x * inv),
          bf16r(xb[u].y * inv),
          bf16r(xb[u].z * inv),
          bf16r(xb[u].w * inv)};
      *reinterpret_cast<uint4*>(out_row(p, b, j, pair, hh) + part * 8) = norm_gate8(y, graw[u], p.eps);
    }
  }
}

// rows [r_lo, r_hi) of request-pair bp's L * 16 rows: sum the copies, normalize, rms_norm * gate, store
template <int NT>
__device__ __forceinline__ void finalize_rows(
    const Params& p, const int b, const int pair, const int bp, const int r_lo, const int r_hi, const float vscale) {
  const int tid = threadIdx.x, part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {  // warp-uniform trip count (shuffles below)
    const int rr = rbase + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw =
        act ? *reinterpret_cast<const uint4*>(gate_row(p, b, j, pair, hh) + part * 8) : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      y[e] = bf16r(y[e] * inv);
    const uint4 ov = norm_gate8(y, graw, p.eps);
    if (act) *reinterpret_cast<uint4*>(out_row(p, b, j, pair, hh) + part * 8) = ov;
  }
}

// the flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into every tile
template <int NT, class SM>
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

// One (request b, KV pair) segment [start, end) of the request's key positions; seq = cached tokens.
// ROLE: 0 no producer (per-request kernels), 1 producer warpgroup, 2 consumers (flat kernel).
// MODE (per-request kernels): MODE_PLAIN / MODE_COOP, | MODE_ONE; 0 = decided at run time (flat kernel).
template <bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ void segment(
    const Params& p,
    Smem<FLAT>& S,
    const int b_,
    const int pair_,
    const bool first_split,
    const int start_,
    const int end_,
    const int seq_,
    const int n_keys_,
    const int copy_,
    const int chunk_) {
  // per-segment values as lane-0 broadcasts: provably warp-uniform, so the address math stays in uniform registers
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_);
#undef UNI
  constexpr bool ONE = !FLAT && (MODE & MODE_ONE) != 0;
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == MODE_COOP;
  constexpr int NT = Cfg<FLAT>::NT;
  constexpr int STAGES = Cfg<FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;

  if constexpr (WS) {
    constexpr int NP = Cfg<FLAT>::NP;
    constexpr int PR = NP / 8;     // rows per producer pass
    constexpr int PK = TILE / PR;  // passes per tile
    if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
      for (int st = 0; st < STAGES; ++st) {
        mbar_init_n(&S.full[st], NP);
        mbar_init_n(&S.empty[st], NT);
      }
      mbar_fence_init();
    }
    __syncthreads();
    if constexpr (ROLE == 1) {
      // ---- producer: 16-byte chunk (q & 7) of rows (q >> 3) + PR * k of every tile, zeros past the range;
      // the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.pt_stride;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "the swizzle chunk is the same for all of a thread's rows");
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + pos) : 0;
        }
      };
      load_pages(0, pg);
      for (int x = 0; x < ntiles; ++x) {
        const int st = x % STAGES;
        int pgn[PK];
        load_pages(x + 1, pgn);  // in flight while this tile's copies issue
        if (x >= STAGES) mbar_wait_full(&S.empty[st], ((x / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        if (p.off32 && start + x * TILE + TILE <= cache_end) {  // every row cached: one shift-add per row
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const int r = r0 + PR * k;
            const int pos = start + x * TILE + r;
            const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
            if (pos < cache_end) {
              if (p.off32) {
                const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              } else {
                const int64_t off = (int64_t)pg[k] * p.row_bytes + pcol;
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              }
            } else if (pos >= end) {
              cp_async16_zero(kb + so, p.k_cache);
              cp_async16_zero(vb + so, p.v_cache);
            }
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
#pragma unroll
        for (int k = 0; k < PK; ++k)
          pg[k] = pgn[k];
      }
      cp_wait<0>();
      __syncthreads();  // matches the consumers' end-of-segment barrier
      return;
    }
  }
  if constexpr (ROLE != 1) {
    const int prow = tid >> 1, phalf = tid & 1;
    const int* pt_row = p.page_table + (ix_t)b * p.pt_stride;
    const int part = tid & 7;
    // K/V copies: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + RPP * k. New-token rows come from
    // S.kn / S.vn; rows past the range are zeroed (masked out of S; V must be finite).
    const int cchunk = tid & 7, crow0 = tid >> 3;
    constexpr int RPP = NT / 8;  // rows per pass
    auto issue_kv = [&](int x, bool with_new) {
      const int st = x % STAGES;
      const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
      bool generic = false;  // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
      if (with_new && p.off32 && start + x * TILE + TILE <= min(end, seq)) {  // every row cached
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
          if (p.off32) {
            const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          } else {
            const int64_t off = (int64_t)idxs[r] * p.row_bytes + pair * 128 + cchunk * 16;
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          }
        } else if (pos < end) {
          if (with_new) {
            *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
            generic = true;
          }
        } else {
          *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
        }
      }
      if (generic) fence_proxy_async();
    };
    auto issue_idx = [&](int y) {
      if (phalf == 0 && prow < TILE && y < ntiles) {
        const int pos = start + y * TILE + prow;
        if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + pos);
      }
    };

    // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows, RoPE rows and constants ----
    const bool has_new = end > seq;
    constexpr int KPASS = (L * 4 + RPP - 1) / RPP;  // L*4 rows (k, v of 2 heads), RPP rows per pass
    // RoPE rows: threads 128..255, 16-byte chunk (tid & 15) of token ((tid - 128) >> 4)'s cos | sin row
    const bool rope_thread = p.rope && tid >= 128;
    const int64_t rope_pos = rope_thread ? __ldg(p.positions + b * L + ((tid - 128) >> 4)) : 0;
    {
      if constexpr (!WS) {
#pragma unroll
        for (int y = 0; y < STAGES - 1; ++y)
          issue_idx(y);
      }
      cp_commit();
      tfor<L * 16 * 8, NT>(tid, [&](int e) {
        const int rr = e >> 3, ch = e & 7;
        const int j = rr >> 4, hh = rr & 15;
        cp_async16(
            smem_u32(&S.qst()[rr * 64 + ch * 8]),
            p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8,
            16);
      });
      if (has_new) {
        tfor<L * 4 * 8, NT>(tid, [&](int e) {
          const int rr = e >> 3, ch = e & 7;
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
          cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
        });
      }
      if (tid == 8)
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      else if (tid == 9)
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      else if (!FLAT && M_COOP && tid == 10)  // the cooperative barrier's epoch, early
        cp_async4(smem_u32(&S.sense), p.ws_cnt + CNT_COOP_EPOCH + bp);
      else if (tid >= 16 && tid < 16 + L) {
        const int jj = tid - 16;
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
      }
      if (rope_thread) {
        const int e = tid - 128, j = e >> 4, c = e & 15;
        float* dst = c < 8 ? &S.cs[j * 32 + c * 4] : &S.sn[j * 32 + (c - 8) * 4];
        cp_async16(smem_u32(dst), p.cos_sin + rope_pos * 64 + c * 4, 16);
      }
      cp_commit();
      if (first_split) {  // warm L2 with the gate rows for whichever CTA finalizes
        tfor<L * 16, NT>(
            tid, [&](int e) { asm volatile("prefetch.global.L2 [%0];" ::"l"(gate_row(p, b, e >> 4, pair, e & 15))); });
      }

      // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
      cp_wait<WS ? 0 : 1>();
      csync<WS, NT>();
      if constexpr (!WS) {
        bool one = false;
        // a split with a single tile (caches < 4 GB): straight-line copies, then the commits the pipeline's
        // group count expects
        if (ONE && p.off32) {
          one = true;
          const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
          const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
          const int cend = min(end, seq);
#pragma unroll
          for (int k = 0; k < TILE / RPP; ++k) {
            const int r = crow0 + RPP * k;
            const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
            // cached rows copy, rows past the range zero-fill, the block's new rows are patched in below
            const int pr = start + r;
            const bool cached = pr < cend;
            const bool doit = cached || pr >= end;
            const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
            cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
            cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
          }
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k)
            cp_commit();
        }
        if (!one) {
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k) {
            if (k < ntiles) issue_kv(k, false);
            issue_idx(k + STAGES - 1);
            cp_commit();
          }
        }
        // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
        cp_wait<STAGES - 1>();
        csync<WS, NT>();
      }
    }

    // ---- 3. while the K/V tiles load: the queries and the block's new keys / values ----
    const float kscale = S.scl[0], vscale = S.scl[1];
    const float sl2 = p.scale_log2 * kscale;

    if constexpr (!WS) {
      // four threads per query row, 16 dims each, straight to the e4m3 A tile of the QK^T wgmma (64-byte rows,
      // 16-byte chunks swizzled by (row >> 1) & 3)
      constexpr int RP4 = NT / 4;
      constexpr int QP4 = L * 16 / RP4;
      const int q4 = tid & 3;
#pragma unroll
      for (int ps = 0; ps < QP4; ++ps) {
        const int rr = ps * RP4 + (tid >> 2);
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
        const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
        for (int e = 0; e < 16; ++e)
          x[e] *= r;
        if (p.rope) {
#pragma unroll
          for (int e = 0; e < 16; ++e)
            x[e] = bf16r(x[e]);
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
          x[e] = bf16r(x[e]);
        const int hk4 = hh >> 3, gg4 = hh & 7;
        const int r4 = j * 8 + gg4, kb = q4 * 16;
        *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) = make_uint4(
            e4m3x4f(x[0], x[1], x[2], x[3]),
            e4m3x4f(x[4], x[5], x[6], x[7]),
            e4m3x4f(x[8], x[9], x[10], x[11]),
            e4m3x4f(x[12], x[13], x[14], x[15]));
      }
      fence_proxy_async();  // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
    } else {
      // producer mode: eight threads per query row; f16 normalized q in place over the raw row
      constexpr int QPASS = L * 16 / RPP;
#pragma unroll
      for (int ps = 0; ps < QPASS; ++ps) {
        const int rr = ps * RPP + (tid >> 3);
        const int j = rr >> 4;
        const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + part * 8]);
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
        const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          x[e] *= r;
        if (p.rope) {
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] = bf16r(x[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = part * 4 + e;
            const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
          x[e] = bf16r(x[e]);
        uint4 qw;
        uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          qwp[e] = pack_h2(x[2 * e], x[2 * e + 1]);
        *reinterpret_cast<uint4*>(S.kvq + rr * 128 + part * 16) = qw;
      }
    }

    if (has_new) {
#pragma unroll
      for (int ps = 0; ps < KPASS; ++ps) {
        const int rr = ps * RPP + (tid >> 3);
        const bool live = rr < L * 4;
        const int kind = rr / (2 * L);
        const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
        float x[8];
        const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + part * 8]) : make_uint4(0, 0, 0, 0);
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
          const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] *= r;
          if (p.rope && live) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
              x[e] = bf16r(x[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int i = part * 4 + e;
              const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
              const float a0 = x[2 * e], a1 = x[2 * e + 1];
              x[2 * e] = a0 * c - a1 * sn;
              x[2 * e + 1] = a0 * sn + a1 * c;
            }
          }
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] = bf16r(x[e]);
          sc = __fdividef(1.f, kscale);
        } else {
          sc = __fdividef(1.f, vscale);
        }
        if (live) {
          uint32_t w0 = 0, w1 = 0;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            w0 |= (uint32_t)to_e4m3(bf16r(x[e] * sc)) << (8 * e);
            w1 |= (uint32_t)to_e4m3(bf16r(x[4 + e] * sc)) << (8 * e);
          }
          uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + part * 8;
          *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
          const int pos = seq + jj;
          // the cache store, by the one CTA whose range holds the token; slot 0 is the reserved CUDA-graph
          // padding slot, which store_cache never writes either
          if (pos >= start && pos < end && S.cloc[jj] != 0) {
            uint8_t* g8 = cache_row(kind == 0 ? p.k_cache : p.v_cache, p, S.cloc[jj], (2 * pair + hh) * 64 + part * 8);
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
            *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          }
        }
      }
      fence_proxy_async();  // new keys written with st.shared, read by the QK wgmma
    }

    // ---- consumer state: warpgroup = KV head, 64 rows = 8 tokens x 8 heads; warp = m-tile of tokens
    // 2 * wsub, 2 * wsub + 1 (rows g and g + 8 of each thread) ----
    const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0);
    const int wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
    const int wgi = hk;  // named barrier of this warpgroup
    float o[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        o[t][e] = 0.f;
    float m_r[2], l_r[2];
    // tiles with no window / causal / range edge skip the per-element mask
    const int lo_all = !p.window ? start : max(start, seq + (L - 1) - p.window + 1);
    const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

    // QK^T: FP8 wgmma from the e4m3 q tile and the FP8 K tile (K-major, 128B swizzle). PV: FP8 wgmma from P
    // (e4m3, registers) and a per-tile V^T (e4m3, 64B swizzle, built from the V tile with ldmatrix.trans).
    // Softmax with a lazily moved per-row offset; row sums from the ones rows of V^T.
    uint32_t qa8[2][4];
    if constexpr (WS) {
      // the f16 staging (row j * 16 + hk * 8 + g) -> the e4m3 A tile for the QK^T wgmma
      const int r0 = 16 * wsub + g, r1 = r0 + 8;
      const uint8_t* q0 = S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128;
      const uint8_t* q1 = S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128;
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
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();  // read by the wgmma after the loop's first barrier
    }
    float cr[2] = {0.f, 0.f};  // per-row offsets (log2 units), rows g and g+8
    const float ssc = sl2;     // raw score -> log2 units
    float lacc[4] = {0.f, 0.f, 0.f, 0.f};
    bool first = true;
    // the zero init stays before the loop (ptxas otherwise sinks it into the first wgmma's pipeline stage)
    float* oz = &o[0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e)
      reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e)
      reg_fence(lacc[e]);

    // V^T transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15
    const int vwq = warp & 3, vw = lane >> 2, vq = lane & 3;
    const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
    const int vr0 = (vw >= 4) ? 1 : 0;  // rows d + vr0 then d + 1 - vr0 (bank spread)
    const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
    const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
    const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
    const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
    // the V^T stores as two stmatrix.x4 per thread (per-request kernels; the flat kernel stores words)
    const int stj = lane & 7, stm = lane >> 3;
    const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
    constexpr bool STSM_ON = !FLAT;
    // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    int st_c = 0;
    uint32_t ph_c = 0u;
    // descriptor low words broadcast from lane 0 (uniform registers); +st*512 / +2 never carry out of the low word
    const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
    const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
    const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
    const uint32_t vsrc0 = smem_u32(S.v);
    uint8_t* vtb_c = S.kvq + hk * 4608;
    const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
    uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
    const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
    const int i_new = seq > start ? (seq - start) / TILE : 0;  // first tile that can hold the block's new rows
    // (producer mode) the common tiles -- no mask, no new rows -- are i in [r_lo, r_lo + r_span], found once
    uint32_t r_lo = 0x7fffffffu, r_span = 0u;
    if constexpr (WS) {
      const int hi2 = min(end - 1, seq - 1);
      const int a = (lo_all - start + TILE - 1) / TILE;
      const int z = hi2 - (TILE - 1) - start;
      const int bz = z >= 0 ? z / TILE : -1;
      r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
      r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
    }
    constexpr int UNR8 = WS ? 2 : 1;
#pragma unroll UNR8
    for (int i = 0; i < ntiles; ++i) {
      if constexpr (WS) {
        // tile i landed (+ new rows); the two warpgroups only meet at tile 0 (q staging) and on patched tiles
        mbar_wait_full(&S.full[st_c], ph_c);
        const bool patched =
            ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<NT>(&S, i, st_c, start, seq, end, tid);
        if (patched || i == 0) csync<WS, NT>();
      } else {
        cp_wait<STAGES - 2>();
        __syncthreads();  // tile i landed; the previous tile's PV is done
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
        // the previous tile's PV is done: its P registers are free for the transpose below
        wgmma_wait<1>();
#pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        float* od0 = &o[0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(od0[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          reg_fence(lacc[e]);
      }
      uint8_t* vtb = vtb_c;
      if (i == 0) {  // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV wgmma also produces
                     // the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
      // this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for key = 8h + 2q + b
      // within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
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
            *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel0);
            *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel1);
          }
        }
      }
      wgmma_wait<0>();
#pragma unroll
      for (int e = 0; e < 32; ++e)
        reg_fence(s[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if constexpr (WS) mbar_arrive(&S.empty[st]);  // K (wgmma) and V (transpose) of the stage are consumed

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
      // after a segment's first tile (producer mode) the offset test runs on the packed P: an e4m3 byte above 0x78
      // (P > 256, a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
      constexpr bool PCHK = WS;
      const bool chk = PCHK && !first;
      float mlo = -INFINITY, mhi = -INFINITY;
      if (!chk) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
          mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
        }
        mlo *= ssc;
        mhi *= ssc;
      }
      float dlo, dhi;
      if (first) {
        mlo = quad_max(mlo);
        mhi = quad_max(mhi);
        dlo = (mlo == -INFINITY) ? 0.f : mlo;
        dhi = (mhi == -INFINITY) ? 0.f : mhi;
        cr[0] = dlo;
        cr[1] = dhi;
        first = false;
      } else {
        dlo = cr[0];
        dhi = cr[1];
        if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
          // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
          mlo = quad_max(mlo);
          mhi = quad_max(mhi);
          const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
          const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            o[t][0] *= alo;
            o[t][1] *= alo;
            o[t][2] *= ahi;
            o[t][3] *= ahi;
          }
          lacc[0] *= alo;
          lacc[1] *= alo;
          lacc[2] *= ahi;
          lacc[3] *= ahi;
          cr[0] = nlo;
          cr[1] = nhi;
          dlo = nlo;
          dhi = nhi;
        }
      }
      // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of the
      // row sum) as an asynchronous wgmma
      if constexpr (PCHK) {
        auto pack2 = [&]() {
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(
                ex2(fmaf(sv[0], ssc, -dlo)),
                ex2(fmaf(sv[1], ssc, -dlo)),
                ex2(fmaf(sv[4], ssc, -dlo)),
                ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(
                ex2(fmaf(sv[2], ssc, -dhi)),
                ex2(fmaf(sv[3], ssc, -dhi)),
                ex2(fmaf(sv[6], ssc, -dhi)),
                ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(
                ex2(fmaf(sv[8], ssc, -dlo)),
                ex2(fmaf(sv[9], ssc, -dlo)),
                ex2(fmaf(sv[12], ssc, -dlo)),
                ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(
                ex2(fmaf(sv[10], ssc, -dhi)),
                ex2(fmaf(sv[11], ssc, -dhi)),
                ex2(fmaf(sv[14], ssc, -dhi)),
                ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) | (pa[1][0] + PB) |
                               (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) &
                              0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            // rare: offsets up to the tile's row maxima, state rescaled, both halves repacked (P <= 1 after)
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
            for (int t = 0; t < 8; ++t) {
              o[t][0] *= alo;
              o[t][1] *= alo;
              o[t][2] *= ahi;
              o[t][3] *= ahi;
            }
            lacc[0] *= alo;
            lacc[1] *= alo;
            lacc[2] *= ahi;
            lacc[3] *= ahi;
            cr[0] = nlo;
            cr[1] = nhi;
            dlo = nlo;
            dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        fence_proxy_async();  // every warp's V^T for this tile written and visible to the async proxy
        wgsync(wgi);
        wgmma_fence();
        wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
        wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        wgmma_commit();
      } else {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const float* sv = s + 16 * kk;
          pa[kk][0] = e4m3x4f(
              ex2(fmaf(sv[0], ssc, -dlo)),
              ex2(fmaf(sv[1], ssc, -dlo)),
              ex2(fmaf(sv[4], ssc, -dlo)),
              ex2(fmaf(sv[5], ssc, -dlo)));
          pa[kk][1] = e4m3x4f(
              ex2(fmaf(sv[2], ssc, -dhi)),
              ex2(fmaf(sv[3], ssc, -dhi)),
              ex2(fmaf(sv[6], ssc, -dhi)),
              ex2(fmaf(sv[7], ssc, -dhi)));
          pa[kk][2] = e4m3x4f(
              ex2(fmaf(sv[8], ssc, -dlo)),
              ex2(fmaf(sv[9], ssc, -dlo)),
              ex2(fmaf(sv[12], ssc, -dlo)),
              ex2(fmaf(sv[13], ssc, -dlo)));
          pa[kk][3] = e4m3x4f(
              ex2(fmaf(sv[10], ssc, -dhi)),
              ex2(fmaf(sv[11], ssc, -dhi)),
              ex2(fmaf(sv[14], ssc, -dhi)),
              ex2(fmaf(sv[15], ssc, -dhi)));
          // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0];
          if (kk == 0) {
            fence_proxy_async();  // every warp's V^T for this tile written and visible to the async proxy
            wgsync(wgi);
#pragma unroll
            for (int e = 0; e < 32; ++e)
              reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e)
              reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e)
            asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          wgmma_commit();
        }
      }
      {  // done before the next tile (no wgmma in flight across the loop edge)
        float* od = &o[0][0];
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      }
      if (++st_c == STAGES) {
        st_c = 0;
        ph_c ^= 1u;
      }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    }
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    {
      float* od = &o[0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e)
        reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        reg_fence(lacc[e]);
    }
    m_r[0] = first ? -INFINITY : cr[0];
    m_r[1] = first ? -INFINITY : cr[1];
    l_r[0] = 0.25f * lacc[0];  // every lane of the quad holds the full row sum; the merge quad-sums
    l_r[1] = 0.25f * lacc[2];

    // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = 2 * wsub + hf;
      const int hh = hk * 8 + g;
      const float lsum = quad_sum(l_r[hf]);
      const float f = (m_r[hf] == -INFINITY) ? 0.f : ex2(fminf(m_r[hf], 126.f));
      float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
      // 16-byte atomics: lane pairs (tig, tig ^ 1) swap halves so each lane holds 4 consecutive dims
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[t][2 * hf] * f, a1 = o[t][2 * hf + 1] * f;
        const float b0 = o[t + 1][2 * hf] * f, b1 = o[t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;  // even lane sends its t+1 pair, odd lane its t pair
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        red_v4(
            acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
      if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
    }
    // one acq_rel atomic by thread 0 after the CTA barrier releases every thread's reds (cumulativity through
    // bar.sync) and acquires the others' for the finalize's reads
    csync<WS, NT>();
    if (FLAT && M_COOP) {
      // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
    } else if (!FLAT && M_COOP) {
      // ---- all splits of this (request, KV pair) are resident: wait for every split's merge, then each split
      // finalizes its own slice of the rows
      const int split_idx = (int)blockIdx.x;
      int nact = fdiv_i(n_keys + chunk - 1, chunk);  // splits with keys
      int R = fdiv_i(L * 16 + nact - 1, nact);       // rows per CTA
      asm volatile("" : "+r"(nact), "+r"(R));        // keep both divisions above the barrier wait
      if (tid == 0) {
        // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
        // to arrive resets the other counter and bumps the epoch, so no departure counter is needed
        const int ep = S.sense;
        int* c = p.ws_cnt + ((ep & 1) ? CNT_COOP_OTHER : CNT_COOP) + bp;
        const int mine = end - start;
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
        if (old + mine == n_keys) {
          p.ws_cnt[((ep & 1) ? CNT_COOP : CNT_COOP_OTHER) + bp] = 0;
          p.ws_cnt[CNT_COOP_EPOCH + bp] = ep + 1;
        } else {
          int v;
          MUSE_GVA_SPIN_T0;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
            if (v >= n_keys) break;
            MUSE_GVA_SPIN_CHECK;
            __nanosleep(64);
          }
        }
      }
      csync<WS, NT>();
      const int r_lo2 = split_idx * R;
      finalize_rows<NT>(p, b, pair, bp, r_lo2, min(L * 16, r_lo2 + R), vscale);
    } else {
      if (tid == 0) {
        const int mine = end - start;
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                     : "=r"(old)
                     : "l"(p.ws_cnt + CNT_KEYS + bp), "r"(mine)
                     : "memory");
        S.flag = (old + mine == n_keys);
      }
      csync<WS, NT>();
      if (S.flag) {
        // ---- last CTA: sum the copies, normalize, rms_norm * sigmoid(gate), store; reset the workspace ----
        if (p.nc == 1)
          fin_nc1<NT>(p, b, pair, bp, vscale);
        else
          finalize_rows<NT>(p, b, pair, bp, 0, L * 16, vscale);
        if (tid == 0) p.ws_cnt[CNT_KEYS + bp] = 0;
      }
    }
    __syncthreads();  // shared memory is reused by the next segment
  }
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count), each CTA
// finalizes its own slice of all requests' rows. Runs on the NT consumer threads.
template <int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  csync<true, NT>();
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch read at kernel start): the last CTA to arrive
    // resets the other counter and bumps the epoch
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + CNT_GRID + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    if (old + 1 == G) {
      p.ws_cnt[CNT_GRID + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[CNT_GRID_EPOCH] = ep + 1;
    } else {
      int v;
      MUSE_GVA_SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        MUSE_GVA_SPIN_CHECK;
        __nanosleep(64);
      }
    }
  }
  csync<true, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {  // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw =
        act ? *reinterpret_cast<const uint4*>(gate_row(p, b, j, pair, hh) + part * 8) : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      y[e] = bf16r(y[e] * inv);
    const uint4 ov = norm_gate8(y, graw, p.eps);
    if (act) *reinterpret_cast<uint4*>(out_row(p, b, j, pair, hh) + part * 8) = ov;
  }
}

template <bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<FLAT>::NTX, Cfg<FLAT>::MINB)
    gated_verify_attention_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<FLAT>::NT;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<FLAT>& S = *reinterpret_cast<Smem<FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if constexpr (!FLAT) {
    // grid (n_splits, B, pairs): request b, split `split` of its window / context, whole tiles per split
    const int split = blockIdx.x, b = blockIdx.y;
    const int seq = cached_len(p, b);
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    const int ntl = ((n_keys + TILE - 1) / TILE) + p.n_splits - 1;
    const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) * TILE;
    const int start = lo + split * chunk;
    const int end = min(seq + L, start + chunk);
    // trailing splits may get no keys: the merge counts keys and the cooperative finalize the splits with keys
    if (start >= end) return;
    segment<false, 0, MODE>(
        p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc, chunk);
  } else {
    if (p.coop && threadIdx.x == 0) {  // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + CNT_GRID_EPOCH);
      cp_commit();
    }
    // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work); warp 0
    // builds the prefix sums
    if (threadIdx.x < 32) {
      int run = 0;
      for (int b0 = 0; b0 < p.B; b0 += 32) {
        const int b = b0 + (int)threadIdx.x;
        int n = 0;
        if (b < p.B) {
          const int seq = cached_len(p, b);
          const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
          n = seq + L - lo;
        }
        int incl = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t = __shfl_up_sync(0xffffffffu, incl, o);
          if ((int)threadIdx.x >= o) incl += t;
        }
        if (b < p.B) S.cum[b + 1] = run + incl;
        run += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (threadIdx.x == 0) S.cum[0] = 0;
    }
    __syncthreads();
    const int64_t T = (int64_t)S.cum[p.B] + (int64_t)(p.B - 1) * SEGK;
    const int c = blockIdx.x, G = gridDim.x;
    auto vmap = [&](int v) -> int {  // virtual -> real key position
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
    const int cs = vmap((int)((int64_t)c * T / G));
    const int ce = vmap((int)((int64_t)(c + 1) * T / G));
    if (cs >= ce) {
      if (p.coop && threadIdx.x < NT) flat_finalize<NT>(p, &S.sense);  // still part of the grid-wide finalize
      return;
    }
    // segment list in shared memory (keeps the per-segment loop state out of registers)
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
    __syncthreads();
    const int nseg = S.nseg;
    auto run_segments = [&](auto role) {
      constexpr int R = decltype(role)::value;
#pragma unroll 1
      for (int k = 0; k < nseg; ++k) {
        const int b = S.seg[k][0];
        const int seq = cached_len(p, b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        const int n_keys = seq + L - lo;
        const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
        if (s0 < s1) segment<true, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, c - fdiv_i(c, p.nc) * p.nc, 0);
      }
    };
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<true>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<true>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if (p.coop) flat_finalize<NT>(p, &S.sense);
    }
  }
}

#undef MUSE_GVA_SPIN_T0
#undef MUSE_GVA_SPIN_CHECK

using KernelFn = void (*)(const Params);

// Per-device launch state: the dynamic shared memory opt-in and the occupancy the cooperative modes rely on.
struct KernelTable {
  static constexpr int kMaxDevices = 64;
  bool ready = false;
  int num_sms = 0;
  int occ_coop = 0, occ_coop_one = 0, occ_flat = 0;

  static constexpr int smem_split = (int)sizeof(Smem<false>) + 1024;
  static constexpr int smem_flat = (int)sizeof(Smem<true>) + 1024;

  static KernelTable& get(int device) {
    static KernelTable tables[kMaxDevices];
    host::RuntimeCheck(device >= 0 && device < kMaxDevices, "device ordinal out of range: ", device);
    KernelTable& t = tables[device];
    if (!t.ready) {
      using namespace host;
      const KernelFn split_kernels[4] = {
          gated_verify_attention_kernel<false, MODE_PLAIN>,
          gated_verify_attention_kernel<false, MODE_COOP>,
          gated_verify_attention_kernel<false, MODE_PLAIN | MODE_ONE>,
          gated_verify_attention_kernel<false, MODE_COOP | MODE_ONE>};
      for (const KernelFn k : split_kernels)
        RuntimeDeviceCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_split));
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          gated_verify_attention_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_flat));
      t.occ_coop = (int)runtime::get_blocks_per_sm(split_kernels[1], Cfg<false>::NTX, smem_split);
      t.occ_coop_one = (int)runtime::get_blocks_per_sm(split_kernels[3], Cfg<false>::NTX, smem_split);
      t.occ_flat = (int)runtime::get_blocks_per_sm(gated_verify_attention_kernel<true>, Cfg<true>::NTX, smem_flat);
      t.num_sms = (int)runtime::get_sm_count(device);
      t.ready = true;
    }
    return t;
  }
};

struct MuseSparkGatedVerifyAttention {
  static void
  run(const tvm::ffi::TensorView qkv,                          // [B * 8, (2 * Hq + 2 * Hkv) * 64] bf16, row stride ld
      const tvm::ffi::TensorView positions,                    // [B * 8] int64
      const tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin,  // [max_position, 64] fp32 (RoPE layers)
      const tvm::ffi::TensorView cache_seqlens,                // [B] int32: cached tokens + 8
      const tvm::ffi::TensorView cache_loc,                    // [B * 8] int64
      const tvm::ffi::TensorView k_cache,                      // [rows, Hkv, 64] e4m3
      const tvm::ffi::TensorView v_cache,                      // [rows, Hkv, 64] e4m3
      const tvm::ffi::TensorView page_table,                   // [B, width] int32, row stride pt_stride
      const tvm::ffi::TensorView k_scale,                      // [1] fp32
      const tvm::ffi::TensorView v_scale,                      // [1] fp32
      const tvm::ffi::TensorView out,                          // [B * 8, Hq * 64] bf16
      const tvm::ffi::TensorView ws_acc,                       // fp32, zero between launches
      const tvm::ffi::TensorView ws_l,                         // fp32, zero between launches
      const tvm::ffi::TensorView ws_cnt,                       // int32 counters, zero-initialized once
      int64_t window,                                          // keys a query attends on sliding layers; 0 = all
      int64_t n_splits,
      bool flat,
      int64_t nc,
      bool coop,
      double softmax_scale,
      double eps) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto W = SymbolicSize{"qkv_width"};
    auto LD = SymbolicSize{"qkv_stride"};
    auto B = SymbolicSize{"batch"};
    auto PW = SymbolicSize{"page_table_width"};
    auto PS = SymbolicSize{"page_table_stride"};
    auto N = SymbolicSize{"cache_rows"};
    auto Hkv = SymbolicSize{"num_kv_heads"};
    auto HQD = SymbolicSize{"q_width"};
    auto P = SymbolicSize{"max_position"};
    auto A = SymbolicSize{"ws_acc"};
    auto R = SymbolicSize{"ws_rows"};
    auto C = SymbolicSize{"ws_counters"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T, W}).with_strides({LD, 1}).with_dtype<bf16_t>().with_device(device).verify(qkv);
    TensorMatcher({T}).with_dtype<int64_t>().with_device(device).verify(positions).verify(cache_loc);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
    TensorMatcher({N, Hkv, 64}).with_dtype<fp8_e4m3_t, uint8_t>().with_device(device).verify(k_cache).verify(v_cache);
    TensorMatcher({B, PW}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(k_scale).verify(v_scale);
    TensorMatcher({T, HQD}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({A}).with_dtype<fp32_t>().with_device(device).verify(ws_acc);
    TensorMatcher({R}).with_dtype<fp32_t>().with_device(device).verify(ws_l);
    TensorMatcher({C}).with_dtype<int32_t>().with_device(device).verify(ws_cnt);
    if (cos_sin.has_value()) {
      TensorMatcher({P, 64}).with_dtype<fp32_t>().with_device(device).verify(cos_sin.value());
    }

    const int64_t batch = B.unwrap(), num_kv_heads = Hkv.unwrap(), num_q_heads = HQD.unwrap() / 64;
    const int64_t pairs = num_kv_heads / 2;
    RuntimeCheck(T.unwrap() == batch * L, "expected ", L, " query tokens per request");
    RuntimeCheck(
        HQD.unwrap() % 64 == 0 && num_q_heads == 8 * num_kv_heads && num_kv_heads % 2 == 0,
        "expected 8 query heads per KV head, an even number of KV heads and head_dim 64");
    RuntimeCheck(W.unwrap() == (2 * num_q_heads + 2 * num_kv_heads) * 64, "qkv must be q | k | v | gate");
    RuntimeCheck(batch >= 1 && batch <= MAXB && batch * pairs <= MAX_REQUEST_PAIRS, "unsupported batch ", batch);
    RuntimeCheck(n_splits >= 1 && n_splits <= 1024 && nc >= 1, "bad launch plan");
    RuntimeCheck(window >= 0, "window must be >= 0");
    RuntimeCheck(
        A.unwrap() >= batch * pairs * nc * L * 16 * 64 && R.unwrap() >= batch * pairs * nc * L * 16 &&
            C.unwrap() >= CNT_SIZE,
        "workspace too small");
    RuntimeCheck(LD.unwrap() >= W.unwrap(), "qkv rows overlap");
    RuntimeCheck(
        A.unwrap() < (int64_t(1) << 31) && T.unwrap() * LD.unwrap() < (int64_t(1) << 31) &&
            out.numel() < (int64_t(1) << 31) && PS.unwrap() * batch < (int64_t(1) << 31),
        "32-bit indexing");
    RuntimeCheck(N.unwrap() < (int64_t(1) << 31), "cache rows must fit in 31 bits");

    Params p{};
    p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
    p.positions = static_cast<const int64_t*>(positions.data_ptr());
    p.cos_sin = cos_sin.has_value() ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr;
    p.cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr());
    p.cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr());
    p.k_cache = static_cast<uint8_t*>(k_cache.data_ptr());
    p.v_cache = static_cast<uint8_t*>(v_cache.data_ptr());
    p.page_table = static_cast<const int*>(page_table.data_ptr());
    p.k_scale = static_cast<const float*>(k_scale.data_ptr());
    p.v_scale = static_cast<const float*>(v_scale.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.ws_acc = static_cast<float*>(ws_acc.data_ptr());
    p.ws_l = static_cast<float*>(ws_l.data_ptr());
    p.ws_cnt = static_cast<int*>(ws_cnt.data_ptr());
    p.B = (int)batch;
    p.Hq = (int)num_q_heads;
    p.Hkv = (int)num_kv_heads;
    p.pt_stride = (int)PS.unwrap();
    p.window = (int)window;
    p.rope = cos_sin.has_value() ? 1 : 0;
    p.n_splits = (int)n_splits;
    p.nc = (int)nc;
    p.ld_qkv = (int)LD.unwrap();
    p.row_bytes = (int)(num_kv_heads * 64);
    RuntimeCheck((p.row_bytes & (p.row_bytes - 1)) == 0, "num_kv_heads * 64 must be a power of two");
    p.lrb = 0;
    while ((1 << p.lrb) < p.row_bytes)
      ++p.lrb;
    p.off32 = (N.unwrap() * p.row_bytes < (int64_t(1) << 32)) ? 1 : 0;
    p.scale_log2 = (float)(softmax_scale * 1.4426950408889634);
    p.eps = (float)eps;
    p.ns_magic = n_splits >= 2 ? (unsigned)(((uint64_t(1) << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
    p.coop = coop ? 1 : 0;

    const DLDevice dl_device = device.unwrap();
    const KernelTable& kt = KernelTable::get(dl_device.device_id);
    const dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)batch, (unsigned)pairs);
    const int64_t num_ctas = (int64_t)grid.x * grid.y * grid.z;
    KernelFn kernel;
    if (flat) {
      // the grid-wide finalize waits for every CTA: only when the whole grid is resident
      if (p.coop && num_ctas > (int64_t)kt.occ_flat * kt.num_sms) p.coop = 0;
      kernel = gated_verify_attention_kernel<true>;
    } else {
      // every split holds at most one tile when the splits cover the longest request's keys
      const int64_t kmax = window ? std::min<int64_t>(window + L - 1, PW.unwrap()) : PW.unwrap();
      const bool one = n_splits * TILE >= kmax;
      const int occ = one ? kt.occ_coop_one : kt.occ_coop;
      if (p.coop && num_ctas > (int64_t)occ * kt.num_sms) p.coop = 0;
      if (one)
        kernel = p.coop ? gated_verify_attention_kernel<false, MODE_COOP | MODE_ONE>
                        : gated_verify_attention_kernel<false, MODE_PLAIN | MODE_ONE>;
      else
        kernel =
            p.coop ? gated_verify_attention_kernel<false, MODE_COOP> : gated_verify_attention_kernel<false, MODE_PLAIN>;
    }
    LaunchKernel(
        grid,
        flat ? Cfg<true>::NTX : Cfg<false>::NTX,
        dl_device,
        flat ? KernelTable::smem_flat : KernelTable::smem_split)(kernel, p);
  }
};

}  // namespace muse_gated_verify

using muse_gated_verify::MuseSparkGatedVerifyAttention;

}  // namespace sglang
