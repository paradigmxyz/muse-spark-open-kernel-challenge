// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright vjeux
// Adapted from https://github.com/vjeux/okc-2026 (commit f35a41e, muse_attention_decode.py). Modified for SGLang:
// FA3 paged-cache inputs, the sliding-window pool, unused variants removed, long asm lines split.
// Fused gated attention decode for Muse Spark Open (QK norm, RoPE, FP8 KV store, split-KV attention,
// output RMSNorm x sigmoid gate in one launch).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

namespace {

__device__ __noinline__ void spin_fail() {
  __trap();
}
// grid-barrier spin guard: trap after 2^24 polls (seconds) instead of hanging; an iteration count, not %globaltimer
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK                           \
  do {                                       \
    if (++_spin_n > (1u << 24)) spin_fail(); \
  } while (0)
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;  // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warpgroup issues every K/V copy; the stages are handed over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;  // producer threads
  static constexpr int NTX = NT + NP;      // threads per CTA
  static constexpr int MINB = 2;           // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / NT) / 8 * 8 > 248
                                   ? 248
                                   : ((BASEREGS * NTX - PREGS * NP) / NT) / 8 * 8;
  // cp.async pipeline depth (64-key tiles)
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(
      !WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
      "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int ROWB = 128;                 // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;  // 8 KB per stage for K (same for V)
constexpr int MAXB = 512;                 // flat partition: requests per call
constexpr int MAXSEG = 64;                // flat partition: segments per CTA

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* cos_sin;  // stock's FP32 RoPE table (rotary_emb.cos_sin_cache): row = position, 32 cos then 32 sin
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;           // per-request grids that are all resident: every CTA finalizes a slice of the rows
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
  // predicated copy: pred = 0 issues nothing, src_bytes = 0 zero-fills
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

// ---- sm_90 mbarriers and bulk copies ----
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
  asm volatile(
      "{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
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
// two e4m3 (HIGH 16 bits of x) -> f16x2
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
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void
mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 lds128(const uint8_t* p) {
  return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ uint2 lds64(const uint8_t* p) {
  return *reinterpret_cast<const uint2*>(p);
}

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void
load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0, uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140);
  b0[0] = cvt2(x);
  b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362);
  b0[2] = cvt2(x);
  b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140);
  b0[4] = cvt2(x);
  b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362);
  b0[6] = cvt2(x);
  b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140);
  b1[0] = cvt2(x);
  b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362);
  b1[2] = cvt2(x);
  b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140);
  b1[4] = cvt2(x);
  b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362);
  b1[6] = cvt2(x);
  b1[7] = cvt2h(x);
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
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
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
__device__ __forceinline__ void reg_fence(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}
// ACC<n>(h): the "+f" operands d[h0] .. d[h<n-1>] (h: the tens digit, empty for 0..9), so an accumulator
// list d[0 .. 10 k + r - 1] is ACC10(), ACC10(1), .., ACC10(k - 1), ACC<r>(k)
#define ACC2(h) "+f"(d[h##0]), "+f"(d[h##1])
#define ACC4(h) ACC2(h), "+f"(d[h##2]), "+f"(d[h##3])
#define ACC6(h) ACC4(h), "+f"(d[h##4]), "+f"(d[h##5])
#define ACC8(h) ACC6(h), "+f"(d[h##6]), "+f"(d[h##7])
#define ACC10(h) ACC8(h), "+f"(d[h##8]), "+f"(d[h##9])
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : ACC10(), ACC10(1), ACC10(2), ACC2(3)
      : "l"(da), "l"(db), "r"(scale_d));
}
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
      : ACC10(), ACC10(1), ACC10(2), ACC2(3), "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step)
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal: the correction below absorbs its error
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// sigmoid for the output gate: exp + fast reciprocal
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes)
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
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
// Four P values of one row: packed to e4m3 for the PV wgmma, their FP32 sum added to the row sum (FA3 sums P in FP32
// before its FP8 conversion)
__device__ __forceinline__ uint32_t p4(float x0, float x1, float x2, float x3, float& sum) {
  sum += (x0 + x1) + (x2 + x3);
  return e4m3x4f(x0, x1, x2, x3);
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
// 8 bf16 (16 bytes) to FP32
__device__ __forceinline__ void bf16x8(const uint4 v, float* x) {
  const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 f = __bfloat1622float2(h2[e]);
    x[2 * e] = f.x;
    x[2 * e + 1] = f.y;
  }
}
// RoPE of query row j's position on the dim pairs (x[2e], x[2e + 1]) at rotary frequencies i0 + e, e < N (the
// row's cos / sin are staged in S.cs / S.sn)
template <int N, class SM>
__device__ __forceinline__ void rope_pairs(const SM& S, const int j, const int i0, float* x) {
#pragma unroll
  for (int e = 0; e < N; ++e) {
    const int i = i0 + e;
    const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
    const float a0 = x[2 * e], a1 = x[2 * e + 1];
    x[2 * e] = a0 * c - a1 * sn;
    x[2 * e + 1] = a0 * sn + a1 * c;
  }
}

template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];
  uint64_t pbar[4];  // producer mode: page-index slots landed (TMA)
  int pgc;
  int dbgn;
  int vidx;
  alignas(128) int pidx[4][80];  // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];              // producer mode: stage landed (one arrival per producer thread as its copies complete)
  uint64_t empty[8];             // producer mode: stage consumed (one arrival per consumer thread)
  uint64_t vtf[2];
  uint64_t vte[2];
  uint64_t qdone;
  int claim[2];
  int nxt[4][2];
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue; producer mode keeps the f16 / staged q here, in place). L == 8: then,
  // per tile (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys
  // (permuted to the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() {
    return reinterpret_cast<__nv_bfloat16*>(kvq);
  }
  __nv_bfloat16 kvst[L * 4 * 64];  // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];   // unused; kept so the shared-memory layout stays unchanged
  uint8_t kn[L * ROWB];            // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  alignas(16) float cs[L * 32];  // RoPE cos / sin of the block's positions (stock's table rows, cp.async)
  alignas(16) float sn[L * 32];
  float scl[4];       // k_scale, v_scale
  long long cloc[L];  // cache rows of the block's tokens
  int flag;
  int sense;  // the cooperative barrier's flag, read early (prologue) with the constants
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

// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4.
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
  if (p.nc == 1) {  // one copy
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
  if (p.nc == 8) {  // eight workspace copies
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

// Finalize, per thread: 8 columns (part) of output row (request b, query j, head 16 * pair + hh); a row's 64
// columns sit on 8 consecutive lanes. The gate's columns in qkv, and the columns' place in out:
template <int L>
__device__ __forceinline__ uint4 gate8(const Params& p, int b, int j, int pair, int hh, int part) {
  return *reinterpret_cast<const uint4*>(
      p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
}
template <int L>
__device__ __forceinline__ uint4* out8(const Params& p, int b, int j, int pair, int hh, int part) {
  return reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8);
}
// o / l (y: the summed o, lsum: the summed l), RMSNorm over the row, times sigmoid(gate); every lane of the warp
// takes part (shuffles)
__device__ __forceinline__ uint4 norm_gate8(float (&y)[8], const float lsum, const float vscale, const uint4 graw) {
  const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    y[e] = y[e] * inv;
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
  return ov;
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace.
template <int L, int NT>
__device__ __forceinline__ void
fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale) {
  const int tid = threadIdx.x;
  // loads of a group of passes first, then math and stores; groups of 2 passes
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
      graw[u] = gate8<L>(p, b, j, pair, hh, part);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      float y[8] = {xa[u].x, xa[u].y, xa[u].z, xa[u].w, xb[u].x, xb[u].y, xb[u].z, xb[u].w};
      *out8<L>(p, b, j, pair, hh, part) = norm_gate8(y, lc[u], vscale, graw[u]);
    }
  }
}

// New-token K/V rows (S.kn / S.vn, row n = position - seq) into stage st: 16-byte chunk c of tile row r
template <class SM>
__device__ __forceinline__ void put_new(SM& S, int st, int r, int c, int n) {
  const int sw = ((c ^ (r & 7)) << 4);
  *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
      *reinterpret_cast<const uint4*>(S.kn + n * ROWB + c * 16);
  *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
      *reinterpret_cast<const uint4*>(S.vn + n * ROWB + c * 16);
}
// every new-token row of the tile starting at key t0 (positions in [seq, end)) into stage st, by NT threads;
// returns whether there was one (the same for every thread)
template <int L, int NT, class SM>
__device__ __forceinline__ bool put_new_rows(SM& S, int t0, int st, int seq, int end, int tid) {
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3);
      put_new(S, st, pos - t0, e & 7, pos - seq);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

// the q_len 8 flat loop's rare new-row patch, out of line
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  return put_new_rows<L, NT>(*Sp, start + i * TILE, st, seq, end, tid);
}

// One (request b, KV pair) segment [start, end) of the request's key positions.
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ void segment(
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
    const bool skip_init_ = false) {
  // per-segment values as lane-0 broadcasts (provably warp-uniform)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments)
  // MODE (per-request builds): 1 plain split-KV, 3 cooperative; 0 = decided at run time (flat kernels);
  // | 4 = grids whose every split holds at most one tile (the host checks)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast: provably warp-uniform; CUTLASS's canonical_warp_idx_sync idiom)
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
          mbar_init_n(&S.empty[st], NT);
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
      // page indices by TMA (q_len 1 flat only; the q_len 8 flat kernel reads them with __ldg)
      constexpr bool TMAPG_ON = (L == 1);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;  // fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
        if (q == 0) {
          for (int st = 0; st < PS; ++st)
            mbar_init_n(&S.pbar[st], 1);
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
        for (int x = 0; x < PD; ++x)
          fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);  // window offset of the first page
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

      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);  // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row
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

        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");  // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k)
            pg[k] = pgn[k];
        }
      }

      cp_wait<0>();
      __syncthreads();  // matches the consumers' end-of-segment barrier

      return;
    }
  }
  if constexpr (ROLE != 1) {
    const int prow = tid >> 1, phalf = tid & 1;
    const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
    const int part = tid & 7;

    // ---- producer helpers ----
    // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k.
    // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
    const int cchunk = tid & 7, crow0 = tid >> 3;
    constexpr int RPP = NT / 8;  // rows per pass
    auto issue_kv = [&](int x, bool with_new) {
      const int st = x % STAGES;
      const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
      bool generic = false;  // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
      // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add per row
      if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {  // in-loop issues only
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
            put_new(S, st, r, cchunk, pos - seq);
            generic = true;
          }
        } else {  // past the range: masked out of S; V must be finite (P = 0 times V)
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
    auto ws_acquire = [&](int i, int st) {
      mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
      return put_new_rows<L, NT>(S, start + i * TILE, st, seq, end, tid);
    };

    // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
    int tidL = tid, partL = part;        // (re-read after the page-index copies are issued)
    constexpr int QPASS = L * 16 / RPP;  // L*16 rows, RPP rows per pass
    const bool has_new = end > seq;
    constexpr int KPASS = (L * 4 + RPP - 1) / RPP;  // L*4 rows (k, v of 2 heads), RPP rows per pass
    constexpr bool QDIR = L == 8 && !WS;
    constexpr bool IDXF = !WS;
    {
      if constexpr (!WS) {
#pragma unroll
        for (int y = 0; y < STAGES - 1; ++y)
          issue_idx(y);
      }
      cp_commit();

      pdl_wait();  // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
      // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
      tfor<L * 16 * 8, NT>(tidL, [&](int e) {
        const int rr = e >> 3, ch = e & 7;
        const int j = rr >> 4, hh = rr & 15;
        cp_async16(
            smem_u32(&S.qst()[rr * 64 + ch * 8]),
            p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8,
            16);
      });
      if (has_new) {
        tfor<L * 4 * 8, NT>(tidL, [&](int e) {
          const int rr = e >> 3, ch = e & 7;
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
          cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
        });
      }
      // stock's RoPE table rows of positions seq .. seq + L - 1 (FP32: 32 cos then 32 sin, 256 B per position): in this
      // group too
      if (p.rope) {
        tfor<L * 16, NT>(tidL, [&](int e) {
          const int j = e >> 4, c = e & 15;
          float* dst = c < 8 ? &S.cs[j * 32 + 4 * c] : &S.sn[j * 32 + 4 * (c - 8)];
          cp_async16(smem_u32(dst), p.cos_sin + (ix_t)(seq + j) * 64 + 4 * c, 16);
        });
      }
      // small per-call constants: staged with the same group
      if (tidL == 8)
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      else if (tidL == 9)
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      else if (!FLAT && M_COOP && tidL == 10)  // the coop barrier's flag / epoch, early
        cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
      else if (tidL >= 16 && tidL < 16 + L) {
        const int jj = tidL - 16;
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
      }
      cp_commit();
      if (split == 0) {  // warm L2 with the gate rows for whichever CTA finishes last
        tfor<L * 16, NT>(tidL, [&](int e) {
          const __nv_bfloat16* gp =
              p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
        });
      }

      // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
      // (per-request kernels): wait for the page-index group only (committed first)
      cp_wait<IDXF ? 1 : 0>();
      csync<WS, NT>();
      if constexpr (!WS) {
        bool one = false;
        // a CTA with a single fully cached tile (page size 1, caches < 4 GB): straight-line copies, then the commits
        // the pipeline's group count expects
        if (ONE && p.off32 && p.lp == 0) {
          one = true;
          const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
          const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
          const int cend = min(end, seq);
#pragma unroll
          for (int k = 0; k < TILE / RPP; ++k) {
            const int r = crow0 + RPP * k;
            const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);

            // branch-free: cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the
            // block's new rows are skipped (written by the patch pass after the new-k/v pass)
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
          for (int k = 0; k < STAGES - 1; ++k) {
            if (k < ntiles) issue_kv(k, false);
            issue_idx(k + STAGES - 1);
            cp_commit();
          }
        }
      }
    }

    if constexpr (IDXF) {  // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
      cp_wait<STAGES - 1>();
      csync<WS, NT>();
    }
    // ---- 3. while they load: queries, the block's new keys / values (the RoPE rows came with the q group) ----
    csync<WS, NT>();

    const float kscale = S.scl[0], vscale = S.scl[1];
    const float sl2 = p.scale_log2 * kscale;

    if constexpr (QDIR) {
      // (q_len 8, per-request kernels): four threads per query row, 16 dims each; same math per element
      constexpr int RP4 = NT / 4;  // rows per pass
      constexpr int QP4 = L * 16 / RP4;
      const int q4 = tidL & 3;
#pragma unroll
      for (int ps = 0; ps < QP4; ++ps) {
        const int rr = ps * RP4 + (tidL >> 2);
        const int j = rr >> 4, hh = rr & 15;
        const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
        const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
        float x[16];
        bf16x8(qa, x);
        bf16x8(qb, x + 8);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e)
          ss += x[e] * x[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 16; ++e)
          x[e] *= r;
        if (p.rope) rope_pairs<8>(S, j, q4 * 8, x);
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
        float x[8];
        bf16x8(*reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]), x);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          ss += x[e] * x[e];
        ss = oct_sum(ss);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          x[e] *= r;
        if (p.rope) rope_pairs<4>(S, j, partL * 4, x);
        // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
        uint4 qw;
        uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
        // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
        // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
        const float qsc = (L == 8) ? 1.f : sl2;
        const int hk = hh >> 3, gg = hh & 7;
#pragma unroll
        for (int e = 0; e < 4; ++e)
          qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
        // (word order 0,2,1,3: see the Q A-fragment load)
        if constexpr (L == 1) {
          const uint32_t t1 = qwp[1];
          qwp[1] = qwp[2];
          qwp[2] = t1;
        }
        if constexpr (WS) {  // in place over the raw row (same thread, same 16 bytes)
          *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
        } else {
          uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
          *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
        }
      }
    // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
    if constexpr (QDIR) fence_proxy_async();

    if (has_new) {
#pragma unroll
      for (int ps = 0; ps < KPASS; ++ps) {
        const int rr = ps * RPP + (tidL >> 3);
        const bool live = rr < L * 4;
        const int kind = rr / (2 * L);
        const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
        float x[8];
        bf16x8(live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0), x);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          ss += x[e] * x[e];
        ss = oct_sum(ss);  // every lane of the warp (rows of both kinds share warps)
        float sc;
        if (kind == 0) {
          const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] *= r;
          if (p.rope && live) rope_pairs<4>(S, jj, partL * 4, x);
          sc = __fdividef(1.f, kscale);  // exact for the power-of-two scales
        } else {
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
          const int64_t row = S.cloc[jj];
          if (pos >= start && pos < end && row > 0) {  // (slot 0: CUDA-graph padding, as stock skips it)
            uint8_t* g8 = const_cast<uint8_t*>(
                cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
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
          if (pos >= seq && pos < end) put_new(S, st, r, cchunk, pos - seq);
        }
      }
      if (L == 8) fence_proxy_async();  // new keys written with st.shared, read by the QK wgmma
    }

    // ---- consumer state ----
    constexpr int MT = 1;                   // m-tiles per warp
    constexpr int NROW = (L == 1) ? 1 : 2;  // rows per thread
    // L==8: warpgroup = KV head
    const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
    const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
    const int wgi = hk;  // named barrier of this warpgroup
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
        qa[0][0] = l0.x;
        qa[0][1] = l0.y;
        qa[1][0] = l0.z;
        qa[1][1] = l0.w;
        qa[2][0] = l1.x;
        qa[2][1] = l1.y;
        qa[3][0] = l1.z;
        qa[3][1] = l1.w;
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
          kw[nt][0] = kb.x;
          kw[nt][1] = kb.y;
          kw[nt][2] = kb.z;
          kw[nt][3] = kb.w;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {  // (unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
          float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mma_f16(
                se,
                qa[2 * h][0],
                qa[2 * h][1],
                qa[2 * h + 1][0],
                qa[2 * h + 1][1],
                cvt2(kw[nt][2 * h]),
                cvt2h(kw[nt][2 * h]));
            mma_f16(
                so,
                qa[2 * h][0],
                qa[2 * h][1],
                qa[2 * h + 1][0],
                qa[2 * h + 1][1],
                cvt2(kw[nt][2 * h + 1]),
                cvt2h(kw[nt][2 * h + 1]));
          }
          s[nt][0] = se[0] + so[2];
          s[nt][1] = se[1] + so[3];
          s[nt][2] = 0.f;
          s[nt][3] = 0.f;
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
        for (int nt = 0; nt < 4; ++nt)
          mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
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
          if constexpr (ONE) {  // (the only tile: o = 0 and l = 0, alpha would only multiply zeros)
            l_r[0] = ls;
          } else {
            l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= alpha;
              o[0][t][1] *= alpha;
            }
          }
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t b0[8], b1[8];
            load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
            const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
            const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
            for (int t = 0; t < 8; ++t)
              mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
          }
        }
        if constexpr (WS) {  // this warp is done with the stage
          __syncwarp();
          mbar_arrive(&S.empty[(tb + i) % STAGES]);
        }
      }
      pdl_launch_dependents();
    } else {
      // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
      // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with FP8 wgmma from a per-tile
      // V^T the consumers build. Softmax with a lazily updated per-row offset; row sums from a ones column.
      uint32_t qa8[2][4];  // e4m3 A fragments, k-steps of 32 dims
      if constexpr (!QDIR) {
        const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;  // f16 staging, row = j*8 + g
        const int r0 = 16 * wsub + g, r1 = r0 + 8;
        // producer mode: in place in S.kvq, row j*16 + hk*8 + g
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
        // the A tile for the SS QK^T wgmma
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
      float cr[2] = {0.f, 0.f};  // per-row offsets (log2 units), rows g and g+8
      const float ssc = sl2;     // raw score -> log2 units
      float lacc[4] = {0.f, 0.f, 0.f, 0.f};
      float rs[2] = {0.f, 0.f};  // row sums of P in FP32 (this thread's columns), rows g and g+8
      bool first = true;
      // the zero init stays before the loop (fenced)
      float* oz = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e)
        reg_fence(oz[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        reg_fence(lacc[e]);

      // V^T transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix
      // fragments
      const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;  // (warp: uniform)
      const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
      const int vr0 = (vw >= 4) ? 1 : 0;  // rows d + vr0 then d + 1 - vr0 (bank spread)
      // V^T row n = 16*dgrp + 2*vw + r has swizzle chunk vwq ^ (vw & 3) for every dgrp; the two
      // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
      const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
      const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
      const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
      // the V^T stores as two stmatrix.x4 per thread. For ldmatrix group u,
      // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4))
      // (thread (q, w) supplies row j = w)
      const int stj = lane & 7, stm = lane >> 3;
      const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
      constexpr bool STSM_ON = !FLAT;
      // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
      // hand their registers to anything the next tile writes before that
      uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
      // loop-carried per-tile addressing: wgmma descriptors as base + stage offset (the 14-bit address field takes it
      // without a carry: shared memory < 256 KB)
      // V^T barrier placement: LSYNCN per-request kernels (PV split in halves), LSYNC the producer-mode kernel
      constexpr bool LSYNCN = !WS && !FLAT;
      constexpr bool LSYNC = WS;
      int st_c = tb % STAGES;
      uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
      // descriptor low words broadcast from lane 0 (the high words are constants); +st*512 / +2 never carry out of
      // the low word
      const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
      const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
      const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
      const uint32_t vsrc0 = smem_u32(S.v);
      uint8_t* vtb_c = S.kvq + hk * 4608;
      const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
      uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
      const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
      const int i_new = seq > start ? (seq - start) / TILE : 0;  // first tile that can hold the block's new rows

      // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
      // position seq) -- are i in [r_lo, r_lo + r_span], found once; t0, the exact mask test and the new-row patch run
      // only on the other tiles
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
        const int i = jj;

        if constexpr (WS) {
          // tile i landed (+ new rows). The two warpgroups (one per KV head) only meet when both must: tile 0
          // (q staging) and tiles with new rows.
          bool patched;

          mbar_wait_full(&S.full[st_c], ph_c);
          patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) &&
                    ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);

          if (patched || i == 0) csync<WS, NT>();
          // (V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
          // buffer, so the tile needs no warpgroup barrier before its transpose)
        } else {
          cp_wait<STAGES - 2>();
          __syncthreads();  // tile i landed; previous tile's PV done (V^T buffer free)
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
          // the previous tile's PV (committed before this QK^T) is done: its P registers are free, o / lacc settled
          wgmma_wait<1>();
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          float* od0 = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e)
            reg_fence(od0[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            reg_fence(lacc[e]);
        }
        // this head's V^T for this tile (PV reads it asynchronously: double buffer)
        uint8_t* vtb = vtb_c;

        // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV wgmma also produces the row sums
        // (after the first barrier: the q staging shares this space)
        if (jj == 0) {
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
          ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);  // (off1 == off0 ^ 32)
          // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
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
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(s[e]);

#pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("" : "+r"(pa[e >> 2][e & 3]));

        if constexpr (WS) {  // K (wgmma) and V (transpose) of the stage are consumed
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
        // every tile tests the offset on the scores, before P is packed or any PV of the tile is issued: a hit
        // rescales the state and P is packed once, at the new offset
        float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
          mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
        }
        // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
        // partial max; only the (rare) offset move and the first tile reduce over the row's quad
        mlo *= ssc;  // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
        mhi *= ssc;
        float dlo, dhi;
        if (first) {
          mlo = quad_max(mlo);
          mhi = quad_max(mhi);

          // offset = row max - 8, as FA3's FP8 path (Max_offset 8): P in [0, 256]
          dlo = (mlo == -INFINITY) ? 0.f : mlo - 8.f;
          dhi = (mhi == -INFINITY) ? 0.f : mhi - 8.f;
          cr[0] = dlo;
          cr[1] = dhi;

          first = false;
        } else {
          dlo = cr[0];
          dhi = cr[1];
          if (__any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
            // a score grew past the row max (P > 256) -> move the offset to the new max - 8, rescale the state
            mlo = quad_max(mlo);
            mhi = quad_max(mhi);  // (warp-uniform branch: full-mask shuffles)

            const float nlo = fmaxf(mlo - 8.f, cr[0]), nhi = fmaxf(mhi - 8.f, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
            // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= alo;
              o[0][t][1] *= alo;
              o[0][t][2] *= ahi;
              o[0][t][3] *= ahi;
            }
            lacc[0] *= alo;
            lacc[1] *= alo;
            lacc[2] *= ahi;
            lacc[3] *= ahi;
            rs[0] *= alo;
            rs[1] *= ahi;
            cr[0] = nlo;
            cr[1] = nhi;
            dlo = nlo;
            dhi = nhi;
          }
        }

        // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
        constexpr bool PK2 = WS;  // warp-specialized builds: both halves packed, then one PV issue
        if constexpr (PK2) {
          float tl[2];          // this tile's row sums
          auto pack2 = [&]() {  // both halves of P from the scores (32 independent chains)
            tl[0] = tl[1] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              const float* sv = s + 16 * kk;
              pa[kk][0] =
                  p4(ex2(fmaf(sv[0], ssc, -dlo)),
                     ex2(fmaf(sv[1], ssc, -dlo)),
                     ex2(fmaf(sv[4], ssc, -dlo)),
                     ex2(fmaf(sv[5], ssc, -dlo)),
                     tl[0]);
              pa[kk][1] =
                  p4(ex2(fmaf(sv[2], ssc, -dhi)),
                     ex2(fmaf(sv[3], ssc, -dhi)),
                     ex2(fmaf(sv[6], ssc, -dhi)),
                     ex2(fmaf(sv[7], ssc, -dhi)),
                     tl[1]);
              pa[kk][2] =
                  p4(ex2(fmaf(sv[8], ssc, -dlo)),
                     ex2(fmaf(sv[9], ssc, -dlo)),
                     ex2(fmaf(sv[12], ssc, -dlo)),
                     ex2(fmaf(sv[13], ssc, -dlo)),
                     tl[0]);
              pa[kk][3] =
                  p4(ex2(fmaf(sv[10], ssc, -dhi)),
                     ex2(fmaf(sv[11], ssc, -dhi)),
                     ex2(fmaf(sv[14], ssc, -dhi)),
                     ex2(fmaf(sv[15], ssc, -dhi)),
                     tl[1]);
            }
          };
          pack2();
          rs[0] += tl[0];
          rs[1] += tl[1];
          float* odk = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e)
            reg_fence(odk[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          if constexpr (LSYNC) {  // every warp's V^T for this tile written (and visible to the async proxy)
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
          float th[2] = {0.f, 0.f};  // this half's row sums
          pa[kk][0] =
              p4(ex2(fmaf(sv[0], ssc, -dlo)),
                 ex2(fmaf(sv[1], ssc, -dlo)),
                 ex2(fmaf(sv[4], ssc, -dlo)),
                 ex2(fmaf(sv[5], ssc, -dlo)),
                 th[0]);
          pa[kk][1] =
              p4(ex2(fmaf(sv[2], ssc, -dhi)),
                 ex2(fmaf(sv[3], ssc, -dhi)),
                 ex2(fmaf(sv[6], ssc, -dhi)),
                 ex2(fmaf(sv[7], ssc, -dhi)),
                 th[1]);
          pa[kk][2] =
              p4(ex2(fmaf(sv[8], ssc, -dlo)),
                 ex2(fmaf(sv[9], ssc, -dlo)),
                 ex2(fmaf(sv[12], ssc, -dlo)),
                 ex2(fmaf(sv[13], ssc, -dlo)),
                 th[0]);
          pa[kk][3] =
              p4(ex2(fmaf(sv[10], ssc, -dhi)),
                 ex2(fmaf(sv[11], ssc, -dhi)),
                 ex2(fmaf(sv[14], ssc, -dhi)),
                 ex2(fmaf(sv[15], ssc, -dhi)),
                 th[1]);
          rs[0] += th[0];
          rs[1] += th[1];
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

        float* od = &o[0][0][0];

        // done before the next tile (no wgmma in flight across the loop edge)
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
#pragma unroll
        for (int e = 0; e < 4; ++e)
          reg_fence(lacc[e]);
      }

      m_r[0] = first ? -INFINITY : cr[0];
      m_r[1] = first ? -INFINITY : cr[1];
      l_r[0] = rs[0];  // this thread's columns; the epilogue quad-sums
      l_r[1] = rs[1];
    }

    // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
    bool do_red = true;
    if (L == 1) {
      // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
      cp_wait<0>();
      csync<WS, NT>();
      float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
      if (wsub == 1) {
        xs[0] = m_r[0];
        xs[1] = l_r[0];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xs[2 + 2 * t] = o[0][t][0];
          xs[3 + 2 * t] = o[0][t][1];
        }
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
    if (do_red) {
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
              red_v4(
                  acc + 16 * tig + 8 * c + t4,
                  o[mt][t4][2 * hf + c] * f,
                  o[mt][t4 + 1][2 * hf + c] * f,
                  o[mt][t4 + 2][2 * hf + c] * f,
                  o[mt][t4 + 3][2 * hf + c] * f);
        } else {
          // 16-byte atomics: lane pairs (tig, tig ^ 1) swap halves so
          // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) +
          // 0..3)
          const bool odd = tig & 1;
#pragma unroll
          for (int t = 0; t < 8; t += 2) {
            // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
            const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
            const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
            // even lane sends its t+1 pair, odd lane sends its t pair
            const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
            const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
            // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine)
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
    // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
    // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
    // others' for the last CTA's reads
    // the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
    csync<WS, NT>();
    if ((FLAT && (L == 8)) && M_COOP) {
      // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
    } else if (!FLAT && M_COOP) {
      // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
      // CTA finalizes its own slice of the rows
      const int split_idx = (int)blockIdx.x;
      int nact = fdiv_i(n_keys + chunk - 1, chunk);  // splits with keys
      int R = fdiv_i(L * 16 + nact - 1, nact);       // rows per CTA
      // keep both divisions above the barrier wait (volatile asm keeps program order)
      asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
        // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
        // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch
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
      }
      csync<WS, NT>();
      const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
      const int part = tid & 7;
      for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {  // warp-uniform trip count (shuffles below)
        const int rr = rbase + (tid >> 3);
        const bool act = rr < r_hi;
        const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
        const uint4 graw = act ? gate8<L>(p, b, j, pair, hh, part) : make_uint4(0, 0, 0, 0);
        float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lsum = 0.f;
        sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
        const uint4 ov = norm_gate8(y, lsum, vscale, graw);
        if (act) *out8<L>(p, b, j, pair, hh, part) = ov;
      }

    } else {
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
        // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
        if (p.nc == 1) {
          fin_nc1<L, NT>(p, b, pair, bp, vscale);
        } else {
          const int part = tid & 7;
          for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
            const int j = rr >> 4, hh = rr & 15;
            float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float lsum = 0.f;
            // gate row in flight with the copies
            const uint4 graw = gate8<L>(p, b, j, pair, hh, part);
            sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
            *out8<L>(p, b, j, pair, hh, part) = norm_gate8(y, lsum, vscale, graw);
          }
        }
        if (tid == 0) p.ws_cnt[bp] = 0;
      }
    }
    __syncthreads();  // shared memory is reused by the next segment
  }
}

// Flat grids: virtual key position v -> real (the last request b whose virtual start cum[b] + b * SEGK is <= v)
template <int SEGK, class SM>
__device__ __forceinline__ int flat_vmap(const SM& S, const int B, const int v) {
  int lo_b = 0, hi_b = B - 1;
  while (lo_b < hi_b) {
    const int mid = (lo_b + hi_b + 1) >> 1;
    if (S.cum[mid] + mid * SEGK <= v)
      lo_b = mid;
    else
      hi_b = mid - 1;
  }
  return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
}
// the segment list of real keys [cs, ce): the requests with cum[b + 1] > cs and cum[b] < ce
template <class SM>
__device__ __forceinline__ void flat_segments(SM& S, const int B, const int cs, const int ce) {
  int b = 0, n = 0;
  while (S.cum[b + 1] <= cs)
    ++b;
  for (; b < B && S.cum[b] < ce && n < MAXSEG; ++b) {
    S.seg[n][0] = b;
    S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
    S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
    ++n;
  }
  S.nseg = n;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();  // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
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
  }
  csync<WS, NT>();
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
    const uint4 graw = act ? gate8<L>(p, b, j, pair, hh, part) : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const uint4 ov = norm_gate8(y, lsum, vscale, graw);
    if (act) *out8<L>(p, b, j, pair, hh, part) = ov;
  }
}

// Fused decode / target-verify attention, one KV pair (blockIdx.z: 2 KV heads, 16 query heads) per CTA: QK RMSNorm
// and RoPE of the request's L new tokens, FP8 store of their K/V into the cache, split-KV attention over the paged
// FP8 cache plus the new rows, then out = RMSNorm(attn) * sigmoid(gate), in one launch.
// Grids and MODE: see launch() and the segment code below.
// Merge: each CTA red.adds its partial (o, l rescaled to 2^0) into workspace copy (CTA index % nc); the CTA whose
// arrival completes the request's key count (ws_cnt) finalizes. Cooperative grids (and flat q_len 8 with coop)
// instead finalize a row slice per CTA after a counter barrier.
// Finalizers re-zero what they read, so the next call finds the workspace (zeroed once by the caller) zeroed.
// Assumes head_dim 64, L = 1 or 8, FP8 E4M3 caches with per-tensor k/v scales, a power-of-two page size.
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    const int seq = __ldg(p.seq_lens + b);
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & -16;
    // plain split-KV: whole tiles per split; trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys)
    {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024)
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);

    if (start >= end) return;
    segment<L, FLAT, 0, MODE>(
        p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc, chunk);
    return;
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {  // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }

  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;  // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {  // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  // shares are cut in a virtual key space with SEGK keys inserted before each request after the first, then
  // mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 600 : 400;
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
    // more requests than warp 0's 32 lanes (one request per lane below): lane 0 partitions them serially
    if (fpart && p.B > 32) {
      __syncwarp();
      if (threadIdx.x == 0) {
        const int64_t Tg = (int64_t)S.cum[p.B] + (int64_t)(p.B - 1) * SEGK;
        const int csg = flat_vmap<SEGK>(S, p.B, (int)((int64_t)blockIdx.x * Tg / gridDim.x));
        const int ceg = flat_vmap<SEGK>(S, p.B, (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x));
        flat_segments(S, p.B, csg, ceg);
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {
      // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (int64_t)(p.B - 1) * SEGK;
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      {  // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGK;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);  // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGK, is);
        cef = min(cef - be * SEGK, ie);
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
      if (mi != 0u && csf < cef) {  // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0),
                  inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;  // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  int cs, ce;
  if constexpr (fpart) {  // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)c * T / G);
    ce = (int)((int64_t)(c + 1) * T / G);
  }

  if (!fpart) {  // virtual -> real key positions
    cs = flat_vmap<SEGK>(S, p.B, cs);
    ce = flat_vmap<SEGK>(S, p.B, ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {  // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        }
      }
    }
    return;
  }

  // segment list in shared memory
  if (threadIdx.x == 0 && !fpart) flat_segments(S, p.B, cs, ce);
  if (!fpart) __syncthreads();  // (warp 0 wrote the list before the barrier above)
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
        segment<L, FLAT, R>(
            p,
            S,
            b,
            pair,
            s0 == lo,
            s0,
            s1,
            seq,
            n_keys,
            c - fdiv_i(c, p.nc) * p.nc,
            0,
            0,
            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
    }
    // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles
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
  static int occ_c1 = 0;  // the coop ONE instance
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (slot 1 plain split-KV, slot 3 cooperative)
  // (q_len 1 has no cooperative builds: its launch plan never asks for one; slots 3 repeat the plain build)
  constexpr int C = L == 8 ? 2 : 0;
  static const KernFn kn[4] = {0, attn_kernel<L, false, 1>, 0, attn_kernel<L, false, 1 + C>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 5 + C>};
  if (!init) {
    for (KernFn k : {kn[1], kn[3], kn1[1], kn1[3]})
      C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n));
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n));
    C10_CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f));
    int dev;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (L == 1) q.coop = 0;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[q.coop ? 3 : 1];
  if (!p.flat) {
    // every split holds at most one tile: whole tiles per split and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) {
      occ_k = occ_c1;
      plain = kn1[1];
    }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  C10_CUDA_CHECK(cudaGetLastError());
}

void run(
    torch::Tensor qkv,
    torch::Tensor seq_lens,
    torch::Tensor cache_loc,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor page_table,
    torch::Tensor k_scale,
    torch::Tensor v_scale,
    torch::Tensor cos_sin,
    torch::Tensor out,
    torch::Tensor ws_acc,
    torch::Tensor ws_l,
    torch::Tensor ws_cnt,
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
  p.cos_sin = cos_sin.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B;
  p.Hq = (int)Hq;
  p.Hkv = (int)Hkv;
  p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P)
    ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window;
  p.rope = (int)rope;
  p.n_splits = (int)n_splits;
  p.flat = (int)flat;
  p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024)
                   ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits)
                   : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes)
    ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;  // larger caches: 64-bit offsets
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((tma >> 1) & 1);
  if (L == 1)
    launch<1>(p, grid, stream);
  else
    launch<8>(p, grid, stream);
}
