// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright vjeux
// Adapted from https://github.com/vjeux/okc-2026 (commit f35a41e, muse_prefill_layer.py). Modified for SGLang: reads
// muse_spark_sm90_moe's WGS weight layout, multi-block routing, direct gather, the pre-expert norm fold, unused
// variants removed.
// Muse Spark routed experts for prefill chunks on Hopper: grouped NVFP4 x BF16 expert GEMMs (32 local experts).
// Expert weights are read in muse_spark_sm90_moe's WGS layout (one copy serves decode and prefill): per expert,
// [256-row unit][16 stages of 256 K][4 warpgroup pieces of 64 rows] x (8 KB codes as 4 contiguous 2 KB 64-K slices
// in kperm K order + 1 KB scales).
// The gather writes x columns in the same kperm order, and GEMM1 writes inter in it, so every 64-K k-block of
// x / inter is contiguous; scale pairs are per stage and per thread (read from global, L1/L2 resident).
// out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16)
// sm_90: warp-specialized (1 producer warpgroup issuing cp.async.bulk, 2 consumer warpgroups
//        running wgmma m64nNk16 with the weights as the register A operand).
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
// Every lane arrives on a ring slot's empty barrier (count 32 per warp), so each lane's own reads of the slot are
// ordered before its own arrive without a warp barrier.
#define REL_LANES 32

namespace muse_sm90_moe_prefill {

constexpr int KS = 64;                    // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;                // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes
constexpr int WGS_PIECE = 9216;           // one 64-row x 256-K piece: 8 KB codes + 1 KB scales
constexpr int WGS_STAGE = 4 * WGS_PIECE;  // the 4 pieces of a 256-row unit's stage
constexpr int WGS_UNIT = 16 * WGS_STAGE;  // a 256-row unit (16 stages)
constexpr int WSL = 2048;                 // one piece's codes for one 64-K k-block
// first byte of the piece (unit, stage, q) holding warpgroup wg's rows of 128-row n-tile `ntile` of expert e
DEVI size_t wgs_piece(int e, int NT, int ntile, int wg, int stage) {
  return (size_t)e * (NT / 2) * WGS_UNIT + (size_t)(ntile >> 1) * WGS_UNIT + (size_t)stage * WGS_STAGE +
         (size_t)(2 * (ntile & 1) + wg) * WGS_PIECE;
}

DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// Norm weights stay BF16 exactly as given: the post-norm weight is stock's gain bf16(1 + w), read as is (g4).
// Pre-norm fold: F.rms_norm's own arithmetic, so it is spelled out in PTX
// without .ftz, as torch's kernel.
DEVI float fma_x(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
DEVI float add_x(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
DEVI float mul_x(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
DEVI float rsqrt_x(float a) {
  float d;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(d) : "f"(a));
  return d;
}
// 4 consecutive weights as given (the module's effective weight, 1 + w already rounded to bf16 by the module)
DEVI float4 g4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// L2 prefetch of weight stages ahead of their TMA loads.
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
DEVI void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
DEVI void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

DEVI void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// SwiGLU's x * sigmoid(x) as stock's silu_and_mul computes it (activation.cuh, built with --use_fast_math: __expf and
// __fdividef), the same as muse_spark_sm90_moe's epilogue
DEVI float silu_fast(float x) {
  return __fdividef(x, 1.f + __expf(-x));
}

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;            // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;            // SWIZZLE_128B
  return d;
}

// ACC<n>(h): the "+f" operands d[h0] .. d[h<n-1>] (h: the tens digit, empty for 0..9), so an accumulator
// list d[0 .. 10 k + r - 1] is ACC10(), ACC10(1), .., ACC10(k - 1), ACC<r>(k)
#define ACC2(h) "+f"(d[h##0]), "+f"(d[h##1])
#define ACC4(h) ACC2(h), "+f"(d[h##2]), "+f"(d[h##3])
#define ACC6(h) ACC4(h), "+f"(d[h##4]), "+f"(d[h##5])
#define ACC8(h) ACC6(h), "+f"(d[h##6]), "+f"(d[h##7])
#define ACC10(h) ACC8(h), "+f"(d[h##8]), "+f"(d[h##9])
// wgmma_rs<N>: wgmma m64nNk16 with A (bf16) in registers a[0..3] and B in shared memory (desc), adding to the
// accumulators d[0 .. N/2 - 1] unless scale_d is 0. Operands: the accumulators %0 .. %(N/2 - 1) (REGS, from the
// 16-operand groups WGR<k>), then a[0..3] (A), desc (%(N/2 + 4)) and scale_d (%(N/2 + 5)).
#define WGR0 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define WGR1 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define WGR2 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define WGR3 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define WGR4 "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define WGR5 "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define WGR6 "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define WGR7 "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
#define WGMMA_RS(N, REGS, A, DESC, SCALE_D, ...)                                                            \
  template <>                                                                                               \
  DEVI void wgmma_rs<N>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {              \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #SCALE_D ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N \
                 "k16.f32.bf16.bf16 {" REGS "}, {" A "}, %" #DESC ", p, 1, 1, 0;\n}\n"                      \
                 : __VA_ARGS__                                                                              \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));                    \
  }
// WGMMA_RS(N, accumulator operand numbers, A operand numbers, operand number of desc, of scale_d,
// accumulator operands)
WGMMA_RS(32, WGR0, "%16, %17, %18, %19", 20, 21, ACC10(), ACC6(1))
WGMMA_RS(64, WGR0 ", " WGR1, "%32, %33, %34, %35", 36, 37, ACC10(), ACC10(1), ACC10(2), ACC2(3))
WGMMA_RS(
    128,
    WGR0 ", " WGR1 ", " WGR2 ", " WGR3,
    "%64, %65, %66, %67",
    68,
    69,
    ACC10(),
    ACC10(1),
    ACC10(2),
    ACC10(3),
    ACC10(4),
    ACC10(5),
    ACC4(6))
WGMMA_RS(
    256,
    WGR0 ", " WGR1 ", " WGR2 ", " WGR3 ", " WGR4 ", " WGR5 ", " WGR6 ", " WGR7,
    "%128, %129, %130, %131",
    132,
    133,
    ACC10(),
    ACC10(1),
    ACC10(2),
    ACC10(3),
    ACC10(4),
    ACC10(5),
    ACC10(6),
    ACC10(7),
    ACC10(8),
    ACC10(9),
    ACC10(10),
    ACC10(11),
    ACC8(12))
WGMMA_RS(
    160,
    WGR0 ", " WGR1 ", " WGR2 ", " WGR3 ", " WGR4,
    "%80, %81, %82, %83",
    84,
    85,
    ACC10(),
    ACC10(1),
    ACC10(2),
    ACC10(3),
    ACC10(4),
    ACC10(5),
    ACC10(6),
    ACC10(7))
WGMMA_RS(
    192,
    WGR0 ", " WGR1 ", " WGR2 ", " WGR3 ", " WGR4 ", " WGR5,
    "%96, %97, %98, %99",
    100,
    101,
    ACC10(),
    ACC10(1),
    ACC10(2),
    ACC10(3),
    ACC10(4),
    ACC10(5),
    ACC10(6),
    ACC10(7),
    ACC10(8),
    ACC6(9))

DEVI uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

// Two E4M3 block scales (low byte: row g, high byte: row g+8) -> bf16x2 of scale * 2^119.
// (prepare checks that no block scale is zero or subnormal): for a normal E4M3 byte b the bf16 bits of
// value * 2^119 are exactly (b << 4) + 0x7780 (exponent rebias 120 + 119, mantissa bits moved up 4).

// The scale pair of one k16 step straight from the 32-bit word holding two steps' pairs: the byte permute selects
// bytes 0,1 (hi = 0) or 2,3 (hi = 1) itself.
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (scaled): a register half holds (sign << 15 | magnitude << 6), as bf16
// bits exactly e2m1 * 2^-126, times scale * 2^119. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

struct Args {
  const uint8_t* wrep;  // WGS layout: [E][NT/2 units][16 stages][4 pieces][9216]
  const uint8_t* xt;    // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;    // (expert, row0, n, 0)
  const int* ntiles;    // device scalar
  const float* gscale;  // [E]
  uint8_t* out;         // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int* counter;           // persistent kernel work queue (zeroed before launch)
  uint32_t mul16, mul64;  // 16 and 64, from the host
};
// the producer's L2 prefetch distance in 256-K stages
#define MOE_PF_STAGE 1

// ---- persistent kernel: items (tile, ntile) from an atomic counter, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;  // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
constexpr int NSLOT = 4;
constexpr int STG_BYTES = 45056;  // epilogue staging

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
// tile widths: 32, 64 (small), 128 (two k-blocks a stage), 160, 192, 256 (one k-block a
// stage; with FINE an expert's last tile is its remaining rows rounded up to a fine width, not to 128/256)
DEVI int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128));
}
// a stage (kps k-blocks of X and W) must fit its ring slot and kps must divide the 64 k-blocks
static_assert(
    MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(
    MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(
    MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");

// Copy-out queue in shared memory (fused sm_90 kernel): pubq = base + 256, 8 entries of 32 bytes {dst, done, kind,
// bytes or tokens}; base + 240 = jobs published (st.release by consumer thread 0; negative = -(count + 1) at exit),
// base + 244 = consumer thread 0's own count, base + 248 = jobs whose staging reads the publisher has finished.
DEVI void
enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  reinterpret_cast<volatile int*>(e)[6] = row0;  // GEMM2: the tile's first row and real row count
  reinterpret_cast<volatile int*>(e)[7] = nreal;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// pubq (fused sm_90 kernel): the consumers hand the GEMM1 n-tile's completion to the publisher warp (queue above).
// fused kernel: producer warp at thread 0, publisher warp at 32..63, consumers at 128..383
#define MOE_CB 128  // first consumer thread
#define MOE_PB 0    // first producer thread
#define MOE_FUSED_THREADS 384
template <int N, int CB = 128>
DEVI void consumer_item(
    const Args& p,
    uint8_t* ring,
    uint8_t* stg,
    uint32_t bars,
    int& slot,
    uint32_t& ph,
    int e,
    int row0,
    int ntile,
    bool GATED,
    int* done,
    volatile long long* pubq,
    int nreal) {
#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  const uint32_t m16 = N <= MOE_IMAD_MAXN ? p.mul16 : 16u + zz_;
  const uint32_t m64 = N <= MOE_IMAD_MAXN ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  // small token tiles: one commit group per k-stage (4 x k16), double-buffered A fragments
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX;
  // small token tiles: consecutive groups accumulate into two register sets (summed before the epilogue); up to
  // MOE_NACC4_MAXN tokens the k16 steps of a group alternate too (four sets in all)
#define MOE_NACC4_MAXN 32
  constexpr int NACC = GROUP4 ? (N <= MOE_NACC4_MAXN ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];             // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i)
    acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i)
    acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i)
    acc4[i] = 0.f;
  // two A-fragment buffers (k-block parity), one MMA group behind
  constexpr int AFB = 2;
  uint32_t afrag[GROUP4 ? 4 * AFB : 2][4];
  int prev = -1;
  const int woff = wg * KPS * WSL + (w * 32 + lane) * 16;
  // this thread's 8 scale bytes ([j][h] of blocks 4 t + j, rows g / g + 8) are the same for the 4 k-blocks of a stage
  const uint8_t* sg = p.wrep + wgs_piece(e, p.NT, ntile, wg, 0) + 8192 + (w * 32 + lane) * 8;
  // ldsc is called once per k-block in increasing kb order; at a stage's first k-block the pair loaded one stage
  // earlier becomes current and the next stage's pair is requested
  uint2 sc_cur = make_uint2(0u, 0u), sc_nxt = make_uint2(0u, 0u);
  sc_nxt = __ldg(reinterpret_cast<const uint2*>(sg));
  auto ldsc = [&](int kb) {
    if ((kb & 3) == 0) {
      sc_cur = sc_nxt;
      if ((kb >> 2) + 1 < KS / 4)
        sc_nxt = __ldg(reinterpret_cast<const uint2*>(sg + (size_t)((kb >> 2) + 1) * WGS_STAGE));
    }
    return sc_cur;
  };
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = ldsc(0);
  // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = ldsc(it * KPS);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WSL);
        nsc = ldsc(it * KPS + kk + 1);
      }

      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(
              NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                       : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
              afrag[(kk & 1) * 4 + j],
              desc + 2 * j,
              1);
        wg_commit();
        wg_wait<1>();
        // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
        if (kk == 0 && prev >= 0) {
          mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) {
            mbar_arrive(bars + 8 * NSLOT + 8 * prev);
          }
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) {
      slot = 0;
      ph ^= 1;
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }
  // ---- epilogue through the dedicated staging buffer ----
  const float cs = p.gscale[e] * 128.f;
  if (ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                   "r"(r[0]),
                   "r"(r[1]),
                   "r"(r[2]),
                   "r"(r[3])
                   : "memory");
    }
    {  // the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(1, 256);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
    }
  } else {
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
      {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
          }
          const int m = lane >> 3, rr = lane & 7;
          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                       "r"(r[0]),
                       "r"(r[1]),
                       "r"(r[2]),
                       "r"(r[3])
                       : "memory");
        }
      }
      constexpr int ntok = 8 * NJ;
      // the last half goes to the publisher warp; a first half is copied by the
      // consumers, since the second half needs the staging buffer right away
      if (half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0)
          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok, row0, nreal);
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}

struct FusedArgs {
  Args g1, g2;  // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;    // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
};

// ---- both expert GEMMs of every token tile in one persistent launch (grid = nctas, one CTA per SM, 384 threads) ----
// Work items: every GEMM1 item (tile, n-tile of 128 W13 rows: 64 per tile, gated output = 64 inter columns, tile
// layout), then every GEMM2 item (32 n-tiles of 128 W2 rows, row-major bf16 y); K = 4096 for both. Thread 0 (producer)
// takes items from g1.counter, hands each to the consumers through a 2-entry item ring (ibar mbarriers), and streams
// x / inter and the item's WGS weight pieces into the 4-slot ring with bulk copies; a GEMM2 item first waits
// (ld.acquire) until done[tile] reaches 64. Warp 1 is the publisher (copy-out and done counters, see below); warps 2-3
// idle. Threads 128..383 are 2 consumer warpgroups, one 64-row weight piece each (dequant + wgmma, epilogue via stg).
// Assumes: counter and done[] zeroed before launch; tiles / ntiles / xt written by moe_gather_kernel; FINE = 1 when
// the plan used fine widths (160, 192); smem = 1 KB header + NSLOT * SLOT + STG_BYTES (+ 1 KB alignment). y may share
// xt's buffer: a tile's GEMM2 items (the only writers of its rows) start after all its GEMM1 items (the only readers)
// are done, and both use 8192 bytes per row.
template <int FINE>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  // publisher queue: counts at base + 240..251, 8 entries at base + 256 (see enqueue_out)
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == MOE_PB) {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        if (second) {
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        // k-block kb of piece wg: wsrc[wg] + (kb >> 2) * WGS_STAGE + (kb & 3) * WSL (kps divides 4: a slot's k-blocks
        // are one contiguous run per piece)
        const uint8_t* wsrc0 = p.wrep + wgs_piece(e, p.NT, ntile, 0, 0);
        const uint8_t* wsrc1 = wsrc0 + WGS_PIECE;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        auto wofs = [&](int it) {
          const int kb = it * kps;
          return (size_t)(kb >> 2) * WGS_STAGE + (kb & 3) * WSL;
        };
        // one L2 prefetch per 256-K stage covering both pieces: stages
        // 0 .. MOE_PF_STAGE at the item start, stage s + MOE_PF_STAGE at stage s's first slot
        auto pfst = [&](int s) {
          if (s < KS / 4) prefetch_l2(wsrc0 + (size_t)s * WGS_STAGE, 2 * WGS_PIECE);
        };
        for (int j = 0; j <= MOE_PF_STAGE; ++j)
          pfst(j);
        for (int it = 0; it < KS / kps; ++it) {
          if (it > 0 && ((it * kps) & 3) == 0) pfst(((it * kps) >> 2) + MOE_PF_STAGE);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * xb + 2 * kps * WSL);
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          {
            bulk_g2s(dst + kps * xb, wsrc0 + wofs(it), kps * WSL, full);
            bulk_g2s(dst + kps * xb + kps * WSL, wsrc1 + wofs(it), kps * WSL, full);
          }
          if (++slot == NSLOT) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {
      // publisher warp: copies each staged epilogue tile out with bulk copies (the consumers go on with their next
      // item), frees the staging buffer once read, and for GEMM1 tiles waits for the writes, then a GPU-scope release
      // and the tile's done counter (read with acquire by other CTAs' producers)
      const int lane = threadIdx.x - (MOE_PB + 32);
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(d, 1);
            }
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      switch (ti.z) {
        case 32:
          consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          break;
        case 64:
          consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          break;
        case 128:
          consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          break;
        case 160:
          if constexpr (FINE != 0) {
            consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          }
          break;
        case 192:
          if constexpr (FINE != 0) {
            consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          }
          break;
        default:
          consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w);
          break;
      }
    }
  }
}

// ---- routing plan: per-expert tiles of 256 rows plus one remainder tile of 32/64/128/256 ----
// an expert's last (remainder) tile: 32 or 64 rows when it fits, else the rows rounded up to 32
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if (r <= 128) return 128;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}
// an expert's remainder rows as one or two tiles: without fine widths, 129..192 rows become 128 + 32/64
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
DEVI void plan_warp(
    const int* __restrict__ counts,
    int* __restrict__ offsets,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_per_expert,
    int fine,  // fine remainder tiles (the expert kernel must be the FINE instantiation)
    int e) {
  // Tile list order: biggest first (all 256-row tiles, then 128, 64, 32). Each expert's rows stay contiguous
  // (offsets) in tile-row order.
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> 8, r = c & 255;
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // size classes, widest first: 256, 224, 192, 160, 128, 96 ("big"), 64, 32 ("small")
  // cnt: [0] rows, [1 + k] tiles of class k (k = 0..7), [9] tiles
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k)
    tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) *ntiles = tot[9];
  // class bases in widest-first order; big ranks k (classes 0..5), small ranks j (classes 6, 7)
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      cbase[k] = (k == 6) ? 0 : acc;
      acc = (k == 5) ? 0 : acc + tot[1 + k];
    }
  }
  // the big tiles first, then the small ones
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6];
  auto pos_big = [&](int k) -> int { return k; };
  auto pos_small = [&](int j) -> int { return B + j; };
  // class 0 (256): this expert's full tiles and a 256-row remainder, at in-class ranks incl - cnt ..
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i)
    tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  // a split remainder's second tile (32 or 64 rows; the first one, 128 rows, was placed above)
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert 
// ---- normalize the pooler output and scatter each token's row into its local routes' tile slots ----
// Grid T + 32 * MOE_PADFILL_PARTS blocks of 256 threads. Block t < T: token t's row of p ([T, 4096] bf16, K = 4096),
// 16 columns per thread, RMS-normalized with the pre-norm fold (PNX below) or written as is, in
// kperm order to each local route's tile row of xt (128-byte rows, 16-byte chunks XOR-swizzled by row & 7, matching
// the GEMM's SWIZZLE_128B descriptor); rrow[t * 8 + k] = that row, or -1 for a non-local route. Blocks >= T zero the
// pad rows of the experts' remainder tiles, so xt needs no memset. Every block works out the 32 expert offsets itself
// (one warp scan over counts); block 0 also writes the whole plan (offsets, tile list, tile count, rows per expert) for
// the expert kernel. Assumes lid / pos / counts from moe_route_ids_mb_kernel (32 local experts, top-8) and the same
// fine bit the expert kernel is instantiated for.
// PNX (the pre-norm fold): gw is the pre-expert norm's effective weight and the row is normalized exactly as
// F.rms_norm(x, (4096,), gw, eps) computes it on CUDA (aten vectorized_layer_norm_kernel<bf16, float, rms_norm>,
// 32 x 4 threads): thread t sums x^2 over vectors t + 128 k (k = 0..7, 4 elements each, in order) with
// s = fma(v, v, s); shfl_down tree 16..1 per warp; warps (w0 + w2) + (w1 + w3); rstd = rsqrt(s / 4096 + eps);
// y = bf16(w * (rstd * x)). Bit-identical to the separate norm by construction (checked on the GPU).
template <bool PNX = false>
__global__ void __launch_bounds__(256, 1) moe_gather_kernel(
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ gw,
    const int* __restrict__ lid,
    const int* __restrict__ pos,
    const int* __restrict__ counts,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int T,
    int* __restrict__ offsets_out,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_out,
    int fine,
    float pn_eps) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  __shared__ int off_s[32];
  const int* offsets = off_s;
  {
    if (tid < 32) {
      const int c = counts[tid];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int rows = full * 256 + nr + nb;
      int v = rows;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a2 = __shfl_up_sync(0xffffffffu, v, o);
        if (tid >= o) v += a2;
      }
      off_s[tid] = v - rows;
      if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, fine, tid);
    }
  }
  if (tok >= T) {
    __syncthreads();
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, width) of each; tile layout: 64 stage blocks of width * 128 B
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // the thread loads the 16 kperm columns it stores (4 runs of 4 at 256 s + 64 c + 16 j + 4 l, s = tid >> 4,
  // l = (tid >> 2) & 3, j = tid & 3, c = 0..3); f[4 c + m] = run c, value m
  const int gcol0 = 256 * (tid >> 4) + 16 * (tid & 3) + 4 * ((tid >> 2) & 3);
  uint4 v0, v1;
  {
    const uint2* s2 = reinterpret_cast<const uint2*>(p + (size_t)tok * 4096 + gcol0);
    const uint2 a0 = s2[0], a1 = s2[16], a2 = s2[32], a3 = s2[48];  // runs 64 columns (16 uint2) apart
    v0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
    v1 = make_uint4(a2.x, a2.y, a3.x, a3.y);
  }
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  float f[16];
  const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
    f[2 * i] = a.x;
    f[2 * i + 1] = a.y;
    f[8 + 2 * i] = b.x;
    f[8 + 2 * i + 1] = b.y;
  }
  uint32_t outw[8];
  if constexpr (PNX) {
    // the row in column order (run c = 4 columns at gcol0 + 64 c), then torch's reduction
    __shared__ uint2 xrow[1024];
    const int cb = gcol0 >> 2, cs = 16;
    xrow[cb] = make_uint2(v0.x, v0.y);
    xrow[cb + cs] = make_uint2(v0.z, v0.w);
    xrow[cb + 2 * cs] = make_uint2(v1.x, v1.y);
    xrow[cb + 3 * cs] = make_uint2(v1.z, v1.w);
    __syncthreads();
    if (tid < 128) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint2 q = xrow[tid + 128 * k];
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
        s = fma_x(a.x, a.x, s);
        s = fma_x(a.y, a.y, s);
        s = fma_x(b.x, b.x, s);
        s = fma_x(b.y, b.y, s);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s = add_x(s, __shfl_down_sync(0xffffffffu, s, o));
      if ((tid & 31) == 0) red[tid >> 5] = s;
    }
    __syncthreads();
    const float tot = add_x(add_x(red[0], red[2]), add_x(red[1], red[3]));
    const float rr = rsqrt_x(add_x(mul_x(tot, 1.f / 4096.f), pn_eps));  // s / 4096 is exact as a product by 2^-12
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 gg = g4(gw + gcol0 + 64 * i);
      __nv_bfloat162 a = __floats2bfloat162_rn(mul_x(gg.x, mul_x(rr, f[4 * i])), mul_x(gg.y, mul_x(rr, f[4 * i + 1])));
      __nv_bfloat162 b =
          __floats2bfloat162_rn(mul_x(gg.z, mul_x(rr, f[4 * i + 2])), mul_x(gg.w, mul_x(rr, f[4 * i + 3])));
      outw[2 * i] = bf162_u32(a);
      outw[2 * i + 1] = bf162_u32(b);
    }
  } else {            // already normalized by the caller: the row as is
    __syncthreads();  // publishes mrow / mn / mlr
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      outw[2 * i] = bf162_u32(__floats2bfloat162_rn(f[4 * i], f[4 * i + 1]));
      outw[2 * i + 1] = bf162_u32(__floats2bfloat162_rn(f[4 * i + 2], f[4 * i + 3]));
    }
  }
  // kperm order (muse_spark_sm90_moe's WGS K permutation): chunk ih, word c = run c's word ih
  {
    uint32_t tw[8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      tw[c] = outw[2 * c];
      tw[4 + c] = outw[2 * c + 1];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      outw[i] = tw[i];
  }
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // (written before the reduction's __syncthreads)
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

// ---- combine: out[t] = sum over t's local routes of norm(y[row] * pw) * w, one block of 256 threads per token ----
// Grid T blocks (out.size(0)) of 256 threads, 16 of the 4096 columns per thread. The post-expert norm, as the Triton
// _combine_kernel: each local route's row is scaled by 1 + pw, RMS-normalized on its own (eps 1e-8), weighted by its
// routing weight topw and summed in fp32; a token with no local route gets zeros. The token's local routes (lid >= 0)
// are compacted first and processed COMB_GROUP at a time, with one block reduction of their
// sums of squares per group. Assumes y row-major bf16 [rows, 4096] and rrow / lid / topw [T, 8] (rrow from
// moe_gather_kernel).
__global__ void __launch_bounds__(256) moe_combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const int* __restrict__ lid,
    const float* __restrict__ topw,
    const __nv_bfloat16* __restrict__ pw,
    __nv_bfloat16* __restrict__ out) {
  pdl_enter();
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[4][8];
  int rows[8];
  float wts[8];
  int nl = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int l = lid[tok * 8 + k];
    if (l >= 0) {
      rows[nl] = rrow[tok * 8 + k];
      wts[nl] = topw[tok * 8 + k];
      ++nl;
    }
  }
  float g[16];
  {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 q = g4(pw + tid * 16 + 4 * i);
      g[4 * i] = q.x;
      g[4 * i + 1] = q.y;
      g[4 * i + 2] = q.z;
      g[4 * i + 3] = q.w;
    }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] = 0.f;
#define COMB_GROUP 2
  for (int k0 = 0; k0 < nl; k0 += COMB_GROUP) {
    float x[COMB_GROUP][16];
    float ss[COMB_GROUP];
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
      ss[u] = 0.f;
      if (k0 + u < nl) {
        const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k0 + u] * 4096 + tid * 16);
        const uint4 v0 = src[0], v1 = src[1];
        const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
          x[u][2 * i] = f.x * g[2 * i];
          x[u][2 * i + 1] = f.y * g[2 * i + 1];
          x[u][8 + 2 * i] = q.x * g[8 + 2 * i];
          x[u][8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
          ss[u] += x[u][i] * x[u][i];
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i)
          x[u][i] = 0.f;
      }
    }
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
    }
    if (k0) __syncthreads();  // the previous group's red[] has been read
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < COMB_GROUP; ++u)
        red[u][warp] = ss[u];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
      if (k0 + u < nl) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w)
          tot += red[u][w];
        const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wts[k0 + u];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          acc[i] += x[u][i] * sc;
      }
    }
  }
  uint4 o0, o1;
  __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 16);
  dst[0] = o0;
  dst[1] = o1;
}

// ---- routing for the serving path: global top-8 ids -> local id (or -1), row position inside its expert, and the
// per-expert counts; positions follow the route order (deterministic: a row's tile, and so its sums, do not depend on
// timing).
// Grid ceil(E / 1024) blocks of 1024 threads; block b owns routes [1024 b, 1024 b + 1024) of the flat ids ([T * 8],
// int32 or int64), one per thread. Local id = lmap[id] (-1 for another rank's expert or a padding id -1). The
// block counts the routes before its range itself: an exclusive per-expert prefix in route order, plus
// __match_any_sync ranks within each warp. Writes lid / pos for every route (pos 0 when not local); the last block
// writes cnt[32], so cnt needs no zeroing.
template <typename IT>
__global__ void __launch_bounds__(1024) moe_route_ids_mb_kernel(
    const IT* __restrict__ ids,
    const int* __restrict__ lmap,
    int nmap,
    int* __restrict__ lid,
    int* __restrict__ pos,
    int* __restrict__ cnt,
    int E) {
  pdl_enter();
  __shared__ int hist[32][33], wcnt[32][33];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const auto ls = [&](long long id) { return id >= 0 && id < nmap ? __ldg(lmap + id) : -1; };
  const int c0 = blockIdx.x * 1024;
  hist[warp][lane] = 0;
  __syncwarp();
  constexpr int U = 16;  // loads in flight per thread
  for (int b = tid; b < c0; b += U * 1024) {
    int ev[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = b + u * 1024;
      ev[u] = i < c0 ? ls(ids[i]) : -1;
    }
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (ev[u] >= 0) atomicAdd(&hist[warp][ev[u]], 1);
  }
  const int i = c0 + tid;
  int e = -1;
  if (i < E) e = ls(ids[i]);
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  const int before = __popc(peers & ((1u << lane) - 1u));
  wcnt[warp][lane] = 0;
  __syncwarp();
  if (e >= 0 && lane == __ffs(peers) - 1) wcnt[warp][e] = __popc(peers);
  __syncthreads();
  if (warp == 0) {  // lane = expert: routes before the block, then an exclusive scan over this block's warps
    int run = 0;
    for (int w = 0; w < 32; ++w)
      run += hist[w][lane];
    for (int w = 0; w < 32; ++w) {
      const int c = wcnt[w][lane];
      wcnt[w][lane] = run;
      run += c;
    }
    if (blockIdx.x == gridDim.x - 1) cnt[lane] = run;
  }
  __syncthreads();
  if (i < E) {
    lid[i] = e;
    pos[i] = e >= 0 ? wcnt[warp][e] + before : 0;
  }
}

}  // namespace muse_sm90_moe_prefill

namespace muse_sm90_moe_prefill {
template <typename... KArgs, typename... Args>
static inline void moe_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g;
  cfg.blockDim = b;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...));
}
static Args make_args(
    const void* wrep,
    const void* xt,
    const int* tiles,
    const int* ntiles,
    const float* gscale,
    void* out,
    int NT,
    int* counter) {
  Args a;
  a.wrep = (const uint8_t*)wrep;
  a.xt = (const uint8_t*)xt;
  a.tiles = (const int4*)tiles;
  a.ntiles = ntiles;
  a.gscale = gscale;
  a.out = (uint8_t*)out;
  a.NT = NT;
  a.counter = counter;
  a.mul16 = 16u;
  a.mul64 = 64u;
  return a;
}
}  // namespace muse_sm90_moe_prefill
using namespace muse_sm90_moe_prefill;

static cudaStream_t cur() {
  return c10::cuda::getCurrentCUDAStream();
}

void moe_prefill_route(torch::Tensor ids, torch::Tensor lmap, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt) {
  const int E = (int)ids.numel();
  TORCH_CHECK(
      lmap.scalar_type() == torch::kInt32 && lmap.dim() == 1 && lmap.is_contiguous() && lmap.device() == ids.device(),
      "lmap: contiguous int32 vector on ids' device");
  {
    const dim3 g((unsigned)((E + 1023) / 1024));
    if (ids.scalar_type() == torch::kInt64)
      moe_launch(
          moe_route_ids_mb_kernel<long long>,
          g,
          dim3(1024),
          0,
          cur(),
          (const long long*)ids.data_ptr(),
          lmap.data_ptr<int>(),
          (int)lmap.numel(),
          lid.data_ptr<int>(),
          pos.data_ptr<int>(),
          cnt.data_ptr<int>(),
          E);
    else
      moe_launch(
          moe_route_ids_mb_kernel<int>,
          g,
          dim3(1024),
          0,
          cur(),
          (const int*)ids.data_ptr(),
          lmap.data_ptr<int>(),
          (int)lmap.numel(),
          lid.data_ptr<int>(),
          pos.data_ptr<int>(),
          cnt.data_ptr<int>(),
          E);
  }
}
void moe_prefill_gather_plan(
    torch::Tensor p,
    torch::Tensor gw,
    torch::Tensor lid,
    torch::Tensor pos,
    torch::Tensor counts,
    torch::Tensor xt,
    torch::Tensor rrow,
    torch::Tensor offsets,
    torch::Tensor tiles,
    torch::Tensor ntiles,
    torch::Tensor rows,
    int64_t fine,
    double pn_eps) {
  // pn_eps > 0: the pre-norm fold (gw = the norm's effective weight, F.rms_norm's arithmetic); else no norm
  const int T = (int)p.size(0);
  TORCH_CHECK(pn_eps > 0 ? gw.numel() == 4096 : gw.numel() == 0, "the pre-norm fold needs the norm's [4096] weight");
  auto* kern = pn_eps > 0 ? &moe_gather_kernel<true> : &moe_gather_kernel<false>;
  moe_launch(
      kern,
      dim3(T + 32 * MOE_PADFILL_PARTS),
      dim3(256),
      0,
      cur(),
      (const __nv_bfloat16*)p.data_ptr(),
      gw.numel() ? (const __nv_bfloat16*)gw.data_ptr() : nullptr,
      lid.data_ptr<int>(),
      pos.data_ptr<int>(),
      counts.data_ptr<int>(),
      (uint8_t*)xt.data_ptr(),
      rrow.data_ptr<int>(),
      T,
      offsets.data_ptr<int>(),
      (int4*)tiles.data_ptr<int>(),
      ntiles.data_ptr<int>(),
      rows.data_ptr<int>(),
      (int)fine,
      (float)pn_eps);
}

void moe_prefill_fused(
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor xt,
    torch::Tensor inter,
    torch::Tensor y,
    torch::Tensor tiles,
    torch::Tensor ntiles,
    torch::Tensor gs13,
    torch::Tensor gs2,
    int64_t nctas,
    int64_t smem,
    torch::Tensor counter,
    torch::Tensor done,
    int64_t flags) {
  FusedArgs fa = {};
  fa.g1 = make_args(
      w13.data_ptr(),
      xt.data_ptr(),
      tiles.data_ptr<int>(),
      ntiles.data_ptr<int>(),
      gs13.data_ptr<float>(),
      inter.data_ptr(),
      64,
      counter.data_ptr<int>());
  fa.g2 = make_args(
      w2.data_ptr(),
      inter.data_ptr(),
      tiles.data_ptr<int>(),
      ntiles.data_ptr<int>(),
      gs2.data_ptr<float>(),
      y.data_ptr(),
      32,
      counter.data_ptr<int>());
  fa.done = done.data_ptr<int>();
  if ((flags >> 8) & 1)
    moe_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, cur(), fa);
  else
    moe_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, cur(), fa);
}
void moe_prefill_combine(
    torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out) {
  moe_launch(
      moe_combine_kernel,
      dim3((unsigned)out.size(0)),
      dim3(256),
      0,
      cur(),
      (const __nv_bfloat16*)y.data_ptr(),
      rrow.data_ptr<int>(),
      lid.data_ptr<int>(),
      topw.data_ptr<float>(),
      (const __nv_bfloat16*)pw.data_ptr(),
      (__nv_bfloat16*)out.data_ptr());
}
void moe_prefill_init(int64_t smem) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
}
