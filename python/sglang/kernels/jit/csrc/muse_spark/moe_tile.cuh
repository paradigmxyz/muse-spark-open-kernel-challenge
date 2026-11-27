/**
 * \brief Routed experts of Muse Spark for prefill-size batches: a tile-based persistent wgmma grouped MoE that reads
 * the WGS weight pack (kernels/ops/moe/muse_spark_moe_wgs.py), so the experts stay resident once.
 *
 *   out[t] = sum over this rank's routes s of  w[t, s] * postnorm(W2_e @ (silu(a) * b)),  [a | b] = W13_e @ x[t]
 *   postnorm(y) = y * (1 + g) / rms(y * (1 + g), eps 1e-8)   (Muse's weight-first post-expert RMSNorm)
 *
 * Graph-capturable, no host synchronisation; up to 16K tokens per call, in four kernels:
 *   1. tmoe_route_count / tmoe_route_place: cut the tokens into the fewest chunks whose padded rows fit the scratch;
 *      a route's row is its expert's first row + its rank among the expert's routes; rows pad into 256-row tiles.
 *   For each of a fixed number of chunk slots (the host never reads the chunk count; an empty slot exits at once):
 *   2. tmoe_gather: each token's x row (pre-expert RMSNorm applied when Params::prenorm is set) into its routes' rows.
 *   3. tmoe_experts: persistent; items (token tile, 128-row n-tile) of GEMM1 then GEMM2 from one atomic counter. A
 *      GEMM2 item waits for its tile's GEMM1 items, each held by a running CTA that never waits (no deadlock).
 *   4. tmoe_combine: per token, the post-expert RMSNorm of each local route's row and the weighted sum.
 *
 * Layouts: weights are decoded exactly as the WGS kernel does, in the pack's KPERM3 K order; activations are the
 * SWIZZLE_128B K-major wgmma B operand, GEMM1's epilogue writing GEMM2's operand slice directly.
 *
 * Determinism: no output element is a sum split across items or CTAs (each item owns its rows x columns over the full
 * K in one fixed k16 order), chunking and placement are input-determined, and the combine sums a token's routes in
 * slot order: the same inputs give bitwise-identical outputs on every run and in every process.
 *
 * Precision: weights are the checkpoint's values (e2m1 x e4m3 block scale, exact in bf16, as Marlin feeds its MMAs);
 * BF16 activations, FP32 accumulation, the global scale in FP32 after each GEMM, BF16 intermediate (as stock Marlin's),
 * FP32 expert output, norm and weighted sum (as the WGS kernel). SiLU is silu_fast (one MUFU tanh; error bound there).
 *
 * Provenance: the persistent item queue, the GEMM1 -> GEMM2 done-counter hand-off, the biggest-first tile plan, the
 * RS-wgmma wrappers and the producer / consumer ring structure are adapted from vjeux's muse_prefill_layer kernel
 * (https://github.com/vjeux/okc-2026, commit f35a41e, Apache-2.0, Copyright the vjeux/okc-2026 authors; file
 * muse_prefill_layer.py, moe_fused_persistent / consumer_item / plan_warp). Changes by team c0dn (Apache-2.0): the
 * weights are read from the WGS pack (two warpgroup pieces per 128-row item, WGS decode and KPERM3 K order) instead
 * of vjeux's own repack, the activation layout is per 64-K slice (SWIZZLE_128B), GEMM1's epilogue writes GEMM2's
 * operand slice through a staging buffer (vjeux's stmatrix.trans staging, silu_fast and publisher warp; here one
 * publisher thread handed jobs through two mbarriers, GEMM1 only), the remainder widths have no 32-row tile, GEMM2
 * writes FP32 y directly, and the routing, gather and combine are separate small kernels for a serving MoE layer.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

#ifndef OKC_TILE_MMAX
#define OKC_TILE_MMAX 16384
#endif
#ifndef OKC_TILE_BF16
#define OKC_TILE_BF16 0
#endif
#if OKC_TILE_BF16
#include <cuda.h>
#include <cudaTypedefs.h>
#define OKC_GC __grid_constant__
#else
#define OKC_GC
#endif
#ifndef OKC_TILE_PART
#define OKC_TILE_PART 4096
#endif

namespace okc_tile {

constexpr int HD = 4096, ID = 4096, TOPK = 8, NLOC = 32;
constexpr int MMAX = OKC_TILE_MMAX, PART = OKC_TILE_PART, MAXPARTS = 4;
static_assert(MMAX <= MAXPARTS * PART);
constexpr int WMASK = 0x49;
constexpr bool wide_on(int w) { return (WMASK >> ((w - 64) / 32)) & 1; }
constexpr bool SPLIT192 = wide_on(64) && wide_on(128) && !wide_on(160) && !wide_on(192);
__host__ __device__ constexpr void rem_tiles(int r, int& na, int& nb) {
  nb = 0;
  if (r == 0) { na = 0; return; }
  if (SPLIT192 && r > 128 && r <= 192) { na = 128; nb = 64; return; }
  na = 256;
  for (int w = 224; w >= 64; w -= 32)
    if (wide_on(w) && r <= w) na = w;
}
__host__ __device__ constexpr int max_pad() {
  int m = 0;
  for (int r = 1; r < 256; ++r) {
    int na = 0, nb = 0;
    rem_tiles(r, na, nb);
    m = na + nb - r > m ? na + nb - r : m;
  }
  return m;
}
constexpr int MAX_PAD = max_pad();
constexpr int PAD_ROWS = 95;
static_assert(MAX_PAD <= PAD_ROWS);
constexpr int MAXROWS = PART * TOPK + NLOC * PAD_ROWS;
constexpr int MAXTILES = MAXROWS / 64;
constexpr int NT1 = 2 * ID / 128, NT2 = HD / 128;
constexpr bool BF16W = OKC_TILE_BF16;
constexpr int PIECE = 9216;
constexpr int STAGES = BF16W ? 32 : 16;
constexpr int XPS = BF16W ? 2 : 4;
constexpr int WSTAGE = BF16W ? 16384 : 2 * PIECE;
constexpr int UNIT_STAGE = 4 * PIECE;
constexpr size_t PER13 = size_t(2) * ID * HD * 9 / 16, PER2 = size_t(HD) * ID * 9 / 16;
constexpr int NWS = BF16W ? 4 : 3, NXS = 4, XSLOT = 256 * 128;
constexpr int THREADS = 384;
constexpr int STG_BYTES = 256 * 128;
constexpr float TWO62 = BF16W ? 1.f : 4.611686018427388e18f;
constexpr float POST_EPS = 1e-8f;

constexpr int I_K = 0, I_P = 1, I_AREA0 = 8;
constexpr int A_CTR = 0, A_NTILES = 1, A_INFO = 72, A_TILES = 200, A_DONE = A_TILES + 4 * MAXTILES;
constexpr int AREA = ((A_DONE + MAXTILES) + 7) / 8 * 8;
constexpr int I_ROWS = I_AREA0 + MAXPARTS * AREA;
constexpr int RB_TOKENS = 256;
constexpr int MAXRB = MAXPARTS * ((PART + RB_TOKENS - 1) / RB_TOKENS);
constexpr int64_t I_RT = (I_ROWS + MMAX * TOPK + 1) / 2 * 2;
constexpr int64_t INT_WORDS = I_RT + 1 + int64_t(MAXRB) * NLOC;
constexpr int64_t BF16_WORDS = 3 * int64_t(MAXROWS) * HD;

struct Params {
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
  __nv_bfloat16* out;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* normw;
  int* ib;
  uint8_t* xy;
  uint8_t* inter;
  int M, lo;
  int slot;
  const __nv_bfloat16* prenorm;
  float prenorm_eps;
#if OKC_TILE_BF16
  CUtensorMap tm[2];
#endif
};

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra WAIT_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI int opaque_i32(int v) {
  int r;
  asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
  return r;
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

DEVI float silu_fast(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * x * (1.f + t);
}
constexpr float SILU_TAIL = -8.f;
DEVI float silu_tail(float x) { return x * __expf(x); }

DEVI void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}
DEVI uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEVI uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

// RS wgmma m64nNk16 (A from registers, B from shared memory), fp32 accumulate; adapted from vjeux (see header)
template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc);
#define OKC_W4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define OKC_W16(i) OKC_W4(i), OKC_W4(i + 4), OKC_W4(i + 8), OKC_W4(i + 12)
template <>
DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
      "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
      : OKC_W16(0), OKC_W16(16)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
      "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, "
      "%42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, "
      "%62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, "
      "{%80, %81, %82, %83}, %84, 1, 1, 1, 0;\n"
      : OKC_W16(0), OKC_W16(16), OKC_W16(32), OKC_W16(48), OKC_W16(64)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
      "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, "
      "%42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, "
      "%62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, "
      "%82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, "
      "%102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, "
      "%119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, 1, 1, 1, 0;\n"
      : OKC_W16(0), OKC_W16(16), OKC_W16(32), OKC_W16(48), OKC_W16(64), OKC_W16(80), OKC_W16(96), OKC_W16(112)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
#undef OKC_W16
#undef OKC_W4

DEVI int kperm(int p) {
  if (BF16W) return p;
  const int s = p >> 4, c = p & 15;
  const int lg = s >> 2, j = s & 3, t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1);
  return 16 * (4 * t + j) + 4 * lg + i;
}
DEVI int slice_off(int r, int q) { return r * 128 + ((((q >> 3) ^ (r & 7))) << 4) + (q & 7) * 2; }
constexpr int NCLS = 7;
DEVI int cls_width(int k) { return 256 - 32 * k; }

DEVI void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
DEVI void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

DEVI int padded_rows(int c) {
  int na, nb;
  rem_tiles(c & 255, na, nb);
  return (c >> 8) * 256 + na + nb;
}

constexpr int RT_THREADS = RB_TOKENS;
constexpr int PK = NLOC / 2;

struct RouteGeom {
  int P, Q, bpp;
};
DEVI RouteGeom route_geom(int M) {
  RouteGeom g;
  g.P = M <= PART ? 1 : M <= 2 * PART ? 2 : 4;
  g.Q = (M + g.P - 1) / g.P;
  g.bpp = (g.Q + RB_TOKENS - 1) / RB_TOKENS;
  return g;
}
DEVI int block_token(const Params& p, const RouteGeom& g, int b) {
  const int q = b / g.bpp, off = (b - q * g.bpp) * RB_TOKENS + threadIdx.x, tok = q * g.Q + off;
  return (off < g.Q && tok < p.M) ? tok : -1;
}

DEVI void token_counts(const Params& p, int tok, uint32_t (&c)[PK], int (&loc)[TOPK]) {
#pragma unroll
  for (int w = 0; w < PK; ++w) c[w] = 0;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    int e = -1;
    if (tok >= 0) {
      e = __ldg(p.topk_ids + tok * TOPK + s) - p.lo;
      if (e < 0 || e >= NLOC) e = -1;
    }
    loc[s] = e;
    const uint32_t inc = 1u << (16 * (e & 1)), hw = static_cast<uint32_t>(e) >> 1;
#pragma unroll
    for (int w = 0; w < PK; ++w) c[w] += hw == static_cast<uint32_t>(w) ? inc : 0u;
  }
}

DEVI void block_scan(const uint32_t (&c)[PK], uint32_t (&excl)[PK], uint32_t* tot_out) {
  __shared__ uint32_t wsum[RT_THREADS / 32][PK];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int w = 0; w < PK; ++w) {
    uint32_t v = c[w];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t u = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += u;
    }
    excl[w] = v - c[w];
    if (lane == 31) wsum[warp][w] = v;
  }
  __syncthreads();
  if (threadIdx.x < PK) {
    uint32_t acc = 0;
#pragma unroll
    for (int k = 0; k < RT_THREADS / 32; ++k) {
      const uint32_t v = wsum[k][threadIdx.x];
      wsum[k][threadIdx.x] = acc;
      acc += v;
    }
    if (tot_out) tot_out[threadIdx.x] = acc;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < PK; ++w) excl[w] += wsum[warp][w];
}

DEVI void plan(const Params& p, const RouteGeom& g, int nblocks) {
  __shared__ int pc[MAXPARTS][NLOC];
  __shared__ int before[MAXPARTS][NLOC];
  __shared__ int base[MAXPARTS][NLOC];
  __shared__ int sk;
  int* cnt = p.ib + I_RT + 1;
  const int tid = threadIdx.x, P = g.P;
  if (tid < NLOC) {
    int acc = 0;
#pragma unroll
    for (int q = 0; q < MAXPARTS; ++q) pc[q][tid] = 0;
    for (int b = 0; b < nblocks; ++b) {
      const int v = __ldcg(cnt + b * NLOC + tid);
      cnt[b * NLOC + tid] = acc;
      pc[b / g.bpp][tid] += v;
      acc += v;
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int e = tid;
    int k = P;
    for (int kk = 1; kk < P; kk <<= 1) {
      bool fits = true;
      for (int c = 0; c < kk && fits; ++c) {
        int ce = 0;
        for (int q = c * (P / kk); q < (c + 1) * (P / kk); ++q) ce += pc[q][e];
        const int tot = __reduce_add_sync(0xffffffffu, padded_rows(ce));
        fits = tot <= MAXROWS;
      }
      if (fits) { k = kk; break; }
    }
    if (e == 0) {
      sk = k;
      p.ib[I_K] = k;
      p.ib[I_P] = P;
      p.ib[I_RT] = 0;
    }
    int bef = 0;
    for (int c = 0; c < MAXPARTS; ++c) {
      int* area = p.ib + I_AREA0 + c * AREA;
      int ce = 0;
      if (c < k)
        for (int q = c * (P / k); q < (c + 1) * (P / k); ++q) ce += pc[q][e];
      before[c][e] = bef;
      bef += ce;
      const int full = ce >> 8;
      int na, nb;
      rem_tiles(ce & 255, na, nb);
      const int nrows = full * 256 + na + nb;
      int cls[1 + NCLS], incl[1 + NCLS], tot[1 + NCLS];
      cls[0] = nrows;
#pragma unroll
      for (int j = 0; j < NCLS; ++j) cls[1 + j] = (cls_width(j) == na) + (cls_width(j) == nb) + (j == 0 ? full : 0);
#pragma unroll
      for (int kk = 0; kk < 1 + NCLS; ++kk) {
        int v = cls[kk];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int u = __shfl_up_sync(0xffffffffu, v, o);
          if (e >= o) v += u;
        }
        incl[kk] = v;
        tot[kk] = __shfl_sync(0xffffffffu, v, 31);
      }
      const int r0 = incl[0] - nrows;
      base[c][e] = r0;
      reinterpret_cast<int4*>(area + A_INFO)[e] = make_int4(r0, full, na, nb);
      int4* tiles = reinterpret_cast<int4*>(area + A_TILES);
      int nt = 0;
#pragma unroll
      for (int j = 0; j < NCLS; ++j) {
        const int w = cls_width(j);
        int pos = nt + incl[1 + j] - cls[1 + j];
        if (j == 0)
          for (int i = 0; i < full; ++i) tiles[pos++] = make_int4(e, r0 + 256 * i, 256, 0);
        if (na == w) tiles[pos++] = make_int4(e, r0 + 256 * full, w, 0);
        if (nb == w) tiles[pos++] = make_int4(e, r0 + 256 * full + na, w, 0);
        nt += tot[1 + j];
      }
      for (int i = e; i < nt; i += 32) area[A_DONE + i] = 0;
      if (e == 0) {
        area[A_NTILES] = nt;
        area[A_CTR] = 0;
      }
    }
  }
  __syncthreads();
  const int ppc = P / sk;
  for (int i = tid; i < nblocks * NLOC; i += RT_THREADS) {
    const int b = i / NLOC, e = i % NLOC, c = (b / g.bpp) / ppc;
    cnt[i] = base[c][e] + cnt[i] - before[c][e];
  }
}

__global__ void __launch_bounds__(RT_THREADS) tmoe_route_count(Params p) {
  __shared__ uint32_t tot[PK];
  __shared__ int last;
  pdl_wait();
  const RouteGeom g = route_geom(p.M);
  uint32_t c[PK], excl[PK];
  int loc[TOPK];
  token_counts(p, block_token(p, g, blockIdx.x), c, loc);
  block_scan(c, excl, tot);
  if (threadIdx.x < NLOC)
    p.ib[I_RT + 1 + blockIdx.x * NLOC + threadIdx.x] = (tot[threadIdx.x >> 1] >> (16 * (threadIdx.x & 1))) & 0xFFFF;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(p.ib + I_RT, 1) == static_cast<int>(gridDim.x) - 1;
  __syncthreads();
  if (last) {
    __threadfence();
    plan(p, g, gridDim.x);
  }
  pdl_trigger();
}

__global__ void __launch_bounds__(RT_THREADS) tmoe_route_place(Params p) {
  __shared__ int base[NLOC];
  __shared__ uint32_t ex[PK][RT_THREADS];
  pdl_wait();
  const RouteGeom g = route_geom(p.M);
  const int tok = block_token(p, g, blockIdx.x);
  if (threadIdx.x < NLOC) base[threadIdx.x] = __ldcg(p.ib + I_RT + 1 + blockIdx.x * NLOC + threadIdx.x);
  uint32_t c[PK], excl[PK];
  int loc[TOPK];
  token_counts(p, tok, c, loc);
  block_scan(c, excl, nullptr);
#pragma unroll
  for (int w = 0; w < PK; ++w) ex[w][threadIdx.x] = excl[w];
  pdl_trigger();
  if (tok < 0) return;
  int run[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    const int e = loc[s];
    int r = -1;
    if (e >= 0) {
      int same = 0;
#pragma unroll
      for (int q = 0; q < s; ++q) same += loc[q] == e;
      r = base[e] + static_cast<int>((ex[e >> 1][threadIdx.x] >> (16 * (e & 1))) & 0xFFFF) + same;
    }
    run[s] = r;
  }
  int4* dst = reinterpret_cast<int4*>(p.ib + I_ROWS + tok * TOPK);
  dst[0] = make_int4(run[0], run[1], run[2], run[3]);
  dst[1] = make_int4(run[4], run[5], run[6], run[7]);
}

DEVI void chunk_tokens(const Params& p, int& t0, int& t1) {
  const int k = p.ib[I_K], P = p.ib[I_P], Q = (p.M + P - 1) / P;
  if (p.slot >= k) {
    t0 = t1 = 0;
    return;
  }
  t0 = p.slot * (P / k) * Q;
  t1 = min(p.M, (p.slot + 1) * (P / k) * Q);
}

__global__ void __launch_bounds__(256) tmoe_gather(Params p) {
  __shared__ __align__(16) __nv_bfloat16 xs[HD];
  __shared__ int tinfo[TOPK][3];
  __shared__ float red[8];
  pdl_wait();
  int t0, t1;
  chunk_tokens(p, t0, t1);
  const int tid = threadIdx.x;
  const int* area = p.ib + I_AREA0 + p.slot * AREA;
  for (int tok = t0 + blockIdx.x; tok < t1; tok += gridDim.x) {
    if (tid < TOPK) {
      const int row = p.ib[I_ROWS + tok * TOPK + tid];
      tinfo[tid][0] = -1;
      if (row >= 0) {
        const int e = __ldg(p.topk_ids + tok * TOPK + tid) - p.lo;
        const int4 info = reinterpret_cast<const int4*>(area + A_INFO)[e];
        const int rank = row - info.x, j = rank >> 8, rr = rank - 256 * info.y;
        if (j < info.y) {
          tinfo[tid][0] = info.x + 256 * j;
          tinfo[tid][1] = 256;
          tinfo[tid][2] = rank & 255;
        } else if (rr < info.z) {
          tinfo[tid][0] = info.x + 256 * info.y;
          tinfo[tid][1] = info.z;
          tinfo[tid][2] = rr;
        } else {
          tinfo[tid][0] = info.x + 256 * info.y + info.z;
          tinfo[tid][1] = info.w;
          tinfo[tid][2] = rr - info.z;
        }
      }
    }
    uint4 xv[2];
    xv[0] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)tok * HD) + tid);
    xv[1] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)tok * HD) + tid + 256);
    if (p.prenorm != nullptr) {
      float ss = 0.f;
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[v]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(h[j]);
          ss = fmaf(f.x, f.x, ss);
          ss = fmaf(f.y, f.y, ss);
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if ((tid & 31) == 0) red[tid >> 5] = ss;
      __syncthreads();
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += red[w];
      const float rstd = rsqrtf(tot / static_cast<float>(HD) + p.prenorm_eps);
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(p.prenorm) + tid + 256 * v);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[v]);
        const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&gw);
        __nv_bfloat162 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(h[j]), gg = __bfloat1622float2(g[j]);
          o[j] = __floats2bfloat162_rn((f.x * rstd) * gg.x, (f.y * rstd) * gg.y);
        }
        xv[v] = *reinterpret_cast<const uint4*>(o);
      }
    }
    reinterpret_cast<uint4*>(xs)[tid] = xv[0];
    reinterpret_cast<uint4*>(xs)[tid + 256] = xv[1];
    __syncthreads();
    for (int s = 0; s < TOPK; ++s) {
      if (tinfo[s][0] < 0) continue;
      const int base = tinfo[s][0], n = tinfo[s][1], r = tinfo[s][2];
      uint8_t* tb = p.xy + (size_t)base * (HD * 4);
      for (int ch = tid; ch < 512; ch += 256) {
        const int sl = ch >> 3, st = sl >> 2, q0 = (ch & 7) * 8;
        uint32_t w[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const int pp = (sl & 3) * 64 + q0 + 2 * h;
          const __nv_bfloat16 a = xs[st * 256 + kperm(pp)], b = xs[st * 256 + kperm(pp + 1)];
          w[h] = (uint32_t)__bfloat16_as_ushort(a) | ((uint32_t)__bfloat16_as_ushort(b) << 16);
        }
        *reinterpret_cast<uint4*>(tb + (size_t)sl * n * 128 + slice_off(r, q0)) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
    __syncthreads();
  }
  pdl_trigger();
}

struct Ring {
  uint32_t wfull, wempty, xfull, xempty, ifull, iempty;
  uint32_t sfull, sempty;
};
constexpr int PUB_OFF = 768;

template <int N>
DEVI void consumer_item(const Params& p, const Ring& rb, uint8_t* wring, uint8_t* xring, int& ws, uint32_t& wph,
                        int& xsl, uint32_t& xph, bool second, int e, int row0, int nt) {
  const int ctid = threadIdx.x - 128, wgl = ctid >> 7, warp = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  float acc[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t af[2][4][4];
  int prev = -1;
#if OKC_TILE_BF16
  const int mh = (lane >> 3) & 1, mr = lane & 7, kh = lane >> 4;
  const uint32_t wrow = smem_u32(wring) + (second ? wgl * 8192 + (warp * 16 + mh * 8 + mr) * 128
                                                  : mh * 8192 + (wgl * 32 + warp * 8 + mr) * 128);
#endif
#pragma unroll 1
  for (int s = 0; s < STAGES; ++s) {
#if !OKC_TILE_BF16
    mbar_wait(rb.wfull + 8 * ws, wph);
    const uint8_t* piece = wring + ws * WSTAGE + wgl * PIECE;
    const uint2 scs = *reinterpret_cast<const uint2*>(piece + 8192 + (warp * 32 + lane) * 8);
    uint32_t sg[4];
#pragma unroll
    for (int js = 0; js < 4; ++js) {
      const uint32_t sw = js < 2 ? scs.x : scs.y, sb = (uint32_t)(js & 1) * 2u;
      sg[js] = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * 16u + 0x5C005C00u;
    }
#endif
#pragma unroll
    for (int lg = 0; lg < XPS; ++lg) {
#if OKC_TILE_BF16
      mbar_wait(rb.wfull + 8 * ws, wph);
      const int b = lg & 1;
#pragma unroll
      for (int js = 0; js < 4; ++js)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(af[b][js][0]), "=r"(af[b][js][1]), "=r"(af[b][js][2]), "=r"(af[b][js][3])
                     : "r"(wrow + ws * WSTAGE + (((2 * js + kh) ^ mr) << 4)));
      mbar_arrive(rb.wempty + 8 * ws);
      if (++ws == NWS) { ws = 0; wph ^= 1; }
#else
      const uint4 cw = *reinterpret_cast<const uint4*>(piece + ((lg * 4 + warp) * 32 + lane) * 16);
      if (lg == 3) mbar_arrive(rb.wempty + 8 * ws);
      const int b = lg & 1;
#pragma unroll
      for (int js = 0; js < 4; ++js) {
        const uint32_t q = js == 0 ? cw.x : js == 1 ? cw.y : js == 2 ? cw.z : cw.w;
        uint32_t r0, r1, r2, r3;
        dq4(q, r0, r1, r2, r3);
        af[b][js][0] = bmul2l(r0, sg[js]);
        af[b][js][1] = bmul2h(r1, sg[js]);
        af[b][js][2] = bmul2l(r2, sg[js]);
        af[b][js][3] = bmul2h(r3, sg[js]);
      }
#endif
      mbar_wait(rb.xfull + 8 * xsl, xph);
      const uint64_t d0 = desc_sw128(smem_u32(xring + xsl * XSLOT));
      wg_fence();
#pragma unroll
      for (int js = 0; js < 4; ++js) wgmma_rs<N>(acc, af[b][js], d0 + (uint64_t)(js * 2));
      wg_commit();
      wg_wait<1>();
      if (prev >= 0) mbar_arrive(rb.xempty + 8 * prev);
      prev = xsl;
      if (++xsl == NXS) { xsl = 0; xph ^= 1; }
    }
#if !OKC_TILE_BF16
    if (++ws == NWS) { ws = 0; wph ^= 1; }
#endif
  }
  wg_wait<0>();
  mbar_arrive(rb.xempty + 8 * prev);
  if (!second) {
    const float gsc = __ldg(p.gs13 + e) * TWO62;
    uint8_t* stg = xring + NXS * XSLOT;
    const int rr = lane & 7;
    const uint32_t sa = smem_u32(stg) + (lane >> 3) * 1024 + rr * 128 + (((4 * wgl + warp) ^ rr) << 4);
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float g0 = acc[4 * jj] * gsc, g1 = acc[4 * jj + 1] * gsc;
        float s0, s1;
        if (__any_sync(0xffffffffu, fminf(g0, g1) < SILU_TAIL)) {
          s0 = g0 < SILU_TAIL ? silu_tail(g0) : silu_fast(g0);
          s1 = g1 < SILU_TAIL ? silu_tail(g1) : silu_fast(g1);
        } else {
          s0 = silu_fast(g0);
          s1 = silu_fast(g1);
        }
        const __nv_bfloat162 hb = __floats2bfloat162_rn(s0 * (acc[4 * jj + 2] * gsc), s1 * (acc[4 * jj + 3] * gsc));
        r[u] = *reinterpret_cast<const uint32_t*>(&hb);
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(sa + j4 * 4096),
                   "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 256);
  } else {
    const int n0 = nt * 128 + wgl * 64 + warp * 16 + g;
    const float gsc = __ldg(p.gs2 + e) * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc;
    const float w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
    float* y = reinterpret_cast<float*>(p.xy) + (size_t)row0 * HD + (size_t)(2 * t) * HD + n0;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        y[(size_t)(8 * j + h) * HD] = acc[4 * j + h] * w0;
        y[(size_t)(8 * j + h) * HD + 8] = acc[4 * j + 2 + h] * w1;
      }
    }
  }
}

__global__ void __launch_bounds__(THREADS, 1) tmoe_experts(const OKC_GC Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);
  Ring rb{bars, bars + 8 * NWS, bars + 16 * NWS, bars + 16 * NWS + 8 * NXS, bars + 16 * NWS + 16 * NXS,
          bars + 16 * NWS + 16 * NXS + 16, bars + 16 * NWS + 16 * NXS + 32, bars + 16 * NWS + 16 * NXS + 40};
  static_assert(16 * NWS + 16 * NXS + 48 <= 512);
#define OKC_JOB (iring[(PUB_OFF - 512) / 4])
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* wring = base + 1024;
  uint8_t* xring = wring + NWS * WSTAGE;
  uint8_t* stg = xring + NXS * XSLOT;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NWS; ++s) {
      mbar_init(rb.wfull + 8 * s, 1);
      mbar_init(rb.wempty + 8 * s, 256);
    }
    for (int s = 0; s < NXS; ++s) {
      mbar_init(rb.xfull + 8 * s, 1);
      mbar_init(rb.xempty + 8 * s, 256);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(rb.ifull + 8 * k, 1);
      mbar_init(rb.iempty + 8 * k, 256);
    }
    mbar_init(rb.sfull, 1);
    mbar_init(rb.sempty, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
#define OKC_AREA (p.ib + I_AREA0 + opaque_i32(p.slot) * AREA)
#define OKC_TILES (reinterpret_cast<const int4*>(OKC_AREA + A_TILES))
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");
    if (threadIdx.x == 32) {
      uint32_t ph = 0;
      while (true) {
        mbar_wait(rb.sfull, ph);
        ph ^= 1;
        const int item = OKC_JOB;
        const int ntiles = __ldg(OKC_AREA + A_NTILES), n1 = ntiles * NT1;
        if (item >= n1) {
          if (item >= n1 + ntiles * NT2) break;
          mbar_arrive(rb.sempty);
          continue;
        }
        const int tile = item / NT1, nt = item % NT1;
        const int4 ti = OKC_TILES[tile];
        uint8_t* dst = p.inter + (size_t)ti.y * (HD * 2) + (size_t)nt * ti.z * 128;
        int* done = OKC_AREA + A_DONE + tile;
        const uint32_t bytes = (uint32_t)ti.z * 128u;
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(smem_u32(stg)),
                     "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        mbar_arrive(rb.sempty);
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(done) : "memory");
      }
      return;
    }
    if (threadIdx.x != 0) return;
    int k = 0, ws = 0, xs = 0;
    uint32_t iph = 0, wph = 0, xph = 0;
    while (true) {
      mbar_wait(rb.iempty + 8 * k, iph ^ 1);
      const int item = atomicAdd(OKC_AREA + A_CTR, 1);
      const int ntiles = __ldg(OKC_AREA + A_NTILES), n1 = ntiles * NT1, nitems = n1 + ntiles * NT2;
      iring[k] = item;
      mbar_arrive(rb.ifull + 8 * k);
      if (item >= nitems) break;
      if (++k == 2) { k = 0; iph ^= 1; }
      const bool second = item >= n1;
      const int it2 = second ? item - n1 : item;
      const int tile = second ? it2 / NT2 : it2 / NT1, nt = second ? it2 % NT2 : it2 % NT1;
      const int4 ti = OKC_TILES[tile];
      if (second) {
        while (ld_acquire(OKC_AREA + A_DONE + tile) < NT1) __nanosleep(64);
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
#if !OKC_TILE_BF16
      const uint8_t* wsrc = (second ? p.w2 + ti.x * PER2 : p.w13 + ti.x * PER13) +
                            (size_t)(nt >> 1) * STAGES * UNIT_STAGE + (nt & 1) * WSTAGE;
#endif
      const uint8_t* xsrc = second ? p.inter + (size_t)ti.y * (HD * 2) : p.xy + (size_t)ti.y * (HD * 4);
      const uint32_t xb = (uint32_t)ti.z * 128u;
      for (int s = 0; s < STAGES; ++s) {
#if !OKC_TILE_BF16
        mbar_wait(rb.wempty + 8 * ws, wph ^ 1);
        mbar_expect_tx(rb.wfull + 8 * ws, WSTAGE);
        bulk_g2s(smem_u32(wring + ws * WSTAGE), wsrc + (size_t)s * UNIT_STAGE, WSTAGE, rb.wfull + 8 * ws);
        if (++ws == NWS) { ws = 0; wph ^= 1; }
#endif
        for (int lg = 0; lg < XPS; ++lg) {
#if OKC_TILE_BF16
          mbar_wait(rb.wempty + 8 * ws, wph ^ 1);
          mbar_expect_tx(rb.wfull + 8 * ws, WSTAGE);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], "
                       "[%1, {%2, %3, %4, %5}], [%6];" ::"r"(smem_u32(wring + ws * WSTAGE)),
                       "l"(p.tm + second), "r"(64 * (s * XPS + lg)), "r"(second ? 0 : 64 * nt),
                       "r"(second ? 2 * nt : 0), "r"(ti.x), "r"(rb.wfull + 8 * ws) : "memory");
          if (++ws == NWS) { ws = 0; wph ^= 1; }
#endif
          mbar_wait(rb.xempty + 8 * xs, xph ^ 1);
          mbar_expect_tx(rb.xfull + 8 * xs, xb);
          bulk_g2s(smem_u32(xring + xs * XSLOT), xsrc + (size_t)(s * XPS + lg) * xb, xb, rb.xfull + 8 * xs);
          if (++xs == NXS) { xs = 0; xph ^= 1; }
        }
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n");
    int k = 0, ws = 0, xs = 0;
    uint32_t iph = 0, wph = 0, xph = 0;
    while (true) {
      mbar_wait(rb.ifull + 8 * k, iph);
      const int item = iring[k];
      const int ntiles = __ldg(OKC_AREA + A_NTILES), n1 = ntiles * NT1, nitems = n1 + ntiles * NT2;
      mbar_arrive(rb.iempty + 8 * k);
      mbar_wait(rb.sempty, (uint32_t)k ^ 1u);
      if (item >= nitems) {
        if (threadIdx.x == 128) {
          OKC_JOB = item;
          mbar_arrive(rb.sfull);
        }
        break;
      }
      if (++k == 2) { k = 0; iph ^= 1; }
      const bool second = item >= n1;
      const int it2 = second ? item - n1 : item;
      const int tile = second ? it2 / NT2 : it2 / NT1, nt = second ? it2 % NT2 : it2 % NT1;
      const int4 ti = OKC_TILES[tile];
#define OKC_ITEM(W) consumer_item<W>(p, rb, wring, xring, ws, wph, xs, xph, second, ti.x, ti.y, nt)
      switch (ti.z) {
        case 64: OKC_ITEM(64); break;
        case 160: OKC_ITEM(160); break;
        default: OKC_ITEM(256); break;
      }
#undef OKC_ITEM
      if (threadIdx.x == 128) {
        OKC_JOB = item;
        mbar_arrive(rb.sfull);
      }
    }
  }
}

__global__ void __launch_bounds__(512) tmoe_combine(Params p, __nv_bfloat16* const* peers, int rank, int shard,
                                                    int sparse) {
  __shared__ float red[16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_wait();
  int t0, t1;
  chunk_tokens(p, t0, t1);
  if (t0 == t1) return;
  const int n = t1 - t0, rot = peers ? (rank + 1) * shard % n : 0;
  for (int i = blockIdx.x; i < n; i += gridDim.x) {
  const int tok = t0 + (i + rot) % n;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  bool local = !sparse;
  for (int s = 0; s < TOPK; ++s) {
    const int row = p.ib[I_ROWS + tok * TOPK + s];
    if (row < 0) continue;
    local = true;
    const float4* yr = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.xy) + (size_t)row * HD + tid * 8);
    const float4 ya = yr[0], yb = yr[1];
    const float y[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += y[i] * y[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = red[lane & 15];
#pragma unroll
    for (int o = 8; o; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    __syncthreads();
    const float sc = __ldg(p.topk_w + tok * TOPK + s) * rsqrtf(tot * (1.f / HD) + POST_EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += sc * y[i];
  }
  uint4 o;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&b);
  }
  __nv_bfloat16* dst = p.out + (size_t)tok * HD;
  if (peers) {
    const int owner = tok / shard;
    dst = peers[owner] + ((size_t)rank * shard + tok - owner * shard) * HD;
  }
  if (local) *reinterpret_cast<uint4*>(dst + tid * 8) = o;
  }
}

DEVI unsigned rank_mask(const int* ids) {
  unsigned m = 0;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    const int e = __ldg(ids + s);
    if (e >= 0) m |= 1u << (e >> 5);
  }
  return m;
}

__global__ void __launch_bounds__(512) tmoe_rs_reduce(const __nv_bfloat16* mb, __nv_bfloat16* out, int shard,
                                                      int valid, int world, const int* ids) {
  const int tid = threadIdx.x;
  for (int r = blockIdx.x; r < shard; r += gridDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (r < valid) {
      const unsigned m = ids ? rank_mask(ids + r * TOPK) : 0xffu;
      uint4 v[8];
#pragma unroll
      for (int s = 0; s < 8; ++s)
        if (s < world)
          v[s] = m >> s & 1 ? __ldcs(reinterpret_cast<const uint4*>(mb + ((size_t)s * shard + r) * HD + tid * 8))
                            : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        if (s >= world) break;
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v[s]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(b[i]);
          acc[2 * i] += f.x;
          acc[2 * i + 1] += f.y;
        }
      }
    }
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&b);
    }
    *reinterpret_cast<uint4*>(out + (size_t)r * HD + tid * 8) = o;
  }
}

__global__ void __launch_bounds__(512) tmoe_sp_push(const __nv_bfloat16* x, const int* ids, __nv_bfloat16* const* peers,
                                                    int rank, int shard, int valid) {
  const int tid = threadIdx.x;
  for (int r = blockIdx.x; r < valid; r += gridDim.x) {
    const unsigned m = rank_mask(ids + r * TOPK);
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(x + (size_t)r * HD) + tid);
    const size_t tok = (size_t)rank * shard + r;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int d = (rank + k) & 7;
      if (m >> d & 1) reinterpret_cast<uint4*>(peers[d] + tok * HD)[tid] = v;
    }
  }
}

#undef OKC_TILES
#undef OKC_AREA
#undef OKC_JOB

constexpr int SMEM_BYTES = 1024 + NWS * WSTAGE + NXS * XSLOT + STG_BYTES + 1024;
static_assert(SMEM_BYTES <= 227 * 1024);

}

namespace sglang {

struct MuseSparkMoeTileScratch {
  static constexpr int64_t kIntWords = okc_tile::INT_WORDS;
  static constexpr int64_t kBf16Words = okc_tile::BF16_WORDS;
};

template <bool kUsePDL, int kMaxTokens = okc_tile::MMAX, int kPart = okc_tile::PART, bool kBf16 = false>
struct MuseSparkMoeTile {
  static_assert(kMaxTokens == okc_tile::MMAX);
  static_assert(kPart == okc_tile::PART);
  static_assert(kBf16 == okc_tile::BF16W);
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView topk_ids,
                  const tvm::ffi::TensorView topk_weights, const tvm::ffi::TensorView out,
                  const tvm::ffi::TensorView w13, const tvm::ffi::TensorView w2, const tvm::ffi::TensorView gs13,
                  const tvm::ffi::TensorView gs2, const tvm::ffi::TensorView norm_weight,
                  const tvm::ffi::TensorView int_scratch, const tvm::ffi::TensorView bf16_scratch,
                  const tvm::ffi::TensorView prenorm_weight, int64_t use_prenorm, double prenorm_eps,
                  int64_t expert_start, int64_t num_ctas, int64_t peers, int64_t rank, int64_t shard,
                  int64_t sparse) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    H.set_value(okc_tile::HD);
    auto K = SymbolicSize{"top_k"};
    K.set_value(8);
    auto E = SymbolicSize{"num_local_experts"};
    E.set_value(32);
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).verify(x).verify(out);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M, K}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device).verify(gs13).verify(gs2);
    TensorMatcher({H}).with_dtype<bf16_t>().with_device(device).verify(norm_weight).verify(prenorm_weight);
#if OKC_TILE_BF16
    TensorMatcher({E, 2 * okc_tile::ID, H}).with_dtype<bf16_t>().with_device(device).verify(w13);
    TensorMatcher({E, H, okc_tile::ID}).with_dtype<bf16_t>().with_device(device).verify(w2);
#else
    auto W13 = SymbolicSize{"w13_bytes"};
    auto W2 = SymbolicSize{"w2_bytes"};
    TensorMatcher({W13}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({W2}).with_dtype<uint8_t>().with_device(device).verify(w2);
#endif
    TensorMatcher({MuseSparkMoeTileScratch::kIntWords}).with_dtype<int32_t>().with_device(device).verify(int_scratch);
    TensorMatcher({MuseSparkMoeTileScratch::kBf16Words}).with_dtype<bf16_t>().with_device(device).verify(bf16_scratch);
    const int num_tokens = static_cast<int>(M.unwrap());
    RuntimeCheck(num_tokens >= 1 && num_tokens <= okc_tile::MMAX);
#if !OKC_TILE_BF16
    RuntimeCheck(W13.unwrap() == int64_t(32) * int64_t(okc_tile::PER13));
    RuntimeCheck(W2.unwrap() == int64_t(32) * int64_t(okc_tile::PER2));
#endif
    RuntimeCheck(num_ctas >= 1);
    okc_tile::Params p{};
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
    p.topk_w = static_cast<const float*>(topk_weights.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.w13 = static_cast<const uint8_t*>(w13.data_ptr());
    p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
    p.gs13 = static_cast<const float*>(gs13.data_ptr());
    p.gs2 = static_cast<const float*>(gs2.data_ptr());
    p.normw = static_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    p.ib = static_cast<int*>(int_scratch.data_ptr());
    p.xy = static_cast<uint8_t*>(bf16_scratch.data_ptr());
    p.inter = p.xy + size_t(okc_tile::MAXROWS) * okc_tile::HD * 4;
    p.M = num_tokens;
    p.lo = static_cast<int>(expert_start);
    p.prenorm = use_prenorm ? static_cast<const __nv_bfloat16*>(prenorm_weight.data_ptr()) : nullptr;
    p.prenorm_eps = static_cast<float>(prenorm_eps);
    RuntimeCheck(!peers || shard >= 1);
#if OKC_TILE_BF16
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult found;
    RuntimeDeviceCheck(
        ::cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &found));
    RuntimeCheck(found == cudaDriverEntryPointSuccess);
    const cuuint32_t box[4] = {64, 64, 2, 1}, step[4] = {1, 1, 1, 1};
    const cuuint64_t row = 2 * okc_tile::HD;
    for (int g = 0; g < 2; ++g) {
      const cuuint64_t dims[4] = {okc_tile::HD, g ? 64 : okc_tile::ID, g ? okc_tile::HD / 64 : 2, okc_tile::NLOC};
      const cuuint64_t strides[3] = {row, dims[1] * row, dims[1] * dims[2] * row};
      RuntimeCheck(reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn)(
                       p.tm + g, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, (g ? w2 : w13).data_ptr(), dims, strides, box,
                       step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    }
#endif

    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    RuntimeDeviceCheck(::cudaFuncSetAttribute(okc_tile::tmoe_experts, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              okc_tile::SMEM_BYTES));
    const int parts = num_tokens <= okc_tile::PART ? 1 : num_tokens <= 2 * okc_tile::PART ? 2 : okc_tile::MAXPARTS;
    const int per_part = (num_tokens + parts - 1) / parts;
    const unsigned nrb = static_cast<unsigned>(parts * ((per_part + okc_tile::RB_TOKENS - 1) / okc_tile::RB_TOKENS));
    LaunchKernel(nrb, okc_tile::RT_THREADS, stream).enable_pdl(kUsePDL)(okc_tile::tmoe_route_count, p);
    LaunchKernel(nrb, okc_tile::RT_THREADS, stream).enable_pdl(kUsePDL)(okc_tile::tmoe_route_place, p);
    const int slots = parts;
    const unsigned gcta = static_cast<unsigned>(num_tokens < 2048 ? num_tokens : 2048);
    for (int c = 0; c < slots; ++c) {
      p.slot = c;
      LaunchKernel(gcta, 256, stream).enable_pdl(kUsePDL)(okc_tile::tmoe_gather, p);
      okc_tile::tmoe_experts<<<static_cast<unsigned>(num_ctas), okc_tile::THREADS, okc_tile::SMEM_BYTES, stream>>>(p);
      LaunchKernel(gcta, 512, stream).enable_pdl(kUsePDL)(okc_tile::tmoe_combine, p,
                                                          reinterpret_cast<__nv_bfloat16* const*>(peers),
                                                          static_cast<int>(rank), static_cast<int>(shard),
                                                          static_cast<int>(sparse));
    }
    RuntimeDeviceCheck(::cudaGetLastError());
  }
  static void rs_reduce(const tvm::ffi::TensorView mailbox, const tvm::ffi::TensorView out, int64_t valid,
                        int64_t ids) {
    using namespace host;
    auto W = SymbolicSize{"world"};
    auto R = SymbolicSize{"shard"};
    auto H = SymbolicSize{"hidden_size"};
    H.set_value(okc_tile::HD);
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({W, R, H}).with_dtype<bf16_t>().with_device(device).verify(mailbox);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int world = static_cast<int>(W.unwrap()), shard = static_cast<int>(R.unwrap());
    RuntimeCheck(world >= 1 && world <= 8 && shard >= 1);
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    okc_tile::tmoe_rs_reduce<<<static_cast<unsigned>(shard < 1024 ? shard : 1024), 512, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(mailbox.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()), shard,
        static_cast<int>(valid), world, reinterpret_cast<const int*>(ids));
    RuntimeDeviceCheck(::cudaGetLastError());
  }
  static void sp_push(const tvm::ffi::TensorView x, int64_t ids, int64_t peers, int64_t rank, int64_t valid) {
    using namespace host;
    auto R = SymbolicSize{"shard"};
    auto H = SymbolicSize{"hidden_size"};
    H.set_value(okc_tile::HD);
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).verify(x);
    const int shard = static_cast<int>(R.unwrap());
    RuntimeCheck(valid >= 1 && valid <= shard && rank >= 0 && rank < 8);
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    okc_tile::tmoe_sp_push<<<static_cast<unsigned>(valid < 1024 ? valid : 1024), 512, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const int*>(ids),
        reinterpret_cast<__nv_bfloat16* const*>(peers), static_cast<int>(rank), shard, static_cast<int>(valid));
    RuntimeDeviceCheck(::cudaGetLastError());
  }
};

}
