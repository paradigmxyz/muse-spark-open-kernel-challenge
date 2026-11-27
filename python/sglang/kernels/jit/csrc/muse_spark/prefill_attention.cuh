// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026, licensed under the Apache License 2.0
// (the variant-43 FP8 prefill attention), with this notice retained.
//
// FP8 causal prefill attention, head dim 64, 8 q heads per kv head, paged FP8 KV cache, varlen, optional window.
// Numerics as FlashAttention-3 FP8: FP8 wgmma with FP32 accumulators; P = exp2(s * c - (m * c - 8)) in FP32
// (ex2.approx.ftz.f32 under --use_fast_math, as in FA3), e4m3 for P V; FP32 row sum of the unrounded P;
// O = O * v_scale / l as bf16. Key tiles are walked last to first, as FA3 walks its key blocks; only the key tile (128)
// and query block (24 tokens x 8 heads), and the optional key split (FP32 partials merged in split index order), differ from FA3.
// stage_kernel stages keys into 128-key tiles: K 64B-swizzled K-major, V transposed (128B swizzle) with keys permuted
// per 32-key chunk so the S accumulators are directly the FP8 A operand of P V.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace muse_spark_prefill_attn {

inline constexpr int NK = 128;                 // keys per tile
inline constexpr int TILE_K = NK * 64;         // 8 KB
inline constexpr int TILE_V = 64 * NK;         // 8 KB
inline constexpr int STAGE = TILE_K + TILE_V;  // 16 KB, 1024-aligned
inline constexpr int STAGES = 4;               // ring depth: 3..6 measured equal on SM90
inline constexpr int NWG = 3;                  // consumer warpgroups
inline constexpr int QBT = 8 * NWG;            // query tokens per CTA
inline constexpr float POFF = 8.f;             // P = 2^8 at the running maximum, as FA3 FP8

struct Params {
  const uint8_t* q;     // [T, 16, 64] e4m3
  const uint8_t* kc;    // paged cache rows of 2 heads x 64 e4m3
  const uint8_t* vc;
  const int* page_table;
  const int* cu_q;      // [B + 1]
  const int* seqlens;   // [B] keys of each request, this extend included
  uint8_t* kt;          // staged tiles [slots, TILE_K]
  uint8_t* vt;          // [slots, TILE_V]
  __nv_bfloat16* out;   // [T, 16, 64]
  int64_t kv_stride;    // bytes between consecutive cache rows
  int max_pages, page, window, slots, zero;
  float c;              // softmax scale * log2(e)
  float v_scale;
  int splits, total;    // key splits per query block (> 1: FP32 partials, combined in split order); rows of q
  float* po;            // [splits, total, 16, 64] unnormalized O
  float* pml;           // [splits, total, 16, 2] running max and row sum; zeroed, so an empty split reads l = 0
};

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
SGL_DEVICE void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
SGL_DEVICE void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
SGL_DEVICE void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
SGL_DEVICE void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
SGL_DEVICE uint64_t desc_sw64(uint32_t a) {
  return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (32ull << 32) | (2ull << 62);
}
SGL_DEVICE uint64_t desc_sw128(uint32_t a) {
  return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int N>
SGL_DEVICE void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N>
SGL_DEVICE void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}

#define MSPA_D8(b) "+f"(d[b]), "+f"(d[b + 1]), "+f"(d[b + 2]), "+f"(d[b + 3]), "+f"(d[b + 4]), "+f"(d[b + 5]), "+f"(d[b + 6]), "+f"(d[b + 7])
SGL_DEVICE void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
      "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, "
      "%46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
      : MSPA_D8(0), MSPA_D8(8), MSPA_D8(16), MSPA_D8(24), MSPA_D8(32), MSPA_D8(40), MSPA_D8(48), MSPA_D8(56)
      : "l"(da), "l"(db), "r"(scale_d));
}
SGL_DEVICE void wgmma_rs_n64(float* d, const uint32_t* a, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
      "%24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : MSPA_D8(0), MSPA_D8(8), MSPA_D8(16), MSPA_D8(24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
#undef MSPA_D8

SGL_DEVICE uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

struct State {
  float o[32];  // O: column 8 * (i / 4) + 2 * t4 + (i & 1) of row A (i & 2 == 0) or B
  float mA, mB, lA, lB;
};
struct Ctx {
  const Params& p;
  uint8_t* qs;
  uint8_t* ring;
  uint32_t bars;
  int wg, lane, t4;
  int kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end;
  int nwg = NWG, stages = STAGES;  // warpgroups taking softmax turns; ring stages
};

SGL_DEVICE int key_tile(int t_begin, int t_end, int t) {
  return t_begin + t_end - t;
}

SGL_DEVICE int stage_of(const Ctx& cx, int t) {
  return (t - cx.t_begin) % cx.stages;
}
SGL_DEVICE uint32_t phase_of(const Ctx& cx, int t) {
  return ((t - cx.t_begin) / cx.stages) & 1;
}

SGL_DEVICE void issue_qk(const Ctx& cx, float* s, uint8_t* kst) {
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  const uint64_t dk = desc_sw64(smem_u32(kst));
  fence_f<64>(s);
  wg_fence();
  wgmma_ss_n128(s, dq, dk, cx.p.zero);
  wgmma_ss_n128(s, dq + 2, dk + 2, 1);
  wg_commit();
  fence_f<64>(s);
}

SGL_DEVICE void issue_pv(float* o, uint32_t (&pa)[4][4], uint8_t* vst) {
  const uint64_t dv = desc_sw128(smem_u32(vst));
  fence_u<16>(&pa[0][0]);
  fence_f<32>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_rs_n64(o, pa[cc], dv + 2 * cc);
  wg_commit();
  fence_f<32>(o);
}

// Online softmax of one tile, warpgroups taking turns on the exp2 units (named barriers 4..6) after kHand of my 64
// exps; a warp whose maxima did not grow keeps them exactly (rescale 1).
template <bool MASK, int kHand>
SGL_DEVICE void softmax(const Ctx& cx, State& st, float* s, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) s[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
#define MSPA_MX4(o) fmaxf(fmaxf(s[(o)], s[(o) + 1]), fmaxf(s[(o) + 4], s[(o) + 5]))
  const float a0 = fmaxf(MSPA_MX4(0), MSPA_MX4(8)), a1 = fmaxf(MSPA_MX4(16), MSPA_MX4(24));
  const float a2 = fmaxf(MSPA_MX4(32), MSPA_MX4(40)), a3 = fmaxf(MSPA_MX4(48), MSPA_MX4(56));
  const float b0 = fmaxf(MSPA_MX4(2), MSPA_MX4(10)), b1 = fmaxf(MSPA_MX4(18), MSPA_MX4(26));
  const float b2 = fmaxf(MSPA_MX4(34), MSPA_MX4(42)), b3 = fmaxf(MSPA_MX4(50), MSPA_MX4(58));
#undef MSPA_MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f;
  scB = 1.f;
  if (__any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA);
    nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c);
    scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA;
    st.mB = nmB;
  }
  const float offA = nmA * c - POFF, offB = nmB * c - POFF;
  bar_sync(4 + cx.wg, 256);  // my turn
  fence_f<64>(s);
#pragma unroll
  for (int i = 0; i < kHand; ++i) s[i] = exp2f(fmaf(s[i], c, (i & 2) ? -offB : -offA));
  fence_f<kHand>(s);
  bar_arrive(4 + (cx.wg + 1 == cx.nwg ? 0 : cx.wg + 1), 256);
#pragma unroll
  for (int i = kHand; i < 64; ++i) s[i] = exp2f(fmaf(s[i], c, (i & 2) ? -offB : -offA));
  float sA = 0.f, sB = 0.f;
#pragma unroll
  for (int i = 0; i < 64; i += 4) {
    sA += s[i] + s[i + 1];
    sB += s[i + 2] + s[i + 3];
  }
  st.lA = st.lA * scA + sA;
  st.lB = st.lB * scB + sB;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = s + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

template <int kHand>
SGL_DEVICE void softmax_tile(const Ctx& cx, State& st, float* s, int t, uint32_t (&pa)[4][4], float& scA, float& scB) {
  const int k0 = t * NK, L = cx.L, nk = cx.nk;
  const bool mask = (k0 + NK - 1 > nk - L + cx.q_first) || (cx.p.window && k0 < nk - L + cx.q_last - cx.p.window + 1);
  if (mask) softmax<true, kHand>(cx, st, s, k0, pa, scA, scB);
  else softmax<false, kHand>(cx, st, s, k0, pa, scA, scB);
}

SGL_DEVICE void rescale_o(State& st, float scA, float scB) {
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      st.o[4 * jj] *= scA;
      st.o[4 * jj + 1] *= scA;
      st.o[4 * jj + 2] *= scB;
      st.o[4 * jj + 3] *= scB;
    }
  }
}

SGL_DEVICE void release(const Ctx& cx, int stage) {
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * cx.stages + 8 * stage);
}

template <int kHand>
SGL_DEVICE void pipe_step(const Ctx& cx, State& st, float* s, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  const int sc = stage_of(cx, t), sp = stage_of(cx, t - 1);
  mbar_wait(cx.bars + 8 * sc, phase_of(cx, t));
  issue_qk(cx, s, cx.ring + sc * STAGE);
  issue_pv(st.o, pin, cx.ring + sp * STAGE + TILE_K);
  wg_wait<1>();
  float scA, scB;
  softmax_tile<kHand>(cx, st, s, key_tile(cx.t_begin, cx.t_end, t), pout, scA, scB);
  wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<32>(st.o);
  release(cx, sp);
  rescale_o(st, scA, scB);
}

SGL_DEVICE void pipe_last(const Ctx& cx, State& st, int te, uint32_t (&pin)[4][4]) {
  const int sl = stage_of(cx, te);
  issue_pv(st.o, pin, cx.ring + sl * STAGE + TILE_K);
  wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<32>(st.o);
  release(cx, sl);
}

struct Req {
  int q0, L, first, nk, base;
};
SGL_DEVICE int req_tiles(const Params& p, int b, int& L, int& first, int& nk) {
  L = p.cu_q[b + 1] - p.cu_q[b];
  const int seq = p.seqlens[b];
  first = p.window ? max(0, seq - L - p.window + 1) : 0;
  nk = seq - first;
  return (nk + NK - 1) / NK;
}
SGL_DEVICE void req_base(const Params& p, int b, int* out) {
  if (threadIdx.x < 32) {
    int acc = 0, L, first, nk;
    for (int i = threadIdx.x; i < b; i += 32) acc += 2 * req_tiles(p, i, L, first, nk);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (threadIdx.x == 0) *out = acc;
  }
}

// V^T of the 16 keys from v (rows `pitch` bytes apart) at 4 dims: w[dd] = dim dd's 16 bytes, keys permuted per
// 32-key chunk (2q, 2q + 1, 2q + 8, 2q + 9) so the S accumulators are directly the FP8 A operand of P V
SGL_DEVICE void vt_block(const uint8_t* v, int pitch, uint4 (&w)[4]) {
  uint32_t x[4][4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint8_t* r = v + 2 * q * pitch;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(r), a1 = *reinterpret_cast<const uint32_t*>(r + pitch);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(r + 8 * pitch), a3 = *reinterpret_cast<const uint32_t*>(r + 9 * pitch);
    const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
    const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
    x[0][q] = __byte_perm(t0, t1, 0x5410);
    x[1][q] = __byte_perm(t0, t1, 0x7632);
    x[2][q] = __byte_perm(t2, t3, 0x5410);
    x[3][q] = __byte_perm(t2, t3, 0x7632);
  }
#pragma unroll
  for (int dd = 0; dd < 4; ++dd) w[dd] = make_uint4(x[dd][0], x[dd][1], x[dd][2], x[dd][3]);
}

template <int HALVES>
__global__ void __launch_bounds__(256) stage_kernel(const Params p) {
  pdl_wait();
  pdl_trigger();
  __shared__ int base_s;
  const int tile = blockIdx.x / HALVES, hf = blockIdx.x % HALVES, h = blockIdx.y, b = blockIdx.z;
  int L, first, nk;
  const int ntiles = req_tiles(p, b, L, first, nk);
  if (tile >= ntiles) return;
  req_base(p, b, &base_s);
  constexpr int NKH = NK / HALVES, VPS = 68;  // V rows padded to 17 words: the transposing reads hit distinct banks
  __shared__ __align__(16) uint8_t vs[NK * VPS];
  __syncthreads();
  const int slot = base_s + h * ntiles + tile;
  if (slot >= p.slots) return;
  uint8_t* ko = p.kt + (size_t)slot * TILE_K;
  uint8_t* vo = p.vt + (size_t)slot * TILE_V;
  for (int i = threadIdx.x; i < NKH * 4; i += 256) {
    const int r = hf * NKH + (i >> 2), c = i & 3, j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
    if (j < nk) {
      const int pos = first + j;
      const int64_t row = (int64_t)p.page_table[(int64_t)b * p.max_pages + pos / p.page] * p.page + pos % p.page;
      kv = *reinterpret_cast<const uint4*>(p.kc + row * p.kv_stride + h * 64 + c * 16);
      vv = *reinterpret_cast<const uint4*>(p.vc + row * p.kv_stride + h * 64 + c * 16);
    }
    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs + r * VPS + c * 16);
    vw[0] = vv.x;
    vw[1] = vv.y;
    vw[2] = vv.z;
    vw[3] = vv.w;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * (8 / HALVES); i += 256) {
    const int dg = i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);
    const int d0 = 4 * dg, kb = (cc >> 1) * 32 + (cc & 1) * 16;
    uint4 w[4];
    vt_block(vs + kb * VPS + d0, VPS, w);
#pragma unroll
    for (int dd = 0; dd < 4; ++dd) *reinterpret_cast<uint4*>(vo + (d0 + dd) * 128 + ((cc ^ ((d0 + dd) & 7)) << 4)) = w[dd];
  }
}

template <int kHand>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_kernel(const Params p) {
  pdl_trigger();
  pdl_wait();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);  // full[STAGES], empty[STAGES]
  int* base_s = reinterpret_cast<int*>(base + 512);
  uint8_t* qs = base + 1024;             // 64 * NWG rows x 64 B (SW64)
  uint8_t* ring = qs + 4096 * NWG;
  const int b = blockIdx.x, h = blockIdx.y;
  int L, first, nk;
  const int ntiles = req_tiles(p, b, L, first, nk);
  const int nqb = (L + QBT - 1) / QBT;
  const int sp = blockIdx.z % p.splits;
  if ((int)blockIdx.z >= nqb * p.splits) return;
  const int qb = nqb - 1 - blockIdx.z / p.splits;
  const int q0 = p.cu_q[b];
  const int q_first = qb * QBT, q_last = min(q_first + QBT - 1, L - 1);
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  const int t_lo = kmin_first / NK, nt = (nk - L + q_last) / NK - t_lo + 1;
  const int t_begin = t_lo + nt * sp / p.splits, t_end = t_lo + nt * (sp + 1) / p.splits - 1;
  if (t_begin > t_end) return;
  req_base(p, b, base_s);
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * STAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int slot0 = *base_s + h * ntiles;
  if (slot0 + ntiles > p.slots) return;  // unreachable: the host sizes slots with staging_slots(), which bounds every request's tiles
  if (threadIdx.x < 128) {  // producer: one thread issues the bulk copies
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      int s = 0;
      uint32_t ph = 0;
      for (int t = t_begin; t <= t_end; ++t) {
        mbar_wait(bars + 8 * STAGES + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s, dst = smem_u32(ring + s * STAGE);
        mbar_expect_tx(full, STAGE);
        const int kt = key_tile(t_begin, t_end, t);
        bulk_g2s(dst, p.kt + (size_t)(slot0 + kt) * TILE_K, TILE_K, full);
        bulk_g2s(dst + TILE_K, p.vt + (size_t)(slot0 + kt) * TILE_V, TILE_V, full);
        if (++s == STAGES) {
          s = 0;
          ph ^= 1;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2, t4 = lane & 3;
  for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {
    const int r = i >> 2, c = i & 3, tok = q_first + (r >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) v = *reinterpret_cast<const uint4*>(p.q + ((size_t)(q0 + tok) * 16 + 8 * h + (r & 7)) * 64 + c * 16);
    *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_sync(1, 128 * NWG);
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  State st;
#pragma unroll
  for (int i = 0; i < 32; ++i) st.o[i] = 0.f;
  st.mA = st.mB = -1e30f;
  st.lA = st.lB = 0.f;
  const Ctx cx{p, qs, ring, bars, wg, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end};
  float s[64];
  if (wg == NWG - 1) bar_arrive(4, 256);  // warpgroup 0 takes the first turn
  {
    uint32_t p0[4][4], p1[4][4];
    {
      mbar_wait(bars, 0);
      issue_qk(cx, s, ring);
      wg_wait<0>();
      float scA, scB;
      softmax_tile<kHand>(cx, st, s, t_end, p0, scA, scB);  // O is still zero: nothing to rescale
    }
    int t = t_begin + 1;
    for (; t + 1 <= t_end; t += 2) {
      pipe_step<kHand>(cx, st, s, t, p0, p1);
      pipe_step<kHand>(cx, st, s, t + 1, p1, p0);
    }
    if (t <= t_end) {
      pipe_step<kHand>(cx, st, s, t, p0, p1);
      pipe_last(cx, st, t_end, p1);
    } else {
      pipe_last(cx, st, t_end, p0);
    }
  }
  float lA = st.lA, lB = st.lB;
  lA += __shfl_xor_sync(0xffffffffu, lA, 1);
  lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1);
  lB += __shfl_xor_sync(0xffffffffu, lB, 2);
  const int head = 8 * h + g;
  for (int half = 0; half < 2 && p.splits > 1; ++half) {
    const int tok = half ? tokB : tokA;
    const size_t r = ((size_t)sp * p.total + q0 + tok) * 16 + head;
    for (int jj = 0; jj < 8 && tok < L; ++jj)
      *reinterpret_cast<float2*>(p.po + r * 64 + 8 * jj + 2 * t4) = make_float2(st.o[4 * jj + 2 * half], st.o[4 * jj + 2 * half + 1]);
    if (t4 == 0 && tok < L) *reinterpret_cast<float2*>(p.pml + 2 * r) = make_float2(half ? st.mB : st.mA, half ? lB : lA);
  }
  if (p.splits > 1) return;
  const float iA = p.v_scale / lA, iB = p.v_scale / lB;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = half ? tokB : tokA;
    if (tok >= L) continue;
    const float sc = half ? iB : iA;
    __nv_bfloat16* op = p.out + ((size_t)(q0 + tok) * 16 + head) * 64;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      *reinterpret_cast<__nv_bfloat162*>(op + 8 * jj + 2 * t4) =
          __floats2bfloat162_rn(st.o[4 * jj + 2 * half] * sc, st.o[4 * jj + 2 * half + 1] * sc);
    }
  }
}

// grid (total), block 512: a warp per head, two dims per lane; FP32 merge of the splits in index order
__global__ void __launch_bounds__(512) combine_kernel(const Params p, int nb) {
  pdl_wait();
  pdl_trigger();
  const int tok = blockIdx.x, lane = threadIdx.x & 31;
  if (tok >= p.cu_q[nb]) return;
  const size_t r0 = (size_t)tok * 16 + (threadIdx.x >> 5), stride = (size_t)p.total * 16;
  const float2* ml = reinterpret_cast<const float2*>(p.pml);
  float mx = -1e30f, o0 = 0.f, o1 = 0.f, l = 0.f;
  for (int s = 0; s < p.splits; ++s)
    if (ml[r0 + s * stride].y > 0.f) mx = fmaxf(mx, ml[r0 + s * stride].x);
  for (int s = 0; s < p.splits; ++s) {
    const size_t r = r0 + s * stride;
    if (!(ml[r].y > 0.f)) continue;
    const float w = exp2f((ml[r].x - mx) * p.c);
    const float2 o = reinterpret_cast<const float2*>(p.po + r * 64)[lane];
    l += w * ml[r].y;
    o0 += w * o.x;
    o1 += w * o.y;
  }
  reinterpret_cast<__nv_bfloat162*>(p.out + r0 * 64)[lane] = __floats2bfloat162_rn(o0 * (p.v_scale / l), o1 * (p.v_scale / l));
}

inline constexpr int kSmemBytes = 1024 + 1024 + 4096 * NWG + STAGES * STAGE;

/**
 * \brief Stage the attended K / V of every request, then attend.
 *
 * \param q          uint8 [T, 16, 64] (e4m3 bits)
 * \param kc, vc     uint8 [rows, 2, 64] views of the paged cache (rows = pages * page), row stride kv_stride bytes
 * \param page_table int32 [B, max_pages]
 * \param cu_q       int32 [B + 1]; seqlens int32 [B] (keys incl. this extend)
 * \param kt, vt     uint8 [slots, 8192] each (staged K tiles / V^T tiles), slots >= sum over requests of 2 * ceil(nk / 128)
 * \param out        bf16 [T, 16, 64]
 */
template <int kHand>
void run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kc,
    tvm::ffi::TensorView vc,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView cu_q,
    tvm::ffi::TensorView seqlens,
    tvm::ffi::TensorView kt,
    tvm::ffi::TensorView vt,
    tvm::ffi::TensorView out,
    int64_t page,
    int64_t window,
    int64_t max_q,
    int64_t max_tiles,
    double c,
    double v_scale,
    int64_t splits,
    tvm::ffi::TensorView po,
    tvm::ffi::TensorView pml) {
  using namespace host;
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  SymbolicSize T{"tokens"}, B{"batch"}, B1{"batch_plus_1"}, P{"pages"}, PS{"page_table_stride"}, S{"slots"}, R{"rows"},
      RS{"row_stride"};
  TensorMatcher({T, 16, 64}).with_dtype<uint8_t>().with_device(device_).verify(q);
  TensorMatcher({T, 16, 64}).with_dtype<bf16_t>().with_device(device_).verify(out);
  TensorMatcher({R, 2, 64}).with_strides({RS, 64, 1}).with_dtype<uint8_t>().with_device(device_).verify(kc).verify(vc);
  TensorMatcher({B, P}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
  TensorMatcher({B1}).with_dtype<int32_t>().with_device(device_).verify(cu_q);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seqlens);
  TensorMatcher({S, TILE_K}).with_dtype<uint8_t>().with_device(device_).verify(kt);
  TensorMatcher({S, TILE_V}).with_dtype<uint8_t>().with_device(device_).verify(vt);
  const int nb = static_cast<int>(B.unwrap());
  RuntimeCheck(B1.unwrap() == nb + 1, "cu_q must have batch + 1 entries");
  if (nb == 0 || T.unwrap() == 0 || max_q <= 0) return;
  Params a;
  a.q = static_cast<const uint8_t*>(q.data_ptr());
  a.kc = static_cast<const uint8_t*>(kc.data_ptr());
  a.vc = static_cast<const uint8_t*>(vc.data_ptr());
  a.page_table = static_cast<const int*>(page_table.data_ptr());
  a.cu_q = static_cast<const int*>(cu_q.data_ptr());
  a.seqlens = static_cast<const int*>(seqlens.data_ptr());
  a.kt = static_cast<uint8_t*>(kt.data_ptr());
  a.vt = static_cast<uint8_t*>(vt.data_ptr());
  a.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  a.kv_stride = RS.unwrap();
  a.max_pages = static_cast<int>(PS.unwrap());
  a.page = static_cast<int>(page);
  a.window = static_cast<int>(window);
  a.slots = static_cast<int>(S.unwrap());
  a.zero = 0;
  a.c = static_cast<float>(c);
  a.v_scale = static_cast<float>(v_scale);
  a.splits = static_cast<int>(splits);
  a.total = static_cast<int>(T.unwrap());
  a.po = static_cast<float*>(po.data_ptr());
  a.pml = static_cast<float*>(pml.data_ptr());
  const DLDevice device = device_.unwrap();
  const unsigned ub = static_cast<unsigned>(nb), mt = static_cast<unsigned>(max_tiles);
  if (2 * max_tiles * nb >= 640) {
    LaunchKernel(dim3(mt, 2, ub), 256, device).enable_pdl(true)(stage_kernel<1>, a);
  } else {
    LaunchKernel(dim3(2 * mt, 2, ub), 256, device).enable_pdl(true)(stage_kernel<2>, a);
  }
  static const bool smem_ready = [] {
    RuntimeDeviceCheck(cudaFuncSetAttribute(
        attn_kernel<kHand>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    return true;
  }();
  (void)smem_ready;
  const unsigned nqb = static_cast<unsigned>((max_q + QBT - 1) / QBT);
  LaunchKernel(dim3(ub, 2, nqb * a.splits), 128 * (NWG + 1), device, kSmemBytes)
      .enable_pdl(true)(attn_kernel<kHand>, a);
  if (a.splits > 1) LaunchKernel(dim3(a.total), 512, device).enable_pdl(true)(combine_kernel, a, nb);
}

}  // namespace muse_spark_prefill_attn
}  // namespace sglang
