/**
 * \brief Muse Spark prefill attention on Hopper (sm_90a): one request's extend chunk over the paged FP8 KV cache.
 *
 * Head shape per rank (TP8): 16 query heads, 2 KV heads, head_dim 64; causal, optional sliding window. Same precision
 * as SGLang's FA3 FP8 path: the query is the FP8 E4M3 tensor FA3 receives, K/V are read from the FP8 cache, S = Q K^T
 * and O = P V run as FP8 wgmma with fp32 accumulation, P = 2^(s*c - m*c + 8) is rounded to E4M3 (FA3's Max_offset 8),
 * the softmax is the exact online softmax over every key in range, and the output is O / l in BF16 (the caller applies
 * the output norm and gate as with FA3). The denominator l is summed in fp32 on the CUDA cores from the fp32 P, as FA3
 * does.
 *
 * Three launches: stage (the request's attended keys into contiguous 128-key K / V tiles), attention (per 24-token
 * query block and KV head, three consumer warpgroups fed through a 4-stage ring) and, when the key range is split, a
 * combine of the fp32 partials.
 *
 * Provenance: ported from vjeux/okc-2026 muse_prefill_layer.py (https://github.com/vjeux/okc-2026, commit f35a41e,
 * Apache-2.0): attn_prep2_kernel / attn_prep_kernel, attn_fwd_kernel variants 8 (sliding) and 43 (full: pipelined
 * QK(t) / P.V(t-1) with the exp2 turns taken round-robin by the warpgroups), attn_combine2_kernel, and the split rule.
 * Changes (team c0dn): one request per launch with its cache length read from FA3's cache_seqlens (the new tokens
 * included) and the page table's own row stride; the fused output RMSNorm * sigmoid(gate) epilogue removed (the
 * kernel writes O / l as FA3 does); stream-K, L2 prefetch, gate prefetch and the unused variants removed; the softmax
 * denominator summed in fp32 on the CUDA cores (FA3's method) instead of through the P.V MMA's ones row.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace muse_hpa {

#define HPA_DEVI __device__ __forceinline__

constexpr int NK = 128;
constexpr int TILE_K = NK * 64;
constexpr int VROWS = 72;
constexpr int TILE_V = VROWS * NK;
constexpr int STAGE = TILE_K + TILE_V;
constexpr int ASTAGES = 4;
constexpr int NWG = 3;
constexpr int QBT = 8 * NWG;
constexpr int SMEM_BYTES = 1024 + 1024 + 4096 * NWG + ASTAGES * STAGE;
constexpr int RR_HAND = 24;
constexpr float POFF = 8.f;

HPA_DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
HPA_DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
HPA_DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nHPA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra HPA_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
HPA_DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}
HPA_DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
HPA_DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
HPA_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
HPA_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
HPA_DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
HPA_DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
HPA_DEVI void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
HPA_DEVI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
HPA_DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

HPA_DEVI uint64_t desc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
HPA_DEVI uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

#define HPA_W4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define HPA_W16(i) HPA_W4(i), HPA_W4(i + 4), HPA_W4(i + 8), HPA_W4(i + 12)
HPA_DEVI void wgmma_fp8_ss_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : HPA_W16(0), HPA_W16(16), HPA_W16(32), HPA_W16(48)
    : "l"(da), "l"(db), "r"(scale_d));
}
HPA_DEVI void wgmma_fp8_rs_n72(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : HPA_W16(0), HPA_W16(16), HPA_W4(32)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
#undef HPA_W16
#undef HPA_W4

template <int N>
HPA_DEVI void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N>
HPA_DEVI void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}
HPA_DEVI uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
HPA_DEVI float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

struct Args {
  const uint8_t* q;
  const uint8_t* kt;
  const uint8_t* vt;
  const int* cache_len;
  __nv_bfloat16* out;
  float* ws;
  int L, window, ntk, nqb, nsplit;
  int zero;
  float c;
  float v_scale;
};

__global__ void __launch_bounds__(256) stage_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                    const int* __restrict__ page_table, int page,
                                                    const int* __restrict__ cache_len, int L, int window, int ntk,
                                                    uint8_t* __restrict__ kt, uint8_t* __restrict__ vt) {
  pdl_wait();
  pdl_trigger();
  const int tile = blockIdx.x;
  const int len = cache_len[0];
  const int first = window ? max(0, len - L - window + 1) : 0;
  const int nk = len - first;
  if (tile * NK >= nk) return;
  constexpr int VP = 68;
  __shared__ __align__(16) uint8_t vs[2][NK * VP];
  for (int i = threadIdx.x; i < NK * 8; i += 256) {
    const int r = i >> 3, c8 = i & 7, h = c8 >> 2, c = c8 & 3;
    const int j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < nk) {
      const int pos = first + j;
      const long row = (long)page_table[pos / page] * page + pos % page;
      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c8 * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c8 * 16);
    }
    uint8_t* ko = kt + ((size_t)h * ntk + tile) * TILE_K;
    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs[h] + r * VP + c * 16);
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
  {
    const int h = threadIdx.x >> 7, dg = (threadIdx.x >> 3) & 15, cc = threadIdx.x & 7;
    const int d0 = 4 * dg;
    const int kb = (cc >> 1) * 32 + (cc & 1) * 16;
    uint32_t w[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs[h] + (kb + 2 * q) * VP + d0);
      const uint32_t a0 = r0[0], a1 = r0[VP / 4], a2 = r0[8 * VP / 4], a3 = r0[9 * VP / 4];
      const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
      const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
      w[0][q] = __byte_perm(t0, t1, 0x5410);
      w[1][q] = __byte_perm(t0, t1, 0x7632);
      w[2][q] = __byte_perm(t2, t3, 0x5410);
      w[3][q] = __byte_perm(t2, t3, 0x7632);
    }
    uint8_t* vo = vt + ((size_t)h * ntk + tile) * TILE_V;
#pragma unroll
    for (int dd = 0; dd < 4; ++dd) {
      const int d = d0 + dd;
      *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);
    }
    if (threadIdx.x < 128) {
      const int hh = threadIdx.x >> 6, dr = 64 + ((threadIdx.x >> 3) & 7), c2 = threadIdx.x & 7;
      const uint32_t one = dr == 64 ? 0x38383838u : 0u;
      uint8_t* vo2 = vt + ((size_t)hh * ntk + tile) * TILE_V;
      *reinterpret_cast<uint4*>(vo2 + dr * 128 + ((c2 ^ (dr & 7)) << 4)) = make_uint4(one, one, one, one);
    }
  }
}

struct State {
  float o[36];
  float mA, mB;
  float lA, lB;
};
struct Ctx {
  const Args& p;
  uint8_t* qs;
  uint8_t* ring;
  uint32_t bars;
  int wg, lane, t4;
  int kmaxA, kmaxB, kminA, kminB, nk, q_first, q_last, t_begin, t_end;
};

HPA_DEVI int stage_of(const Ctx& cx, int t) { return (t - cx.t_begin) % ASTAGES; }
HPA_DEVI uint32_t phase_of(const Ctx& cx, int t) { return ((t - cx.t_begin) / ASTAGES) & 1; }

HPA_DEVI void issue_qk(const Ctx& cx, float* sacc, int stage) {
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  const uint64_t dk = desc_sw64(smem_u32(cx.ring + stage * STAGE));
  fence_f<64>(sacc);
  wg_fence();
  wgmma_fp8_ss_n128(sacc, dq, dk, cx.p.zero);
  wgmma_fp8_ss_n128(sacc, dq + 2, dk + 2, 1);
  wg_commit();
  fence_f<64>(sacc);
}
HPA_DEVI void issue_pv(const Ctx& cx, float* o, uint32_t (&pa)[4][4], int stage) {
  const uint64_t dv = desc_sw128(smem_u32(cx.ring + stage * STAGE + TILE_K));
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);
  wg_commit();
  fence_f<36>(o);
}
HPA_DEVI void release_stage(const Ctx& cx, int stage) {
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * stage);
}
HPA_DEVI bool tile_needs_mask(const Ctx& cx, int k0) {
  const int L = cx.p.L, nk = cx.nk;
  return (k0 + NK - 1 > nk - L + cx.q_first) || (cx.p.window && k0 < nk - L + cx.q_last - cx.p.window + 1);
}
HPA_DEVI void mask_tile(const Ctx& cx, float* sacc, int k0) {
#pragma unroll
  for (int i = 0; i < 64; ++i) {
    const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
    const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
    if (bad) sacc[i] = -INFINITY;
  }
}
template <bool kVote>
HPA_DEVI void tile_max(const Ctx& cx, State& st, const float* sacc, float& offA, float& offB, float& scA, float& scB) {
#define HPA_MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(HPA_MX4(0), HPA_MX4(8)), a1 = fmaxf(HPA_MX4(16), HPA_MX4(24));
  const float a2 = fmaxf(HPA_MX4(32), HPA_MX4(40)), a3 = fmaxf(HPA_MX4(48), HPA_MX4(56));
  const float b0 = fmaxf(HPA_MX4(2), HPA_MX4(10)), b1 = fmaxf(HPA_MX4(18), HPA_MX4(26));
  const float b2 = fmaxf(HPA_MX4(34), HPA_MX4(42)), b3 = fmaxf(HPA_MX4(50), HPA_MX4(58));
#undef HPA_MX4
  const float c = cx.p.c;
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  scA = 1.f;
  scB = 1.f;
  if (!kVote || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    const float nmA = fmaxf(st.mA, tmA), nmB = fmaxf(st.mB, tmB);
    scA = ex2((st.mA - nmA) * c);
    scB = ex2((st.mB - nmB) * c);
    st.mA = nmA;
    st.mB = nmB;
  }
  offA = st.mA * c - POFF;
  offB = st.mB * c - POFF;
}
HPA_DEVI void add_row_sums(State& st, const float* sacc, float scA, float scB) {
  float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
  for (int jj = 0; jj < 16; jj += 2) {
    a0 += sacc[4 * jj] + sacc[4 * jj + 1];
    b0 += sacc[4 * jj + 2] + sacc[4 * jj + 3];
    a1 += sacc[4 * jj + 4] + sacc[4 * jj + 5];
    b1 += sacc[4 * jj + 6] + sacc[4 * jj + 7];
  }
  st.lA = fmaf(st.lA, scA, a0 + a1);
  st.lB = fmaf(st.lB, scB, b0 + b1);
}
HPA_DEVI void pack_p(const float* sacc, uint32_t (&pa)[4][4]) {
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = sacc + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
HPA_DEVI void rescale_o(State& st, float scA, float scB) {
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
    }
  }
}

HPA_DEVI void step_plain(const Ctx& cx, State& st, float* sacc, int t) {
  const int scu = stage_of(cx, t);
  mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));
  issue_qk(cx, sacc, scu);
  wg_wait<0>();
  const int k0 = t * NK;
  if (tile_needs_mask(cx, k0)) mask_tile(cx, sacc, k0);
  float offA, offB, scA, scB;
  tile_max<false>(cx, st, sacc, offA, offB, scA, scB);
  const float c = cx.p.c;
#pragma unroll
  for (int i = 0; i < 64; ++i) sacc[i] = ex2(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  add_row_sums(st, sacc, scA, scB);
  uint32_t pa[4][4];
  pack_p(sacc, pa);
  rescale_o(st, scA, scB);
  issue_pv(cx, st.o, pa, scu);
  wg_wait<0>();
  release_stage(cx, scu);
}

template <bool MASK>
HPA_DEVI void softmax_rr(const Ctx& cx, State& st, float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  if constexpr (MASK) mask_tile(cx, sacc, k0);
  float offA, offB;
  tile_max<true>(cx, st, sacc, offA, offB, scA, scB);
  const float c = cx.p.c;
  named_bar_sync(4 + cx.wg, 256);
  fence_f<64>(sacc);
#pragma unroll
  for (int i = 0; i < RR_HAND; ++i) sacc[i] = ex2(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  fence_f<RR_HAND>(sacc);
  named_bar_arrive(4 + (cx.wg + 1 == NWG ? 0 : cx.wg + 1), 256);
#pragma unroll
  for (int i = RR_HAND; i < 64; ++i) sacc[i] = ex2(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  add_row_sums(st, sacc, scA, scB);
  pack_p(sacc, pa);
}
HPA_DEVI void softmax_tile(const Ctx& cx, State& st, float* sacc, int t, uint32_t (&pa)[4][4], float& scA, float& scB) {
  const int k0 = t * NK;
  if (tile_needs_mask(cx, k0)) softmax_rr<true>(cx, st, sacc, k0, pa, scA, scB);
  else softmax_rr<false>(cx, st, sacc, k0, pa, scA, scB);
}
HPA_DEVI void pipe_step(const Ctx& cx, State& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  const int s = stage_of(cx, t), sp = stage_of(cx, t - 1);
  mbar_wait(cx.bars + 8 * s, phase_of(cx, t));
  issue_qk(cx, sacc, s);
  issue_pv(cx, st.o, pin, sp);
  wg_wait<1>();
  float scA, scB;
  softmax_tile(cx, st, sacc, t, pout, scA, scB);
  wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}
HPA_DEVI void pipe_last(const Ctx& cx, State& st, uint32_t (&pin)[4][4]) {
  const int sl = stage_of(cx, cx.t_end);
  issue_pv(cx, st.o, pin, sl);
  wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sl);
}
HPA_DEVI void run_pipe(const Ctx& cx, State& st, float* sacc) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = stage_of(cx, tb);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, sacc, s);
    wg_wait<0>();
    float scA, scB;
    softmax_tile(cx, st, sacc, tb, p0, scA, scB);
  }
  int t = tb + 1;
  for (; t + 1 <= te; t += 2) {
    pipe_step(cx, st, sacc, t, p0, p1);
    pipe_step(cx, st, sacc, t + 1, p1, p0);
  }
  if (t <= te) {
    pipe_step(cx, st, sacc, t, p0, p1);
    pipe_last(cx, st, p1);
  } else {
    pipe_last(cx, st, p0);
  }
}

template <bool kPipe>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_kernel(const __grid_constant__ Args p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  pdl_trigger();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 4096 * NWG;
  const int qb = p.nqb - 1 - blockIdx.x;
  const int h = blockIdx.y & 1, split = blockIdx.y >> 1;
  const int L = p.L;
  const int len = p.cache_len[0];
  const int first = p.window ? max(0, len - L - p.window + 1) : 0;
  const int nk = len - first;
  const int q_first = qb * QBT;
  const int q_last = min(q_first + QBT - 1, L - 1);
  const int kmax_last = nk - L + q_last;
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  int t_begin = kmin_first / NK, t_end = kmax_last / NK;
  if (p.nsplit > 1) {
    const int per = (t_end - t_begin + p.nsplit) / p.nsplit;
    const int tb = t_begin + split * per;
    t_end = min(t_end, tb + per - 1);
    t_begin = tb;
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < ASTAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      pdl_wait();
      const uint8_t* kt = p.kt + (size_t)h * p.ntk * TILE_K;
      const uint8_t* vt = p.vt + (size_t)h * p.ntk * TILE_V;
      int s = 0;
      uint32_t ph = 0;
      for (int t = t_begin; t <= t_end; ++t) {
        mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        mbar_expect_tx(full, STAGE);
        const uint32_t dst = smem_u32(ring + s * STAGE);
        bulk_g2s(dst, kt + (size_t)t * TILE_K, TILE_K, full);
        bulk_g2s(dst + TILE_K, vt + (size_t)t * TILE_V, TILE_V, full);
        if (++s == ASTAGES) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {
    const int r = i >> 2, c = i & 3;
    const int tok = q_first + (r >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) v = *reinterpret_cast<const uint4*>(p.q + ((size_t)tok * 16 + 8 * h + (r & 7)) * 64 + c * 16);
    *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_bar_sync(1, 128 * NWG);
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  State st;
#pragma unroll
  for (int i = 0; i < 36; ++i) st.o[i] = 0.f;
  st.mA = -1e30f;
  st.mB = -1e30f;
  st.lA = 0.f;
  st.lB = 0.f;
  const Ctx cx{p, qs, ring, bars, wg, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, q_first, q_last, t_begin, t_end};
  float s0[64];
  if constexpr (kPipe) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);
    run_pipe(cx, st, s0);
  } else {
    for (int t = t_begin; t <= t_end; ++t) step_plain(cx, st, s0, t);
  }
  const float* o = st.o;
  float lA = st.lA, lB = st.lB;
  lA += __shfl_xor_sync(0xffffffffu, lA, 1);
  lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1);
  lB += __shfl_xor_sync(0xffffffffu, lB, 2);
  const int head = 8 * h + g;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = half ? tokB : tokA;
    if (tok >= L) continue;
    if (p.nsplit > 1) {
      float* wp = p.ws + (((size_t)split * L + tok) * 16 + head) * 66;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);
      if (t4 == 0) {
        wp[64] = half ? st.mB : st.mA;
        wp[65] = half ? lB : lA;
      }
    } else {
      const float l = half ? lB : lA;
      const float inv = l > 0.f ? p.v_scale / l : 0.f;
      __nv_bfloat16* op = p.out + ((size_t)tok * 16 + head) * 64;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * jj + 2 * t4) =
            __floats2bfloat162_rn(o[4 * jj + 2 * half] * inv, o[4 * jj + 2 * half + 1] * inv);
    }
  }
#endif
}

__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ ws, int nsplit, int L, float c,
                                                      float v_scale, __nv_bfloat16* __restrict__ out) {
  pdl_wait();
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= L * 16) return;
  float M = -1e30f;
  for (int s = 0; s < nsplit; ++s) {
    const float* wp = ws + ((size_t)s * L * 16 + row) * 66;
    if (wp[65] != 0.f) M = fmaxf(M, wp[64]);
  }
  float o0 = 0.f, o1 = 0.f, l = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    const float* wp = ws + ((size_t)s * L * 16 + row) * 66;
    const float ls = wp[65];
    if (ls != 0.f) {
      const float sc = ex2((wp[64] - M) * c);
      const float2 v = *reinterpret_cast<const float2*>(wp + 2 * lane);
      o0 += sc * v.x;
      o1 += sc * v.y;
      l += sc * ls;
    }
  }
  const float inv = l > 0.f ? v_scale / l : 0.f;
  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * inv, o1 * inv);
}

}

namespace sglang {

struct MuseSparkHopperPrefillAttn {
  static auto smem_bytes() -> int { return muse_hpa::SMEM_BYTES + 1024; }
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView cache_len,
      const tvm::ffi::TensorView kt,
      const tvm::ffi::TensorView vt,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView out,
      int64_t page,
      int64_t window,
      int64_t ntk,
      int64_t nsplit,
      bool pipe,
      double c,
      double v_scale) {
    using namespace host;
    auto Lq = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({Lq, 16, 64}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
    TensorMatcher({Lq, 16, 64}).with_dtype<bf16_t>().with_device(device).verify(out);
    auto R = SymbolicSize{"cache_rows"};
    TensorMatcher({R, 2, 64}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache).verify(v_cache);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(cache_len);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({2 * ntk * muse_hpa::TILE_K}).with_dtype<uint8_t>().with_device(device).verify(kt);
    TensorMatcher({2 * ntk * muse_hpa::TILE_V}).with_dtype<uint8_t>().with_device(device).verify(vt);
    const int L = static_cast<int>(Lq.unwrap());
    RuntimeCheck(L >= 1 && ntk >= 1 && page >= 1 && nsplit >= 1 && nsplit <= 16);
    if (nsplit > 1) {
      TensorMatcher({nsplit * L * 16 * 66}).with_dtype<fp32_t>().with_device(device).verify(ws);
    }
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    muse_hpa::Args a{};
    a.q = static_cast<const uint8_t*>(q.data_ptr());
    a.kt = static_cast<const uint8_t*>(kt.data_ptr());
    a.vt = static_cast<const uint8_t*>(vt.data_ptr());
    a.cache_len = static_cast<const int*>(cache_len.data_ptr());
    a.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    a.ws = nsplit > 1 ? static_cast<float*>(ws.data_ptr()) : nullptr;
    a.L = L;
    a.window = static_cast<int>(window);
    a.ntk = static_cast<int>(ntk);
    a.nqb = (L + muse_hpa::QBT - 1) / muse_hpa::QBT;
    a.nsplit = static_cast<int>(nsplit);
    a.zero = 0;
    a.c = static_cast<float>(c);
    a.v_scale = static_cast<float>(v_scale);
    LaunchKernel(dim3(static_cast<unsigned>(ntk)), 256, stream)(
        muse_hpa::stage_kernel,
        static_cast<const uint8_t*>(k_cache.data_ptr()),
        static_cast<const uint8_t*>(v_cache.data_ptr()),
        static_cast<const int*>(page_table.data_ptr()),
        static_cast<int>(page),
        a.cache_len,
        L,
        a.window,
        a.ntk,
        static_cast<uint8_t*>(kt.data_ptr()),
        static_cast<uint8_t*>(vt.data_ptr()));
    const int smem = smem_bytes();
    static const bool attr_set = [smem] {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(muse_hpa::attn_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(muse_hpa::attn_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      return true;
    }();
    (void)attr_set;
    const dim3 grid(static_cast<unsigned>(a.nqb), static_cast<unsigned>(2 * nsplit));
    if (pipe) {
      LaunchKernel(grid, 128 * (muse_hpa::NWG + 1), stream, smem).enable_pdl(true)(muse_hpa::attn_kernel<true>, a);
    } else {
      LaunchKernel(grid, 128 * (muse_hpa::NWG + 1), stream, smem).enable_pdl(true)(muse_hpa::attn_kernel<false>, a);
    }
    if (nsplit > 1) {
      LaunchKernel(dim3(static_cast<unsigned>((L * 16 + 7) / 8)), 256, stream)
          .enable_pdl(true)(muse_hpa::combine_kernel, a.ws, a.nsplit, L, a.c, a.v_scale, a.out);
    }
  }
};

}
