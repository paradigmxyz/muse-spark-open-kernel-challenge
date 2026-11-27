# okc: problem=muse_attention_decode
"""Attention package (board_pkg/attn, Oct 29): our newest attention, from decode_layer K23b + r185, on this board.

The kernels and their dispatch (`_attention`) are K23b + r185's attention section, copied byte for byte
(muse_decode_layer/candidates/r185/dl_k23b_r185.py) except the two extension names, one launch choice
(PKG_PACED_D16S) and one bound (PKG_FLAT_MIN_B). The per-shape choices below that differ from the layer's were measured
on this board, paired, on the judge's H200 (the overrides after the section; judge check 65b5c264de1044dd):

- decode 1 sliding: slide2_one_pdl<1, 8, true> (r112 a35, r154 owner-only K/V staging, r168 triggers, r176 loads);
- decode 1 full: full_dec_fused<1, 3, true, true> + full_combine_wide (r112, r167 residency cap);
- decode 16 sliding: VJX's decode instance, 8 splits (the layer runs K16's paced slide_decode there, which shares DRAM
  with its qkv GEMM; here VJX reads 8.96 us against slide_decode's 10.34);
- decode 16 full: prepare_full + full_dec + full_combine_fixed<24> (K16's chain, 89.98 against full_flat's 90.66 us);
- decode 32 full: prepare_full + full_flat<3, true, true> + flat_combine (r135 FLAT, r157 parts, r166 L2 discard of
  consumed scratch, r185 F16 queries: f16(bf16(q)), exact and finer than E4M3);
- decode 32 sliding, verify 16 / 32 sliding (and decode 16 sliding): the attention derived from vjeux/okc-2026
  (Apache-2.0; the notice and the numbered list of our changes are in VJX_CUDA_SRC, the license text in
  VJX_APACHE_LICENSE_2_0): a deterministic slot merge instead of FP32 atomics, the FA3 offset instead of LAZYMAX,
  IEEE division, no fast-math (r161 / r164 / r167); verify 32 at one CTA per SM;
- verify 1 sliding: slide2_one_pdl<8, 8, false>;
- verify 1 / 16 / 32 full: prepare_full + full_verify_native + r60 combines, with r172's split table and per-SM ticket
  at B 2-64, as a PDL chain (prepare -> fvn -> combine) at verify 1, 16 and 32.

Shapes the section does not cover run SGLang's modules (attn_v35a's fallback). Precision: K / V stay E4M3 and are
written as SGLang writes them; queries are E4M3 (as FA3) or F16 of their BF16 value; statistics are FP32; merges
use no float atomics; nothing derived from an input is kept between calls (workspaces are fully overwritten scratch,
counters return to zero within each call).
"""

import threading
import time as _time

import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch.utils.cpp_extension import load_inline

ROPE_THETA = 500_000.0  # the sliding layers' RoPE base: the key of VJX's frequency table (as in the layer)

ATTN_CUDA_SRC = r"""
constexpr bool R177_S = true, R177_P = true, R177_L = false;
// r185: full_flat's F16 queries (prepare_full<.., QF16> / full_flat<.., QF16>, picked by the q buffer's dtype)
constexpr bool R185_QF16 = true;
// board_pkg/attn: decode 16 sliding's paced old-window loads (slide_decode ARM 4: r147's pacing + r168's trigger)
// share DRAM with the layer's qkv GEMM. On this board nothing runs beside the attention and the pacing only delays
// the loads (judge check f7f12e7c8af8455a: d16s 12.81 us, the row 10.14 us on the unpaced instance), so B = 16
// takes the unpaced slide_decode<1, 8, 4, 1> as every other batch does.
constexpr bool PKG_PACED_D16S = false;

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdint.h>

namespace {
namespace cg = cooperative_groups;
using bf16 = __nv_bfloat16;
constexpr int D = 64, G = 8, LOCAL_STRIDE = 68, P_SHIFT = 8;

__device__ __forceinline__ float exp2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
template<int W> __device__ __forceinline__ float sum_group(float x) {
  #pragma unroll
  for (int s = W / 2; s; s >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, s);
  return x;
}
template<int W> __device__ __forceinline__ float max_group(float x) {
  #pragma unroll
  for (int s = W / 2; s; s >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, s));
  return x;
}
__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void rope_sincos(float angle, float* sn, float* cs) {
  // Accurate Cody-Waite reduction before the SFUs. Calling __sincosf on
  // the unreduced 80K position loses phase accuracy; calling sincosf pays
  // for polynomial evaluation. The SFUs receive a small reduced argument.
  if (fabsf(angle) > 4194304.f) {
    sincosf(angle, sn, cs);
    return;
  }
  const int quadrant = __float2int_rn(angle * 0.63661977236758134308f);
  const float q = float(quadrant);
  float r = fmaf(q, -1.57079625129699707031f, angle);
  r = fmaf(q, -7.54978941586159635335e-8f, r);
  r = fmaf(q, -5.39030252995776476554e-15f, r);
  float s, c;
  __sincosf(r, &s, &c);
  switch (quadrant & 3) {
    case 0: *sn = s;  *cs = c;  break;
    case 1: *sn = c;  *cs = -s; break;
    case 2: *sn = -s; *cs = -c; break;
    default: *sn = -c; *cs = s;
  }
}
// Hopper RN E4M3 conversion; finite overflow saturates to +/-448.
// This differs from NOSAT only when |x| >= 464 (or infinity).
__device__ __forceinline__ uint8_t fp8(float x) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(packed) : "f"(x));
  return uint8_t(packed);
}
__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ uint32_t f16_pair(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// The E4M3 bytes 0-1 (lo) or 2-3 (hi) of x to an FP16 pair, exactly.
__device__ __forceinline__ uint32_t fp8x2_f16_lo(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo; }" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t fp8x2_f16_hi(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, hi; }" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(a), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
// r166 (C): drop a consumed scratch line from L2 without its DRAM write-back (discard.global.L2: the 128 bytes read
// back indeterminate until written again; every call rewrites its partials before reading them). Values unchanged.
__device__ __forceinline__ void r166_discard(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}
__device__ __forceinline__ float2 load2(const float* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
               : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float4 load4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
// Each group of eight rows XORs its 16-byte sectors. A QK or PV warp then
// reads 32 distinct shared banks with two packed BF16 scalars per lane.
__device__ __forceinline__ int tile_at(int row, int col, int stride) {
  return row * stride + (col ^ ((row & 7) * 8));
}

// One warp handles a complete output row. Stats are loaded together and
// held in registers. Two splits share a warp, with one float4 gather/lane,
// rather than four splits and eight separate scalar gathers/lane.
__device__ __forceinline__ void finish_warp(const float* partial, const float* stats,
    const bf16* qkv, bf16* out, float vscale, int row, int hq, int hkv,
    int splits, int xstride) {
  const int lane = threadIdx.x & 31, d = (lane & 15) * 4;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  float2 st0 = make_float2(-INFINITY, 0.f), st1 = st0;
  if (lane < splits) st0 = load2(st + lane * 2);
  if (lane + 32 < splits) st1 = load2(st + (lane + 32) * 2);
  const float m = max_group<32>(fmaxf(st0.x, st1.x));
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  float denom = 0.f;
  #pragma unroll 4
  for (int base = 0; base < splits; base += 2) {
    const int s = base + lane / 16;
    const float ms = __shfl_sync(0xffffffffu, base < 32 ? st0.x : st1.x, s & 31);
    const float ls = __shfl_sync(0xffffffffu, base < 32 ? st0.y : st1.y, s & 31);
    const float w = s < splits && ls > 0.f ? exp2_fast(ms - m) : 0.f;
    // The last, odd split is masked before its partial pointer is read.
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (s < splits) v = load4(pv + s * D + d);
    a.x = fmaf(w, v.x, a.x); a.y = fmaf(w, v.y, a.y);
    a.z = fmaf(w, v.z, a.z); a.w = fmaf(w, v.w, a.w);
    denom = fmaf(w, ls, denom);
  }
  a.x += __shfl_xor_sync(0xffffffffu, a.x, 16);
  a.y += __shfl_xor_sync(0xffffffffu, a.y, 16);
  a.z += __shfl_xor_sync(0xffffffffu, a.z, 16);
  a.w += __shfl_xor_sync(0xffffffffu, a.w, 16);
  denom += __shfl_xor_sync(0xffffffffu, denom, 16);
  const float scale = vscale / denom;
  a.x = round_bf16(a.x * scale); a.y = round_bf16(a.y * scale);
  a.z = round_bf16(a.z * scale); a.w = round_bf16(a.w * scale);
  const float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
  const float inv = rsqrtf(sum_group<16>(sq) * (1.f / D) + 1e-5f);
  const bf16* gate = qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D;
  if (lane < 16) {
    const bf16* g = gate + d;
    bf16* dst = out + int64_t(row) * D + d;
    dst[0] = __float2bfloat16_rn(a.x * inv / (1.f + __expf(-__bfloat162float(g[0]))));
    dst[1] = __float2bfloat16_rn(a.y * inv / (1.f + __expf(-__bfloat162float(g[1]))));
    dst[2] = __float2bfloat16_rn(a.z * inv / (1.f + __expf(-__bfloat162float(g[2]))));
    dst[3] = __float2bfloat16_rn(a.w * inv / (1.f + __expf(-__bfloat162float(g[3]))));
  }
}

__device__ __forceinline__ void mma_fp8(float (&c)[4], const uint32_t (&a)[4],
                                          uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Decode's upper eight rows are padding. Do not retain their dead QK/PV
// accumulators across tiles; two temporary output registers are sufficient.
template<int ROWS> __device__ __forceinline__ void full_qk(
    float (&c)[2 * ROWS], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (ROWS == 2) {
    mma_fp8(c, a, b0, b1);
  } else {
    float pad0 = 0.f, pad1 = 0.f;
    asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(pad0), "+f"(pad1)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}

template<int ROWS> __device__ __forceinline__ void full_pv16(
    float (&c)[2 * ROWS], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (ROWS == 2) {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    float pad0 = 0.f, pad1 = 0.f;
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(pad0), "+f"(pad1)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

// Eight adjacent lanes issue the eight 16-byte sectors of each 128-byte
// two-head row. Four independent arrivals track the asynchronous ring.
__device__ __forceinline__ int pair_at(int row, int col) {
  return row * (2 * D) + (col ^ ((row & 7) * 16));
}

__device__ __forceinline__ void init_arrival(uint64_t* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  asm volatile("mbarrier.init.shared.b64 [%0], 256;" :: "r"(a) : "memory");
}
__device__ __forceinline__ void copy_arrive(uint64_t* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  // One deferred arrival per thread, after that thread's preceding copies.
  // noinc consumes one of the 256 arrivals set by init_arrival.
  asm volatile("cp.async.mbarrier.arrive.noinc.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void wait_arrival(uint64_t* p, unsigned phase) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  unsigned ready;
  do {
    asm volatile("{ .reg .pred done; "
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%1], %2; "
                 "selp.u32 %0, 1, 0, done; }"
                 : "=r"(ready) : "r"(a), "r"(phase) : "memory");
  } while (!ready);
}
// r148 S2: TGV mailbox helpers (shared by slide2_one_pdl and slide_decode).
__device__ __forceinline__ uint32_t r148_su(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void r148_init(uint64_t* m, int bytes) {
  uint32_t b = r148_su(m);
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void r148_push(float* slot, int dst, uint64_t* mbx, float v0, float v1, float mm, float ll, int lane) {
  uint32_t rem, mb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(r148_su(slot)), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mb) : "r"(r148_su(mbx)), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + lane * 4), "f"(v0), "r"(mb) : "memory");
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + (lane + 32) * 4), "f"(v1), "r"(mb) : "memory");
  if (lane == 0) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + D * 4), "f"(mm), "r"(mb) : "memory");
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rem + (D + 1) * 4), "f"(ll), "r"(mb) : "memory");
  }
}
__device__ __forceinline__ void r148_wait(uint64_t* mbox) {
  uint32_t b = r148_su(mbox), ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
  if (!ok) {
    uint64_t t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
      if (ok) break;
      uint64_t now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      if (now - t0 > 20000000ull) __trap();
    } while (!ok);
  }
}

template<int L, int N, int R> struct FullShared {
  static constexpr int RING = R;
  union alignas(128) Arena {
    struct Tiles {
      alignas(16) uint8_t k[RING][N][2 * D];
      // One more V slot than K: tile u + RING's V lands in tile u - 1's slot, which the barrier after tile u's
      // QK has retired, while tile u's own V is still being read by its PV.
      alignas(16) uint8_t v[RING + 1][N][2 * D];
    } tiles;
    float local[8][16][LOCAL_STRIDE];
  } arena;
  // Verify's persistent Q fragments live here, freeing eight registers.
  // Lane-contiguous fragment storage has no shared-bank conflicts.
  alignas(16) uint32_t qfrag[L == 8 ? 8 : 1][2][4][32];
  alignas(8) uint64_t ready[RING];
  float meta[8][16][2];
  // Page-table entries, 2 * RING tiles ahead of use: each tile's entries ride an earlier tile's arrival barrier,
  // so a gather never waits on a dependent page-table load (claude's change to codex's v2).
  alignas(16) int idx[2 * RING][N];
  // Fused preparation (decode): the new token's FP8 K and V rows of this KV-head pair, staged by the CTA whose
  // keys include the new position.
  alignas(16) uint8_t nk[2][D];
  alignas(16) uint8_t nv[2][D];
};

__device__ __forceinline__ void copy4(void* dst, const void* src, bool valid) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(a), "l"(src), "r"(valid ? 4 : 0) : "memory");
}

// The page-table entry of each key of tile u (keys begin .. begin + N - 1) into idx slot u % (2 RING).
template<int L, int N, int PAGE, int R>
__device__ __forceinline__ void full_idx(FullShared<L, N, R>& sh, int u, const int* pt, int begin, int end, int page) {
  constexpr int IR = 2 * FullShared<L, N, R>::RING;
  for (int t = threadIdx.x; t < N; t += blockDim.x) {
    const int p = begin + t;
    const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
    copy4(&sh.idx[u % IR][t], pt + e, p < end);
  }
}

template<int L, int N, int PAGE, int R>
__device__ __forceinline__ void full_gather(FullShared<L, N, R>& sh, int slot, int u,
    const uint8_t* kc, const uint8_t* vc, const int* pt,
    int begin, int end, int hkv, int pair, int page) {
  constexpr int RING = FullShared<L, N, R>::RING, IR = 2 * RING;
  const int tid = threadIdx.x, lane = tid & 31;
  // Tile u + RING's page-table entries, on this tile's arrival barrier (issued before copy_arrive below).
  full_idx<L, N, PAGE, R>(sh, u + RING, pt, begin + RING * N, end, page);
  #pragma unroll
  for (int t = tid / 8; t < N; t += 32) {
    const int p = begin + t, sector = lane & 7, col = sector * 16;
    const bool valid = p < end;
    const int entry = sh.idx[u % IR][t];
    int row;
    if constexpr (PAGE == 1) row = entry;
    else if constexpr (PAGE == 64) row = entry * 64 + (p & 63);
    else row = entry * page + p % page;
    const int64_t off = (int64_t(row) * hkv + pair * 2) * D + col;
    copy16(&sh.arena.tiles.k[slot][0][0] + pair_at(t, col), kc + off, valid);
    copy16(&sh.arena.tiles.v[u % (RING + 1)][0][0] + pair_at(t, col), vc + off, valid);
  }
  // mbarrier completion replaces the per-tile cp.async.wait + CTA barrier.
  // No commit_group is needed: cp.async.mbarrier.arrive tracks these copies.
  copy_arrive(sh.ready + slot);
}

// FUSE (decode only): the preparation runs inside: each CTA forms its own FP8 query fragments from qkv (QK-norm,
// BF16 rounding, E4M3: prepare_full's arithmetic), and the CTA whose keys include the new position forms the new
// token's K/V rows, stores them to the cache, and places them into its gathered tile (the gather may have read the
// slot before the store), so no separate prep launch precedes the split.
template<int L, int N, int PAGE, int R, bool FUSE, bool PDL = false>
__global__ __launch_bounds__(256, L == 1 ? 3 : 2) void full_split(
    const uint8_t* __restrict__ q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page,
    // qkv is not __restrict__: with PDL its producer (the qkv projection) is still running when this grid starts,
    // so its reads after the wait must take the coherent path, never the read-only (.nc) one.
    int table_stride, float sm_scale, const bf16* qkv, const int64_t* __restrict__ loc,
    const float* __restrict__ vsc, int xstride) {
  static_assert(!FUSE || L == 1, "fused preparation is decode-only");
  static_assert(N == 32 || (N == 64 && L == 1), "32-key tiles, or 64 at decode");
  constexpr int PARTS = L == 1 ? 2 : 1, COLPARTS = L == 1 ? 2 : 1;
  constexpr int KN = N / PARTS, SN = KN / 8, NC = 8 / COLPARTS;
  constexpr int ROWS = L == 1 ? 1 : 2, RING = FullShared<L, N, R>::RING;
  extern __shared__ __align__(128) uint8_t storage[];
  FullShared<L, N, R>& sh = *reinterpret_cast<FullShared<L, N, R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = warp / 4, qr = L == 1 ? 0 : (warp % 4) * 16;
  const int key0 = L == 1 ? ((warp % 4) / COLPARTS) * KN : 0;
  const int column0 = L == 1 ? (warp % COLPARTS) * (D / COLPARTS) : 0;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N;
  const int end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < RING) init_arrival(sh.ready + tid);
  for (int i = tid; i < RING * N; i += blockDim.x) {
    const int p = begin + i;
    const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
    sh.idx[(i / N) % (2 * RING)][i % N] = p < end ? pt[e] : 0;
  }
  // r71: one complete OLD tile per CTA. A tile containing the new slot stays post-wait.
  bool early = false;
  if constexpr (PDL) {
    __syncthreads();  // publish page entries and mbarrier initialization before cp.async arrives
    early = begin + N <= min(end, len - 1);
    if (early)
      full_gather<L, N, PAGE, R>(sh, 0, 0, kc, vc, pt, begin, end, hkv, pair, page);
    cudaGridDependencySynchronize();
  }
  int query_pos[ROWS];
  uint32_t qfrag[2][4] = {};
  #pragma unroll
  for (int rr = 0; rr < ROWS; ++rr) {
    const int j = qr / G + rr, head = (pair * 2 + kh) * G + lane / 4;
    query_pos[rr] = int(positions[int64_t(b) * L + j]);
    if constexpr (FUSE) {
      // Lane (g, t) needs dimensions z*16 + 4t .. +3 of its head; the head's 64 dimensions span its 4 lanes.
      const bf16* src = qkv + (int64_t(b) * L + j) * xstride + head * D + (lane & 3) * 4;
      float x[16], sq = 0.f;
      #pragma unroll
      for (int z = 0; z < 4; ++z) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + z * 16);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        x[z * 4] = __low2float(lo); x[z * 4 + 1] = __high2float(lo);
        x[z * 4 + 2] = __low2float(hi); x[z * 4 + 3] = __high2float(hi);
        #pragma unroll
        for (int e = 0; e < 4; ++e) sq = fmaf(x[z * 4 + e], x[z * 4 + e], sq);
      }
      const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
      #pragma unroll
      for (int z = 0; z < 4; ++z) {
        uint32_t packed = 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) packed |= uint32_t(fp8(round_bf16(x[z * 4 + e] * inv))) << (8 * e);
        qfrag[z / 2][(z % 2) * 2 + rr] = packed;
      }
    } else {
      const uint8_t* src = q + ((int64_t(b) * L + j) * hq + head) * D;
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const int d = kb * 32 + (lane & 3) * 4;
        if constexpr (L == 8) {
          sh.qfrag[warp][kb][rr][lane] = *reinterpret_cast<const uint32_t*>(src + d);
          sh.qfrag[warp][kb][2 + rr][lane] = *reinterpret_cast<const uint32_t*>(src + d + 16);
        } else {
          qfrag[kb][rr] = *reinterpret_cast<const uint32_t*>(src + d);
          qfrag[kb][2 + rr] = *reinterpret_cast<const uint32_t*>(src + d + 16);
        }
      }
    }
  }
  // The new token (decode: position query_pos[0]) belongs to exactly one split of this request.
  const int p_new = query_pos[0];
  const bool owner = FUSE && p_new >= begin && p_new < end;
  if (owner && warp < 4) {
    // Warps 0-1: K of the pair's two heads (QK-norm, BF16, / k scale); warps 2-3: V (/ v scale).
    const int h = warp & 1, kvh = pair * 2 + h;
    const int64_t tok = int64_t(b) * L;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
        qkv + tok * xstride + (hq + (warp < 2 ? 0 : hkv) + kvh) * D + 2 * lane);
    float a = __low2float(x2), c = __high2float(x2);
    uint16_t packed;
    if (warp < 2) {
      const float inv = rsqrtf(sum_group<32>(a * a + c * c) * (1.f / D) + 1e-5f);
      const float ki = 1.f / *ks;
      packed = uint16_t(fp8(round_bf16(a * inv) * ki)) | (uint16_t(fp8(round_bf16(c * inv) * ki)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nk[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(kc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    } else {
      const float vi = 1.f / *vsc;
      packed = uint16_t(fp8(a * vi)) | (uint16_t(fp8(c * vi)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nv[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(vc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    }
  }
  // Initializes arrival objects and publishes Q (and the staged new rows); the only startup barrier.
  __syncthreads();
  float maxima[ROWS], sums[ROWS] = {};
  #pragma unroll
  for (int rr = 0; rr < ROWS; ++rr) maxima[rr] = -INFINITY;
  float acc[NC][2 * ROWS] = {};
  #pragma unroll
  for (int s = 0; s < RING; ++s)
    if (begin + s * N < end && !(PDL && early && s == 0))
      full_gather<L, N, PAGE, R>(sh, s, s, kc, vc, pt, begin + s * N, end, hkv, pair, page);
  for (int base = begin, tile = 0; base < end; base += N, ++tile) {
    const int slot = tile % RING, vslot = tile % (RING + 1);
    wait_arrival(sh.ready + slot, unsigned((tile / RING) & 1));
    if (owner && p_new >= base && p_new < base + N) {  // uniform: place the new token's rows into this tile
      if (tid < 16) {
        const int t = p_new - base, h = (tid >> 2) & 1, c = tid & 3;
        uint8_t* dst = tid < 8 ? &sh.arena.tiles.k[slot][0][0] : &sh.arena.tiles.v[vslot][0][0];
        const uint8_t* src = tid < 8 ? &sh.nk[h][c * 16] : &sh.nv[h][c * 16];
        *reinterpret_cast<uint4*>(dst + pair_at(t, h * D + c * 16)) = *reinterpret_cast<const uint4*>(src);
      }
      __syncthreads();
    }
    float scores[SN][2 * ROWS] = {};
    // kb outside nb shortens the live Q fragment to four registers.
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t qa[4];
      #pragma unroll
      for (int f = 0; f < 4; ++f) {
        if constexpr (L == 8) qa[f] = sh.qfrag[warp][kb][f][lane];
        else qa[f] = qfrag[kb][f];
      }
      #pragma unroll
      for (int nb = 0; nb < SN; ++nb) {
        const int t = key0 + nb * 8 + lane / 4;
        const int col = kh * D + kb * 32 + (lane & 3) * 4;
        const uint8_t* k = &sh.arena.tiles.k[slot][0][0];
        const uint32_t k0 = *reinterpret_cast<const uint32_t*>(k + pair_at(t, col));
        const uint32_t k1 = *reinterpret_cast<const uint32_t*>(k + pair_at(t, col + 16));
        full_qk<ROWS>(scores[nb], qa, k0, k1);
      }
    }
    // One CTA rendezvous per tile: this tile's K and the preceding tile's V
    // (retired by its PV) can be overwritten by the gather for tile + RING.
    __syncthreads();
    if (base + RING * N < end)
      full_gather<L, N, PAGE, R>(sh, slot, tile + RING, kc, vc, pt, base + RING * N, end, hkv, pair, page);
    #pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < SN; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + key0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= query_pos[rr] ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = maxima[rr] != -INFINITY ? exp2_fast(maxima[rr] - m) : 0.f;
      // The FP16 weights carry 2^8 (P_SHIFT), keeping weights down to 2^-22 of the running maximum normal;
      // the CTA combine removes it. The denominators stay unscaled.
      const float mp = (m == -INFINITY ? 0.f : m) - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < SN; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      if constexpr (L == 1 && N == 64)
        sums[rr] = fmaf(alpha, sums[rr], total);
      else
        sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < NC; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    const uint8_t* vt = &sh.arena.tiles.v[vslot][0][0];
    #pragma unroll
    for (int kb = 0; kb < KN / 16; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (ROWS == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
      // One ldmatrix.x4.trans per two 16-dimension chunks: lanes 0..15 address keys 0..15 of the first chunk,
      // lanes 16..31 of the second. Viewing dimension pairs as 16-bit elements, the transpose hands lane
      // (g, t) keys 2t, 2t+1 (r0) and 2t+8, 2t+9 (r1) of dimensions 2g, 2g+1. Permuting the bytes gives the
      // keys of dimension 2g (even) and of 2g+1 (odd): lane column n of the even MMA is dimension 2n of the
      // chunk and of the odd MMA dimension 2n+1.
      const int t = key0 + kb * 16 + (lane & 15);
      #pragma unroll
      for (int cc = 0; cc < NC / 4; ++cc) {
        const int chunk = kh * 4 + column0 / 16 + cc * 2 + (lane >> 4);
        uint32_t r[4];
        ldsm_x4_trans(r, vt + pair_at(t, chunk * 16));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
          const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
          full_pv16<ROWS>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
          full_pv16<ROWS>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
        }
      }
    }
  }
  // Every prefetched valid tile has been waited on and consumed. This
  // barrier retires final PV before reusing the arena for CTA reduction.
  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < ROWS; ++rr) {
    const int r = lane / 4 + rr * 8;
    #pragma unroll
    for (int c = 0; c < NC / 2; ++c) {
      const int d = column0 + c * 16 + (lane & 3) * 4;
      sh.arena.local[warp][r][d] = acc[2 * c][rr * 2];
      sh.arena.local[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
      sh.arena.local[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
      sh.arena.local[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
    }
    float denom = sums[rr];
    if constexpr (L == 1 && N == 64)
      denom = sum_group<4>(denom) * (1.f / (1 << P_SHIFT));
    if ((lane & 3) == 0) {
      sh.meta[warp][r][0] = maxima[rr];
      sh.meta[warp][r][1] = denom;
    }
  }
  __syncthreads();
  for (int r = warp; r < 2 * L * G; r += 8) {
    const int h = r / (L * G), lr = r % (L * G);
    const int w0 = h * 4 + (L == 1 ? 0 : lr / 16), sr = lr % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int p = 0; p < PARTS; ++p) m = fmaxf(m, sh.meta[w0 + p * COLPARTS][sr][0]);
    float a0 = 0.f, a1 = 0.f, denom = 0.f;
    #pragma unroll
    for (int p = 0; p < PARTS; ++p) {
      const int w = w0 + p * COLPARTS;
      const float ls = sh.meta[w][sr][1];
      const float weight = ls > 0.f ? exp2_fast(sh.meta[w][sr][0] - m) : 0.f;
      a0 = fmaf(weight, sh.arena.local[w][sr][lane], a0);
      a1 = fmaf(weight, sh.arena.local[w + COLPARTS - 1][sr][lane + 32], a1);
      denom = fmaf(weight, ls, denom);
    }
    const int row = (b * L + lr / G) * hq + (pair * 2 + h) * G + lr % G;
    const int64_t off = (int64_t(row) * splits + split) * D;
    partial[off + lane] = a0 * (1.f / (1 << P_SHIFT));
    partial[off + lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      stats[(int64_t(row) * splits + split) * 2] = m;
      stats[(int64_t(row) * splits + split) * 2 + 1] = denom;
    }
  }
}

// r41 decode (L = 1, 64-key tiles, B >= 16): each warp owns 16 keys of its KV head's tile and all 64 output
// dimensions, so no two warps repeat a QK or a softmax. Both products put 16 of their own rows in the MMA M dimension:
// S^T = K Q^T (16 keys x 8 heads, FP16 m16n8k16: Hopper's FP8 mma.sync is a software sequence that converts Q again
// every tile) and O^T += V^T P^T (16 dimensions x 8 heads), so no query row is padding and no accumulator is dead.
// movmatrix turns P^T's C layout into the B layout. Lane (g, t) holds heads 2t and 2t + 1 in S^T, P^T and O^T alike,
// so the softmax state never crosses lanes inside the loop. The reference maximum moves lazily: only when a scaled
// score exceeds it by more than TAU (FP16 P <= 2^(P_SHIFT + TAU)), which is exact because every weight, sum and
// partial of a warp uses the same reference.
__device__ __forceinline__ void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movm_trans(uint32_t x) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(x));
  return d;
}
// Row g of an eight-key group reads key perm(g): lanes 2p and 2p + 1 then read keys p and p + 4, whose 16-byte chunks
// lie in opposite halves of the pair_at swizzle, so a quarter-warp's 128-bit loads touch eight distinct bank groups.
__device__ __forceinline__ int dec_perm(int g) { return ((g & 1) << 2) | (g >> 1); }

// The decode gather for exactly 256 threads and 64-key tiles: thread (t0 = tid / 8, sector) copies keys t0 and t0 + 32.
// Its two page-table entries were loaded into registers one tile earlier (dec_entry), so no shared index ring and no
// dependent load precede the copies, and the four copies issue back to back. A V address is its K address plus
// vdelta = vc - kc.
template<int PAGE>
__device__ __forceinline__ int dec_entry(const int* pt, int p, int end, int page) {
  const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
  return p < end ? __ldg(pt + e) : 0;
}
template<int PAGE>
__device__ __forceinline__ int dec_row(int entry, int p, int page) {
  if constexpr (PAGE == 1) return entry;
  else if constexpr (PAGE == 64) return entry * 64 + (p & 63);
  else return entry * page + p % page;
}
template<int PAGE, int R>
__device__ __forceinline__ void dec_gather(FullShared<1, 64, R>& sh, int kslot, int vslot, int e0, int e1,
    const uint8_t* kbase, int64_t vdelta, int p0, int end, int rstride, int page, int soff) {
  const int p1 = p0 + 32;
  const uint8_t* k0 = kbase + int64_t(dec_row<PAGE>(e0, p0, page)) * rstride;
  const uint8_t* k1 = kbase + int64_t(dec_row<PAGE>(e1, p1, page)) * rstride;
  uint8_t* kd = &sh.arena.tiles.k[kslot][0][0] + soff;
  uint8_t* vd = &sh.arena.tiles.v[vslot][0][0] + soff;
  copy16(kd, k0, p0 < end);
  copy16(vd, k0 + vdelta, p0 < end);
  copy16(kd + 32 * 2 * D, k1, p1 < end);
  copy16(vd + 32 * 2 * D, k1 + vdelta, p1 < end);
  copy_arrive(sh.ready + kslot);
}

template<int PAGE, int R, bool PDL = false>
__global__ __launch_bounds__(256, 3) void full_dec(
    const uint8_t* q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page, int table_stride, float sm_scale) {
  constexpr int L = 1, N = 64, RING = R;
  constexpr float TAU = 7.f;
  extern __shared__ __align__(128) uint8_t storage[];
  FullShared<L, N, R>& sh = *reinterpret_cast<FullShared<L, N, R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, g = lane >> 2, t4 = lane & 3;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = warp / 4, key0 = (warp % 4) * 16;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N;
  const int end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < RING) init_arrival(sh.ready + tid);
  // v27c: one complete OLD 64-key tile per CTA before the wait (generalizes r71
  // v71b's 32-key early tile). Tiles containing new positions stay post-wait.
  bool dec_early = false;
  if constexpr (PDL) {
    __syncthreads();  // publish mbarrier init before cp.async arrives
    dec_early = begin + N <= min(end, len - 1);
  }
  const int query_pos = int(positions[b]);
  // Q^T B fragments of four k16 steps. Step j pairs lane t's dimensions 16t + 4j, +1 (k = 2t, 2t + 1) and
  // 16t + 4j + 2, +3 (k = 2t + 8, 2t + 9); the K A fragments below use the same pairing.

  int e0, e1;  // page-table entries of keys t0 and t0 + 32 of the next tile to gather
  // Gather constants: this thread's 16-byte sector of the pair's 128-byte rows, and its shared offset. The bases are
  // opaque so that each copy address is one IMAD.WIDE.
  const int gcol = (tid & 7) * 16, soff = pair_at(tid >> 3, gcol), rstride = hkv * D, t0 = tid >> 3;
  const uint8_t* kbase = kc + pair * 2 * D + gcol;
  const int64_t vdelta = vc - kc;
  asm("" : "+l"(kbase));
  // ptn walks this thread's page-table entries (page 1: key p's entry is pt[p]); it points at key t0 of the next tile
  // whose entries are loaded.
  const int* ptn = pt + begin + t0;
  if constexpr (PDL) {
    if (dec_early) {
      int pe0, pe1;
      if constexpr (PAGE == 1) {
        pe0 = __ldg(ptn); pe1 = __ldg(ptn + 32);
      } else {
        pe0 = dec_entry<PAGE>(pt, begin + t0, end, page);
        pe1 = dec_entry<PAGE>(pt, begin + t0 + 32, end, page);
      }
      dec_gather<PAGE, R>(sh, 0, 0, pe0, pe1, kbase, vdelta, begin + t0, end, rstride, page, soff);
    }
    cudaGridDependencySynchronize();  // v27c: prepare lands; Q reads after
  }
  uint32_t qb[4][2];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(q + (int64_t(b) * hq + (pair * 2 + kh) * G + g) * D + t4 * 16);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      qb[j][0] = fp8x2_f16_lo(w[j]);
      qb[j][1] = fp8x2_f16_hi(w[j]);
    }
  }
  __syncthreads();
  {
    int pe[RING + 1][2];
    #pragma unroll
    for (int s = 0; s <= RING; ++s) {
      if constexpr (PAGE == 1) {
        pe[s][0] = begin + s * N + t0 < end ? __ldg(ptn + s * N) : 0;
        pe[s][1] = begin + s * N + t0 + 32 < end ? __ldg(ptn + s * N + 32) : 0;
      } else {
        pe[s][0] = dec_entry<PAGE>(pt, begin + s * N + t0, end, page);
        pe[s][1] = dec_entry<PAGE>(pt, begin + s * N + t0 + 32, end, page);
      }
    }
    #pragma unroll
    for (int s = 0; s < RING; ++s)
      if (begin + s * N < end && !(PDL && dec_early && s == 0))
        dec_gather<PAGE, R>(sh, s, s, pe[s][0], pe[s][1], kbase, vdelta, begin + s * N + t0, end, rstride, page, soff);
    e0 = pe[RING][0]; e1 = pe[RING][1];
    ptn += (RING + 1) * N;
  }
  // S^T rows g and g + 8 are keys key0 + perm(g) and key0 + 8 + perm(g); ldmatrix lane l supplies key
  // key0 + 8 * ((l >> 3) & 1) + perm(l & 7), so P^T's k index and V^T's k index name the same keys.
  const int kr0 = key0 + dec_perm(g), kr1 = kr0 + 8, kcol = kh * D + t4 * 16;
  const int vrow = key0 + ((lane >> 3) & 1) * 8 + dec_perm(lane & 7);
  float acc[4][4] = {};
  float mref0 = -INFINITY, mref1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
  // P_SHIFT - reference, +inf until the warp's first valid key (any valid score then takes the slow path).
  float bias0 = INFINITY, bias1 = INFINITY;
  // Ring positions: K slot (and its arrival object) and parity of this tile, V slot of this tile and of tile + RING.
  int slot = 0, vslot = 0, gvslot = RING % (RING + 1);
  unsigned phase = 0;
  for (int base = begin; base < end; base += N) {
    wait_arrival(sh.ready + slot, phase);
    const uint8_t* kt = &sh.arena.tiles.k[slot][0][0];
    const uint4 k0 = *reinterpret_cast<const uint4*>(kt + pair_at(kr0, kcol));
    const uint4 k1 = *reinterpret_cast<const uint4*>(kt + pair_at(kr1, kcol));
    float s[4] = {};
    {
      const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        mma_f16(s, fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]), fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]),
                qb[j][0], qb[j][1]);
    }
    // One CTA rendezvous per tile: this tile's K and the preceding tile's V are retired.
    __syncthreads();
    if (base + RING * N < end) {
      const int q0 = base + (RING + 1) * N + t0;
      int n0, n1;
      if constexpr (PAGE == 1) {
        n0 = q0 < end ? __ldg(ptn) : 0;
        n1 = q0 + 32 < end ? __ldg(ptn + 32) : 0;
        ptn += N;
      } else {
        n0 = dec_entry<PAGE>(pt, q0, end, page);
        n1 = dec_entry<PAGE>(pt, q0 + 32, end, page);
      }
      dec_gather<PAGE, R>(sh, slot, gvslot, e0, e1, kbase, vdelta, base + RING * N + t0, end, rstride, page, soff);
      e0 = n0; e1 = n1;
    }
    float x0 = fmaf(s[0], scale, bias0), x1 = fmaf(s[1], scale, bias1);
    float x2 = fmaf(s[2], scale, bias0), x3 = fmaf(s[3], scale, bias1);
    if (base + N > end || base + N - 1 > query_pos) {  // uniform: the tile holding the final key
      if (base + kr0 >= end || base + kr0 > query_pos) { s[0] = s[1] = -INFINITY; x0 = x1 = -INFINITY; }
      if (base + kr1 >= end || base + kr1 > query_pos) { s[2] = s[3] = -INFINITY; x2 = x3 = -INFINITY; }
    }
    if (__any_sync(0xffffffffu, fmaxf(fmaxf(x0, x2), fmaxf(x1, x3)) > float(P_SHIFT) + TAU)) {
      // Rare: a new reference. The eight lanes of equal t hold all 16 keys of heads 2t and 2t + 1.
      float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]);
      #pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
      }
      const float n0 = fmaxf(mref0, m0 * scale), n1 = fmaxf(mref1, m1 * scale);
      const float a0 = mref0 == -INFINITY ? 0.f : exp2_fast(mref0 - n0);
      const float a1 = mref1 == -INFINITY ? 0.f : exp2_fast(mref1 - n1);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[c][0] *= a0; acc[c][2] *= a0;
        acc[c][1] *= a1; acc[c][3] *= a1;
      }
      sum0 *= a0; sum1 *= a1;
      mref0 = n0; mref1 = n1;
      bias0 = n0 == -INFINITY ? INFINITY : float(P_SHIFT) - n0;
      bias1 = n1 == -INFINITY ? INFINITY : float(P_SHIFT) - n1;
      x0 = s[0] == -INFINITY ? -INFINITY : fmaf(s[0], scale, bias0);
      x1 = s[1] == -INFINITY ? -INFINITY : fmaf(s[1], scale, bias1);
      x2 = s[2] == -INFINITY ? -INFINITY : fmaf(s[2], scale, bias0);
      x3 = s[3] == -INFINITY ? -INFINITY : fmaf(s[3], scale, bias1);
    }
    const float p0 = exp2_fast(x0), p1 = exp2_fast(x1), p2 = exp2_fast(x2), p3 = exp2_fast(x3);
    sum0 += p0 + p2; sum1 += p1 + p3;
    const uint32_t b0 = movm_trans(f16_pair(p0, p1)), b1 = movm_trans(f16_pair(p2, p3));
    const uint8_t* vt = &sh.arena.tiles.v[vslot][0][0];
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      // Lanes 0-15 address 16-dimension chunk 2cc of head kh, lanes 16-31 chunk 2cc + 1 (see full_split's PV).
      uint32_t r[4];
      ldsm_x4_trans(r, vt + pair_at(vrow, (kh * 4 + cc * 2 + (lane >> 4)) * 16));
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
        const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
        // V^T rows g / g + 8 are dimensions 2g / 2g + 1 of the chunk.
        mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o), fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
      }
    }
    if (++slot == RING) { slot = 0; phase ^= 1u; }
    if (++vslot == RING + 1) vslot = 0;
    if (++gvslot == RING + 1) gvslot = 0;
  }
  // Every prefetched valid tile has been waited on and consumed; the arena becomes the CTA reduction buffer.
  __syncthreads();
  #pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
  }
  // O^T chunk c: lane (g, t) holds O[2t][16c + 2g], O[2t + 1][16c + 2g], O[2t][16c + 2g + 1], O[2t + 1][16c + 2g + 1].
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4][c * 16 + 2 * g]) = make_float2(acc[c][0], acc[c][2]);
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4 + 1][c * 16 + 2 * g]) = make_float2(acc[c][1], acc[c][3]);
  }
  if (g == 0) {
    sh.meta[warp][2 * t4][0] = mref0;
    sh.meta[warp][2 * t4][1] = sum0 * (1.f / (1 << P_SHIFT));
    sh.meta[warp][2 * t4 + 1][0] = mref1;
    sh.meta[warp][2 * t4 + 1][1] = sum1 * (1.f / (1 << P_SHIFT));
  }
  __syncthreads();
  // Join the four key quarters of each head once (row r: KV head r / 8, query head r % 8).
  for (int r = warp; r < 2 * G; r += 8) {
    const int h = r / G, lr = r % G, w0 = h * 4;
    float m = -INFINITY;
    #pragma unroll
    for (int p = 0; p < 4; ++p) m = fmaxf(m, sh.meta[w0 + p][lr][0]);
    float a0 = 0.f, a1 = 0.f, denom = 0.f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ls = sh.meta[w0 + p][lr][1];
      const float weight = ls > 0.f ? exp2_fast(sh.meta[w0 + p][lr][0] - m) : 0.f;
      a0 = fmaf(weight, sh.arena.local[w0 + p][lr][lane], a0);
      a1 = fmaf(weight, sh.arena.local[w0 + p][lr][lane + 32], a1);
      denom = fmaf(weight, ls, denom);
    }
    const int row = b * hq + (pair * 2 + h) * G + lr;
    const int64_t off = (int64_t(row) * splits + split) * D;
    partial[off + lane] = a0 * (1.f / (1 << P_SHIFT));
    partial[off + lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      stats[(int64_t(row) * splits + split) * 2] = m;
      stats[(int64_t(row) * splits + split) * 2 + 1] = denom;
    }
  }
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();  // v27c: the combine waits on this
}

// r112 (a31 = a2's v28c, attention board): decode-1 full attention at page 1 with full_split FUSE's preparation
// (Q norm / BF16 / E4M3 formed in-kernel; the owning split forms, stores and places the new K / V rows) on full_dec's
// 64-key tiles, R = 3. Comments that repeat full_dec's above are omitted.
template<int PAGE, int R, bool PDL = false, bool FUSE = false>
__global__ __launch_bounds__(256, 3) void full_dec_fused(
    const uint8_t* q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page, int table_stride, float sm_scale,
    const bf16* qkv = nullptr, const int64_t* loc = nullptr, const float* vsc = nullptr, int xstride = 0) {
  constexpr int L = 1, N = 64, RING = R, EARLY = 1;
  constexpr float TAU = 7.f;
  extern __shared__ __align__(128) uint8_t storage[];
  FullShared<L, N, R>& sh = *reinterpret_cast<FullShared<L, N, R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, g = lane >> 2, t4 = lane & 3;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = warp / 4, key0 = (warp % 4) * 16;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N;
  const int end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < RING) init_arrival(sh.ready + tid);
  __syncthreads();  // r112: publish mbarrier init before cp.async arrives (the ring starts before the wait)
  const int query_pos = int(positions[b]);

  int e0, e1;
  const int gcol = (tid & 7) * 16, soff = pair_at(tid >> 3, gcol), rstride = hkv * D, t0 = tid >> 3;
  const uint8_t* kbase = kc + pair * 2 * D + gcol;
  const int64_t vdelta = vc - kc;
  asm("" : "+l"(kbase));
  const int* ptn = pt + begin + t0;
  // r112: the ring's page entries and its complete OLD tiles (r71's rule: every key < len - 1; at most EARLY) before
  // the wait, the rest of the ring right after it, ahead of the fused preparation.
  int pe[RING + 1][2];
  #pragma unroll
  for (int s = 0; s <= RING; ++s) {
    if constexpr (PAGE == 1) {
      pe[s][0] = begin + s * N + t0 < end ? __ldg(ptn + s * N) : 0;
      pe[s][1] = begin + s * N + t0 + 32 < end ? __ldg(ptn + s * N + 32) : 0;
    } else {
      pe[s][0] = dec_entry<PAGE>(pt, begin + s * N + t0, end, page);
      pe[s][1] = dec_entry<PAGE>(pt, begin + s * N + t0 + 32, end, page);
    }
  }
  #pragma unroll
  for (int s = 0; s < EARLY; ++s)
    if (PDL && begin + (s + 1) * N <= min(end, len - 1))
      dec_gather<PAGE, R>(sh, s, s, pe[s][0], pe[s][1], kbase, vdelta, begin + s * N + t0, end, rstride, page, soff);
  if constexpr (PDL) cudaGridDependencySynchronize();  // Q and the new rows read after
  #pragma unroll
  for (int s = 0; s < RING; ++s)
    if (begin + s * N < end && !(PDL && s < EARLY && begin + (s + 1) * N <= min(end, len - 1)))
      dec_gather<PAGE, R>(sh, s, s, pe[s][0], pe[s][1], kbase, vdelta, begin + s * N + t0, end, rstride, page, soff);
  e0 = pe[RING][0]; e1 = pe[RING][1];
  ptn += (RING + 1) * N;
    if constexpr (FUSE) {
      if ((warp & 3) == 0) {
      const bf16* src = qkv + int64_t(b) * xstride + ((pair * 2 + kh) * G + g) * D + t4 * 4;
      float x[16], sq = 0.f;
      #pragma unroll
      for (int z = 0; z < 4; ++z) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + z * 16);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        x[z * 4] = __low2float(lo); x[z * 4 + 1] = __high2float(lo);
        x[z * 4 + 2] = __low2float(hi); x[z * 4 + 3] = __high2float(hi);
        #pragma unroll
        for (int e = 0; e < 4; ++e) sq = fmaf(x[z * 4 + e], x[z * 4 + e], sq);
      }
      const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
      #pragma unroll
      for (int z = 0; z < 4; ++z) {
        uint32_t packed = 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) packed |= uint32_t(fp8(round_bf16(x[z * 4 + e] * inv))) << (8 * e);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sh.qfrag) +
          (kh * G + g) * D + z * 16 + t4 * 4) = packed;
      }
      }
    }
  const bool owner = FUSE && query_pos >= begin && query_pos < end;
  if (owner && warp < 4) {
    // Warps 0-1: K of the pair's two heads (QK-norm, BF16, / k scale); warps 2-3: V (/ v scale).
    const int h = warp & 1, kvh = pair * 2 + h;
    const int64_t tok = int64_t(b);
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
        qkv + tok * xstride + (hq + (warp < 2 ? 0 : hkv) + kvh) * D + 2 * lane);
    float a = __low2float(x2), c = __high2float(x2);
    uint16_t packed;
    if (warp < 2) {
      const float inv = rsqrtf(sum_group<32>(a * a + c * c) * (1.f / D) + 1e-5f);
      const float ki = 1.f / *ks;
      packed = uint16_t(fp8(round_bf16(a * inv) * ki)) | (uint16_t(fp8(round_bf16(c * inv) * ki)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nk[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(kc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    } else {
      const float vi = 1.f / *vsc;
      packed = uint16_t(fp8(a * vi)) | (uint16_t(fp8(c * vi)) << 8);
      *reinterpret_cast<uint16_t*>(&sh.nv[h][2 * lane]) = packed;
      *reinterpret_cast<uint16_t*>(vc + (loc[tok] * hkv + kvh) * D + 2 * lane) = packed;
    }
  }
  if constexpr (FUSE) __syncthreads();  // Q, owner rows and arrival objects are published
  uint32_t qb[4][2];
  {
    const uint8_t* qs = FUSE ? reinterpret_cast<const uint8_t*>(sh.qfrag) + (kh * G + g) * D :
      q + (int64_t(b) * hq + (pair * 2 + kh) * G + g) * D;
    const uint4 raw = *reinterpret_cast<const uint4*>(qs + t4 * 16);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      qb[j][0] = fp8x2_f16_lo(w[j]);
      qb[j][1] = fp8x2_f16_hi(w[j]);
    }
  }
  const int kr0 = key0 + dec_perm(g), kr1 = kr0 + 8, kcol = kh * D + t4 * 16;
  const int vrow = key0 + ((lane >> 3) & 1) * 8 + dec_perm(lane & 7);
  float acc[4][4] = {};
  float mref0 = -INFINITY, mref1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
  float bias0 = INFINITY, bias1 = INFINITY;
  int slot = 0, vslot = 0, gvslot = RING % (RING + 1);
  unsigned phase = 0;
  for (int base = begin; base < end; base += N) {
    wait_arrival(sh.ready + slot, phase);
    if (owner && query_pos >= base && query_pos < base + N) {  // uniform: place the new token's rows into this tile
      if (tid < 16) {
        const int t = query_pos - base, h = (tid >> 2) & 1, c = tid & 3;
        uint8_t* dst = tid < 8 ? &sh.arena.tiles.k[slot][0][0] : &sh.arena.tiles.v[vslot][0][0];
        const uint8_t* src = tid < 8 ? &sh.nk[h][c * 16] : &sh.nv[h][c * 16];
        *reinterpret_cast<uint4*>(dst + pair_at(t, h * D + c * 16)) = *reinterpret_cast<const uint4*>(src);
      }
      __syncthreads();
    }
    const uint8_t* kt = &sh.arena.tiles.k[slot][0][0];
    const uint4 k0 = *reinterpret_cast<const uint4*>(kt + pair_at(kr0, kcol));
    const uint4 k1 = *reinterpret_cast<const uint4*>(kt + pair_at(kr1, kcol));
    float s[4] = {};
    {
      const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        mma_f16(s, fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]), fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]),
                qb[j][0], qb[j][1]);
    }
    __syncthreads();
    if (base + RING * N < end) {
      const int q0 = base + (RING + 1) * N + t0;
      int n0, n1;
      if constexpr (PAGE == 1) {
        n0 = q0 < end ? __ldg(ptn) : 0;
        n1 = q0 + 32 < end ? __ldg(ptn + 32) : 0;
        ptn += N;
      } else {
        n0 = dec_entry<PAGE>(pt, q0, end, page);
        n1 = dec_entry<PAGE>(pt, q0 + 32, end, page);
      }
      dec_gather<PAGE, R>(sh, slot, gvslot, e0, e1, kbase, vdelta, base + RING * N + t0, end, rstride, page, soff);
      e0 = n0; e1 = n1;
    }
    float x0 = fmaf(s[0], scale, bias0), x1 = fmaf(s[1], scale, bias1);
    float x2 = fmaf(s[2], scale, bias0), x3 = fmaf(s[3], scale, bias1);
    if (base + N > end || base + N - 1 > query_pos) {
      if (base + kr0 >= end || base + kr0 > query_pos) { s[0] = s[1] = -INFINITY; x0 = x1 = -INFINITY; }
      if (base + kr1 >= end || base + kr1 > query_pos) { s[2] = s[3] = -INFINITY; x2 = x3 = -INFINITY; }
    }
    if (__any_sync(0xffffffffu, fmaxf(fmaxf(x0, x2), fmaxf(x1, x3)) > float(P_SHIFT) + TAU)) {
      float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]);
      #pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
      }
      const float n0 = fmaxf(mref0, m0 * scale), n1 = fmaxf(mref1, m1 * scale);
      const float a0 = mref0 == -INFINITY ? 0.f : exp2_fast(mref0 - n0);
      const float a1 = mref1 == -INFINITY ? 0.f : exp2_fast(mref1 - n1);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[c][0] *= a0; acc[c][2] *= a0;
        acc[c][1] *= a1; acc[c][3] *= a1;
      }
      sum0 *= a0; sum1 *= a1;
      mref0 = n0; mref1 = n1;
      bias0 = n0 == -INFINITY ? INFINITY : float(P_SHIFT) - n0;
      bias1 = n1 == -INFINITY ? INFINITY : float(P_SHIFT) - n1;
      x0 = s[0] == -INFINITY ? -INFINITY : fmaf(s[0], scale, bias0);
      x1 = s[1] == -INFINITY ? -INFINITY : fmaf(s[1], scale, bias1);
      x2 = s[2] == -INFINITY ? -INFINITY : fmaf(s[2], scale, bias0);
      x3 = s[3] == -INFINITY ? -INFINITY : fmaf(s[3], scale, bias1);
    }
    const float p0 = exp2_fast(x0), p1 = exp2_fast(x1), p2 = exp2_fast(x2), p3 = exp2_fast(x3);
    sum0 += p0 + p2; sum1 += p1 + p3;
    const uint32_t b0 = movm_trans(f16_pair(p0, p1)), b1 = movm_trans(f16_pair(p2, p3));
    const uint8_t* vt = &sh.arena.tiles.v[vslot][0][0];
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      uint32_t r[4];
      ldsm_x4_trans(r, vt + pair_at(vrow, (kh * 4 + cc * 2 + (lane >> 4)) * 16));
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
        const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
        mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o), fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
      }
    }
    if (++slot == RING) { slot = 0; phase ^= 1u; }
    if (++vslot == RING + 1) vslot = 0;
    if (++gvslot == RING + 1) gvslot = 0;
  }
  __syncthreads();
  #pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
  }
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4][c * 16 + 2 * g]) = make_float2(acc[c][0], acc[c][2]);
    *reinterpret_cast<float2*>(&sh.arena.local[warp][2 * t4 + 1][c * 16 + 2 * g]) = make_float2(acc[c][1], acc[c][3]);
  }
  if (g == 0) {
    sh.meta[warp][2 * t4][0] = mref0;
    sh.meta[warp][2 * t4][1] = sum0 * (1.f / (1 << P_SHIFT));
    sh.meta[warp][2 * t4 + 1][0] = mref1;
    sh.meta[warp][2 * t4 + 1][1] = sum1 * (1.f / (1 << P_SHIFT));
  }
  __syncthreads();
  for (int r = warp; r < 2 * G; r += 8) {
    const int h = r / G, lr = r % G, w0 = h * 4;
    float m = -INFINITY;
    #pragma unroll
    for (int p = 0; p < 4; ++p) m = fmaxf(m, sh.meta[w0 + p][lr][0]);
    float a0 = 0.f, a1 = 0.f, denom = 0.f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float ls = sh.meta[w0 + p][lr][1];
      const float weight = ls > 0.f ? exp2_fast(sh.meta[w0 + p][lr][0] - m) : 0.f;
      a0 = fmaf(weight, sh.arena.local[w0 + p][lr][lane], a0);
      a1 = fmaf(weight, sh.arena.local[w0 + p][lr][lane + 32], a1);
      denom = fmaf(weight, ls, denom);
    }
    const int row = b * hq + (pair * 2 + h) * G + lr;
    const int64_t off = (int64_t(row) * splits + split) * D;
    partial[off + lane] = a0 * (1.f / (1 << P_SHIFT));
    partial[off + lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      stats[(int64_t(row) * splits + split) * 2] = m;
      stats[(int64_t(row) * splits + split) * 2 + 1] = denom;
    }
  }
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
}

// Full verify: decode's 128-byte gather ring, WGMMA QK, register-only MMA PV.
// At iteration t, QK(t) is pending while the warps consume P(t-1)/V(t-1).
// A CTA rendezvous then retires K(t) and V(t-1) before refilling their slots.
template<int R> struct VerifySharedV3 {
  static constexpr int N = 64;
  struct alignas(1024) Tiles {
    uint8_t k[R][N][2 * D];
    uint8_t v[R + 1][N][2 * D];
  } tiles;
  alignas(8) uint64_t ready[R];
  alignas(16) int idx[2 * R][N];
};
static_assert(sizeof(VerifySharedV3<3>) == 58 * 1024, "verify v3 three-stage layout");
static_assert(sizeof(VerifySharedV3<4>) == 75 * 1024, "verify v3 four-stage layout");

template<int PAGE, int R>
__device__ __forceinline__ void verify_v3_idx(VerifySharedV3<R>& sh, int u,
    const int* pt, int begin, int end, int page) {
  constexpr int N = VerifySharedV3<R>::N;
  if (threadIdx.x < N) {
    const int p = begin + threadIdx.x;
    const int e = PAGE == 1 ? p : PAGE == 64 ? (p >> 6) : p / page;
    copy4(&sh.idx[u % (2 * R)][threadIdx.x], pt + e, p < end);
  }
}

template<int PAGE, int R>
__device__ __forceinline__ void verify_v3_gather(VerifySharedV3<R>& sh, int u,
    const uint8_t* kc, const uint8_t* vc, const int* pt,
    int begin, int end, int hkv, int pair, int page) {
  constexpr int N = VerifySharedV3<R>::N;
  const int tid = threadIdx.x, col = (tid & 7) * 16;
  // The page indices for u+R ride u's arrival, exactly as in full_gather.
  verify_v3_idx<PAGE, R>(sh, u + R, pt, begin + R * N, end, page);
  #pragma unroll
  for (int t = tid / 8; t < N; t += 32) {
    const int p = begin + t, entry = sh.idx[u % (2 * R)][t];
    int row;
    if constexpr (PAGE == 1) row = entry;
    else if constexpr (PAGE == 64) row = entry * 64 + (p & 63);
    else row = entry * page + p % page;
    const int64_t off = (int64_t(row) * hkv + pair * 2) * D + col;
    copy16(&sh.tiles.k[u % R][0][0] + pair_at(t, col), kc + off, p < end);
    copy16(&sh.tiles.v[u % (R + 1)][0][0] + pair_at(t, col), vc + off, p < end);
  }
  copy_arrive(sh.ready + u % R); // 256 deferred arrivals, both heads together.
}

__device__ __forceinline__ uint64_t verify_v3_desc(const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  // K-major, SW128. pair_at's 8-row atoms start on 1024-byte boundaries.
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(1) << 16) |
         (uint64_t(64) << 32) | (uint64_t(1) << 62);
}

template<bool ADD>
__device__ __forceinline__ void verify_v3_qk(float (&c)[8][4],
    const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, %37, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
      "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
      "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
      "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
      "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "n"(int(ADD)) : "memory");
}

__device__ __forceinline__ void verify_v3_pv(float (&acc)[8][4],
    const uint32_t (&p)[4][4], const uint8_t* vt, int kh, int lane) {
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int t = kb * 16 + (lane & 15);
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int chunk = kh * 4 + cc * 2 + (lane >> 4);
      uint32_t r[4];
      ldsm_x4_trans(r, vt + pair_at(t, chunk * 16));
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
        const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
        full_pv16<2>(acc[cc * 4 + h * 2], p[kb], fp8x2_f16_lo(e), fp8x2_f16_hi(e));
        full_pv16<2>(acc[cc * 4 + h * 2 + 1], p[kb], fp8x2_f16_lo(o), fp8x2_f16_hi(o));
      }
    }
  }
}

__device__ __forceinline__ void verify_v3_softmax(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2],
    float (&maxima)[2], float (&sums)[2], float (&acc)[8][4], uint32_t (&p)[4][4]) {
  // Usually no mask work. The last eight queries can span TWO 64-key tiles.
  const bool unmasked = base + 64 <= end && base + 63 <= query_pos[0];
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    float m = -INFINITY;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& s = scores[nb][rr * 2 + e];
        const int t = base + nb * 8 + (lane & 3) * 2 + e;
        s = unmasked || (t < end && t <= query_pos[rr]) ? s * scale : -INFINITY;
        m = fmaxf(m, s);
      }
    }
    m = fmaxf(maxima[rr], max_group<4>(m));
    const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
    // A finite subtraction origin also makes an entirely masked row exp2(-inf)=0.
    const float mp = (m == -INFINITY ? 0.f : m) - P_SHIFT;
    float total = 0.f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& s = scores[nb][rr * 2 + e];
        s = exp2_fast(s - mp);
        total += s;
      }
    }
    maxima[rr] = m;
    sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
  }
  // WGMMA's C registers have exactly the four per-warp MMA A row/column groups.
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    p[kb][0] = f16_pair(scores[kb * 2][0], scores[kb * 2][1]);
    p[kb][1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
    p[kb][2] = f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]);
    p[kb][3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
  }
}

template<bool FIRST, int PAGE, int R>
__device__ __forceinline__ void verify_v3_step(VerifySharedV3<R>& sh,
    const uint8_t* kc, const uint8_t* vc, const int* pt,
    int base, int end, int tile, int hkv, int pair, int page, int kh, int lane, float scale,
    const int (&query_pos)[2], uint32_t (&qa)[2][4],
    float (&maxima)[2], float (&sums)[2], float (&acc)[8][4], uint32_t (&p)[4][4]) {
  wait_arrival(sh.ready + tile % R, unsigned((tile / R) & 1));
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  float scores[8][4] = {};
  const uint8_t* kt = &sh.tiles.k[tile % R][0][0];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  verify_v3_qk<false>(scores, qa[0], verify_v3_desc(kt + kh * D));
  verify_v3_qk<true>(scores, qa[1], verify_v3_desc(kt + kh * D + 32));
  // One committed group: wait 1 does not wait for it, but pins QK ahead of PV in ptxas's schedule.
  asm volatile("wgmma.commit_group.sync.aligned;\n"
               "wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
  if constexpr (!FIRST)
    verify_v3_pv(acc, p, &sh.tiles.v[(tile - 1) % (R + 1)][0][0], kh, lane);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  // Do not let nvcc recycle or modify the asynchronous operand registers before the wait.
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb)
    asm volatile("" : "+r"(qa[kb][0]), "+r"(qa[kb][1]), "+r"(qa[kb][2]), "+r"(qa[kb][3]) :: "memory");
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb)
    #pragma unroll
    for (int f = 0; f < 4; ++f) asm volatile("" : "+f"(scores[nb][f]) :: "memory");
  // K(t) and V(t-1) are dead for BOTH heads; the next gather can use their slots.
  __syncthreads();
  if (base + R * 64 < end)
    verify_v3_gather<PAGE, R>(sh, tile + R, kc, vc, pt, base + R * 64, end, hkv, pair, page);
  verify_v3_softmax(scores, base, end, lane, scale, query_pos, maxima, sums, acc, p);
}

template<int PAGE, int R>
__global__ __launch_bounds__(256, 2) void full_verify_v3(
    const uint8_t* __restrict__ q, const int64_t* __restrict__ positions,
    const int* __restrict__ lengths, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial,
    float* __restrict__ stats, int hq, int hkv, int page, int table_stride, float sm_scale) {
  constexpr int N = 64, L = 8;
  extern __shared__ __align__(1024) uint8_t verify_v3_storage[];
  VerifySharedV3<R>& sh = *reinterpret_cast<VerifySharedV3<R>*>(verify_v3_storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int b = blockIdx.z, pair = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const int kh = tid / 128, qr = (warp % 4) * 16;
  const int len = lengths[b], tiles = (len + N - 1) / N;
  const int per_split = (tiles + splits - 1) / splits;
  const int begin = split * per_split * N, end = min(len, begin + per_split * N);
  const int* pt = table + int64_t(b) * table_stride;
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  if (tid < R) init_arrival(sh.ready + tid);
  for (int i = tid; i < R * N; i += 256) {
    const int p0 = begin + i;
    const int e = PAGE == 1 ? p0 : PAGE == 64 ? (p0 >> 6) : p0 / page;
    sh.idx[i / N][i % N] = p0 < end ? pt[e] : 0;
  }
  int query_pos[2];
  uint32_t qa[2][4];
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int j = qr / G + rr, head = (pair * 2 + kh) * G + lane / 4;
    query_pos[rr] = int(positions[int64_t(b) * L + j]);
    const uint8_t* src = q + ((int64_t(b) * L + j) * hq + head) * D;
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int d = kb * 32 + (lane & 3) * 4;
      qa[kb][rr] = *reinterpret_cast<const uint32_t*>(src + d);
      qa[kb][2 + rr] = *reinterpret_cast<const uint32_t*>(src + d + 16);
    }
  }
  __syncthreads();
  float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
  float acc[8][4] = {};
  uint32_t p[4][4] = {};
  #pragma unroll
  for (int s = 0; s < R; ++s)
    if (begin + s * N < end)
      verify_v3_gather<PAGE, R>(sh, s, kc, vc, pt, begin + s * N, end, hkv, pair, page);
  if (begin < end)
    verify_v3_step<true, PAGE, R>(sh, kc, vc, pt, begin, end, 0, hkv, pair, page, kh, lane, scale,
                                 query_pos, qa, maxima, sums, acc, p);
  for (int base = begin + N, tile = 1; base < end; base += N, ++tile)
    verify_v3_step<false, PAGE, R>(sh, kc, vc, pt, base, end, tile, hkv, pair, page, kh, lane, scale,
                                  query_pos, qa, maxima, sums, acc, p);
  if (begin < end) {
    const int last_tile = (end - begin + N - 1) / N - 1;
    verify_v3_pv(acc, p, &sh.tiles.v[last_tile % (R + 1)][0][0], kh, lane);
  }
  // PV's even/odd dimension order is interleaved at the final store only.
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int row = (b * L + qr / G + rr) * hq + (pair * 2 + kh) * G + lane / 4;
    const int64_t off = (int64_t(row) * splits + split) * D;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = c * 16 + (lane & 3) * 4;
      *reinterpret_cast<float4*>(partial + off + d) = make_float4(
          acc[2 * c][rr * 2] * (1.f / (1 << P_SHIFT)),
          acc[2 * c + 1][rr * 2] * (1.f / (1 << P_SHIFT)),
          acc[2 * c][rr * 2 + 1] * (1.f / (1 << P_SHIFT)),
          acc[2 * c + 1][rr * 2 + 1] * (1.f / (1 << P_SHIFT)));
    }
    if ((lane & 3) == 0) {
      stats[(int64_t(row) * splits + split) * 2] = maxima[rr];
      stats[(int64_t(row) * splits + split) * 2 + 1] = sums[rr];
    }
  }
}

__device__ __forceinline__ uint64_t verify_v17_desc(const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  // K-major, SW128. pair_at's 8-row atoms start on 1024-byte boundaries.
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(1) << 16) |
         (uint64_t(64) << 32) | (uint64_t(1) << 62);
}

// Two destinations keep PV(t-1) live while V(t) is transposed.
__device__ __forceinline__ int verify_v17_vat(int d, int key) {
  return d * 64 + (key ^ (((d >> 1) & 3) * 16));
}
// Two LDSM.T / STSM byte transposes, each with conflict-free addresses.
// The resulting key/dimension interleaves match P packing and the epilogue.
__device__ __forceinline__ void verify_v17_stsm(uint8_t* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  const uint32_t addr = uint32_t(__cvta_generic_to_shared(p));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ uint64_t verify_v17_vdesc(const void* p) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(1) << 16) |
         (uint64_t(32) << 32) | (uint64_t(2) << 62);
}

__device__ __forceinline__ float max16(const float (&s)[8][4], int rr) {
  float m[8];
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) m[nb] = fmaxf(s[nb][rr * 2], s[nb][rr * 2 + 1]);
  #pragma unroll
  for (int w = 4; w; w >>= 1)
    #pragma unroll
    for (int i = 0; i < w; ++i) m[i] = fmaxf(m[i], m[i + w]);
  return m[0];
}

__device__ __forceinline__ void verify_v19_pv72(float (&c)[9][4], const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
    "{%36,%37,%38,%39}, %40, 1, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
      "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
      "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
      "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
      "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]),
      "+f"(c[8][0]), "+f"(c[8][1]), "+f"(c[8][2]), "+f"(c[8][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc) : "memory");
}

__device__ __forceinline__ void verify_v19o_softmax(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2],
    float (&maxima)[2], float (&acc)[9][4], uint32_t (&p)[2][4]) {
  if (!(base + 64 <= end && base + 63 <= query_pos[0])) {
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr)
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + nb * 8 + (lane & 3) * 2 + e;
          if (!(t < end && t <= query_pos[rr])) scores[nb][rr * 2 + e] = -INFINITY;
        }
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const float m = fmaxf(maxima[rr], max_group<4>(max16(scores, rr)) * scale);
    const float alpha = maxima[rr] == -INFINITY ? 0.f : exp2_fast(maxima[rr] - m);
    const float bias = m == -INFINITY ? 0.f : float(P_SHIFT) - m;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      scores[nb][rr * 2] = exp2_fast(fmaf(scores[nb][rr * 2], scale, bias));
      scores[nb][rr * 2 + 1] = exp2_fast(fmaf(scores[nb][rr * 2 + 1], scale, bias));
    }
    maxima[rr] = m;
    // Columns 64-71 all hold the row sum; only column 64 + 2t is read.
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
    acc[8][rr * 2] *= alpha;
  }
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int nb = kb * 4 + h * 2;
        uint16_t p0, p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr * 2]), "f"(scores[nb][rr * 2 + 1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb + 1][rr * 2]), "f"(scores[nb + 1][rr * 2 + 1]));
        p[kb][h * 2 + rr] = uint32_t(p0) | (uint32_t(p1) << 16);
      }
    }
  }
}

__device__ __forceinline__ void r60_guard_softmax(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2],
    float (&maxima)[2], float (&acc)[9][4], uint32_t (&p)[2][4]) {
  if (!(base + 64 <= end && base + 63 <= query_pos[0])) {
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr)
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + nb * 8 + (lane & 3) * 2 + e;
          if (!(t < end && t <= query_pos[rr])) scores[nb][rr * 2 + e] = -INFINITY;
        }
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const float m = fmaxf(maxima[rr], max_group<4>(max16(scores, rr)) * scale);
    const bool changed = m != maxima[rr];
    const float alpha = !changed ? 1.f : maxima[rr] == -INFINITY ? 0.f : exp2_fast(maxima[rr] - m);
    const float bias = m == -INFINITY ? 0.f : float(P_SHIFT) - m;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      scores[nb][rr * 2] = exp2_fast(fmaf(scores[nb][rr * 2], scale, bias));
      scores[nb][rr * 2 + 1] = exp2_fast(fmaf(scores[nb][rr * 2 + 1], scale, bias));
    }
    maxima[rr] = m;
    if (__any_sync(0xffffffffu, changed)) {
    // Columns 64-71 all hold the row sum; only column 64 + 2t is read.
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
    acc[8][rr * 2] *= alpha;
    }
  }
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int nb = kb * 4 + h * 2;
        uint16_t p0, p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr * 2]), "f"(scores[nb][rr * 2 + 1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb + 1][rr * 2]), "f"(scores[nb + 1][rr * 2 + 1]));
        p[kb][h * 2 + rr] = uint32_t(p0) | (uint32_t(p1) << 16);
      }
    }
  }
}


template<bool ADD> __device__ __forceinline__ void native_qk64ss(float (&c)[8][4],uint64_t ad,uint64_t bd) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]), "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]), "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]), "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]), "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]), "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]), "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]), "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]) : "l"(ad), "l"(bd), "n"(int(ADD)) : "memory");
}

// A gather producer and two independent consumer warpgroups. All values
// and all keys are processed. P is E4M3, matching the control's FP8 PV.
template<int R> struct NativeShared {
  alignas(1024) uint8_t k[R][64*128];
  alignas(1024) uint8_t v[R][64*128];
  alignas(1024) uint8_t vt[2][2][72*64];
  alignas(1024) uint8_t qq[2][64*64];
  alignas(8) uint64_t ready[R],empty[R],turn[2];
};
__device__ __forceinline__ void native_init(uint64_t* p,int n){
  const uint32_t addr=uint32_t(__cvta_generic_to_shared(p));
  asm volatile("mbarrier.init.shared.b64 [%0], %1;"::"r"(addr),"r"(n):"memory");
}
__device__ __forceinline__ void native_release(uint64_t* p){
  const uint32_t addr=uint32_t(__cvta_generic_to_shared(p));
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"::"r"(addr):"memory");
}
__device__ __forceinline__ void native_sync(int kh){
  asm volatile("{ .reg .pred h0; setp.eq.u32 h0, %0, 0; @h0 bar.sync 1, 128; @!h0 bar.sync 2, 128; }"::"r"(kh):"memory");
}

template<int R> struct R144Ring {
  unsigned slot,phase,buf;
  __device__ __forceinline__ void advance(){
    slot=slot+1==R?0u:slot+1; phase^=slot==0?1u:0u; buf^=1u;
  }
};
template<bool FIRST,bool GUARDED,bool GUARD,int R>
__device__ __forceinline__ void r144_step(NativeShared<R>& sh,int kh,R144Ring<R>& rg,
    uint64_t kd0,uint64_t vd0,uint64_t qd,int src_off,int dst0,int dst1,
    int base,int end,int lane,float scale,const int (&query_pos)[2],
    float (&maxima)[2],float (&acc)[9][4],uint32_t (&p)[2][4]){
  wait_arrival(sh.ready+rg.slot,rg.phase);
  asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
  float scores[8][4]={};
  const uint64_t kd=kd0+uint64_t(rg.slot*512);
  native_qk64ss<false>(scores,qd,kd); native_qk64ss<true>(scores,qd+2,kd+2);
  if constexpr(!FIRST){
    const uint64_t vd=vd0+uint64_t((rg.buf^1u)*576);
    verify_v19_pv72(acc,p[0],vd); verify_v19_pv72(acc,p[1],vd+2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
  const uint8_t* src=sh.v[rg.slot]+src_off; uint8_t* dst=sh.vt[rg.buf][kh];
  uint32_t raw[4];
  ldsm_x4_trans(raw,src);
  verify_v17_stsm(dst+dst0,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  ldsm_x4_trans(raw,src+4096);
  verify_v17_stsm(dst+dst1,prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
    prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  #pragma unroll
  for(int nb=0;nb<9;++nb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
  }
  #pragma unroll
  for(int nb=0;nb<8;++nb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+f"(scores[nb][e]) :: "memory");
  }
  #pragma unroll
  for(int kb=0;kb<2;++kb){
    #pragma unroll
    for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
  }
  native_release(sh.empty+rg.slot);
  if constexpr(GUARDED){
    if constexpr(GUARD)r60_guard_softmax(scores,base,end,lane,scale,query_pos,maxima,acc,p);
    else verify_v19o_softmax(scores,base,end,lane,scale,query_pos,maxima,acc,p);
  }else{
    // Finite scores: preserve half-0 rescale ahead of half-1 exponents and all P conversions.
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const float m=fmaxf(maxima[rr],max_group<4>(max16(scores,rr))*scale);
      const bool changed=m!=maxima[rr];
      const float bias=float(P_SHIFT)-m;
      #pragma unroll
      for(int nb=0;nb<8;++nb){
        scores[nb][rr*2]=exp2_fast(fmaf(scores[nb][rr*2],scale,bias));
        scores[nb][rr*2+1]=exp2_fast(fmaf(scores[nb][rr*2+1],scale,bias));
      }
      if constexpr(GUARD){
        if(__any_sync(0xffffffffu,changed)){
          const float alpha=!changed?1.f:exp2_fast(maxima[rr]-m);
          #pragma unroll
          for(int nb=0;nb<8;++nb){acc[nb][rr*2]*=alpha;acc[nb][rr*2+1]*=alpha;}
          acc[8][rr*2]*=alpha;
        }
      }else{
        const float alpha=exp2_fast(maxima[rr]-m);
        #pragma unroll
        for(int nb=0;nb<8;++nb){acc[nb][rr*2]*=alpha;acc[nb][rr*2+1]*=alpha;}
        acc[8][rr*2]*=alpha;
      }
      maxima[rr]=m;
    }
    #pragma unroll
    for(int kb=0;kb<2;++kb){
      #pragma unroll
      for(int h=0;h<2;++h){
        #pragma unroll
        for(int rr=0;rr<2;++rr){
          const int nb=kb*4+h*2; uint16_t p0,p1;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr*2]),"f"(scores[nb][rr*2+1]));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb+1][rr*2]),"f"(scores[nb+1][rr*2+1]));
          p[kb][h*2+rr]=uint32_t(p0)|(uint32_t(p1)<<16);
        }
      }
    }
  }
  native_sync(kh); rg.advance();
}
// apullin change (r172): full_verify_native's split table and per-SM ticket (B >= 2, PAGE 1).
// Part v -> request b = v % B, split s = v / B. The first C / 2 part indices are heavy: a request's splits with
// b + B s < C / 2 weigh wbig against 1000 for the rest. Tile bounds are floor(T G(s) / G(S)) of the cumulative
// weights, fixed by (lengths, grid, wbig): a part's partial never depends on which CTA computes it, and the combine
// merges each request's splits in their fixed order.
// 32-bit products: the host keeps splits <= 32 and wbig <= 2000, so T G(s) < 16385 x 64000 < 2^32 up to 1M keys.
__device__ __forceinline__ void r172_part(int v, int B, int splits, int wbig, const int* lens, int tmode,
    int& b, int& split, int& len, int& begin, int& end, int& nt) {
  const int C = splits * B, nh = C >> 1, hs = splits >> 1;
  const bool srt = (tmode & 4) && B <= 32;  // r172 v2: sorted tables (lens[-32 ..] holds the length order)
  int r = v % B;
  split = v / B;
  if (srt && (tmode & 8) && (splits & 1) == 0) {  // two waves: request-major, longest first, heavy | light
    if (v < nh) { r = v / hs; split = v % hs; } else { const int u = C - 1 - v; r = u / hs; split = hs + u % hs; }
  }
  b = srt ? lens[r - 32] : r; len = lens[b];
  const int nb = min(splits, max(0, (nh - r + B - 1) / B));
  const unsigned T = unsigned(len + 63) / 64u, G = unsigned(wbig * nb + 1000 * (splits - nb));
  const int s0 = min(split, nb), s1 = min(split + 1, nb);
  const int t0 = int(T * unsigned(wbig * s0 + 1000 * (split - s0)) / G);
  const int t1 = int(T * unsigned(wbig * s1 + 1000 * (split + 1 - s1)) / G);
  begin = t0 * 64; end = min(len, t1 * 64); nt = max(0, t1 - t0);
}
// The ticket (one thread per CTA, before anything depends on the part). tick: 256 per-SM words (arrivals << 40,
// commits << 56, sum of blockIdx + 1), then the deque's front, back and done counters, 128 B apart. Arrivals on an
// SM pair up in order (0, 1), (2, 3), ...; in a pair the lower blockIdx was dispatched first, its warps are older and
// the schedulers favour them, so it takes the front (heavy) part and the other the back (light) one. The first of a
// pair commits (rebasing the sum to the pair): a partner that arrived before the commit is compared by blockIdx on
// both sides, one that arrives after it takes the back. tmode 1: arrival order alone (r169's ticket). Front and back
// claims always total C, so v is a permutation of 0 .. C - 1 whatever the ranks say: they decide speed, not results.
__device__ __forceinline__ int r172_ticket(int* __restrict__ tick, int me, int C, int tmode) {
  unsigned smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  bool front = false;
  if (smid < 256u) {
    unsigned long long* const w = reinterpret_cast<unsigned long long*>(tick) + smid;
    constexpr unsigned long long ARR = 1ull << 40, CMT = 1ull << 56, SUM = ARR - 1;
    const unsigned long long old = atomicAdd(w, ARR + (unsigned long long)(me + 1));
    const int k = int((old >> 40) & 0xffffu);
    if ((tmode & 3) == 1) {
      front = (k & 1) == 0;
    } else if ((k & 1) == 0) {  // first of a pair
      const unsigned long long s0 = old & SUM, cur = atomicAdd(w, CMT - s0);
      front = int((cur >> 40) & 0xffffu) != k + 2 || int((cur & SUM) - s0) - me - 2 > me;
    } else {  // second of a pair
      const int m = (k >> 1) + 1;
      if (int(old >> 56) < m) {
        unsigned long long cur = old;
        while (int(cur >> 56) < m) cur = atomicAdd(w, 0ull);  // the first's commit, a few hundred ns away
        front = int(cur & SUM) - me - 2 > me;  // the sum is now (partner + 1) + (me + 1)
      }
    }
  }
  int* const q = tick + 512;
  return front ? atomicAdd(q, 1) : C - 1 - atomicAdd(q + 32, 1);
}
// After the producer's last tile loads (warp 9): every CTA took its part before it gets here, so the C-th to arrive
// resets the counters for the next launch (one stream, one launch at a time, as r157's merge counters).
__device__ __forceinline__ void r172_done(int* __restrict__ tick, int C) {
  const int lane = threadIdx.x & 31;
  int last = 0;
  if (lane == 0) {
    __threadfence();
    last = atomicAdd(tick + 576, 1) == C - 1;
  }
  if (__shfl_sync(0xffffffffu, last, 0)) {
    __threadfence();
    for (int i = lane; i < 512; i += 32) tick[i] = 0;
    if (lane == 0) { tick[512] = 0; tick[544] = 0; tick[576] = 0; }
  }
}

// r152: lean producer helpers. Shared addresses are 32-bit values hoisted out of the loop (no generic-to-shared
// conversion per tile); a copy's source is one mad.wide of its page entry (the control's base + entry * rstride).
__device__ __forceinline__ uint64_t r152_src(int e,unsigned rstride,const uint8_t* base){
  uint64_t a;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(e), "r"(rstride), "l"(base));
  return a;
}
template<int OFF> __device__ __forceinline__ void r152_cp(uint32_t dst,uint64_t src){
  asm volatile("cp.async.cg.shared.global [%0+%2], [%1], 16;" :: "r"(dst), "l"(src), "n"(OFF) : "memory");
}
template<int OFF> __device__ __forceinline__ void r152_wait(uint32_t bar,unsigned phase){
  unsigned ready;
  do {
    asm volatile("{ .reg .pred done; "
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%1+%3], %2; "
                 "selp.u32 %0, 1, 0, done; }"
                 : "=r"(ready) : "r"(bar), "r"(phase), "n"(OFF) : "memory");
  } while (!ready);
}
template<int OFF> __device__ __forceinline__ void r152_arrive(uint32_t bar){
  asm volatile("cp.async.mbarrier.arrive.noinc.b64 [%0+%1];" :: "r"(bar), "n"(OFF) : "memory");
}
// One steady tile in ring slot S: the next tile's four entries into nxt, the slot's empty wait, the control's eight
// copies (K then V per key, unpredicated: the tile and the next are whole), the slot's deferred arrival.
template<int S,int R>
__device__ __forceinline__ void r152_tile(uint32_t kd,uint32_t bar,unsigned phase,const int* ep,
    const int (&cur)[4],int (&nxt)[4],const uint8_t* kbase,const uint8_t* vbase,unsigned rstride){
  #pragma unroll
  for(int i=0;i<4;++i)nxt[i]=__ldg(ep+64*(S+1)+16*i);
  r152_wait<8*(R+S)>(bar,phase);
  r152_cp<S*8192>(kd,r152_src(cur[0],rstride,kbase));
  r152_cp<(R+S)*8192>(kd,r152_src(cur[0],rstride,vbase));
  r152_cp<S*8192+2048>(kd,r152_src(cur[1],rstride,kbase));
  r152_cp<(R+S)*8192+2048>(kd,r152_src(cur[1],rstride,vbase));
  r152_cp<S*8192+4096>(kd,r152_src(cur[2],rstride,kbase));
  r152_cp<(R+S)*8192+4096>(kd,r152_src(cur[2],rstride,vbase));
  r152_cp<S*8192+6144>(kd,r152_src(cur[3],rstride,kbase));
  r152_cp<(R+S)*8192+6144>(kd,r152_src(cur[3],rstride,vbase));
  r152_arrive<8*S>(bar);
}
template<int PAGE,int R,bool GUARD=true,bool PDL=false> __global__ __launch_bounds__(384,2) void full_verify_native(
// r176: q is not __restrict__: prepare_full writes it in the same replay (PDL), so the Q loads
// after the grid wait take the coherent path, never the read-only (.nc) one.
const uint8_t* q,const int64_t* __restrict__ positions,
const int* __restrict__ lengths,const uint8_t* __restrict__ kc,
const uint8_t* __restrict__ vc,const int* __restrict__ table,
const float* __restrict__ ks,float* __restrict__ partial,float* __restrict__ stats,
int hq,int hkv,int page,int table_stride,float sm_scale,int wbig,int tmode,int* __restrict__ tick){
if constexpr(PAGE!=1){
extern __shared__ __align__(1024) uint8_t storage[];
NativeShared<R>& sh=*reinterpret_cast<NativeShared<R>*>(storage);
const int tid=threadIdx.x,b=blockIdx.z,pair=blockIdx.y,split=blockIdx.x,splits=gridDim.x;
const int len=lengths[b],per=((len+63)/64+splits-1)/splits;
const int begin=split*per*64,end=min(len,begin+per*64),nt=max(0,(end-begin+63)/64);
const int* pt=table+int64_t(b)*table_stride;
if(tid<R){native_init(sh.ready+tid,128);native_init(sh.empty+tid,256);}
if(tid<2)native_init(sh.turn+tid,128);
for(int i=tid;i<2*2*8*16;i+=384){
const int buf=i/(2*8*16),kh=(i/(8*16))%2,at=(i%(8*16))*4;
*reinterpret_cast<uint32_t*>(sh.vt[buf][kh]+64*64+at)=0x38383838u;
}
__syncthreads();
if(tid>=256){
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
const int gt=tid-256,col=(gt&7)*16;
int first = 0;
if constexpr (PDL) {
if (begin + 64 <= min(end, len - 8)) {
#pragma unroll
for(int key=gt/8;key<64;key+=16){
const int pos=begin+key,entry=dec_entry<PAGE>(pt,pos,end,page),row=dec_row<PAGE>(entry,pos,page);
const int64_t off=(int64_t(row)*hkv+pair*2)*64+col;
copy16(sh.k[0]+pair_at(key,col),kc+off,true);
copy16(sh.v[0]+pair_at(key,col),vc+off,true);
}
copy_arrive(sh.ready);
first = 1;
}
cudaGridDependencySynchronize();
}
for(int it=first;it<nt;++it){
const int slot=it%R;
if(it>=R)wait_arrival(sh.empty+slot,unsigned(((it/R)-1)&1));
const int base=begin+it*64;
#pragma unroll
for(int key=gt/8;key<64;key+=16){
const int pos=base+key,entry=dec_entry<PAGE>(pt,pos,end,page),row=dec_row<PAGE>(entry,pos,page);
const int64_t off=(int64_t(row)*hkv+pair*2)*64+col;
copy16(sh.k[slot]+pair_at(key,col),kc+off,pos<end);
copy16(sh.v[slot]+pair_at(key,col),vc+off,pos<end);
}
copy_arrive(sh.ready+slot);
}
if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();  // r168 (a): this CTA's last tile loads are issued
}else{
asm volatile("setmaxnreg.inc.sync.aligned.u32 104;":::"memory");
if constexpr (PDL) cudaGridDependencySynchronize();
const int kh=tid/128,wt=tid%128,lane=tid&31,qr=(wt/32)*16;
const float scale=sm_scale*(*ks)*1.4426950408889634f;
int query_pos[2];uint32_t qa[2][4];
#pragma unroll
for(int rr=0;rr<2;++rr){
const int j=qr/8+rr,head=(pair*2+kh)*8+lane/4,row=qr+lane/4+rr*8;
query_pos[rr]=int(positions[int64_t(b)*8+j]);
const uint8_t* qs=q+((int64_t(b)*8+j)*hq+head)*64;
#pragma unroll
for(int kb=0;kb<2;++kb){
const int d=kb*32+(lane&3)*4;
qa[kb][rr]=*reinterpret_cast<const uint32_t*>(qs+d);
qa[kb][2+rr]=*reinterpret_cast<const uint32_t*>(qs+d+16);
*reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d))=qa[kb][rr];
*reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d+16))=qa[kb][2+rr];
}
}
const uint64_t kd0=verify_v17_desc(sh.k[0]+kh*64),vd0=verify_v17_vdesc(sh.vt[0][kh]);
const uint64_t qd=verify_v17_vdesc(sh.qq[kh]);
float acc[9][4]={},maxima[2]={-INFINITY,-INFINITY};uint32_t p[2][4]={};
native_sync(kh);
asm volatile("fence.proxy.async.shared::cta;":::"memory");
for(int it=0;it<nt;++it){
const int slot=it%R,buf=it&1,base=begin+it*64;
wait_arrival(sh.ready+slot,unsigned((it/R)&1));
asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
float scores[8][4]={};
const uint64_t kd=kd0+uint64_t(slot*(64*128/16));
native_qk64ss<false>(scores,qd,kd);
native_qk64ss<true>(scores,qd+2,kd+2);
if(it){
const uint64_t vd=vd0+uint64_t((buf^1)*(2*72*64/16));
verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
}
asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
const int dim0=(wt/32)*16;
#pragma unroll
for(int kb=0;kb<2;++kb){
uint32_t raw[4];
ldsm_x4_trans(raw,sh.v[slot]+pair_at(lane+kb*32,kh*64+dim0));
const int dim=dim0+(lane&15),key=kb*32+(lane&16);
verify_v17_stsm(sh.vt[buf][kh]+verify_v17_vat(dim,key),
prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
}
asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int nb=0;nb<9;++nb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
}
#pragma unroll
for(int nb=0;nb<8;++nb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+f"(scores[nb][e]) :: "memory");
}
#pragma unroll
for(int kb=0;kb<2;++kb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
}
native_release(sh.empty+slot);
if constexpr(GUARD) r60_guard_softmax(scores,base,end,lane,scale,query_pos,maxima,acc,p);
else verify_v19o_softmax(scores,base,end,lane,scale,query_pos,maxima,acc,p);
native_sync(kh);
}
if(nt){
asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
const uint64_t vd=vd0+uint64_t(((nt-1)&1)*(2*72*64/16));
verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int nb=0;nb<9;++nb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
}
#pragma unroll
for(int kb=0;kb<2;++kb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
}
}
#pragma unroll
for(int rr=0;rr<2;++rr){
const int row=(b*8+qr/8+rr)*hq+(pair*2+kh)*8+lane/4;
const int64_t off=(int64_t(row)*splits+split)*64;
#pragma unroll
for(int c=0;c<4;++c){
const int d=c*16+(lane&3)*4;
*reinterpret_cast<float4*>(partial+off+d)=make_float4(
acc[2*c][rr*2]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2]*(1.f/(1<<P_SHIFT)),
acc[2*c][rr*2+1]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2+1]*(1.f/(1<<P_SHIFT)));
}
if((lane&3)==0){
stats[(int64_t(row)*splits+split)*2]=maxima[rr];
stats[(int64_t(row)*splits+split)*2+1]=acc[8][rr*2]*(1.f/(1<<P_SHIFT));
}
}
}
__syncthreads();
if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
}else{
extern __shared__ __align__(1024) uint8_t storage[];
NativeShared<R>& sh=*reinterpret_cast<NativeShared<R>*>(storage);
const int tid=threadIdx.x,pair=blockIdx.y,splits=gridDim.x;
int b=blockIdx.z,split=blockIdx.x,len=0,begin=0,end=0,nt=0;
if(!(GUARD&&wbig>0)){
len=lengths[b];const int per=((len+63)/64+splits-1)/splits;
begin=split*per*64;end=min(len,begin+per*64);nt=max(0,(end-begin+63)/64);
}
// apullin change (r172): with wbig > 0 (B >= 2) the CTA's part comes from r172_part's table, by the per-SM
// ticket (thread 288) or by blockIdx (tick null / tmode 0). The part index and the B lengths (prefetched by
// warps 10-11 under the ticket's atomics) pass through the shared struct's tail padding.
int* const r172_sl=reinterpret_cast<int*>(storage+sizeof(NativeShared<R>))-1;
if constexpr(GUARD){
static_assert(offsetof(NativeShared<R>,turn)+2*sizeof(uint64_t)+97*sizeof(int)<=sizeof(NativeShared<R>),"r172 tail");
if(wbig>0){
if(tid==288){const int me=int(blockIdx.x+splits*blockIdx.z);
*r172_sl=tick!=nullptr&&(tmode&3)>0?r172_ticket(tick,me,splits*int(gridDim.z),tmode):me;}
else if(tid>=320){
const int B=int(gridDim.z),i=tid-320,L=i<B?lengths[i]:0;
if(i<B)r172_sl[i-64]=L;
if(tid<352&&(tmode&4)&&B<=32){  // r172 v2, warp 10: requests by length, longest first (ties by index)
int rk=0;
for(int j=0;j<B;++j){const int lj=__shfl_sync(0xffffffffu,L,j);rk+=lj>L||(lj==L&&j<i);}
if(i<B)r172_sl[rk-96]=i;
}
}
}
}
if(tid<R){native_init(sh.ready+tid,128);native_init(sh.empty+tid,256);}
if(tid<2)native_init(sh.turn+tid,128);
for(int i=tid;i<2*2*8*16;i+=384){
const int buf=i/(2*8*16),kh=(i/(8*16))%2,at=(i%(8*16))*4;
*reinterpret_cast<uint32_t*>(sh.vt[buf][kh]+64*64+at)=0x38383838u;
}
__syncthreads();
if constexpr(GUARD){if(wbig>0)r172_part(*r172_sl,int(gridDim.z),splits,wbig,r172_sl-64,tmode,b,split,len,begin,end,nt);}
const int* pt=table+int64_t(b)*table_stride;
const int warp=__shfl_sync(0xffffffffu,tid>>5,0);
if(PAGE==1?warp>=8:tid>=256){
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
const int gt=tid-256,col=(gt&7)*16;
const int k0=gt>>3;
const unsigned soff=unsigned(pair_at(k0,col)),rstride=unsigned(hkv)*64u;
const uint8_t* kbase=kc+pair*128+col;const uint8_t* vbase=vc+pair*128+col;
const int* ep=pt+begin+k0;int e[4];
#pragma unroll
for(int i=0;i<4;++i)e[i]=begin+k0+16*i<end?__ldg(ep+16*i):0;
int first=0;
if constexpr(PDL){
if(begin+64<=min(end,len-8)){
#pragma unroll
for(int i=0;i<4;++i){
copy16(sh.k[0]+soff+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(sh.v[0]+soff+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
copy_arrive(sh.ready);first=1;ep+=64;
#pragma unroll
for(int i=0;i<4;++i)e[i]=begin+64+k0+16*i<end?__ldg(ep+16*i):0;
}
cudaGridDependencySynchronize();
}
if constexpr(R177_L && PAGE==1 && R==5 && GUARD){
unsigned slot=first,ephase=1u;
int it=first;
auto step=[&](){
const int base=begin+it*64;int en[4];
if(base+128<=end){
#pragma unroll
for(int i=0;i<4;++i)en[i]=__ldg(ep+64+16*i);
}else{
#pragma unroll
for(int i=0;i<4;++i)en[i]=base+64+k0+16*i<end?__ldg(ep+64+16*i):0;
}
if(it>=R)wait_arrival(sh.empty+slot,ephase);
uint8_t* kd=sh.k[slot]+soff;uint8_t* vd=sh.v[slot]+soff;
if(base+64<=end){
#pragma unroll
for(int i=0;i<4;++i){
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
}else{
#pragma unroll
for(int i=0;i<4;++i){
const bool ok=base+k0+16*i<end;
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,ok);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,ok);
}
}
copy_arrive(sh.ready+slot);
#pragma unroll
for(int i=0;i<4;++i)e[i]=en[i];
ep+=64;slot=slot+1==R?0u:slot+1;ephase^=slot==0?1u:0u;
++it;
};
for(;it<nt&&it<R;)step();
if constexpr(R==5){
static_assert(offsetof(NativeShared<R>,v)==offsetof(NativeShared<R>,k)+R*8192,"r152 ring layout");
static_assert(offsetof(NativeShared<R>,empty)==offsetof(NativeShared<R>,ready)+R*8,"r152 barrier layout");
const int ntf=(end-begin)>>6;
if(it==R&&it+5<ntf){
const uint32_t kd=uint32_t(__cvta_generic_to_shared(sh.k[0]))+soff,bar=uint32_t(__cvta_generic_to_shared(sh.ready));
unsigned ph=0u;int f[4];
for(;it+5<ntf;it+=5){
r152_tile<0,R>(kd,bar,ph,ep,e,f,kbase,vbase,rstride);
r152_tile<1,R>(kd,bar,ph,ep,f,e,kbase,vbase,rstride);
r152_tile<2,R>(kd,bar,ph,ep,e,f,kbase,vbase,rstride);
r152_tile<3,R>(kd,bar,ph,ep,f,e,kbase,vbase,rstride);
r152_tile<4,R>(kd,bar,ph,ep,e,f,kbase,vbase,rstride);
#pragma unroll
for(int i=0;i<4;++i)e[i]=f[i];
ep+=320;ph^=1u;
}
ephase=ph;
}
}
for(;it<nt;)step();
}else{
unsigned slot=first,ephase=1u;
for(int it=first;it<nt;++it){
const int base=begin+it*64;int en[4];
if(base+128<=end){
#pragma unroll
for(int i=0;i<4;++i)en[i]=__ldg(ep+64+16*i);
}else{
#pragma unroll
for(int i=0;i<4;++i)en[i]=base+64+k0+16*i<end?__ldg(ep+64+16*i):0;
}
if(it>=R)wait_arrival(sh.empty+slot,ephase);
uint8_t* kd=sh.k[slot]+soff;uint8_t* vd=sh.v[slot]+soff;
if(base+64<=end){
#pragma unroll
for(int i=0;i<4;++i){
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,true);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,true);
}
}else{
#pragma unroll
for(int i=0;i<4;++i){
const bool ok=base+k0+16*i<end;
copy16(kd+2048*i,kbase+uint64_t(unsigned(e[i]))*rstride,ok);
copy16(vd+2048*i,vbase+uint64_t(unsigned(e[i]))*rstride,ok);
}
}
copy_arrive(sh.ready+slot);
#pragma unroll
for(int i=0;i<4;++i)e[i]=en[i];
ep+=64;slot=slot+1==R?0u:slot+1;ephase^=slot==0?1u:0u;
}
}
if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();  // r168 (a): this CTA's last tile loads are issued
if constexpr(GUARD){if(wbig>0&&tick!=nullptr&&(tmode&3)>0&&warp==9)r172_done(tick,splits*int(gridDim.z));}  // apullin change (r172)
}else{
asm volatile("setmaxnreg.inc.sync.aligned.u32 104;":::"memory");
if constexpr (PDL) cudaGridDependencySynchronize();
const int kh=PAGE==1?warp>>2:tid/128,wt=tid%128,lane=tid&31,qr=PAGE==1?(warp&3)*16:(wt/32)*16;
const float scale=sm_scale*(*ks)*1.4426950408889634f;
int query_pos[2];uint32_t qa[2][4];
#pragma unroll
for(int rr=0;rr<2;++rr){
const int j=qr/8+rr,head=(pair*2+kh)*8+lane/4,row=qr+lane/4+rr*8;
query_pos[rr]=int(positions[int64_t(b)*8+j]);
const uint8_t* qs=q+((int64_t(b)*8+j)*hq+head)*64;
#pragma unroll
for(int kb=0;kb<2;++kb){
const int d=kb*32+(lane&3)*4;
qa[kb][rr]=*reinterpret_cast<const uint32_t*>(qs+d);
qa[kb][2+rr]=*reinterpret_cast<const uint32_t*>(qs+d+16);
*reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d))=qa[kb][rr];
*reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d+16))=qa[kb][2+rr];
}
}
const uint64_t kd0=verify_v17_desc(sh.k[0]+kh*64),vd0=verify_v17_vdesc(sh.vt[0][kh]);
const uint64_t qd=verify_v17_vdesc(sh.qq[kh]);
float acc[9][4]={},maxima[2]={-INFINITY,-INFINITY};uint32_t p[2][4]={};
native_sync(kh);
asm volatile("fence.proxy.async.shared::cta;":::"memory");
int qmin=int(positions[int64_t(b)*8]);
#pragma unroll
for(int j=1;j<8;++j)qmin=min(qmin,int(positions[int64_t(b)*8+j]));
const int hot=min(nt,max(0,min(end,qmin+1)-begin)/64);
const int src_off=pair_at(lane,kh*64+qr),dim=qr+(lane&15);
const int dst0=verify_v17_vat(dim,lane&16),dst1=verify_v17_vat(dim,32+(lane&16));
R144Ring<R> rg{0u,0u,0u};
if(nt){
r144_step<true,true,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin,end,lane,scale,query_pos,maxima,acc,p);
int it=1;
for(;it<hot;++it)
r144_step<false,false,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p);
for(;it<nt;++it)
r144_step<false,true,GUARD,R>(sh,kh,rg,kd0,vd0,qd,src_off,dst0,dst1,begin+it*64,end,lane,scale,query_pos,maxima,acc,p);
}
if(nt){
asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
const uint64_t vd=vd0+uint64_t(((nt-1)&1)*(2*72*64/16));
verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int nb=0;nb<9;++nb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
}
#pragma unroll
for(int kb=0;kb<2;++kb){
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
}
}
#pragma unroll
for(int rr=0;rr<2;++rr){
const int row=(b*8+qr/8+rr)*hq+(pair*2+kh)*8+lane/4;
const int64_t off=(int64_t(row)*splits+split)*64;
#pragma unroll
for(int c=0;c<4;++c){
const int d=c*16+(lane&3)*4;
*reinterpret_cast<float4*>(partial+off+d)=make_float4(
acc[2*c][rr*2]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2]*(1.f/(1<<P_SHIFT)),
acc[2*c][rr*2+1]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2+1]*(1.f/(1<<P_SHIFT)));
}
if((lane&3)==0){
stats[(int64_t(row)*splits+split)*2]=maxima[rr];
stats[(int64_t(row)*splits+split)*2+1]=acc[8][rr*2]*(1.f/(1<<P_SHIFT));
}
}
}
__syncthreads();
if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
}
}
template<int PAGE,int R,bool PDL=false,bool SECONDARY=false> void launch_full_verify_native(torch::Tensor q,torch::Tensor positions,
    torch::Tensor lengths,torch::Tensor kc,torch::Tensor vc,torch::Tensor table,torch::Tensor ks,
    torch::Tensor partial,torch::Tensor stats,int hq,int hkv,int page,float sm_scale,
    torch::Tensor tick,int64_t w1,int64_t w2,int64_t tmode){
  auto kernel=lengths.size(0)==1 ? full_verify_native<PAGE,R,false,PDL||SECONDARY> : full_verify_native<PAGE,R,true,PDL||SECONDARY>;  // v27c: PDL at every B
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(sizeof(NativeShared<R>))));
  const auto stream=at::cuda::getCurrentCUDAStream();
  // apullin change (r172): the split table at page 1 for one KV-head pair, B 2-64, and grids of more CTAs than
  // SMs (some SM runs two): w1 per mille for at most 2 x SMs CTAs (one wave), w2 above (two waves); 0 = K19.
  static const int r172_nsm=[]{int d=0,n=0;cudaGetDevice(&d);cudaDeviceGetAttribute(&n,cudaDevAttrMultiProcessorCount,d);return n;}();
  const int r172_c=int(partial.size(1))*int(lengths.size(0));
  const int r172_w=(PAGE==1&&hkv==2&&lengths.size(0)>=2&&lengths.size(0)<=64&&partial.size(1)<=32&&r172_c>r172_nsm)?
    int(std::min<int64_t>(2000,r172_c>2*r172_nsm?w2:w1)):0;
  int* const r172_t=r172_w>0&&(tmode&3)>0&&tick.numel()>=640?tick.data_ptr<int>():nullptr;
  const int r172_m=int(tmode&7)|(r172_c>2*r172_nsm?8:0);  // r172 v2: bit 3 = a two-wave grid
  if constexpr (PDL) {  // v27c: PDL launch at every B/page/ring
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(partial.size(1),hkv/2,lengths.size(0)); cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = sizeof(NativeShared<R>); cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const uint8_t*>(q.data_ptr()),positions.data_ptr<int64_t>(),lengths.data_ptr<int>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()),reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(),ks.data_ptr<float>(),partial.data_ptr<float>(),stats.data_ptr<float>(),hq,hkv,page,table.stride(0),sm_scale,r172_w,r172_m,r172_t));
  } else {
  kernel<<<dim3(partial.size(1),hkv/2,lengths.size(0)),384,sizeof(NativeShared<R>),stream>>>(
    reinterpret_cast<const uint8_t*>(q.data_ptr()),positions.data_ptr<int64_t>(),lengths.data_ptr<int>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()),reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(),ks.data_ptr<float>(),partial.data_ptr<float>(),stats.data_ptr<float>(),hq,hkv,page,table.stride(0),sm_scale,r172_w,r172_m,r172_t);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ __launch_bounds__(128) void full_combine(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int rows, int hq, int hkv, int splits, int xstride) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row < rows) finish_warp(partial, stats, qkv, out, *vs, row, hq, hkv, splits, xstride);
}

// ---------------------------------------------------------------------------------------------------------------
// Sliding-window layers (claude slide v4): a cluster of SC CTAs per (request, KV head). Every global input a CTA
// needs is requested at entry: its query, new-token and gate rows as asynchronous copies into shared memory, then
// its page entries and every K/V row of its share of the window, all in flight at once. FP8 QK and FP16 PV run on eight warps; the CTAs push their partials into the
// finishing CTA's shared memory and one cluster barrier hands each CTA its rows for RMSNorm x gate: one launch, no
// global partials, no atomics.
// 64-byte rows (one KV head): XORing the 16-byte chunk index with bits 1-2 of the row puts the same chunk of eight
// consecutive rows in eight distinct bank groups, so ldmatrix and the QK fragment loads are conflict-free.
__device__ __forceinline__ int slide_at(int row, int chunk) {
  return row * D + ((chunk ^ ((row >> 1) & 3)) << 4);
}
template<int L, int SC> struct SlideShared {
  // Keys per CTA for windows up to 2,048 (verify: 2,055 positions, whole 64-key pairs of chunks).
  static constexpr int KPC = L == 1 ? 2048 / SC : (SC == 8 ? 320 : 576);
  static constexpr int NW = L == 1 ? 8 : 4;
  static constexpr int ROWS = L == 1 ? G : 2 * G, MRW = L == 1 ? 1 : 2, RPC = ROWS / SC;
  // Keep the gathered K/V arena aligned independently of the entry buffers.
  union alignas(1024) Arena {
    struct KV {
      alignas(1024) uint8_t k[KPC * D];
      alignas(1024) uint8_t v[KPC * D];
    } kv;
    struct Part {
      float acc[NW][8 * MRW][D + 4];
      float stat[NW][8 * MRW][2];
    } part;
  } arena;
  // The partials of the RPC rows this CTA finishes, one slot per source CTA (written remotely).
  float inbox[RPC][SC][D + 2];
  // Entry copies: this CTA's query rows, the new tokens' K and V rows, the gate rows of the rows it finishes.
  uint32_t qfrag_s[8][32];  // r56: warp 0 broadcasts its Q fragments here
  alignas(16) bf16 qs[ROWS][D];
  alignas(16) bf16 kraw[L][D];
  alignas(16) bf16 vraw[L][D];
  alignas(16) bf16 gate[RPC][D];
  float cs[L][32], sn[L][32];
  alignas(16) uint8_t nk[L][D];
  alignas(16) uint8_t nv[L][D];
  alignas(8) uint64_t r148_mbox;
};

template<int L, int SC>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(L == 1 ? 256 : 128, 3) slide2(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = SlideShared<L, SC>;
  constexpr int KPC = SS::KPC, ROWS = SS::ROWS, RPC = SS::RPC, NW = SS::NW;
  // Warp roles. Decode: eight 32-key partitions of the CTA's keys, all eight heads in rows 0-7 of the MMA tile.
  // Verify: four 16-row groups (two tokens x eight heads) x two key halves.
  constexpr int RG = 1, KP = NW, MR = L == 1 ? 1 : 2, KQ = 32 * KP;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y % hkv, b = blockIdx.z;
  const int qbase = L == 1 ? 0 : (blockIdx.y / hkv) * ROWS;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  // Entry: the rows of qkv this CTA needs, as asynchronous copies (nothing else waits on them until the K/V
  // arrival): its query rows, the new tokens' K and V rows, and the gate rows of the rows it finishes.
  for (int i = tid; i < (ROWS + 2 * L + RPC) * 8; i += NW * 32) {
    const int r = i / 8, c = (i % 8) * 8;
    const bf16* src;
    bf16* dst;
    if (r < ROWS) {
      src = qkv + (int64_t(b) * L + (qbase + r) / G) * xstride + (kh * G + r % G) * D;
      dst = &sh.qs[r][0];
    } else if (r < ROWS + 2 * L) {
      const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
      src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
      dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
    } else {
      const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
      src = qkv + (int64_t(b) * L + (qbase + rr) / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
      dst = &sh.gate[g][0];
    }
    copy16(dst + c, src + c, true);
  }
  const int seq = seqlens[b];
  const int p0 = int(pos[qbase / G]), plast = int(pos[(qbase + ROWS - 1) / G]);
  int qpos[MR];
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(qbase + rg * 16 + lane / 4 + rr * 8) / G]);
  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  // Keys per CTA: whole 32-key chunks for every key partition (<= KPC for windows up to 2048).
  // Keep the 2048 old-window positions balanced. The final CTA alone handles
  // the additional seven causal positions, avoiding 320-key ranges on all CTAs.
  const int chunk = L == 1 ? min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ)
                          : ((max(1, span - (ROWS / G - 1)) + SC - 1) / SC + KQ - 1) / KQ * KQ;
  const int begin = first + rank * chunk;
  const int end = min(begin + chunk + (rank == SC - 1 ? ROWS / G - 1 : 0), plast + 1);
  const int kpc = min(KPC, (max(0, end - begin) + KQ - 1) / KQ * KQ);
  const int* pt = table + int64_t(b) * table_stride;
  // The gather: four lanes per 64-byte K and V row, every row of this CTA in flight at once. All page entries are
  // loaded before the first copy is issued. New tokens (positions >= seq) are staged below instead.
  constexpr int NP = KPC / (NW * 8);
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  if (rope)
    for (int j = warp; j < L; j += NW)
      rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  // The new tokens' K/V rows (QK-norm, RoPE, FP8), staged in every CTA; rank 0 stores them to the cache.
  for (int j = warp; j < L; j += NW) {
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = rsqrtf(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    const uint16_t kp = uint16_t(fp8(round_bf16(k0) / kscale)) |
      (uint16_t(fp8(round_bf16(k1) / kscale)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(vb2) / vscale)) | (uint16_t(fp8(__high2float(vb2) / vscale)) << 8);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    if (rank == 0 && qbase == 0) {
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  // Q as FP8 m16n8k32 A fragments, as FA3 rounds it: QK-norm, RoPE, BF16, E4M3; the query factor joins the
  // softmax scale.
  uint32_t qfrag[2][4] = {};
  if (warp == 0) {  // r56 Q1: every warp's frags are identical (RG == 1)
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = (qbase + r) / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      uint32_t packed = 0;
      #pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int d = z * 16 + (lane & 3) * 4 + e;
        float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
        if (rope) {
          const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
          a = old * cs - c * sn; c = old * sn + c * cs;
        }
        packed |= (uint32_t(fp8(round_bf16(a))) | (uint32_t(fp8(round_bf16(c))) << 8)) << (8 * e);
      }
      qfrag[z / 2][(z % 2) * 2 + rr] = packed;
    }
  }
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < 4; ++b) sh.qfrag_s[a * 4 + b][lane] = qfrag[a][b];
  }
  __syncthreads();  // the staged new-token rows and qfrag_s are visible
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < 4; ++b) qfrag[a][b] = sh.qfrag_s[a * 4 + b][lane];
  if (end > seq) {  // this CTA's keys include new tokens: place their staged rows
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += NW * 32) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }
  // This warp's keys in 32-key chunks, online softmax (FP32 statistics, FP16 weights x 2^P_SHIFT).
  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int kbeg = part * (chunk / KP);
  const int keys = part == KP - 1 ? max(0, kpc - kbeg) : min(chunk / KP, kpc);
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
    float scores[4][2 * MR] = {};
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int t = c0 + nb * 8 + lane / 4;
          const uint32_t k0 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2) + (lane & 3) * 4);
          const uint32_t k1 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2 + 1) + (lane & 3) * 4);
          full_qk<MR>(scores[nb], qfrag[kb], k0, k1);
        }
      }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= qpos[rr] && t > qpos[rr] - window ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (MR == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
        // Decode: B fragments straight from the raw FP8 tile (each warp's keys are its own). Lane column n of
        // the even MMA is dimension 2n of a 16-dimension chunk, of the odd MMA dimension 2n + 1.
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }

    }
  }

  // Every warp has finished with K/V; the arena now holds the warps' partials.
  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = lane / 4 + rr * 8;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  __syncthreads();
  // Each query row joins its KP key partitions (warps g, g + RG, ...) and is pushed into the shared memory of the
  // CTA that finishes it (slot `rank`).
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += NW) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      a0 = fmaf(wt, sh.arena.part.acc[w][lr][lane], a0);
      a1 = fmaf(wt, sh.arena.part.acc[w][lr][lane + 32], a1);
      l = fmaf(wt, ls, l);
    }
    float* dst = cluster.map_shared_rank(&sh.inbox[r % RPC][rank][0], r / RPC);
    dst[lane] = a0 * (1.f / (1 << P_SHIFT));
    dst[lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      dst[D] = m;
      dst[D + 1] = l;
    }
  }
  // Every push is visible after this barrier, and nothing remote is touched afterwards.
  cluster.sync();
  for (int i = warp; i < RPC; i += NW) {
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = vscale / denom;
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const int64_t row = (int64_t(b) * L + (qbase + r) / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(
      x * inv / (1.f + __expf(-__low2float(g2))),
      y * inv / (1.f + __expf(-__high2float(g2))));
  }
}

template<int L, int SC, bool A35 = false>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(L == 1 ? 256 : 128, 3) slide2_one_pdl(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = SlideShared<L, SC>;
  constexpr int KPC = SS::KPC, ROWS = SS::ROWS, RPC = SS::RPC, NW = SS::NW;
  // Warp roles. Decode: eight 32-key partitions of the CTA's keys, all eight heads in rows 0-7 of the MMA tile.
  // Verify: four 16-row groups (two tokens x eight heads) x two key halves.
  constexpr int RG = 1, KP = NW, MR = L == 1 ? 1 : 2, KQ = 32 * KP;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  (void)cluster;
  r148_init(&sh.r148_mbox, SC * RPC * (D + 2) * 4);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y % hkv, b = blockIdx.z;
  const int qbase = L == 1 ? 0 : (blockIdx.y / hkv) * ROWS;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  const int seq = seqlens[b];
  const int p0 = int(pos[qbase / G]), plast = int(pos[(qbase + ROWS - 1) / G]);
  int qpos[MR];
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(qbase + rg * 16 + lane / 4 + rr * 8) / G]);
  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  // Keys per CTA: whole 32-key chunks for every key partition (<= KPC for windows up to 2048).
  // Keep the 2048 old-window positions balanced. The final CTA alone handles
  // the additional seven causal positions, avoiding 320-key ranges on all CTAs.
  const int chunk = L == 1 ? min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ)
                          : ((max(1, span - (ROWS / G - 1)) + SC - 1) / SC + KQ - 1) / KQ * KQ;
  const int begin = first + rank * chunk;
  const int end = min(begin + chunk + (rank == SC - 1 ? ROWS / G - 1 : 0), plast + 1);
  const int kpc = min(KPC, (max(0, end - begin) + KQ - 1) / KQ * KQ);
  const int* pt = table + int64_t(b) * table_stride;
  // The gather: four lanes per 64-byte K and V row, every row of this CTA in flight at once. All page entries are
  // loaded before the first copy is issued. New tokens (positions >= seq) are staged below instead.
  constexpr int NP = KPC / (NW * 8);
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
  }
  // Page-index and old-cache loads above are independent of QKV.
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();  // dl_v58d: after qkv completes, so o's weight stages do not slow qkv
  // Entry: the rows of qkv this CTA needs, as asynchronous copies (nothing else waits on them until the K/V
  // arrival): its query rows, the new tokens' K and V rows, and the gate rows of the rows it finishes.
  for (int i = tid; i < (ROWS + 2 * L + RPC) * 8; i += NW * 32) {
    const int r = i / 8, c = (i % 8) * 8;
    const bf16* src;
    bf16* dst;
    if (r < ROWS) {
      src = qkv + (int64_t(b) * L + (qbase + r) / G) * xstride + (kh * G + r % G) * D;
      dst = &sh.qs[r][0];
    } else if (r < ROWS + 2 * L) {
      const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
      src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
      dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
    } else {
      const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
      src = qkv + (int64_t(b) * L + (qbase + rr) / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
      dst = &sh.gate[g][0];
    }
    copy16(dst + c, src + c, true);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  if (rope)
    for (int j = warp; j < L; j += NW)
      rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  // r177 S: r154 owner-only staging, decode alone.
  if constexpr (R177_S && L == 1) {
    const bool r154_owner = begin < end && end > seq;
    if (r154_owner && warp == NW - 1) {
      const int j = 0;
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = rsqrtf(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    const uint16_t kp = uint16_t(fp8(round_bf16(k0) / kscale)) |
      (uint16_t(fp8(round_bf16(k1) / kscale)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(vb2) / vscale)) | (uint16_t(fp8(__high2float(vb2) / vscale)) << 8);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  } else {
  // The new tokens' K/V rows (QK-norm, RoPE, FP8), staged in every CTA; rank 0 stores them to the cache.
  for (int j = warp; j < L; j += NW) {
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = rsqrtf(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    const uint16_t kp = uint16_t(fp8(round_bf16(k0) / kscale)) |
      (uint16_t(fp8(round_bf16(k1) / kscale)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(vb2) / vscale)) | (uint16_t(fp8(__high2float(vb2) / vscale)) << 8);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    if (rank == 0 && qbase == 0) {
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  }
  // Q as FP8 m16n8k32 A fragments, as FA3 rounds it: QK-norm, RoPE, BF16, E4M3; the query factor joins the
  // softmax scale.
  uint32_t qfrag[2][4] = {};
  if (warp == 0) {  // r56 Q1: every warp's frags are identical (RG == 1)
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = (qbase + r) / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      uint32_t packed = 0;
      #pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int d = z * 16 + (lane & 3) * 4 + e;
        float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
        if (rope) {
          const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
          a = old * cs - c * sn; c = old * sn + c * cs;
        }
        packed |= (uint32_t(fp8(round_bf16(a))) | (uint32_t(fp8(round_bf16(c))) << 8)) << (8 * e);
      }
      qfrag[z / 2][(z % 2) * 2 + rr] = packed;
    }
  }
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < 4; ++b) sh.qfrag_s[a * 4 + b][lane] = qfrag[a][b];
  }
  __syncthreads();  // the staged new-token rows and qfrag_s are visible
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < 4; ++b) qfrag[a][b] = sh.qfrag_s[a * 4 + b][lane];
  if (end > seq) {  // this CTA's keys include new tokens: place their staged rows
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += NW * 32) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }
  // This warp's keys in 32-key chunks, online softmax (FP32 statistics, FP16 weights x 2^P_SHIFT).
  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int kbeg = part * (chunk / KP);
  const int keys = part == KP - 1 ? max(0, kpc - kbeg) : min(chunk / KP, kpc);
  if constexpr (A35) {  // r112: session B's a35 (decode 1): S^T = K Q^T, O^T = V^T P^T, all 16 MMA rows
    static_assert(L == 1 && SC == 8, "a35's geometry is decode-only, eight CTAs per cluster");
  // a35: preserve Q normalization and E4M3 rounding, then transpose the four
  // packed dimension fragments across the four lanes of each query head.
  // Before: register z in lane t contains Q[16z + 4t : +4].
  // After: register j in lane t contains Q[16t + 4j : +4].
  uint32_t qb[4][2];
  if constexpr (L == 1 && SC == 8) {
    uint32_t w[4] = {qfrag[0][0], qfrag[0][2], qfrag[1][0], qfrag[1][2]};
    uint32_t v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t x = __shfl_xor_sync(0xffffffffu, w[j ^ 1], 1);
      v[j] = ((lane ^ j) & 1) ? x : w[j];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t x = __shfl_xor_sync(0xffffffffu, v[j ^ 2], 2);
      const uint32_t packed = ((lane ^ j) & 2) ? x : v[j];
      qb[j][0] = fp8x2_f16_lo(packed);
      qb[j][1] = fp8x2_f16_hi(packed);
    }
  }
    // a35: S^T = K Q^T (16 keys x 8 heads) and O^T = V^T P^T
    // (16 dimensions x 8 heads). Two 16-key products feed the SAME 32-key
    // eager softmax update as the original geometry. E4M3 operands widen
    // exactly to FP16; P is still rounded to FP16 with P_SHIFT = 8.
    const int g = lane >> 2, t4 = lane & 3;
    float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    float acc[4][4] = {};
    for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
      float scores[2][4] = {};
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        // slide_at's 64-byte rows need no key permutation: adjacent rows
        // occupy opposite halves of the 32 banks for these uint4 loads.
        const int kr0 = c0 + kb * 16 + g, kr1 = kr0 + 8;
        const uint4 k0 = *reinterpret_cast<const uint4*>(sh.arena.kv.k + slide_at(kr0, t4));
        const uint4 k1 = *reinterpret_cast<const uint4*>(sh.arena.kv.k + slide_at(kr1, t4));
        const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w};
        const uint32_t w1[4] = {k1.x, k1.y, k1.z, k1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          mma_f16(scores[kb], fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]),
                  fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]), qb[j][0], qb[j][1]);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int key = begin + kr0 + r * 8;
          const bool valid = key < end && key <= qpos[0] && key > qpos[0] - window;
          scores[kb][2 * r] = valid ? scores[kb][2 * r] * scale : -INFINITY;
          scores[kb][2 * r + 1] = valid ? scores[kb][2 * r + 1] * scale : -INFINITY;
        }
      }
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m = -INFINITY;
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          m = fmaxf(m, scores[kb][h]);
          m = fmaxf(m, scores[kb][h + 2]);
        }
        // Equal t4 means equal heads (2t4 and 2t4+1), eight lanes apart
        // in the logical key dimension. All 32 keys share one maximum.
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1)
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        m = fmaxf(maxima[h], m);
        const float alpha = sums[h] > 0.f ? exp2_fast(maxima[h] - m) : 0.f;
        const float mp = m - P_SHIFT;
        float total = 0.f;
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            float& s = scores[kb][h + 2 * r];
            s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
            total += s;
          }
        }
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1)
          total += __shfl_xor_sync(0xffffffffu, total, o);
        maxima[h] = m;
        sums[h] = fmaf(alpha, sums[h], total * (1.f / (1 << P_SHIFT)));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          acc[c][h] *= alpha;
          acc[c][h + 2] *= alpha;
        }
      }
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint32_t b0 = movm_trans(f16_pair(scores[kb][0], scores[kb][1]));
        const uint32_t b1 = movm_trans(f16_pair(scores[kb][2], scores[kb][3]));
        const int vr = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(vr, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o),
                    fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
          }
        }
      }
    }
    // Preserve the existing warp-partial and DSM reduction layout. Each
    // lane stores two adjacent dimensions for each of its two query heads.
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      *reinterpret_cast<float2*>(&sh.arena.part.acc[warp][2 * t4][c * 16 + 2 * g]) =
          make_float2(acc[c][0], acc[c][2]);
      *reinterpret_cast<float2*>(&sh.arena.part.acc[warp][2 * t4 + 1][c * 16 + 2 * g]) =
          make_float2(acc[c][1], acc[c][3]);
    }
    if (g == 0) {
      sh.arena.part.stat[warp][2 * t4][0] = maxima[0];
      sh.arena.part.stat[warp][2 * t4][1] = sums[0];
      sh.arena.part.stat[warp][2 * t4 + 1][0] = maxima[1];
      sh.arena.part.stat[warp][2 * t4 + 1][1] = sums[1];
    }
  }
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; !A35 && c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
    float scores[4][2 * MR] = {};
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int t = c0 + nb * 8 + lane / 4;
          const uint32_t k0 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2) + (lane & 3) * 4);
          const uint32_t k1 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2 + 1) + (lane & 3) * 4);
          full_qk<MR>(scores[nb], qfrag[kb], k0, k1);
        }
      }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= qpos[rr] && t > qpos[rr] - window ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (MR == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
        // Decode: B fragments straight from the raw FP8 tile (each warp's keys are its own). Lane column n of
        // the even MMA is dimension 2n of a 16-dimension chunk, of the odd MMA dimension 2n + 1.
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }

    }
  }

  // Every warp has finished with K/V; the arena now holds the warps' partials.
  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < (A35 ? 0 : MR); ++rr) {
    const int r = lane / 4 + rr * 8;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  __syncthreads();
  // Each query row joins its KP key partitions (warps g, g + RG, ...) and is pushed into the shared memory of the
  // CTA that finishes it (slot `rank`).
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += NW) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      a0 = fmaf(wt, sh.arena.part.acc[w][lr][lane], a0);
      a1 = fmaf(wt, sh.arena.part.acc[w][lr][lane + 32], a1);
      l = fmaf(wt, ls, l);
    }
    const float r148_v0 = a0 * (1.f / (1 << P_SHIFT));
    const float r148_v1 = a1 * (1.f / (1 << P_SHIFT));
    r148_push(&sh.inbox[r % RPC][rank][0], r / RPC, &sh.r148_mbox, r148_v0, r148_v1, m, l, lane);
  }
  __syncthreads();
  r148_wait(&sh.r148_mbox);
  for (int i = warp; i < RPC; i += NW) {
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = vscale / denom;
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const int64_t row = (int64_t(b) * L + (qbase + r) / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(
      x * inv / (1.f + __expf(-__low2float(g2))),
      y * inv / (1.f + __expf(-__high2float(g2))));
  }
}


__device__ __forceinline__ float r71_load_scale(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t r71_load_gate(const bf16* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float2 r71_load_partial(const float* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
  return v;
}

// More than 64 splits (B = 1): one 256-thread CTA per output row. Each thread holds one split's stats; warps
// stride over the splits' partials with two dimensions per lane, and warp 0 finishes the row.
template<bool PDL = false>
__global__ __launch_bounds__(256) void r60_combine_bulk(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int splits, int xstride) {
  extern __shared__ __align__(128) uint8_t r60_storage[];
  float* staged=reinterpret_cast<float*>(r60_storage);
  uint64_t* bar=reinterpret_cast<uint64_t*>(r60_storage+65536);
  __shared__ float weight[256], red[8][D], wmax[8], wden[8];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  // r71: independent scale and gate loads overlap stats and partials; only warp 0 uses gates.
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  if constexpr (PDL) cudaGridDependencySynchronize();  // r91: gate/scale before acquire, TMA after
  // Make the barrier's initialization visible to the async proxy before the bulk copy completes on it (the fence
  // every other bulk-copy kernel here issues; flagged by the r60 review).
  if(tid==0){native_init(bar,1);asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");}
  __syncthreads();
  if(tid==0){
    uint32_t addr=uint32_t(__cvta_generic_to_shared(bar));
    uint32_t dst=uint32_t(__cvta_generic_to_shared(staged));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],65536;"::"r"(addr):"memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],65536,[%2];"::"r"(dst),"l"(pv),"r"(addr):"memory");
  }
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (tid < splits) s2 = load2(st + tid * 2);
  cudaTriggerProgrammaticLaunchCompletion();  // dl_v58d: o (PDL at 1 token) may go resident during the combine
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float m = wmax[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) m = fmaxf(m, wmax[w]);
  const float w = tid < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[tid] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[warp] = wd;
  __syncthreads();
  wait_arrival(bar,0u);
  r166_discard(pv+(2*tid)*32);r166_discard(pv+(2*tid+1)*32);  // r166 (C): the staged row's 512 lines
  if(splits%16==0&&tid<splits/16)r166_discard(st+tid*32);    // and its stats (16 lines at 256 splits)
  float2 a=make_float2(0.f,0.f);
  #pragma unroll
  for(int i=0;i<32;++i){
    const int s=warp+i*8;
    float2 v=*reinterpret_cast<const float2*>(staged+s*64+2*lane);
    float ws=weight[s];a.x=fmaf(ws,v.x,a.x);a.y=fmaf(ws,v.y,a.y);
  }
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < 8; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = vscale / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__low2float(gate_pair))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__high2float(gate_pair))));
}
__global__ __launch_bounds__(256) void full_combine_wide(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int splits, int xstride) {
  __shared__ float weight[256], red[8][D], wmax[8], wden[8];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  // r71: independent scale and gate loads overlap stats and partials; only warp 0 uses gates.
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (tid < splits) s2 = load2(st + tid * 2);
  cudaTriggerProgrammaticLaunchCompletion();  // dl_v58d: o (PDL at 1 token) may go resident during the combine
  // All of this warp's (at most 32) partial loads are issued before any is consumed.
  float2 v[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int s = warp + i * 8;
    v[i] = s < splits ? r71_load_partial(pv + s * D + 2 * lane) : make_float2(0.f, 0.f);
  }
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float m = wmax[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) m = fmaxf(m, wmax[w]);
  const float w = tid < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[tid] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[warp] = wd;
  __syncthreads();
  float2 a = make_float2(0.f, 0.f);
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int s = warp + i * 8;
    const float ws = s < splits ? weight[s] : 0.f;
    a.x = fmaf(ws, v[i].x, a.x); a.y = fmaf(ws, v[i].y, a.y);
  }
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < 8; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = vscale / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__low2float(gate_pair))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__high2float(gate_pair))));
}

template<int S, bool PDL = false> __global__ __launch_bounds__(128) void r60_combine_warp(
    const float* __restrict__ partial,const float* __restrict__ stats,
    const bf16* __restrict__ qkv,bf16* __restrict__ out,const float* __restrict__ vs,
    int rows,int hq,int hkv,int xstride) {
  int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
  if(row>=rows)return;
  const float* st=stats+int64_t(row)*S*2;
  const float* pv=partial+int64_t(row)*S*64;
  const float vscale = r71_load_scale(vs);
  const uint32_t gate_raw = r71_load_gate(qkv+int64_t(row/hq)*xstride+(hq+2*hkv)*64+(row%hq)*64+lane*2);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  if constexpr (PDL) cudaGridDependencySynchronize();  // r91: independent gate/scale loads before acquire
  float2 meta=lane<S?load2(st+lane*2):make_float2(-INFINITY,0.f);
  float2 v[S];
  #pragma unroll
  for(int s=0;s<S;++s)v[s]=r71_load_partial(pv+s*64+lane*2);
  float m=max_group<32>(meta.x);
  float w=lane<S&&meta.y>0?exp2_fast(meta.x-m):0.f;
  float denom=sum_group<32>(w*meta.y);
  float x=0,y=0;
  #pragma unroll
  for(int s=0;s<S;++s){float a=__shfl_sync(0xffffffffu,w,s);x=fmaf(a,v[s].x,x);y=fmaf(a,v[s].y,y);}
  __syncwarp();  // r166 (C): every lane's partial and stats loads are consumed: drop the row's lines from L2
  for(int l=lane;l<2*S;l+=32)r166_discard(pv+l*32);  // S x 256 B, the row's own lines
  if constexpr(S%16==0){if(lane<S/16)r166_discard(st+lane*32);}  // stats: whole lines of this row only
  float sc=vscale/denom;
  x=round_bf16(x*sc);y=round_bf16(y*sc);
  float inv=rsqrtf(sum_group<32>(x*x+y*y)*(1.f/64)+1e-5f);
  bf16* dst=out+int64_t(row)*64+lane*2;
  dst[0]=__float2bfloat16_rn(x*inv/(1.f+__expf(-__low2float(gate_pair))));
  dst[1]=__float2bfloat16_rn(y*inv/(1.f+__expf(-__high2float(gate_pair))));
}

template<int SPLITS, bool PDL = false>
__global__ __launch_bounds__(128) void full_combine_fixed(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int unused_splits, int xstride) {
  constexpr int splits = SPLITS, W = 4;
  __shared__ float weight[W * 32], red[W][D], wmax[W], wden[W];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  // r71: independent scale and gate loads overlap stats and partials; only warp 0 uses gates.
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  if constexpr (PDL) cudaGridDependencySynchronize();  // r91: gate and scale precede acquire
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (tid < splits) s2 = load2(st + tid * 2);
  // All of this warp's (at most 32) partial loads are issued before any is consumed.
  float2 v[(SPLITS + W - 1) / W];
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    v[i] = s < splits ? r71_load_partial(pv + s * D + 2 * lane) : make_float2(0.f, 0.f);
  }
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float m = wmax[0];
  #pragma unroll
  for (int w = 1; w < W; ++w) m = fmaxf(m, wmax[w]);
  const float w = tid < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[tid] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[warp] = wd;
  __syncthreads();
  float2 a = make_float2(0.f, 0.f);
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    const float ws = s < splits ? weight[s] : 0.f;
    a.x = fmaf(ws, v[i].x, a.x); a.y = fmaf(ws, v[i].y, a.y);
  }
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < W; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = vscale / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__low2float(gate_pair))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__high2float(gate_pair))));
}


__global__ __launch_bounds__(128) void full_combine_small(
    const float* __restrict__ partial, const float* __restrict__ stats,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int unused_splits, int xstride) {
  constexpr int SPLITS = 16, W = 4;
  const int splits = unused_splits;
  __shared__ float weight[W * 32], red[W][D], wmax[W], wden[W];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * splits * 2;
  const float* pv = partial + int64_t(row) * splits * D;
  float2 s2 = make_float2(-INFINITY, 0.f);
  if (tid < splits) s2 = load2(st + tid * 2);
  const float wm = max_group<32>(s2.x);
  if (lane == 0) wmax[warp] = wm;
  __syncthreads();
  float m = wmax[0];
  #pragma unroll
  for (int w = 1; w < W; ++w) m = fmaxf(m, wmax[w]);
  const float w = tid < splits && s2.y > 0.f ? exp2_fast(s2.x - m) : 0.f;
  weight[tid] = w;
  const float wd = sum_group<32>(w * s2.y);
  if (lane == 0) wden[warp] = wd;
  __syncthreads();
  // All of this warp's (at most 32) partial loads are issued before any is consumed.
  float2 v[(SPLITS + W - 1) / W];
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    v[i] = s < splits ? load2(pv + s * D + 2 * lane) : make_float2(0.f, 0.f);
  }
  float2 a = make_float2(0.f, 0.f);
  #pragma unroll
  for (int i = 0; i < (SPLITS + W - 1) / W; ++i) {
    const int s = warp + i * W;
    const float ws = s < splits ? weight[s] : 0.f;
    a.x = fmaf(ws, v[i].x, a.x); a.y = fmaf(ws, v[i].y, a.y);
  }
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < W; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = *vs / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  const bf16* g = qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane;
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__bfloat162float(g[0]))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__bfloat162float(g[1]))));
}


template<bool ROPE, bool PDL = false, bool QF16 = false>
__global__ __launch_bounds__(128) void prepare_full(
    // r176: qkv is not __restrict__ (full_split's rule): with PDL the qkv projection writes it in the same
    // replay, so its reads after the grid wait take the coherent path, never the read-only (.nc) one.
    const bf16* qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc,
    uint8_t* __restrict__ q, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const float* __restrict__ freq, int tokens, int hq, int hkv, int xstride) {
  if constexpr (PDL) {
    cudaTriggerProgrammaticLaunchCompletion();  // r91: old-cache work may start
    cudaGridDependencySynchronize();  // r91: QKV loads below require complete projection writes
  }
  const int lane = threadIdx.x & 31;
  const int u = blockIdx.x * 4 + threadIdx.x / 32;
  if (u >= tokens * (hq + hkv)) return;
  const int tok = u / (hq + hkv), h = u % (hq + hkv);
  const bf16* src = qkv + int64_t(tok) * xstride + h * D;
  float a = __bfloat162float(src[2 * lane]), b = __bfloat162float(src[2 * lane + 1]);
  const float inv = rsqrtf(sum_group<32>(a * a + b * b) * (1.f / D) + 1e-5f);
  a *= inv; b *= inv;
  if constexpr (ROPE) {
    // Adjacent components form an interleaved RoPE pair. Rotate the FP32
    // normalized values before the BF16 activation boundary, as FusedQKNorm
    // and the already-validated sliding kernel do. Q's factor stays in FA3's
    // softmax scale; it must not be applied again before the FP8 cast.
    float sn, cs;
    rope_sincos(float(positions[tok]) * freq[lane], &sn, &cs);
    const float old = a;
    a = old * cs - b * sn; b = old * sn + b * cs;
  }
  a = round_bf16(a); b = round_bf16(b);
  if (h < hq) {
    if constexpr (QF16) {  // r185: that BF16 value as F16, exactly (|q| <= 8): no E4M3 step
      *reinterpret_cast<uint32_t*>(q + ((int64_t(tok) * hq + h) * D + 2 * lane) * 2) = f16_pair(a, b);
    } else {
    const uint16_t p = uint16_t(fp8(a)) | (uint16_t(fp8(b)) << 8);
    *reinterpret_cast<uint16_t*>(q + (int64_t(tok) * hq + h) * D + 2 * lane) = p;
    }
  } else {
    const int kh = h - hq;
    const bf16* v = qkv + int64_t(tok) * xstride + (hq + hkv + kh) * D;
    const float ki = 1.f / *ks, vi = 1.f / *vs;
    const uint16_t kp = uint16_t(fp8(a * ki)) | (uint16_t(fp8(b * ki)) << 8);
    const uint16_t vp = uint16_t(fp8(__bfloat162float(v[2 * lane]) * vi)) |
      (uint16_t(fp8(__bfloat162float(v[2 * lane + 1]) * vi)) << 8);
    const int64_t off = (loc[tok] * hkv + kh) * D + 2 * lane;
    *reinterpret_cast<uint16_t*>(kc + off) = kp;
    *reinterpret_cast<uint16_t*>(vc + off) = vp;
  }
}

__device__ __forceinline__ float as_bf16(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float as_bf16(__half x) { return round_bf16(__half2float(x)); }
template<typename T>
__global__ __launch_bounds__(128) void post_full(const T* __restrict__ att,
    const bf16* __restrict__ qkv, bf16* __restrict__ out, int rows,
    int hq, int hkv, int xstride) {
  const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows) return;
  const float a = as_bf16(att[int64_t(row) * D + 2 * lane]);
  const float b = as_bf16(att[int64_t(row) * D + 2 * lane + 1]);
  const float inv = rsqrtf(sum_group<32>(a * a + b * b) * (1.f / D) + 1e-5f);
  const bf16* g = qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D;
  const uint32_t p = bf16_pair(
    a * inv / (1.f + __expf(-__bfloat162float(g[2 * lane]))),
    b * inv / (1.f + __expf(-__bfloat162float(g[2 * lane + 1]))));
  *reinterpret_cast<uint32_t*>(out + int64_t(row) * D + 2 * lane) = p;
}
template<int L, int SC> void launch_slide2(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope) {
  auto kernel = slide2<L, SC>;
  const int smem = int(sizeof(SlideShared<L, SC>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<dim3(SC, hkv * (L == 1 ? 1 : 4), qkv.size(0)), SlideShared<L, SC>::NW * 32, smem, stream>>>(
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template<int L, int N, int PAGE, int R, bool FUSE = false, bool PDL = false> void launch_full_split(torch::Tensor q,
    torch::Tensor positions, torch::Tensor lengths, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor partial, torch::Tensor stats,
    int hq, int hkv, int page, float sm_scale, const bf16* qkv = nullptr, const int64_t* loc = nullptr,
    const float* vsc = nullptr, int xstride = 0) {
  auto kernel = full_split<L, N, PAGE, R, FUSE, PDL>;
  // Gathered cache rows bypass L1. Prefer shared capacity for resident CTAs.
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (sizeof(FullShared<L, N, R>) > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      int(sizeof(FullShared<L, N, R>))));
  const auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (PDL) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(partial.size(1), hkv / 2, lengths.size(0)); cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = sizeof(FullShared<L, N, R>); cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    FUSE ? nullptr : reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(),
    lengths.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hq, hkv, page, table.stride(0), sm_scale, qkv, loc, vsc, xstride));
  } else {
  kernel<<<dim3(partial.size(1), hkv / 2, lengths.size(0)), 256, sizeof(FullShared<L, N, R>), stream>>>(
    FUSE ? nullptr : reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(),
    lengths.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hq, hkv, page, table.stride(0), sm_scale, qkv, loc, vsc, xstride);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<int PAGE, int R, bool PDL = false> void launch_full_dec(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor partial,
    torch::Tensor stats, int hq, int hkv, int page, float sm_scale) {
  // v28b: PDL launcher; complete tensor parameter list above.
  auto kernel = full_dec<PAGE, R, PDL>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (sizeof(FullShared<1, 64, R>) > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      int(sizeof(FullShared<1, 64, R>))));
  const auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (PDL) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(partial.size(1), hkv / 2, lengths.size(0)); cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = sizeof(FullShared<1, 64, R>); cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
    reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), table.data_ptr<int>(),
    ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(), hq, hkv, page, table.stride(0), sm_scale));
  } else {
  kernel<<<dim3(partial.size(1), hkv / 2, lengths.size(0)), 256, sizeof(FullShared<1, 64, R>), stream>>>(
    reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
    reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), table.data_ptr<int>(),
    ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(), hq, hkv, page, table.stride(0), sm_scale);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<class Kernel, class... Args>
void r91_secondary(Kernel kernel, dim3 grid, dim3 block, int smem,
                   cudaStream_t stream, Args... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem;
  cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

// apullin change (r167): a residency cap for one launch (host code only). The smallest dynamic shared-memory request
// >= smem (128-byte steps) at which at most cap CTAs of kernel fit on an SM; the bytes past the kernel's own size are
// never touched, so the kernel and its SASS are unchanged. A PDL secondary launched early behind a kernel that frees
// SMs gradually otherwise piles up to its occupancy on the first SMs freed (r164; r167's census: d1f's full_dec_fused
// put its 256 CTAs on 88 SMs, 3 each). A cap the device cannot reach keeps the kernel's own request.
template<class Kernel>
int r167_cap_smem(Kernel kernel, int threads, int smem, int cap) {
  int dev = 0, optin = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  cudaFuncAttributes fa;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel));
  const int top = optin - int(fa.sharedSizeBytes);
  if (top <= smem) return smem;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, top));
  auto occ = [&](int s) {
    int o = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, kernel, threads, s));
    return o;
  };
  if (occ(smem) <= cap) return smem;
  const int otop = occ(top);
  if (otop < 1 || otop > cap) return smem;
  int lo = smem, hi = top;
  while (hi - lo > 128) {
    const int mid = (lo + hi) / 2 / 128 * 128;
    if (mid <= lo) break;
    if (occ(mid) > cap) lo = mid; else hi = mid;
  }
  return hi;
}

template<int PAGE, int R> void launch_full_verify_v3(torch::Tensor q, torch::Tensor positions,
    torch::Tensor lengths, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor partial, torch::Tensor stats, int hq, int hkv, int page, float sm_scale) {
  auto kernel = full_verify_v3<PAGE, R>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    int(sizeof(VerifySharedV3<R>))));
  const auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<dim3(partial.size(1), hkv / 2, lengths.size(0)), 256, sizeof(VerifySharedV3<R>), stream>>>(
    reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()), reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hq, hkv, page, table.stride(0), sm_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// Warpgroup MMA (verify): a shared-memory matrix descriptor (start address >> 4, leading / stride byte offsets
// >> 4, swizzle mode 1 = 128B, 2 = 64B), FP8 QK with the query in registers and the K tile (keys x 64 bytes,
// 64B swizzle: slide_at) as a K-major B, FP16 PV with P in registers and V converted to FP16 (keys x 128 bytes,
// 128B swizzle: tile_at) as an MN-major B.
__device__ __forceinline__ uint64_t wg_desc(const void* p, int lbo, int sbo, int mode) {
  const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
  return uint64_t((a & 0x3ffffu) >> 4) | (uint64_t(lbo >> 4) << 16) | (uint64_t(sbo >> 4) << 32) |
         (uint64_t(mode) << 62);
}
__device__ __forceinline__ void wg_qk(float (&c)[4][4], const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "{%16,%17,%18,%19}, %20, 1, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc) : "memory");
}
__device__ __forceinline__ void wg_qk64(float (&c)[8][4], const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3])
    ,
      "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]), "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]), "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]), "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc) : "memory");
}
__device__ __forceinline__ void wg_pv(float (&c)[8][4], const uint32_t (&a)[4], uint64_t bdesc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
    : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
      "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
      "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
      "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
      "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
      "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
      "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
      "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc) : "memory");
}
// Compiler-only fences: keep registers a pending wgmma reads or writes in place until wait_group.
template<int R, int C> __device__ __forceinline__ void wg_keep(float (&c)[R][C]) {
  #pragma unroll
  for (int i = 0; i < R; ++i)
    #pragma unroll
    for (int j = 0; j < C; ++j) asm volatile("" : "+f"(c[i][j]) :: "memory");
}
template<int R> __device__ __forceinline__ void wg_keep_u(uint32_t (&a)[R][4]) {
  #pragma unroll
  for (int i = 0; i < R; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
}


// r26: SC8/NW4 with one Q-fragment producer warp (decode only).
template<int L, int SC, int NW = 8> struct DecodeShared {
  // Keys per CTA for windows up to 2,048 (verify: 2,055 positions, whole 64-key pairs of chunks).
  static constexpr int KPC = L == 1 ? 2048 / SC : (SC == 8 ? 320 : 576);
  static constexpr int ROWS = L * G, MRW = L == 1 ? 1 : 2, RPC = ROWS / SC;
  // The wgmma operands need their swizzle atoms on 1024-byte boundaries (the arena starts the storage).
  union alignas(1024) Arena {
    struct KV {
      alignas(1024) uint8_t k[KPC * D];
      alignas(1024) uint8_t v[KPC * D];
      // Verify only: V converted once per CTA to FP16 [key][64] (tile_at = the 128B swizzle), the PV wgmma's B.
      alignas(1024) uint16_t vh[L == 1 ? 8 : KPC * D];
    } kv;
    struct Part {
      float acc[NW][8 * MRW][D + 4];
      float stat[NW][8 * MRW][2];
    } part;
  } arena;
  // The partials of the RPC rows this CTA finishes, one slot per source CTA (written remotely).
  float inbox[RPC][SC][D + 2];
  // Entry copies: this CTA's query rows, the new tokens' K and V rows, the gate rows of the rows it finishes.
  uint32_t qfrag_s[L == 1 ? 8 : 1][32];
  alignas(16) bf16 qs[ROWS][D];
  alignas(16) bf16 kraw[L][D];
  alignas(16) bf16 vraw[L][D];
  alignas(16) bf16 gate[RPC][D];
  float cs[L][32], sn[L][32];
  alignas(16) uint8_t nk[L][D];
  alignas(16) uint8_t nv[L][D];
  alignas(8) uint64_t r148_mbox;
};

__device__ __forceinline__ unsigned long long r147_timer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

template<int L, int SC, int NW = 8, int Q1 = 0, int ARM = 0>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(NW * 32, L == 1 ? 3 : 2) slide_decode(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = DecodeShared<L, SC, NW>;
  constexpr int KPC = SS::KPC, ROWS = L * G, RPC = SS::RPC;
  // Warp roles. Decode: eight 32-key partitions of the CTA's keys, all eight heads in rows 0-7 of the MMA tile.
  // Verify: four 16-row groups (two tokens x eight heads) x two key halves.
  constexpr int RG = L == 1 ? 1 : 4, KP = NW / RG, MR = L == 1 ? 1 : 2, KQ = 32 * KP;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  (void)cluster;
  r148_init(&sh.r148_mbox, SC * RPC * (D + 2) * 4);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y, b = blockIdx.z;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  const int seq = seqlens[b];
  const int p0 = int(pos[0]), plast = int(pos[L - 1]);
  int qpos[MR];
  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  // Keys per CTA: whole 32-key chunks for every key partition (<= KPC for windows up to 2048).
  const int kpc = min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ);
  const int begin = first + rank * kpc;
  const int end = min(begin + kpc, plast + 1);
  const int* pt = table + int64_t(b) * table_stride;
  // The gather: four lanes per 64-byte K and V row, every row of this CTA in flight at once. All page entries are
  // loaded before the first copy is issued. New tokens (positions >= seq) are staged below instead.
  constexpr int NP = KPC / (NW * 8);
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + NW * 8 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  if constexpr (ARM == 2) cudaGridDependencySynchronize();
  unsigned long long t0 = 0, phase = 0;
  if constexpr (ARM >= 3) {
    t0 = r147_timer();
    constexpr unsigned int ns = ARM == 3 ? 500 : ARM == 4 ? 600 : 700;
    phase = ((static_cast<unsigned int>((b * SC + rank) * 2654435761u) >> 29) * ns) / 8;
  }
  for (int i = 0; i < NP; ++i) {
    if constexpr (ARM >= 3) {
      constexpr unsigned long long ns = ARM == 3 ? 500 : ARM == 4 ? 600 : 700;
      if (i > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
      if constexpr (ARM != 6) {
        const unsigned long long due = t0 + phase + i * ns;
        while (r147_timer() < due) __nanosleep(64);
      }
    }
    const int t = (tid >> 2) + NW * 8 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
    if constexpr (ARM >= 3) asm volatile("cp.async.commit_group;" ::: "memory");
  }
  // Page-index and old-cache loads above are independent of QKV.
  cudaGridDependencySynchronize();
  if constexpr (ARM == 4) cudaTriggerProgrammaticLaunchCompletion();  // r168 (c): decode 16: o may launch now
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(rg * 16 + lane / 4 + rr * 8) / G]);
  // Entry: the rows of qkv this CTA needs, as asynchronous copies (nothing else waits on them until the K/V
  // arrival): its query rows, the new tokens' K and V rows, and the gate rows of the rows it finishes.
  for (int i = tid; i < (ROWS + 2 * L + RPC) * 8; i += NW * 32) {
    const int r = i / 8, c = (i % 8) * 8;
    const bf16* src;
    bf16* dst;
    if (r < ROWS) {
      src = qkv + (int64_t(b) * L + r / G) * xstride + (kh * G + r % G) * D;
      dst = &sh.qs[r][0];
    } else if (r < ROWS + 2 * L) {
      const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
      src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
      dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
    } else {
      const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
      src = qkv + (int64_t(b) * L + rr / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
      dst = &sh.gate[g][0];
    }
    copy16(dst + c, src + c, true);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  if (rope)
    for (int j = warp; j < L; j += NW)
      rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  // The new tokens' K/V rows (QK-norm, RoPE, FP8), staged in every CTA; rank 0 stores them to the cache.
  if (warp < L && (ARM == 0 || (begin <= seq && seq < end))) {
    const int j = warp;
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = rsqrtf(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    const uint16_t kp = uint16_t(fp8(round_bf16(k0) / kscale)) |
      (uint16_t(fp8(round_bf16(k1) / kscale)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(vb2) / vscale)) | (uint16_t(fp8(__high2float(vb2) / vscale)) << 8);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    if (ARM != 0 || rank == 0) {
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  // Q as FP8 m16n8k32 A fragments, as FA3 rounds it: QK-norm, RoPE, BF16, E4M3; the query factor joins the
  // softmax scale.
  uint32_t qfrag[2][4] = {};
  if (L != 1 || Q1 == 0 || warp == 0) {
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = r / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      uint32_t packed = 0;
      #pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int d = z * 16 + (lane & 3) * 4 + e;
        float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
        if (rope) {
          const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
          a = old * cs - c * sn; c = old * sn + c * cs;
        }
        packed |= (uint32_t(fp8(round_bf16(a))) | (uint32_t(fp8(round_bf16(c))) << 8)) << (8 * e);
      }
      qfrag[z / 2][(z % 2) * 2 + rr] = packed;
    }
  }
  if constexpr (L == 1 && Q1 == 1) {
    #pragma unroll
    for (int a = 0; a < 2; ++a)
      #pragma unroll
      for (int b = 0; b < 4; ++b) sh.qfrag_s[a * 4 + b][lane] = qfrag[a][b];
  }
  }
  __syncthreads();  // the staged new-token rows and qfrag_s are visible
  if constexpr (L == 1 && Q1 == 1) {
    #pragma unroll
    for (int a = 0; a < 2; ++a)
      #pragma unroll
      for (int b = 0; b < 4; ++b) qfrag[a][b] = sh.qfrag_s[a * 4 + b][lane];
  }
  if (end > seq) {  // this CTA's keys include new tokens: place their staged rows
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += NW * 32) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }
  if constexpr (L != 1) {
    // Verify: convert V once for the four row groups (exact E4M3 -> FP16), then ldmatrix.trans reads it.
    for (int i = tid; i < kpc * (D / 4); i += NW * 32) {
      const int t = i / (D / 4), c4 = (i % (D / 4)) * 4;
      const uint32_t packed = *reinterpret_cast<const uint32_t*>(sh.arena.kv.v + slide_at(t, c4 >> 4) + (c4 & 15));
      *reinterpret_cast<uint2*>(&sh.arena.kv.vh[0] + tile_at(t, c4, D)) =
          make_uint2(fp8x2_f16_lo(packed), fp8x2_f16_hi(packed));
    }
    __syncthreads();
    // wgmma reads K (cp.async + patch stores) and the FP16 V through the async proxy.
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }

  // This warp's keys in 32-key chunks, online softmax (FP32 statistics, FP16 weights x 2^P_SHIFT).
  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int keys = kpc / KP, kbeg = part * keys;
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += 32) {
    float scores[4][2 * MR] = {};
    if constexpr (L == 1) {
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int t = c0 + nb * 8 + lane / 4;
          const uint32_t k0 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2) + (lane & 3) * 4);
          const uint32_t k1 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2 + 1) + (lane & 3) * 4);
          full_qk<MR>(scores[nb], qfrag[kb], k0, k1);
        }
      }
    } else {
      // Verify: this warpgroup's 64 rows x 32 keys, two k32 steps over the 64-byte K rows (64B swizzle, 8-row
      // groups 512 bytes apart). The accumulator layout per warp is mma.sync's, so the softmax below is shared.
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      wg_qk(scores, qfrag[0], wg_desc(sh.arena.kv.k + c0 * D, 16, 512, 2));
      wg_qk(scores, qfrag[1], wg_desc(sh.arena.kv.k + c0 * D + 32, 16, 512, 2));
      asm volatile("wgmma.commit_group.sync.aligned;\n"
                   "wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      wg_keep(scores);
      wg_keep_u(qfrag);
    }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= qpos[rr] && t > qpos[rr] - window ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (MR == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
      if constexpr (L == 1) {
        // Decode: B fragments straight from the raw FP8 tile (each warp's keys are its own). Lane column n of
        // the even MMA is dimension 2n of a 16-dimension chunk, of the odd MMA dimension 2n + 1.
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }
      } else {
        // Verify: P (registers, mma.sync A layout per warp) x 16 keys of the FP16 V copy (MN-major, 128B swizzle,
        // 8-key groups 1024 bytes apart) on the warpgroup's 64 x 64 output.
        uint32_t pa[1][4] = {{p[0], p[1], p[2], p[3]}};
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        wg_pv(acc, pa[0], wg_desc(&sh.arena.kv.vh[0] + (c0 + kb * 16) * D, 128, 1024, 1));
        asm volatile("wgmma.commit_group.sync.aligned;\n"
                     "wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        wg_keep(acc);
        wg_keep_u(pa);
      }
    }
  }

  // Every warp has finished with K/V; the arena now holds the warps' partials.
  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = lane / 4 + rr * 8;
    if constexpr (L == 1) {
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    } else {
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int d = nb * 8 + (lane & 3) * 2;
        sh.arena.part.acc[warp][r][d] = acc[nb][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[nb][rr * 2 + 1];
      }
    }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  __syncthreads();
  // Each query row joins its KP key partitions (warps g, g + RG, ...) and is pushed into the shared memory of the
  // CTA that finishes it (slot `rank`).
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += NW) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      a0 = fmaf(wt, sh.arena.part.acc[w][lr][lane], a0);
      a1 = fmaf(wt, sh.arena.part.acc[w][lr][lane + 32], a1);
      l = fmaf(wt, ls, l);
    }
    const float r148_v0 = a0 * (1.f / (1 << P_SHIFT));
    const float r148_v1 = a1 * (1.f / (1 << P_SHIFT));
    r148_push(&sh.inbox[r % RPC][rank][0], r / RPC, &sh.r148_mbox, r148_v0, r148_v1, m, l, lane);
  }
  __syncthreads();
  r148_wait(&sh.r148_mbox);
  for (int i = warp; i < RPC; i += NW) {
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = vscale / denom;
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const int64_t row = (int64_t(b) * L + r / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(
      x * inv / (1.f + __expf(-__low2float(g2))),
      y * inv / (1.f + __expf(-__high2float(g2))));
  }
}

template<int L, int SC, int NW = 8, int Q1 = 0, int ARM = 0> void launch_slide_decode(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope) {
  auto kernel = slide_decode<L, SC, NW, Q1, ARM>;
  const int smem = int(sizeof(DecodeShared<L, SC, NW>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed=1;
  cudaLaunchConfig_t cfg{}; cfg.gridDim=dim3(SC, hkv, qkv.size(0)); cfg.blockDim=NW * 32; cfg.dynamicSmemBytes=smem; cfg.stream=stream; cfg.attrs=&attr; cfg.numAttrs=1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<int L, int SC> struct FusedShared {
  // Keys per CTA for windows up to 2,048 (verify: 2,055 positions, whole 64-key pairs of chunks).
  static constexpr int KPC = L == 1 ? 2048 / SC : (SC == 8 ? 320 : SC == 4 ? 576 : 1088);
  static constexpr int ROWS = L * G, MRW = L == 1 ? 1 : 2, RPC = ROWS / SC;
  // The wgmma operands need their swizzle atoms on 1024-byte boundaries (the arena starts the storage).
  union alignas(1024) Arena {
    struct KV {
      alignas(1024) uint8_t k[KPC * D];
      alignas(1024) uint8_t v[KPC * D];
      // Verify only: V converted once per CTA to FP16 [key][64] (tile_at = the 128B swizzle), the PV wgmma's B.
      
    } kv;
    struct Part {
      float acc[8][8 * MRW][D + 4];
      float stat[8][8 * MRW][2];
    } part;
  } arena;
  // The partials of the RPC rows this CTA finishes, one slot per source CTA (written remotely).
  float inbox[RPC][SC][D + 2];
  // Entry copies: this CTA's query rows, the new tokens' K and V rows, the gate rows of the rows it finishes.
  alignas(16) bf16 qs[ROWS][D];
  alignas(16) bf16 gate[RPC][D];
  alignas(16) bf16 kraw[L][D];
  alignas(16) bf16 vraw[L][D];
  float cs[L][32], sn[L][32];
  alignas(16) uint8_t nk[L][D];
  alignas(16) uint8_t nv[L][D];
};


template<int L, int SC>
__global__ void __cluster_dims__(SC, 1, 1) __launch_bounds__(256, L == 1 ? 3 : 2) slide4(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc, const int* __restrict__ seqlens,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, const float* __restrict__ vs, const float* __restrict__ freq,
    bf16* __restrict__ out, int hq, int hkv, int page, int table_stride, int xstride,
    int window, float qfactor, float sm_scale, bool rope) {
  using SS = FusedShared<L, SC>;
  constexpr int KPC = SS::KPC, ROWS = L * G, RPC = SS::RPC;
  // Warp roles. Decode: eight 32-key partitions of the CTA's keys, all eight heads in rows 0-7 of the MMA tile.
  // Verify: four 16-row groups (two tokens x eight heads) x two key halves.
  constexpr int RG = L == 1 ? 1 : 4, KP = 8 / RG, MR = L == 1 ? 1 : 2, TILE = L == 1 ? 32 : 64, NB = TILE / 8, KQ = TILE * KP;
  extern __shared__ __align__(1024) uint8_t slide_storage[];
  SS& sh = *reinterpret_cast<SS*>(slide_storage);
  cg::cluster_group cluster = cg::this_cluster();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, kh = blockIdx.y, b = blockIdx.z;
  const int rg = warp % RG, part = warp / RG;
  const int64_t* pos = positions + int64_t(b) * L;

  // Entry: the rows of qkv this CTA needs, as asynchronous copies (nothing else waits on them until the K/V
  // arrival): its query rows, the new tokens' K and V rows, and the gate rows of the rows it finishes.
  for (int i = tid; i < (ROWS + 2 * L + RPC) * 8; i += 256) {
    const int r = i / 8, c = (i % 8) * 8;
    const bf16* src;
    bf16* dst;
    if (r < ROWS) {
      src = qkv + (int64_t(b) * L + r / G) * xstride + (kh * G + r % G) * D;
      dst = &sh.qs[r][0];
    } else if (r < ROWS + 2 * L) {
      const int j = (r - ROWS) / 2, v = (r - ROWS) % 2;
      src = qkv + (int64_t(b) * L + j) * xstride + (hq + v * hkv + kh) * D;
      dst = v ? &sh.vraw[j][0] : &sh.kraw[j][0];
    } else {
      const int g = r - ROWS - 2 * L, rr = rank * RPC + g;
      src = qkv + (int64_t(b) * L + rr / G) * xstride + (hq + 2 * hkv) * D + (kh * G + rr % G) * D;
      dst = &sh.gate[g][0];
    }
    copy16(dst + c, src + c, true);
  }
  const int seq = seqlens[b];
  const int p0 = int(pos[0]), plast = int(pos[L - 1]);
  int qpos[MR];
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) qpos[rr] = int(pos[(rg * 16 + lane / 4 + rr * 8) / G]);
  
  const float fr = rope ? freq[lane] : 0.f;
  const float kscale = *ks, vscale = *vs;

  const int first = max(0, p0 - window + 1);
  const int span = plast - first + 1;
  // Keys per CTA: whole 32-key chunks for every key partition (<= KPC for windows up to 2048).
  // Keep the 2048 old-window positions balanced. The final CTA alone handles
  // the additional seven causal positions, avoiding 320-key ranges on all CTAs.
  const int chunk = L == 1 ? min(KPC, ((span + SC - 1) / SC + KQ - 1) / KQ * KQ)
                          : ((max(1, span - (L - 1)) + SC - 1) / SC + KQ - 1) / KQ * KQ;
  const int begin = first + rank * chunk;
  const int end = min(begin + chunk + (rank == SC - 1 ? L - 1 : 0), plast + 1);
  const int kpc = min(KPC, (max(0, end - begin) + KQ - 1) / KQ * KQ);
  const int* pt = table + int64_t(b) * table_stride;
  // The gather: four lanes per 64-byte K and V row, every row of this CTA in flight at once. All page entries are
  // loaded before the first copy is issued. New tokens (positions >= seq) are staged below instead.
  constexpr int NP = KPC / 64;
  int rows[NP];
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + 64 * i, p = begin + t;
    rows[i] = t < kpc && p < end && p < seq ? (page == 1 ? __ldg(pt + p) : __ldg(pt + p / page) * page + p % page)
                                           : -1;
  }
  #pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int t = (tid >> 2) + 64 * i, c = lane & 3;
    const bool cached = rows[i] >= 0;
    const int64_t off = (int64_t(cached ? rows[i] : 0) * hkv + kh) * D + c * 16;
    copy16(sh.arena.kv.k + slide_at(t, c), kc + off, cached);
    copy16(sh.arena.kv.v + slide_at(t, c), vc + off, cached);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  if (rope)
    for (int j = warp; j < L; j += 8)
      rope_sincos(float(pos[j]) * fr, &sh.sn[j][lane], &sh.cs[j][lane]);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  // The new tokens' K/V rows (QK-norm, RoPE, FP8), staged in every CTA; rank 0 stores them to the cache.
  for (int j = warp; j < L; j += 8) {
    const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.kraw[j][2 * lane]);
    const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.vraw[j][2 * lane]);
    float k0 = __low2float(kb2), k1 = __high2float(kb2);
    const float inv = rsqrtf(sum_group<32>(k0 * k0 + k1 * k1) * (1.f / D) + 1e-5f);
    k0 *= inv; k1 *= inv;
    if (rope) {
      const float a = k0, cc = sh.cs[j][lane], s = sh.sn[j][lane];
      k0 = a * cc - k1 * s; k1 = a * s + k1 * cc;
    }
    const uint16_t kp = uint16_t(fp8(round_bf16(k0) / kscale)) |
      (uint16_t(fp8(round_bf16(k1) / kscale)) << 8);
    const uint16_t vp = uint16_t(fp8(__low2float(vb2) / vscale)) | (uint16_t(fp8(__high2float(vb2) / vscale)) << 8);
    *reinterpret_cast<uint16_t*>(&sh.nk[j][2 * lane]) = kp;
    *reinterpret_cast<uint16_t*>(&sh.nv[j][2 * lane]) = vp;
    if (rank == 0) {
      const int64_t off = (loc[int64_t(b) * L + j] * hkv + kh) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kp;
      *reinterpret_cast<uint16_t*>(vc + off) = vp;
    }
  }
  // Q as FP8 m16n8k32 A fragments, as FA3 rounds it: QK-norm, RoPE, BF16, E4M3; the query factor joins the
  // softmax scale.
  uint32_t qfrag[2][4] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = rg * 16 + lane / 4 + rr * 8, j = r / G;
    float q[16], sq = 0.f;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sh.qs[r][z * 16 + (lane & 3) * 4]);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      q[z * 4] = __low2float(lo); q[z * 4 + 1] = __high2float(lo);
      q[z * 4 + 2] = __low2float(hi); q[z * 4 + 3] = __high2float(hi);
      #pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(q[z * 4 + e], q[z * 4 + e], sq);
    }
    const float inv = rsqrtf(sum_group<4>(sq) * (1.f / D) + 1e-5f);
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
      uint32_t packed = 0;
      #pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int d = z * 16 + (lane & 3) * 4 + e;
        float a = q[z * 4 + e] * inv, c = q[z * 4 + e + 1] * inv;
        if (rope) {
          const float cs = sh.cs[j][d / 2], sn = sh.sn[j][d / 2], old = a;
          a = old * cs - c * sn; c = old * sn + c * cs;
        }
        packed |= (uint32_t(fp8(round_bf16(a))) | (uint32_t(fp8(round_bf16(c))) << 8)) << (8 * e);
      }
      qfrag[z / 2][(z % 2) * 2 + rr] = packed;
    }
  }
  __syncthreads();  // the staged new-token rows are visible
  if (end > seq) {  // this CTA's keys include new tokens: place their staged rows
    const int pn = max(begin, seq);
    for (int i = tid; i < (end - pn) * 4; i += 256) {
      const int p = pn + i / 4, c = i % 4, j = p - seq, t = p - begin;
      *reinterpret_cast<uint4*>(sh.arena.kv.k + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nk[j][c * 16]);
      *reinterpret_cast<uint4*>(sh.arena.kv.v + slide_at(t, c)) = *reinterpret_cast<const uint4*>(&sh.nv[j][c * 16]);
    }
    __syncthreads();
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // This warp's keys in 32-key chunks, online softmax (FP32 statistics, FP16 weights x 2^P_SHIFT).
  const float scale = sm_scale * qfactor * kscale * 1.4426950408889634f;
  const int kbeg = part * (chunk / KP);
  const int keys = part == KP - 1 ? max(0, kpc - kbeg) : min(chunk / KP, kpc);
  float maxima[MR], sums[MR] = {}, acc[8][2 * MR] = {};
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) maxima[rr] = -INFINITY;
  for (int c0 = kbeg; c0 < kbeg + keys && begin + c0 < end; c0 += TILE) {
    float scores[NB][2 * MR] = {};
    if constexpr (L == 1) {
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int t = c0 + nb * 8 + lane / 4;
          const uint32_t k0 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2) + (lane & 3) * 4);
          const uint32_t k1 = *reinterpret_cast<const uint32_t*>(
              sh.arena.kv.k + slide_at(t, kb * 2 + 1) + (lane & 3) * 4);
          full_qk<MR>(scores[nb], qfrag[kb], k0, k1);
        }
      }
    } else {
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      wg_qk64(scores, qfrag[0], wg_desc(sh.arena.kv.k + c0 * D, 16, 512, 2));
      wg_qk64(scores, qfrag[1], wg_desc(sh.arena.kv.k + c0 * D + 32, 16, 512, 2));
      asm volatile("wgmma.commit_group.sync.aligned;\n"
                   "wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      wg_keep(scores); wg_keep_u(qfrag);
    }
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      float m = -INFINITY;
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = begin + c0 + nb * 8 + (lane & 3) * 2 + e;
          float& s = scores[nb][rr * 2 + e];
          s = t < end && t <= qpos[rr] && t > qpos[rr] - window ? s * scale : -INFINITY;
          m = fmaxf(m, s);
        }
      }
      m = fmaxf(maxima[rr], max_group<4>(m));
      const float alpha = sums[rr] > 0.f ? exp2_fast(maxima[rr] - m) : 0.f;
      const float mp = m - P_SHIFT;
      float total = 0.f;
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& s = scores[nb][rr * 2 + e];
          s = s == -INFINITY ? 0.f : exp2_fast(s - mp);
          total += s;
        }
      }
      maxima[rr] = m;
      sums[rr] = fmaf(alpha, sums[rr], sum_group<4>(total) * (1.f / (1 << P_SHIFT)));
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][rr * 2] *= alpha;
        acc[nb][rr * 2 + 1] *= alpha;
      }
    }
    #pragma unroll
    for (int kb = 0; kb < TILE / 16; ++kb) {
      uint32_t p[4] = {
        f16_pair(scores[kb * 2][0], scores[kb * 2][1]),
        0u,
        f16_pair(scores[kb * 2 + 1][0], scores[kb * 2 + 1][1]),
        0u};
      if constexpr (MR == 2) {
        p[1] = f16_pair(scores[kb * 2][2], scores[kb * 2][3]);
        p[3] = f16_pair(scores[kb * 2 + 1][2], scores[kb * 2 + 1][3]);
      }
        // Decode: B fragments straight from the raw FP8 tile (each warp's keys are its own). Lane column n of
        // the even MMA is dimension 2n of a 16-dimension chunk, of the odd MMA dimension 2n + 1.
        const int t = c0 + kb * 16 + (lane & 15);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t r[4];
          ldsm_x4_trans(r, sh.arena.kv.v + slide_at(t, cc * 2 + (lane >> 4)));
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
            const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
            full_pv16<MR>(acc[cc * 4 + h * 2], p, fp8x2_f16_lo(e), fp8x2_f16_hi(e));
            full_pv16<MR>(acc[cc * 4 + h * 2 + 1], p, fp8x2_f16_lo(o), fp8x2_f16_hi(o));
          }
        }

    }
  }

  // Every warp has finished with K/V; the arena now holds the warps' partials.
  __syncthreads();
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int r = lane / 4 + rr * 8;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d = c * 16 + (lane & 3) * 4;
        sh.arena.part.acc[warp][r][d] = acc[2 * c][rr * 2];
        sh.arena.part.acc[warp][r][d + 1] = acc[2 * c + 1][rr * 2];
        sh.arena.part.acc[warp][r][d + 2] = acc[2 * c][rr * 2 + 1];
        sh.arena.part.acc[warp][r][d + 3] = acc[2 * c + 1][rr * 2 + 1];
      }
    if ((lane & 3) == 0) {
      sh.arena.part.stat[warp][r][0] = maxima[rr];
      sh.arena.part.stat[warp][r][1] = sums[rr];
    }
  }
  __syncthreads();
  // Each query row joins its KP key partitions (warps g, g + RG, ...) and is pushed into the shared memory of the
  // CTA that finishes it (slot `rank`).
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int r = warp; r < ROWS; r += 8) {
    const int g = r / 16, lr = r % 16;
    float m = -INFINITY;
    #pragma unroll
    for (int q = 0; q < KP; ++q) m = fmaxf(m, sh.arena.part.stat[g + q * RG][lr][0]);
    float a0 = 0.f, a1 = 0.f, l = 0.f;
    #pragma unroll
    for (int q = 0; q < KP; ++q) {
      const int w = g + q * RG;
      const float ls = sh.arena.part.stat[w][lr][1];
      const float wt = ls > 0.f ? exp2_fast(sh.arena.part.stat[w][lr][0] - m) : 0.f;
      a0 = fmaf(wt, sh.arena.part.acc[w][lr][lane], a0);
      a1 = fmaf(wt, sh.arena.part.acc[w][lr][lane + 32], a1);
      l = fmaf(wt, ls, l);
    }
    float* dst = cluster.map_shared_rank(&sh.inbox[r % RPC][rank][0], r / RPC);
    dst[lane] = a0 * (1.f / (1 << P_SHIFT));
    dst[lane + 32] = a1 * (1.f / (1 << P_SHIFT));
    if (lane == 0) {
      dst[D] = m;
      dst[D + 1] = l;
    }
  }
  // Every push is visible after this barrier, and nothing remote is touched afterwards.
  cluster.sync();
  for (int i = warp; i < RPC; i += 8) {
    const int r = rank * RPC + i;
    float m = -INFINITY;
    #pragma unroll
    for (int c = 0; c < SC; ++c) m = fmaxf(m, sh.inbox[i][c][D]);
    float x = 0.f, y = 0.f, denom = 0.f;
    #pragma unroll
    for (int c = 0; c < SC; ++c) {
      const float lc = sh.inbox[i][c][D + 1];
      const float wt = lc > 0.f ? exp2_fast(sh.inbox[i][c][D] - m) : 0.f;
      x = fmaf(wt, sh.inbox[i][c][2 * lane], x);
      y = fmaf(wt, sh.inbox[i][c][2 * lane + 1], y);
      denom = fmaf(wt, lc, denom);
    }
    const float sc = vscale / denom;
    x = round_bf16(x * sc); y = round_bf16(y * sc);
    const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&sh.gate[i][2 * lane]);
    const int64_t row = (int64_t(b) * L + r / G) * hq + kh * G + r % G;
    *reinterpret_cast<uint32_t*>(out + row * D + 2 * lane) = bf16_pair(
      x * inv / (1.f + __expf(-__low2float(g2))),
      y * inv / (1.f + __expf(-__high2float(g2))));
  }
}
template<int L, int SC> void launch_slide4(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope) {
  auto kernel = slide4<L, SC>;
  const int smem = int(sizeof(FusedShared<L, SC>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<dim3(SC, hkv, qkv.size(0)), 256, smem, stream>>>(
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template<int L, int SC> void launch_slide2_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int hq, int hkv, int page, int window,
    float qfactor, float sm_scale, bool rope) {
  auto kernel = qkv.size(0) == 1 ? slide2_one_pdl<L, SC> : slide2<L, SC>;  // r66: B = 1 at L = 1 and 8
  if constexpr (L == 1 && SC == 8) {
    if (qkv.size(0) == 1) kernel = slide2_one_pdl<L, SC, true>;  // r112: a35 at decode 1
  }
  const int smem = int(sizeof(SlideShared<L, SC>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed=1;
  cudaLaunchConfig_t cfg{}; cfg.gridDim=dim3(SC, hkv * (L == 1 ? 1 : 4), qkv.size(0)); cfg.blockDim=SlideShared<L, SC>::NW * 32; cfg.dynamicSmemBytes=smem; cfg.stream=stream; cfg.attrs=&attr; cfg.numAttrs=qkv.size(0) == 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
    seq.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
    reinterpret_cast<bf16*>(out.data_ptr()), hq, hkv, page, table.stride(0), qkv.stride(1),
    window, qfactor, sm_scale, rope));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// ---------------------------------------------------------------------------------------------------------------
// a3 (v29b): verify sliding at B = 16 / 32 on the native FP8 ring. slide_native is full_verify_native<1,5,true>
// (a producer warpgroup and a 5-stage ring, two KV heads per CTA, FP8 WGMMA QK and PV with V transposed once per head,
// E4M3 P, tensor-core row sums) over the block's window range instead of its whole context. The producer loads every
// page entry of its split before any copy, so the split's tiles issue together after one round trip.
template<int R> struct SlideNativeShared {
  alignas(1024) uint8_t k[R][64*128];
  alignas(1024) uint8_t v[R][64*128];
  alignas(1024) uint8_t vt[2][2][72*64];
  alignas(1024) uint8_t qq[2][64*64];
  alignas(8) uint64_t ready[R],empty[R],turn[2];
  int idx[R][64];  // the split's page entries, tile by tile
};
// r60_guard_softmax with the sliding window: key t is valid for the query at p iff p - window < t <= p (and t < end).
// Only split 0's first tile and the last tile take the masked path. A row with no valid key in a tile (the first query
// in the 7-key last tile) gets -inf scores and P = 0 and keeps its statistics; a split with no valid key for a row
// leaves (-inf, 0), which the combine weighs 0.
__device__ __forceinline__ void r60_guard_softmax_win(float (&scores)[8][4],
    int base, int end, int lane, float scale, const int (&query_pos)[2], int window,
    float (&maxima)[2], float (&acc)[9][4], uint32_t (&p)[2][4]) {
  if (!(base + 64 <= end && base + 63 <= query_pos[0] && base > query_pos[1] - window)) {
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr)
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = base + nb * 8 + (lane & 3) * 2 + e;
          if (!(t < end && t <= query_pos[rr] && t > query_pos[rr] - window)) scores[nb][rr * 2 + e] = -INFINITY;
        }
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const float m = fmaxf(maxima[rr], max_group<4>(max16(scores, rr)) * scale);
    const bool changed = m != maxima[rr];
    const float alpha = !changed ? 1.f : maxima[rr] == -INFINITY ? 0.f : exp2_fast(maxima[rr] - m);
    const float bias = m == -INFINITY ? 0.f : float(P_SHIFT) - m;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      scores[nb][rr * 2] = exp2_fast(fmaf(scores[nb][rr * 2], scale, bias));
      scores[nb][rr * 2 + 1] = exp2_fast(fmaf(scores[nb][rr * 2 + 1], scale, bias));
    }
    maxima[rr] = m;
    if (__any_sync(0xffffffffu, changed)) {
    // Columns 64-71 all hold the row sum; only column 64 + 2t is read.
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][rr * 2] *= alpha;
      acc[nb][rr * 2 + 1] *= alpha;
    }
    acc[8][rr * 2] *= alpha;
    }
  }
  #pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int nb = kb * 4 + h * 2;
        uint16_t p0, p1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(scores[nb][rr * 2]), "f"(scores[nb][rr * 2 + 1]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(scores[nb + 1][rr * 2]), "f"(scores[nb + 1][rr * 2 + 1]));
        p[kb][h * 2 + rr] = uint32_t(p0) | (uint32_t(p1) << 16);
      }
    }
  }
}

template<int PAGE,int R,bool PDL=false> __global__ __launch_bounds__(384,2) void slide_native(
    // r176: q is not __restrict__: slide_prepare_pdl writes it in the same replay (PDL), so the Q loads
    // after the grid wait take the coherent path, never the read-only (.nc) one.
    const uint8_t* q,const int64_t* __restrict__ positions,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,const int* __restrict__ table,
    const float* __restrict__ ks,float* __restrict__ partial,float* __restrict__ stats,
    int hq,int hkv,int page,int table_stride,int window,float sm_scale){
  extern __shared__ __align__(1024) uint8_t storage[];
  SlideNativeShared<R>& sh=*reinterpret_cast<SlideNativeShared<R>*>(storage);
  const int tid=threadIdx.x,b=blockIdx.z,pair=blockIdx.y,split=blockIdx.x,splits=gridDim.x;
  // a3: the block's window range [max(0, p0 - window + 1), p7 + 1) (at most window + 7 keys) in 64-key tiles from
  // its first key; split s takes per <= R tiles (the host checks splits x R covers the window).
  const int p0=int(positions[int64_t(b)*8]),len=int(positions[int64_t(b)*8+7])+1,first=max(0,p0-window+1);
  const int per=((len-first+63)/64+splits-1)/splits;
  const int begin=first+split*per*64,end=min(len,begin+per*64),nt=max(0,(end-begin+63)/64);
  const int* pt=table+int64_t(b)*table_stride;
  if(tid<R){native_init(sh.ready+tid,128);native_init(sh.empty+tid,256);}
  if(tid<2)native_init(sh.turn+tid,128);
  // Every transpose buffer carries eight E4M3 one rows for the PV row sum.
  for(int i=tid;i<2*2*8*16;i+=384){
    const int buf=i/(2*8*16),kh=(i/(8*16))%2,at=(i%(8*16))*4;
    *reinterpret_cast<uint32_t*>(sh.vt[buf][kh]+64*64+at)=0x38383838u;
  }
  __syncthreads();
  if(tid>=256){
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
    const int gt=tid-256,col=(gt&7)*16;
    // a3: every page entry of the split first (at most R x 64 ints in one round trip: r56's batched misses), then
    // every tile at once. With PDL, the tiles wholly below the block's first new position p0 (their rows are final
    // before prepare runs) go before the grid wait, the tile holding new positions after it.
    {
      constexpr int U=(R*64+127)/128;
      int e[U];
      #pragma unroll
      for(int u=0;u<U;++u){const int i=gt+u*128;e[u]=i<nt*64?dec_entry<PAGE>(pt,begin+i,end,page):0;}
      #pragma unroll
      for(int u=0;u<U;++u){const int i=gt+u*128;if(i<R*64)sh.idx[i/64][i%64]=e[u];}
    }
    asm volatile("bar.sync 3, 128;":::"memory");
    // A tile's four entries are read before its eight copies (each copy's asm memory clobber would otherwise hold
    // the next shared read behind it). gt < 128, so keys gt/8 + 16u (u < 4) are the original loop's four keys.
    auto issue=[&](int it){
      const int slot=it%R;
      if(it>=R)wait_arrival(sh.empty+slot,unsigned(((it/R)-1)&1));
      const int base=begin+it*64;
      int row[4];
      #pragma unroll
      for(int u=0;u<4;++u)row[u]=dec_row<PAGE>(sh.idx[it][gt/8+16*u],base+gt/8+16*u,page);
      #pragma unroll
      for(int u=0;u<4;++u){
        const int key=gt/8+16*u,pos=base+key;
        const int64_t off=(int64_t(row[u])*hkv+pair*2)*64+col;
        copy16(sh.k[slot]+pair_at(key,col),kc+off,pos<end);
        copy16(sh.v[slot]+pair_at(key,col),vc+off,pos<end);
      }
      copy_arrive(sh.ready+slot);
    };
    int it=0;
    if constexpr (PDL) {
      for(;it<nt&&min(begin+it*64+64,end)<=p0;++it)issue(it);
      cudaGridDependencySynchronize();
    }
    for(;it<nt;++it)issue(it);
  }else{
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;":::"memory");
    if constexpr (PDL) cudaGridDependencySynchronize();
    const int kh=tid/128,wt=tid%128,lane=tid&31,qr=(wt/32)*16;
    const float scale=sm_scale*(*ks)*1.4426950408889634f;
    int query_pos[2];uint32_t qa[2][4];
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const int j=qr/8+rr,head=(pair*2+kh)*8+lane/4,row=qr+lane/4+rr*8;
      query_pos[rr]=int(positions[int64_t(b)*8+j]);
      const uint8_t* qs=q+((int64_t(b)*8+j)*hq+head)*64;
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        const int d=kb*32+(lane&3)*4;
        qa[kb][rr]=*reinterpret_cast<const uint32_t*>(qs+d);
        qa[kb][2+rr]=*reinterpret_cast<const uint32_t*>(qs+d+16);
        *reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d))=qa[kb][rr];
        *reinterpret_cast<uint32_t*>(sh.qq[kh]+verify_v17_vat(row,d+16))=qa[kb][2+rr];
      }
    }
    const uint64_t kd0=verify_v17_desc(sh.k[0]+kh*64),vd0=verify_v17_vdesc(sh.vt[0][kh]);
    const uint64_t qd=verify_v17_vdesc(sh.qq[kh]);
    float acc[9][4]={},maxima[2]={-INFINITY,-INFINITY};uint32_t p[2][4]={};
    native_sync(kh);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    for(int it=0;it<nt;++it){
      const int slot=it%R,buf=it&1,base=begin+it*64;
      // TURN_WAIT
      wait_arrival(sh.ready+slot,unsigned((it/R)&1));
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
      float scores[8][4]={};
      const uint64_t kd=kd0+uint64_t(slot*(64*128/16));
      native_qk64ss<false>(scores,qd,kd);
      native_qk64ss<true>(scores,qd+2,kd+2);
      if(it){
        const uint64_t vd=vd0+uint64_t((buf^1)*(2*72*64/16));
        verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
      }
      asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
      const int dim0=(wt/32)*16;
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        uint32_t raw[4];
        ldsm_x4_trans(raw,sh.v[slot]+pair_at(lane+kb*32,kh*64+dim0));
        const int dim=dim0+(lane&15),key=kb*32+(lane&16);
        verify_v17_stsm(sh.vt[buf][kh]+verify_v17_vat(dim,key),
          prmt(raw[0],raw[1],0x6420),prmt(raw[0],raw[1],0x7531),
          prmt(raw[2],raw[3],0x6420),prmt(raw[2],raw[3],0x7531));
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
      #pragma unroll
      for(int nb=0;nb<9;++nb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
      }
      #pragma unroll
      for(int nb=0;nb<8;++nb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+f"(scores[nb][e]) :: "memory");
      }
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
      }
      native_release(sh.empty+slot);
      // TURN_RELEASE
      r60_guard_softmax_win(scores,base,end,lane,scale,query_pos,window,maxima,acc,p);
      native_sync(kh);
    }
    if(nt){
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;":::"memory");
      const uint64_t vd=vd0+uint64_t(((nt-1)&1)*(2*72*64/16));
      verify_v19_pv72(acc,p[0],vd);verify_v19_pv72(acc,p[1],vd+2);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;":::"memory");
      #pragma unroll
      for(int nb=0;nb<9;++nb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+f"(acc[nb][e]) :: "memory");
      }
      #pragma unroll
      for(int kb=0;kb<2;++kb){
        #pragma unroll
        for(int e=0;e<4;++e)asm volatile("" : "+r"(p[kb][e]) :: "memory");
      }
    }
    #pragma unroll
    for(int rr=0;rr<2;++rr){
      const int row=(b*8+qr/8+rr)*hq+(pair*2+kh)*8+lane/4;
      const int64_t off=(int64_t(row)*splits+split)*64;
      #pragma unroll
      for(int c=0;c<4;++c){
        const int d=c*16+(lane&3)*4;
        *reinterpret_cast<float4*>(partial+off+d)=make_float4(
          acc[2*c][rr*2]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2]*(1.f/(1<<P_SHIFT)),
          acc[2*c][rr*2+1]*(1.f/(1<<P_SHIFT)),acc[2*c+1][rr*2+1]*(1.f/(1<<P_SHIFT)));
      }
      if((lane&3)==0){
        stats[(int64_t(row)*splits+split)*2]=maxima[rr];
        stats[(int64_t(row)*splits+split)*2+1]=acc[8][rr*2]*(1.f/(1<<P_SHIFT));
      }
    }
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();  // a3: after this CTA's partials
  }
  __syncthreads();
}
// a3 (v29c): r60_combine_warp as a PDL secondary.
template<int S> __global__ __launch_bounds__(128) void slide_combine_warp(
    const float* __restrict__ partial,const float* __restrict__ stats,
    const bf16* __restrict__ qkv,bf16* __restrict__ out,const float* __restrict__ vs,
    int rows,int hq,int hkv,int xstride) {
  int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
  if(row>=rows)return;
  const float* st=stats+int64_t(row)*S*2;
  const float* pv=partial+int64_t(row)*S*64;
  const float vscale = r71_load_scale(vs);
  const uint32_t gate_raw = r71_load_gate(qkv+int64_t(row/hq)*xstride+(hq+2*hkv)*64+(row%hq)*64+lane*2);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  cudaGridDependencySynchronize();  // a3 (PDL secondary): gate and scale are inputs; stats and partials follow
  float2 meta=lane<S?load2(st+lane*2):make_float2(-INFINITY,0.f);
  float2 v[S];
  #pragma unroll
  for(int s=0;s<S;++s)v[s]=r71_load_partial(pv+s*64+lane*2);
  float m=max_group<32>(meta.x);
  float w=lane<S&&meta.y>0?exp2_fast(meta.x-m):0.f;
  float denom=sum_group<32>(w*meta.y);
  float x=0,y=0;
  #pragma unroll
  for(int s=0;s<S;++s){float a=__shfl_sync(0xffffffffu,w,s);x=fmaf(a,v[s].x,x);y=fmaf(a,v[s].y,y);}
  __syncwarp();  // r166 (C): every lane's partial and stats loads are consumed: drop the row's lines from L2
  for(int l=lane;l<2*S;l+=32)r166_discard(pv+l*32);  // S x 256 B, the row's own lines
  if constexpr(S%16==0){if(lane<S/16)r166_discard(st+lane*32);}  // stats: whole lines of this row only
  float sc=vscale/denom;
  x=round_bf16(x*sc);y=round_bf16(y*sc);
  float inv=rsqrtf(sum_group<32>(x*x+y*y)*(1.f/64)+1e-5f);
  bf16* dst=out+int64_t(row)*64+lane*2;
  dst[0]=__float2bfloat16_rn(x*inv/(1.f+__expf(-__low2float(gate_pair))));
  dst[1]=__float2bfloat16_rn(y*inv/(1.f+__expf(-__high2float(gate_pair))));
}

// r90 (v90c): prepare_full<true, true> as a PDL secondary of the qkv GEMM (trigger at entry, then the
// grid wait before the first qkv read); the rest of its body is prepare_full's.
template<bool ROPE>
__global__ __launch_bounds__(128) void slide_prepare_pdl(
    // r176: qkv is not __restrict__ (full_split's rule): with PDL the qkv projection writes it in the same
    // replay, so its reads after the grid wait take the coherent path, never the read-only (.nc) one.
    const bf16* qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ loc,
    uint8_t* __restrict__ q, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const float* __restrict__ freq, int tokens, int hq, int hkv, int xstride) {
  cudaTriggerProgrammaticLaunchCompletion();  // r90 (v90c): slide_native may launch while this waits
  cudaGridDependencySynchronize();  // r90 (v90c): a PDL secondary of the qkv GEMM; qkv is read below
  const int lane = threadIdx.x & 31;
  const int u = blockIdx.x * 4 + threadIdx.x / 32;
  if (u >= tokens * (hq + hkv)) return;
  const int tok = u / (hq + hkv), h = u % (hq + hkv);
  const bf16* src = qkv + int64_t(tok) * xstride + h * D;
  float a = __bfloat162float(src[2 * lane]), b = __bfloat162float(src[2 * lane + 1]);
  const float inv = rsqrtf(sum_group<32>(a * a + b * b) * (1.f / D) + 1e-5f);
  a *= inv; b *= inv;
  if constexpr (ROPE) {
    // Adjacent components form an interleaved RoPE pair. Rotate the FP32
    // normalized values before the BF16 activation boundary, as FusedQKNorm
    // and the already-validated sliding kernel do. Q's factor stays in FA3's
    // softmax scale; it must not be applied again before the FP8 cast.
    float sn, cs;
    rope_sincos(float(positions[tok]) * freq[lane], &sn, &cs);
    const float old = a;
    a = old * cs - b * sn; b = old * sn + b * cs;
  }
  a = round_bf16(a); b = round_bf16(b);
  if (h < hq) {
    const uint16_t p = uint16_t(fp8(a)) | (uint16_t(fp8(b)) << 8);
    *reinterpret_cast<uint16_t*>(q + (int64_t(tok) * hq + h) * D + 2 * lane) = p;
  } else {
    const int kh = h - hq;
    const bf16* v = qkv + int64_t(tok) * xstride + (hq + hkv + kh) * D;
    const float ki = 1.f / *ks, vi = 1.f / *vs;
    const uint16_t kp = uint16_t(fp8(a * ki)) | (uint16_t(fp8(b * ki)) << 8);
    const uint16_t vp = uint16_t(fp8(__bfloat162float(v[2 * lane]) * vi)) |
      (uint16_t(fp8(__bfloat162float(v[2 * lane + 1]) * vi)) << 8);
    const int64_t off = (loc[tok] * hkv + kh) * D + 2 * lane;
    *reinterpret_cast<uint16_t*>(kc + off) = kp;
    *reinterpret_cast<uint16_t*>(vc + off) = vp;
  }
}

template<bool PDL> void launch_slide_native(torch::Tensor q, torch::Tensor positions, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor partial, torch::Tensor stats, int b, int hq,
    int hkv, int page, int window, float sm_scale) {
  auto kernel = slide_native<1, 5, PDL>;
  const int smem = int(sizeof(SlideNativeShared<5>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(partial.size(1), hkv / 2, b); cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = &attr; cfg.numAttrs = PDL ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
    reinterpret_cast<const uint8_t*>(q.data_ptr()), positions.data_ptr<int64_t>(),
    reinterpret_cast<const uint8_t*>(kc.data_ptr()), reinterpret_cast<const uint8_t*>(vc.data_ptr()),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hq, hkv, page, int(table.stride(0)), window, sm_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// prepare_full<true> (QK-norm, RoPE in FP32, BF16, E4M3 Q; the new K/V rows stored at cache_loc: slide3's verify
// recipe), slide_native<1,5>, then the RMSNorm x gate combine over S splits. PDL = true chains the three (v29c).
// r90: head_pdl (v90c) launches the head as slide_prepare_pdl<true>, a PDL secondary of the qkv GEMM before it.
template<bool PDL, int S> void slide_native_chain(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor freq, torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int hq, int hkv, int page,
    int window, float sm_scale, bool head_pdl) {
  const int b = qkv.size(0), tokens = b * qkv.size(1), rows = tokens * hq;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (head_pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((tokens * (hq + hkv) + 3) / 4); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0;
    cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, slide_prepare_pdl<true>,
      reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
      reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
      tokens, hq, hkv, int(qkv.stride(1))));
  } else {
    prepare_full<true, PDL><<<(tokens * (hq + hkv) + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
      reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
      tokens, hq, hkv, int(qkv.stride(1)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch_slide_native<PDL>(q, positions, kc, vc, table, ks, partial, stats, b, hq, hkv, page, window, sm_scale);
  if constexpr (PDL) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((rows + 3) / 4); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, slide_combine_warp<S>, partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(),
      rows, hq, hkv, int(qkv.stride(1))));
  } else {
    r60_combine_warp<S><<<(rows + 3) / 4, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(),
      rows, hq, hkv, int(qkv.stride(1)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
constexpr bool SLIDE_NATIVE_PDL = true;  // v29c: the PDL chain
// r135 FLAT (see r135_kernels.py)
template<int R> struct FlatShared {
  alignas(128) uint8_t k[R][64][2 * D];
  alignas(16) uint8_t v[R + 1][64][2 * D];
  float red[8][8][LOCAL_STRIDE];
  float meta[8][8][2];
  alignas(8) uint64_t ready[R];
  int S[65], L[64];
};
__device__ __forceinline__ int flat_cta(int t, int C, int T) { return int((unsigned(t + 1) * unsigned(C) - 1u) / unsigned(T)); }
template<int R, bool PDL, bool QF16 = false>
__global__ __launch_bounds__(256, 3) void full_flat(
    const uint8_t* q, const int64_t* __restrict__ positions, const int* __restrict__ lengths,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ table,
    const float* __restrict__ ks, float* __restrict__ partial, float* __restrict__ stats, int* __restrict__ hdr,
    int batch, int hq, int hkv, int table_stride, int kmax, float sm_scale) {
  constexpr int N = 64, RING = R;
  constexpr float TAU = 7.f;
  extern __shared__ __align__(128) uint8_t storage[];
  FlatShared<R>& sh = *reinterpret_cast<FlatShared<R>*>(storage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, g = lane >> 2, t4 = lane & 3;
  const int pair = blockIdx.y, c = blockIdx.x, C = gridDim.x;
  const int kh = warp / 4, key0 = (warp % 4) * 16;
  if (warp == 0) {
    int carry = 0;
    for (int base = 0; base < batch; base += 32) {
      const int bb = base + lane;
      const int len = bb < batch ? lengths[bb] : 0;
      int x = (len + N - 1) / N;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (bb < batch) {
        sh.S[bb + 1] = carry + x;
        sh.L[bb] = min(len, int(positions[bb]) + 1);
      }
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) sh.S[0] = 0;
  }
  if (tid < RING) init_arrival(sh.ready + tid);
  __syncthreads();
  const int T = sh.S[batch];
  const int t0 = int(unsigned(c) * unsigned(T) / unsigned(C)), t1 = int(unsigned(c + 1) * unsigned(T) / unsigned(C));
  if (t0 >= t1) return;
  int b0 = 0;
  for (int base = 0; base < batch; base += 32)
    b0 += __popc(__ballot_sync(0xffffffffu, base + lane < batch && sh.S[base + lane + 1] <= t0));
  const float scale = sm_scale * (*ks) * 1.4426950408889634f;
  const int gcol = (tid & 7) * 16, soff = pair_at(tid >> 3, gcol), rstride = hkv * D, trow = tid >> 3;
  const uint8_t* kbase = kc + pair * 2 * D + gcol;
  const int64_t vdelta = vc - kc;
  asm("" : "+l"(kbase));
  int pr = b0, pS = sh.S[b0], pE = sh.S[b0 + 1];
  auto entries = [&](int gt, int& e0, int& e1) {
    if (gt >= pE && pr + 1 < batch) { ++pr; pS = pE; pE = sh.S[pr + 1]; }
    const int p = (gt - pS) * N + trow, plen = lengths[pr];
    const int* ptab = table + int64_t(pr) * table_stride + p;
    e0 = gt < t1 && p < plen ? __ldg(ptab) : -1;
    e1 = gt < t1 && p + 32 < plen ? __ldg(ptab + 32) : -1;
  };
  auto gather = [&](int kslot, int vslot, int e0, int e1) {
    const uint8_t* k0 = kbase + int64_t(max(e0, 0)) * rstride;
    const uint8_t* k1 = kbase + int64_t(max(e1, 0)) * rstride;
    uint8_t* kd = &sh.k[kslot][0][0] + soff;
    uint8_t* vd = &sh.v[vslot][0][0] + soff;
    copy16(kd, k0, e0 >= 0);
    copy16(vd, k0 + vdelta, e0 >= 0);
    copy16(kd + 32 * 2 * D, k1, e1 >= 0);
    copy16(vd + 32 * 2 * D, k1 + vdelta, e1 >= 0);
    copy_arrive(sh.ready + kslot);
  };
  int e0, e1;
  int ne = 0;
  if constexpr (PDL) {
    ne = t0 < pE - 1;
    if (ne) {
      entries(t0, e0, e1);
      gather(0, 0, e0, e1);
    }
    cudaGridDependencySynchronize();
  }
  #pragma unroll
  for (int s = 0; s < RING; ++s) {
    if (t0 + s < t1 && s >= ne) {
      entries(t0 + s, e0, e1);
      gather(s, s, e0, e1);
    }
  }
  entries(t0 + RING, e0, e1);
  const int kr0 = key0 + dec_perm(g), kr1 = kr0 + 8, kcol = kh * D + t4 * 16;
  const int vrow = key0 + ((lane >> 3) & 1) * 8 + dec_perm(lane & 7);
  int cb = b0, cS = sh.S[b0], cE = sh.S[b0 + 1], part = c - flat_cta(cS, C, T);
  int slot = 0, vslot = 0, gvslot = RING % (RING + 1);
  unsigned phase = 0;
  int u = t0;
  const int r168_tu = max(t0, t1 - 1 - RING);  // r168 (a): the iteration that issues this CTA's last gather
  for (;;) {
    const int lim = sh.L[cb], seg_end = min(t1, cE);
    uint32_t qb[4][2];
    if constexpr (QF16) {  // r185: F16 queries: lane t's dimensions 16t .. 16t + 15 are its eight B pairs as stored
      const uint4* qh = reinterpret_cast<const uint4*>(q + ((int64_t(cb) * hq + (pair * 2 + kh) * G + g) * D + t4 * 16) * 2);
      const uint4 r0 = qh[0], r1 = qh[1];
      qb[0][0] = r0.x; qb[0][1] = r0.y; qb[1][0] = r0.z; qb[1][1] = r0.w;
      qb[2][0] = r1.x; qb[2][1] = r1.y; qb[3][0] = r1.z; qb[3][1] = r1.w;
    } else {
      const uint4 raw = *reinterpret_cast<const uint4*>(q + (int64_t(cb) * hq + (pair * 2 + kh) * G + g) * D + t4 * 16);
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        qb[j][0] = fp8x2_f16_lo(w[j]);
        qb[j][1] = fp8x2_f16_hi(w[j]);
      }
    }
    float acc[4][4] = {};
    float mref0 = -INFINITY, mref1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
    float bias0 = INFINITY, bias1 = INFINITY;
    for (; u < seg_end; ++u) {
      wait_arrival(sh.ready + slot, phase);
      const uint8_t* kt = &sh.k[slot][0][0];
      const uint4 k0 = *reinterpret_cast<const uint4*>(kt + pair_at(kr0, kcol));
      const uint4 k1 = *reinterpret_cast<const uint4*>(kt + pair_at(kr1, kcol));
      float s[4] = {};
      {
        const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          mma_f16(s, fp8x2_f16_lo(w0[j]), fp8x2_f16_lo(w1[j]), fp8x2_f16_hi(w0[j]), fp8x2_f16_hi(w1[j]),
                  qb[j][0], qb[j][1]);
      }
      __syncthreads();
      if (u + RING < t1) {
        gather(slot, gvslot, e0, e1);
        entries(u + RING + 1, e0, e1);
      }
      if constexpr (PDL) { if (u == r168_tu) cudaTriggerProgrammaticLaunchCompletion(); }  // r168 (a): last loads issued
      const int base = (u - cS) * N;
      float x0 = fmaf(s[0], scale, bias0), x1 = fmaf(s[1], scale, bias1);
      float x2 = fmaf(s[2], scale, bias0), x3 = fmaf(s[3], scale, bias1);
      if (base + N > lim) {
        if (base + kr0 >= lim) { s[0] = s[1] = -INFINITY; x0 = x1 = -INFINITY; }
        if (base + kr1 >= lim) { s[2] = s[3] = -INFINITY; x2 = x3 = -INFINITY; }
      }
      if (__any_sync(0xffffffffu, fmaxf(fmaxf(x0, x2), fmaxf(x1, x3)) > float(P_SHIFT) + TAU)) {
        float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]);
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
          m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        }
        const float n0 = fmaxf(mref0, m0 * scale), n1 = fmaxf(mref1, m1 * scale);
        const float a0 = mref0 == -INFINITY ? 0.f : exp2_fast(mref0 - n0);
        const float a1 = mref1 == -INFINITY ? 0.f : exp2_fast(mref1 - n1);
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          acc[cc][0] *= a0; acc[cc][2] *= a0;
          acc[cc][1] *= a1; acc[cc][3] *= a1;
        }
        sum0 *= a0; sum1 *= a1;
        mref0 = n0; mref1 = n1;
        bias0 = n0 == -INFINITY ? INFINITY : float(P_SHIFT) - n0;
        bias1 = n1 == -INFINITY ? INFINITY : float(P_SHIFT) - n1;
        x0 = s[0] == -INFINITY ? -INFINITY : fmaf(s[0], scale, bias0);
        x1 = s[1] == -INFINITY ? -INFINITY : fmaf(s[1], scale, bias1);
        x2 = s[2] == -INFINITY ? -INFINITY : fmaf(s[2], scale, bias0);
        x3 = s[3] == -INFINITY ? -INFINITY : fmaf(s[3], scale, bias1);
      }
      const float p0 = exp2_fast(x0), p1 = exp2_fast(x1), p2 = exp2_fast(x2), p3 = exp2_fast(x3);
      sum0 += p0 + p2; sum1 += p1 + p3;
      const uint32_t b0 = movm_trans(f16_pair(p0, p1)), b1 = movm_trans(f16_pair(p2, p3));
      const uint8_t* vt = &sh.v[vslot][0][0];
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        uint32_t r[4];
        ldsm_x4_trans(r, vt + pair_at(vrow, (kh * 4 + cc * 2 + (lane >> 4)) * 16));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t e = prmt(r[2 * h], r[2 * h + 1], 0x6420u);
          const uint32_t o = prmt(r[2 * h], r[2 * h + 1], 0x7531u);
          mma_f16(acc[cc * 2 + h], fp8x2_f16_lo(e), fp8x2_f16_lo(o), fp8x2_f16_hi(e), fp8x2_f16_hi(o), b0, b1);
        }
      }
      if (++slot == RING) { slot = 0; phase ^= 1u; }
      if (++vslot == RING + 1) vslot = 0;
      if (++gvslot == RING + 1) gvslot = 0;
    }
    #pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
    }
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      *reinterpret_cast<float2*>(&sh.red[warp][2 * t4][cc * 16 + 2 * g]) = make_float2(acc[cc][0], acc[cc][2]);
      *reinterpret_cast<float2*>(&sh.red[warp][2 * t4 + 1][cc * 16 + 2 * g]) = make_float2(acc[cc][1], acc[cc][3]);
    }
    if (g == 0) {
      sh.meta[warp][2 * t4][0] = mref0;
      sh.meta[warp][2 * t4][1] = sum0 * (1.f / (1 << P_SHIFT));
      sh.meta[warp][2 * t4 + 1][0] = mref1;
      sh.meta[warp][2 * t4 + 1][1] = sum1 * (1.f / (1 << P_SHIFT));
    }
    __syncthreads();
    for (int rr = warp; rr < 2 * G; rr += 8) {
      const int h = rr / G, lr = rr % G, w0 = h * 4;
      float m = -INFINITY;
      #pragma unroll
      for (int p = 0; p < 4; ++p) m = fmaxf(m, sh.meta[w0 + p][lr][0]);
      float a0 = 0.f, a1 = 0.f, denom = 0.f;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float ls = sh.meta[w0 + p][lr][1];
        const float weight = ls > 0.f ? exp2_fast(sh.meta[w0 + p][lr][0] - m) : 0.f;
        a0 = fmaf(weight, sh.red[w0 + p][lr][lane], a0);
        a1 = fmaf(weight, sh.red[w0 + p][lr][lane + 32], a1);
        denom = fmaf(weight, ls, denom);
      }
      const int row = cb * hq + (pair * 2 + h) * G + lr;
      const int64_t off = (int64_t(row) * kmax + part) * D;
      partial[off + lane] = a0 * (1.f / (1 << P_SHIFT));
      partial[off + lane + 32] = a1 * (1.f / (1 << P_SHIFT));
      if (lane == 0) {
        stats[(int64_t(row) * kmax + part) * 2] = m;
        stats[(int64_t(row) * kmax + part) * 2 + 1] = denom;
      }
    }
    if (tid == 0 && part == 0 && pair == 0) hdr[cb] = flat_cta(cE - 1, C, T) - c + 1;
    if (u >= t1) break;
    ++cb; cS = cE; cE = sh.S[cb + 1]; part = 0;
  }
  if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
}
template<bool PDL = false>
__global__ __launch_bounds__(128) void flat_combine(
    const float* __restrict__ partial, const float* __restrict__ stats, const int* __restrict__ hdr,
    const bf16* __restrict__ qkv, bf16* __restrict__ out,
    const float* __restrict__ vs, int hq, int hkv, int kmax, int xstride) {
  constexpr int W = 4, P = 8;
  __shared__ float red[W][D], wmax[W], wden[W];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* st = stats + int64_t(row) * kmax * 2;
  const float* pv = partial + int64_t(row) * kmax * D;
  const float vscale = r71_load_scale(vs);
  uint32_t gate_raw = 0;
  if (warp == 0) gate_raw = r71_load_gate(qkv + int64_t(row / hq) * xstride + (hq + 2 * hkv) * D + (row % hq) * D + 2 * lane);
  const __nv_bfloat162 gate_pair = *reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
  if constexpr (PDL) cudaGridDependencySynchronize();
  int n;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(n) : "l"(hdr + row / hq) : "memory");
  float2 v[P], s2[P];
  #pragma unroll
  for (int i = 0; i < P; ++i) {
    const int s = warp + W * i;
    s2[i] = s < n ? load2(st + s * 2) : make_float2(-INFINITY, 0.f);
    v[i] = s < n ? r71_load_partial(pv + s * D + 2 * lane) : make_float2(0.f, 0.f);
  }
  float m = -INFINITY;
  for (int s = tid; s < n; s += 128) m = fmaxf(m, load2(st + s * 2).x);
  m = max_group<32>(m);
  if (lane == 0) wmax[warp] = m;
  __syncthreads();
  m = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
  float2 a = make_float2(0.f, 0.f);
  float den = 0.f;
  #pragma unroll
  for (int i = 0; i < P; ++i) {
    const float w = s2[i].y > 0.f ? exp2_fast(s2[i].x - m) : 0.f;
    a.x = fmaf(w, v[i].x, a.x); a.y = fmaf(w, v[i].y, a.y); den = fmaf(w, s2[i].y, den);
  }
  for (int s = W * P + warp; s < n; s += W) {
    const float2 t = load2(st + s * 2), u = r71_load_partial(pv + s * D + 2 * lane);
    const float w = t.y > 0.f ? exp2_fast(t.x - m) : 0.f;
    a.x = fmaf(w, u.x, a.x); a.y = fmaf(w, u.y, a.y); den = fmaf(w, t.y, den);
  }
  __syncwarp();  // r166 (C): this warp's slots are consumed: drop their partial lines from L2
  for (int s = warp + W * (lane >> 1); s < n; s += 16 * W) r166_discard(pv + s * D + (lane & 1) * 32);
  red[warp][2 * lane] = a.x; red[warp][2 * lane + 1] = a.y;
  if (lane == 0) wden[warp] = den;
  __syncthreads();
  if (warp) return;
  float x = 0.f, y = 0.f, denom = 0.f;
  #pragma unroll
  for (int ww = 0; ww < W; ++ww) { x += red[ww][2 * lane]; y += red[ww][2 * lane + 1]; denom += wden[ww]; }
  const float scale = vscale / denom;
  x = round_bf16(x * scale); y = round_bf16(y * scale);
  const float inv = rsqrtf(sum_group<32>(x * x + y * y) * (1.f / D) + 1e-5f);
  bf16* dst = out + int64_t(row) * D + 2 * lane;
  dst[0] = __float2bfloat16_rn(x * inv / (1.f + __expf(-__low2float(gate_pair))));
  dst[1] = __float2bfloat16_rn(y * inv / (1.f + __expf(-__high2float(gate_pair))));
}
} // namespace

void slide2_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw) {
  c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(hq == G * hkv && window > 0 && window <= 2048 && (qkv.size(1) == 1 || qkv.size(1) == 8) &&
              ((nw == 8 && (sc == 4 || sc == 8)) || (qkv.size(1) == 1 && nw == 4 && sc == 8)), "Unsupported slide2 shape");
  if (qkv.size(1) == 1 && nw == 4) {
    if (PKG_PACED_D16S && qkv.size(0) == 16) {
      launch_slide_decode<1, 8, 4, 1, 4>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out,
                                      hq, hkv, page, window, qfactor, sm_scale, rope);
    } else {
    launch_slide_decode<1, 8, 4, 1>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out,
                                      hq, hkv, page, window, qfactor, sm_scale, rope);
    }
    return;
  }
  #define SLIDE(LL, SS) launch_slide2<LL, SS>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out, hq, hkv, \
                                              page, window, qfactor, sm_scale, rope)
  if (qkv.size(1) == 1) { if (sc == 8) SLIDE(1, 8); else SLIDE(1, 4); }
  else { if (sc == 8) SLIDE(8, 8); else SLIDE(8, 4); }
  #undef SLIDE
}

void slide2_pdl_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw) {
  c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(hq == G * hkv && window > 0 && window <= 2048 && (qkv.size(1) == 1 || qkv.size(1) == 8) &&
              ((nw == 8 && (sc == 4 || sc == 8)) || (qkv.size(1) == 1 && nw == 4 && sc == 8)), "Unsupported slide2 shape");
  if (qkv.size(1) == 1 && nw == 4) {
    if (PKG_PACED_D16S && qkv.size(0) == 16) {
      launch_slide_decode<1, 8, 4, 1, 4>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out,
                                      hq, hkv, page, window, qfactor, sm_scale, rope);
    } else {
    launch_slide_decode<1, 8, 4, 1>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out,
                                      hq, hkv, page, window, qfactor, sm_scale, rope);
    }
    return;
  }
  #define SLIDE(LL, SS) launch_slide2_pdl<LL, SS>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out, hq, hkv, \
                                              page, window, qfactor, sm_scale, rope)
  if (qkv.size(1) == 1) { if (sc == 8) SLIDE(1, 8); else SLIDE(1, 4); }
  else { if (sc == 8) SLIDE(8, 8); else SLIDE(8, 4); }
  #undef SLIDE
}

void full_prepare(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int tokens = qkv.size(0) * qkv.size(1);
  const auto stream = at::cuda::getCurrentCUDAStream();
  // Compile out trig, position loads, and frequency loads on full layers.
  #define PREPARE(R) prepare_full<R><<<(tokens * (hq + hkv) + 3) / 4, 128, 0, stream>>>( \
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), \
    reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()), \
    reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(), \
    tokens, hq, hkv, qkv.stride(1))
  if (rope) { PREPARE(true); } else { PREPARE(false); }
  #undef PREPARE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_post(torch::Tensor att, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (att.scalar_type() == at::kBFloat16)
    post_full<<<(rows + 3) / 4, 128, 0, stream>>>(reinterpret_cast<const bf16*>(att.data_ptr()),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      rows, hq, hkv, qkv.stride(1));
  else {
    TORCH_CHECK(att.scalar_type() == at::kHalf, "Expected FA3 BF16/FP16 output");
    post_full<<<(rows + 3) / 4, 128, 0, stream>>>(reinterpret_cast<const __half*>(att.data_ptr()),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      rows, hq, hkv, qkv.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_split_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t tile, int64_t ring) {
  c10::cuda::CUDAGuard guard(q.device());
  const int length = qkv.size(1), rows = qkv.size(0) * length * hq;
  const int splits = partial.size(1);
  TORCH_CHECK(hq == G * hkv && hkv % 2 == 0 && splits >= 1 && splits <= 256 &&
              (length == 1 || length == 8) && (tile == 32 || (tile == 64 && length == 1)) &&
              (ring == 4 || (ring == 12 && length == 1) || (tile == 64 && ring == 3)),
              "Unsupported full split-KV shape");
  #define FULL(L, P) launch_full_split<L, 32, P, 4>(q, positions, lengths, kc, vc, table, ks, \
                                             partial, stats, hq, hkv, page, sm_scale)
  #define DEEP(L, P) launch_full_split<L, 32, P, 12>(q, positions, lengths, kc, vc, table, ks, \
                                             partial, stats, hq, hkv, page, sm_scale)
  #define WIDE(P) launch_full_dec<P, 3, true>(q, positions, lengths, kc, vc, table, ks, partial, stats, hq, hkv, page, sm_scale)
  if (length == 1 && tile == 64) {
    if (page == 1) WIDE(1); else if (page == 64) WIDE(64); else WIDE(0);
  } else if (length == 1 && ring == 12) {
    if (page == 1) DEEP(1, 1); else if (page == 64) DEEP(1, 64); else DEEP(1, 0);
  } else if (length == 1) {
    if (page == 1) FULL(1, 1); else if (page == 64) FULL(1, 64); else FULL(1, 0);
  } else {
    if (page == 1) FULL(8, 1); else if (page == 64) FULL(8, 64); else FULL(8, 0);
  }
  #undef FULL
  #undef DEEP
  #undef WIDE
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (length == 1 && tile == 64 && (splits == 24 || splits == 48)) {
    if (splits == 24)
      r91_secondary(full_combine_fixed<24, true>, dim3(rows), dim3(128), 0, stream, partial.data_ptr<float>(), stats.data_ptr<float>(),
        reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
        vs.data_ptr<float>(), int(hq), int(hkv), splits, int(qkv.stride(1)));
    else
      r91_secondary(full_combine_fixed<48, true>, dim3(rows), dim3(128), 0, stream, partial.data_ptr<float>(), stats.data_ptr<float>(),
        reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
        vs.data_ptr<float>(), int(hq), int(hkv), splits, int(qkv.stride(1)));
  } else if (splits >= 8)
    full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  else
    full_combine<<<(rows + 3) / 4, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), rows, hq, hkv, splits, qkv.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// r135
void full_flat_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor partial,
    torch::Tensor stats, torch::Tensor hdr, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv,
    double sm_scale) {
  c10::cuda::CUDAGuard guard(q.device());
  const int ctas = int(partial.size(1)), batch = int(lengths.size(0)), rows = int(qkv.size(0) * hq);
  TORCH_CHECK(batch <= 64 && ctas <= 528 && hq == G * hkv, "flat");
  // r185: an F16 q buffer (prepare_full<.., true>'s) takes the F16 instance; an E4M3 one the old
  const bool qf16 = R185_QF16 && q.scalar_type() == at::ScalarType::Half;
  TORCH_CHECK(qf16 || q.scalar_type() == at::ScalarType::Float8_e4m3fn, "flat q dtype");
  auto kernel = qf16 ? full_flat<3, true, true> : full_flat<3, true>;
  constexpr int smem = sizeof(FlatShared<3>);
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const auto stream = at::cuda::getCurrentCUDAStream();
  r91_secondary(kernel, dim3(ctas, int(hkv / 2)), dim3(256), smem, stream, (const uint8_t*)q.data_ptr(),
    positions.data_ptr<int64_t>(), lengths.data_ptr<int>(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
    table.data_ptr<int>(), ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(),
    hdr.data_ptr<int>(), batch, int(hq), int(hkv), int(table.stride(0)), ctas, float(sm_scale));
  r91_secondary(flat_combine<true>, dim3(rows), dim3(128), 0, stream, partial.data_ptr<float>(),
    stats.data_ptr<float>(), hdr.data_ptr<int>(), (const bf16*)qkv.data_ptr(), (bf16*)out.data_ptr(),
    vs.data_ptr<float>(), int(hq), int(hkv), ctas, int(qkv.stride(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void full_verify_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring) {
  c10::cuda::CUDAGuard guard(q.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page > 0 &&
              splits >= 1 && splits <= 256 && (ring == 3 || ring == 4 || ring == 5), "Unsupported full verify shape");
  #define VERIFY(P, R) launch_full_verify_v3<P, R>(q, positions, lengths, kc, vc, table, ks, \
                                                 partial, stats, hq, hkv, page, sm_scale)
  if (ring == 3) {
    if (page == 1) VERIFY(1, 3); else if (page == 64) VERIFY(64, 3); else VERIFY(0, 3);
  } else {
    if (page == 1) VERIFY(1, 4); else if (page == 64) VERIFY(64, 4); else VERIFY(0, 4);
  }
  #undef VERIFY
  const auto stream = at::cuda::getCurrentCUDAStream();
  full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_verify17_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode) {
  c10::cuda::CUDAGuard guard(q.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page > 0 &&
              splits >= 1 && splits <= 256 && (ring == 3 || ring == 4 || ring == 5), "Unsupported full verify shape");
  #define VERIFY(P, R) launch_full_verify_native<P, R>(q, positions, lengths, kc, vc, table, ks, \
                                                 partial, stats, hq, hkv, page, sm_scale, tick, w1, w2, tmode)
  const bool r177_p = R177_P && qkv.size(0)==32 && page==1 && ring==5 && splits==16 && hkv==2;
  if (r177_p) {
    launch_full_verify_native<1,5,false,true>(q, positions, lengths, kc, vc, table, ks,
      partial, stats, hq, hkv, page, sm_scale, tick, w1, w2, tmode);
  } else if (ring == 3) {
    if (page == 1) VERIFY(1, 3); else if (page == 64) VERIFY(64, 3); else VERIFY(0, 3);
  } else if (ring == 4) {
    if (page == 1) VERIFY(1, 4); else if (page == 64) VERIFY(64, 4); else VERIFY(0, 4);
  }
  else {
    if (page == 1) VERIFY(1, 5); else if (page == 64) VERIFY(64, 5); else VERIFY(0, 5);
  }
  #undef VERIFY
  const auto stream = at::cuda::getCurrentCUDAStream();
  #define COMB(S) r60_combine_warp<S><<<(rows+3)/4, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(), \
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), \
      vs.data_ptr<float>(), rows, hq, hkv, qkv.stride(1))
  C10_CUDA_CHECK(cudaFuncSetAttribute(r60_combine_bulk<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,65544));
  if(splits==256){
    r60_combine_bulk<false><<<rows,256,65544,stream>>>(partial.data_ptr<float>(),stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()),reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(),hq,hkv,splits,qkv.stride(1));
  }
  else if (splits == 8) { COMB(8); }
  else if (splits == 16) {
    if (r177_p) r91_secondary(r60_combine_warp<16,true>, dim3((rows+3)/4), dim3(128), 0, stream,
      partial.data_ptr<float>(), stats.data_ptr<float>(), reinterpret_cast<const bf16*>(qkv.data_ptr()),
      reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(), rows, hq, hkv, qkv.stride(1));
    else { COMB(16); }
  }
  else if (splits == 24) { COMB(24); }
  else if (splits == 32) { COMB(32); }
  else if (splits > 8 && splits < 16)
    full_combine_small<<<rows, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  else if (splits < 8)
    full_combine<<<(rows + 3) / 4, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), rows, hq, hkv, splits, qkv.stride(1));
  else
    full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  #undef COMB
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void slide4_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc) {
  c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(hq == G * hkv && window > 0 && window <= 2048 && qkv.size(1) == 8 &&
              (sc == 2 || sc == 4 || sc == 8), "Unsupported slide4 shape");
  #define SLIDE4(LL, SS) launch_slide4<LL, SS>(qkv, positions, loc, seq, kc, vc, table, ks, vs, freq, out, hq, hkv, \
                                              page, window, qfactor, sm_scale, rope)
  if (sc == 4) { SLIDE4(8, 4); } else if (sc == 8) { SLIDE4(8, 8); } else { SLIDE4(8, 2); }
  #undef SLIDE4
}

void full_fused_forward_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    double sm_scale) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int rows = qkv.size(0) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 1 && hq == G * hkv && hkv % 2 == 0 && splits >= 1 && splits <= 256,
              "Unsupported fused full split-KV shape");
  const bf16* x = reinterpret_cast<const bf16*>(qkv.data_ptr());
  #define FUSED(P) launch_full_split<1, 32, P, 4, true, true>(qkv, positions, lengths, kc, vc, table, ks, partial, stats, \
      hq, hkv, page, sm_scale, x, loc.data_ptr<int64_t>(), vs.data_ptr<float>(), qkv.stride(1))
  if (page == 1) {  // r112: a31's fused full_dec (64-key tiles, R = 3), a PDL secondary of the qkv projection
    auto kernel = full_dec_fused<1, 3, true, true>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    // apullin change (r167): at most 2 CTAs per SM (the request only)
    static const int smem = r167_cap_smem(kernel, 256, int(sizeof(FullShared<1, 64, 3>)), 2);
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    r91_secondary(kernel, dim3(splits, hkv / 2, lengths.size(0)), dim3(256), smem, at::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const uint8_t*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
      reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), table.data_ptr<int>(),
      ks.data_ptr<float>(), partial.data_ptr<float>(), stats.data_ptr<float>(), int(hq), int(hkv), int(page),
      int(table.stride(0)), float(sm_scale), x, loc.data_ptr<int64_t>(), vs.data_ptr<float>(), int(qkv.stride(1)));
  } else if (page == 64) FUSED(64); else FUSED(0);
  #undef FUSED
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (splits >= 8)
    full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(), x,
      reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  else
    full_combine<<<(rows + 3) / 4, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(), x,
      reinterpret_cast<bf16*>(out.data_ptr()), vs.data_ptr<float>(), rows, hq, hkv, splits, qkv.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_prepare_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int tokens = qkv.size(0) * qkv.size(1);
  const auto stream = at::cuda::getCurrentCUDAStream();
  // r91: trigger at entry, then acquire QKV before any projection loads.
  #define PREPARE(R) r91_secondary(prepare_full<R, true>, \
    dim3((tokens * (hq + hkv) + 3) / 4), dim3(128), 0, stream, \
    reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), \
    reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()), \
    reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(), \
    tokens, int(hq), int(hkv), int(qkv.stride(1)))
  // r185: an F16 q buffer (full_flat's, full layers: no RoPE) takes the F16 instance; an E4M3 one the old
  const bool qf16 = R185_QF16 && q.scalar_type() == at::ScalarType::Half;
  TORCH_CHECK(qf16 ? !rope : q.scalar_type() == at::ScalarType::Float8_e4m3fn, "prepare q dtype");
  if (qf16) {
    r91_secondary(prepare_full<false, true, true>, dim3((tokens * (hq + hkv) + 3) / 4), dim3(128), 0, stream,
      reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
      reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(), freq.data_ptr<float>(),
      tokens, int(hq), int(hkv), int(qkv.stride(1)));
  } else
  if (rope) { PREPARE(true); } else { PREPARE(false); }
  #undef PREPARE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void full_verify17_pdl_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode) {
  c10::cuda::CUDAGuard guard(q.device());
  const int rows = qkv.size(0) * qkv.size(1) * hq, splits = partial.size(1);
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page > 0 &&
              splits >= 1 && splits <= 256 && (ring == 3 || ring == 4 || ring == 5), "Unsupported full verify shape");
  #define VERIFY(P, R) launch_full_verify_native<P, R, true>(q, positions, lengths, kc, vc, table, ks, \
                                                 partial, stats, hq, hkv, page, sm_scale, tick, w1, w2, tmode)
  if (ring == 3) {
    if (page == 1) VERIFY(1, 3); else if (page == 64) VERIFY(64, 3); else VERIFY(0, 3);
  } else if (ring == 4) {
    if (page == 1) VERIFY(1, 4); else if (page == 64) VERIFY(64, 4); else VERIFY(0, 4);
  }
  else {
    if (page == 1) VERIFY(1, 5); else if (page == 64) VERIFY(64, 5); else VERIFY(0, 5);
  }
  #undef VERIFY
  const auto stream = at::cuda::getCurrentCUDAStream();
  #define COMB(S) r91_secondary(r60_combine_warp<S, true>, dim3((rows+3)/4), dim3(128), 0, stream, partial.data_ptr<float>(), stats.data_ptr<float>(), \
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), \
      vs.data_ptr<float>(), rows, int(hq), int(hkv), int(qkv.stride(1)))
  // apullin change (r167): one CTA per SM for the bulk combine (the request only)
  static const int bulk_smem = r167_cap_smem(r60_combine_bulk<true>, 256, 65544, 1);
  C10_CUDA_CHECK(cudaFuncSetAttribute(r60_combine_bulk<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bulk_smem));
  if(splits==256){
    r91_secondary(r60_combine_bulk<true>, dim3(rows), dim3(256), bulk_smem, stream, partial.data_ptr<float>(),stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()),reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(),int(hq),int(hkv),splits,int(qkv.stride(1)));
  }
  else if (splits == 8) { COMB(8); }
  else if (splits == 16) { COMB(16); }
  else if (splits == 24) { COMB(24); }
  else if (splits == 32) { COMB(32); }
  else if (splits > 8 && splits < 16)
    full_combine_small<<<rows, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  else if (splits < 8)
    full_combine<<<(rows + 3) / 4, 128, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), rows, hq, hkv, splits, qkv.stride(1));
  else
    full_combine_wide<<<rows, 256, 0, stream>>>(partial.data_ptr<float>(), stats.data_ptr<float>(),
      reinterpret_cast<const bf16*>(qkv.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()),
      vs.data_ptr<float>(), hq, hkv, splits, qkv.stride(1));
  #undef COMB
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// r90 (a3's attn_v29c chain): verify sliding (L = 8, page 1) on the native FP8 ring; partial, stats and q are scratch
// that every call overwrites in full. head_pdl (v90c): the head is a PDL secondary of the qkv GEMM.
void slide_native_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor q,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor freq,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    int64_t window, double sm_scale, bool head_pdl) {
  c10::cuda::CUDAGuard guard(qkv.device());
  const int splits = partial.size(1), rows = qkv.size(0) * qkv.size(1) * hq;
  TORCH_CHECK(qkv.size(1) == 8 && hq == G * hkv && hkv % 2 == 0 && page == 1 && window > 0 && window <= 2048 &&
              (splits == 7 || splits == 11) && (window + 7 + 63) / 64 <= splits * 5 && partial.size(0) == rows &&
              stats.size(0) == rows && stats.size(1) == splits && q.size(0) == qkv.size(0) * 8,
              "Unsupported slide_native shape");
  #define CHAIN(S) slide_native_chain<SLIDE_NATIVE_PDL, S>(qkv, positions, loc, q, kc, vc, table, ks, vs, freq, \
      partial, stats, out, hq, hkv, page, window, sm_scale, head_pdl)
  if (splits == 7) { CHAIN(7); } else { CHAIN(11); }
  #undef CHAIN
}
"""

ATTN_CPP_SRC = r"""
void slide2_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw);
void full_prepare(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope);
void full_post(torch::Tensor att, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv);
void full_split_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t tile, int64_t ring);
void full_verify_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring);
void full_verify17_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode);
void slide4_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc);

void slide2_pdl_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, torch::Tensor table,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor freq, torch::Tensor out, int64_t hq,
    int64_t hkv, int64_t page, int64_t window, double qfactor, double sm_scale, bool rope, int64_t sc, int64_t nw);

void full_fused_forward_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    double sm_scale);

void full_prepare_pdl(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc,
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor freq, int64_t hq, int64_t hkv, bool rope);

void full_verify17_pdl_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks,
    torch::Tensor vs, torch::Tensor partial, torch::Tensor stats, torch::Tensor qkv,
    torch::Tensor out, int64_t hq, int64_t hkv, int64_t page, double sm_scale, int64_t ring,
    torch::Tensor tick, int64_t w1, int64_t w2, int64_t tmode);

void slide_native_forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor loc, torch::Tensor q,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor freq,
    torch::Tensor partial, torch::Tensor stats, torch::Tensor out, int64_t hq, int64_t hkv, int64_t page,
    int64_t window, double sm_scale, bool head_pdl);
void full_flat_forward(torch::Tensor q, torch::Tensor positions, torch::Tensor lengths, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor table, torch::Tensor ks, torch::Tensor vs, torch::Tensor partial,
    torch::Tensor stats, torch::Tensor hdr, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv,
    double sm_scale);
"""

# FA3 BSD-3-Clause, Dao-AILab/flash-attention@bc52a40aef87dc54787c5a7d58fb102f420b1b9b
# Modified: 64x192 FP8 tile, intra-WG overlap off, exhaustive capped splits, forward-only binding.
import time
from pathlib import Path











_attn_module = None
_attn_workspace = {}
_r135_hdr = {}  # r135
R185_FLAT_QF16 = True  # r185: the flat path's q bank in F16 (BF16-rounded queries, exact); False = K22's E4M3


def FULL_SPLITS(b, hkv):
    """Key splits for the full split-KV kernel, shape-only (the device lengths set each split's range), measured on
    the H100: 256 for one request and KV-head pair (one wave of ~10-tile splits); with 64-key tiles (3 CTAs/SM)
    whole waves: 24 at B = 16, 48 at B = 32; below B16, r38 targets 384 CTAs."""
    pairs = b * (hkv // 2)
    if pairs == 1:
        return 256
    if b >= 32:
        return 48
    if b >= 16:
        return 24
    return min(64, max(4, (384 + pairs - 1) // pairs))


def _verify17_splits(b, hkv):
    if b == 1 and hkv == 2:
        return 256
    # Two waves improve mixed request lengths; cap sixteen splits per KV pair.
    target = 512 if b >= 31 else 256
    return min(16, max(1, target // (b * (hkv // 2))))


def _verify17_ring(b, hkv):
    # Five stages retain two resident CTAs on H200; B1 keeps the short-loop control.
    return 4 if b == 1 else 5


# r172: full_verify_native's split table + per-SM ticket at verify full B 2-64 (when the grid has more CTAs than
# SMs). Weights per mille: R172_W1 for one-wave grids (<= 2 x SMs CTAs: v16f), R172_W2 for two waves (v32f);
# R172_TMODE 2 = pairs ranked by blockIdx, 1 = by arrival, 0 = the table by blockIdx; W1 = W2 = 0 is K19.
R172_W1, R172_W2, R172_TMODE = 1500, 1600, 6
_r172_tick = {}


def _attn_ext():
    global _attn_module
    if _attn_module is None:
        _attn_module = load_inline(
            name="okc_attn_pkg_attn_ext", cpp_sources=ATTN_CPP_SRC, cuda_sources=ATTN_CUDA_SRC,
            functions=["full_fused_forward_pdl", "full_prepare_pdl", "full_verify17_pdl_forward", "slide2_pdl_forward", "slide2_forward", "full_prepare", "full_post", "full_split_forward", "full_flat_forward",
                       "full_verify_forward", "full_verify17_forward", "slide4_forward", "slide_native_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3"])
    return _attn_module


# r90 (claude seat): a3's sliding-verify chain (attn_v29c) for these verify-sliding batch sizes: B -> splits. <= 5
# tiles per split needs >= 7 splits for the 33-tile window (2,055 positions): 11 at B = 16 (176 CTAs x 3 tiles), 7 at
# B = 32 (224 CTAs x <= 5 tiles); two CTAs/SM hold 264. Other shapes keep the control's paths.
R90_SLIDE_NATIVE = {16: 11, 32: 7}
R90_HEAD_PDL = False  # v90c: the chain's head (prepare) as a PDL secondary of the qkv GEMM


def _r90_slide_native_splits(b, length, hkv, page, window, theta):
    if length != 8 or page != 1 or hkv % 2 or not theta or not 0 < window <= 2048:
        return 0
    return R90_SLIDE_NATIVE.get(b, 0)


def _r90_slide_native(data, qkv, splits, r155_qb=False):
    """prepare_full<true> -> slide_native<1,5> -> slide_combine_warp<splits> (PDL chain); q, partial, stats and out
    are scratch the chain overwrites in full."""
    cfg = data["config"]
    b, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page, window, theta = cfg["page_size"], cfg["window"], cfg["rope_theta"]
    x = qkv.view(b, length, -1)
    key = (x.device, tuple(x.shape), tuple(x.stride()), hq, hkv, window, theta, "r90", splits)
    bank = _attn_workspace.get(key)
    if bank is None:
        out = torch.empty((b, length, hq * d), dtype=torch.bfloat16, device=x.device)
        freq = torch.tensor([theta ** (-i / d) for i in range(0, d, 2)], dtype=torch.float32, device=x.device)
        q = torch.empty((b * length, hq, d), dtype=torch.float8_e4m3fn, device=x.device)
        partial = torch.empty((b * length * hq, splits, d), dtype=torch.float32, device=x.device)
        stats = torch.empty((b * length * hq, splits, 2), dtype=torch.float32, device=x.device)
        bank = _attn_workspace[key] = (out, q, freq, partial, stats)
    out, q, freq, partial, stats = bank
    _attn_ext().slide_native_forward(x, data["positions"], data["cache_loc"], q, data["k_cache"], data["v_cache"],
                                     data["page_table"], data["k_scale"], data["v_scale"], freq, partial, stats, out,
                                     hq, hkv, page, window, cfg["sm_scale"] * cfg["qk_scale_factor"],
                                     R90_HEAD_PDL or r155_qb)  # r155: the head behind qkvbig's trigger
    return out.view(b * length, hq * d)


# ---- r161: the attention at decode 32 and verify 32 sliding, and (r164) verify 16 sliding, derived from
# vjeux/okc-2026 (Apache-2.0). VJX_CUDA_SRC carries the notice and the numbered list of our changes; the license text is
# VJX_APACHE_LICENSE_2_0 below. r161/tools/make_r161.py derives VJX_CUDA_SRC from the pinned upstream file (commit
# f35a41ee, sha256 5811d22b...a510e) by asserted edits; r164's change (10) (verify 16 sliding's launch) and r167's
# change (11) (a residency cap per launch: the shared-memory request only) on top. Every other shape runs K16's
# kernels, bit-identical.
VJX_APACHE_LICENSE_2_0 = r"""                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

VJX_CUDA_SRC = r"""/* Attention kernel derived from vjeux/okc-2026 (https://github.com/vjeux/okc-2026), muse_attention_decode.py
 * at commit f35a41ee1c13e316dabbf772830d47b23b453393
 * (sha256 5811d22bb985092ba5a29a8f4c8e266de189399ee708d7b14efcb9c9bf5a510e).
 * Copyright (c) 2026 vjeux. Licensed under the Apache License, Version 2.0
 * (http://www.apache.org/licenses/LICENSE-2.0); the full text is VJX_APACHE_LICENSE_2_0 in this file.
 * SPDX-License-Identifier: Apache-2.0
 * Modified by team apullin (modifications Copyright (c) 2026 team apullin, Apache-2.0); changed regions carry
 * "apullin change (n)":
 * (1) a deterministic slot merge replaces the FP32 atomics; (2) the FA3 offset (fix B) replaces LAZYMAX;
 * (3) new K/V rows use K16's arithmetic, pinned FMA forms and x / scale; (4) IEEE division in the normalization
 * and the gate; (5) SPEC, ONE, cluster, flat q_len 1, W0 and the diagnostics removed, launch tables reduced;
 * (6) a page-table stride parameter; (7) per-shape plans and PDL attributes, the residency fallback in the caller;
 * (8) two partials per CTA on long flat segments (builds with the flat kernel only); (9) comments shortened;
 * (10) verify 16 sliding's launch: one CTA per SM, and an L2 prefetch kernel (a PDL secondary of the projection) that
 * brings the windows' page-table entries and old-key K/V rows into L2 while the projection runs;
 * (11) a residency cap for any instance (launch-time shared-memory request only; r167). */
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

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
constexpr int MAXB = 512;               // flat partition: batch bound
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
  float* ws_o;          // apullin change (1): split slots, partials o [row][slot][64] (FP32, relative to 2^m)
  float* ws_ml;         // apullin change (1): split slots, stats (m in log2 units, l relative to 2^m) [row][slot][2]
  int* ws_cnt;
  int B, Hq, Hkv, P, pt_stride, window, rope, n_splits, flat, ns;   // apullin change (6): pt_stride; (1): ns slots/row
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
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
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
// apullin change (3): K16's helpers for the new K/V rows (its BF16 step, its E4M3 cast, its RoPE angle reduction)
__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
// Hopper RN E4M3 conversion; finite overflow saturates to +/-448.
__device__ __forceinline__ uint8_t fp8(float x) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(packed) : "f"(x));
  return uint8_t(packed);
}
__device__ __forceinline__ void rope_sincos(float angle, float* sn, float* cs) {
  // Cody-Waite reduction mod pi/2 before the SFUs (accurate sincosf above 4194304)
  if (fabsf(angle) > 4194304.f) {
    sincosf(angle, sn, cs);
    return;
  }
  const int quadrant = __float2int_rn(angle * 0.63661977236758134308f);
  const float q = float(quadrant);
  float r = fmaf(q, -1.57079625129699707031f, angle);
  r = fmaf(q, -7.54978941586159635335e-8f, r);
  r = fmaf(q, -5.39030252995776476554e-15f, r);
  float s, c;
  __sincosf(r, &s, &c);
  switch (quadrant & 3) {
    case 0: *sn = s;  *cs = c;  break;
    case 1: *sn = c;  *cs = -s; break;
    case 2: *sn = -s; *cs = -c; break;
    default: *sn = -c; *cs = s;
  }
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

// apullin change (1): plain 16-byte / 8-byte global stores, the split slots' writers (no float atomics)
__device__ __forceinline__ void st_v4(float* a, float x, float y, float z, float w) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void st_v2(float* a, float x, float y) {
  asm volatile("st.global.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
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
// sigmoid for the output gate. apullin change (4): IEEE division (was __fdividef)
__device__ __forceinline__ float sigm(float x) {
  return 1.f / (1.f + __expf(-x));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // (called right after the tile loop: the dependent grid may start once every CTA has issued it)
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

// apullin change (1): the deterministic merge. Rows [r_lo, r_hi) of request-pair bp, over this call's slots only
// (splits 0 .. nact-1 hold keys; trailing splits wrote nothing this call, critic 1 F1), in slot order and in the same
// order in every lane of a row: M = max m_s over slots with l_s > 0, w_s = 2^(m_s - M), O = sum w_s o_s,
// L = sum w_s l_s, y = O * (v_scale / L), then rmsnorm * sigmoid(gate). 8 threads per row, 8 dims each; every slot's
// partials and stats and the gate row in one L2 round trip.
// r166 (C): drop a consumed slot line from L2 without its DRAM write-back (discard.global.L2; every call rewrites the
// slots it reads, critic 1 F1's nact bound).
__device__ __forceinline__ void r166_discard(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}
template <int L, int NT>
__device__ __forceinline__ void fin_slots(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                          const int nact, const int r_lo, const int r_hi) {
  constexpr int NS = 8;   // at most 8 slots per row (n_splits <= 8)
  int tid;   // a fresh copy of the thread index: no lane-derived value is shared with the tile loop (r157's pitfall)
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
  const int part = tid & 7;
#pragma unroll 1
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int rr = rbase + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const int sr0 = ((bp * L + j) * 16 + hh) * p.ns;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float4 xa[NS], xb[NS];
    float2 ml[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      xa[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[s] = xa[s];
      ml[s] = make_float2(-INFINITY, 0.f);
      if (act && s < nact) {
        const float* so = p.ws_o + (ix_t)(sr0 + s) * 64 + part * 8;
        xa[s] = __ldcg(reinterpret_cast<const float4*>(so));
        xb[s] = __ldcg(reinterpret_cast<const float4*>(so) + 1);
        ml[s] = __ldcg(reinterpret_cast<const float2*>(p.ws_ml + (ix_t)(sr0 + s) * 2));
      }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < NS; ++s)
      if (ml[s].y > 0.f) mx = fmaxf(mx, ml[s].x);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      const float w = ml[s].y > 0.f ? ex2(ml[s].x - mx) : 0.f;
      y[0] = fmaf(w, xa[s].x, y[0]); y[1] = fmaf(w, xa[s].y, y[1]); y[2] = fmaf(w, xa[s].z, y[2]); y[3] = fmaf(w, xa[s].w, y[3]);
      y[4] = fmaf(w, xb[s].x, y[4]); y[5] = fmaf(w, xb[s].y, y[5]); y[6] = fmaf(w, xb[s].z, y[6]); y[7] = fmaf(w, xb[s].w, y[7]);
      lsum = fmaf(w, ml[s].y, lsum);
    }
    __syncwarp();   // r166 (C): the row's 8 threads consumed its slot loads: drop the slots' partial lines from L2
    if (act)
      for (int q = part; q < 2 * nact; q += 8) r166_discard(p.ws_o + (ix_t)(sr0 + (q >> 1)) * 64 + (q & 1) * 32);
    const float inv = act ? vscale / lsum : 0.f;   // apullin change (4): IEEE division
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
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
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
}


template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int slot_, const int chunk_, const int tb_ = 0) {   // apullin change (1): slot_
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), slot = UNI(slot_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request kernel is built once per launch mode, so each build carries only its own epilogue
  // (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 3 cooperative; 0 = flat kernels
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
  const int ntiles = (end - start + TILE - 1) / TILE;

  if constexpr (ROLE != 1) {

  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.pt_stride;   // apullin change (6): the table's row stride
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
  if (split == 0) {  // warm L2 with the gate rows for whichever CTA finishes last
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
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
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
      float sv, cv;
      rope_sincos(float(seq + j) * S.ifreq[i], &sv, &cv);   // apullin change (3): K16's table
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

  if (has_new) {   // apullin change (3): K16's new-K/V arithmetic (QK-norm, RoPE, BF16, x / scale, E4M3), warp per
                   // (token, KV head) row, lane l holding dims 2l, 2l+1, from the rows staged above (no global load)
    const int wl = tidL & 31, wr = tidL >> 5;
#pragma unroll
    for (int rr = wr; rr < L * 2; rr += NT / 32) {   // row rr: token rr >> 1, KV head rr & 1
      const int jj = rr >> 1, hh = rr & 1;
      const __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&S.kvst[rr * 64 + 2 * wl]);
      const __nv_bfloat162 vb2 = *reinterpret_cast<const __nv_bfloat162*>(&S.kvst[(2 * L + rr) * 64 + 2 * wl]);
      float k0 = __low2float(kb2), k1 = __high2float(kb2);
      // the FMA forms pinned to K16's kernels (critic 1, F2): sum of squares, its butterfly, the norm's argument
      float ss = __fmaf_rn(k0, k0, __fmul_rn(k1, k1));
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = rsqrtf(__fmaf_rn(ss, 1.f / 64.f, 1e-5f));
      k0 = __fmul_rn(k0, inv);
      k1 = __fmul_rn(k1, inv);
      if (p.rope) {
        const float cc = S.cs[jj * 32 + wl], sn = S.sn[jj * 32 + wl], a = k0;
        k0 = __fmaf_rn(a, cc, -__fmul_rn(k1, sn));
        k1 = (L == 1) ? __fmaf_rn(k1, cc, __fmul_rn(a, sn))    // slide_decode<1,8,4,1,0>'s form (d32s)
                      : __fmaf_rn(a, sn, __fmul_rn(k1, cc));   // prepare_full<true,true>, slide_prepare_pdl<true> (v32s, v16s)
      }
      const uint16_t kp = uint16_t(fp8(__fdiv_rn(round_bf16(k0), kscale))) | (uint16_t(fp8(__fdiv_rn(round_bf16(k1), kscale))) << 8);
      const uint16_t vp = uint16_t(fp8(__fdiv_rn(__low2float(vb2), vscale))) | (uint16_t(fp8(__fdiv_rn(__high2float(vb2), vscale))) << 8);
      *reinterpret_cast<uint16_t*>(S.kn + jj * ROWB + hh * 64 + 2 * wl) = kp;
      *reinterpret_cast<uint16_t*>(S.vn + jj * ROWB + hh * 64 + 2 * wl) = vp;
      const int pos = seq + jj;
      if (pos >= start && pos < end) {   // one writer per row: the CTA whose key range holds the new token
        const int64_t row = S.cloc[jj];
        *reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(cache_row(p.k_cache, p, row, (2 * pair + hh) * 64 + 2 * wl))) = kp;
        *reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(cache_row(p.v_cache, p, row, (2 * pair + hh) * 64 + 2 * wl))) = vp;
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
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
    issue_idx(i + 2 * STAGES - 2);
    cp_commit();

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
      l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
  }
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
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
    
    cp_wait<STAGES - 2>();
    __syncthreads();       // tile i landed; previous tile's PV done (V^T buffer free)
      
    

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
      
      dlo = (mlo == -INFINITY) ? 0.f : mlo - 8.f;   // apullin change (2): FA3's offset (max - 8): P <= 2^8
      dhi = (mhi == -INFINITY) ? 0.f : mhi - 8.f;
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.75f || mhi > cr[1] + 8.75f))) {   // apullin change (2):
        // move only when some P would pass 2^8.75 = 430.5 < 432 (never saturates)
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        const float nlo = fmaxf(mlo - 8.f, cr[0]), nhi = fmaxf(mhi - 8.f, cr[1]);   // apullin change (2)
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
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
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
     
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    
  }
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
  if (do_red) {   // apullin change (1): this split's (m, l, o) to its own slot with plain stores (no float atomics)
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const int sr = ((bp * L + j) * 16 + hh) * p.ns + slot;   // [row][slot]
    float* so = p.ws_o + (ix_t)sr * 64;
    if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          st_v4(so + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c], o[mt][t4 + 1][2 * hf + c], o[mt][t4 + 2][2 * hf + c],
                o[mt][t4 + 3][2 * hf + c]);
    } else {
      // natural dims (n-tile t, column c <-> dim 8t + 2tig + c): lane pairs (tig, tig ^ 1) swap halves so each lane
      // holds 4 consecutive dims for one 16-byte store (even tig keeps t even, odd tig keeps t odd)
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf], a1 = o[mt][t][2 * hf + 1];
        const float b0 = o[mt][t + 1][2 * hf], b1 = o[mt][t + 1][2 * hf + 1];
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        st_v4(so + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) st_v2(p.ws_ml + (ix_t)sr * 2, m_r[r], lsum);
  }
  }
  // ordering (apullin change (1)): the slot stores above, a CTA barrier, thread 0's acq_rel atomic (it releases every
  // thread's stores: cumulativity through bar.sync, as CUTLASS's semaphore release), the reader's acquire (the
  // atomic's return or an ld.acquire poll), a CTA barrier, then ld.global.cg of the slots
  csync<WS, NT>();
  if (M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = (n_keys + chunk - 1) / chunk;    // splits with keys: apullin change (1), they bound the slot reads
    int R = (L * 16 + nact - 1) / nact;          // rows per CTA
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
    fin_slots<L, NT>(p, b, pair, bp, vscale, nact, r_lo, r_hi);   // apullin change (1)
    
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  

  // ---- last CTA: merge this call's slots, normalize, rmsnorm * sigmoid(gate), store (apullin change (1)) ----
  fin_slots<L, NT>(p, b, pair, bp, vscale, (n_keys + chunk - 1) / chunk, 0, L * 16);   // nact bounds the reads
  if (tid == 0) p.ws_cnt[bp] = 0;
  }
  }
     // consumers' shared memory is reused by the next segment
   __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}


template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  // apullin change (5): the per-request grids only (SPEC, the clusters and the flat partitions are not in this build)
  static_assert(!FLAT, "this build carries the per-request kernels only");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  // grid (n_splits, B): request b, split s of its window / context
  const int split = blockIdx.x, b = blockIdx.y;
  const int seq = __ldg(p.seq_lens + b);
  const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
  const int n_keys = seq + L - lo;
  // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys
  // and return here; ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI
  const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
  const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
  const int start = lo + split * chunk;
  const int end = min(seq + L, start + chunk);
  if (start >= end) return;
  segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split, chunk);
}

// apullin change (10): verify 16 sliding's L2 prefetch (r164). The projection before the attention (qkvbig) fills 108
// SMs with 216 KB CTAs, so most attention CTAs start only when it exits, each then behind three dependent HBM round
// trips (seq, its page-table entries, their K / V rows). This kernel is the projection's PDL secondary, with CTAs small
// enough to fit beside it: it lets its own dependent (the attention) launch at once, brings every request's window of
// page-table entries, the old-key K / V rows they index and the per-call constants into L2 while the projection runs
// (prefetches only: nothing is written, no register receives data), then waits for the projection before it exits,
// so the attention's grid wait (it is this kernel's PDL secondary) still covers qkv.
__global__ void __launch_bounds__(256) vjx_prefetch(const __grid_constant__ Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int W = p.window, tid = blockIdx.x * 256 + threadIdx.x;
  const int nloc = p.B * 8;     // cache_loc entries: q_len 8 (the caller runs this kernel at verify shapes only)
  if (tid < nloc + 4) {   // the per-call constants and the coop epochs' line (inputs, or this kernel family's own)
    const void* a = tid < nloc ? (const void*)(p.cache_loc + tid) : tid == nloc ? (const void*)p.inv_freq
                  : tid == nloc + 1 ? (const void*)p.k_scale : tid == nloc + 2 ? (const void*)p.v_scale
                  : (const void*)(p.ws_cnt + 24576);
    asm volatile("prefetch.global.L2 [%0];" ::"l"(a) : "memory");
  }
  for (int e = tid; e < p.B * W; e += gridDim.x * 256) {
    const int b = e / W, j = e - b * W;
    const int seq = __ldg(p.seq_lens + b);
    const int pos = max(0, seq + 1 - W) + j;
    if (pos < seq) {   // an old key: its row is final before the projection runs
      const int64_t row = __ldg(p.page_table + (ix_t)b * p.pt_stride + pos);   // page size 1 (the caller's guard)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 128;" ::"l"(cache_row(p.k_cache, p, row, 0)) : "memory");
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 128;" ::"l"(cache_row(p.v_cache, p, row, 0)) : "memory");
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

}  // namespace

// apullin change (7): the instances this build carries, the per-shape launch (plain or with the PDL attribute) and
// the residency check: a cooperative grid that cannot be resident at once is refused (the caller then runs K16's
// path), never downgraded to an instance that was not compiled. 0: <1,false,1> (d32s: last-arriver finalize),
// 1: <1,false,3> (the d32s coop arm), 2: <8,false,3> (v32s, v16s: cooperative finalize). apullin change (10): v16s
// launches instance 2 with mode bits 16 (one CTA per SM) and 32 (vjx_prefetch first).
typedef void (*VjxKern)(const Params);
static int vjx_occ[3] = {0, 0, 0};
static int vjx_nsm = 0;
static bool vjx_ready = false;
static int vjx_occ1 = 0, vjx_smem1 = 0;   // apullin change (10): instance 2 at one CTA per SM (v16s)
// apullin change (11): per instance and cap C (1..7), the smallest request at which at most C CTAs fit on an SM
// (0: the device cannot reach the cap) and the occupancy it gives (r167)
static int vjx_capsm[3][8] = {}, vjx_capocc[3][8] = {};

static VjxKern vjx_kern(int i) {
  return i == 0 ? attn_kernel<1, false, 1> : (i == 1 ? attn_kernel<1, false, 3> : attn_kernel<8, false, 3>);
}
static int vjx_smem(int i) { return (int)(i < 2 ? sizeof(Smem<1, false>) : sizeof(Smem<8, false>)) + 1024; }
static int vjx_threads(int i) { return i < 2 ? Cfg<1, false>::NTX : Cfg<8, false>::NTX; }

// shared-memory attributes and the occupancy queries: once, in prepare (never inside a capture)
void vjx_warm() {
  if (vjx_ready) return;
  for (int i = 0; i < 3; ++i) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(vjx_kern(i), cudaFuncAttributeMaxDynamicSharedMemorySize, vjx_smem(i)));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&vjx_occ[i], vjx_kern(i), vjx_threads(i), vjx_smem(i)));
  }
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&vjx_nsm, cudaDevAttrMultiProcessorCount, dev));
  // apullin change (10): one CTA per SM: request more than half an SM's shared memory (the bytes past the struct are
  // never touched)
  int smsm = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&smsm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  vjx_smem1 = smsm / 2 + 1024 > vjx_smem(2) ? smsm / 2 + 1024 : vjx_smem(2);
  C10_CUDA_CHECK(cudaFuncSetAttribute(vjx_kern(2), cudaFuncAttributeMaxDynamicSharedMemorySize, vjx_smem1));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&vjx_occ1, vjx_kern(2), vjx_threads(2), vjx_smem1));
  // apullin change (11): the residency caps. The dynamic limit goes to the opt-in maximum first (the occupancy query
  // answers 0 above the current limit); a launch still requests only its own size.
  int optin = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  for (int i = 0; i < 3; ++i) {
    cudaFuncAttributes fa;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, vjx_kern(i)));
    const int top = optin - (int)fa.sharedSizeBytes;
    if (top < vjx_smem(i)) continue;
    C10_CUDA_CHECK(cudaFuncSetAttribute(vjx_kern(i), cudaFuncAttributeMaxDynamicSharedMemorySize, top));
    auto occ = [&](int s) {
      int o = 0;
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, vjx_kern(i), vjx_threads(i), s));
      return o;
    };
    const int otop = occ(top);
    for (int c = 1; c < 8; ++c) {
      int s = vjx_smem(i);
      if (occ(s) > c) {
        if (otop < 1 || otop > c) continue;   // unreachable: vjx_capsm stays 0 and the launch refuses the cap
        int lo = s, hi = top;
        while (hi - lo > 128) {
          const int mid = (lo + hi) / 2 / 128 * 128;
          if (mid <= lo) break;
          if (occ(mid) > c) lo = mid; else hi = mid;
        }
        s = hi;
      }
      vjx_capsm[i][c] = s;
      vjx_capocc[i][c] = occ(s);
    }
  }
  vjx_ready = true;
}

// One launch per attention call (page size 1, two KV heads, 16 query heads, head dim 64: the caller's guards).
// Returns 0 once launched; any other value means nothing ran (a shape or config refusal) and K16's path runs.
int64_t vjx_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_a, torch::Tensor ws_b,
                torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t window, int64_t rope, int64_t n_splits,
                int64_t mode, int64_t pdl, double scale_log2) {
  // apullin change (10): mode bits 16 (one CTA per SM) and 32 (vjx_prefetch first) on the cooperative q_len 8
  // instance (verify 16 sliding)
  const bool one = (mode & 16) != 0, pf = (mode & 32) != 0;
  const int base = (int)(mode & 15);
  // apullin change (11): mode bits 256 x C, a residency cap of C CTAs per SM on any instance (r167)
  const int cap = (int)((mode >> 8) & 7);
  const int64_t plain = mode & ~(int64_t)(7 << 8);
  const int i = L == 1 ? (plain == 3 ? 1 : (plain == 1 ? 0 : -1)) : ((L == 8 && base == 3 && (plain & ~63) == 0) ? 2 : -1);
  if (!vjx_ready || i < 0 || n_splits < 1 || n_splits > 8 || B < 1 || B > 4096) return 1;
  if (cap && (one || vjx_capsm[i][cap] == 0)) return 6;   // apullin change (11)
  if (qkv.numel() >= (1LL << 31) || page_table.numel() >= (1LL << 31) || out.numel() >= (1LL << 31) ||
      k_cache.numel() / 128 >= (1LL << 31) || k_cache.numel() != v_cache.numel() || ws_cnt.numel() < 32768)
    return 2;
  if ((long long)B * L * 16 * n_splits * 64 > ws_a.numel() || (long long)B * L * 16 * n_splits * 2 > ws_b.numel()) return 3;
  if ((long long)n_splits * B > (long long)(cap ? vjx_capocc[i][cap] : one ? vjx_occ1 : vjx_occ[i]) * vjx_nsm && base == 3)
    return 4;   // not all resident (apullin change (11): at the capped occupancy)
  if (pf && (window <= 0 || (long long)B * window >= (1LL << 31))) return 5;   // apullin change (10)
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
  p.ws_o = ws_a.data_ptr<float>();
  p.ws_ml = ws_b.data_ptr<float>();
  p.ns = (int)n_splits;
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = 16; p.Hkv = 2; p.P = 1; p.lp = 0;
  p.pt_stride = (int)page_table.stride(0);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = 0;
  p.ns_magic = n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = 128; p.lrb = 7;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  p.scale_log2 = (float)scale_log2;
  p.coop = base == 3 ? 1 : 0;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)n_splits, (unsigned)B, 1u);
  cfg.blockDim = dim3((unsigned)vjx_threads(i), 1u, 1u);
  // apullin change (10): one CTA per SM; (11): a residency cap
  cfg.dynamicSmemBytes = (size_t)(cap ? vjx_capsm[i][cap] : one ? vjx_smem1 : vjx_smem(i));
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (pf && pdl) {   // apullin change (10): vjx_prefetch as the projection's PDL secondary; the attention below is then
                     // its PDL secondary, and its grid wait covers qkv through vjx_prefetch's own wait
    cudaLaunchConfig_t pc = {};
    const long long blocks = ((long long)B * window + 255) / 256;
    pc.gridDim = dim3((unsigned)(blocks < vjx_nsm ? blocks : vjx_nsm), 1u, 1u);
    pc.blockDim = dim3(256u, 1u, 1u);
    pc.dynamicSmemBytes = 0;
    pc.stream = cfg.stream;
    pc.attrs = attr;
    pc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, vjx_prefetch, p));
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, vjx_kern(i), p));
  return 0;
}
"""

VJX_CPP_SRC = r"""
int64_t vjx_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_a, torch::Tensor ws_b,
                torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t window, int64_t rope, int64_t n_splits,
                int64_t mode, int64_t pdl, double scale_log2);
void vjx_warm();
"""

VJX_ON = True
# (batch, q_len, window) -> shape; page size 1, two KV heads, 16 query heads, head dim 64 (checked per call)
VJX_SHAPES = {(32, 1, 2048): 'd32s', (32, 8, 2048): 'v32s', (16, 8, 2048): 'v16s'}
# shape -> (splits per request, launch mode: 1 plain with a last-arriver finalize, 3 cooperative finalize, plus
# 16 one CTA per SM and 32 the L2 prefetch kernel first (r164), 256 x C at most C CTAs per SM (r167); PDL:
# True / False, or None = a PDL secondary only behind qkvbig, r155)
VJX_PLAN = {"d32s": (8, 513, True), "v32s": (4, 3, False), "v16s": (8, 19, None)}
VJX_OUT = {"d32s": (32, 1), "v32s": (32, 8), "v16s": (16, 8)}
VJX_SLOT_ROWS = 32768  # split slots per call: rows x slots, at most 4,096 rows x 8 slots
VJX_LOG2E = 1.4426950408889634
_vjx_box = {}
_vjx_state = None


def _vjx_ext():
    return load_inline(name="okc_attn_pkg_vjx", cpp_sources=VJX_CPP_SRC, cuda_sources=VJX_CUDA_SRC,
                       functions=["vjx_run", "vjx_warm"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                       extra_cflags=["-O3"], verbose=False)


def _vjx_build():
    """prepare()'s build thread: never raises; a failed build keeps K16's attention."""
    try:
        _vjx_box["ext"] = _vjx_ext()
    except Exception as exc:  # noqa: BLE001
        _vjx_box["err"] = repr(exc)[-200:]


def _vjx_prepare(device):
    """Before any capture: warm the extension (shared-memory attributes, occupancy) and allocate everything a call
    uses: the split slots, the integer counters (zeroed once here; the kernel resets them itself), the out buffers and
    both RoPE tables (K16's recipe: theta^(-i/64) in Python doubles, rounded to FP32; zeros on full layers)."""
    global _vjx_state
    _vjx_state = None
    ext = _vjx_box.get("ext")
    if ext is None:
        print("R161_VJX off: " + _vjx_box.get("err", "no build")[-120:], flush=True)
        return None
    try:
        ext.vjx_warm()
        st = {"ext": ext,
              "freq": {float(ROPE_THETA): torch.tensor([ROPE_THETA ** (-i / 64) for i in range(0, 64, 2)],
                                                       dtype=torch.float32, device=device),
                       0.0: torch.zeros(32, dtype=torch.float32, device=device)},
              "ws_o": torch.zeros(VJX_SLOT_ROWS * 64, dtype=torch.float32, device=device),
              "ws_ml": torch.zeros(VJX_SLOT_ROWS * 2, dtype=torch.float32, device=device),
              "ws_cnt": torch.zeros(32768, dtype=torch.int32, device=device),
              "out": {k: torch.empty((b, n, 1024), dtype=torch.bfloat16, device=device) for k, (b, n) in VJX_OUT.items()}}
    except Exception as exc:  # noqa: BLE001
        print("R161_VJX off: " + repr(exc)[-120:], flush=True)
        return None
    _vjx_state = st
    print("R161_VJX on: " + (",".join(sorted(VJX_SHAPES.values())) or "none"), flush=True)
    return st


def _vjx_attention(data, qkv, r155_qb):
    """The gated attention output [T, 1024] at VJX_SHAPES (one launch: the new K/V rows, split attention, the
    deterministic slot merge, rmsnorm * sigmoid(gate)), or None, and K16's paths run. Shape and config checks only."""
    st = _vjx_state
    if st is None:
        return None
    cfg = data["config"]
    b, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
    shape = VJX_SHAPES.get((b, length, window))
    if (shape is None or cfg["page_size"] != 1 or cfg["num_kv_heads"] != 2 or cfg["num_q_heads"] != 16
            or cfg["head_dim"] != 64):
        return None
    freq = st["freq"].get(float(cfg["rope_theta"]))
    sl, loc, pt, kc, vc = data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"]
    if (freq is None or qkv.dtype != torch.bfloat16 or tuple(qkv.shape) != (b * length, 2304) or not qkv.is_contiguous()
            or sl.dtype != torch.int32 or not sl.is_contiguous() or loc.dtype != torch.int64 or not loc.is_contiguous()
            or pt.dtype != torch.int32 or pt.dim() != 2 or pt.stride(1) != 1 or not kc.is_contiguous()
            or not vc.is_contiguous() or kc.element_size() != 1 or vc.element_size() != 1
            or kc.numel() >= 1 << 31 or pt.numel() >= 1 << 31):
        return None
    splits, mode, pdl = VJX_PLAN[shape]
    out = st["out"][shape]
    if tuple(out.shape) != (b, length, 1024):
        return None
    rc = st["ext"].vjx_run(qkv, sl, loc, kc, vc, pt, data["k_scale"], data["v_scale"], freq, out, st["ws_o"],
                           st["ws_ml"], st["ws_cnt"], b, length, window, 1 if cfg["rope_theta"] else 0, splits, mode,
                           int(bool(r155_qb) if pdl is None else pdl),
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * VJX_LOG2E)
    return out.view(b * length, 1024) if rc == 0 else None


def _attention(data, qkv, r155_qb=False):
    """The gated attention output [T, Hq*64] from the fused projection [T, 2304] (attention_decode v18 with r38 decode dispatch), or None
    for shapes it doesn't cover (the caller then runs SGLang's modules)."""
    cfg = data["config"]
    b, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page, window, theta = cfg["page_size"], cfg["window"], cfg["rope_theta"]
    if d != 64 or hq != 8 * hkv or length not in (1, 8) or not 0 <= window <= 2048:
        return None
    if VJX_ON:  # r161: the vjeux-derived attention at VJX_SHAPES; None = K16's paths below
        o = _vjx_attention(data, qkv, r155_qb)
        if o is not None:
            return o
    r90_splits = _r90_slide_native_splits(b, length, hkv, page, window, theta)
    if r90_splits:  # r90: verify sliding on a3's native-ring chain (dispatch above)
        return _r90_slide_native(data, qkv, r90_splits, r155_qb)
    fused = bool(window) and (length == 1 or b * hkv <= 8)  # r25 small-batch verify
    # Full-layer decode uses split-KV at all batches; r38 covers B2-15 with a 384-CTA wave budget. Full-layer
    # verify at B = 1 keeps v10's gather kernel; B >= 2 uses r17b's FA3 64x192 retile (8/4 capped splits).
    split = not window and length == 1 and hkv % 2 == 0
    verify = not window and length == 8 and b == 1 and hkv % 2 == 0
    verify17 = not window and length == 8 and hkv % 2 == 0 and page == 1 and (b >= 5 or (b == 1 and hkv == 2))  # dl_v58h: native from B 5 (B 2-4 keep SGLang's FA3)
    retile = False  # dl_v58e: the vendored FA3 retile build is gone; these nearby shapes take SGLang's FA3 below
    pipe = bool(window) and length == 8 and 32 < b * hkv < 96
    x = qkv.view(b, length, -1)
    many = b * (hkv // 2) > 1
    tile = (64 if many else 32) if split else 0  # 64-key tiles, three ring stages, for several requests
    splits = FULL_SPLITS(b, hkv) if split else 0
    flat = split and many and page == 1 and PKG_FLAT_MIN_B <= b <= 64  # r135; board_pkg/attn: PKG_FLAT_MIN_B
    if flat:
        splits = 3 * torch.cuda.get_device_properties(x.device).multi_processor_count
    if verify:  # two resident 256-thread CTAs/SM: one wave of splits
        splits = min(256, max(1, 256 // (b * (hkv // 2))))
    if verify17:
        splits = _verify17_splits(b, hkv)
    qf16 = flat and R185_FLAT_QF16  # r185: the flat path's F16 q bank (its own key)
    key = (x.device, tuple(x.shape), tuple(x.stride()), hq, hkv, window, theta, fused, pipe, split, tile, verify, verify17, retile, qf16)
    bank = _attn_workspace.get(key)
    if bank is None:
        out = torch.empty((b, length, hq * d), dtype=torch.bfloat16, device=x.device)
        # Config constants and fully overwritten scratch only; nothing derived from an input is kept.
        freq = torch.tensor([theta ** (-i / d) for i in range(0, d, 2)] if theta else [0.0] * 32,
                            dtype=torch.float32, device=x.device)
        if fused:
            bank = (out, freq)
        elif split or verify or verify17:
            q = torch.empty((b * length, hq, d), dtype=torch.float16 if qf16 else torch.float8_e4m3fn, device=x.device)
            partial = torch.empty((b * length * hq, splits, d), dtype=torch.float32, device=x.device)
            stats = torch.empty((b * length * hq, splits, 2), dtype=torch.float32, device=x.device)
            bank = (out, q, freq, partial, stats)
        else:
            q = torch.empty((b * length, hq, d), dtype=torch.float8_e4m3fn, device=x.device)
            bank = (out, q, freq)
        _attn_workspace[key] = bank
    ext = _attn_ext()
    if pipe:
        out, q, freq = bank
        ext.slide4_forward(x, data["positions"], data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"],
                           data["page_table"], data["k_scale"], data["v_scale"], freq, out,
                           hq, hkv, page, window, cfg["qk_scale_factor"], cfg["sm_scale"], bool(theta), 2)
        return out.view(b * length, hq * d)
    if fused:
        out, freq = bank
        sc, nw = (8, 4) if length == 1 and b >= 8 else (8, 8)
        slide_fn = ext.slide2_pdl_forward if b == 1 else ext.slide2_forward  # r66: verify 1 too
        slide_fn(x, data["positions"], data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"],
                           data["page_table"], data["k_scale"], data["v_scale"], freq, out,
                           hq, hkv, page, window, cfg["qk_scale_factor"], cfg["sm_scale"], bool(theta),
                           sc, nw)
        return out.view(b * length, hq * d)
    if split or verify or verify17:
        out, q, freq, partial, stats = bank
    else:
        out, q, freq = bank
    if split and b * (hkv // 2) == 1:  # one request: the preparation runs inside the split kernel
        ext.full_fused_forward_pdl(x, data["positions"], data["cache_loc"], data["cache_seqlens"], data["k_cache"],
                               data["v_cache"], data["page_table"], data["k_scale"], data["v_scale"], partial, stats,
                               out, hq, hkv, page, cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out.view(b * length, hq * d)
    prepare_fn = ext.full_prepare_pdl if (split and many) or (verify17 and (b == 1 or r155_qb)) else ext.full_prepare  # dl_v94: PDL chain at verify 1 only (verify 16/32 full read -0.24 / -0.37% with it, r91 lab)
    prepare_fn(x, data["positions"], data["cache_loc"], q, data["k_cache"], data["v_cache"],
                     data["k_scale"], data["v_scale"], freq, hq, hkv, bool(theta))
    if flat:
        hdr = _r135_hdr.get((x.device, b))
        if hdr is None:
            hdr = _r135_hdr[(x.device, b)] = torch.zeros((b,), dtype=torch.int32, device=x.device)
        ext.full_flat_forward(q, data["positions"], data["cache_seqlens"], data["k_cache"], data["v_cache"],
                              data["page_table"], data["k_scale"], data["v_scale"], partial, stats, hdr, x, out,
                              hq, hkv, cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out.view(b * length, hq * d)
    if split:
        ext.full_split_forward(q, data["positions"], data["cache_seqlens"], data["k_cache"], data["v_cache"],
                               data["page_table"], data["k_scale"], data["v_scale"], partial, stats, x, out,
                               hq, hkv, page, cfg["sm_scale"] * cfg["qk_scale_factor"], tile, 3 if many else 4)
        return out.view(b * length, hq * d)
    if verify or verify17:
        fn = (ext.full_verify17_pdl_forward if (b == 1 or r155_qb) else ext.full_verify17_forward) if verify17 else ext.full_verify_forward  # dl_v94; r155 tf: the PDL chain behind qkvbig
        tick = ()
        if verify17:  # r172: the ticket counters (zero at rest: every launch returns them to zero)
            t = _r172_tick.get((x.device, b))
            if t is None:
                t = _r172_tick[(x.device, b)] = torch.zeros((640,), dtype=torch.int32, device=x.device)
            tick = (t, R172_W1, R172_W2, R172_TMODE)
        fn(q, data["positions"], data["cache_seqlens"], data["k_cache"], data["v_cache"],
                                data["page_table"], data["k_scale"], data["v_scale"], partial, stats, x, out,
                                hq, hkv, page, cfg["sm_scale"] * cfg["qk_scale_factor"], _verify17_ring(b, hkv) if verify17 else 4,
                                *tick)
        return out.view(b * length, hq * d)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(b, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(b, hkv))
    att = flash_attn_with_kvcache(
        q=q, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(att, tuple):
        att = att[0]
    ext.full_post(att, x, out, hq, hkv)
    return out.view(b * length, hq * d)


# ---- board_pkg/attn: this board's dispatch, where it differs from the layer's. Each choice was timed paired against
# the layer's on the judge's H200 (judge check 65b5c264de1044dd's lab: 300 pairs per shape, cold L2, CUDA graphs).
# decode 16 sliding: VJX's decode instance, 8 splits, no residency cap: 8.96 us against slide_decode's 10.34 (ratio
# 0.867 [0.863, 0.871]). The layer keeps K16's paced slide_decode there, which shares DRAM with its qkv GEMM.
VJX_SHAPES[(16, 1, 2048)] = "d16s"
VJX_PLAN["d16s"] = (8, 1, True)
VJX_OUT["d16s"] = (16, 1)
# verify 32 sliding: one CTA per SM: 15.87 against 15.97 us (0.992 [0.991, 0.995]).
VJX_PLAN["v32s"] = (4, 19, False)
# decode 16 full: K16's full_dec chain (24 splits): 89.98 against full_flat's 90.66 us (0.990 [0.989, 0.992]);
# full_flat from B = 17 (decode 32: 174.08 against full_dec's 174.91 with 48 splits).
PKG_FLAT_MIN_B = 17
# verify 16 and 32 full: the PDL prepare -> fvn -> combine chain (r155's flag): verify 32 191.10 against 192.45 us
# (0.993 [0.993, 0.994]); verify 16 101.92 against 105.89 without it.
PKG_PDL_CHAIN_TOKENS = (128, 256)


_norms = {}
_rope = {}


def _sglang(data):
    """The baseline path, for unsupported shapes or measured regressions."""
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate

    cfg = data["config"]
    b, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    x = data["qkv"].view(b * length, -1)
    key = (hq, hkv, d)
    norm = _norms.get(key)
    if norm is None:
        norm = _norms[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=1e-5)
    theta = cfg["rope_theta"]
    if theta:
        rk = (x.device, theta, d)
        cs = _rope.get(rk)
        if cs is None:
            inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=x.device) / d))
            freq = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float32, device=x.device), inv)
            cs = _rope[rk] = torch.cat((freq.cos(), freq.sin()), dim=-1)
        q, k = norm(x, data["positions"], cs)
    else:
        q, k = norm(x)
    v = x[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k = k.reshape(b * length, hkv * d)
    if cfg["kv_scale"] != 1.0:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(torch.float8_e4m3fn).view(torch.uint8), v.to(torch.float8_e4m3fn).view(torch.uint8),
                data["k_cache"].view(-1, hkv * d).view(torch.uint8),
                data["v_cache"].view(-1, hkv * d).view(torch.uint8), data["cache_loc"], reserved_skip_index=-1)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(b, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(b, hkv))
    window = cfg["window"]
    att = flash_attn_with_kvcache(
        q=q.view(b * length, hq, d).to(torch.float8_e4m3fn),
        k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(att, tuple):
        att = att[0]
    out = rms_norm_gate(att.reshape(b * length, hq * d).to(torch.bfloat16),
                        x[:, (hq + 2 * hkv) * d:], None, head_dim=d, eps=1e-5, has_norm=True)
    return out.view(b, length, hq * d)


_ready = {}


def _setup(device):
    """Once, on the first (eager) call: build the attention and VJX extensions side by side, then VJX's warm-up and
    workspaces. These are the attention's steps of K23b's prepare(); a failed VJX build leaves VJX off (K16's paths)."""
    if device in _ready:
        return
    t0 = _time.time()
    vjx = threading.Thread(target=_vjx_build, daemon=True)
    vjx.start()
    _attn_ext()
    t1 = _time.time()
    vjx.join()
    t2 = _time.time()
    _vjx_prepare(device)
    _ready[device] = True
    print(f"ATTN_PKG ready: attn build {t1 - t0:.1f} s, vjx joined at {t2 - t0:.1f} s", flush=True)


def kernel_fn(data):
    cfg = data["config"]
    b, length, hq, d = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["head_dim"]
    x = data["qkv"]
    _setup(x.device)
    # r155's flag (the layer's at T = 128): PDL launches at verify 16 sliding and the PDL full-verify chain; this board
    # also takes the chain at T = 256 (verify 32 full; see PKG_PDL_CHAIN_TOKENS).
    o = _attention(data, x.view(b * length, -1), b * length in PKG_PDL_CHAIN_TOKENS)
    if o is None:
        return _sglang(data)
    return o.view(b, length, hq * d)
