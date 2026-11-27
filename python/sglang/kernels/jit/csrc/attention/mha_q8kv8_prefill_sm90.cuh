// SPDX-License-Identifier: Apache-2.0
// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2026 Gaurav Jain <https://github.com/gauravjain14/muse-okc-submissions>
// SPDX-License-Identifier: Apache-2.0
// Adapted from gauravjain14/muse-okc-submissions @ 30a2bcf, muse_prefill_layer (the "attn8" FP8
// prefill attention: kernels kv_pack, attn_fwd and attn_comb of the milestone-10 build, with the
// stream-K-only module settings ATT_CW 3, ATT_NS 8, ATT_COMB 3, ATT_SK_ONLY 1, ATT_PP 0,
// ATT_SK_BETA 12, KVP_ILP 1).
// SGLang contract: ragged cu_seqlens_q / cache_seqlens; K/V cache is read-only after SGLang's store;
// SGLang's FP8 query; FP32 scores and pre-E4M3 row sums; scale applied to scores;
// BF16 O / l before SGLang's norm/gate; split tables per launch, row offsets 64-bit.
// SPDX-SnippetEnd

/**
 * \brief Paged prefill (extend) attention for an FP8 E4M3 query over an FP8 E4M3 KV cache on
 * Hopper: head_dim 64, 8 query heads per KV head, causal, no sliding window, page size 1.
 *
 * kv_pack builds ctab / sktab and gathers 128-key tiles: K [128][64 B], 64-byte swizzle;
 * V^T [64 d][128 keys], each 16-key unit permuted for the register P fragment.
 * attn_fwd: one 512-thread CTA per SM; one producer warpgroup, 8-stage mbarrier ring;
 * three consumer warpgroups, each owning 8 tokens x 8 query heads (64 rows) of one KV head.
 * QK uses m64n128k32 E4M3/FP32; PV uses m64n64k32. A quad holds each row's keys.
 * Stream-K splits (KV head, query block, tile); attn_comb merges per-CTA partial slots.
 *  - attn_comb: sums the slots of every split query block and writes its output.
 *
 * Precision: the query is the FP8 E4M3 query SGLang hands FA3; scores, the running max, the
 * rescale, the row sum and the accumulators are FP32 as in FA3; P goes to the P V^T product as
 * E4M3 at a scale of 2^8, and the row sum adds P before that rounding, both as in FA3's FP8 path.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace q8kv8_prefill {

constexpr int32_t kHeadDim = 64;
constexpr int32_t kGroup = 8;  // query heads per KV head
constexpr int32_t kTileKeys = 128;
constexpr int32_t kConsumerWarpgroups = 3;
constexpr int32_t kBlockTokens = 8 * kConsumerWarpgroups;  // tokens per query block
constexpr int32_t kStages = 8;
constexpr int32_t kTileBytes = 8192;
constexpr int32_t kStageBytes = 2 * kTileBytes;  // K tile | V^T tile
constexpr int32_t kSkBeta = 12;        // stream-K cost of a segment start, in tiles
constexpr int32_t kSlotFloats = 128 * 36;  // one consumer warpgroup's partial: 128 threads x (32 O + 2 l + 2 m)
constexpr int32_t kConsumerRegs = 160;
constexpr int32_t kProducerRegs = 24;
constexpr uint32_t kFwdThreads = 128 * (1 + kConsumerWarpgroups);
constexpr uint32_t kPackThreads = 256;
constexpr uint32_t kCombThreads = 128;
constexpr uint32_t kBarrierBytes = 16 * kStages + 64;
// stages, barriers and flags, plus slack to 1024-align the dynamic shared memory base
constexpr uint32_t kFwdSmemBytes = kStages * kStageBytes + kBarrierBytes + 1024;

static_assert(kConsumerWarpgroups == 3, "the register split below (24 + 3 x 160) is for 3 consumers");
static_assert(kHeadDim == 64, "the tile layouts and fragments are for head_dim 64");

typedef uint32_t u32;
typedef uint16_t u16;
typedef uint64_t u64;
typedef uint8_t u8;

struct Params {
  const u8* __restrict__ q8;
  const u8* __restrict__ k_cache;
  const u8* __restrict__ v_cache;
  const int32_t* __restrict__ page_table;
  const int32_t* __restrict__ cache_seqlens;
  const int32_t* __restrict__ cu_seqlens_q;
  int32_t* ctab;        // [B][nqb_max + 1] tile prefix over a request's query blocks (work order)
  int32_t* sktab;       // [B][G + 1 + 6 nqb_max] CTA start tiles, then (c0, c1, first-part flag) per unit
  u8* kp;               // [B][hkv][nta][8192] K tiles
  u8* vp;               // [B][hkv][nta][8192] V^T tiles
  float* pslot;         // [B][G][2][CW][kSlotFloats] stream-K partials
  __nv_bfloat16* out;
  int64_t pt_stride;    // page_table row stride, elements
  int32_t b0;           // first request of this launch
  int32_t B;            // requests in this launch
  int32_t nqb_max;      // query blocks of the longest request
  int32_t nta;          // tiles of the longest context
  int32_t page_size;
  int32_t grid;         // attn_fwd's grid (attn_comb finds a block's parts from it)
  float scale_log2;     // softmax scale x log2(e)
};

/// \brief One request of the launch: its query rows, cached prefix and query blocks.
struct Req {
  int32_t q0, L, L0, total, nqb;
};

SGL_DEVICE Req req_of(const Params& p, int32_t b) {
  Req r;
  const int32_t ab = p.b0 + b;
  r.q0 = p.cu_seqlens_q[ab];
  r.L = p.cu_seqlens_q[ab + 1] - r.q0;
  r.total = p.cache_seqlens[ab];
  r.L0 = r.total - r.L;
  r.nqb = (r.L + kBlockTokens - 1) / kBlockTokens;
  return r;
}

// Alternating short/long causal blocks balances per-block costs across CTAs.
SGL_DEVICE int32_t qb_of(int32_t i, int32_t nqb) {
  return (i & 1) ? nqb - 1 - (i >> 1) : (i >> 1);
}
// Keys visible to query block qb: [0, L0 + i1), i.e. this many 128-key tiles.
SGL_DEVICE int32_t block_tiles(const Req& r, int32_t qb) {
  const int32_t i1 = min(qb * kBlockTokens + kBlockTokens, r.L);
  return (r.L0 + i1 + kTileKeys - 1) / kTileKeys;
}
SGL_DEVICE int32_t table_stride(const Params& p) {
  return p.grid + 1 + 6 * p.nqb_max;
}

// ---- PTX helpers ----
SGL_DEVICE u32 smem_addr(const void* ptr) {
  u32 r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(ptr));
  return r;
}
SGL_DEVICE void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SGL_DEVICE void mbar_arrive_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// the spin loop lives inside the asm: no divergent control flow around the wgmmas
SGL_DEVICE void mbar_wait(u32 bar, u32 parity) {
  asm volatile(
      "{ .reg .pred P1; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; "
      "bra WAIT_%=; DONE_%=: }" ::"r"(bar),
      "r"(parity)
      : "memory");
}
// arrive by one thread of the warpgroup, without a branch
SGL_DEVICE void mbar_arrive_if(u32 bar, int pred) {
  asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %1, 0; @P1 mbarrier.arrive.shared::cta.b64 _, [%0]; }" ::"r"(bar),
               "r"(pred)
               : "memory");
}
SGL_DEVICE void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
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
// K tile: [128 keys][64 B], 64-byte swizzle (16 B chunk c of row r at c ^ ((r >> 1) & 3)), 8-row groups 512 B apart
SGL_DEVICE u64 desc_k(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(512 >> 4) << 32) | ((u64)2 << 62);
}
// V^T tile: [64 d][128 B = 128 keys, permuted], 128-byte swizzle, 8-row groups 1024 B apart
SGL_DEVICE u64 desc_v(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}

// S[16][4] (+)= Q (64 x 32 FP8, registers) * K^T (32 x 128, shared), FP32 accumulators
SGL_DEVICE void wgmma_qk(float (&s)[16][4], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %68, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,"
      "%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %69, p, 1, 1; }"
      : "+f"(s[0][0]), "+f"(s[0][1]), "+f"(s[0][2]), "+f"(s[0][3]), "+f"(s[1][0]), "+f"(s[1][1]), "+f"(s[1][2]),
        "+f"(s[1][3]), "+f"(s[2][0]), "+f"(s[2][1]), "+f"(s[2][2]), "+f"(s[2][3]), "+f"(s[3][0]), "+f"(s[3][1]),
        "+f"(s[3][2]), "+f"(s[3][3]), "+f"(s[4][0]), "+f"(s[4][1]), "+f"(s[4][2]), "+f"(s[4][3]), "+f"(s[5][0]),
        "+f"(s[5][1]), "+f"(s[5][2]), "+f"(s[5][3]), "+f"(s[6][0]), "+f"(s[6][1]), "+f"(s[6][2]), "+f"(s[6][3]),
        "+f"(s[7][0]), "+f"(s[7][1]), "+f"(s[7][2]), "+f"(s[7][3]), "+f"(s[8][0]), "+f"(s[8][1]), "+f"(s[8][2]),
        "+f"(s[8][3]), "+f"(s[9][0]), "+f"(s[9][1]), "+f"(s[9][2]), "+f"(s[9][3]), "+f"(s[10][0]), "+f"(s[10][1]),
        "+f"(s[10][2]), "+f"(s[10][3]), "+f"(s[11][0]), "+f"(s[11][1]), "+f"(s[11][2]), "+f"(s[11][3]),
        "+f"(s[12][0]), "+f"(s[12][1]), "+f"(s[12][2]), "+f"(s[12][3]), "+f"(s[13][0]), "+f"(s[13][1]),
        "+f"(s[13][2]), "+f"(s[13][3]), "+f"(s[14][0]), "+f"(s[14][1]), "+f"(s[14][2]), "+f"(s[14][3]),
        "+f"(s[15][0]), "+f"(s[15][1]), "+f"(s[15][2]), "+f"(s[15][3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(accumulate), "l"(desc));
}
// O[8][4] += P (64 x 32 FP8, registers) * V (32 keys x 64 d, shared, K-major V^T)
SGL_DEVICE void wgmma_pv(float (&o)[8][4], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1; }"
      : "+f"(o[0][0]), "+f"(o[0][1]), "+f"(o[0][2]), "+f"(o[0][3]), "+f"(o[1][0]), "+f"(o[1][1]), "+f"(o[1][2]),
        "+f"(o[1][3]), "+f"(o[2][0]), "+f"(o[2][1]), "+f"(o[2][2]), "+f"(o[2][3]), "+f"(o[3][0]), "+f"(o[3][1]),
        "+f"(o[3][2]), "+f"(o[3][3]), "+f"(o[4][0]), "+f"(o[4][1]), "+f"(o[4][2]), "+f"(o[4][3]), "+f"(o[5][0]),
        "+f"(o[5][1]), "+f"(o[5][2]), "+f"(o[5][3]), "+f"(o[6][0]), "+f"(o[6][1]), "+f"(o[6][2]), "+f"(o[6][3]),
        "+f"(o[7][0]), "+f"(o[7][1]), "+f"(o[7][2]), "+f"(o[7][3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
SGL_DEVICE u32 pack_e4m3x4(float a, float b, float c, float d) {  // bytes a, b, c, d (low to high)
  u16 lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  u32 r;
  asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi));
  return r;
}
template <int NA>
SGL_DEVICE void pin(float (&a)[NA][4]) {
#pragma unroll
  for (int i = 0; i < NA; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(a[i][j])::"memory");
}
SGL_DEVICE float ex2_mufu(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
/// \brief FA3's `1.f / sum` under --use_fast_math, with its guard: 0 for a zero, subnormal or NaN sum.
SGL_DEVICE float fa3_inv_sum(float l) {
  float r;
  asm("{\n.reg .pred z;\nsetp.equ.ftz.f32 z, %1, 0f00000000;\nrcp.approx.ftz.f32 %0, %1;\n@z mov.f32 %0, 0f00000000;\n}\n"
      : "=f"(r)
      : "f"(l));
  return r;
}
/// \brief FA3's rescale of an FP32 accumulator by `fa3_inv_sum(l)`, a flush-to-zero multiply.
SGL_DEVICE float fa3_scale(float o, float inv_sum) {
  float r;
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(o), "f"(inv_sum));
  return r;
}
SGL_DEVICE u32 prmt(u32 a, u32 b, u32 sel) {
  u32 r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

// ---- kv_pack ----
// Blocks [0, B) build request b's tables; block B + ((b * hkv + h) * nta + tile) packs one tile.
template <int32_t kNumKVHeads>
__global__ void __launch_bounds__(kPackThreads) kv_pack_kernel(const __grid_constant__ Params p) {
  __shared__ u32 vsw[128 * 17];  // staged V: 128 key rows of 16 words at a 17-word stride
  __shared__ int32_t part[kPackThreads];
  const int32_t tid = threadIdx.x;
  if ((int32_t)blockIdx.x < p.B) {
    const int32_t b = blockIdx.x;
    const Req r = req_of(p, b);
    int32_t* ct = p.ctab + (int64_t)b * (p.nqb_max + 1);
    // prefix over query blocks in work order (sequential per 256-wide chunk with a block scan)
    int32_t carry = 0;
    for (int32_t q0 = 0; q0 < r.nqb; q0 += kPackThreads) {
      const int32_t qi = q0 + tid;
      part[tid] = qi < r.nqb ? block_tiles(r, qb_of(qi, r.nqb)) : 0;
      __syncthreads();
      for (int32_t o = 1; o < (int32_t)kPackThreads; o <<= 1) {
        const int32_t v = tid >= o ? part[tid - o] : 0;
        __syncthreads();
        part[tid] += v;
        __syncthreads();
      }
      if (qi < r.nqb) ct[qi + 1] = carry + part[tid];
      carry += part[kPackThreads - 1];
      __syncthreads();
    }
    if (tid == 0) ct[0] = 0;
    __syncthreads();
    // Stream-K cost per unit: tiles + kSkBeta; CTA k starts at cost ceil(C k / G).
    const int32_t G = p.grid, nq = r.nqb;
    const int32_t wh = ct[nq];
    const int64_t C = 2LL * wh + (int64_t)kSkBeta * 2 * nq;
    int32_t* tb = p.sktab + (int64_t)b * table_stride(p);
    for (int32_t k = tid; k <= G; k += kPackThreads) {
      int32_t s = 0;
      if (k >= G) {
        s = 2 * wh;
      } else if (k > 0) {
        const int64_t T = (C * k + G - 1) / G;
        int32_t lo = 0, hi = 2 * nq - 1;
        while (lo < hi) {  // first unit whose last tile sits at or past cost T
          const int32_t mid = (lo + hi) >> 1;
          const int32_t mh = mid >= nq;
          const int32_t X1 = mh * wh + ct[mid - mh * nq + 1];
          if ((int64_t)X1 - 1 + (int64_t)kSkBeta * mid >= T) hi = mid;
          else lo = mid + 1;
        }
        const int32_t lh = lo >= nq;
        const int32_t X0 = lh * wh + ct[lo - lh * nq];
        s = (int32_t)min((int64_t)(2 * wh), max((int64_t)X0, T - (int64_t)kSkBeta * lo));
      }
      tb[k] = s;
    }
    // Per unit: the CTAs holding its first and last tile, and whether its first part shares its
    // CTA with the previous unit's tail (then that part is the CTA's last segment: slot kind 1).
    for (int32_t u = tid; u < 2 * nq; u += kPackThreads) {
      const int32_t hh = u >= nq, qq = u - hh * nq;
      const int32_t X0 = hh * wh + ct[qq], X1 = hh * wh + ct[qq + 1];
      const int32_t c0 = (int32_t)(((int64_t)X0 + (int64_t)kSkBeta * u) * G / C);
      const int32_t c1 = (int32_t)(((int64_t)X1 - 1 + (int64_t)kSkBeta * u) * G / C);
      const int32_t fl =
          (X0 > 0 && (int32_t)(((int64_t)X0 - 1 + (int64_t)kSkBeta * (u - 1)) * G / C) == c0) ? 1 : 0;
      tb[G + 1 + 3 * u] = c0;
      tb[G + 1 + 3 * u + 1] = c1;
      tb[G + 1 + 3 * u + 2] = fl;
    }
    return;
  }
  const int32_t bx = (int32_t)blockIdx.x - p.B;
  const int32_t tile = bx % p.nta, h = (bx / p.nta) % kNumKVHeads, b = bx / (kNumKVHeads * p.nta);
  const Req r = req_of(p, b);
  const int32_t k0 = tile * kTileKeys;
  if (k0 >= r.total) return;
  const int64_t tix = ((int64_t)b * kNumKVHeads + h) * p.nta + tile;
  u8* kd = p.kp + tix * kTileBytes;
  u8* vd = p.vp + tix * kTileBytes;
  const int32_t* pt = p.page_table + (int64_t)(p.b0 + b) * p.pt_stride;
  constexpr int32_t kRowBytes = kNumKVHeads * kHeadDim;
  // K: 128 keys x four 16-B chunks; V staged in smem. Batch page reads before cache reads.
  {
    int32_t pg[2];
    bool ok[2];
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t pos = k0 + ((tid + 256 * i) >> 2);
      ok[i] = pos < r.total;
      pg[i] = ok[i] ? __ldg(pt + pos / p.page_size) : 0;
    }
    uint4 kv[2], vv[2];
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t u = tid + 256 * i, kk = u >> 2, c = u & 3, pos = k0 + kk;
      kv[i] = vv[i] = make_uint4(0, 0, 0, 0);
      if (ok[i]) {
        const int64_t rowi = (int64_t)pg[i] * p.page_size + pos % p.page_size;
        kv[i] = __ldg(reinterpret_cast<const uint4*>(p.k_cache + rowi * kRowBytes + h * kHeadDim + c * 16));
        vv[i] = __ldg(reinterpret_cast<const uint4*>(p.v_cache + rowi * kRowBytes + h * kHeadDim + c * 16));
      }
    }
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t u = tid + 256 * i, kk = u >> 2, c = u & 3;
      *reinterpret_cast<uint4*>(kd + kk * 64 + ((c ^ ((kk >> 1) & 3)) << 4)) = kv[i];
      u32* vrow = vsw + kk * 17 + c * 4;
      vrow[0] = vv[i].x;
      vrow[1] = vv[i].y;
      vrow[2] = vv[i].z;
      vrow[3] = vv[i].w;
    }
  }
  __syncthreads();
  // V^T: 16-B unit un holds keys 16 un + pi(e), pi(e) = 2(e >> 2) + (e & 1) + 8((e >> 1) & 1),
  // matching FP8 P columns; unit address XORs (d & 7) for 128B swizzle.
  // Lanes read 16 words x two units without conflicts; PRMT transposes 4 x 4 bytes.
  if (tid < 128) {
    const int32_t w = tid & 15, un = tid >> 4;
    u32 x[16];
#pragma unroll
    for (int32_t e = 0; e < 16; ++e) x[e] = vsw[(16 * un + e) * 17 + w];
    // out row d = 4 w + j, word q: bytes j of keys 2q, 2q+1, 2q+8, 2q+9 (pi of e = 4 q + 0..3)
    u32 o[4][4];
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      const u32 t0 = prmt(x[2 * q], x[2 * q + 1], 0x5140), t1 = prmt(x[2 * q], x[2 * q + 1], 0x7362);
      const u32 t2 = prmt(x[2 * q + 8], x[2 * q + 9], 0x5140), t3 = prmt(x[2 * q + 8], x[2 * q + 9], 0x7362);
      o[0][q] = prmt(t0, t2, 0x5410);
      o[1][q] = prmt(t0, t2, 0x7632);
      o[2][q] = prmt(t1, t3, 0x5410);
      o[3][q] = prmt(t1, t3, 0x7632);
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t d = 4 * w + j;
      *reinterpret_cast<uint4*>(vd + d * 128 + ((un ^ (d & 7)) << 4)) = make_uint4(o[j][0], o[j][1], o[j][2], o[j][3]);
    }
  }
}

// ---- attn_fwd ----
struct Seg {
  int32_t b, h, qb, qi, t0, n, full;
};

// The CTA's work in request b: tiles [x, e) of the request's (head-major, block, tile) order.
SGL_DEVICE void seg_at(const Params& p, const Req& r, int32_t b, int32_t x, int32_t e, Seg& sg) {
  const int32_t* ct = p.ctab + (int64_t)b * (p.nqb_max + 1);
  const int32_t wh = ct[r.nqb];
  sg.b = b;
  sg.h = x >= wh;
  const int32_t xr = x - sg.h * wh;
  // binary search: last qi with ct[qi] <= xr
  int32_t lo = 0, hi = r.nqb;
  while (hi - lo > 1) {
    const int32_t mid = (lo + hi) >> 1;
    if (ct[mid] <= xr) lo = mid;
    else hi = mid;
  }
  sg.qb = qb_of(lo, r.nqb);
  sg.qi = lo;
  const int32_t u = xr - ct[lo], nt = ct[lo + 1] - ct[lo];
  sg.t0 = u;
  sg.n = min(e - x, nt - u);
  sg.full = (u == 0 && sg.n == nt);
}

// The CTA's segments, in order: each request's tiles split over the CTAs by its split table.
template <class F>
SGL_DEVICE void for_segments(const Params& p, int32_t cta, F&& f) {
  for (int32_t b = 0; b < p.B; ++b) {
    const Req r = req_of(p, b);
    const int32_t* tb = p.sktab + (int64_t)b * table_stride(p);
    const int32_t s = tb[cta], e = tb[cta + 1];
    for (int32_t x = s; x < e;) {
      Seg sg;
      seg_at(p, r, b, x, e, sg);
      x += sg.n;
      f(r, sg);
    }
  }
}

/// \brief The output of a finished query block part: O / l as FA3 forms and stores it, rows (tok_a, tok_b) of head hg.
template <int32_t kNumKVHeads>
SGL_DEVICE void store_output(const Params& p, const Req& r, const float (&o)[8][4], float la, float lb, int32_t h,
                             int32_t qb, int32_t c, int32_t lt) {
  const int32_t warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;
  const int32_t tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;
  const int32_t ia = qb * kBlockTokens + tok_a, ib = qb * kBlockTokens + tok_b;
  const bool va = ia < r.L, vb = ib < r.L;
  const int32_t hg = h * kGroup + g;
  constexpr int64_t kOutRow = (int64_t)kNumKVHeads * kGroup * kHeadDim;
  __nv_bfloat16* oua = p.out + (int64_t)(r.q0 + ia) * kOutRow + hg * kHeadDim;
  __nv_bfloat16* oub = p.out + (int64_t)(r.q0 + ib) * kOutRow + hg * kHeadDim;
  const float ra = fa3_inv_sum(la), rb = fa3_inv_sum(lb);
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    const int32_t d = j * 8 + 2 * tq;
    if (va)
      *reinterpret_cast<__nv_bfloat162*>(oua + d) = __floats2bfloat162_rn(fa3_scale(o[j][0], ra), fa3_scale(o[j][1], ra));
    if (vb)
      *reinterpret_cast<__nv_bfloat162*>(oub + d) = __floats2bfloat162_rn(fa3_scale(o[j][2], rb), fa3_scale(o[j][3], rb));
  }
}

template <int32_t kNumKVHeads, bool kUsePDL>
__global__ void __launch_bounds__(kFwdThreads, 1) attn_fwd_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) u8 smem_raw[];
  // layout: kStages x [K 8 KB | V^T 8 KB] at 1024-aligned offsets, then barriers
  u8* smem = smem_raw + ((1024u - (smem_addr(smem_raw) & 1023u)) & 1023u);
  const u32 sbase = smem_addr(smem);
  const u32 bars = sbase + kStages * kStageBytes;
  const int32_t tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
  if (tid == 0) {
    for (int32_t s = 0; s < kStages; ++s) {
      mbar_init(bars + 16 * s, 1);
      mbar_init(bars + 16 * s + 8, kConsumerWarpgroups);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  device::PDLWaitPrimary<kUsePDL>();  // the packed tiles and the query are complete
  device::PDLTriggerSecondary<kUsePDL>();
  const int32_t cta = blockIdx.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs) : "memory");
    if (tid != 0) return;
    int32_t it = 0;
    for_segments(p, cta, [&](const Req& r, const Seg& sg) {
      (void)r;
      for (int32_t j = 0; j < sg.n; ++j, ++it) {
        const int32_t st = it % kStages;
        mbar_wait(bars + 16 * st + 8, ((it / kStages) & 1) ^ 1);
        const u32 full = bars + 16 * st;
        mbar_arrive_tx(full, 2 * kTileBytes);
        const int64_t tix = ((int64_t)sg.b * kNumKVHeads + sg.h) * p.nta + sg.t0 + j;
        bulk_g2s(sbase + st * kStageBytes, p.kp + tix * kTileBytes, kTileBytes, full);
        bulk_g2s(sbase + st * kStageBytes + kTileBytes, p.vp + tix * kTileBytes, kTileBytes, full);
      }
    });
    return;
  }

  // consumers: warpgroup c = wg - 1 handles tokens qb*24 + c*8 + (0..7); thread rows g, g+8
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs) : "memory");
  const int32_t c = wg - 1, warp = lt >> 5, lane = lt & 31;
  const int32_t g = lane >> 2, tq = lane & 3;
  // stage 0 descriptors; a stage's are these plus its offset, in 16-byte descriptor units
  const u64 dk0 = desc_k(sbase), dv0 = desc_v(sbase + kTileBytes);
  const int32_t tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;  // tokens of rows g and g+8 (within the block)
  const float scale = p.scale_log2;
  constexpr int64_t kQRow = (int64_t)kNumKVHeads * kGroup * kHeadDim;
  int32_t it = 0;
  for_segments(p, cta, [&](const Req& r, const Seg& sg) {
    const int32_t b = sg.b;
    const int32_t ia = sg.qb * kBlockTokens + tok_a, ib = sg.qb * kBlockTokens + tok_b;  // token index in the request
    const bool va = ia < r.L, vb = ib < r.L;
    const int32_t pa = r.L0 + ia, pb = r.L0 + ib;  // query positions
    const int32_t hg = sg.h * kGroup + g;           // global q head
    // slot kind of this CTA's first part of a block from the split table
    const int32_t* kp_ = p.sktab + (int64_t)b * table_stride(p) + p.grid + 1 + 3 * (sg.h * r.nqb + sg.qi);
    const int32_t kpf_ = (cta == kp_[0] && kp_[2]) ? 1 : 0;
    // Q fragments: rows (tok_a, head), (tok_b, head); k = 32 ks + {4tq..4tq+3, 16+4tq..}
    u32 qa[2][4];
    {
      const u8* ra = p.q8 + (int64_t)(r.q0 + ia) * kQRow + hg * kHeadDim;
      const u8* rb = p.q8 + (int64_t)(r.q0 + ib) * kQRow + hg * kHeadDim;
#pragma unroll
      for (int32_t ks = 0; ks < 2; ++ks) {
        qa[ks][0] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 4 * tq) : 0u;
        qa[ks][1] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 4 * tq) : 0u;
        qa[ks][2] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 16 + 4 * tq) : 0u;
        qa[ks][3] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 16 + 4 * tq) : 0u;
      }
    }
    float o[8][4];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float la = 0.f, lb = 0.f;        // this thread's share of the two row sums, at the scale of O
    float ma = -1e30f, mb = -1e30f;  // P = 2^(S - m): m trails the running row max by 8
    float sca = 1.f, scb = 1.f;      // O rescale owed for the latest max change
    bool resc = false;
    const int32_t it0 = it, n = sg.n;
    it += n;
    const int32_t pmin = r.L0 + sg.qb * kBlockTokens;
    u32 pf[4][4];
    auto issue_qk = [&](float (&sacc)[16][4], int32_t jt) {
      const u32 itj = (u32)(it0 + jt), st = itj % kStages;
      mbar_wait(bars + 16 * st, (itj / kStages) & 1);
      const u64 dk = dk0 + (u64)(st * (kStageBytes >> 4));
      wg_fence();
      wgmma_qk(sacc, qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);
      wgmma_qk(sacc, qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + 2, 1);
      wg_commit();
    };
    auto issue_pv = [&](int32_t jt) {
      const u64 dv = dv0 + (u64)(((u32)(it0 + jt) % kStages) * (kStageBytes >> 4));
#pragma unroll
      for (int32_t kc = 0; kc < 4; ++kc) wgmma_pv(o, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc);
      wg_commit();
    };
    // S -> P = 2^(S scale - m) in place (masked to 0), with the running max update
    auto softmax = [&](float (&sacc)[16][4], int32_t jt) {
      const int32_t k0 = (sg.t0 + jt) * kTileKeys;
      const bool masked = k0 + kTileKeys - 1 > pmin;
      if (masked) {
#pragma unroll
        for (int32_t n8 = 0; n8 < 16; ++n8) {
          const int32_t kc = k0 + n8 * 8 + 2 * tq;
          if (kc > pa) sacc[n8][0] = -__int_as_float(0x7f800000);
          if (kc + 1 > pa) sacc[n8][1] = -__int_as_float(0x7f800000);
          if (kc > pb) sacc[n8][2] = -__int_as_float(0x7f800000);
          if (kc + 1 > pb) sacc[n8][3] = -__int_as_float(0x7f800000);
        }
      }
      // row maxima: 4 independent chains per row (a single chain was 32 dependent FMNMX)
      float ma4[4], mb4[4];
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        ma4[k] = fmaxf(sacc[k][0], sacc[k][1]);
        mb4[k] = fmaxf(sacc[k][2], sacc[k][3]);
      }
#pragma unroll
      for (int32_t n8 = 4; n8 < 16; ++n8) {
        ma4[n8 & 3] = fmaxf(ma4[n8 & 3], fmaxf(sacc[n8][0], sacc[n8][1]));
        mb4[n8 & 3] = fmaxf(mb4[n8 & 3], fmaxf(sacc[n8][2], sacc[n8][3]));
      }
      float ta = fmaxf(fmaxf(ma4[0], ma4[1]), fmaxf(ma4[2], ma4[3]));
      float tb = fmaxf(fmaxf(mb4[0], mb4[1]), fmaxf(mb4[2], mb4[3]));
      ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1));
      ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));
      tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1));
      tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));
      ta *= scale;  // to log2 units (scale > 0: the max commutes)
      tb *= scale;
      const bool na = ta > ma + 8.f, nb = tb > mb + 8.f;
      resc = __any_sync(0xffffffff, na || nb);
      if (resc) {
        const float ma2 = na ? ta - 8.f : ma, mb2 = nb ? tb - 8.f : mb;
        sca = ex2_mufu(ma - ma2);
        scb = ex2_mufu(mb - mb2);
        la *= sca;
        lb *= scb;
        ma = ma2;
        mb = mb2;
      }
#pragma unroll
      for (int32_t n8 = 0; n8 < 16; ++n8) {
        sacc[n8][0] = ex2_mufu(fmaf(sacc[n8][0], scale, -ma));
        sacc[n8][1] = ex2_mufu(fmaf(sacc[n8][1], scale, -ma));
        sacc[n8][2] = ex2_mufu(fmaf(sacc[n8][2], scale, -mb));
        sacc[n8][3] = ex2_mufu(fmaf(sacc[n8][3], scale, -mb));
        la += sacc[n8][0] + sacc[n8][1];  // the FP32 weights, before the E4M3 rounding
        lb += sacc[n8][2] + sacc[n8][3];
      }
    };
    // O was accumulated at the previous max: rescale once its PV has retired
    auto rescale_o = [&]() {
      if (resc) {
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          o[j][0] *= sca;
          o[j][1] *= sca;
          o[j][2] *= scb;
          o[j][3] *= scb;
        }
        resc = false;
      }
    };
    // FP8 A fragment of k32 chunk kc: tile positions 32 kc + {4tq..4tq+3} -> columns {2tq, 2tq+1, 8+2tq, 9+2tq}
    auto to_p = [&](float (&sacc)[16][4]) {
#pragma unroll
      for (int32_t kc = 0; kc < 4; ++kc) {
        pf[kc][0] = pack_e4m3x4(sacc[4 * kc][0], sacc[4 * kc][1], sacc[4 * kc + 1][0], sacc[4 * kc + 1][1]);
        pf[kc][1] = pack_e4m3x4(sacc[4 * kc][2], sacc[4 * kc][3], sacc[4 * kc + 1][2], sacc[4 * kc + 1][3]);
        pf[kc][2] = pack_e4m3x4(sacc[4 * kc + 2][0], sacc[4 * kc + 2][1], sacc[4 * kc + 3][0], sacc[4 * kc + 3][1]);
        pf[kc][3] = pack_e4m3x4(sacc[4 * kc + 2][2], sacc[4 * kc + 2][3], sacc[4 * kc + 3][2], sacc[4 * kc + 3][3]);
      }
    };
    auto pin_p = [&]() {
#pragma unroll
      for (int32_t i = 0; i < 4; ++i)
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) asm volatile("" : "+r"(pf[i][k])::"memory");
    };
    float sacc[16][4];
    // tile 0
    issue_qk(sacc, 0);
    wg_wait<0>();
    pin(sacc);
    softmax(sacc, 0);
    rescale_o();
    to_p(sacc);
    // tile j: QK(j) | PV(j-1) on P(j-1) | softmax(j) under PV(j-1) | P(j)
    for (int32_t j = 1; j < n; ++j) {
      issue_qk(sacc, j);
      wg_fence();
      issue_pv(j - 1);
      wg_wait<1>();
      pin(sacc);
      softmax(sacc, j);
      wg_wait<0>();
      pin(o);
      pin_p();
      mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % kStages) + 8, lt == 0);
      rescale_o();
      to_p(sacc);
    }
    wg_fence();
    issue_pv(n - 1);
    wg_wait<0>();
    pin(o);
    pin_p();
    mbar_arrive_if(bars + 16 * ((u32)(it0 + n - 1) % kStages) + 8, lt == 0);
    // row sums: the four threads of a quad hold a row's keys
    la += __shfl_xor_sync(0xffffffff, la, 2);
    la += __shfl_xor_sync(0xffffffff, la, 1);
    lb += __shfl_xor_sync(0xffffffff, lb, 2);
    lb += __shfl_xor_sync(0xffffffff, lb, 1);
    if (sg.full) {
      store_output<kNumKVHeads>(p, r, o, la, lb, sg.h, sg.qb, c, lt);
    } else {
      // Per-CTA partial slot at its own scale, with (l, m); the next grid combines split blocks.
      float* sl = p.pslot + ((((int64_t)b * p.grid + cta) * 2 + kpf_) * kConsumerWarpgroups + c) * kSlotFloats;
#pragma unroll
      for (int32_t j = 0; j < 8; ++j)
        __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0], o[j][1], o[j][2], o[j][3]));
      __stcg(reinterpret_cast<float4*>(sl + 8 * 128 * 4) + lt, make_float4(la, lb, ma, mb));
    }
  });
}

// ---- attn_comb ----
// 128 threads per (request, KV head, query block, consumer warpgroup).
// FA3 split-combine rescales partials to their largest row maximum before summing.
template <int32_t kNumKVHeads, bool kUsePDL>
__global__ void __launch_bounds__(kCombThreads) attn_comb_kernel(const __grid_constant__ Params p) {
  device::PDLTriggerSecondary<kUsePDL>();
  const int32_t c = blockIdx.x % kConsumerWarpgroups, rr = blockIdx.x / kConsumerWarpgroups;
  const int32_t qi = rr % p.nqb_max, h = (rr / p.nqb_max) % kNumKVHeads, b = rr / (kNumKVHeads * p.nqb_max);
  if (b >= p.B) return;
  const Req r = req_of(p, b);
  if (qi >= r.nqb) return;
  const int32_t* tb = p.sktab + (int64_t)b * table_stride(p);
  const int32_t* tu = tb + p.grid + 1 + 3 * (h * r.nqb + qi);
  const int32_t c0 = tu[0], c1 = tu[1], first_flag = tu[2];
  if (c0 == c1) return;  // whole in one CTA: attn_fwd finished it
  device::PDLWaitPrimary<kUsePDL>();  // attn_fwd's slots
  const int32_t lt = threadIdx.x;
  float o[8][4], la = 0.f, lb = 0.f;
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const auto slot = [&](int32_t k) {
    const int32_t kind = (k == c0 && first_flag) ? 1 : 0;
    return p.pslot + ((((int64_t)b * p.grid + k) * 2 + kind) * kConsumerWarpgroups + c) * kSlotFloats;
  };
  float ma = -1e30f, mb = -1e30f;   // the largest m over the parts; a part that saw no key kept -1e30
  for (int32_t k = c0; k <= c1; ++k) {
    // A request with fewer cost units than CTAs leaves CTAs between c0 and c1
    // with no tile at all (equal start entries); they wrote no slot.
    if (tb[k] == tb[k + 1]) continue;
    const float4 lm = __ldcg(reinterpret_cast<const float4*>(slot(k) + 8 * 128 * 4) + lt);
    ma = fmaxf(ma, lm.z);
    mb = fmaxf(mb, lm.w);
  }
  for (int32_t k = c0; k <= c1; ++k) {
    if (tb[k] == tb[k + 1]) continue;
    const float* sk = slot(k);
    const float4 lm = __ldcg(reinterpret_cast<const float4*>(sk + 8 * 128 * 4) + lt);
    const float wa = ex2_mufu(lm.z - ma), wb = ex2_mufu(lm.w - mb);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);
      o[j][0] += v.x * wa;
      o[j][1] += v.y * wa;
      o[j][2] += v.z * wb;
      o[j][3] += v.w * wb;
    }
    la += lm.x * wa;
    lb += lm.y * wb;
  }
  store_output<kNumKVHeads>(p, r, o, la, lb, h, qb_of(qi, r.nqb), c, lt);
}

}  // namespace q8kv8_prefill

/// \brief Host side: tensor checks and the three launches.
struct MhaQ8Kv8PrefillSm90 {
  using Params = q8kv8_prefill::Params;

  static int64_t num_ctas(int64_t device_id) {
    return host::runtime::get_sm_count(static_cast<int>(device_id));
  }
  /// \brief Query blocks per request of `max_q_len` tokens.
  static int64_t query_blocks(int64_t max_q_len) {
    return host::div_ceil(max_q_len, static_cast<int64_t>(q8kv8_prefill::kBlockTokens));
  }
  /// \brief Keys of one packed tile.
  static int64_t tile_keys() {
    return q8kv8_prefill::kTileKeys;
  }
  /// \brief 128-key tiles that cover `max_kv_len` keys.
  static int64_t kv_tiles(int64_t max_kv_len) {
    return host::div_ceil(max_kv_len, static_cast<int64_t>(q8kv8_prefill::kTileKeys));
  }
  /// \brief int32 entries of the tables of `num_reqs` requests (ctab, then sktab).
  static int64_t table_ints(int64_t num_reqs, int64_t nqb_max, int64_t num_ctas) {
    return num_reqs * ((nqb_max + 1) + (num_ctas + 1 + 6 * nqb_max));
  }
  /// \brief Bytes of the packed K and V tiles of `num_reqs` requests (K tiles, then V^T tiles).
  static int64_t tile_bytes(int64_t num_reqs, int64_t num_kv_heads, int64_t nta) {
    return 2 * num_reqs * num_kv_heads * nta * q8kv8_prefill::kTileBytes;
  }
  /// \brief Floats of the stream-K partial slots of `num_reqs` requests.
  static int64_t slot_floats(int64_t num_reqs, int64_t num_ctas) {
    return num_reqs * num_ctas * 2 * q8kv8_prefill::kConsumerWarpgroups * q8kv8_prefill::kSlotFloats;
  }

  /// \brief Attention of the queries of requests [b0, b0 + num_reqs) over their caches.
  template <int32_t kNumKVHeads, bool kUsePDL>
  static void run(tvm::ffi::TensorView q8,
                  tvm::ffi::TensorView k_cache,
                  tvm::ffi::TensorView v_cache,
                  tvm::ffi::TensorView page_table,
                  tvm::ffi::TensorView cache_seqlens,
                  tvm::ffi::TensorView cu_seqlens_q,
                  tvm::ffi::TensorView tables,
                  tvm::ffi::TensorView tiles,
                  tvm::ffi::TensorView slots,
                  tvm::ffi::TensorView out,
                  int64_t b0,
                  int64_t num_reqs,
                  int64_t nqb_max,
                  int64_t nta,
                  int64_t page_size,
                  double scale_log2) {
    using namespace host;
    using namespace q8kv8_prefill;
    static_assert(kNumKVHeads == 2, "the stream-K split and its tables are laid out for 2 KV heads");
    constexpr int64_t kQRow = static_cast<int64_t>(kNumKVHeads) * kGroup * kHeadDim;
    constexpr int64_t kKVRow = static_cast<int64_t>(kNumKVHeads) * kHeadDim;

    auto T = SymbolicSize{"num_tokens"};
    auto R = SymbolicSize{"cache_rows"};
    auto Bt = SymbolicSize{"num_reqs_total"};
    auto Bt1 = SymbolicSize{"num_reqs_total_plus_1"};
    auto W = SymbolicSize{"page_table_width"};
    auto S = SymbolicSize{"page_table_stride"};
    auto NT = SymbolicSize{"table_ints"};
    auto NB = SymbolicSize{"tile_bytes"};
    auto NS = SymbolicSize{"slot_floats"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kQRow}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(q8);
    TensorMatcher({T, kQRow}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(4).verify(out);
    TensorMatcher({R, kKVRow})
        .with_dtype<uint8_t>()
        .with_device<kDLCUDA>(device)
        .ensure_alignment(16)
        .verify(k_cache)
        .verify(v_cache);
    TensorMatcher({Bt, W}).with_strides({S, 1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(page_table);
    TensorMatcher({Bt}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(cache_seqlens);
    TensorMatcher({Bt1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(cu_seqlens_q);
    TensorMatcher({NT}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(tables);
    TensorMatcher({NB}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(tiles);
    TensorMatcher({NS}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(slots);
    const DLDevice dev = device.unwrap();
    const int64_t num_reqs_total = Bt.unwrap();
    CHECK_HOST(Bt1.unwrap() == num_reqs_total + 1) << "cu_seqlens_q must have one entry more than cache_seqlens";
    CHECK_HOST(num_reqs >= 1 && b0 >= 0 && b0 + num_reqs <= num_reqs_total)
        << "requests [" << b0 << ", " << b0 + num_reqs << ") outside the batch of " << num_reqs_total;
    CHECK_HOST(page_size >= 1 && nta >= 1 && nqb_max >= 1) << "page_size, nta and nqb_max must be positive";
    CHECK_HOST((nta - 1) * kTileKeys < W.unwrap() * page_size) << "the page table is narrower than nta tiles";
    CHECK_HOST(nta * kTileKeys <= (int64_t)1 << 30 && nqb_max * kBlockTokens <= (int64_t)1 << 30) << "lengths";
    const int64_t G = num_ctas(dev.device_id);
    CHECK_HOST(NT.unwrap() >= table_ints(num_reqs, nqb_max, G)) << "tables scratch too small";
    CHECK_HOST(NB.unwrap() >= tile_bytes(num_reqs, kNumKVHeads, nta)) << "tiles scratch too small";
    CHECK_HOST(NS.unwrap() >= slot_floats(num_reqs, G)) << "slots scratch too small";
    CHECK_HOST(G >= 1 && G <= 65535 && num_reqs * kNumKVHeads * nta + num_reqs <= (int64_t)1 << 31) << "grid";

    Params p;
    p.q8 = static_cast<const u8*>(q8.data_ptr());
    p.k_cache = static_cast<const u8*>(k_cache.data_ptr());
    p.v_cache = static_cast<const u8*>(v_cache.data_ptr());
    p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
    p.cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr());
    p.cu_seqlens_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr());
    p.ctab = static_cast<int32_t*>(tables.data_ptr());
    p.sktab = p.ctab + num_reqs * (nqb_max + 1);
    p.kp = static_cast<u8*>(tiles.data_ptr());
    p.vp = p.kp + num_reqs * kNumKVHeads * nta * kTileBytes;
    p.pslot = static_cast<float*>(slots.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.pt_stride = S.unwrap();
    p.b0 = static_cast<int32_t>(b0);
    p.B = static_cast<int32_t>(num_reqs);
    p.nqb_max = static_cast<int32_t>(nqb_max);
    p.nta = static_cast<int32_t>(nta);
    p.page_size = static_cast<int32_t>(page_size);
    p.grid = static_cast<int32_t>(G);
    p.scale_log2 = static_cast<float>(scale_log2);

    constexpr auto fwd_kernel = attn_fwd_kernel<kNumKVHeads, kUsePDL>;
    static const bool attr_set = [] {
      CHECK_CUDA(cudaFuncSetAttribute(fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kFwdSmemBytes))
          << "attn_fwd dynamic shared memory";
      return true;
    }();
    (void)attr_set;
    const uint32_t pack_grid = static_cast<uint32_t>(num_reqs + num_reqs * kNumKVHeads * nta);
    LaunchKernel(pack_grid, kPackThreads, dev)(kv_pack_kernel<kNumKVHeads>, p);
    LaunchKernel(static_cast<uint32_t>(G), kFwdThreads, dev, kFwdSmemBytes).enable_pdl(kUsePDL)(fwd_kernel, p);
    const uint32_t comb_grid = static_cast<uint32_t>(num_reqs * kNumKVHeads * nqb_max * kConsumerWarpgroups);
    LaunchKernel(comb_grid, kCombThreads, dev).enable_pdl(kUsePDL)(attn_comb_kernel<kNumKVHeads, kUsePDL>, p);
  }
};

}  // namespace sglang
