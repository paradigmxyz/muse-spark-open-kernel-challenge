#pragma once

// Causal prefill (extend) attention over a page-size-1 FP8 E4M3 KV cache (sm_90a), 8 query heads of dim 64 per KV
// head. gather copies each request's visible keys into 128-key tiles; main (one CTA an SM, 8-slot ring) runs 8 tokens
// x 8 heads per consumer warpgroup (a 64-row M tile) on FP8 wgmma, FP32 accumulators, FA3's FP8 softmax: exact
// running max, FP32 P and row sums of the unrounded P, P rounded to E4M3 for PV, O rescaled in FP32; tiles last to
// first, as FA3. Splits write normalized FP32 O and (max, sum); combine merges them in FP32 into BF16.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "hopper_fp8_attention.cuh"

namespace sglang {

namespace device::fp8_prefill_attention {

using namespace device::hopper_fp8_attention;

constexpr int kHeadDim = 64;
constexpr int kGroup = 8;                       // query heads per KV head
constexpr int kTileKeys = 128;                  // keys per tile
constexpr int kTileBytes = 16384;               // K (8 KB) then V^T (8 KB)
constexpr int kStages = 8;                      // tile ring depth
constexpr int kTokensPerConsumer = 8;           // x kGroup heads = 64 wgmma rows
constexpr int kQBytes = 64 * kHeadDim;          // one consumer's queries, E4M3
constexpr int kBarOffset = kStages * kTileBytes;
constexpr int kQOffset = kBarOffset + 2 * kStages * 8 + 128;

/// Three consumers + a producer warpgroup, or four consumers (512 threads: 128 registers a thread).
template <int kConsumers>
struct MainShape {
  static constexpr bool kProducer = kConsumers == 3;
  static constexpr int kBlockTokens = kConsumers * kTokensPerConsumer;
  static constexpr int kThreads = 128 * (kConsumers + (kProducer ? 1 : 0));
  static constexpr int kSmemBytes = kQOffset + kConsumers * kQBytes;
};
// P is 2^kPOffset * exp2(s - max) before E4M3 rounding (FA3's FP8 Max_offset); the sums carry it too, so it cancels.
constexpr float kPOffset = 8.f;
constexpr int kGatherThreads = 256;

struct GatherParams {
  const uint8_t* k_cache;     // [slots, num_kv_heads, kHeadDim] E4M3, slot stride kv_stride bytes
  const uint8_t* v_cache;
  const int32_t* page_table;  // [num_requests, page_table_stride]: the slot of each position
  const int32_t* seq_lens;    // [num_requests]: keys per request, the new tokens included
  const int32_t* cu_q;        // [num_requests + 1]: query token offsets
  uint8_t* tiles;             // [num_requests, num_kv_heads, cap, kTileBytes]
  int64_t kv_stride;
  int64_t page_table_stride;
  int32_t num_kv_heads;
  int32_t cap;                // tiles per (request, KV head)
  int32_t window_left;        // keys a query sees before its own position; -1: unbounded
};

struct MainParams {
  const uint8_t* q;           // [num_tokens, num_q_heads, kHeadDim] E4M3, token stride q_stride bytes
  const uint8_t* tiles;
  const int32_t* seq_lens;
  const int32_t* cu_q;
  bf16_t* out;                // [num_tokens, num_q_heads, kHeadDim]
  float* part_o;              // [num_splits, num_tokens * num_q_heads, kHeadDim]
  float2* part_ml;            // [num_splits, num_tokens * num_q_heads]: max * scale_log2, sum
  int64_t q_stride;
  int64_t out_stride;         // elements between two output tokens
  int32_t num_kv_heads;
  int32_t num_tokens;
  int32_t cap;
  int32_t window_left;
  float scale_log2;           // softmax scale * log2(e)
};

struct CombineParams {
  const float* part_o;
  const float2* part_ml;
  bf16_t* out;
  int64_t out_stride;
  int32_t num_q_heads;
  int32_t num_rows;           // num_tokens * num_q_heads
  int32_t num_splits;
};

/// First visible key of request b: the earliest query's window start, or 0.
SGL_DEVICE int first_key(int len, int qlen, int window_left) {
  return window_left >= 0 ? max(0, len - qlen - window_left) : 0;
}

SGL_DEVICE void bar_init(uint32_t bar, uint32_t count) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
#endif
}
SGL_DEVICE void bar_arrive(uint32_t bar) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
#endif
}
SGL_DEVICE void bar_wait(uint32_t bar, uint32_t phase) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra WAIT_%=;\n}\n" ::"r"(
          bar),
      "r"(phase),
      "r"(0x989680)
      : "memory");
#endif
}
SGL_DEVICE void tile_copy(uint32_t dst, const void* src, uint32_t bar) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(kTileBytes) : "memory");
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src),
      "r"(kTileBytes),
      "r"(bar)
      : "memory");
#endif
}

/// S (64 x 128 FP32) = (accumulate ? S : 0) + Q (descriptor) x K (descriptor), 32 dims.
template <int ACC>
SGL_DEVICE void wgmma_qk(float (&d)[64], uint64_t a, uint64_t b) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,"
      "%56,%57,%58,%59,%60,%61,%62,%63},"
      " %64, %65, p, 1, 1;\n}\n"
      : SGL_FP8_ATTENTION_ACC32(d, 0), SGL_FP8_ATTENTION_ACC32(d, 32)
      : "l"(a), "l"(b), "n"(ACC));
#endif
}

/// O (64 x 64 FP32) += P (registers, E4M3, 32 keys) x V^T (descriptor).
SGL_DEVICE void wgmma_pv(float (&d)[32], const uint32_t* a, uint64_t b) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : SGL_FP8_ATTENTION_ACC32(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
}

// ---- gather: tile blockIdx.x of (request, KV head) blockIdx.y. K at chunk * 2048 + key * 16 (16-dim chunks,
// K-major, no swizzle); V^T at 8192 + (dim / 8) * 1024 + kc * 128 + (dim % 8) * 16 (kc: 16 keys), byte y of word
// q of a 16-key run holding key 8 (y / 2) + 2 q + y % 2 (the P fragments' key order). Zeros past the length,
// so a masked P of 0 never meets a NaN.
__global__ void __launch_bounds__(kGatherThreads) prefill_gather_kernel(const GatherParams p) {
  __shared__ __align__(16) uint8_t sv[kTileKeys * 68];
  const int tid = threadIdx.x, blk = blockIdx.x;
  const int b = blockIdx.y / p.num_kv_heads, kvh = blockIdx.y % p.num_kv_heads;
  const int qlen = p.cu_q[b + 1] - p.cu_q[b];
  if (qlen <= 0) return;
  const int len = p.seq_lens[b];
  const int first = first_key(len, qlen, p.window_left);
  const int pos0 = first + blk * kTileKeys;
  if (pos0 >= len) return;
  uint8_t* tile = p.tiles + (static_cast<int64_t>(blockIdx.y) * p.cap + blk) * kTileBytes;
  const int32_t* pt = p.page_table + static_cast<int64_t>(b) * p.page_table_stride;
  int64_t slot[2];
  bool ok[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int key = (i * kGatherThreads + tid) >> 2, pos = pos0 + key;
    ok[i] = pos < len;
    slot[i] = ok[i] ? static_cast<int64_t>(__ldg(pt + pos)) : 0;
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = i * kGatherThreads + tid, key = c >> 2, chunk = c & 3;
    const int64_t off = slot[i] * p.kv_stride + kvh * kHeadDim + chunk * 16;
    const uint4 kw = ok[i] ? __ldg(reinterpret_cast<const uint4*>(p.k_cache + off)) : make_uint4(0, 0, 0, 0);
    const uint4 vw = ok[i] ? __ldg(reinterpret_cast<const uint4*>(p.v_cache + off)) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(tile + chunk * 2048 + key * 16) = kw;
    uint32_t* sp = reinterpret_cast<uint32_t*>(sv + key * 68 + chunk * 16);
    sp[0] = vw.x;
    sp[1] = vw.y;
    sp[2] = vw.z;
    sp[3] = vw.w;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = i * kGatherThreads + tid, kc = c >> 6, dim = c & 63;
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t r = 0;
#pragma unroll
      for (int y = 0; y < 4; ++y) {
        const int key = kc * 16 + ((y >> 1) << 3) + (q << 1) + (y & 1);
        r |= static_cast<uint32_t>(sv[key * 68 + dim]) << (8 * y);
      }
      w[q] = r;
    }
    *reinterpret_cast<uint4*>(tile + 8192 + (dim >> 3) * 1024 + kc * 128 + (dim & 7) * 16) =
        make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// ---- main: CTA (query block, request x KV head, split). Warpgroup cw, warp w, lane (g = lane / 4, c = lane % 4)
// holds rows 16 w + g (+8): token 8 cw + 2 w + rr of the block, head g of the group. Score / O element
// 4 j + 2 rr + e is key / dim 8 j + 2 c + e.
template <int kConsumers>
__global__ void __launch_bounds__(MainShape<kConsumers>::kThreads, 1)
    prefill_attention_kernel(const __grid_constant__ MainParams p) {
#if SGL_FP8_ATTENTION_SM90
  constexpr bool kProducer = MainShape<kConsumers>::kProducer;
  constexpr int kBlockTokens = MainShape<kConsumers>::kBlockTokens;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t full = sb + kBarOffset, avail = full + kStages * 8;
  const int tid = threadIdx.x;
  const int b = blockIdx.y / p.num_kv_heads, kvh = blockIdx.y % p.num_kv_heads;
  const int q0 = p.cu_q[b], qlen = p.cu_q[b + 1] - q0;
  const int qs = (gridDim.x - 1 - blockIdx.x) * kBlockTokens;  // the longest blocks first
  if (qs >= qlen) return;
  const int len = p.seq_lens[b];
  const int first = first_key(len, qlen, p.window_left);
  const int qpos0 = len - qlen - first;  // the block's token 0 in tile-relative key positions, before qs
  // Tiles [klo, khi) hold every key some token of this block sees; this split takes [kb0, kb1).
  const int khi = (qpos0 + min(qs + kBlockTokens, qlen) + kTileKeys - 1) / kTileKeys;
  const int klo = p.window_left >= 0 ? max(0, qpos0 + qs - p.window_left) / kTileKeys : 0;
  const int64_t span = khi - klo;
  const int kb0 = klo + static_cast<int>(span * blockIdx.z / gridDim.z);
  const int kb1 = klo + static_cast<int>(span * (blockIdx.z + 1) / gridDim.z);
  const int nt = kb1 - kb0;

  // Tile kt of this split is key block kb1 - 1 - kt; without a producer, avail holds a counter, not an mbarrier.
  const uint8_t* src = p.tiles + static_cast<int64_t>(blockIdx.y) * p.cap * kTileBytes;
  auto copy_tile = [&](int kt) {
    const int slot = kt & (kStages - 1);
    tile_copy(sb + slot * kTileBytes, src + static_cast<int64_t>(kb1 - 1 - kt) * kTileBytes, full + slot * 8);
  };
  if (tid < kStages) {
    bar_init(full + tid * 8, 1);
    if constexpr (kProducer)
      bar_init(avail + tid * 8, 128 * kConsumers);
    else
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(avail + tid * 8), "r"(0u) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if constexpr (kProducer) {
    if (tid < 128) {  // producer: tiles kb1 - 1 down to kb0
      asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
      if (tid == 0) {
        for (int kt = 0; kt < nt; ++kt) {
          const int slot = kt & (kStages - 1), round = kt / kStages;
          if (round > 0) bar_wait(avail + slot * 8, (round - 1) & 1);
          tile_copy(sb + slot * kTileBytes, src + static_cast<int64_t>(kb1 - 1 - kt) * kTileBytes, full + slot * 8);
        }
      }
      return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  } else if (tid == 0) {
    for (int kt = 0; kt < min(nt, kStages); ++kt) copy_tile(kt);
  }

  const int cw = __shfl_sync(0xffffffffu, (tid >> 7) - (kProducer ? 1 : 0), 0),
            warp = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
  const int lane = tid & 31, c = lane & 3, g = lane >> 2;
  const int tok0 = qs + kTokensPerConsumer * cw + 2 * warp;  // this warp's first token in the request
  const float sl2 = p.scale_log2;

  // Queries, K-major without swizzle: 4 chunks of 16 dims (1 KB), row r = 16 w + 8 rr + g at r * 16; tokens past
  // the request read as zeros.
  const uint32_t qsm = sb + kQOffset + cw * kQBytes;
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int tok = tok0 + rr;
      uint32_t v = 0u;
      if (tok < qlen)
        v = __ldg(reinterpret_cast<const uint32_t*>(p.q + static_cast<int64_t>(q0 + tok) * p.q_stride +
                                                    (kvh * kGroup + g) * kHeadDim + k * 16 + 4 * c));
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(qsm + k * 1024 + (warp * 2 + rr) * 128 + g * 16 + 4 * c), "r"(v)
                   : "memory");
    }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" ::"r"(8 + cw) : "memory");

  // Mask bounds of the warpgroup: its first token's position and its last token's window start.
  const int wg_pos = qpos0 + qs + kTokensPerConsumer * cw;
  float row_max[2] = {-INFINITY, -INFINITY}, row_sum[2] = {0.f, 0.f}, alpha[2];
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  bool resc = false;
  uint32_t pk[16];
  // Q: leading byte offset 1 KB (between 16-dim chunks), stride 128 B (8-row groups). K: 2 KB / 128 B.
  // V^T: 128 B (16-key runs) / 1 KB (8-dim groups).
  const uint32_t qd = ((qsm >> 4) & 0x3fff) | (64u << 16), kd = ((sb >> 4) & 0x3fff) | (128u << 16);
  const uint32_t vd = (((sb + 8192) >> 4) & 0x3fff) | (8u << 16);
  const uint64_t sbo128 = 8ull << 32, sbo1k = 64ull << 32;
  auto slot16 = [](int kt) { return (static_cast<uint32_t>(kt) & (kStages - 1)) << 10; };
  auto issue_qk = [&](float (&s)[64], int kt) {
    const uint32_t d = kd + slot16(kt);
    wgmma_fence();
    wgmma_qk<0>(s, qd | sbo128, d | sbo128);
    wgmma_qk<1>(s, (qd + 128) | sbo128, (d + 256) | sbo128);
    wgmma_commit();
  };
  auto issue_pv = [&](int kt) {
    const uint32_t d = vd + slot16(kt);
    wgmma_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) wgmma_pv(acc, pk + 4 * k, (d + k * 16) | sbo1k);
    wgmma_commit();
  };
  auto wait_full = [&](int kt) { bar_wait(full + (kt & (kStages - 1)) * 8, (kt / kStages) & 1); };
  // FA3's online softmax on tile kt: row max, rescale of the previous O and sum, P in place of S, row sum of the
  // unrounded P.
  auto softmax = [&](float (&s)[64], int kt) {
    const int j0 = (kb1 - 1 - kt) * kTileKeys;
    if (j0 + kTileKeys - 1 > wg_pos ||
        (p.window_left >= 0 && j0 < wg_pos + kTokensPerConsumer - 1 - p.window_left)) {
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int last = qpos0 + tok0 + rr, lo = p.window_left >= 0 ? last - p.window_left : INT_MIN;
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = j0 + 8 * j + 2 * c + e;
            if (pos > last || pos < lo) s[4 * j + 2 * rr + e] = -INFINITY;
          }
      }
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      float m8[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        m8[i] = fmaxf(fmaxf(s[8 * i + 2 * rr], s[8 * i + 2 * rr + 1]), fmaxf(s[8 * i + 4 + 2 * rr], s[8 * i + 5 + 2 * rr]));
#pragma unroll
      for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
        for (int i = 0; i < w; ++i) m8[i] = fmaxf(m8[i], m8[i + w]);
      float mx = fmaxf(m8[0], row_max[rr]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float cur = mx == -INFINITY ? 0.f : mx;
      alpha[rr] = ex2((row_max[rr] - cur) * sl2);
      row_max[rr] = mx;
      const float ms = mx == -INFINITY ? 0.f : fmaf(mx, sl2, -kPOffset);
      float ts = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(fmaf(s[4 * j + 2 * rr + e], sl2, -ms));
          s[4 * j + 2 * rr + e] = pv;
          ts += pv;
        }
      row_sum[rr] = fmaf(row_sum[rr], alpha[rr], ts);
    }
    resc = __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f);
  };
  // P to E4M3 A fragments: word 2 q + rr holds keys 16 q + {2 c, 2 c + 1, 2 c + 8, 2 c + 9} of row rr.
  auto pack = [&](const float (&s)[64]) {
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int a = 8 * q + 2 * rr;
        pk[2 * q + rr] = e4m3x4(s[a], s[a + 1], s[a + 4], s[a + 5]);
      }
  };
  // O at the new max, once the previous tile's PV is in.
  auto rescale = [&]() {
    reg_fence(acc);
    if (resc) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[4 * j] *= alpha[0];
        acc[4 * j + 1] *= alpha[0];
        acc[4 * j + 2] *= alpha[1];
        acc[4 * j + 3] *= alpha[1];
      }
    }
  };

  // A slot is free once every consumer's PV(kt) is in; without a producer, the last warp to release it copies tile
  // kt + kStages there.
  auto release = [&](int kt) {
    if constexpr (kProducer) {
      bar_arrive(avail + (kt & (kStages - 1)) * 8);
    } else if (lane == 0) {
      constexpr uint32_t kLast = 4 * kConsumers - 1;
      uint32_t old;
      asm volatile("atom.shared.inc.u32 %0, [%1], %2;"
                   : "=r"(old)
                   : "r"(avail + (kt & (kStages - 1)) * 8), "r"(kLast)
                   : "memory");
      if (old == kLast && kt + kStages < nt) copy_tile(kt + kStages);
    }
  };

  if constexpr (!kProducer) {
    // One wgmma group in flight a warpgroup (128 registers hold no more): PV(kt - 1), then QK(kt).
    for (int kt = 0; kt < nt; ++kt) {
      if (kt > 0) {
        issue_pv(kt - 1);
        wgmma_wait<0>();
        release(kt - 1);
      }
      float s[64];
      wait_full(kt);
      issue_qk(s, kt);
      wgmma_wait<0>();
      reg_fence(s);
      softmax(s, kt);
      rescale();
      pack(s);
    }
    if (nt > 0) {
      issue_pv(nt - 1);
      wgmma_wait<0>();
      reg_fence(acc);
    }
  } else if (nt > 0) {
    {
      float s[64];
      wait_full(0);
      issue_qk(s, 0);
      wgmma_wait<0>();
      reg_fence(s);
      softmax(s, 0);
      pack(s);
    }
    if (nt <= 0) __builtin_unreachable();  // a stated trip count keeps ptxas from serializing the wgmma
    for (int kt = 1; kt < nt; ++kt) {
      float s[64];  // (local: a score register live across the back edge makes ptxas serialize)
      wait_full(kt);
      issue_qk(s, kt);
      issue_pv(kt - 1);
      wgmma_wait<1>();
      reg_fence(s);
      softmax(s, kt);
      wgmma_wait<0>();
      release(kt - 1);
      rescale();
      pack(s);
    }
    issue_pv(nt - 1);
    wgmma_wait<0>();
    reg_fence(acc);
  }

  // Row sums over the 4 lanes of a row, then the normalized O.
  const int hq = p.num_kv_heads * kGroup;
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    float l = row_sum[rr];
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const int tok = tok0 + rr;
    if (tok >= qlen) continue;
    const float inv = (l == 0.f || l != l) ? 0.f : 1.f / l;
    const int64_t row = static_cast<int64_t>(q0 + tok) * hq + kvh * kGroup + g;
    if (gridDim.z == 1) {
      bf16_t* dst = p.out + static_cast<int64_t>(q0 + tok) * p.out_stride + (kvh * kGroup + g) * kHeadDim + 2 * c;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<uint32_t*>(dst + 8 * j) = pack_bf16x2(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
    } else {
      const int64_t r = static_cast<int64_t>(blockIdx.z) * p.num_tokens * hq + row;
      float* dst = p.part_o + r * kHeadDim + 2 * c;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
      if (c == 0) p.part_ml[r] = make_float2(row_max[rr] == -INFINITY ? -INFINITY : row_max[rr] * sl2, l);
    }
  }
#endif
}

// ---- combine: 8 dims a thread; each split's normalized O weighted by its sum at the common max.
__global__ void __launch_bounds__(256) prefill_combine_kernel(const CombineParams p) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= p.num_rows * 8) return;
  const int row = i >> 3, part = i & 7;
  const int64_t stride = p.num_rows;
  float mx = -INFINITY;
  for (int s = 0; s < p.num_splits; ++s) mx = fmaxf(mx, p.part_ml[s * stride + row].x);
  float a[8], lt = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = 0.f;
  if (mx != -INFINITY) {
    for (int s = 0; s < p.num_splits; ++s) {
      const float2 ml = p.part_ml[s * stride + row];
      if (ml.y > 0.f) {
        const float w = ml.y * ex2(ml.x - mx);
        lt += w;
        const float4* src = reinterpret_cast<const float4*>(p.part_o + (s * stride + row) * kHeadDim + part * 8);
        const float4 x = src[0], y = src[1];
        a[0] = fmaf(x.x, w, a[0]);
        a[1] = fmaf(x.y, w, a[1]);
        a[2] = fmaf(x.z, w, a[2]);
        a[3] = fmaf(x.w, w, a[3]);
        a[4] = fmaf(y.x, w, a[4]);
        a[5] = fmaf(y.y, w, a[5]);
        a[6] = fmaf(y.z, w, a[6]);
        a[7] = fmaf(y.w, w, a[7]);
      }
    }
  }
  const float inv = lt > 0.f ? 1.f / lt : 0.f;
  const int tok = row / p.num_q_heads, head = row % p.num_q_heads;
  uint4 o;
  o.x = pack_bf16x2(a[0] * inv, a[1] * inv);
  o.y = pack_bf16x2(a[2] * inv, a[3] * inv);
  o.z = pack_bf16x2(a[4] * inv, a[5] * inv);
  o.w = pack_bf16x2(a[6] * inv, a[7] * inv);
  *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(tok) * p.out_stride + head * kHeadDim + part * 8) = o;
}

}  // namespace device::fp8_prefill_attention

/**
 * \brief Causal extend attention over a page-size-1 FP8 E4M3 KV cache (sm_90a), 8 query heads of dim 64 per KV
 * head: what FA3's `flash_attn_with_kvcache` computes with unit descales, in FA3's FP8 arithmetic. Shapes:
 * ops/attention/hopper_fp8_attention.py; q, k_cache and v_cache 16 B aligned.
 */
struct HopperFp8PrefillAttention {
  template <int kConsumers>
  static void launch_main(
      const device::fp8_prefill_attention::MainParams& params,
      int64_t q_len,
      int64_t units,
      int64_t num_splits,
      DLDevice dl_device) {
    using namespace host;
    using Shape = device::fp8_prefill_attention::MainShape<kConsumers>;
    const auto kernel = device::fp8_prefill_attention::prefill_attention_kernel<kConsumers>;
    const int64_t q_blocks = div_ceil(q_len, int64_t{Shape::kBlockTokens});
    CHECK_HOST(q_blocks <= INT_MAX) << "too many query blocks";
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shape::kSmemBytes));
    LaunchKernel(
        dim3(static_cast<uint32_t>(q_blocks), static_cast<uint32_t>(units), static_cast<uint32_t>(num_splits)),
        Shape::kThreads,
        dl_device,
        Shape::kSmemBytes)(kernel, params);
  }

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView cu_seqlens_q,
      const tvm::ffi::TensorView tiles,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView part_o,
      const tvm::ffi::TensorView part_ml,
      int64_t max_seqlen_q,
      int64_t window_left,
      double softmax_scale) {
    using namespace host;
    using namespace device::fp8_prefill_attention;

    auto T_ = SymbolicSize{"num_tokens"};
    auto Hq_ = SymbolicSize{"num_q_heads"};
    auto Hkv_ = SymbolicSize{"num_kv_heads"};
    auto B_ = SymbolicSize{"num_requests"};
    auto B1_ = SymbolicSize{"num_requests_plus_one"};
    auto S_ = SymbolicSize{"num_splits"};
    auto R_ = SymbolicSize{"tile_rows"};
    auto P_ = SymbolicSize{"page_table_stride"};
    auto Q_ = SymbolicSize{"q_stride"};
    auto O_ = SymbolicSize{"out_stride"};
    auto C_ = SymbolicSize{"slot_stride"};
    auto PR_ = SymbolicSize{"partial_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, Hq_, kHeadDim})
        .with_strides({Q_, kHeadDim, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({-1, Hkv_, kHeadDim})
        .with_strides({C_, kHeadDim, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(k_cache)
        .verify(v_cache);
    TensorMatcher({B_, -1}).with_strides({P_, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device).verify(seq_lens);
    TensorMatcher({B1_}).with_dtype<int32_t>().with_device(device).verify(cu_seqlens_q);
    TensorMatcher({R_, kTileBytes}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(tiles);
    TensorMatcher({T_, Hq_, kHeadDim})
        .with_strides({O_, kHeadDim, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
    TensorMatcher({S_, PR_, kHeadDim}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(part_o);
    TensorMatcher({S_, PR_, 2}).with_dtype<fp32_t>().with_device(device).verify(part_ml);

    const int64_t num_tokens = T_.unwrap(), num_requests = B_.unwrap(), num_splits = S_.unwrap();
    const int64_t num_q_heads = Hq_.unwrap(), num_kv_heads = Hkv_.unwrap();
    const int64_t units = num_requests * num_kv_heads;
    CHECK_HOST(B1_.unwrap() == num_requests + 1) << "cu_seqlens_q must hold num_requests + 1 offsets";
    CHECK_HOST(num_q_heads == kGroup * num_kv_heads) << "needs " << kGroup << " query heads per KV head";
    CHECK_HOST(units > 0 && R_.unwrap() % units == 0) << "tiles must hold num_requests * num_kv_heads * cap rows";
    CHECK_HOST(num_splits >= 1 && num_splits <= 65535 && units <= 65535) << "grid too large";
    CHECK_HOST(num_splits == 1 || PR_.unwrap() == num_tokens * num_q_heads) << "partials need one row a query head";
    CHECK_HOST(C_.unwrap() % 16 == 0 && Q_.unwrap() % 16 == 0 && O_.unwrap() % 8 == 0) << "rows must be 16 B aligned";
    if (num_tokens == 0) return;
    const int64_t cap = R_.unwrap() / units;
    CHECK_HOST(cap <= INT_MAX / kTileKeys) << "tile capacity too large";

    const DLDevice dl_device = device.unwrap();
    const auto gather = GatherParams{
        .k_cache = static_cast<const uint8_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<const uint8_t*>(v_cache.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .cu_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr()),
        .tiles = static_cast<uint8_t*>(tiles.data_ptr()),
        .kv_stride = C_.unwrap(),
        .page_table_stride = P_.unwrap(),
        .num_kv_heads = static_cast<int32_t>(num_kv_heads),
        .cap = static_cast<int32_t>(cap),
        .window_left = static_cast<int32_t>(window_left < 0 ? -1 : window_left),
    };
    LaunchKernel(dim3(static_cast<uint32_t>(cap), static_cast<uint32_t>(units)), kGatherThreads, dl_device)(
        prefill_gather_kernel, gather);

    const auto params = MainParams{
        .q = static_cast<const uint8_t*>(q.data_ptr()),
        .tiles = static_cast<const uint8_t*>(tiles.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .cu_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .part_o = static_cast<float*>(part_o.data_ptr()),
        .part_ml = static_cast<float2*>(part_ml.data_ptr()),
        .q_stride = Q_.unwrap(),
        .out_stride = O_.unwrap(),
        .num_kv_heads = static_cast<int32_t>(num_kv_heads),
        .num_tokens = static_cast<int32_t>(num_tokens),
        .cap = static_cast<int32_t>(cap),
        .window_left = static_cast<int32_t>(window_left < 0 ? -1 : window_left),
        .scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634),
    };
    // At one split both shapes give the same bits (masked tiles leave the state unchanged), so take the fewer
    // token-waves. H200: a four-consumer CTA takes 1.30x a three-consumer one for 4/3 the work.
    const int64_t q_len = std::max<int64_t>(max_seqlen_q, 1), sms = runtime::get_sm_count(dl_device.device_id);
    const int64_t waves3 = div_ceil(div_ceil(q_len, int64_t{MainShape<3>::kBlockTokens}) * units, sms);
    const int64_t waves4 = div_ceil(div_ceil(q_len, int64_t{MainShape<4>::kBlockTokens}) * units, sms);
    const bool four =
        num_splits == 1 && waves4 * MainShape<4>::kBlockTokens * 39 < waves3 * MainShape<3>::kBlockTokens * 40;
    if (four)
      launch_main<4>(params, q_len, units, num_splits, dl_device);
    else
      launch_main<3>(params, q_len, units, num_splits, dl_device);
    if (num_splits == 1) return;

    const int64_t rows = num_tokens * num_q_heads;
    const auto combine = CombineParams{
        .part_o = static_cast<const float*>(part_o.data_ptr()),
        .part_ml = static_cast<const float2*>(part_ml.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .out_stride = O_.unwrap(),
        .num_q_heads = static_cast<int32_t>(num_q_heads),
        .num_rows = static_cast<int32_t>(rows),
        .num_splits = static_cast<int32_t>(num_splits),
    };
    LaunchKernel(static_cast<uint32_t>(div_ceil(rows * 8, int64_t{256})), 256, dl_device)(
        prefill_combine_kernel, combine);
  }
};

}  // namespace sglang
