#pragma once

/** \brief SM90 split-KV verify attention on a page-size-1 E4M3 KV cache: each request's kQLen new
 * tokens see its (windowed) history and the new tokens their mask allows. The split kernel gives
 * each CTA an equal range of 64-key tiles and writes FP32 (O, m, l) per (segment, KV head) slot;
 * the fold kernel merges a request's slots. */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/memory.h>
#include <cutlass/arch/reg_reconfig.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace sglang {

namespace fp8_verify {
SGL_DEVICE float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

constexpr int32_t kHeadDim = 64;
constexpr int32_t kQLen = 8;
constexpr int32_t kGroup = 8;
constexpr int32_t kRows = kQLen * kGroup;
constexpr int32_t kTile = 64;
constexpr int32_t kKVHeads = 2;
constexpr int32_t kWarpgroup = 128;
constexpr int32_t kThreads = kWarpgroup * (1 + kKVHeads);
constexpr int32_t kProducerRegs = 32;
constexpr int32_t kConsumerRegs = 104;
constexpr int32_t kMaxBatch = 32;
constexpr int32_t kTileBytes = kTile * kHeadDim;
constexpr int32_t kSlotFloats = kRows * kHeadDim + 2 * kRows;
constexpr float kFp8Offset = 8.f;
constexpr int32_t kStages = 4;
constexpr int32_t kTransposeLag = 2;
constexpr int32_t kLookahead = 6;
constexpr int32_t kPageRing = kLookahead + kTransposeLag + 1;
static_assert(kStages >= kTransposeLag + 2, "ring too shallow for kTransposeLag");
constexpr int32_t kRowChunks = 8;
constexpr int32_t kRowsPerPass = kWarpgroup / kRowChunks;
constexpr int32_t kFoldThreads = 256;
constexpr int32_t kFoldDimLanes = 16;
constexpr int32_t kFoldUnits = kFoldThreads / kFoldDimLanes;

struct alignas(1024) Smem {
  uint8_t k[kStages][kKVHeads][kTileBytes];
  uint8_t v[kStages][kKVHeads][kTileBytes];
  uint8_t vt[kStages][kKVHeads][kTileBytes];
  uint8_t q[kKVHeads][kTileBytes];
  uint64_t full[kStages];
  uint64_t empty[kStages];
  int32_t page_slot[kPageRing][kTile];
  int32_t tile_offset[kMaxBatch + 1];
  int32_t seq_len[kMaxBatch];
  int32_t key_lo[kMaxBatch];
  int32_t first_hist;
};

struct Params {
  const uint8_t* __restrict__ q;
  const uint8_t* __restrict__ k_cache;
  const uint8_t* __restrict__ v_cache;
  const int32_t* __restrict__ page_table;
  const int32_t* __restrict__ cache_seqlens;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  const uint8_t* __restrict__ tree_mask;
  bf16_t* __restrict__ out;
  float* __restrict__ slots;
  int64_t q_stride;
  int64_t out_stride;
  int64_t kv_stride;
  int64_t page_table_stride;
  float scale_log2;
  int32_t window_left;
  int32_t batch;
  int32_t num_splits;
  float eps;
  const bf16_t* __restrict__ gate;
  int64_t gate_stride;
};

using cute::SM90::GMMA::ScaleOut;
using cutlass::arch::ClusterBarrier;
using cutlass::arch::NamedBarrier;
using device::ptx::to_shared;
using WgmmaSS = cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>;
using WgmmaRS = cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_RS_TN<>;
using CopyRow = cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>;
using CopyEntry = cute::SM80_CP_ASYNC_CACHEALWAYS<int32_t>;
constexpr int32_t kAccRegs = kRows * kTile / kWarpgroup;
constexpr uint32_t kProducerBarrier = kKVHeads;

SGL_DEVICE uint32_t swizzle64(uint32_t row, uint32_t chunk) {
  return row * 64u + ((chunk ^ ((row >> 1) & 3u)) << 4);
}

SGL_DEVICE uint64_t desc_sw64(const void* tile) {
  return static_cast<uint64_t>((to_shared(tile) & 0x3FFFF) >> 4) | (uint64_t{1} << 16) | (uint64_t{512 >> 4} << 32) |
         (uint64_t{2} << 62);
}

template <std::size_t... I>
SGL_DEVICE void wgmma_ss(float* d, uint64_t desc_a, uint64_t desc_b, ScaleOut scale_d, std::index_sequence<I...>) {
  WgmmaSS::fma(desc_a, desc_b, d[I]..., scale_d);
}
SGL_DEVICE void wgmma_ss(float* d, uint64_t desc_a, uint64_t desc_b, ScaleOut scale_d) {
  wgmma_ss(d, desc_a, desc_b, scale_d, std::make_index_sequence<kAccRegs>{});
}

template <std::size_t... I>
SGL_DEVICE void wgmma_rs(float* d, const uint32_t* a, uint64_t desc_b, ScaleOut scale_d, std::index_sequence<I...>) {
  WgmmaRS::fma(a[0], a[1], a[2], a[3], desc_b, d[I]..., scale_d);
}
SGL_DEVICE void wgmma_rs(float* d, const uint32_t* a, uint64_t desc_b, ScaleOut scale_d) {
  wgmma_rs(d, a, desc_b, scale_d, std::make_index_sequence<kAccRegs>{});
}

SGL_DEVICE uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
  return fp8x4_e4m3_t(make_float4(x0, x1, x2, x3)).__x;
}

SGL_DEVICE float quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
SGL_DEVICE float quad_sum(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1);
  return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

SGL_DEVICE void producer_sync() {
  NamedBarrier::sync(kWarpgroup, kProducerBarrier);
}
SGL_DEVICE void warpgroup_sync(int32_t h) {
  NamedBarrier::sync(kWarpgroup, static_cast<uint32_t>(h));
}

SGL_DEVICE int32_t split_begin(int64_t c, int64_t n, int64_t total) {
  return static_cast<int32_t>(c * total / n);
}
SGL_DEVICE int32_t cta_of_tile(int64_t x, int64_t n, int64_t total) {
  return static_cast<int32_t>(((x + 1) * n - 1) / total);
}

SGL_DEVICE int32_t first_key(const Params& p, int32_t len) {
  return p.window_left < 0 ? 0 : max(len - kQLen - p.window_left, 0);
}

SGL_DEVICE int32_t tile_prefix(const Params& p, int32_t* tile_offset, uint32_t lane) {
  const int32_t len = static_cast<int32_t>(lane) < p.batch ? __ldg(p.cache_seqlens + lane) : 0;
  const int32_t skip = first_key(p, len) / kTile;
  int32_t tiles = static_cast<int32_t>(lane) < p.batch ? max((len + kTile - 1) / kTile - skip, 1) : 0;
#pragma unroll
  for (int32_t d = 1; d < 32; d <<= 1) {
    const int32_t x = __shfl_up_sync(0xffffffffu, tiles, d);
    if (static_cast<int32_t>(lane) >= d) tiles += x;
  }
  tile_offset[lane + 1] = tiles;
  if (lane == 0) tile_offset[0] = 0;
  return len;
}

SGL_DEVICE void transpose_v(const uint8_t* v_tile, uint32_t vt_tile, uint32_t tid) {
  const uint32_t warp = tid >> 5, lane = tid & 31u;
  const uint32_t m = lane >> 3, w = lane >> 2, q = lane & 3u, odd_first = w >> 2;
  const uint32_t ld = swizzle64(16u * warp + 8u * (m & 1u) + (lane & 7u), m >> 1);
  const uint32_t st = swizzle64(2u * w + odd_first, warp) + 4u * q;
  const uint32_t st2 = swizzle64(2u * w + (odd_first ^ 1u), warp) + 4u * q;
  const uint32_t sel1 = odd_first ? 0x7531u : 0x6420u, sel2 = odd_first ? 0x6420u : 0x7531u;
  auto store = [](uint32_t addr, uint32_t value) { cutlass::arch::shared_store<4>(addr, &value); };
#pragma unroll
  for (uint32_t u = 0; u < 2; ++u) {
    uint32_t r0, r1, r2, r3;
    cute::SM75_U16x8_LDSM_T::copy(*reinterpret_cast<const cute::uint128_t*>(v_tile + (ld ^ (32u * u))), r0, r1, r2, r3);
    const uint32_t g0 = vt_tile + 2048u * u, g1 = g0 + 1024u;
    store(g0 + st, __byte_perm(r0, r1, sel1));
    store(g0 + st2, __byte_perm(r0, r1, sel2));
    store(g1 + st, __byte_perm(r2, r3, sel1));
    store(g1 + st2, __byte_perm(r2, r3, sel2));
  }
}

SGL_DEVICE void load_q(const Params& p, uint8_t* q_tile, int32_t r, int32_t h, uint32_t tid) {
  const uint32_t row = tid >> 1, half = tid & 1u;
  const uint8_t* src = p.q + (static_cast<int64_t>(r) * kQLen + row / kGroup) * p.q_stride +
                       (h * kGroup + row % kGroup) * kHeadDim + half * 32;
#pragma unroll
  for (uint32_t c = 0; c < 2; ++c)
    *reinterpret_cast<uint4*>(q_tile + swizzle64(row, half * 2 + c)) = *reinterpret_cast<const uint4*>(src + c * 16);
}

SGL_DEVICE int32_t request_of(const Smem& S, int32_t t, int32_t r) {
  while (S.tile_offset[r + 1] <= t)
    ++r;
  return r;
}

struct TileWalk {
  const Smem& S;
  int32_t end;
  int32_t r;
  int32_t seg_lo;
  int32_t t;

  SGL_DEVICE TileWalk(const Smem& s, int32_t begin, int32_t end_) : S(s), end(end_) {
    r = request_of(S, begin, 0);
    seg_lo = begin;
    t = min(end, S.tile_offset[r + 1]) - 1;
  }
  SGL_DEVICE void next() {
    if (t > seg_lo) {
      --t;
    } else {
      ++r;
      seg_lo = S.tile_offset[r];
      t = min(end, S.tile_offset[r + 1]) - 1;
    }
  }
};

SGL_DEVICE void produce(const Params& p, Smem& S, int32_t begin, int32_t end, uint32_t tid) {
  const uint32_t chunk = tid % kRowChunks, row0 = tid / kRowChunks;
  const uint32_t head = chunk / (kRowChunks / kKVHeads), head_chunk = chunk % (kRowChunks / kKVHeads);
  const int32_t count = end - begin;
  TileWalk ahead(S, begin, end);
  auto copy_row = [](const uint8_t* src, uint8_t* dst, bool valid) {
    CopyRow::copy(*reinterpret_cast<const cute::uint128_t*>(src), *reinterpret_cast<cute::uint128_t*>(dst), valid);
  };
  auto fetch_slots = [&](int32_t tile) {
    if (tid >= kTile) return;
    int32_t* dst = &S.page_slot[tile % kPageRing][tid];
    const int32_t key =
        (ahead.t - S.tile_offset[ahead.r] + S.key_lo[ahead.r] / kTile) * kTile + static_cast<int32_t>(tid);
    if (key < S.seq_len[ahead.r]) {
      CopyEntry::copy(p.page_table[ahead.r * p.page_table_stride + key], *dst);
    } else {
      *dst = -1;
    }
  };
  fetch_slots(0);
  if (tid == 0) {
    const int32_t key_base = (ahead.t - S.tile_offset[ahead.r] + S.key_lo[ahead.r] / kTile) * kTile;
    S.first_hist = min(max(S.seq_len[ahead.r] - kQLen - key_base, 0), kTile);
  }
  for (int32_t k = 1; k < kLookahead && k < count; ++k) {
    ahead.next();
    fetch_slots(k);
  }
  auto copy_tile = [&](int32_t g, int32_t hist) {
    const int32_t stage = g % kStages;
    const int32_t* entries = S.page_slot[g % kPageRing];
    int32_t slot[kTile / kRowsPerPass];
#pragma unroll
    for (int32_t i = 0; i < kTile / kRowsPerPass; ++i)
      slot[i] = entries[row0 + i * kRowsPerPass];
    if (g + kLookahead < count) {
      ahead.next();
      fetch_slots(g + kLookahead);
    }
    device::ptx::mbar_wait_parity(&S.empty[stage], ((g / kStages) & 1) ^ 1);
#pragma unroll
    for (int32_t i = 0; i < kTile / kRowsPerPass; ++i) {
      const int32_t row = static_cast<int32_t>(row0) + i * kRowsPerPass;
      if (row >= hist && row < hist + kRowsPerPass) device::PDLWaitPrimary<true>();
      const uint32_t at = swizzle64(row, head_chunk);
      const bool valid = slot[i] >= 0;
      const int64_t off = static_cast<int64_t>(valid ? slot[i] : 0) * p.kv_stride + chunk * 16;
      copy_row(p.k_cache + off, S.k[stage][head] + at, valid);
      copy_row(p.v_cache + off, S.v[stage][head] + at, valid);
    }
  };
  cute::cp_async_wait<0>();
  producer_sync();
  copy_tile(0, S.first_hist);
  cute::cp_async_fence();
  for (int32_t g = 1; g < count + kTransposeLag; ++g) {
    if (g < count) {
      if (g == 1) device::PDLWaitPrimary<true>();
      copy_tile(g, kTile);
    }
    cute::cp_async_fence();
    const int32_t t = g - kTransposeLag;
    if (t >= 0) {
      const int32_t stage = t % kStages;
      cute::cp_async_wait<kTransposeLag>();
      producer_sync();
#pragma unroll
      for (int32_t h = 0; h < kKVHeads; ++h)
        transpose_v(S.v[stage][h], to_shared(S.vt[stage][h]), tid);
      cutlass::arch::fence_view_async_shared();
      ClusterBarrier::arrive(&S.full[stage]);
    }
  }
}

struct RowMask {
  int32_t lo;
  uint32_t bits;
};

SGL_DEVICE bool visible(const RowMask& m, int32_t key, int32_t block) {
  if (key < block) return key >= m.lo;
  const uint32_t j = static_cast<uint32_t>(key - block);
  return j < kQLen && ((m.bits >> j) & 1u);
}

SGL_DEVICE void
mask_tile(float* s, int32_t key_base, int32_t block, const RowMask& row0, const RowMask& row1, uint32_t quad) {
  const int32_t key0 = key_base + static_cast<int32_t>(2 * quad);
#pragma unroll
  for (int32_t e = 0; e < kAccRegs; ++e)
    if (!visible((e & 2) ? row1 : row0, key0 + 8 * (e / 4) + (e & 1), block)) s[e] = -INFINITY;
}

SGL_DEVICE RowMask row_mask(const Params& p, int32_t r, int32_t t, int32_t seq_len) {
  const uint32_t bits = p.tree_mask != nullptr ? __ldg(p.tree_mask + r * kQLen + t) : (2u << t) - 1u;
  const int32_t depth = __popc(bits) - 1;
  const int32_t lo = p.window_left < 0 ? INT32_MIN : seq_len - kQLen + depth - p.window_left;
  return {lo, bits};
}

SGL_DEVICE void softmax_tile(float* s, float* o, float* l, float* m, float scale_log2) {
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * j + 0], s[4 * j + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * j + 2], s[4 * j + 3]));
  }
  const float m_new0 = fmaxf(m[0], quad_max(mx0) * scale_log2);
  const float m_new1 = fmaxf(m[1], quad_max(mx1) * scale_log2);
  const float base0 = (m_new0 == -INFINITY ? 0.f : m_new0) - kFp8Offset;
  const float base1 = (m_new1 == -INFINITY ? 0.f : m_new1) - kFp8Offset;
  if (__any_sync(0xffffffffu, m_new0 != m[0] || m_new1 != m[1])) {
    const float corr0 = ex2_approx_ftz(m[0] - (base0 + kFp8Offset));
    const float corr1 = ex2_approx_ftz(m[1] - (base1 + kFp8Offset));
#pragma unroll
    for (int32_t e = 0; e < kAccRegs; ++e)
      o[e] *= (e & 2) ? corr1 : corr0;
    l[0] *= corr0;
    l[1] *= corr1;
  }
  m[0] = m_new0;
  m[1] = m_new1;
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
#pragma unroll
    for (int32_t e = 4 * j; e < 4 * j + 4; ++e)
      s[e] = ex2_approx_ftz(fmaf(s[e], scale_log2, (e & 2) ? -base1 : -base0));
    sum0 += s[4 * j + 0] + s[4 * j + 1];
    sum1 += s[4 * j + 2] + s[4 * j + 3];
  }
  l[0] += sum0;
  l[1] += sum1;
}

SGL_DEVICE void pack_p(const float* s, uint32_t* hi, uint32_t* lo) {
#pragma unroll
  for (int32_t kc = 0; kc < 2; ++kc) {
#pragma unroll
    for (int32_t e = 0; e < 4; ++e) {
      const int32_t j = 4 * kc + 2 * (e >> 1), c = 2 * (e & 1);
      const float x[4] = {s[4 * j + c], s[4 * j + c + 1], s[4 * j + 4 + c], s[4 * j + 4 + c + 1]};
      fp8x4_e4m3_t h(make_float4(x[0], x[1], x[2], x[3]));
      const float4 r = static_cast<float4>(h);
      hi[4 * kc + e] = h.__x;
      lo[4 * kc + e] = pack_e4m3x4(x[0] - r.x, x[1] - r.y, x[2] - r.z, x[3] - r.w);
    }
  }
}

SGL_DEVICE void store_slot(float* slot, const float* o, const float* l, const float* m, uint32_t tid) {
  const uint32_t warp = tid >> 5, lane = tid & 31u, quad = lane & 3u;
  const uint32_t row0 = 16u * warp + (lane >> 2), row1 = row0 + 8u;
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    const uint32_t col = 8u * j + 2u * quad;
    __stcg(reinterpret_cast<float2*>(slot + row0 * kHeadDim + col), make_float2(o[4 * j + 0], o[4 * j + 1]));
    __stcg(reinterpret_cast<float2*>(slot + row1 * kHeadDim + col), make_float2(o[4 * j + 2], o[4 * j + 3]));
  }
  const float l0 = quad_sum(l[0]), l1 = quad_sum(l[1]);
  if (quad == 0) {
    __stcg(slot + kRows * kHeadDim + row0, m[0]);
    __stcg(slot + kRows * kHeadDim + row1, m[1]);
    __stcg(slot + kRows * kHeadDim + kRows + row0, l0);
    __stcg(slot + kRows * kHeadDim + kRows + row1, l1);
  }
}

SGL_DEVICE void consume_segment(
    const Params& p,
    Smem& S,
    int32_t r,
    int32_t tile_lo,
    int32_t tile_hi,
    int32_t cta,
    int32_t h,
    int32_t& g,
    float scale_log2,
    uint32_t tid) {
  const uint32_t warp = tid >> 5, quad = tid & 3u;
  const int32_t token0 = static_cast<int32_t>(2 * warp);
  const int32_t tile0 = S.key_lo[r] / kTile;

  load_q(p, S.q[h], r, h, tid);
  cutlass::arch::fence_view_async_shared();
  warpgroup_sync(h);

  float o[kAccRegs];
  float l[2] = {0.f, 0.f};
  float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int32_t i = 0; i < kAccRegs; ++i)
    o[i] = 0.f;
  const uint64_t q_desc = desc_sw64(S.q[h]);

  for (int32_t i = tile_hi - 1 + tile0; i >= tile_lo + tile0; --i, ++g) {
    const int32_t stage = g % kStages;
    device::ptx::mbar_wait_parity(&S.full[stage], (g / kStages) & 1);

    float s[kAccRegs];
    const uint64_t k_desc = desc_sw64(S.k[stage][h]);
    cute::warpgroup_arrive();
    wgmma_ss(s, q_desc, k_desc, ScaleOut::Zero);
    wgmma_ss(s, q_desc + 2, k_desc + 2, ScaleOut::One);
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
#pragma unroll
    for (int32_t e = 0; e < kAccRegs; ++e)
      cute::warpgroup_fence_operand(s[e]);

    const int32_t key_base = i * kTile, seq_len = S.seq_len[r];
    if (key_base + kTile > seq_len - kQLen || (p.window_left >= 0 && key_base < seq_len - 1 - p.window_left))
      mask_tile(
          s, key_base, seq_len - kQLen, row_mask(p, r, token0, seq_len), row_mask(p, r, token0 + 1, seq_len), quad);
    softmax_tile(s, o, l, m, scale_log2);
    uint32_t pa[8], pl[8];
    pack_p(s, pa, pl);

    const uint64_t vt_desc = desc_sw64(S.vt[stage][h]);
    cute::warpgroup_arrive();
    wgmma_rs(o, pa, vt_desc, ScaleOut::One);
    wgmma_rs(o, pa + 4, vt_desc + 2, ScaleOut::One);
    wgmma_rs(o, pl, vt_desc, ScaleOut::One);
    wgmma_rs(o, pl + 4, vt_desc + 2, ScaleOut::One);
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
#pragma unroll
    for (int32_t e = 0; e < kAccRegs; ++e)
      cute::warpgroup_fence_operand(o[e]);
#pragma unroll
    for (int32_t e = 0; e < 8; ++e) {
      cute::warpgroup_fence_operand(pa[e]);
      cute::warpgroup_fence_operand(pl[e]);
    }
    ClusterBarrier::arrive(&S.empty[stage]);
  }

  store_slot(p.slots + (static_cast<int64_t>(cta + r) * kKVHeads + h) * kSlotFloats, o, l, m, tid);
  warpgroup_sync(h);
}

/// \brief Split kernel: one CTA's equal share of all tiles, to one slot per (segment, KV head).
__global__ void __launch_bounds__(kThreads, 2) fp8_verify_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  auto& S = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
  const uint32_t tid = threadIdx.x;

  if (tid < 32) {
    const int32_t len = tile_prefix(p, S.tile_offset, tid);
    S.seq_len[tid] = len;
    S.key_lo[tid] = first_key(p, len);
  } else if (tid == 32) {
#pragma unroll
    for (int32_t i = 0; i < kStages; ++i) {
      ClusterBarrier::init(&S.full[i], kWarpgroup);
      ClusterBarrier::init(&S.empty[i], kKVHeads * kWarpgroup);
    }
  }
  __syncthreads();

  const int64_t total = S.tile_offset[p.batch];
  const int64_t n = min(static_cast<int64_t>(gridDim.x), total);
  const int32_t cta = blockIdx.x;
  if (cta >= n) return;
  const int32_t role = static_cast<int32_t>(tid / kWarpgroup);
  const uint32_t wtid = tid % kWarpgroup;

  if (role == 0) {
    cutlass::arch::warpgroup_reg_dealloc<kProducerRegs>();
    const int64_t total_p = S.tile_offset[p.batch], n_p = min(static_cast<int64_t>(gridDim.x), total_p);
    produce(p, S, split_begin(cta, n_p, total_p), split_begin(cta + 1, n_p, total_p), wtid);
    return;
  }
  cutlass::arch::warpgroup_reg_alloc<kConsumerRegs>();
  const int32_t begin = split_begin(cta, n, total), end = split_begin(cta + 1, n, total);
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  const int32_t h = role - 1;
  const float scale_log2 = p.scale_log2 * __ldg(p.k_scale);
  int32_t g = 0;
  int32_t r = request_of(S, begin, 0);
  for (int32_t t = begin; t < end; ++r) {
    const int32_t req_lo = S.tile_offset[r];
    const int32_t seg_end = min(end, S.tile_offset[r + 1]);
    consume_segment(p, S, r, t - req_lo, seg_end - req_lo, cta, h, g, scale_log2, wtid);
    t = seg_end;
  }
}

/// \brief Fold kernel: one row (request, KV head, row) per 16 dim x <=16 slot lanes; slot shares summed in order.
__global__ void __launch_bounds__(kFoldThreads)
    fp8_verify_fold_kernel(const __grid_constant__ Params p, int32_t rows_per_block) {
  __shared__ int32_t tile_offset[kMaxBatch + 1];
  __shared__ float4 share_o[kFoldUnits][kFoldDimLanes];
  __shared__ float share_m[kFoldUnits], share_l[kFoldUnits];
  const uint32_t tid = threadIdx.x;
  if (tid < 32) tile_prefix(p, tile_offset, tid);
  __syncthreads();
  device::PDLWaitPrimary<true>();

  const int32_t unit = static_cast<int32_t>(tid) / kFoldDimLanes, dl = static_cast<int32_t>(tid) % kFoldDimLanes;
  const int32_t lanes = kFoldUnits / rows_per_block, lane = unit % lanes;
  const int32_t global_row = static_cast<int32_t>(blockIdx.x) * rows_per_block + unit / lanes;
  const int32_t r = global_row / (kKVHeads * kRows), h = (global_row / kRows) % kKVHeads, row = global_row % kRows;
  const int64_t total = tile_offset[p.batch];
  const int64_t n = min(static_cast<int64_t>(p.num_splits), total);
  const int32_t first = cta_of_tile(tile_offset[r], n, total), last = cta_of_tile(tile_offset[r + 1] - 1, n, total);
  const int32_t count = last - first + 1;
  const int32_t c_lo = first + lane * count / lanes, c_hi = first + (lane + 1) * count / lanes;

  float m_run = -INFINITY, l_run = 0.f;
  float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
  for (int32_t c = c_lo; c < c_hi; ++c) {
    const float* s = p.slots + (static_cast<int64_t>(c + r) * kKVHeads + h) * kSlotFloats;
    const float m = __ldcg(s + kRows * kHeadDim + row);
    const float l = __ldcg(s + kRows * kHeadDim + kRows + row);
    const float4 v = __ldcg(reinterpret_cast<const float4*>(s + row * kHeadDim) + dl);
    const float x[4] = {v.x, v.y, v.z, v.w};
    const float m_new = fmaxf(m_run, m);
    if (m_new == -INFINITY) continue;
    const float a = ex2_approx_ftz(m_run - m_new), b = ex2_approx_ftz(m - m_new);
    m_run = m_new;
    l_run = fmaf(l_run, a, b * l);
#pragma unroll
    for (int32_t d = 0; d < 4; ++d)
      o[d] = fmaf(o[d], a, b * x[d]);
  }
  if (lanes > 1) {
    share_o[unit][dl] = make_float4(o[0], o[1], o[2], o[3]);
    if (dl == 0) {
      share_m[unit] = m_run;
      share_l[unit] = l_run;
    }
    __syncthreads();
    if (lane != 0) return;
    float m_max = m_run;
    for (int32_t k = 1; k < lanes; ++k)
      m_max = fmaxf(m_max, share_m[unit + k]);
    if (m_max != -INFINITY) {
      const float a = ex2_approx_ftz(m_run - m_max);
      l_run *= a;
#pragma unroll
      for (int32_t d = 0; d < 4; ++d)
        o[d] *= a;
      for (int32_t k = 1; k < lanes; ++k) {
        const float b = ex2_approx_ftz(share_m[unit + k] - m_max);
        const float4 v = share_o[unit + k][dl];
        const float x[4] = {v.x, v.y, v.z, v.w};
        l_run = fmaf(b, share_l[unit + k], l_run);
#pragma unroll
        for (int32_t d = 0; d < 4; ++d)
          o[d] = fmaf(b, x[d], o[d]);
      }
    }
  }
  const float inv = l_run > 0.f ? __ldg(p.v_scale) / l_run : 0.f;
  const int64_t token = static_cast<int64_t>(r) * kQLen + row / kGroup;
  const int32_t col = (h * kGroup + row % kGroup) * kHeadDim + 4 * dl;
  alignas(8) __nv_bfloat162 out[2] = {
      __floats2bfloat162_rn(o[0] * inv, o[1] * inv), __floats2bfloat162_rn(o[2] * inv, o[3] * inv)};
  if (p.gate != nullptr) {
    alignas(8) __nv_bfloat162 g[2];
    *reinterpret_cast<uint2*>(g) = __ldg(reinterpret_cast<const uint2*>(p.gate + token * p.gate_stride + col));
    const float2 x[2] = {__bfloat1622float2(out[0]), __bfloat1622float2(out[1])};
    float ss = 0.f;
#pragma unroll
    for (int32_t d = 0; d < 2; ++d)
      ss = fmaf(x[d].y, x[d].y, fmaf(x[d].x, x[d].x, ss));
    ss = device::warp::reduce_sum<kFoldDimLanes>(ss, 0xFFFFu << (tid & 16u));
    const float rstd = rsqrtf(ss / static_cast<float>(kHeadDim) + p.eps);
#pragma unroll
    for (int32_t d = 0; d < 2; ++d) {
      const float2 gf = __bfloat1622float2(g[d]);
      out[d] = __floats2bfloat162_rn(
          x[d].x * rstd * __fdividef(1.f, 1.f + __expf(-gf.x)), x[d].y * rstd * __fdividef(1.f, 1.f + __expf(-gf.y)));
    }
  }
  *reinterpret_cast<uint2*>(p.out + token * p.out_stride + col) = *reinterpret_cast<const uint2*>(out);
}

void set_gate(Params& p, tvm::ffi::TensorView gate, host::SymbolicSize& T, host::SymbolicDevice& device, double eps) {
  auto stride = host::SymbolicSize{"gate_stride"};
  host::TensorMatcher({T, kKVHeads * kGroup * kHeadDim})
      .with_strides({stride, 1})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(8)
      .verify(gate);
  p.gate = static_cast<const bf16_t*>(gate.data_ptr());
  p.gate_stride = stride.unwrap();
  p.eps = static_cast<float>(eps);
}

}  // namespace fp8_verify

/// \brief Target-verify attention with FA3's FP8 numerics: 8 tokens a request, 2 KV heads
void fp8_verify_attention(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView cache_seqlens,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView v_scale,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView slots,
    double softmax_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> tree_mask,
    int64_t window_left,
    tvm::ffi::Optional<tvm::ffi::TensorView> gate,
    double eps,
    int64_t num_splits) {
  using namespace host;
  using namespace fp8_verify;

  auto T = SymbolicSize{"num_tokens"};
  auto B = SymbolicSize{"batch"};
  auto P = SymbolicSize{"max_pages"};
  auto N = SymbolicSize{"num_slots"};
  auto q_stride = SymbolicSize{"q_stride"};
  auto out_stride = SymbolicSize{"out_stride"};
  auto kv_stride = SymbolicSize{"kv_stride"};
  auto pt_stride = SymbolicSize{"page_table_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  constexpr int64_t kQHeads = kKVHeads * kGroup;

  TensorMatcher({T, kQHeads, kHeadDim})
      .with_strides({q_stride, kHeadDim, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(q);
  TensorMatcher({T, kQHeads, kHeadDim})
      .with_strides({out_stride, kHeadDim, 1})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(out);
  TensorMatcher({N, kKVHeads, kHeadDim})
      .with_strides({kv_stride, kHeadDim, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(k_cache)
      .verify(v_cache);
  TensorMatcher({B, P})
      .with_strides({pt_stride, 1})
      .with_dtype<int32_t>()
      .with_device<kDLCUDA>(device)
      .verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(cache_seqlens);
  TensorMatcher({1}).with_dtype<float>().with_device<kDLCUDA>(device).verify(k_scale).verify(v_scale);

  const int64_t batch = B.unwrap();
  CHECK_HOST(batch >= 1 && batch <= kMaxBatch) << "fp8_verify_attention: batch " << batch << " outside 1..32";
  if (tree_mask.has_value()) {
    TensorMatcher({B, kQLen})
        .with_strides({kQLen, 1})
        .with_dtype<uint8_t>()
        .with_device<kDLCUDA>(device)
        .verify(tree_mask.value());
  }

  Params p{};
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<const uint8_t*>(v_cache.data_ptr());
  p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
  p.cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr());
  p.k_scale = static_cast<const float*>(k_scale.data_ptr());
  p.v_scale = static_cast<const float*>(v_scale.data_ptr());
  p.tree_mask = tree_mask.has_value() ? static_cast<const uint8_t*>(tree_mask.value().data_ptr()) : nullptr;
  p.out = static_cast<bf16_t*>(out.data_ptr());
  p.slots = static_cast<float*>(slots.data_ptr());
  p.q_stride = q_stride.unwrap();
  p.out_stride = out_stride.unwrap();
  p.kv_stride = kv_stride.unwrap();
  p.page_table_stride = pt_stride.unwrap();
  p.scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634);
  p.window_left = static_cast<int32_t>(window_left);
  p.batch = static_cast<int32_t>(batch);
  p.num_splits = static_cast<int32_t>(num_splits);
  if (gate.has_value()) set_gate(p, gate.value(), T, device, eps);

  constexpr std::size_t kSmem = sizeof(Smem) + 1024;
  runtime::set_max_dynamic_smem_per_device<fp8_verify_attention_kernel>(device.unwrap(), kSmem);
  LaunchKernel(dim3(static_cast<uint32_t>(num_splits)), dim3(kThreads), device.unwrap(), kSmem)
      .enable_pdl()(fp8_verify_attention_kernel, p);
  int32_t rows_per_block = 1;
  while (rows_per_block < kFoldUnits && rows_per_block * 4 <= batch * 2)
    rows_per_block *= 2;
  rows_per_block = rows_per_block > 1 ? rows_per_block / 2 : 1;
  const uint32_t fold_blocks = static_cast<uint32_t>(batch * kKVHeads * kRows / rows_per_block);
  LaunchKernel(dim3(fold_blocks), dim3(kFoldThreads), device.unwrap(), 0)
      .enable_pdl()(fp8_verify_fold_kernel, p, rows_per_block);
}

}  // namespace sglang
