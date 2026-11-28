#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>

namespace sglang {

namespace device::prefill_fp8 {

SGL_DEVICE void cp_async16_zfill(uint32_t smem_addr, const void* gmem, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr), "l"(gmem), "r"(valid ? 16 : 0)
               : "memory");
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

SGL_DEVICE float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

constexpr uint32_t kSw128DescHi = (1024 >> 4) | (1u << 30);

/// Orders this thread's prior generic-proxy shared-memory writes before wgmma's reads.
SGL_DEVICE void fence_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}

/// Pins registers around the asynchronous wgmma (CUTLASS's warpgroup_fence_operand).
template <class T, int kLen>
SGL_DEVICE void fence_regs(T (&r)[kLen]) {
#pragma unroll
  for (int i = 0; i < kLen; ++i) {
    if constexpr (std::is_floating_point_v<T>)
      asm volatile("" : "+f"(r[i])::"memory");
    else
      asm volatile("" : "+r"(r[i])::"memory");
  }
}

constexpr int kHeadDim = 64, kBlockM = 192, kBlockN = 128, kStages = 4, kThreads = 512, kMaxBatch = 512;
constexpr int kGroup = 8, kGroupShift = 3;
constexpr int kAcc = 64, kFrag = 16, kTileBytes = kBlockN * kHeadDim, kStageBytes = 3 * kTileBytes;
constexpr int kQBytes = kBlockM * kHeadDim, kQOffset = kStages * kStageBytes, kBarOffset = kQOffset + 2 * kQBytes;
constexpr int kTableOffset = kBarOffset + (3 * kStages + 2) * 8, kOOffset = (kTableOffset + 7172) / 1024 * 1024;
constexpr int kSmemBytes = kOOffset + 3 * 8192;
constexpr float kMaxOffset = 8.f;
constexpr uint32_t kSw64DescHi = (512 >> 4) | (2u << 30);

struct Params {
  const uint8_t* __restrict__ q;
  const uint8_t* __restrict__ k_cache;
  const uint8_t* __restrict__ v_cache;
  const int* __restrict__ page_table;
  const int* __restrict__ seqlens;
  const int* __restrict__ cu_seqlens_q;
  bf16_t* __restrict__ out;
  int64_t q_token_stride, kv_row_stride, out_token_stride, page_stride;
  float scale_log2;
  int window_left;
  int num_heads, batch;
  uint32_t opaque_zero;
  int splits, tokens;
  float* __restrict__ part_o;
  float2* __restrict__ part_ml;
  CUtensorMap k_map, v_map, o_map;
};

struct Item {
  int b, kh, q_begin, tokens, rows, kend, ktop, lo, num_tiles, piece;
};

struct Table {
  const int *order, *first, *blocks;
};

template <bool kSplit>
SGL_DEVICE Table build_table(const Params& p, int* t) {
  const int i = threadIdx.x;
  if (i < p.batch) {
    const int sl = p.seqlens[i];
    int rank = 0;
    for (int j = 0; j < p.batch; ++j) {
      const int sj = p.seqlens[j];
      rank += (sj > sl || (sj == sl && j < i)) ? 1 : 0;
    }
    const int tpb = kBlockM >> kGroupShift;
    t[rank] = i;
    t[kMaxBatch + rank] = (p.cu_seqlens_q[i + 1] - p.cu_seqlens_q[i] + tpb - 1) / tpb;
  }
  __syncthreads();
  if (i == 0) {
    int acc = 0;
    for (int r = 0; r < p.batch; ++r) {
      t[2 * kMaxBatch + r] = acc;
      acc += t[kMaxBatch + r] * (p.num_heads >> kGroupShift) * (kSplit ? p.splits : 1);
    }
    t[2 * kMaxBatch + p.batch] = acc;
  }
  __syncthreads();
  return Table{t, t + 2 * kMaxBatch, t + kMaxBatch};
}

template <bool kSplit>
SGL_DEVICE bool decode_item(const Params& p, const Table& tb, int k, Item& it) {
  if (k >= tb.first[p.batch]) return false;
  int lo = 0, hi = p.batch - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (tb.first[mid] <= k)
      lo = mid;
    else
      hi = mid - 1;
  }
  const auto bc = [](int v) { return __shfl_sync(~0u, v, 0); };
  const int kv_heads = p.num_heads >> kGroupShift, tpb = kBlockM >> kGroupShift, local = bc(k - tb.first[lo]);
  it.b = bc(tb.order[lo]);
  const int splits = kSplit ? p.splits : 1;
  it.piece = local % splits;
  it.kh = local / splits % kv_heads;
  const int start = (bc(tb.blocks[lo]) - 1 - local / splits / kv_heads) * tpb, q0 = bc(p.cu_seqlens_q[it.b]);
  const int qlen = bc(p.cu_seqlens_q[it.b + 1]) - q0, p_first = bc(p.seqlens[it.b]) - qlen + start;
  it.tokens = min(tpb, qlen - start);
  it.rows = it.tokens << kGroupShift;
  it.q_begin = q0 + start;
  it.kend = p_first + it.tokens - 1;
  it.lo = p.window_left >= 0 ? max(0, p_first - p.window_left) : 0;
  const int tiles = (it.kend - it.lo) / kBlockN + 1, per = tiles / splits, extra = tiles % splits;
  it.ktop = it.kend - kBlockN * (it.piece * per + min(it.piece, extra));
  it.num_tiles = per + (it.piece < extra ? 1 : 0);
  return true;
}

SGL_DEVICE int item_of(int r) {
  const int g = int(gridDim.x), b = int(blockIdx.x);
  return r * g + ((r & 1) ? g - 1 - b : b);
}

SGL_DEVICE uint32_t sw64(uint32_t row, uint32_t chunk) {
  return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}

SGL_DEVICE uint32_t desc_lo(uint32_t smem_addr) {
  return (smem_addr >> 4) | (1u << 16);
}

SGL_DEVICE uint64_t make_desc(uint32_t lo, uint32_t hi) {
  return (uint64_t(hi) << 32) | lo;
}

SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

SGL_DEVICE void mbar_expect(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}

SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred done;\nWAIT:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra.uni WAIT;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

template <int kN = 256>
SGL_DEVICE void bar_sync(uint32_t id) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(kN) : "memory");
}

SGL_DEVICE void bar_arrive(uint32_t id) {
  asm volatile("bar.arrive %0, 256;" ::"r"(id) : "memory");
}

SGL_DEVICE uint64_t row_addr(const uint8_t* base, uint32_t row, uint32_t stride) {
  uint64_t a;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(row), "r"(stride), "l"(reinterpret_cast<uint64_t>(base)));
  return a;
}

SGL_DEVICE void cp_async16_row(uint32_t dst, uint64_t src, int slot) {
  asm volatile(
      "{\n.reg .pred skip;\nsetp.lt.s32 skip, %2, 0;\ncp.async.cg.shared.global [%0], [%1], 16, skip;\n}\n" ::"r"(dst),
      "l"(src),
      "r"(slot)
      : "memory");
}

SGL_DEVICE void tma_rows(uint32_t dst, const CUtensorMap* map, int head, int row, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
      "[%5];"
      :
      : "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(0), "r"(head), "r"(row), "r"(bar)
      : "memory");
}

#define PF8_D8(c, i) c(d[i]), c(d[i + 1]), c(d[i + 2]), c(d[i + 3]), c(d[i + 4]), c(d[i + 5]), c(d[i + 6]), c(d[i + 7])
#define PF8_D32(c) PF8_D8(c, 0), PF8_D8(c, 8), PF8_D8(c, 16), PF8_D8(c, 24)
#define PF8_D64(c) PF8_D32(c), PF8_D8(c, 32), PF8_D8(c, 40), PF8_D8(c, 48), PF8_D8(c, 56)
#define PF8_A4 "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])
#define PF8_R(t) "%" #t "0, %" #t "1, %" #t "2, %" #t "3, %" #t "4, %" #t "5, %" #t "6, %" #t "7, %" #t "8, %" #t "9, "
#define PF8_REGS32 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, " PF8_R(1) PF8_R(2) "%30, %31"
#define PF8_REGS64 PF8_REGS32 ", %32, %33, %34, %35, %36, %37, %38, %39, " PF8_R(4) PF8_R(5) "%60, %61, %62, %63}, "
#define PF8_QK(sd) \
  "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " PF8_REGS64 "{%64, %65, %66, %67}, %68, " #sd ", 1, 1;\n"

SGL_DEVICE void wgmma_qk_first(float* d, const uint32_t* a, uint64_t desc_b) {
  asm volatile(PF8_QK(0) : PF8_D64("=f") : PF8_A4, "l"(desc_b));
}

SGL_DEVICE void wgmma_qk_next(float* d, const uint32_t* a, uint64_t desc_b) {
  asm volatile(PF8_QK(1) : PF8_D64("+f") : PF8_A4, "l"(desc_b));
}

SGL_DEVICE void wgmma_pv(float* d, const uint32_t* a, uint64_t desc_b, int accumulate) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " PF8_REGS32 "}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : PF8_D32("+f")
      : PF8_A4, "l"(desc_b), "r"(accumulate));
}

#undef PF8_D8
#undef PF8_D32
#undef PF8_D64
#undef PF8_A4
#undef PF8_R
#undef PF8_REGS32
#undef PF8_REGS64
#undef PF8_QK

SGL_DEVICE uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t(hi) << 16) | lo;
}

/// V^T of a V tile into vt; in place: every warp's loads, then (after bar) the stores, then (kFence) the proxy fence.
template <bool kInPlace, bool kFence = true>
SGL_DEVICE void transpose_v(uint32_t v, uint32_t vt, int warp, int lane, uint32_t bar = 0) {
  const int dq = lane / 4, rr = lane % 8, mi = lane / 8;
  const uint32_t xsel = dq < 4 ? 0x6420u : 0x7531u, ysel = dq < 4 ? 0x7531u : 0x6420u;
  const uint32_t dim_off = 2 * rr + ((mi & 1) ? (rr < 4) : (rr >= 4)), hs = 2 * warp + (mi >> 1);
  const uint32_t src = v + (32 * warp + lane) * 64;
  uint32_t r[4][4];
  const auto load = [&](int gd) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[gd][0]), "=r"(r[gd][1]), "=r"(r[gd][2]), "=r"(r[gd][3])
                 : "r"(src + ((gd ^ ((lane >> 1) & 3)) << 4))
                 : "memory");
  };
  const auto store = [&](int gd) {
    const uint32_t dim = 16 * gd + dim_off;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(
                     vt + dim * 128 + ((hs ^ (dim & 7)) << 4)),
                 "r"(__byte_perm(r[gd][0], r[gd][1], xsel)),
                 "r"(__byte_perm(r[gd][0], r[gd][1], ysel)),
                 "r"(__byte_perm(r[gd][2], r[gd][3], xsel)),
                 "r"(__byte_perm(r[gd][2], r[gd][3], ysel))
                 : "memory");
  };
#pragma unroll
  for (int gd = 0; gd < 4; ++gd) {
    load(gd);
    if (!kInPlace) store(gd);
  }
  if (!kInPlace) return;
  bar_sync<128>(bar);
#pragma unroll
  for (int gd = 0; gd < 4; ++gd)
    store(gd);
  if (kFence) fence_async_shared();
}

SGL_DEVICE void finish_tile(uint32_t base, uint32_t stage, uint32_t phase, int warp, int lane) {
  __syncwarp();
  mbar_wait(base + kBarOffset + 8 * (2 * kStages + stage), phase);
  const uint32_t tile = base + stage * kStageBytes;
  transpose_v<false>(tile + kTileBytes, tile + 2 * kTileBytes, warp, lane);
  fence_async_shared();
  mbar_arrive(base + kBarOffset + 8 * stage);
}

template <bool kSplit>
SGL_DEVICE void producer(const Params& p, uint32_t base, const Table& tb) {
  const uint32_t bar_empty = base + kBarOffset + 8 * kStages, bar_tma = bar_empty + 8 * kStages;
  const uint32_t bar_qempty = bar_tma + 8 * kStages;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, chunk = lane % 4;
  const uint32_t lane_off = warp * 32 * 64 + (lane / 4) * 64 + ((chunk ^ ((lane >> 3) & 3)) << 4);
  const uint32_t row_stride = uint32_t(p.kv_row_stride);
  uint32_t stage = 0, phase = 0, prev_stage = 0, prev_phase = 0;
  bool pending = false;
  int count = 0;
  for (int r = 0;; ++r) {
    Item it;
    if (!decode_item<kSplit>(p, tb, item_of(r), it)) break;
    if (kSplit && it.num_tiles == 0) continue;
    const int qb = count & 1;
    mbar_wait(bar_qempty + 8 * qb, ((count >> 1) & 1) ^ 1);
    const uint8_t* qsrc = p.q + int64_t(it.kh * kGroup) * kHeadDim + 16 * chunk;
#pragma unroll
    for (int i = 0; i < kBlockM / 32; ++i) {
      const int row = 32 * i + 8 * warp + lane / 4;
      const bool valid = row < it.rows;
      const int64_t tok = valid ? row >> kGroupShift : 0, head = valid ? row & (kGroup - 1) : 0;
      cp_async16_zfill(
          base + kQOffset + qb * kQBytes + sw64(row, chunk),
          qsrc + (it.q_begin + tok) * p.q_token_stride + head * kHeadDim,
          valid);
    }
    const uint8_t* kbase = p.k_cache + it.kh * kHeadDim + 16 * chunk;
    const uint8_t* vbase = p.v_cache + it.kh * kHeadDim + 16 * chunk;
    int key = it.ktop - (kBlockN - 1) + 32 * warp + lane;
    const int* pk = p.page_table + int64_t(it.b) * p.page_stride + key;
    int next = key >= it.lo ? __ldg(pk) : -1;
    for (int t = 0; t < it.num_tiles; ++t) {
      const int slot = next;
      key -= kBlockN;
      pk -= kBlockN;
      if (t + 1 < it.num_tiles) next = key >= it.lo ? __ldg(pk) : -1;
      mbar_wait(bar_empty + 8 * stage, phase ^ 1);
      const uint32_t dst = base + stage * kStageBytes + lane_off;
      const int slot0 = __shfl_sync(~0u, slot, 0);
      if (__all_sync(~0u, slot0 >= 0 && slot == slot0 + lane)) {
        if (lane == 0) {
          const uint32_t rows = base + stage * kStageBytes + warp * 32 * 64;
          mbar_expect(bar_tma + 8 * stage, 2 * 32 * kHeadDim);
          tma_rows(rows, &p.k_map, it.kh, slot0, bar_tma + 8 * stage);
          tma_rows(rows + kTileBytes, &p.v_map, it.kh, slot0, bar_tma + 8 * stage);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int sl = __shfl_sync(~0u, slot, 8 * i + lane / 4);
          const uint32_t row = uint32_t(max(sl, 0));
          cp_async16_row(dst + 512 * i, row_addr(kbase, row, row_stride), sl);
          cp_async16_row(dst + kTileBytes + 512 * i, row_addr(vbase, row, row_stride), sl);
        }
        if (lane == 0) mbar_arrive(bar_tma + 8 * stage);
      }
      cp_async_commit();
      if (pending) {
        cp_async_wait<1>();
        finish_tile(base, prev_stage, prev_phase, warp, lane);
      }
      pending = true;
      prev_stage = stage;
      prev_phase = phase;
      if (++stage == kStages) stage = 0, phase ^= 1;
    }
    ++count;
  }
  if (pending) {
    cp_async_wait<0>();
    finish_tile(base, prev_stage, prev_phase, warp, lane);
  }
}

template <bool kLo, int kHi = kAcc / 4>
SGL_DEVICE void mask_tile(float (&s)[kAcc], int c, int lo0, int hi0, int lo1, int hi1) {
#pragma unroll
  for (int j = 0; j < kAcc / 4; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int n = 8 * j + 2 * c + e;
      const bool hi = j >= kAcc / 4 - kHi;
      if ((kLo && n < lo0) || (hi && n > hi0)) s[4 * j + e] = -INFINITY;
      if ((kLo && n < lo1) || (hi && n > hi1)) s[4 * j + 2 + e] = -INFINITY;
    }
  }
}

SGL_DEVICE void row_max(const float (&s)[kAcc], float& m0, float& m1) {
  float a0 = m0, b0 = s[1], a1 = m1, b1 = s[3];
#pragma unroll
  for (int j = 0; j < kAcc / 4; ++j) {
    a0 = fmaxf(a0, s[4 * j]);
    a1 = fmaxf(a1, s[4 * j + 2]);
    if (j > 0) {
      b0 = fmaxf(b0, s[4 * j + 1]);
      b1 = fmaxf(b1, s[4 * j + 3]);
    }
  }
  m0 = fmaxf(a0, b0);
  m1 = fmaxf(a1, b1);
#pragma unroll
  for (int x = 1; x <= 2; x *= 2) {
    m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, x));
    m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, x));
  }
}

SGL_DEVICE void row_max_bits(const float (&s)[kAcc], float& m0, float& m1) {
  const auto b = [&](int i) { return __float_as_int(s[i]); };
  int a0 = __vimax3_s32(b(0), b(1), b(4)), a1 = __vimax3_s32(b(5), b(8), b(9));
  int c0 = __vimax3_s32(b(2), b(3), b(6)), c1 = __vimax3_s32(b(7), b(10), b(11));
#pragma unroll
  for (int j = 3; j < kAcc / 4; ++j) {
    if (j & 1) {
      a1 = __vimax3_s32(a1, b(4 * j), b(4 * j + 1));
      c1 = __vimax3_s32(c1, b(4 * j + 2), b(4 * j + 3));
    } else {
      a0 = __vimax3_s32(a0, b(4 * j), b(4 * j + 1));
      c0 = __vimax3_s32(c0, b(4 * j + 2), b(4 * j + 3));
    }
  }
  int x0 = max(a0, a1), x1 = max(c0, c1);
#pragma unroll
  for (int x = 1; x <= 2; x *= 2) {
    x0 = max(x0, __shfl_xor_sync(~0u, x0, x));
    x1 = max(x1, __shfl_xor_sync(~0u, x1, x));
  }
  m0 = fmaxf(m0, __int_as_float(x0));
  m1 = fmaxf(m1, __int_as_float(x1));
}

SGL_DEVICE float max_offset(float m, float scale) {
  return m == -INFINITY ? 0.f : m * scale - kMaxOffset;
}

SGL_DEVICE void sum_rows(float& l0, float& l1) {
#pragma unroll
  for (int x = 1; x <= 2; x *= 2) {
    l0 += __shfl_xor_sync(~0u, l0, x);
    l1 += __shfl_xor_sync(~0u, l1, x);
  }
}

SGL_DEVICE float inv_sum(float l) {
  return (l == 0.f || l != l) ? 0.f : 1.f / l;
}

template <int kLanes, int N>
SGL_DEVICE float row_ss(const __nv_bfloat162 (&y)[N], uint32_t mask) {
  constexpr int kF = 32 / N / kLanes, kW = 32 / N;
  const int first = threadIdx.x % kW & -kF;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kF; ++i)
#pragma unroll
    for (int k = 0; k < N; ++k) {
      const float2 a = __bfloat1622float2(__shfl_sync(mask, y[k], first + i, kW));
      s = fmaf(a.y, a.y, fmaf(a.x, a.x, s));
    }
#pragma unroll
  for (int m = kLanes / 2; m > 0; m >>= 1)
    s += __shfl_xor_sync(mask, s, m * kF, kW);
  return s;
}

SGL_DEVICE void store_o(const float (&o)[32], bf16_t* out0, bf16_t* out1, float inv0, float inv1, bool ok0, bool ok1) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (ok0)
      *reinterpret_cast<__nv_bfloat162*>(out0 + 8 * j) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
    if (ok1)
      *reinterpret_cast<__nv_bfloat162*>(out1 + 8 * j) =
          __floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
  }
}

SGL_DEVICE void rescale(float (&o)[32], float& l0, float& l1, float alpha0, float alpha1) {
  l0 *= alpha0;
  l1 *= alpha1;
#pragma unroll
  for (int i = 0; i < 32; ++i)
    o[i] *= i & 2 ? alpha1 : alpha0;
}

SGL_DEVICE void hand_on(uint32_t turn_next, const float (&a)[4], uint32_t opaque_zero) {
  bar_arrive(
      turn_next +
      ((__float_as_uint(a[0]) | __float_as_uint(a[1]) | __float_as_uint(a[2]) | __float_as_uint(a[3])) & opaque_zero));
}

template <int kHand>
SGL_DEVICE void softmax_turn(
    float (&s)[kAcc],
    uint32_t (&pr)[kFrag],
    float m0,
    float m1,
    float scale,
    float& l0,
    float& l1,
    uint32_t turn_mine,
    uint32_t turn_next,
    uint32_t opaque_zero) {
  float ms0 = max_offset(m0, scale), ms1 = max_offset(m1, scale);
  uint32_t z;
  if constexpr (kHand >= 0) {
    bar_sync(turn_mine);
    uint64_t clk;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(clk)::"memory");
    z = uint32_t(clk) & opaque_zero;
  } else {
    uint32_t clk;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(clk)::"memory");
    asm volatile("and.b32 %0, %1, %2;" : "=r"(z) : "r"(clk), "r"(opaque_zero));
  }
  ms0 = __uint_as_float(__float_as_uint(ms0) | z);
  ms1 = __uint_as_float(__float_as_uint(ms1) | z);
  float a[4] = {};
#pragma unroll
  for (int j = 0; j < kAcc / 4; ++j) {
    if (j == kHand) hand_on(turn_next, a, opaque_zero);
    float* x = s + 4 * j;
#pragma unroll
    for (int e = 0; e < 4; ++e)
      x[e] = ex2(fmaf(x[e], scale, e < 2 ? -ms0 : -ms1));
#pragma unroll
    for (int e = 0; e < 4; ++e)
      a[e] += x[e];
#pragma unroll
    for (int i = 0; i < 4 && j % 4 == 3; ++i) {
      const float* y = s + 16 * (j / 4) + 8 * (i / 2) + 2 * (i % 2);
      pr[j - 3 + i] = pack_e4m3x4(y[0], y[1], y[4], y[5]);
    }
  }
  l0 += a[0] + a[1];
  l1 += a[2] + a[3];
}

SGL_DEVICE void load_q_frags(uint32_t (&qf)[8], uint32_t q_tile, int u) {
  const int lane = u % 32, m = lane / 8;
  const uint32_t row = 16 * (u / 32) + 8 * (m & 1) + lane % 8;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(qf[4 * kk]), "=r"(qf[4 * kk + 1]), "=r"(qf[4 * kk + 2]), "=r"(qf[4 * kk + 3])
                 : "r"(q_tile + sw64(row, 2 * kk + (m >> 1)))
                 : "memory");
}

SGL_DEVICE void issue_qk(float (&s)[kAcc], const uint32_t (&qf)[8], uint32_t k_lo) {
  wgmma_fence();
  wgmma_qk_first(s, qf, make_desc(k_lo, kSw64DescHi));
  wgmma_qk_next(s, qf + 4, make_desc(k_lo + 2, kSw64DescHi));
  wgmma_commit();
  fence_regs(s);
}

SGL_DEVICE void issue_pv(float (&o)[32], uint32_t (&pr)[kFrag], uint32_t v_lo, bool accumulate) {
  fence_regs(pr);
  fence_regs(o);
  wgmma_fence();
#pragma unroll
  for (int ks = 0; ks < kFrag / 4; ++ks)
    wgmma_pv(o, pr + 4 * ks, make_desc(v_lo + 2 * ks, kSw128DescHi), accumulate || ks > 0);
  wgmma_commit();
  fence_regs(o);
  fence_regs(pr);
}

#define MASK_TILE(k) mask_tile<k>(sc, c, lo0 - key0, pos0 - key0, lo1 - key0, pos1 - key0)

template <bool kSplit, bool kTmaO>
SGL_DEVICE void consumer(const Params& p, uint32_t base, int cw, const Table& tb) {
  const uint32_t bar_full = base + kBarOffset, bar_empty = bar_full + 8 * kStages;
  const uint32_t bar_qempty = bar_empty + 16 * kStages;
  const int u = threadIdx.x - 128 * (1 + cw), lane = u % 32, c = lane % 4, row0 = 64 * cw + 16 * (u / 32) + lane / 4;
  const int tok0 = row0 >> kGroupShift, tok1 = (row0 + 8) >> kGroupShift;
  const int head0 = row0 & (kGroup - 1), head1 = (row0 + 8) & (kGroup - 1);
  constexpr uint32_t kStageDesc = kStageBytes >> 4, kVtDesc = (2 * kTileBytes) >> 4;
  const float scale = p.scale_log2;
  const uint32_t k_lo0 = desc_lo(base), zero = uint32_t(lane) & p.opaque_zero;
  uint32_t g = 0;
  int count = 0;
  for (int r = 0;; ++r) {
    Item it;
    if (!decode_item<kSplit>(p, tb, item_of(r), it)) break;
    const auto part = [&](int tok, int head) {
      return (int64_t(it.piece) * p.tokens + it.q_begin + tok) * p.num_heads + it.kh * kGroup + head;
    };
    if (kSplit && it.num_tiles == 0) {
      if (c == 0 && row0 < it.rows) p.part_ml[part(tok0, head0)] = {-INFINITY, 0.f};
      if (c == 0 && row0 + 8 < it.rows) p.part_ml[part(tok1, head1)] = {-INFINITY, 0.f};
      continue;
    }
    if (64 * cw >= it.rows) {
      for (int t = 0; t < it.num_tiles; ++t, ++g) {
        mbar_wait(bar_full + 8 * (g % kStages), (g / kStages) & 1);  // in step: its arrivals stay in this phase
        if (lane == 0) mbar_arrive(bar_empty + 8 * (g % kStages));
      }
      mbar_arrive(bar_qempty + 8 * (count & 1));
      ++count;
      continue;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, sc[kAcc], o[32];
    uint32_t pr[kFrag], qf[8];
    const int pos0 = it.kend - (it.tokens - 1) + tok0, pos1 = it.kend - (it.tokens - 1) + tok1;
    const int lo0 = p.window_left >= 0 ? max(0, pos0 - p.window_left) : 0;
    const int lo1 = p.window_left >= 0 ? max(0, pos1 - p.window_left) : 0;
    const int lo_max = p.window_left >= 0 ? max(0, it.kend - p.window_left) : 0;
    uint32_t stage = g % kStages;
    mbar_wait(bar_full + 8 * stage, (g / kStages) & 1);
    load_q_frags(qf, base + kQOffset + (count & 1) * kQBytes + cw * 64 * kHeadDim, u);
    fence_regs(qf);
    issue_qk(sc, qf, k_lo0 + stage * kStageDesc);
    wgmma_wait<0>();
    fence_regs(sc);
    int key0 = it.ktop - (kBlockN - 1);
    if (key0 < lo_max)
      MASK_TILE(true);
    else
      MASK_TILE(false);
    row_max(sc, m0, m1);
    softmax_turn<-1>(sc, pr, m0, m1, scale, l0, l1, 0, 0, zero);
    for (int t = 1; t < it.num_tiles; ++t) {
      const uint32_t prev = stage;
      ++g;
      stage = g % kStages;
      mbar_wait(bar_full + 8 * stage, (g / kStages) & 1);
      issue_qk(sc, qf, k_lo0 + stage * kStageDesc);
      issue_pv(o, pr, k_lo0 + prev * kStageDesc + kVtDesc, t > 1);
      wgmma_wait<1>();
      fence_regs(sc);
      key0 -= kBlockN;
      if (key0 < lo_max || key0 + kBlockN - 1 > it.kend - it.tokens + 1) MASK_TILE(true);
      const float m_old0 = m0, m_old1 = m1;
      if (__any_sync(~0u, (m0 < 0.f) | (m1 < 0.f)))
        row_max(sc, m0, m1);
      else
        row_max_bits(sc, m0, m1);
      const bool raised = __any_sync(~0u, m0 != m_old0 || m1 != m_old1);
      wgmma_wait<0>();
      fence_regs(o);
      fence_regs(pr);
      if (lane == 0) mbar_arrive(bar_empty + 8 * prev);
      if (raised) {
        rescale(o, l0, l1, ex2((m_old0 - m0) * scale), ex2((m_old1 - m1) * scale));
      }
      softmax_turn<-1>(sc, pr, m0, m1, scale, l0, l1, 0, 0, zero);
    }
    issue_pv(o, pr, k_lo0 + stage * kStageDesc + kVtDesc, it.num_tiles > 1);
    wgmma_wait<0>();
    fence_regs(o);
    if (lane == 0) mbar_arrive(bar_empty + 8 * stage);
    mbar_arrive(bar_qempty + 8 * (count & 1));
    ++g;
    ++count;
    sum_rows(l0, l1);
    const int64_t hq = it.kh * kGroup;
    if constexpr (kSplit) {
      const int64_t r0 = part(tok0, head0), r1 = part(tok1, head1);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (row0 < it.rows)
          *reinterpret_cast<float2*>(p.part_o + r0 * kHeadDim + 8 * j + 2 * c) = {o[4 * j], o[4 * j + 1]};
        if (row0 + 8 < it.rows)
          *reinterpret_cast<float2*>(p.part_o + r1 * kHeadDim + 8 * j + 2 * c) = {o[4 * j + 2], o[4 * j + 3]};
      }
      if (c == 0 && row0 < it.rows) p.part_ml[r0] = {m0 == -INFINITY ? -INFINITY : m0 * scale, l0};
      if (c == 0 && row0 + 8 < it.rows) p.part_ml[r1] = {m1 == -INFINITY ? -INFINITY : m1 * scale, l1};
      continue;
    }
    const float inv0 = inv_sum(l0), inv1 = inv_sum(l1);
    if (kTmaO && it.tokens >= 8 * cw + 8) {
      const uint32_t tile = base + kOOffset + cw * 8192, r = row0 - 64 * cw;
      if (u == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      bar_sync<128>(1 + cw);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const __nv_bfloat162 x = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
        const __nv_bfloat162 y = __floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
        asm volatile(
            "st.shared.b32 [%0], %1;\nst.shared.b32 [%0 + 1024], %2;" ::"r"(
                tile + r * 128 + ((j ^ (r & 7)) << 4) + 4 * c),
            "r"(*reinterpret_cast<const uint32_t*>(&x)),
            "r"(*reinterpret_cast<const uint32_t*>(&y)));
      }
      fence_async_shared();
      bar_sync<128>(1 + cw);
      if (u == 0)
        asm volatile(
            "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];\n"
            "cp.async.bulk.commit_group;" ::"l"(&p.o_map),
            "r"(0),
            "r"(int(hq)),
            "r"(it.q_begin + 8 * cw),
            "r"(tile)
            : "memory");
      continue;
    }
    bf16_t* out0 = p.out + (it.q_begin + tok0) * p.out_token_stride + (hq + head0) * kHeadDim + 2 * c;
    bf16_t* out1 = p.out + (it.q_begin + tok1) * p.out_token_stride + (hq + head1) * kHeadDim + 2 * c;
    store_o(o, out0, out1, inv0, inv1, row0 < it.rows, row0 + 8 < it.rows);
  }
  if (kTmaO && u == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

template <bool kSplit, bool kTmaO = false>
__global__ void __launch_bounds__(kThreads, 1) prefill_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t base = uint32_t(__cvta_generic_to_shared(smem));
  if (threadIdx.x == 0) {
    for (int i = 0; i < 3 * kStages + 2; ++i) {
      const int n = i < kStages ? 128 : i < 2 * kStages ? 12 : i < 3 * kStages ? 4 : 384;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(base + kBarOffset + 8 * i), "r"(n) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const Table tb = build_table<kSplit>(p, reinterpret_cast<int*>(smem + kTableOffset));
  const int wg = __shfl_sync(~0u, threadIdx.x / 128, 0);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    producer<kSplit>(p, base, tb);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
    consumer<kSplit, kTmaO>(p, base, wg - 1, tb);
  }
}

__global__ void __launch_bounds__(256) combine_kernel(const __grid_constant__ Params p) {
  const int64_t rows = int64_t(p.tokens) * p.num_heads, row = int64_t(blockIdx.x) * 16 + threadIdx.x / 16;
  const int d = threadIdx.x % 16 * 4;
  if (row >= rows) return;
  PDLWaitPrimary<true>();
  const int64_t tok = row / p.num_heads;
  const int splits = tok >= p.cu_seqlens_q[0] && tok < p.cu_seqlens_q[p.batch] ? p.splits : 0;
  float big = -INFINITY, sum = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = 0; s < splits; ++s)
    big = fmaxf(big, p.part_ml[s * rows + row].x);
  for (int s = 0; s < splits; ++s) {
    const float2 ml = p.part_ml[s * rows + row];
    if (ml.x == -INFINITY) continue;
    const float w = ex2(ml.x - big);
    const float4 x = *reinterpret_cast<const float4*>(p.part_o + (s * rows + row) * kHeadDim + d);
    sum += w * ml.y;
    acc.x += w * x.x;
    acc.y += w * x.y;
    acc.z += w * x.z;
    acc.w += w * x.w;
  }
  const bool any = sum > 0.f;
  bf16_t* dst = p.out + tok * p.out_token_stride + row % p.num_heads * kHeadDim + d;
  *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(any ? acc.x / sum : 0.f, any ? acc.y / sum : 0.f);
  *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(any ? acc.z / sum : 0.f, any ? acc.w / sum : 0.f);
}

constexpr int kDecStages = 6, kDecThreads = 384, kDecRows = 64, kDecMaxQ = 8, kDecHandOff = 14;
constexpr uint32_t kDecProdBar = 1, kDecTurnBar = 2;
constexpr int kDecHeadBytes = kBlockN * kHeadDim, kDecStageBytes = 4 * kDecHeadBytes;
constexpr int kDecQBytes = 2 * kDecRows * kHeadDim, kDecQOffset = kDecStages * kDecStageBytes;
constexpr int kDecBarOffset = kDecQOffset + 2 * kDecQBytes, kDecFirstOffset = kDecBarOffset + (3 * kDecStages + 2) * 8;
constexpr int kDecSmemBytes = kDecFirstOffset + (kMaxBatch + 1) * 4;

struct DecParams {
  const uint8_t* __restrict__ q;
  const uint8_t* __restrict__ k_cache;
  const uint8_t* __restrict__ v_cache;
  const int* __restrict__ page_table;
  const int* __restrict__ seqlens;
  const int* __restrict__ cu_seqlens_q;
  bf16_t* __restrict__ out;
  float* __restrict__ part_o;
  float2* __restrict__ part_ml;
  int64_t page_stride;
  float scale_log2;
  int window_left, batch, num_ctas;
  uint32_t opaque_zero;
  CUtensorMap k_map, v_map;
  const bf16_t* __restrict__ gate;
  int64_t gate_stride;
  float gate_eps;
  int gate_lanes;
};

SGL_DEVICE void dec_table(const DecParams& p, int* first) {
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int base = 0;
    for (int b0 = 0; b0 < p.batch; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < p.batch) {
        const int qlen = p.cu_seqlens_q[b + 1] - p.cu_seqlens_q[b], keys = p.seqlens[b];
        const int lo = p.window_left >= 0 ? max(0, keys - qlen - p.window_left) : 0;
        n = qlen > 0 && keys > lo ? (keys - lo + kBlockN - 1) / kBlockN : 0;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(~0u, incl, o);
        if (lane >= o) incl += y;
      }
      if (b < p.batch) first[b] = base + incl - n;
      base += __shfl_sync(~0u, incl, 31);
    }
    if (lane == 0) first[p.batch] = base;
  }
  __syncthreads();
}

struct DecSeg {
  int b, j0, j1, slot;
  bool more;
};

template <class F>
SGL_DEVICE void dec_segments(const DecParams& p, const int* first, F&& visit) {
  const int64_t total = first[p.batch], grid = gridDim.x, c = blockIdx.x;
  const int lo = int(c * total / grid), hi = int((c + 1) * total / grid);
  if (lo >= hi) return;
  int b = 0, top = p.batch - 1;
  while (b < top) {
    const int mid = (b + top + 1) >> 1;
    if (first[mid] <= lo)
      b = mid;
    else
      top = mid - 1;
  }
  for (; b < p.batch && first[b] < hi; ++b) {
    const int t0 = first[b], t1 = first[b + 1], j0 = max(lo, t0) - t0, j1 = min(hi, t1) - t0;
    if (j0 < j1) visit(DecSeg{b, j0, j1, (j0 == 0 && j1 == t1 - t0 && !p.gate_lanes) ? -1 : int(c) + b, t1 < hi});
  }
}

SGL_DEVICE void dec_finish(uint32_t base, uint32_t stage, uint32_t phase, int warp, int lane) {
  mbar_wait(base + kDecBarOffset + 8 * (2 * kDecStages + 2 + stage), phase);
  bar_sync<128>(kDecProdBar);
  const uint32_t tile = base + stage * kDecStageBytes;
  // Disjoint tiles, no barrier between; one proxy fence orders this thread's K copies and V^T before its arrive.
  transpose_v<true, false>(tile + 2 * kDecHeadBytes, tile + 2 * kDecHeadBytes, warp, lane, kDecProdBar);
  transpose_v<true>(tile + 3 * kDecHeadBytes, tile + 3 * kDecHeadBytes, warp, lane, kDecProdBar);
  mbar_arrive(base + kDecBarOffset + 8 * stage);
}

SGL_DEVICE void dec_producer(const DecParams& p, uint32_t base, const int* first) {
  const uint32_t bar_full = base + kDecBarOffset, bar_empty = bar_full + 8 * kDecStages;
  const uint32_t bar_qempty = bar_empty + 8 * kDecStages, bar_tma = bar_qempty + 16;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, chunk = lane % 8;
  const uint32_t head_off = (chunk / 4) * kDecHeadBytes;
  uint32_t g = 0, prev_stage = 0;
  int count = 0;
  bool pending = false;
  PDLWaitPrimary<true>();
  dec_segments(p, first, [&](const DecSeg& s) {
    const int q0 = p.cu_seqlens_q[s.b], qlen = p.cu_seqlens_q[s.b + 1] - q0, keys = p.seqlens[s.b];
    const int lo = p.window_left >= 0 ? max(0, keys - qlen - p.window_left) : 0, qb = count & 1;
    mbar_wait(bar_qempty + 8 * qb, ((count >> 1) & 1) ^ 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = threadIdx.x + 128 * i, h = idx / 256, m = (idx / 4) % kDecRows, ch = idx % 4, t = m / 8;
      const bool valid = t < qlen;
      cp_async16_zfill(
          base + kDecQOffset + qb * kDecQBytes + h * (kDecRows * kHeadDim) + sw64(m, ch),
          p.q + (int64_t(q0 + (valid ? t : 0)) * 16 + 8 * h + m % 8) * kHeadDim + 16 * ch,
          valid);
    }
    const int* pt = p.page_table + int64_t(s.b) * p.page_stride;
    int key = keys - kBlockN * (s.j0 + 1) + 32 * warp + lane, next = key >= lo ? __ldg(pt + key) : -1;
    for (int j = s.j0; j < s.j1; ++j, ++g) {
      const int slot = next;
      key -= kBlockN;
      if (j + 1 < s.j1) next = key >= lo ? __ldg(pt + key) : -1;
      const uint32_t stage = g % kDecStages;
      mbar_wait(bar_empty + 8 * stage, ((g / kDecStages) & 1) ^ 1);
      const int slot0 = __shfl_sync(~0u, slot, 0);
      const bool tma = __all_sync(~0u, slot0 >= 0 && slot == slot0 + lane);
      if (tma && lane == 0) {
        const uint32_t rows = base + stage * kDecStageBytes + warp * 32 * kHeadDim, bar = bar_tma + 8 * stage;
        mbar_expect(bar, 4 * 32 * kHeadDim);
        for (int x = 0; x < 4; ++x)
          tma_rows(rows + x * kDecHeadBytes, x < 2 ? &p.k_map : &p.v_map, x & 1, slot0, bar);
      }
      const uint32_t dst = base + stage * kDecStageBytes + head_off;
#pragma unroll
      for (int i = 0; i < 8 && !tma; ++i) {
        const int sl = __shfl_sync(~0u, slot, 4 * i + lane / 8);
        const uint32_t row = 32 * warp + 4 * i + lane / 8, at = dst + sw64(row, chunk % 4), r = uint32_t(max(sl, 0));
        cp_async16_row(at, row_addr(p.k_cache + 16 * chunk, r, 128), sl);
        cp_async16_row(at + 2 * kDecHeadBytes, row_addr(p.v_cache + 16 * chunk, r, 128), sl);
      }
      if (!tma && lane == 0) mbar_arrive(bar_tma + 8 * stage);
      cp_async_commit();
      if (pending) {
        cp_async_wait<1>();
        dec_finish(base, prev_stage, ((g - 1) / kDecStages) & 1, warp, lane);
      }
      pending = true;
      prev_stage = stage;
    }
    ++count;
  });
  if (pending) {
    cp_async_wait<0>();
    dec_finish(base, prev_stage, ((g - 1) / kDecStages) & 1, warp, lane);
  }
}

#undef MASK_TILE
#define MASK_TILE(k) mask_tile<k, (kDecMaxQ + 7) / 8>(sc, c, lo0 - key0, pos0 - key0, lo1 - key0, pos1 - key0)

SGL_DEVICE void dec_consumer(const DecParams& p, uint32_t base, int h, const int* first) {
  const uint32_t bar_full = base + kDecBarOffset, bar_empty = bar_full + 8 * kDecStages;
  const uint32_t bar_qempty = bar_empty + 8 * kDecStages;
  const uint32_t turn_mine = kDecTurnBar + h, turn_next = kDecTurnBar + (1 - h);
  const int u = threadIdx.x - 128 * (1 + h), warp = u / 32, lane = u % 32, c = lane % 4, gi = lane / 4;
  const int t0 = 2 * warp, t1 = t0 + 1;
  const uint32_t k_lo0 = desc_lo(base + h * kDecHeadBytes), vt_lo0 = desc_lo(base + (2 + h) * kDecHeadBytes);
  constexpr uint32_t kStageDesc = kDecStageBytes >> 4;
  const float scale = p.scale_log2;
  if (h == 1) bar_arrive(kDecTurnBar);
  uint32_t g = 0;
  int count = 0;
  float sc[kAcc];
  uint32_t qf[8];
  const auto first_qk = [&] {
    const uint32_t stage = g % kDecStages;
    mbar_wait(bar_full + 8 * stage, (g / kDecStages) & 1);
    load_q_frags(qf, base + kDecQOffset + (count & 1) * kDecQBytes + h * (kDecRows * kHeadDim), u);
    fence_regs(qf);
    issue_qk(sc, qf, k_lo0 + stage * kStageDesc);
  };
  PDLWaitPrimary<true>();
  dec_segments(p, first, [&](const DecSeg& s) {
    const int q0 = p.cu_seqlens_q[s.b], qlen = p.cu_seqlens_q[s.b + 1] - q0, keys = p.seqlens[s.b];
    const int pos0 = keys - qlen + t0, pos1 = keys - qlen + t1;
    const int lo0 = p.window_left >= 0 ? max(0, pos0 - p.window_left) : 0;
    const int lo1 = p.window_left >= 0 ? max(0, pos1 - p.window_left) : 0;
    const int lo_max = p.window_left >= 0 ? max(0, keys - 1 - p.window_left) : 0;
    const bool active = t0 < qlen;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, o[32];
    uint32_t pr[kFrag];
    int key0 = keys - kBlockN * (s.j0 + 1);
    uint32_t stage = g % kDecStages;
    if (count == 0) first_qk();
    wgmma_wait<0>();
    fence_regs(sc);
    if (active) {
      if (key0 < lo_max)
        MASK_TILE(true);
      else if (key0 + kBlockN - 1 > keys - qlen)
        MASK_TILE(false);
      row_max(sc, m0, m1);
    }
    softmax_turn<kDecHandOff>(sc, pr, m0, m1, scale, l0, l1, turn_mine, turn_next, p.opaque_zero);
    for (int j = s.j0 + 1; j < s.j1; ++j) {
      const uint32_t prev = stage;
      ++g;
      key0 -= kBlockN;
      stage = g % kDecStages;
      mbar_wait(bar_full + 8 * stage, (g / kDecStages) & 1);
      issue_qk(sc, qf, k_lo0 + stage * kStageDesc);
      issue_pv(o, pr, vt_lo0 + prev * kStageDesc, j > s.j0 + 1);
      wgmma_wait<1>();
      fence_regs(sc);
      const float m_old0 = m0, m_old1 = m1;
      if (active) {
        if (key0 < lo_max)
          MASK_TILE(true);
        else if (key0 + kBlockN - 1 > keys - qlen)
          MASK_TILE(false);
        if (__any_sync(~0u, (m0 < 0.f) | (m1 < 0.f)))
          row_max(sc, m0, m1);
        else
          row_max_bits(sc, m0, m1);
      }
      const bool raised = active && __any_sync(~0u, m0 != m_old0 || m1 != m_old1);
      wgmma_wait<0>();
      fence_regs(o);
      fence_regs(pr);
      if (lane == 0) mbar_arrive(bar_empty + 8 * prev);
      if (raised) {
        rescale(o, l0, l1, ex2((m_old0 - m0) * scale), ex2((m_old1 - m1) * scale));
      }
      softmax_turn<kDecHandOff>(sc, pr, m0, m1, scale, l0, l1, turn_mine, turn_next, p.opaque_zero);
    }
    issue_pv(o, pr, vt_lo0 + stage * kStageDesc, s.j1 - s.j0 > 1);
    mbar_arrive(bar_qempty + 8 * (count & 1));
    ++g;
    ++count;
    if (s.more) {
      first_qk();
      wgmma_wait<1>();
    } else {
      wgmma_wait<0>();
    }
    fence_regs(o);
    fence_regs(pr);
    if (lane == 0) mbar_arrive(bar_empty + 8 * stage);
    sum_rows(l0, l1);
    if (!active) return;
    const bool ok1 = t1 < qlen;
    if (s.slot < 0) {
      const float inv0 = inv_sum(l0), inv1 = inv_sum(l1);
      bf16_t* out0 = p.out + (int64_t(q0 + t0) * 16 + 8 * h + gi) * kHeadDim + 2 * c;
      bf16_t* out1 = out0 + 16 * kHeadDim;
      store_o(o, out0, out1, inv0, inv1, true, ok1);
      return;
    }
    const int64_t r0 = int64_t(s.slot) * (2 * kDecRows) + kDecRows * h + 8 * t0 + gi, r1 = r0 + 8;
#pragma unroll
    for (int x = 0; x < 8; ++x) {
      *reinterpret_cast<float2*>(p.part_o + r0 * kHeadDim + 8 * x + 2 * c) = {o[4 * x], o[4 * x + 1]};
      if (ok1) *reinterpret_cast<float2*>(p.part_o + r1 * kHeadDim + 8 * x + 2 * c) = {o[4 * x + 2], o[4 * x + 3]};
    }
    if (c == 0) {
      p.part_ml[r0] = {m0 == -INFINITY ? -INFINITY : m0 * scale, l0};
      if (ok1) p.part_ml[r1] = {m1 == -INFINITY ? -INFINITY : m1 * scale, l1};
    }
  });
  wgmma_wait<0>();
}

#undef MASK_TILE

__global__ void __launch_bounds__(kDecThreads, 1) decode_kernel(const __grid_constant__ DecParams p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t base = uint32_t(__cvta_generic_to_shared(smem));
  int* first = reinterpret_cast<int*>(smem + kDecFirstOffset);
  if (threadIdx.x == 0) {
    for (int i = 0; i < 3 * kDecStages + 2; ++i) {
      const int n = i < kDecStages ? 128 : i < 2 * kDecStages ? 8 : i < 2 * kDecStages + 2 ? 256 : 4;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(base + kDecBarOffset + 8 * i), "r"(n) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  dec_table(p, first);
  const int wg = __shfl_sync(~0u, threadIdx.x / 128, 0);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 80;");
    dec_producer(p, base, first);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 208;");
    dec_consumer(p, base, wg - 1, first);
  }
  PDLTriggerSecondary<true>();
}

struct DecPieces {
  int64_t c0, b, t0, total, grid;
  int num;
  bool dense;
};

SGL_DEVICE bool dec_pieces(const DecParams& p, const int* first, int b, DecPieces& pc) {
  const int64_t t0 = first[b], t1 = first[b + 1], total = first[p.batch], grid = p.num_ctas;
  if (t1 <= t0) return false;
  const int64_t c0 = ((t0 + 1) * grid - 1) / total, c1 = (t1 * grid - 1) / total;
  if (c0 == c1 && !p.gate_lanes) return false;
  const bool dense = total >= grid;
  pc = {c0, b, t0, total, grid, int(dense ? c1 - c0 + 1 : t1 - t0), dense};
  return true;
}

SGL_DEVICE int64_t dec_slot(const DecPieces& pc, int s) {
  return (pc.dense ? pc.c0 + s : int64_t((uint32_t(pc.t0 + s + 1) * uint32_t(pc.grid) - 1u) / uint32_t(pc.total))) +
         pc.b;
}

SGL_DEVICE float warp_max(float m) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  return m;
}

template <int N>
SGL_DEVICE void fold_norm(__nv_bfloat162 (&y)[N], const DecParams& p, const bf16_t* g, uint32_t mask = ~0u) {
  if (!p.gate_lanes) return;
  const float rstd = rsqrtf((p.gate_lanes == 16 ? row_ss<16>(y, mask) : row_ss<8>(y, mask)) / kHeadDim + p.gate_eps);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float2 a = __bfloat1622float2(y[i]);
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + 2 * i));
    a.x = a.x * rstd * __fdividef(1.f, 1.f + __expf(-gv.x));
    a.y = a.y * rstd * __fdividef(1.f, 1.f + __expf(-gv.y));
    y[i] = __floats2bfloat162_rn(a.x, a.y);
  }
}

template <int kRound>
__global__ void __launch_bounds__(256) decode_combine_rows(const __grid_constant__ DecParams p) {
  __shared__ int first[kMaxBatch + 1];
  const int b = blockIdx.x, h = blockIdx.y / 8, t = blockIdx.y % 8, gi = threadIdx.x / 32, lane = threadIdx.x % 32;
  PDLTriggerSecondary<true>();
  dec_table(p, first);  // before the wait
  const int qlen = p.cu_seqlens_q[b + 1] - p.cu_seqlens_q[b];
  DecPieces pc;
  if (t >= qlen || !dec_pieces(p, first, b, pc)) {
    PDLWaitPrimary<true>();  // every CTA waits: the next kernel's wait then covers the direct rows
    return;
  }
  const int64_t row = kDecRows * h + 8 * t + gi, stride = 2 * kDecRows;
  int q0;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(q0) : "l"(p.cu_seqlens_q + b));
  PDLWaitPrimary<true>();
  float m = -INFINITY, sum = 0.f;
  float2 acc = {0.f, 0.f};
  for (int s0 = 0; s0 < pc.num; s0 += kRound) {
    const bool mine = s0 + lane < pc.num;
    const int64_t sl = mine ? dec_slot(pc, s0 + lane) : 0;
    const float2 v = mine ? p.part_ml[sl * stride + row] : make_float2(-INFINITY, 0.f);
    float2 x[kRound];
#pragma unroll
    for (int j = 0; j < kRound; ++j) {
      const int64_t sj = __shfl_sync(~0u, sl, j);
      x[j] = s0 + j < pc.num ? *reinterpret_cast<const float2*>(p.part_o + (sj * stride + row) * kHeadDim + 2 * lane)
                             : make_float2(0.f, 0.f);
    }
    if (s0 == 0) {
      m = v.x;
      for (int s = lane + 32; s < pc.num; s += 32)
        m = fmaxf(m, p.part_ml[dec_slot(pc, s) * stride + row].x);
      m = warp_max(m);
    }
    const float w_lane = v.x == -INFINITY ? 0.f : ex2(v.x - m);
#pragma unroll
    for (int j = 0; j < kRound; ++j) {
      const float w = __shfl_sync(~0u, w_lane, j), vy = __shfl_sync(~0u, v.y, j);
      sum += w * vy;
      acc.x += w * x[j].x;
      acc.y += w * x[j].y;
    }
  }
  const float inv = sum > 0.f ? 1.f / sum : 0.f;
  __nv_bfloat162 y[1] = {__floats2bfloat162_rn(acc.x * inv, acc.y * inv)};
  fold_norm(y, p, p.gate + int64_t(q0 + t) * p.gate_stride + (8 * h + gi) * kHeadDim + 2 * lane);
  *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t(q0 + t) * 16 + 8 * h + gi) * kHeadDim + 2 * lane) = y[0];
}

__global__ void __launch_bounds__(256) decode_combine_wide(const __grid_constant__ DecParams p) {
  __shared__ float4 s_acc[16][16];
  __shared__ float s_l[16];
  const int b = blockIdx.y, row = blockIdx.x, t = (row % kDecRows) / 8, lane = threadIdx.x % 32;
  const int group = threadIdx.x / 16, quad = threadIdx.x % 16;
  __shared__ int first[kMaxBatch + 1];
  PDLTriggerSecondary<true>();  // as in the rows combine
  dec_table(p, first);          // before the wait
  const int q0 = p.cu_seqlens_q[b], qlen = p.cu_seqlens_q[b + 1] - q0;
  DecPieces pc;
  if (t >= qlen || !dec_pieces(p, first, b, pc)) {
    PDLWaitPrimary<true>();
    return;
  }
  PDLWaitPrimary<true>();
  const int64_t stride = 2 * kDecRows;
  float m = -INFINITY;
  for (int s = lane; s < pc.num; s += 32)
    m = fmaxf(m, p.part_ml[dec_slot(pc, s) * stride + row].x);
  m = warp_max(m);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float l = 0.f;
  for (int s0 = group; s0 < pc.num; s0 += 64)
#pragma unroll
    for (int s = s0; s < s0 + 64; s += 16) {
      if (s >= pc.num) break;
      const int64_t sl = dec_slot(pc, s);
      const float2 v = p.part_ml[sl * stride + row];
      const float w = v.x == -INFINITY ? 0.f : ex2(v.x - m);
      const float4 x = *reinterpret_cast<const float4*>(p.part_o + (sl * stride + row) * kHeadDim + 4 * quad);
      l += w * v.y;
      acc.x += w * x.x;
      acc.y += w * x.y;
      acc.z += w * x.z;
      acc.w += w * x.w;
    }
  s_acc[group][quad] = acc;
  if (quad == 0) s_l[group] = l;
  __syncthreads();
  if (group != 0) return;
  float4 o = s_acc[0][quad];
  float lt = s_l[0];
  for (int k = 1; k < 16; ++k) {
    const float4 x = s_acc[k][quad];
    o.x += x.x;
    o.y += x.y;
    o.z += x.z;
    o.w += x.w;
    lt += s_l[k];
  }
  const float inv = lt > 0.f ? 1.f / lt : 0.f;
  const int head = 8 * (row / kDecRows) + row % 8;
  bf16_t* dst = p.out + (int64_t(q0 + t) * 16 + head) * kHeadDim + 4 * quad;
  __nv_bfloat162 y[2] = {__floats2bfloat162_rn(o.x * inv, o.y * inv), __floats2bfloat162_rn(o.z * inv, o.w * inv)};
  fold_norm(y, p, p.gate + int64_t(q0 + t) * p.gate_stride + head * kHeadDim + 4 * quad, 0xffffu);
  *reinterpret_cast<__nv_bfloat162*>(dst) = y[0];
  *reinterpret_cast<__nv_bfloat162*>(dst + 2) = y[1];
}

}  // namespace device::prefill_fp8

namespace host::prefill_fp8 {

using namespace device::prefill_fp8;
using TV = tvm::ffi::TensorView;

template <class T>
T* ptr(TV t) {
  return static_cast<T*>(t.data_ptr());
}

inline void encode_rows_map(
    CUtensorMap* map,
    void* base,
    int64_t rows,
    int64_t heads,
    int64_t row_stride,
    uint32_t w = 64,
    uint32_t bh = 1,
    uint32_t br = 32,
    CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_64B) {
  const cuuint64_t dim[3] = {w, cuuint64_t(heads), cuuint64_t(rows)}, stride[2] = {w, cuuint64_t(row_stride)};
  const cuuint32_t box[3] = {w, bh, br}, unit[3] = {1, 1, 1};
  const CUresult res = cuTensorMapEncodeTiled(
      map,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      3,
      base,
      dim,
      stride,
      box,
      unit,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      sw,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  RuntimeCheck(res == CUDA_SUCCESS, "TMA map ", int(res));
}

inline int64_t verify_tables(TV page_table, TV seqlens, TV cu_seqlens_q, SymbolicSize& PS, SymbolicDevice& dev) {
  SymbolicSize B{"batch"}, B1{"batch+1"}, P{"pages"};
  TensorMatcher({B, P}).with_strides({PS, 1}).with_dtype<int>().with_device<kDLCUDA>(dev).verify(page_table);
  TensorMatcher({B}).with_dtype<int>().with_device<kDLCUDA>(dev).verify(seqlens);
  TensorMatcher({B1}).with_dtype<int>().with_device<kDLCUDA>(dev).verify(cu_seqlens_q);
  const int64_t batch = B.unwrap();
  CHECK_HOST(B1.unwrap() == batch + 1 && batch <= kMaxBatch) << "batch";
  return batch;
}

inline void
run(TV q,
    TV k_cache,
    TV v_cache,
    TV page_table,
    TV seqlens,
    TV cu_seqlens_q,
    TV out,
    TV part_o,
    TV part_ml,
    int64_t max_seqlen_q,
    double softmax_scale,
    int64_t window_left,
    int64_t splits) {
  SymbolicSize T{"tokens"}, HQ{"heads"}, HK{"kv_heads"}, N{"cache_rows"}, QS{"q_stride"}, KS{"kv_stride"};
  SymbolicSize OS{"out_stride"}, PS{"page_stride"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  TensorMatcher({T, HQ, 64})
      .with_strides({QS, 64, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device<kDLCUDA>(dev)
      .ensure_alignment(16)
      .verify(q);
  TensorMatcher({N, HK, 64})
      .with_strides({KS, 64, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device<kDLCUDA>(dev)
      .ensure_alignment(16)
      .verify(k_cache)
      .verify(v_cache);
  const int64_t batch = verify_tables(page_table, seqlens, cu_seqlens_q, PS, dev);
  TensorMatcher({T, HQ, 64})
      .with_strides({OS, 64, 1})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(dev)
      .ensure_alignment(4)
      .verify(out);
  const int64_t heads = HQ.unwrap(), kv_heads = HK.unwrap();
  CHECK_HOST(heads == kGroup * kv_heads) << "heads";
  CHECK_HOST(N.unwrap() * KS.unwrap() < (int64_t{1} << 32)) << "KV size";
  CHECK_HOST(
      splits == 1 ||
      (part_o.numel() >= splits * T.unwrap() * heads * 64 && part_ml.numel() >= splits * T.unwrap() * heads * 2))
      << "partials";
  const int64_t items = div_ceil(max_seqlen_q, kBlockM / kGroup) * batch * kv_heads;
  if (items == 0 || T.unwrap() == 0) return;
  Params p{
      ptr<const uint8_t>(q),
      ptr<const uint8_t>(k_cache),
      ptr<const uint8_t>(v_cache),
      ptr<const int>(page_table),
      ptr<const int>(seqlens),
      ptr<const int>(cu_seqlens_q),
      ptr<bf16_t>(out),
      QS.unwrap(),
      KS.unwrap(),
      OS.unwrap(),
      PS.unwrap(),
      float(softmax_scale * 1.4426950408889634),
      int(window_left),
      int(heads),
      int(batch),
      0u,
      int(splits),
      int(T.unwrap()),
      ptr<float>(part_o),
      ptr<float2>(part_ml)};
  encode_rows_map(&p.k_map, k_cache.data_ptr(), N.unwrap(), kv_heads, KS.unwrap());
  encode_rows_map(&p.v_map, v_cache.data_ptr(), N.unwrap(), kv_heads, KS.unwrap());
  const bool tma_o =
      splits == 1 && window_left >= 0 && OS.unwrap() % 8 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0;
  if (tma_o)
    encode_rows_map(
        &p.o_map, out.data_ptr(), T.unwrap(), heads, OS.unwrap() * 2, 128, 8, 8, CU_TENSOR_MAP_SWIZZLE_128B);
  const auto device = dev.unwrap();
  const int64_t sms = runtime::get_sm_count(device.device_id);
  const auto kernel = splits > 1 ? prefill_kernel<true> : tma_o ? prefill_kernel<false, true> : prefill_kernel<false>;
  CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  LaunchKernel(dim3(uint32_t(std::min(items * splits, sms))), kThreads, device, kSmemBytes)(kernel, p);
  if (splits > 1)
    LaunchKernel(dim3(uint32_t(div_ceil(T.unwrap() * heads, 16))), 256, device).enable_pdl()(combine_kernel, p);
}

inline int64_t decode_workspace_bytes(int64_t num_ctas, int64_t batch) {
  return (num_ctas + batch) * 2 * kDecRows * (64 * 4 + 8);
}

inline void run_decode(
    TV q,
    TV k_cache,
    TV v_cache,
    TV page_table,
    TV seqlens,
    TV cu_seqlens_q,
    TV out,
    TV workspace,
    int64_t max_seqlen_q,
    double softmax_scale,
    int64_t window_left,
    tvm::ffi::Optional<TV> gate,
    double gate_eps,
    int64_t gate_tokens) {
  SymbolicSize T{"tokens"}, N{"cache_rows"}, PS{"page_stride"}, W{"workspace"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  TensorMatcher({T, 16, 64}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(q);
  TensorMatcher({N, 2, 64})
      .with_dtype<fp8_e4m3_t>()
      .with_device<kDLCUDA>(dev)
      .ensure_alignment(16)
      .verify(k_cache)
      .verify(v_cache);
  const int64_t batch = verify_tables(page_table, seqlens, cu_seqlens_q, PS, dev);
  TensorMatcher({T, 16, 64}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(4).verify(out);
  TensorMatcher({W}).with_dtype<uint8_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(workspace);
  const auto device = dev.unwrap();
  const int64_t sms = runtime::get_sm_count(device.device_id);
  CHECK_HOST(max_seqlen_q <= kDecMaxQ) << "max_seqlen_q";
  CHECK_HOST(N.unwrap() * 128 < (int64_t{1} << 32)) << "KV size";
  CHECK_HOST(W.unwrap() >= decode_workspace_bytes(sms, batch)) << "workspace";
  if (batch == 0 || T.unwrap() == 0) return;
  auto* part_o = ptr<float>(workspace);
  auto* part_ml = reinterpret_cast<float2*>(part_o + (sms + batch) * 2 * kDecRows * 64);
  const int64_t grid = window_left >= 0 ? std::min(sms, batch * div_ceil(kDecMaxQ + window_left, kBlockN)) : sms;
  DecParams p{
      ptr<const uint8_t>(q),
      ptr<const uint8_t>(k_cache),
      ptr<const uint8_t>(v_cache),
      ptr<const int>(page_table),
      ptr<const int>(seqlens),
      ptr<const int>(cu_seqlens_q),
      ptr<bf16_t>(out),
      part_o,
      part_ml,
      PS.unwrap(),
      float(softmax_scale * 1.4426950408889634),
      int(window_left),
      int(batch),
      int(grid),
      0u};
  encode_rows_map(&p.k_map, k_cache.data_ptr(), N.unwrap(), 2, 128);
  encode_rows_map(&p.v_map, v_cache.data_ptr(), N.unwrap(), 2, 128);
  if (gate.has_value()) {
    p.gate = ptr<const bf16_t>(gate.value());
    p.gate_stride = gate.value().stride(0);
    p.gate_eps = float(gate_eps);
    p.gate_lanes = gate_tokens <= sms ? 16 : 8;
  }
  CHECK_CUDA(cudaFuncSetAttribute(decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDecSmemBytes));
  LaunchKernel(dim3(uint32_t(grid)), kDecThreads, device, kDecSmemBytes).enable_pdl()(decode_kernel, p);
  if (window_left >= 0 || batch >= 8) {
    const auto rows = batch * 16 > 2 * sms ? decode_combine_rows<16> : decode_combine_rows<32>;
    LaunchKernel(dim3(uint32_t(batch), 16), 256, device).enable_pdl()(rows, p);
  } else
    LaunchKernel(dim3(uint32_t(2 * kDecRows), uint32_t(batch)), 256, device).enable_pdl()(decode_combine_wide, p);
}

}  // namespace host::prefill_fp8

}  // namespace sglang
