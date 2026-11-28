/**
 * \brief Fused NVFP4 MoE for Muse Spark prefill: W13, SiLU(gate) * up and W2 of a rank's experts in one persistent
 * sm_90a kernel, on the W4A16 expert layout (w4a16_moe.py) with Marlin's rounding points in W2.
 *
 * Adapted from https://github.com/vjeux/okc-2026 (Apache-2.0): its persistent W13/W2 work-item kernel with
 * producer and publisher warps and in-register NVFP4 decode.
 */

#pragma once

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include "mma.cuh"

namespace sglang::muse_moe {

using namespace muse_mma;
using device::ptx::to_shared;

constexpr int kHidden = 4096;  // also the intermediate size
constexpr int kRowBytes = 2 * kHidden;
constexpr int kNumKBlocks = 64;
constexpr int kCodeBytes = 128 * 64 / 2;
constexpr int kScaleBytes = 128 * 64 / 16;
constexpr int kW13Tiles = 2 * kHidden / 128;
constexpr int kW2Tiles = kHidden / 128;
// Gather's lead over W13's claims, in token tiles; arbitrary.
constexpr int kGatherAhead = 4;
constexpr int kNumThreads = 384;
constexpr int kNumSlots = 4;
constexpr int kSlotBytes = 42 * 1024;
constexpr int kStagingPitch = 256 + 16;  // W2 output row of 128 BF16, padded against bank conflicts
constexpr int kStagingBytes = 36 * 1024;
constexpr int kControlBytes = 1024;  // barriers, then item ring, then publisher queue
constexpr int kItemRingOffset = 512;
constexpr int kPubCountsOffset = 640;  // published, freed, fault, joins (both warpgroups), pushes each one joined
constexpr int kPubEntriesOffset = 768;
constexpr int kSmemBytes = kControlBytes + kNumSlots * kSlotBytes + kStagingBytes + 1024;
constexpr long long kSpinLimitNs = 4000000000ll;  // a protocol wait this long is a bug: trap, not hang

SGL_DEVICE_HOST constexpr int k_blocks_per_stage(int n) {
  return n >= 160 ? 1 : (n <= 32 ? 4 : 2);
}

enum PubKind : int { kPubW13Block = 1, kPubW2Rows = 2, kPubStop = 3 };

// Own mbarrier wrappers: unlike mbarrier.cuh's, their "memory" clobbers keep shared reads after a wait.
SGL_DEVICE void bar_init(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
SGL_DEVICE void bar_wait(uint32_t b, uint32_t par) {
  asm volatile(
      "{\n.reg .pred p;\nMOEW_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra MOEW_%=;\n}\n" ::"r"(b),
      "r"(par)
      : "memory");
}
SGL_DEVICE void bar_arrive(uint32_t b) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(b) : "memory");
}
SGL_DEVICE void bar_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(b)
               : "memory");
}
SGL_DEVICE void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
SGL_DEVICE void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
SGL_DEVICE void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
SGL_DEVICE void bulk_wait_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
SGL_DEVICE void proxy_fence_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
SGL_DEVICE unsigned long long global_timer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// A consumer warpgroup's named barrier (2 or 3): the two run skewed, joining only to push shared staging.
SGL_DEVICE void wg_sync() {
  asm volatile("bar.sync %0, 128;" ::"r"(2 + (threadIdx.x >> 8)) : "memory");
}
SGL_DEVICE int ld_acq(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(to_shared(p)) : "memory");
  return v;
}
SGL_DEVICE bool timed_out(unsigned long long t0) {
  return (long long)(global_timer_ns() - t0) > kSpinLimitNs;
}
SGL_DEVICE void st_rel(int* p, int v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(to_shared(p)), "r"(v) : "memory");
}

// Two E4M3 block scales to BF16 x 2^112: via f16x2, then (h >> 3) + 0x7000 per half re-biases the exponent (scale > 0).
SGL_DEVICE uint32_t scale2(uint32_t pair) {
  uint32_t h;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h) : "r"(pair));
  uint32_t r;
  asm("mad.hi.u32 %0, %1, 0x20000000, 0x70007000;" : "=r"(r) : "r"(h));
  return r;
}
SGL_DEVICE __nv_bfloat162 as_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}
SGL_DEVICE uint32_t as_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
// E2M1 codes to BF16 x 2^-126: sign on bit 15, magnitude on bits 8..6 of a BF16 half; m picks one of four code pairs.
SGL_DEVICE uint32_t code_pair(uint32_t q, int m) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r = __funnelshift_l(q, q, 10);
  return m == 0 ? q & M : m == 1 ? r & M : m == 2 ? (r * 8u) & M : ((q & 0x001B001Bu) * 4228u) & M;
}
SGL_DEVICE void dequant_frag(const uint4& q, uint32_t s, int j, uint32_t (&a)[4]) {
  const __nv_bfloat162 sb = as_bf162(s);
  const __nv_bfloat162 slo = __low2bfloat162(sb), shi = __high2bfloat162(sb);
  const uint32_t qg = (j >> 1) ? q.y : q.x, qu = (j >> 1) ? q.w : q.z;
  const int m = 2 * (j & 1);
  a[0] = as_u32(__hmul2(as_bf162(code_pair(qg, m)), slo));
  a[1] = as_u32(__hmul2(as_bf162(code_pair(qu, m)), shi));
  a[2] = as_u32(__hmul2(as_bf162(code_pair(qg, m + 1)), slo));
  a[3] = as_u32(__hmul2(as_bf162(code_pair(qu, m + 1)), shi));
}

SGL_DEVICE float bf16r(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}
// Marlin's rounding bf16(bf16(acc) * bf16(global scale)) of two values, packed (low = a); prepare_layer folds
// 2^14 into the global scales.
// cvt.rn.bf16x2.f32 rounds each as cvt.rn.bf16.f32 does, off the XU pipe.
SGL_DEVICE __nv_bfloat162 marlin_round2(float a, float b, float cs) {
  const float2 r = __bfloat1622float2(__floats2bfloat162_rn(a, b));
  return __floats2bfloat162_rn(r.x * cs, r.y * cs);
}
SGL_DEVICE float silu_mul(float g, float u) {
  return g / (1.0f + expf(-g)) * u;
}

template <int N>
SGL_DEVICE void mma_rs(float* d, const uint32_t (&a)[4], uint64_t desc);
// mma_rs<N>: accumulators D as %0.., then the operand numbers of a[0..3], desc and the scale-d flag.
#define MOE_MMA_RS(N, D, A0, A1, A2, A3, DESC, P, ...) \
  template <> \
  SGL_DEVICE void mma_rs<N>(float* d, const uint32_t (&a)[4], uint64_t desc) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #P ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N \
                 "k16.f32.bf16.bf16 {" D "}, {%" #A0 ",%" #A1 ",%" #A2 ",%" #A3 "}, %" #DESC ", p, 1, 1, 0;\n}\n" \
                 : __VA_ARGS__ \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)); \
  }
MOE_MMA_RS(32, MMA_D16, 16, 17, 18, 19, 20, 21, MMA_ACC16(0))
MOE_MMA_RS(64, MMA_D32, 32, 33, 34, 35, 36, 37, MMA_ACC32(0))
MOE_MMA_RS(96, MMA_D48, 48, 49, 50, 51, 52, 53, MMA_ACC32(0), MMA_ACC16(32))
MOE_MMA_RS(128, MMA_D64, 64, 65, 66, 67, 68, 69, MMA_ACC64(0))
MOE_MMA_RS(192, MMA_D96, 96, 97, 98, 99, 100, 101, MMA_ACC64(0), MMA_ACC32(64))
MOE_MMA_RS(256, MMA_D128, 128, 129, 130, 131, 132, 133, MMA_ACC64(0), MMA_ACC64(64))

struct Params {
  const uint8_t* w13_codes;
  const uint8_t* w13_scales;
  const uint8_t* w2_codes;
  const uint8_t* w2_scales;
  const float* w13_global_scales;
  const float* w2_global_scales;
  uint8_t* token_tiles;
  uint8_t* intermediate;
  __nv_bfloat16* expert_rows;
  const int4* tiles;
  const int* num_tiles;
  int* counters;
  const long long* row_dst;  // if set: per W2 output row, its destination byte address
  const long long* row_src;  // per route row, byte address of its token's input row
  int* gready;               // per token tile, its gathered rows; gready[-1] claims rows (256 per tile)
};

SGL_DEVICE uint8_t* w2_dst(const Params& P, int row) {
  return P.row_dst ? reinterpret_cast<uint8_t*>(P.row_dst[row])
                   : reinterpret_cast<uint8_t*>(P.expert_rows + (size_t)row * kHidden);
}

struct PubQ {
  int* cnt;
  int* freed;
  int* fault;
  uint8_t* ent;
};
// One of PubQ::ent's four entries, 32 B apart.
struct PubEntry {
  void* dst;
  int kind, amount, tile;
};

SGL_DEVICE void pub_wait_free(const PubQ& q) {
  const int n = q.cnt[4 + (threadIdx.x >> 8)];  // not cnt: the other warpgroup may not have pushed our last join yet
  const unsigned long long t0 = global_timer_ns();
  // A timeout only sets the flag, which the stop item traps on: an inlined trap makes the 128-wide tiles spill.
  while (ld_acq(q.freed) < n) {
    if (timed_out(t0)) {
      *reinterpret_cast<volatile int*>(q.fault) = 1;
      break;
    }
  }
}
// A consumer warpgroup's leader, its part of staging in: true for the second to arrive, which pushes.
SGL_DEVICE bool pub_join(const PubQ& q) {
  ++q.cnt[4 + (threadIdx.x >> 8)];
  int old;
  asm volatile("atom.acq_rel.cta.shared.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(to_shared(q.cnt + 3)) : "memory");
  return old & 1;
}
SGL_DEVICE void pub_push(const PubQ& q, void* dst, PubKind kind, int amount, int tile) {
  const int n = *reinterpret_cast<volatile int*>(q.cnt);
  volatile PubEntry* e = reinterpret_cast<volatile PubEntry*>(q.ent + 32 * (n & 3));
  e->dst = dst;
  e->kind = kind;
  e->amount = amount;
  e->tile = tile;
  st_rel(q.cnt, n + 1);
}

SGL_DEVICE void publisher(const Params& P, const PubQ& pub_queue, uint8_t* staging) {
  const int lane = threadIdx.x & 31;
  const uint32_t staging_addr = to_shared(staging);
  int seen = 0;
  while (true) {
    int n = 0;
    if (lane == 0) {
      const unsigned long long t0 = global_timer_ns();
      while ((n = ld_acq(pub_queue.cnt)) <= seen) {
        if (timed_out(t0)) __trap();
        __nanosleep(32);
      }
    }
    n = __shfl_sync(0xffffffffu, n, 0);
    __syncwarp();
    (void)ld_acq(pub_queue.cnt);  // acquire for the lanes that did not poll
    while (seen < n) {
      const volatile PubEntry& e = *reinterpret_cast<volatile PubEntry*>(pub_queue.ent + 32 * (seen & 3));
      uint8_t* dst = static_cast<uint8_t*>(e.dst);
      const int kind = e.kind, amount = e.amount, tile = e.tile;
      if (kind == kPubStop) {
        // W2 rows may be peers' (row_dst): complete, then order them before the caller's release.
        bulk_wait_all();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        return;
      }
      if (kind == kPubW13Block) {
        if (lane == 0) {
          bulk_s2g(dst, staging_addr, (uint32_t)amount);
          bulk_commit();
          bulk_wait_read();
        }
      } else {
        // W2 rows: dst is the column's byte offset, tile the first row.
        for (int r = lane; r < amount; r += 32)
          bulk_s2g(w2_dst(P, tile + r) + (size_t)dst, staging_addr + r * kStagingPitch, 256);
        bulk_commit();
        bulk_wait_read();
      }
      __syncwarp();
      st_rel(pub_queue.freed, seen + 1);
      if (kind == kPubW13Block && lane == 0) {
        bulk_wait_all();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        atomicAdd(P.counters + 1 + tile, 1);
      }
      ++seen;
    }
  }
}

SGL_DEVICE void stsm4t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

// One 128-wide output tile of W13 or W2 for one token tile.
struct WorkItem {
  bool is_w13;
  int expert, tile_row, real_rows, out_row, tile, n_tile, width;
};
static_assert(2 * sizeof(WorkItem) <= kPubCountsOffset - kItemRingOffset, "two item ring entries");

// Items [0, num_w13_items) are W13's, 64 n-tiles per token tile; W2's follow, 32 per token tile.
SGL_DEVICE WorkItem decode_item(const Params& P, int item, int num_w13_items) {
  const bool is_w13 = item < num_w13_items;
  const int gemm_item = is_w13 ? item : item - num_w13_items;
  const int tile = is_w13 ? (gemm_item >> 6) : (gemm_item >> 5), n_tile = is_w13 ? (gemm_item & 63) : (gemm_item & 31);
  const int4 tile_info = P.tiles[tile];
  return {is_w13, tile_info.x, tile_info.y, tile_info.z >> 16, tile_info.w, tile, n_tile, tile_info.z & 0xFFFF};
}

template <int N, int HALF>
SGL_DEVICE void
w2_half(const Params& P, const PubQ& pub_queue, const float* acc, uint8_t* staging, float cs, const WorkItem& work) {
  constexpr int NJ = (N > 128 ? (HALF ? N - 128 : 128) : N) / 8;
  // A wide tile's first half is stored by the warpgroups themselves.
  constexpr bool kDirect = N > 128 && HALF == 0;
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int nr = min(work.real_rows - HALF * 128, 8 * NJ);
  // Row addresses up front: with row_dst each is a global load, which the stores would wait on one by one.
  [[maybe_unused]] uint8_t* dst[kDirect ? 8 : 1];
  if constexpr (kDirect) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int tl = ((ctid & 127) >> 3) + 16 * i;
      dst[i] = tl < nr ? w2_dst(P, work.out_row + tl) : nullptr;
    }
  }
  if ((ctid & 127) == 0) pub_wait_free(pub_queue);
  wg_sync();
  const int mm = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int j2 = 0; j2 < (NJ + 1) / 2; ++j2) {
    // N = 8: the second token group repeats the first, into staging rows 8-15 that nothing pushes.
    const int a0 = 4 * (2 * j2 + HALF * 16), a1 = NJ > 1 ? a0 + 4 : a0;
    const int tok = 8 * (2 * j2 + (mm >> 1)) + rr;
    const uint32_t addr = to_shared(staging + tok * kStagingPitch + ((wg * 4 + w) * 16 + 8 * (mm & 1)) * 2);
    stsm4t(
        addr,
        as_u32(marlin_round2(acc[a0], acc[a0 + 1], cs)),
        as_u32(marlin_round2(acc[a0 + 2], acc[a0 + 3], cs)),
        as_u32(marlin_round2(acc[a1], acc[a1 + 1], cs)),
        as_u32(marlin_round2(acc[a1 + 2], acc[a1 + 3], cs)));
  }
  if constexpr (kDirect) {
    wg_sync();
    const int c = (ctid & 7) | (wg << 3);  // this warpgroup's half of each row
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int tl = ((ctid & 127) >> 3) + 16 * i;
      if (tl < nr)
        *reinterpret_cast<uint4*>(dst[i] + work.n_tile * 256 + c * 16) =
            *reinterpret_cast<const uint4*>(staging + tl * kStagingPitch + c * 16);
    }
    wg_sync();
    return;
  }
  proxy_fence_smem();
  wg_sync();
  if ((ctid & 127) == 0 && nr > 0 && pub_join(pub_queue))
    pub_push(pub_queue, (void*)((size_t)work.n_tile * 256), kPubW2Rows, nr, work.out_row + HALF * 128);
}

template <int N>
SGL_DEVICE void run_item(
    const Params& P,
    const PubQ& pub_queue,
    uint8_t* ring,
    uint8_t* staging,
    uint32_t bars,
    int& slot,
    uint32_t& phase,
    const WorkItem& work) {
  constexpr int kBlocksPerStage = k_blocks_per_stage(N);
  constexpr int kXBlockBytes = N * 128;
  // N = 32, 64, 128: two accumulator sets alternate per K block; wider tiles and 96 issue one wgmma per k16
  constexpr bool kTwoAccumulators = N <= 128 && N != 96;
  constexpr bool kUseMmaSync = N <= 16;
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2, t = lane & 3;
  float acc[N / 2] = {};
  float acc2[kTwoAccumulators ? N / 2 : 1] = {};
  const int woff = kBlocksPerStage * kXBlockBytes + ctid * 16,
            soff = kBlocksPerStage * (kXBlockBytes + kCodeBytes) + w * 128 + g * 16 + t * 4 + wg * 2;
  int prev = -1;
  uint32_t af[2][4][4];
  // Loaded ahead of the K loop: the epilogue would wait on it.
  const float global_scale = (work.is_w13 ? P.w13_global_scales : P.w2_global_scales)[work.expert];
  for (int it = 0; it < kNumKBlocks / kBlocksPerStage; ++it) {
    uint8_t* st = ring + slot * kSlotBytes;
    bar_wait(bars + 8 * slot, phase);
    uint4 nq = *reinterpret_cast<const uint4*>(st + woff);
    uint32_t ns = *reinterpret_cast<const uint16_t*>(st + soff);
    const uint64_t d0 = wgmma_smem_desc(to_shared(st));
#pragma unroll
    for (int kk = 0; kk < kBlocksPerStage; ++kk) {
      const uint4 q = nq;
      const uint32_t sc = scale2(ns);
      if (kk + 1 < kBlocksPerStage) {
        nq = *reinterpret_cast<const uint4*>(st + woff + (kk + 1) * kCodeBytes);
        ns = *reinterpret_cast<const uint16_t*>(st + soff + (kk + 1) * kScaleBytes);
      }
      if constexpr (kUseMmaSync) {
        const int lr = lane & 7, mi = lane >> 3;
        float* d = (kk & 1) ? acc2 : acc;
#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {
          uint32_t bq[N / 8][4];
#pragma unroll
          for (int jb = 0; jb < N / 8; ++jb)
            ldsm4(to_shared(st + kk * kXBlockBytes + (8 * jb + lr) * 128 + (((4 * jp + mi) ^ lr) << 4)), bq[jb]);
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * jp + jj;
            dequant_frag(q, sc, j, af[0][j & 1]);
#pragma unroll
            for (int jb = 0; jb < N / 8; ++jb)
              mma16816(d + 4 * jb, af[0][j & 1], bq[jb][2 * jj], bq[jb][2 * jj + 1]);
          }
        }
      } else {
        const uint64_t dk = d0 + (uint64_t)((kk * kXBlockBytes) >> 4);
        if constexpr (kTwoAccumulators) {
          const int ab = kk & 1;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            dequant_frag(q, sc, j, af[ab][j]);
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j)
            mma_rs<N>((kk & 1) ? acc2 : acc, af[ab][j], dk + 2 * j);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && prev >= 0) {
            bar_arrive(bars + 8 * kNumSlots + 8 * prev);
            prev = -1;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dequant_frag(q, sc, j, af[0][j & 1]);
            wg_fence();
            mma_rs<N>(acc, af[0][j & 1], dk + 2 * j);
            wg_commit();
            wg_wait<1>();
            if (kk == 0 && j == 0 && prev >= 0) {
              bar_arrive(bars + 8 * kNumSlots + 8 * prev);
              prev = -1;
            }
          }
        }
      }
    }
    if constexpr (kUseMmaSync) {
      __syncwarp();
      bar_arrive(bars + 8 * kNumSlots + 8 * slot);
    } else {
      prev = slot;
    }
    if (++slot == kNumSlots) {
      slot = 0;
      phase ^= 1;
    }
  }
  if constexpr (!kUseMmaSync) {
    wg_wait<0>();
    if (prev >= 0) bar_arrive(bars + 8 * kNumSlots + 8 * prev);
  }
  if constexpr (kTwoAccumulators) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }
  if (work.is_w13) {
    // Unlike W2 (Marlin's rounding), gate and up stay FP32 to SiLU(gate) * up: one rounding, as decode's W13.
    const float cs = global_scale;
    const int s = wg * 4 + w;
    if ((ctid & 127) == 0) pub_wait_free(pub_queue);
    wg_sync();
    const int chunk = ((g >> 2) & 1) | ((s & 1) << 1) | (((g >> 1) & 1) << 2), col = (g & 1) | ((s >> 1) << 1);
#pragma unroll
    for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int tok = 8 * jj + 2 * t + b;
        *reinterpret_cast<__nv_bfloat16*>(staging + tok * 128 + ((chunk ^ (tok & 7)) << 4) + 2 * col) =
            __float2bfloat16_rn(silu_mul(acc[4 * jj + b] * cs, acc[4 * jj + 2 + b] * cs));
      }
    }
    proxy_fence_smem();
    wg_sync();
    if ((ctid & 127) == 0 && pub_join(pub_queue))
      pub_push(
          pub_queue,
          P.intermediate + (size_t)work.tile_row * kRowBytes + (size_t)work.n_tile * kXBlockBytes,
          kPubW13Block,
          kXBlockBytes,
          work.tile);
  } else {
    const float cs = bf16r(global_scale);
    w2_half<N, 0>(P, pub_queue, acc, staging, cs, work);
    if constexpr (N > 128) w2_half<N, 1>(P, pub_queue, acc, staging, cs, work);
  }
}

// Warps 2-3: copy route rows into token_tiles in the producers' tile order, at most kGatherAhead tiles ahead of
// their claims: rows further ahead leave L2 before W13 reads them. In each 128-B k-block line, input word
// 4 * (e2 + 2 * t) + k goes to word 4 * (q ^ (row & 7)) + t. A tile is ready when gready counts its width rows.
SGL_DEVICE void gather_rows(const Params& P, int num_tiles) {
  const int lane = threadIdx.x & 31, k = lane & 3, e2 = (lane >> 2) & 1;
  const int q = (k >> 1) + 2 * e2 + 4 * (k & 1), t = lane >> 3;
  while (true) {
    int u = lane == 0 ? atomicAdd(P.gready - 1, 1) : 0;
    u = __shfl_sync(0xffffffffu, u, 0);
    const int tile = u >> 8, row = u & 255;
    if (tile >= num_tiles) return;
    const int4 info = P.tiles[tile];
    const int width = info.z & 0xFFFF;
    if (row >= width) continue;
    while (*reinterpret_cast<volatile int*>(P.counters) < (tile - kGatherAhead) * kW13Tiles) __nanosleep(256);
    uint32_t* dst =
        reinterpret_cast<uint32_t*>(P.token_tiles + (size_t)info.y * kRowBytes) + row * 32 + 4 * (q ^ (row & 7)) + t;
    const int pitch = width * 32;  // words from one k-block line to the next
    if (row < info.z >> 16) {
      const uint32_t* src = reinterpret_cast<const uint32_t*>(P.row_src[info.w + row]) + lane;
#pragma unroll 1
      for (int kb = 0; kb < kHidden / 64; kb += 16, src += 16 * 32, dst += 16 * pitch) {
        uint32_t v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __ldcs(src + i * 32);
#pragma unroll
        for (int i = 0; i < 16; ++i) dst[i * pitch] = v[i];
      }
    } else {
#pragma unroll 1
      for (int kb = 0; kb < kHidden / 64; ++kb) dst[kb * pitch] = 0;
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(P.gready + tile, 1);
  }
}

__global__ void __launch_bounds__(kNumThreads, 1) fused_kernel(Params P) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = to_shared(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = to_shared(base);
  const uint32_t item_bars = bars + 16 * kNumSlots;
  WorkItem* item_ring = reinterpret_cast<WorkItem*>(base + kItemRingOffset);
  uint8_t* ring = base + kControlBytes;
  uint8_t* staging = ring + kNumSlots * kSlotBytes;
  int* pub_counts = reinterpret_cast<int*>(base + kPubCountsOffset);
  const PubQ pub_queue{pub_counts, pub_counts + 1, pub_counts + 2, base + kPubEntriesOffset};
  if (threadIdx.x == 0) {
    for (int i = 0; i < 6; ++i)
      pub_counts[i] = 0;
    for (int s = 0; s < kNumSlots; ++s) {
      bar_init(bars + 8 * s, 1);
      bar_init(bars + 8 * kNumSlots + 8 * s, 256);
    }
    for (int k = 0; k < 2; ++k) {
      bar_init(item_bars + 8 * k, 1);
      bar_init(item_bars + 16 + 8 * k, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int num_token_tiles = *P.num_tiles;
  const int num_w13_items = num_token_tiles * kW13Tiles, num_items = num_w13_items + num_token_tiles * kW2Tiles;
  int slot = 0;
  uint32_t phase = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x >= 32 && threadIdx.x < 64) {
      publisher(P, pub_queue, staging);
      return;
    }
    if (threadIdx.x >= 64) {
      gather_rows(P, num_token_tiles);
      return;
    }
    if (threadIdx.x != 0) return;
    int next_item = atomicAdd(P.counters, 1);
    const uint32_t ring_addr = to_shared(ring);
    int k = 0;
    uint32_t item_phase = 0;
    while (true) {
      const int item = next_item;
      // Decoded here, so the consumers start it without a global load; width 0: no items left.
      const WorkItem work = item < num_items ? decode_item(P, item, num_w13_items) : WorkItem{};
      bar_wait(item_bars + 16 + 8 * k, item_phase ^ 1);
      item_ring[k] = work;
      bar_arrive(item_bars + 8 * k);
      if (item >= num_items) break;
      const bool is_w13 = work.is_w13;
      {  // W13 waits for its tile's gathered rows, W2 for all its tile's W13 blocks
        const int* ready = (is_w13 ? P.gready : P.counters + 1) + work.tile;
        const int need = is_w13 ? work.width : kW13Tiles;
        int v;
        const unsigned long long t0 = global_timer_ns();
        while (true) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ready) : "memory");
          if (v >= need) break;
          if (timed_out(t0)) __trap();
          __nanosleep(64);
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      const int blocks_per_stage = k_blocks_per_stage(work.width);
      const uint32_t x_block_bytes = work.width * 128;
      const size_t weight_tile = (size_t)(work.expert * (is_w13 ? kW13Tiles : kW2Tiles) + work.n_tile) * kNumKBlocks;
      const uint8_t* codes_src = (is_w13 ? P.w13_codes : P.w2_codes) + weight_tile * kCodeBytes;
      const uint8_t* scales_src = (is_w13 ? P.w13_scales : P.w2_scales) + weight_tile * kScaleBytes;
      const uint8_t* x_src = (is_w13 ? P.token_tiles : P.intermediate) + (size_t)work.tile_row * kRowBytes;
      const int num_stages = kNumKBlocks / blocks_per_stage;
      const int claim_stage = num_stages - 2;  // claim the next item early: its loads follow without a gap
      const uint32_t x_stage_bytes = (uint32_t)blocks_per_stage * x_block_bytes,
                     code_stage_bytes = (uint32_t)blocks_per_stage * kCodeBytes,
                     scale_stage_bytes = (uint32_t)blocks_per_stage * kScaleBytes;
#pragma unroll 1
      for (int s = 0; s < num_stages; ++s) {
        const uint32_t full = bars + 8 * slot, empty = full + 8 * kNumSlots, dst = ring_addr + slot * kSlotBytes;
        if (s == claim_stage) next_item = atomicAdd(P.counters, 1);
        bar_wait(empty, phase ^ 1);
        bar_expect(full, x_stage_bytes + code_stage_bytes + scale_stage_bytes);
        bulk_g2s(dst + x_stage_bytes, codes_src, code_stage_bytes, full);
        bulk_g2s(dst + x_stage_bytes + code_stage_bytes, scales_src, scale_stage_bytes, full);
        bulk_g2s(dst, x_src, x_stage_bytes, full);
        x_src += x_stage_bytes;
        codes_src += code_stage_bytes;
        scales_src += scale_stage_bytes;
        if (++slot == kNumSlots) {
          slot = 0;
          phase ^= 1;
        }
      }
      k ^= 1;
      if (k == 0) item_phase ^= 1;
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t item_phase = 0;
    while (true) {
      bar_wait(item_bars + 8 * k, item_phase);
      const WorkItem work = item_ring[k];
      bar_arrive(item_bars + 16 + 8 * k);
      if (work.width == 0) {
        if ((threadIdx.x & 127) == 0) {
          pub_wait_free(pub_queue);  // other warpgroup's last push is in and read
          if (pub_join(pub_queue)) {
            pub_push(pub_queue, nullptr, kPubStop, 0, 0);
            if (*reinterpret_cast<volatile int*>(pub_queue.fault)) __trap();
          }
        }
        break;
      }
      k ^= 1;
      if (k == 0) item_phase ^= 1;
#define MOE_RUN_ITEM(N) \
  case N: \
    run_item<N>(P, pub_queue, ring, staging, bars, slot, phase, work); \
    break
      switch (work.width) {
        MOE_RUN_ITEM(8);
        MOE_RUN_ITEM(16);
        MOE_RUN_ITEM(32);
        MOE_RUN_ITEM(64);
        MOE_RUN_ITEM(96);
        MOE_RUN_ITEM(128);
        MOE_RUN_ITEM(192);
        default:
          run_item<256>(P, pub_queue, ring, staging, bars, slot, phase, work);
      }
#undef MOE_RUN_ITEM
    }
  }
}

// Route r = t * 8 + k is token t's k-th (none for k >= top_k); a CTA takes 256 tokens.
struct Routes {
  const int* ids;  // [num_tokens, top_k]
  int num_tokens, top_k, start, num_experts;
  int* hist;  // per CTA: its routes per local expert (32)
};

// The fused call's plan, written with inv (tiles null: routes only). Route s = t * 8 + k, or guest[t] in a guest call,
// reads row s / 8 of x or of a rank's symmetric buffer; with owner slots, its W2 row goes to one of dst_bases.
struct Plan {
  int4* tiles;
  int *num_tiles, *counters;
  int num_counters;
  long long *row_src, x;
  const long long* src_bases;
  int src_rows;
  const long long* dst_bases;
  int dst_rows;
  const int* guest;
  long long* row_dst;
};

// Warp 0 of CTA 0, lane = expert with c routes from row offset: its full 256-row tiles, then one tile of the
// narrowest width that holds the rest.
SGL_DEVICE void write_tiles(const Plan& p, int lane, int c, int offset) {
  const int widths[8] = {256, 192, 128, 96, 64, 32, 16, 8};
  const int full = c >> 8, r = c & 255;
  int w = 0;  // 0: no rows past the full tiles
#pragma unroll
  for (int ci = 0; ci < 8; ++ci)
    if (r > 0 && r <= widths[ci]) w = widths[ci];
  const int prow = full * 256 + w;
  const int q = device::warp::inclusive_sum(prow, lane) - prow;
  int pos_base = 0;
#pragma unroll
  for (int ci = 0; ci < 8; ++ci) {
    const int wd = widths[ci];
    const int mine = (ci == 0 ? full : 0) + (w == wd ? 1 : 0);
    const int inc = device::warp::inclusive_sum(mine, lane);
    int pos = pos_base + inc - mine;
    if (ci == 0) {
      for (int i = 0; i < full; ++i)
        p.tiles[pos + i] = make_int4(lane, q + 256 * i, 256 | (256 << 16), offset + 256 * i);
      pos += full;
    }
    if (w == wd) p.tiles[pos] = make_int4(lane, q + 256 * full, wd | (r << 16), offset + 256 * full);
    pos_base += __shfl_sync(0xffffffffu, inc, 31);
  }
  if (lane == 0) *p.num_tiles = pos_base;
}

SGL_DEVICE int route_expert(const Routes& a, int round) {
  const int r = blockIdx.x * 2048 + round * 256 + threadIdx.x, t = r >> 3, k = r & 7;
  if (t >= a.num_tokens || k >= a.top_k) return -1;
  const int e = a.ids[(size_t)t * a.top_k + k] - a.start;
  return e >= 0 && e < a.num_experts ? e : -1;
}

__global__ void __launch_bounds__(256) route_count_kernel(Routes a) {
  __shared__ int hist[32];
  int expert[8];
#pragma unroll
  for (int round = 0; round < 8; ++round)
    expert[round] = route_expert(a, round);
  if (threadIdx.x < 32) hist[threadIdx.x] = 0;
  __syncthreads();
#pragma unroll
  for (int round = 0; round < 8; ++round)
    if (expert[round] >= 0) atomicAdd(hist + expert[round], 1);
  __syncthreads();
  if (threadIdx.x < 32) a.hist[blockIdx.x * 32 + threadIdx.x] = hist[threadIdx.x];
}

// inv[r]: route r's row in expert order, after all earlier routes to its expert (-1: not local). CTA 0 also writes
// offsets (first rows, then the total), and the plan's tiles and zeroed counters.
__global__ void __launch_bounds__(256) route_rows_kernel(Routes a, Plan p, int* offsets, int* inv) {
  __shared__ int rows[8][8][32];  // [round][warp][expert]: its routes, then the first row they take
  __shared__ int sums[3][8][32];  // per warp: routes in earlier CTAs, in all CTAs; per round: its routes
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int expert[8], rank[8];
#pragma unroll
  for (int round = 0; round < 8; ++round)
    expert[round] = route_expert(a, round);
  int earlier = 0, all = 0;
#pragma unroll 4
  for (int c = warp; c < (int)gridDim.x; c += 8) {
    const int n = a.hist[c * 32 + lane];
    all += n;
    earlier += c < (int)blockIdx.x ? n : 0;
  }
  sums[0][warp][lane] = earlier;
  sums[1][warp][lane] = all;
#pragma unroll
  for (int round = 0; round < 8; ++round) {
    const uint32_t peers = __match_any_sync(0xffffffffu, expert[round]);
    rank[round] = __popc(peers & ((1u << lane) - 1));
    rows[round][warp][lane] = 0;
    __syncwarp();
    if (expert[round] >= 0 && rank[round] == 0) rows[round][warp][expert[round]] = __popc(peers);
  }
  __syncthreads();
  // Thread (round = warp, expert = lane).
  earlier = all = 0;
  int in_round = 0;
  for (int w = 0; w < 8; ++w) {
    earlier += sums[0][w][lane];
    all += sums[1][w][lane];
    in_round += rows[warp][w][lane];
  }
  sums[2][warp][lane] = in_round;
  const int end = device::warp::inclusive_sum(all, lane);
  if (blockIdx.x == 0 && warp == 0) {
    offsets[lane] = end - all;
    if (lane == 31) offsets[32] = end;
    if (p.tiles) write_tiles(p, lane, all, end - all);
  }
  if (blockIdx.x == 0 && p.tiles)
    for (int i = threadIdx.x; i < p.num_counters; i += 256)
      p.counters[i] = 0;
  __syncthreads();
  int row = end - all + earlier;
  for (int round = 0; round < warp; ++round)
    row += sums[2][round][lane];
  for (int w = 0; w < 8; ++w) {
    const int n = rows[warp][w][lane];
    rows[warp][w][lane] = row;
    row += n;
  }
  __syncthreads();
#pragma unroll
  for (int round = 0; round < 8; ++round) {
    const int r = blockIdx.x * 2048 + round * 256 + threadIdx.x;
    if (r >= a.num_tokens * 8) continue;
    const int row = expert[round] < 0 ? -1 : rows[round][warp][expert[round]] + rank[round];
    inv[r] = row;
    if (row < 0 || !p.tiles) continue;
    const int s = p.guest ? p.guest[r >> 3] : r, o = s >> 3;
    p.row_src[row] = (p.src_bases ? p.src_bases[o / p.src_rows] : p.x) + (long long)o * kRowBytes;
    if (p.row_dst)
      p.row_dst[row] = p.dst_bases[o / p.dst_rows] + ((long long)(o % p.dst_rows) * 8 + (s & 7)) * kRowBytes;
  }
}

struct FusedMoE {
  using TensorView = tvm::ffi::TensorView;

  static void init() {
    host::RuntimeDeviceCheck(
        cudaFuncSetAttribute(fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  }

  template <typename T>
  static T* ptr(TensorView t) {
    return static_cast<T*>(t.data_ptr());
  }

  static void routes(
      TensorView ids, TensorView hist, TensorView offsets, TensorView inv, int64_t start, int64_t num_experts,
      int64_t tiles, int64_t num_tiles, int64_t counters, int64_t num_counters, int64_t row_src, int64_t x,
      int64_t src_bases, int64_t src_rows, int64_t dst_bases, int64_t dst_rows, int64_t guest, int64_t row_dst) {
    const Routes a{
        ptr<const int>(ids), (int)ids.size(0), (int)ids.size(1), (int)start, (int)num_experts, ptr<int>(hist)};
    const Plan p{
        reinterpret_cast<int4*>(tiles), reinterpret_cast<int*>(num_tiles), reinterpret_cast<int*>(counters),
        (int)num_counters, reinterpret_cast<long long*>(row_src), (long long)x,
        reinterpret_cast<const long long*>(src_bases), (int)src_rows, reinterpret_cast<const long long*>(dst_bases),
        (int)dst_rows, reinterpret_cast<const int*>(guest), reinterpret_cast<long long*>(row_dst)};
    const dim3 grid((unsigned)hist.size(0));
    host::LaunchKernel(grid, dim3(256), ids.device())(route_count_kernel, a);
    host::LaunchKernel(grid, dim3(256), ids.device())(route_rows_kernel, a, p, ptr<int>(offsets), ptr<int>(inv));
  }

  static void fused(
      TensorView w13_codes, TensorView w13_scales, TensorView w2_codes, TensorView w2_scales,
      TensorView w13_global_scales, TensorView w2_global_scales, TensorView token_tiles, TensorView intermediate,
      TensorView expert_rows, TensorView tiles, TensorView num_tiles, TensorView counters, TensorView row_src,
      int64_t num_ctas, int64_t row_dst) {
    // counters: item claim, W2's per-tile counts, gather's row claim, gready per tile.
    const int max_tiles = (int)(counters.size(0) - 2) / 2;
    const Params P{
        ptr<const uint8_t>(w13_codes), ptr<const uint8_t>(w13_scales), ptr<const uint8_t>(w2_codes),
        ptr<const uint8_t>(w2_scales), ptr<const float>(w13_global_scales), ptr<const float>(w2_global_scales),
        ptr<uint8_t>(token_tiles), ptr<uint8_t>(intermediate), ptr<__nv_bfloat16>(expert_rows),
        ptr<const int4>(tiles), ptr<const int>(num_tiles), ptr<int>(counters),
        reinterpret_cast<const long long*>(row_dst), ptr<const long long>(row_src), ptr<int>(counters) + max_tiles + 2};
    host::LaunchKernel(dim3((unsigned)num_ctas), dim3(kNumThreads), token_tiles.device(), kSmemBytes)(fused_kernel, P);
  }
};

}  // namespace sglang::muse_moe
