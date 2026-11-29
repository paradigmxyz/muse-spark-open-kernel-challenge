// Licensed under the Apache License, Version 2.0.
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e).
// Modified for SGLang's Marlin precision boundaries and tensor layouts.

// One warpgroup stages inputs and publishes outputs for two WGMMA consumer warpgroups.

#pragma once

#include "dequant.cuh"
#include "routing.cuh"

namespace sglang::muse_spark::nvfp4_moe_sm90 {

constexpr int kKStages = 64;  // 64 K elements per stage
constexpr int kWeightBlock = 4608;  // 4096 code bytes followed by 512 scale bytes
constexpr int kSlotBytes = 42 * 1024;
constexpr int kNumSlots = 4;
constexpr int kW13Blocks = 64;
constexpr int kW2Blocks = 32;
constexpr int kStagingBytes = 45056;
constexpr int kThreads = 3 * 128;
constexpr int kConsumerBase = 128;
constexpr int kSmallTilesOnly = 0;
constexpr int kSmemBytes = 1024 /* alignment pad */ + 1024 /* barriers, queues */ + kNumSlots * kSlotBytes +
                           kStagingBytes;
static_assert(kSmemBytes <= 227 * 1024, "shared memory budget");

// Each stage must fit one ring slot and span a divisor of kKStages.
SGL_DEVICE_HOST constexpr int stage_kblocks(int n) {
  return n >= 160 ? 1 : (n <= 32 ? 4 : 2);
}
static_assert(4 * (32 * 128 + kWeightBlock) <= kSlotBytes, "32-row stage fits a slot");
static_assert(2 * (128 * 128 + kWeightBlock) <= kSlotBytes, "128-row stage fits a slot");
static_assert(256 * 128 + kWeightBlock <= kSlotBytes, "256-row stage fits a slot");

struct GemmArgs {
  const uint8_t* weights;  // [E][weight blocks][64][kWeightBlock]
  const uint8_t* x;        // tile layout; a tile starting at row r0 is at r0 * kRowBytes
  const int4* tiles;       // (expert, first row, width, real rows)
  const float* gscale;     // [E] BF16-rounded global scales
  uint8_t* out;            // gated: tile layout; else row-major BF16 [rows, 4096]
};

struct FusedArgs {
  GemmArgs g1, g2;
  const int32_t* num_tiles;
  int32_t* counter;  // work-queue head, zeroed by the caller
  int32_t* done;     // [max tiles] GEMM1 items finished per token tile, zeroed by the caller
  uint32_t mul16, mul64;
};

// Copy-out queue offsets within the 1024-byte header. kPubCount encodes
// -(count + 1) at exit. kPubOwn tracks the consumer's enqueue count and
// kPubRead tracks entries whose staging reads have completed.
constexpr int kPubCount = 240, kPubOwn = 244, kPubRead = 248, kPubQueue = 256;

// Call after all consumers have staged the tile. Release publishes the queue entry.
SGL_DEVICE void enqueue_out(uint8_t* base, void* dst, int32_t* done, int kind, int amount) {
  volatile int* own = reinterpret_cast<volatile int*>(base + kPubOwn);
  const int n = *own;
  volatile long long* e = reinterpret_cast<volatile long long*>(base + kPubQueue) + 4 * (n & 7);
  e[0] = reinterpret_cast<long long>(dst);
  e[1] = reinterpret_cast<long long>(done);
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *own = n + 1;
  st_release_cta(smem_u32(base + kPubCount), n + 1);
}

SGL_DEVICE void wait_staging_free(uint8_t* base) {
  const int n = *reinterpret_cast<volatile int*>(base + kPubOwn);
  const uint32_t a = smem_u32(base + kPubRead);
  while (ld_acquire_cta(a) < n) {
  }
}

// Store the gated output in the swizzled layout consumed by GEMM2.
template <int N>
SGL_DEVICE void store_gated(const float (&acc)[128], uint8_t* stg, float cs, int q, int lane) {
#pragma unroll
  for (int j4 = 0; j4 < (N + 31) / 32; ++j4) {
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int jj = 4 * j4 + u;
      r[u] = 0;
      if (8 * jj < N) {
        const float2 gate = __bfloat1622float2(expert_output(acc[4 * jj], acc[4 * jj + 1], cs));
        const float2 up = __bfloat1622float2(expert_output(acc[4 * jj + 2], acc[4 * jj + 3], cs));
        const float h0 = silu_mul(gate.x, up.x);
        const float h1 = silu_mul(gate.y, up.y);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
    }
    const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
    const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
    store_matrix_x4_trans(addr, r);
  }
}

// Stage up to 128 tokens with 256 useful bytes per row at a 272-byte pitch.
template <int HALF, int NJ>
SGL_DEVICE void store_down(const float (&acc)[128], uint8_t* stg, float cs, int wq, int lane) {
  if constexpr (NJ >= 2) {
#pragma unroll
    for (int j2 = 0; j2 < NJ / 2; ++j2) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int ai = 4 * (2 * j2 + u + HALF * 16);
        r[2 * u] = bf162_u32(expert_output(acc[ai], acc[ai + 1], cs));
        r[2 * u + 1] = bf162_u32(expert_output(acc[ai + 2], acc[ai + 3], cs));
      }
      const int m = lane >> 3, rr = lane & 7;
      const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
      const uint32_t addr = smem_u32(stg + tl * 272 + (wq * 16 + 8 * (m & 1)) * 2);
      store_matrix_x4_trans(addr, r);
    }
  } else {
    const int g = lane >> 2, t = lane & 3, c0 = wq * 16 + g;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int tl = 8 * jj + 2 * t + b;
        const int ai = 4 * (jj + HALF * 16) + b;
        __nv_bfloat16* row = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
        const __nv_bfloat162 out = expert_output(acc[ai], acc[ai + 2], cs);
        row[c0] = __low2bfloat16(out);
        row[c0 + 8] = __high2bfloat16(out);
      }
    }
  }
}

// A work item pairs N token rows with one 128-row weight block.
template <int N>
SGL_DEVICE void consumer_item(const GemmArgs& p,
                              uint32_t mul16,
                              uint32_t mul64,
                              uint8_t* base,
                              uint8_t* ring,
                              uint8_t* stg,
                              uint32_t bars,
                              int& slot,
                              uint32_t& ph,
                              int e,
                              int row0,
                              int ntile,
                              bool gated,
                              int32_t* done) {
  // Use runtime multipliers through N=64 to keep weight decoding on the IMAD path.
  const uint32_t m16 = N <= 64 ? mul16 : 16u;
  const uint32_t m64 = N <= 64 ? mul64 : 64u;
  constexpr int kStageKBlocks = stage_kblocks(N);
  constexpr int kActivationStageBytes = N * 128;
  // Group the four k16 operations so decoding the next K block can overlap them.
  constexpr bool kGroupFourMmas = N <= 128;
  constexpr int kAccumulatorSets = kGroupFourMmas ? (N <= 32 ? 4 : 2) : 1;
  const int ctid = threadIdx.x - kConsumerBase;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2;
  float acc[128], acc2[128], acc3[128], acc4[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (kAccumulatorSets > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (kAccumulatorSets > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (kAccumulatorSets > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
  // Alternate fragment banks while one async group still holds its register-A operands.
  uint32_t afrag[kGroupFourMmas ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  mbar_wait(bars + 8 * slot, ph);
  // Each ring slot stores all activation blocks followed by the packed weight blocks.
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * kSlotBytes + kStageKBlocks * kActivationStageBytes + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * kSlotBytes + kStageKBlocks * kActivationStageBytes + soff);
  for (int it = 0; it < kKStages / kStageKBlocks; ++it) {
    uint8_t* st = ring + slot * kSlotBytes;
    const uint8_t* wbase = st + kStageKBlocks * kActivationStageBytes + woff;
    const uint8_t* sbase = st + kStageKBlocks * kActivationStageBytes + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < kStageKBlocks; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < kStageKBlocks) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * kWeightBlock);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * kWeightBlock);
      }
      const uint64_t desc = dbase + static_cast<uint64_t>((kk * kActivationStageBytes) >> 4);
      if constexpr (kGroupFourMmas) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(kAccumulatorSets > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                                         : ((kAccumulatorSets > 1 && (kk & 1)) ? acc2 : acc),
                      afrag[(kk & 1) * 4 + j],
                      desc + 2 * j);
        wg_commit();
        wg_wait<1>();
        // The first wait in this stage drains the previous stage's WGMMA reads.
        if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * kNumSlots + 8 * prev);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * kNumSlots + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == kNumSlots) {
      slot = 0;
      ph ^= 1;
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * kNumSlots + 8 * prev);
  // Preserve the same FP32 reduction order for 8-, 16-, and 32-row tiles.
  if constexpr (kAccumulatorSets > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (kAccumulatorSets > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
  const float cs = p.gscale[e] * 128.f;
  if (ctid == 0) wait_staging_free(base);
  named_bar_sync(1, 256);  // All consumers wait for the publisher's staging reads.
  if (gated) {
    store_gated<N>(acc, stg, cs, wg * 4 + w, lane);
    fence_async_shared();
    named_bar_sync(1, 256);
    if (ctid == 0)
      enqueue_out(base, p.out + static_cast<size_t>(row0) * kRowBytes + static_cast<size_t>(ntile) * N * 128, done,
                  0, N * 128);
    return;
  }
  // For tiles over 128 rows, consumers copy the first 128 before reusing
  // staging. The publisher copies the final rows while consumers advance.
  constexpr int NJ0 = N > 128 ? 16 : N / 8;
  store_down<0, NJ0>(acc, stg, cs, wg * 4 + w, lane);
  named_bar_sync(1, 256);
  uint8_t* out0 = p.out + (static_cast<size_t>(row0) * kHidden + ntile * 128) * 2;
  if constexpr (N > 128) {
    for (int i = ctid; i < 128 * 16; i += 256) {
      const int tl = i >> 4, c = i & 15;
      *reinterpret_cast<uint4*>(out0 + static_cast<size_t>(tl) * kRowBytes + c * 16) =
          *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
    }
    named_bar_sync(1, 256);
    store_down<1, (N - 128) / 8>(acc, stg, cs, wg * 4 + w, lane);
    named_bar_sync(1, 256);
    if (ctid == 0) enqueue_out(base, out0 + static_cast<size_t>(128) * kRowBytes, nullptr, 1, N - 128);
  } else {
    if (ctid == 0) enqueue_out(base, out0, nullptr, 1, N);
  }
}

template <int FINE>
SGL_DEVICE void produce(const FusedArgs& fa, uint8_t* ring, uint32_t bars, volatile int* iring, uint32_t ibar,
                        int n1, int nitems) {
  int slot = 0, k = 0;
  uint32_t ph = 0, iph = 0;
  while (true) {
    mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
    const int item = atomicAdd(fa.counter, 1);
    iring[k] = item;
    mbar_arrive(ibar + 8 * k);
    if (item >= nitems) break;
    const bool second = item >= n1;
    const GemmArgs& p = second ? fa.g2 : fa.g1;
    const int tile = second ? (item - n1) / kW2Blocks : item / kW13Blocks;
    const int ntile = second ? (item - n1) % kW2Blocks : item % kW13Blocks;
    const int4 ti = p.tiles[tile];
    const int e = ti.x, row0 = ti.y, n = ti.z;
    // Match the widths emitted by split_rows. Keep the trap in the producer
    // to avoid register spills in the consumer's width dispatch.
    if constexpr (FINE == kSmallTilesOnly) {
      if (n != 8 && n != 16 && n != 32) __trap();
    } else {
      if (n != 32 && n != 64 && n != 128 && n != 192 && n != 256 && n != (FINE == 1 ? 160 : 224)) __trap();
    }
    if (second) {
      // All GEMM1 jobs are already claimed. Consumers and publishers must
      // finish this tile's GEMM1 jobs while the producer waits.
      int v;
      while (true) {
        v = load_acquire_gpu(fa.done + tile);
        if (v >= kW13Blocks) break;
        __nanosleep(64);
      }
      fence_async_global();
    }
    const int stages = kKStages / stage_kblocks(n);
    const uint32_t x_bytes = stage_kblocks(n) * n * 128, w_bytes = stage_kblocks(n) * kWeightBlock;
    const int blocks = second ? kW2Blocks : kW13Blocks;
    const uint8_t* wsrc = p.weights + (static_cast<size_t>(e * blocks + ntile) * kKStages) * kWeightBlock;
    const uint8_t* xsrc = p.x + static_cast<size_t>(row0) * kRowBytes;
    prefetch_l2(wsrc, w_bytes);
    for (int it = 0; it < stages; ++it, xsrc += x_bytes, wsrc += w_bytes) {
      if (it + 1 < stages) prefetch_l2(wsrc + w_bytes, w_bytes);
      mbar_wait(bars + 8 * kNumSlots + 8 * slot, ph ^ 1);
      const uint32_t full = bars + 8 * slot;
      mbar_expect_tx(full, x_bytes + w_bytes);
      const uint32_t dst = smem_u32(ring + slot * kSlotBytes);
      bulk_g2s(dst, xsrc, x_bytes, full);
      bulk_g2s(dst + x_bytes, wsrc, w_bytes, full);
      if (++slot == kNumSlots) {
        slot = 0;
        ph ^= 1;
      }
    }
    k ^= 1;
    if (k == 0) iph ^= 1;
  }
}

SGL_DEVICE void publish(uint8_t* base, uint8_t* stg, int lane) {
  const uint32_t stg_s = smem_u32(stg);
  int seen = 0;
  while (true) {
    // Acquire in each lane before reading the queue entry or staging tile.
    int r = ld_acquire_cta(smem_u32(base + kPubCount));
    r = __shfl_sync(0xffffffffu, r, 0);
    const int avail = r < 0 ? -r - 1 : r;
    while (seen < avail) {
      volatile long long* e = reinterpret_cast<volatile long long*>(base + kPubQueue) + 4 * (seen & 7);
      uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
      int32_t* d = reinterpret_cast<int32_t*>(e[1]);
      const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
      if (kind == 0) {
        if (lane == 0) {
          bulk_s2g(dst, stg_s, amount);
          bulk_commit();
          bulk_wait_read();
        }
      } else {
        for (int i = lane; i < amount * 16; i += 32) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(dst + static_cast<size_t>(tl) * kRowBytes + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      }
      // Release staging after all reads complete, including lane 0's bulk copy.
      __syncwarp();
      st_release_cta(smem_u32(base + kPubRead), seen + 1);
      // Publish GEMM1 completion only after the global writes are visible to GEMM2.
      if (lane == 0 && d != nullptr) {
        bulk_wait();
        fence_async_global();
        fence_acq_rel_gpu();
        atomicAdd(d, 1);
      }
      ++seen;
    }
    if (r < 0) break;
    __nanosleep(64);
  }
  bulk_wait();
}

// The persistent launch uses the SM count as its grid size.
// FINE=0 serves 8-, 16-, and 32-row tiles. FINE=1/2 selects the regular plan.
template <int FINE>
__global__ void __launch_bounds__(kThreads, 1) expert_gemms_kernel(const __grid_constant__ FusedArgs fa) {
  if constexpr (FINE == kSmallTilesOnly) {
    if (*fa.num_tiles == 0) return;
  }
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);  // Full barriers followed by empty barriers
  const uint32_t ibar = bars + 16 * kNumSlots;  // Two full and two empty work-ring barriers
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + kNumSlots * kSlotBytes;
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + kPubCount) = 0;
    *reinterpret_cast<volatile int*>(base + kPubOwn) = 0;
    *reinterpret_cast<volatile int*>(base + kPubRead) = 0;
    for (int s = 0; s < kNumSlots; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * kNumSlots + 8 * s, 8 * 32);  // One arrival per consumer lane
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);
    }
    fence_mbarrier_init();
  }
  __syncthreads();
  const int nt = *fa.num_tiles;
  const int n1 = nt * kW13Blocks, nitems = n1 + nt * kW2Blocks;
  if (threadIdx.x < kConsumerBase) {
    // The producer releases registers so both consumer warpgroups can reserve 232 per thread.
    release_producer_registers();
    if (threadIdx.x == 0) {
      produce<FINE>(fa, ring, bars, iring, ibar, n1, nitems);
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      publish(base, stg, threadIdx.x - 32);
    }
    return;
  }
  reserve_consumer_registers();
  int slot = 0, k = 0;
  uint32_t ph = 0, iph = 0;
  while (true) {
    mbar_wait(ibar + 8 * k, iph);
    const int item = iring[k];
    named_bar_sync(1, 256);
    mbar_arrive(ibar + 16 + 8 * k);
    if (item >= nitems) {
      if (threadIdx.x == kConsumerBase) {
        const int pubn = *reinterpret_cast<volatile int*>(base + kPubOwn);
        st_release_cta(smem_u32(base + kPubCount), -(pubn + 1));
      }
      break;
    }
    k ^= 1;
    if (k == 0) iph ^= 1;
    const bool first = item < n1;
    const GemmArgs& p = first ? fa.g1 : fa.g2;
    const int tile = first ? item / kW13Blocks : (item - n1) / kW2Blocks;
    const int ntile = first ? item % kW13Blocks : (item - n1) % kW2Blocks;
    const int4 ti = p.tiles[tile];
    int32_t* dn = first ? fa.done + tile : nullptr;
#define SGL_MOE_ITEM(W) \
  consumer_item<W>(p, fa.mul16, fa.mul64, base, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn)
    // Separate small tiles to avoid ptxas serializing WGMMA in the regular kernel (C7512).
    if constexpr (FINE == kSmallTilesOnly) {
      if (ti.z == 8) {
        SGL_MOE_ITEM(8);
      } else if (ti.z == 16) {
        SGL_MOE_ITEM(16);
      } else {
        SGL_MOE_ITEM(32);
      }
    } else {
      switch (ti.z) {
        case 32: SGL_MOE_ITEM(32); break;
        case 64: SGL_MOE_ITEM(64); break;
        case 128: SGL_MOE_ITEM(128); break;
        case 160:
          if constexpr (FINE == 1) SGL_MOE_ITEM(160);
          break;
        case 192: SGL_MOE_ITEM(192); break;
        case 224:
          if constexpr (FINE == 2) SGL_MOE_ITEM(224);
          break;
        default: SGL_MOE_ITEM(256); break;
      }
    }
#undef SGL_MOE_ITEM
  }
}

}  // namespace sglang::muse_spark::nvfp4_moe_sm90
