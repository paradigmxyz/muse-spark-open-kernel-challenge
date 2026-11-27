// Expert GEMMs of an NVFP4 (W4A16) MoE layer at prefill sizes, Hopper only (wgmma, TMA):
// y[i] = bf16(sum_k a[i, k] * W_e[k, :]) * global_scale_e for each route i of local expert e.
// Routes are grouped by expert first (route_count_kernel, route_scatter_kernel, place_kernel).
// A CTA runs a tile of up to 256 routes x 128 output columns with wgmma m64nNk16: weights in
// registers (dequantized once per tile), activations in shared memory, both streamed over K by TMA.
// Numerics: Marlin's exact FP4 dequantization, FP32 accumulation over K in K order, Marlin's
// bf16(acc) * global scale in BF16; gate/up adds the activation kernel's silu(gate) * up.
// Tile sizes and staging change no result bit.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../gemm/marlin/fp4_split.cuh"
#include "wgmma.cuh"

namespace sglang {

namespace muse_spark {

namespace nvfp4_prefill {

constexpr int kThreads = 256;  // two warpgroups
constexpr int kStages = 4;  // activation stages in shared memory (64 K each)
constexpr int kMaxRows = 256;  // routes per tile in gemm_kernel (the largest wgmma N)
constexpr int kMaxExperts = 128;  // route groups supported
constexpr int kSortChunk = 4096;  // routes per CTA in the route grouping
constexpr int kSortThreads = 1024;
constexpr int kTileCounters = 4;  // tile counters: two per GEMM, two GEMMs per route grouping
constexpr int kActStage = kMaxRows * 128;  // bytes of one activation stage (256 rows x 64 BF16)
constexpr int kSmallRows = 64;  // gemm_kernel<true>: last tiles of up to this many routes
constexpr int kSmallActStage = kSmallRows * 128;
constexpr int kMidRows = 160;  // tile_kernel: the widest tile with registers left for two CTAs per SM
constexpr int kMidActStage = kMidRows * 128;
constexpr int kWStage = 4 * 2 * 512;  // packed weights of a stage: 4 steps x 2 warpgroups x 128 words
constexpr int kSStage = 4 * 2 * 64;  // block scales of a stage: 4 steps x 2 warpgroups x 64 columns
constexpr int ss_chunks(int TN) { return TN <= 128 ? 4 : 2; }
constexpr int ss_slot_bytes(int TN) {
  return ss_chunks(TN) * ((TN <= 64 ? 64 : (TN <= 128 ? 128 : 256)) * 128 + kWStage + kSStage);
}
constexpr int ss_slots(int kAS, int TN) { return (kAS == kSmallActStage || (TN > 64 && TN <= 128)) ? 2 : 3; }
constexpr int stage_bytes(int kAS) {
  return kAS == kActStage ? 3 * ss_slot_bytes(160)
                          : (kAS == kSmallActStage ? 2 * ss_slot_bytes(64) : kStages * (kAS + kWStage + kSStage));
}
constexpr int smem_bytes(int kAS) { return stage_bytes(kAS) + 8 * (kStages + 3) + 1024; }
constexpr int kPlaceThreads = 64;  // place_kernel: a warp per token row
constexpr int kFetchDepth = 8;  // steal_kernel: a thread's loads in flight (16 is over the registers of a 1024-thread CTA)
constexpr float kSlotCost = 120;  // steal_plan_kernel: a taken slot's cost in routes

SGL_DEVICE void mbar_init(uint32_t bar_addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar_addr), "r"(count) : "memory");
}

SGL_DEVICE void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

SGL_DEVICE void mbar_expect_tx(uint32_t bar_addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar_addr), "r"(bytes) : "memory");
}

SGL_DEVICE void mbar_wait(uint32_t bar_addr, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(bar_addr),
      "r"(parity),
      "r"(0x989680)
      : "memory");
}

SGL_DEVICE void tma_load_3d(
    uint32_t dst_addr, const CUtensorMap* map, uint32_t bar_addr, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
      :
      : "r"(dst_addr), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar_addr), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}

SGL_DEVICE void
tma_load_2d(uint32_t dst_addr, const CUtensorMap* map, uint32_t bar_addr, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
      :
      : "r"(dst_addr), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar_addr), "r"(c0), "r"(c1)
      : "memory");
}

SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  const nv_bfloat162 r =
      __hmul2(*(const nv_bfloat162*)(&a), *(const nv_bfloat162*)(&b));
  return *(const uint32_t*)(&r);
}

SGL_DEVICE uint32_t bf16x2_rep(uint32_t x, int hi) {
  uint32_t r;
  if (hi) {
    asm("{.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};}\n" : "=r"(r) : "r"(x));
  } else {
    asm("{.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};}\n" : "=r"(r) : "r"(x));
  }
  return r;
}

// Makes a thread's wgmma A fragment for a 16-K step: code * block scale in BF16, as Marlin does.
SGL_DEVICE void
dequant_step(uint32_t q, uint32_t sw, int odd_warp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  uint32_t codes[4];
  device::marlin::dequant_fp4_split_bf16(q, codes);
  const uint32_t sd = device::marlin::fp4_compact_scale_pair(
      __funnelshift_r(sw, sw, 7 * odd_warp), device::marlin::kFp4ScaleExponentBit);
  const uint32_t s_lo = bf16x2_rep(sd, 0);
  const uint32_t s_hi = bf16x2_rep(sd, 1);
  a0 = bf16x2_mul(codes[0], s_lo);
  a1 = bf16x2_mul(codes[2], s_hi);
  a2 = bf16x2_mul(codes[1], s_lo);
  a3 = bf16x2_mul(codes[3], s_hi);
}

struct GemmParams {
  CUtensorMap map_a[4];  // [rows, K] BF16 activations grouped by expert: boxes of 64/128/256/160 rows x 64 K
  CUtensorMap map_w;
  CUtensorMap map_s;
  uint16_t* __restrict__ c;  // BF16 output: [routes, N], or [routes, N / 2] with fuse_silu
  const uint16_t* __restrict__ gs;  // [E] processed BF16 global scales
  const int32_t* __restrict__ sorted;  // route indices grouped by local expert
  const int32_t* __restrict__ offs;  // [E + 1] group starts
  int32_t* __restrict__ next_tile;  // tile counter of this launch, zeroed by the route grouping
  int size_k;
  int size_n;
  int num_experts;
  int fuse_silu;
  int split_small;
  CUtensorMap map_wss[2];  // map_w and map_s in boxes of 8 and of 16 steps (a super-stage)
  CUtensorMap map_sss[2];
};

// Runs one tile: 128 output columns x up to TN routes of expert `e` (grouped rows from
// `row_begin`) over all of K, then the write-out. kAS (the kernel) and TN select one of three
// K loops, which issue the same wgmmas in the same K order. Plain stage c is in slot
// c % kStages, behind phase ((gbase + c) / kStages) % 2 of the slot's mbarrier; `gbase` counts
// the plain stages the CTA streamed before.
template <int TN, int kAS, class TileAt>
SGL_DEVICE void run_tile(
    const GemmParams& p,
    const TileAt& tile_at,
    const uint8_t* smem_base,
    uint32_t smem_base_addr,
    uint32_t buf_addr,
    int32_t* s_crow,
    int32_t* s_tile,
    int e,
    int cj,
    int row_begin,
    int nrows,
    uint32_t gbase) {
  constexpr int kAcc = TN / 2;  // accumulators per thread
  constexpr int kBox = TN <= 64 ? 0 : (TN <= 128 ? 1 : (kAS < kActStage ? 3 : 2));  // 64, 128, 256 or kMidRows rows
  constexpr uint32_t kTxBytes = (kBox == 3 ? kMidRows : (64 << kBox)) * 128u + kWStage + kSStage;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = (tid >> 5) & 3;
  const int wg = tid >> 7;
  // A thread has output columns 64 * wg + 16 * cw + cg and + 8; cw rotates to avoid bank conflicts.
  const int cw = ((lane >> 3) + warp) & 3;
  const int cg = lane >> 2;
  const int K = p.size_k;
  const int N = p.size_n;
  const int nstage = K >> 6;
  const int wy = cj * 2;
  const int kt0 = e * (K >> 4);
  const uint32_t wbuf_addr = buf_addr + kStages * kAS;
  const uint32_t sbuf_addr = wbuf_addr + kStages * kWStage;
  const uint32_t bar_addr = buf_addr + stage_bytes(kAS);
  const uint8_t* wbuf = smem_base + (wbuf_addr - smem_base_addr) + wg * 512 + (lane * 4 + cw) * 4;
  const uint8_t* sbuf = smem_base + (sbuf_addr - smem_base_addr) + wg * 64 + 8 * cg + 4 * (cw >> 1);
  const int odd_warp = cw & 1;

  float acc[kAcc];
#pragma unroll
  for (int i = 0; i < kAcc; ++i) acc[i] = 0.0f;

  const int claim_c = max(nstage - 8, 0);
  auto load = [&](int stage, int slot, int row, int y, int kt) {
    const uint32_t bar = bar_addr + slot * 8;
    mbar_expect_tx(bar, kTxBytes);
    tma_load_2d(buf_addr + slot * kAS, &p.map_a[kBox], bar, stage * 64, row);
    tma_load_3d(wbuf_addr + slot * kWStage, &p.map_w, bar, 0, y, kt + stage * 4);
    tma_load_3d(sbuf_addr + slot * kSStage, &p.map_s, bar, 0, y, kt + stage * 4);
  };
  auto issue_at = [&](int c, int stage, int slot) {
    if (tid == 0) {
      if (c == claim_c) *s_tile = atomicAdd(p.next_tile, 1);
      if (stage < nstage) load(stage, slot, row_begin, wy, kt0);
    }
  };
  auto dequant_at = [&](int slot, int step, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uint32_t q = *(const uint32_t*)(wbuf + slot * kWStage + step * 1024);
    const uint32_t sw = *(const uint32_t*)(sbuf + slot * kSStage + step * 128);
    dequant_step(q, sw, odd_warp, a0, a1, a2, a3);
  };
  const uint32_t desc0 = (buf_addr >> 4) | (1u << 16);
  constexpr uint64_t kDescHi = (64ull << 32) | (1ull << 62);

  if constexpr (TN >= 192) {
    // Large tiles issue one wgmma per commit group, up to three pending; fence_reg keeps a fragment
    // in registers until the wgmma that read it has retired. At the __syncthreads after stage c
    // only wgmmas of stage c can be pending, so the slot of stage c - 1 takes stage c + 3.
    uint32_t af[16];
    if (tid == 0 && s_tile[1] == 0) {
#pragma unroll
      for (int j = 0; j < 3; ++j) load(j, j, row_begin, wy, kt0);
    }
    uint32_t parity = (gbase / kStages) & 1;
    mbar_wait(bar_addr, parity);
    dequant_at(0, 0, af[0], af[1], af[2], af[3]);
#pragma unroll
    for (int i = 0; i < kAcc; ++i) fence_reg(acc[i]);

    for (int c4 = 0; c4 < nstage; c4 += kStages) {
#pragma unroll
      for (int slot = 0; slot < kStages; ++slot) {
        const int c = c4 + slot;
        const uint32_t desc = desc0 + slot * (kAS >> 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wgmma_fence();
          wgmma_rs<TN>(acc, af[4 * i], af[4 * i + 1], af[4 * i + 2], af[4 * i + 3], kDescHi | (desc + 2 * i));
          wgmma_commit();
          wgmma_wait<3>();
#pragma unroll
          for (int j = 0; j < 4; ++j) fence_reg(af[((i + 1) & 3) * 4 + j]);
          if (i < 3) dequant_at(slot, i + 1, af[4 * i + 4], af[4 * i + 5], af[4 * i + 6], af[4 * i + 7]);
        }
        __syncthreads();
        issue_at(c, c + 3, (slot + 3) & (kStages - 1));
        if (slot == kStages - 1) parity ^= 1;
        if (slot < kStages - 1 || c + 1 < nstage) {
          mbar_wait(bar_addr + ((slot + 1) & (kStages - 1)) * 8, parity);
          dequant_at((slot + 1) & (kStages - 1), 0, af[0], af[1], af[2], af[3]);
        }
      }
    }
    // A large next tile's first three stages stream under this tile's write-out, which therefore
    // stages its results behind the stage buffers (xbuf).
    if (tid == 0) {
      int e2 = e, cj2, rb2;
      s_tile[1] = tile_at(*s_tile, e2, cj2, rb2) > 160;
      if (s_tile[1] != 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) load(j, j, rb2, cj2 * 2, e2 * (K >> 4));
      }
    }
  } else if constexpr (kAS != kMidActStage) {
    // gemm_kernel's tiles of up to 160 routes: kC stages with weights and scales (a super-stage)
    // share a slot and one mbarrier, set up anew per tile.
    constexpr int kC = ss_chunks(TN);
    constexpr int kSSlots = ss_slots(kAS, TN);
    constexpr int kA = (64 << kBox) * 128;
    constexpr int kOffW = kC * kA;
    constexpr int kOffS = kOffW + kC * kWStage;
    constexpr int kSlotBytes = ss_slot_bytes(TN);
    const uint32_t bar2 = bar_addr + kStages * 8;
    const uint8_t* wb2 = wbuf - kStages * kAS + kOffW;
    const uint8_t* sb2 = sbuf - kStages * (kAS + kWStage) + kOffS;
    const int nss = nstage / kC;
    const int claim_ss = max(nss - 8 / kC, 0);
    if (tid == 0) {
#pragma unroll
      for (int j = 0; j < kSSlots; ++j) mbar_init(bar2 + 8 * j, 1);
      mbar_init_fence();
    }
    __syncthreads();
    auto issue2 = [&](int ss) {
      if (ss < nss) {
        const uint32_t slot = ss % kSSlots;
        const uint32_t base = buf_addr + slot * kSlotBytes;
        const uint32_t bar = bar2 + slot * 8;
        if (tid == 0) {
          mbar_expect_tx(bar, kSlotBytes);
#pragma unroll
          for (int j = 0; j < kC; ++j) tma_load_2d(base + j * kA, &p.map_a[kBox], bar, (ss * kC + j) * 64, row_begin);
        } else if (tid == 32) {
          tma_load_3d(base + kOffW, &p.map_wss[kC / 4], bar, 0, wy, kt0 + ss * 4 * kC);
        } else if (tid == 64) {
          tma_load_3d(base + kOffS, &p.map_sss[kC / 4], bar, 0, wy, kt0 + ss * 4 * kC);
        }
      }
    };
    auto wait2 = [&](int ss) { mbar_wait(bar2 + (ss % kSSlots) * 8, (ss / kSSlots) & 1); };
    auto dequant2 = [&](int ss, int step, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
      const int off = (ss % kSSlots) * kSlotBytes;
      const uint32_t q = *(const uint32_t*)(wb2 + off + step * 1024);
      const uint32_t sw = *(const uint32_t*)(sb2 + off + step * 128);
      dequant_step(q, sw, odd_warp, a0, a1, a2, a3);
    };
    uint32_t af[2][16];
#pragma unroll
    for (int j = 0; j < kSSlots; ++j) issue2(j);
    wait2(0);
#pragma unroll
    for (int i = 0; i < 4; ++i) dequant2(0, i, af[0][4 * i], af[0][4 * i + 1], af[0][4 * i + 2], af[0][4 * i + 3]);
#pragma unroll
    for (int i = 0; i < kAcc; ++i) fence_reg(acc[i]);

    for (int ss = 0; ss < nss; ++ss) {
      const uint32_t abase = buf_addr + (ss % kSSlots) * kSlotBytes;
#pragma unroll
      for (int q = 0; q < kC; ++q) {
        const int s = q & 1;
        const uint64_t desc =
            ((uint64_t)(abase + q * kA) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
#pragma unroll
        for (int i = 0; i < 16; ++i) fence_reg(af[s][i]);
        wgmma_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wgmma_rs<TN>(acc, af[s][4 * i], af[s][4 * i + 1], af[s][4 * i + 2], af[s][4 * i + 3], desc + 2 * i);
        }
        wgmma_commit();
        if (q < kC - 1 || ss + 1 < nss) {
          if (q == kC - 1) wait2(ss + 1);
          const int ss1 = q < kC - 1 ? ss : ss + 1;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int step = (4 * (q + 1) + i) & (4 * kC - 1);
            dequant2(ss1, step, af[1 - s][4 * i], af[1 - s][4 * i + 1], af[1 - s][4 * i + 2], af[1 - s][4 * i + 3]);
          }
        }
        wgmma_wait<0>();
#pragma unroll
        for (int i = 0; i < 16; ++i) fence_reg(af[s][i]);
      }
      __syncthreads();
      if (tid == 0 && ss == claim_ss) *s_tile = atomicAdd(p.next_tile, 1);
      issue2(ss + kSSlots);
    }
  } else {
    // tile_kernel uses plain stages. A 160-route tile has registers for one set of fragments only.
    constexpr int kSets = (TN > 128 && kAS < kActStage) ? 1 : 2;
    uint32_t af[kSets][16];
    uint32_t parity = (gbase / kStages) & 1;
#pragma unroll
    for (int i = 0; i < kStages; ++i) issue_at(-1, i, i);
    mbar_wait(bar_addr, parity);
#pragma unroll
    for (int i = 0; i < 4; ++i) dequant_at(0, i, af[0][4 * i], af[0][4 * i + 1], af[0][4 * i + 2], af[0][4 * i + 3]);
#pragma unroll
    for (int i = 0; i < kAcc; ++i) fence_reg(acc[i]);

    for (int c4 = 0; c4 < nstage; c4 += kStages) {
#pragma unroll
      for (int slot = 0; slot < kStages; ++slot) {
        const int c = c4 + slot;
        const int s = slot & (kSets - 1);
        const int sn = (slot + 1) & (kSets - 1);
        const int next = (slot + 1) & (kStages - 1);
        const uint32_t desc = desc0 + slot * (kAS >> 4);
#pragma unroll
        for (int i = 0; i < 16; ++i) fence_reg(af[s][i]);
        wgmma_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint64_t d = kDescHi | (desc + 2 * i);
          wgmma_rs<TN>(acc, af[s][4 * i], af[s][4 * i + 1], af[s][4 * i + 2], af[s][4 * i + 3], d);
        }
        wgmma_commit();
        if (slot == kStages - 1) parity ^= 1;
        if constexpr (kSets == 1) {
          wgmma_wait<0>();
#pragma unroll
          for (int i = 0; i < 16; ++i) fence_reg(af[0][i]);
        }
        if (slot < kStages - 1 || c + 1 < nstage) {
          mbar_wait(bar_addr + next * 8, parity);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dequant_at(next, i, af[sn][4 * i], af[sn][4 * i + 1], af[sn][4 * i + 2], af[sn][4 * i + 3]);
          }
        }
        if constexpr (kSets == 2) {
          wgmma_wait<0>();
#pragma unroll
          for (int i = 0; i < 16; ++i) fence_reg(af[s][i]);
        }
        __syncthreads();
        issue_at(c, c + 4, slot);
      }
    }
  }
  if (!p.fuse_silu) s_crow[tid] = p.sorted[row_begin + min(tid, nrows - 1)];
  wgmma_wait<0>();
#pragma unroll
  for (int i = 0; i < kAcc; ++i) fence_reg(acc[i]);

  const nv_bfloat16 gs1 = *(const nv_bfloat16*)(p.gs + e);
  const nv_bfloat162 gs2 = __bfloat162bfloat162(gs1);
  uint8_t* xbuf = const_cast<uint8_t*>(smem_base) + (buf_addr - smem_base_addr) +
                  (TN >= 192 ? kStages * (kAS + kWStage + kSStage) : 0);
  const int tok0 = 2 * (lane & 3);
  constexpr int kXRow = 128 + 16;
  constexpr int kXRowP = 256 + 16;
  if (p.fuse_silu) {
    // A thread's columns (c, c + 8) are the gate and the up of one output: silu(gate) * up with
    // the FP32 operations of the activation kernel (elementwise/activation.cuh).
    __syncthreads();
    uint8_t* xdst = xbuf + tok0 * kXRow + 2 * (32 * wg + 8 * cw + cg);
    constexpr int kB = (TN > 128 && kAS < kActStage) ? 8 : 16;
#pragma unroll
    for (int b = 0; b < TN / 8; b += kB / 2) {
      float g[kB], u[kB], x[kB];
#pragma unroll
      for (int k = 0; k < kB; ++k) {
        const int v0 = k & 1, v2 = b + (k >> 1);
        if (v2 < TN / 8) {
          nv_bfloat162 r;
          r.x = __float2bfloat16(acc[v0 + 4 * v2]);
          r.y = __float2bfloat16(acc[v0 + 2 + 4 * v2]);
          r = __hmul2(r, gs2);
          const uint32_t bits = *(const uint32_t*)(&r);
          g[k] = __uint_as_float(bits << 16);
          u[k] = __uint_as_float(bits & 0xFFFF0000u);
        }
      }
#pragma unroll
      for (int k = 0; k < kB; ++k) {
        if (b + (k >> 1) < TN / 8) x[k] = expf(-g[k]);
      }
#pragma unroll
      for (int k = 0; k < kB; ++k) {
        if (b + (k >> 1) < TN / 8) x[k] = g[k] / (1.0f + x[k]);
      }
#pragma unroll
      for (int k = 0; k < kB; ++k) {
        const int row = (k & 1) + 8 * (b + (k >> 1));
        if (b + (k >> 1) < TN / 8) {
          const nv_bfloat16 r = __float2bfloat16_rn(x[k] * u[k]);
          *(uint16_t*)(xdst + row * kXRow) = *(const uint16_t*)(&r);
        }
      }
    }
    __syncthreads();
    const int prow = tid >> 3;
    const int piece = (tid & 7) * 16;
    uint8_t* gdst = (uint8_t*)(p.c) + int64_t(row_begin) * N + cj * 128 + piece;
#pragma unroll
    for (int q = 0; q < (TN + 31) / 32; ++q) {
      const int row = min(q * 32 + prow, nrows - 1);
      *(uint4*)(gdst + int64_t(row) * N) =
          *(const uint4*)(xbuf + row * kXRow + piece);
    }
    return;
  }
  __syncthreads();
  uint8_t* xdst = xbuf + tok0 * kXRowP + 2 * (64 * wg + 16 * cw + cg);
#pragma unroll
  for (int v2 = 0; v2 < TN / 8; ++v2) {
#pragma unroll
    for (int v0 = 0; v0 < 2; ++v0) {
      nv_bfloat162 r;
      r.x = __float2bfloat16(acc[v0 + 4 * v2]);
      r.y = __float2bfloat16(acc[v0 + 2 + 4 * v2]);
      r = __hmul2(r, gs2);
      nv_bfloat16* dst = (nv_bfloat16*)(xdst + (v0 + 8 * v2) * kXRowP);
      dst[0] = r.x;
      dst[8] = r.y;
    }
  }
  __syncthreads();
  const int prow = tid >> 4;
  const int piece = (tid & 15) * 16;
  uint8_t* gdst = (uint8_t*)(p.c) + cj * 256 + piece;
#pragma unroll
  for (int q = 0; q < TN / 16; ++q) {
    const int row = min(q * 16 + prow, nrows - 1);
    *(uint4*)(gdst + int64_t(s_crow[row]) * N * 2) =
        *(const uint4*)(xbuf + row * kXRowP + piece);
  }
}

#define SGL_RUN_TILE(TN, next) \
  run_tile<TN, kAS>(p, next, smem_raw, smem_addr, buf_addr, s_crow, s_tile, e, cj, row_begin, nrows, gbase)

// kSmall = false runs every tile, or with split_small all but the experts' last tiles of at most
// kSmallRows routes, which a second launch (kSmall = true) runs at two CTAs per SM. CTAs claim
// tiles from a counter, so the launch shape does not depend on the routing.
template <bool kSmall>
__launch_bounds__(kThreads, kSmall ? 2 : 1) __global__ void gemm_kernel(const GemmParams __grid_constant__ p) {
  constexpr int kAS = kSmall ? kSmallActStage : kActStage;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ int32_t s_off[kMaxExperts + 1];
  __shared__ int32_t s_tpre[kMaxExperts + 1];
  __shared__ int32_t s_crow[kMaxRows];
  __shared__ int32_t s_tile[2];  // the CTA's next tile; whether its first stages are streaming already

  const int tid = threadIdx.x;
  const int E = p.num_experts;
  const int ncol = p.size_n >> 7;
  const uint32_t nstage = uint32_t(p.size_k >> 6);
  const uint32_t smem_addr = uint32_t(__cvta_generic_to_shared(smem_raw));
  const uint32_t buf_addr = (smem_addr + 1023u) & ~1023u;

  if (tid <= E) s_off[tid] = p.offs[tid];
  if (tid == 0) {
    const uint32_t bar_addr = buf_addr + stage_bytes(kAS);
#pragma unroll
    for (int i = 0; i < kStages; ++i) mbar_init(bar_addr + 8 * i, 1);
    mbar_init_fence();
  }
  __syncthreads();
  if (tid == 0) {
    int total = 0;
    for (int e = 0; e < E; ++e) {
      s_tpre[e] = total;
      const int m = s_off[e + 1] - s_off[e];
      const int rem = m % kMaxRows;
      const int small_tail = (p.split_small && rem > 0 && rem <= kSmallRows) ? 1 : 0;
      const int row_tiles = kSmall ? small_tail : (m + kMaxRows - 1) / kMaxRows - small_tail;
      total += row_tiles * ncol;
    }
    s_tpre[E] = total;
  }
  __syncthreads();

  const int total = s_tpre[E];
  int e = 0;
  uint32_t gbase = 0;
  if (tid == 0) {
    s_tile[0] = atomicAdd(p.next_tile, 1);
    s_tile[1] = 0;
  }
  __syncthreads();
  auto tile_at = [&](int t, int& e, int& cj, int& row_begin) {
    if (t >= total) return 0;
    while (t >= s_tpre[e + 1]) ++e;
    const int tl = t - s_tpre[e];
    cj = tl % ncol;
    const int m = s_off[e + 1] - s_off[e];
    const int ti = kSmall ? m / kMaxRows : tl / ncol;
    row_begin = s_off[e] + ti * kMaxRows;
    return min(kMaxRows, s_off[e + 1] - row_begin);
  };
  for (;;) {
    int cj, row_begin;
    const int nrows = tile_at(s_tile[0], e, cj, row_begin);
    if (nrows == 0) break;
    if (nrows <= 16) {
      SGL_RUN_TILE(16, tile_at);
    } else if (nrows <= 32) {
      SGL_RUN_TILE(32, tile_at);
    } else if (nrows <= 48) {
      SGL_RUN_TILE(48, tile_at);
    } else if (kSmall || nrows <= 64) {
      SGL_RUN_TILE(64, tile_at);
    } else {
      if constexpr (!kSmall) {
        if (nrows <= 96) {
          SGL_RUN_TILE(96, tile_at);
        } else if (nrows <= 128) {
          SGL_RUN_TILE(128, tile_at);
        } else if (nrows <= 160) {
          SGL_RUN_TILE(160, tile_at);
        } else if (nrows <= 192) {
          SGL_RUN_TILE(192, tile_at);
        } else if (nrows <= 224) {
          SGL_RUN_TILE(224, tile_at);
        } else {
          SGL_RUN_TILE(256, tile_at);
        }
      }
    }
    if (nrows > 160) gbase += nstage;
    __syncthreads();
  }
}

// Runs every tile of a projection: full tiles first, then the experts' last tiles, cheapest last.
__launch_bounds__(kThreads, 2) __global__ void tile_kernel(const GemmParams __grid_constant__ p) {
  constexpr int kAS = kMidActStage;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ int32_t s_off[kMaxExperts + 1];
  __shared__ int32_t s_tpre[kMaxExperts + 1];
  __shared__ int32_t s_order[kMaxExperts];  // the experts with a partial last tile, most routes first
  __shared__ int32_t s_crow[kMaxRows];
  __shared__ int32_t s_tile[1];
  __shared__ int32_t s_nlast;

  const int tid = threadIdx.x;
  const int E = p.num_experts;
  const int ncol = p.size_n >> 7;
  const uint32_t nstage = uint32_t(p.size_k >> 6);
  const uint32_t smem_addr = uint32_t(__cvta_generic_to_shared(smem_raw));
  const uint32_t buf_addr = (smem_addr + 1023u) & ~1023u;

  if (tid <= E) s_off[tid] = p.offs[tid];
  if (tid == 0) {
    const uint32_t bar_addr = buf_addr + stage_bytes(kAS);
#pragma unroll
    for (int i = 0; i < kStages; ++i) mbar_init(bar_addr + 8 * i, 1);
    mbar_init_fence();
  }
  __syncthreads();
  if (tid < E) {
    const int rem = (s_off[tid + 1] - s_off[tid]) % kMidRows;
    if (rem > 0) {
      int rank = 0;
      for (int j = 0; j < E; ++j) {
        const int rj = (s_off[j + 1] - s_off[j]) % kMidRows;
        if (rj > rem || (rj == rem && j < tid)) ++rank;
      }
      s_order[rank] = tid;
    }
  }
  if (tid == 0) {
    int total = 0, nlast = 0;
    for (int e = 0; e < E; ++e) {
      s_tpre[e] = total;
      const int m = s_off[e + 1] - s_off[e];
      total += (m / kMidRows) * ncol;
      if (m % kMidRows != 0) ++nlast;
    }
    s_tpre[E] = total;
    s_nlast = nlast;
  }
  __syncthreads();

  const int total_full = s_tpre[E];
  const int total = total_full + s_nlast * ncol;
  int ef = 0;
  uint32_t gbase = 0;
  if (tid == 0) s_tile[0] = atomicAdd(p.next_tile, 1);
  __syncthreads();
  for (;;) {
    const int t = s_tile[0];
    if (t >= total) break;
    int e, ti, cj;
    if (t < total_full) {
      while (t >= s_tpre[ef + 1]) ++ef;
      e = ef;
      cj = (t - s_tpre[e]) % ncol;
      ti = (t - s_tpre[e]) / ncol;
    } else {
      e = s_order[(t - total_full) / ncol];
      cj = (t - total_full) % ncol;
      ti = (s_off[e + 1] - s_off[e]) / kMidRows;
    }
    const int row_begin = s_off[e] + ti * kMidRows;
    const int nrows = min(kMidRows, s_off[e + 1] - row_begin);
    if (nrows <= 16) {
      SGL_RUN_TILE(16, nullptr);
    } else if (nrows <= 32) {
      SGL_RUN_TILE(32, nullptr);
    } else if (nrows <= 48) {
      SGL_RUN_TILE(48, nullptr);
    } else if (nrows <= 64) {
      SGL_RUN_TILE(64, nullptr);
    } else if (nrows <= 96) {
      SGL_RUN_TILE(96, nullptr);
    } else if (nrows <= 128) {
      SGL_RUN_TILE(128, nullptr);
    } else {
      SGL_RUN_TILE(160, nullptr);
    }
    gbase += nstage;
    __syncthreads();
  }
}

#undef SGL_RUN_TILE

struct PlaceParams {
  const uint4* src[16];  // [tokens, K] BF16 in runs of `shard` rows
  uint4* __restrict__ dst;  // [tokens * top_k, K] BF16: row pos[t][s] = row t (normalised)
  const uint4* __restrict__ weight;  // [K] BF16 norm weight, or null: rows are copied as they are
  const int32_t* __restrict__ pos;  // [tokens, top_k] each route's place in the grouped order, or < 0
  int tokens;
  int top_k;
  int chunks;  // 16-byte chunks of a row
  int shard;
  float eps;
};

SGL_DEVICE uint32_t bf16_round_bits(float v) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

// Writes the activations in grouped order: a warp per token row copies it to each of its local
// routes. With `weight` (K = 4096) it RMS-normalises the row first (see nvfp4_prefill_place).
__launch_bounds__(kPlaceThreads) __global__ void place_kernel(const PlaceParams __grid_constant__ p) {
  const int lane = threadIdx.x & 31;
  int row = blockIdx.x * (kPlaceThreads / 32) + (threadIdx.x >> 5);
  if (row >= p.tokens) return;
  const int runs = p.tokens / p.shard;
  row = row / runs + row % runs * p.shard;
  const uint4* src = p.src[row / p.shard];
  if (!src) return;  // placed by another launch
  src += int64_t(row % p.shard) * p.chunks;
  const int32_t* at = p.pos + int64_t(row) * p.top_k;
  int live = 0;
  for (int s = 0; s < p.top_k; ++s) live |= at[s] >= 0;
  if (!live) return;
  if (p.weight == nullptr) {
    for (int s = 0; s < p.top_k; ++s) {
      const int64_t to = at[s];
      if (to < 0) continue;
      for (int i = lane; i < p.chunks; i += 32) p.dst[to * p.chunks + i] = src[i];
    }
    return;
  }
  uint32_t x[16][4];
  float acc[2] = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint4 v = src[lane + 32 * j];
    x[j][0] = v.x, x[j][1] = v.y, x[j][2] = v.z, x[j][3] = v.w;
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const float lo = __uint_as_float(x[j][v] << 16), hi = __uint_as_float(x[j][v] & 0xFFFF0000u);
      acc[j & 1] = fmaf(hi, hi, fmaf(lo, lo, acc[j & 1]));
    }
  }
#pragma unroll
  for (int c = 0; c < 2; ++c) {
#pragma unroll
    for (int o = 1; o < 32; o *= 2) acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xFFFFFFFFu, acc[c], o));
  }
  const float rstd = rsqrtf(__fadd_rn(__fadd_rn(acc[0], acc[1]) / 4096.0f, p.eps));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint4 w4 = p.weight[lane + 32 * j];
    const uint32_t w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const float lo =
          __fmul_rn(__fmul_rn(__uint_as_float(x[j][v] << 16), rstd), __fadd_rn(__uint_as_float(w[v] << 16), 0.0f));
      const float hi = __fmul_rn(
          __fmul_rn(__uint_as_float(x[j][v] & 0xFFFF0000u), rstd),
          __fadd_rn(__uint_as_float(w[v] & 0xFFFF0000u), 0.0f));
      x[j][v] = bf16_round_bits(lo) | (bf16_round_bits(hi) << 16);
    }
  }
  for (int s = 0; s < p.top_k; ++s) {
    if (at[s] < 0) continue;
    uint4* dst = p.dst + int64_t(at[s]) * p.chunks + lane;
#pragma unroll
    for (int j = 0; j < 16; ++j) dst[32 * j] = make_uint4(x[j][0], x[j][1], x[j][2], x[j][3]);
  }
}

struct SortParams {
  const int32_t* __restrict__ ids;  // [numel] local expert of each route, or < 0
  int32_t* __restrict__ cta_counts;  // [grid, E] scratch
  int32_t* __restrict__ offs;  // [E + 1] out, then the tile counters (zeroed)
  int32_t* __restrict__ sorted;  // [numel] out (only the first offs[E] entries are written)
  int32_t* __restrict__ pos;  // [numel] out: each route's index in `sorted`, or -1
  int numel;
  int num_experts;
  int lo, hi, shift;
};

// Routes [lo, hi) of the first num_experts - shift groups go `shift` groups up: whole tiles of
// kMaxRows, and a last partial one where that adds no tile (route_scatter_kernel).
SGL_DEVICE int route_group_of(const SortParams& p, int i) {
  const int e = p.ids[i];
  return i >= p.lo && i < p.hi && uint32_t(e) < uint32_t(p.num_experts - p.shift) ? e + p.shift : e;
}

__launch_bounds__(kSortThreads) __global__ void route_count_kernel(const SortParams __grid_constant__ p) {
  __shared__ int32_t cnt[kMaxExperts];
  const int tid = threadIdx.x;
  const int E = p.num_experts;
  if (tid < E) cnt[tid] = 0;
  __syncthreads();
  const int begin = blockIdx.x * kSortChunk;
  const int end = min(begin + kSortChunk, p.numel);
  for (int i = begin + tid; i < end; i += kSortThreads) {
    const int32_t e = route_group_of(p, i);
    if ((uint32_t)(e) < uint32_t(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < E) p.cta_counts[blockIdx.x * E + tid] = cnt[tid];
}

__launch_bounds__(kSortThreads) __global__ void route_scatter_kernel(const SortParams __grid_constant__ p) {
  __shared__ int32_t cur[kMaxExperts];
  __shared__ int32_t tot[kMaxExperts + 1];
  const int tid = threadIdx.x;
  const int E = p.num_experts;
  if (tid < E) {
    int total = 0, before = 0;
    for (int g = 0; g < int(gridDim.x); ++g) {
      const int32_t n = p.cta_counts[g * E + tid];
      if (g < int(blockIdx.x)) before += n;
      total += n;
    }
    tot[tid] = total;
    cur[tid] = before;
  }
  __syncthreads();
  if (tid == 0) {
    for (int g = p.shift; g < E; ++g) {
      const int b = tot[g] % kMaxRows, r = (tot[g - p.shift] + tot[g]) % kMaxRows;
      const int full = r > 0 && b >= r ? tot[g] : tot[g] - b;
      tot[g - p.shift] += tot[g] - full;
      cur[g - p.shift] += max(cur[g] - full, 0);
      tot[g] = full;
    }
    int start = 0;
    for (int e = 0; e < E; ++e) {
      const int n = tot[e];
      tot[e] = start;
      cur[e] += start;
      start += n;
    }
    tot[E] = start;
  }
  __syncthreads();
  if (blockIdx.x == 0 && tid <= E + kTileCounters) p.offs[tid] = tid <= E ? tot[tid] : 0;
  const int begin = blockIdx.x * kSortChunk;
  const int end = min(begin + kSortChunk, p.numel);
  for (int i = begin + tid; i < end; i += kSortThreads) {
    const int32_t e = route_group_of(p, i);
    int32_t at = -1;
    if ((uint32_t)(e) < uint32_t(E)) {
      at = atomicAdd(&cur[e], 1);
      if (e >= p.shift && at >= tot[e + 1]) at = atomicAdd(&cur[e - p.shift], 1);
      p.sorted[at] = i;
    }
    p.pos[i] = at;
  }
}

struct FetchParams {
  const uint4* src[6][8];  // a tensor's runs (the ranks' copies), in blocks of `chunks` 16-byte chunks
  uint4* dst[6];  // [slots] blocks
  int chunks[6];
  const int32_t* sel;  // [slots, 2]: the run and the block slot y takes, or -1
  int count;
};

__global__ void steal_kernel(const FetchParams __grid_constant__ p) {
  const int32_t* at = p.sel + 2 * blockIdx.y;
  if (at[0] < 0) return;
  const int n = gridDim.x * blockDim.x;
  for (int t = 0; t < p.count; ++t) {
    const int chunks = p.chunks[t];
    const uint4* src = p.src[t][at[0]] + int64_t(at[1]) * chunks;
    uint4* dst = p.dst[t] + int64_t(blockIdx.y) * chunks;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += kFetchDepth * n) {
      uint4 v[kFetchDepth];
#pragma unroll
      for (int j = 0; j < kFetchDepth; ++j)
        if (i + j * n < chunks) v[j] = src[i + j * n];
#pragma unroll
      for (int j = 0; j < kFetchDepth; ++j)
        if (i + j * n < chunks) dst[i + j * n] = v[j];
    }
  }
}

struct StealParams {
  const int32_t* ids;  // [rows, top_k] global expert ids (-1: none)
  const int32_t* base;  // [256] this rank's local id of an expert, or -1
  int32_t* lmap;  // [16, 258] out, by row % 16: the same with the taken routes (slot s: 32 + s); 256 and 257 are -1
  int64_t* own;  // [16, 258] out: the rank that runs an expert's routes of those rows
  int32_t* sel;  // [slots, 2] out: the rank and local expert a slot of this rank takes, or -1
  int rows, slots, rank, step;  // step: int32s per row of ids (16: the gathered ids | scores)
};

struct MapParams {
  const int32_t* in;  // [rows, 16]: a row's 8 global ids, then its 8 scores
  const int32_t* lmap;  // StealParams' lmap (step 258), or [257] for every row (step 0)
  const int64_t* own;  // StealParams' own; unread at step 0 (an expert's rank is id / 32)
  int32_t *ids, *scores, *lids;  // [rows, 8] out: the two halves, and this rank's local ids
  uint64_t* mask;  // [rows, 8 x 16 bytes] out: byte r is set where rank r runs a route of the row
  int rows, step;
};

__global__ void route_map_kernel(const MapParams p) {
  // A thread per route (few loads in a row); a row's 8 routes are 8 lanes of a warp.
  const int t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 8, k = t % 8;
  uint64_t m = 0;
  if (i < p.rows) {
    const int id = p.in[i * 16 + k], at = i % 16 * p.step + (id < 0 ? 256 : id);  // 256: a table's -1
    p.ids[t] = id;
    p.scores[t] = p.in[i * 16 + 8 + k];
    p.lids[t] = p.lmap[at];
    if (id >= 0) m = 1ull << 8 * (p.step ? p.own[at] : id / 32);
  }
  for (int o = 1; o < 8; o *= 2) m |= __shfl_xor_sync(~0u, m, o);
  if (i < p.rows) p.mask[i * 16 + 2 * k] = m, p.mask[i * 16 + 2 * k + 1] = 0;
}

// Plans which rank runs which routes. Layout (the caller checks): 8 ranks x 32 experts, top_k 8,
// under 2^15 rows. Bands (row % 16) of an expert's routes move from the costliest rank to the
// cheapest with a free weight slot; every route still runs once. The ranks must reach one plan:
// all compute it from the same ids with the same operations in the same order;
// p.rank only selects what is written.
__global__ void steal_plan_kernel(const StealParams p) {
  __shared__ int cnt[256];  // an expert's routes, and << 16 those alone at its rank in their row
  const int tid = threadIdx.x;
  if (tid < 256) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < p.rows; i += blockDim.x) {
    uint32_t at = 0;  // a nibble per rank: the row's routes there
    const int4* v = (const int4*)(p.ids + i * p.step);  // two loads a row (rows are 16-byte aligned)
    const int4 a = v[0], b = v[1];
    const int id[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    for (int k = 0; k < 8; ++k)
      if (id[k] >= 0) at += 1u << id[k] / 32 * 4;
    for (int k = 0; k < 8; ++k)
      if (id[k] >= 0) atomicAdd(&cnt[id[k]], (at >> id[k] / 32 * 4 & 15) == 1 ? 65537 : 1);
  }
  for (int i = tid; i < 16 * 258; i += blockDim.x) {
    p.own[i] = i % 258 / 32;
    p.lmap[i] = i % 258 < 256 ? p.base[i % 258] : -1;
  }
  __syncthreads();
  if (tid >= 32) return;
  float cost[8];
  int used[8], kept[8];
  // Under 12,288 rows a light rank's own multiplies end before its slots' weights are here, and
  // what it takes then runs after them: a slot costs three times as much there.
  const float slot = p.rows < 12288 ? 3 * kSlotCost : kSlotCost;
  for (int r = 0; r < 8; ++r) {
    int c = (cnt[r * 32 + tid] & 65535) * 73 + (cnt[r * 32 + tid] >> 16) * 10;
    for (int o = 16; o; o /= 2) c += __shfl_xor_sync(~0u, c, o);
    cost[r] = c / 64.f, used[r] = 0, kept[r] = 16;
  }
  if (tid < p.slots) p.sel[2 * tid] = -1;
  for (;;) {
    int h = 0, l = -1;
    float mean = 0, off;
    for (int r = 0; r < 8; ++r) {
      mean += cost[r] / 8;
      if (cost[r] > cost[h]) h = r;
      if (used[r] < p.slots && (l < 0 || cost[r] < cost[l])) l = r;
    }
    if (l < 0) break;
    auto room = [&](int j) {
      off = 1 + .3f * (cnt[j] >> 16) / max(cnt[j] & 65535, 1);
      return min((cost[h] - mean) / off, (mean - cost[l] - slot) / 1.15f) * 16;
    };
    int j = h * 32 + tid, c = cnt[j] & 65535;
    int best = kept[h] && c && c <= room(j) ? c << 10 | tid << 5 | kept[h] : -1;
    for (int o = 16; o; o /= 2) best = max(best, __shfl_xor_sync(~0u, best, o));
    if (best < 0 || cost[h] - mean < mean / 64) break;
    j = h * 32 + (best >> 5 & 31), c = best >> 10;
    const int s = used[l]++, n = min(best & 31, int(room(j) / c)), b = (best & 31) - 1 - tid;
    if (tid < n) p.own[b * 258 + j] = l, p.lmap[b * 258 + j] = l == p.rank ? 32 + s : -1;
    if (tid == j % 32) kept[h] -= n;
    cost[h] -= n * c / 16.f * off;
    cost[l] += n * c / 16.f * 1.15f + slot;
    if (tid == 0 && l == p.rank) p.sel[2 * s] = h, p.sel[2 * s + 1] = j % 32;
  }
}

inline void encode_tensor_map(
    CUtensorMap* map,
    CUtensorMapDataType dtype,
    int rank,
    const void* addr,
    const cuuint64_t* dims,
    const cuuint64_t* strides,
    const cuuint32_t* box,
    CUtensorMapSwizzle swizzle) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (encode == nullptr) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    CHECK_CUDA(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(
        status == cudaDriverEntryPointSuccess && fn != nullptr, "cuTensorMapEncodeTiled is not available");
    encode = (PFN_cuTensorMapEncodeTiled_v12000)(fn);
  }
  const cuuint32_t steps[3] = {1, 1, 1};
  const CUresult result = encode(
      map,
      dtype,
      (cuuint32_t)(rank),
      const_cast<void*>(addr),
      dims,
      strides,
      box,
      steps,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(result == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with ", static_cast<int>(result));
}

}  // namespace nvfp4_prefill

}  // namespace muse_spark

inline void muse_spark_nvfp4_prefill_route_group(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView cta_counts,
    tvm::ffi::TensorView offs,
    tvm::ffi::TensorView sorted,
    tvm::ffi::TensorView pos,
    int64_t num_experts,
    int64_t lo,
    int64_t hi,
    int64_t shift) {
  using namespace host;
  namespace k = muse_spark::nvfp4_prefill;

  SymbolicSize numel_{"numel"};
  SymbolicSize counts_{"counts"};
  SymbolicSize offs_{"offs"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({numel_}).with_dtype<int32_t>().with_device(device_).verify(ids).verify(sorted).verify(pos);
  TensorMatcher({counts_}).with_dtype<int32_t>().with_device(device_).verify(cta_counts);
  TensorMatcher({offs_}).with_dtype<int32_t>().with_device(device_).verify(offs);

  const int numel = int(numel_.unwrap());
  const int E = int(num_experts);
  const int grid = (numel + k::kSortChunk - 1) / k::kSortChunk;
  RuntimeCheck(
      E > 0 && E <= k::kMaxExperts && numel > 0 && counts_.unwrap() >= int64_t(grid) * E &&
          offs_.unwrap() >= E + 1 + k::kTileCounters,
      "bad routing sizes");

  const k::SortParams params{
      .ids = (const int32_t*)(ids.data_ptr()),
      .cta_counts = (int32_t*)(cta_counts.data_ptr()),
      .offs = (int32_t*)(offs.data_ptr()),
      .sorted = (int32_t*)(sorted.data_ptr()),
      .pos = (int32_t*)(pos.data_ptr()),
      .numel = numel,
      .num_experts = E,
      .lo = int(lo),
      .hi = int(hi),
      .shift = int(shift),
  };
  const DLDevice device = device_.unwrap();
  LaunchKernel(dim3(grid), k::kSortThreads, device, 0)(k::route_count_kernel, params);
  LaunchKernel(dim3(grid), k::kSortThreads, device, 0)(k::route_scatter_kernel, params);
}

inline void muse_spark_nvfp4_prefill_place(
    tvm::ffi::TensorView src,
    tvm::ffi::TensorView ptrs,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView dst,
    tvm::ffi::TensorView weight,
    double eps) {
  using namespace host;
  namespace k = muse_spark::nvfp4_prefill;

  SymbolicSize numel_{"numel"};
  SymbolicSize tokens_{"tokens"};
  SymbolicSize rows_{"rows"};
  SymbolicSize top_k_{"top_k"};
  SymbolicSize K{"size_k"};
  SymbolicSize W{"weight"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({tokens_, top_k_}).with_dtype<int32_t>().with_device(device_).verify(pos);
  TensorMatcher({rows_, K}).with_dtype<bf16_t>().with_device(device_).verify(src);
  TensorMatcher({numel_, K}).with_dtype<bf16_t>().with_device(device_).verify(dst);
  TensorMatcher({W}).with_dtype<bf16_t>().with_device(device_).verify(weight);

  const int tokens = int(tokens_.unwrap());
  const int size_k = int(K.unwrap());
  const bool norm = W.unwrap() != 0;
  const int64_t runs = ptrs.size(0);
  RuntimeCheck(
      tokens > 0 && numel_.unwrap() >= tokens_.unwrap() * top_k_.unwrap() && runs <= 16 &&
          rows_.unwrap() * runs == tokens && size_k % 256 == 0 && (!norm || (size_k == 4096 && W.unwrap() == 4096)) &&
          ((uintptr_t)(src.data_ptr()) | (uintptr_t)(dst.data_ptr()) |
           (norm ? (uintptr_t)(weight.data_ptr()) : 0)) % 16 == 0,
      "bad arguments");

  k::PlaceParams params{
      .dst = (uint4*)(dst.data_ptr()),
      .weight = norm ? (const uint4*)(weight.data_ptr()) : nullptr,
      .pos = (const int32_t*)(pos.data_ptr()),
      .tokens = tokens,
      .top_k = int(top_k_.unwrap()),
      .chunks = size_k / 8,
      .shard = int(rows_.unwrap()),
      .eps = float(eps),
  };
  for (int g = 0; g < runs; ++g) params.src[g] = ((const uint4**)(ptrs.data_ptr()))[g];
  constexpr int kRows = k::kPlaceThreads / 32;
  LaunchKernel(dim3((tokens + kRows - 1) / kRows), k::kPlaceThreads, device_.unwrap(), 0)(k::place_kernel, params);
}

inline void muse_spark_nvfp4_prefill_steal(tvm::ffi::TensorView ptrs, tvm::ffi::TensorView sel, int64_t ctas) {
  using namespace host;
  namespace k = muse_spark::nvfp4_prefill;
  k::FetchParams params{};
  params.sel = (const int32_t*)(sel.data_ptr());
  params.count = int(ptrs.size(0));
  RuntimeCheck(params.count <= 6 && ptrs.size(1) == 10 && ctas > 0, "bad arguments");
  const int64_t* at = (const int64_t*)(ptrs.data_ptr());
  for (int t = 0; t < params.count; ++t, at += 10) {
    for (int g = 0; g < 8; ++g) params.src[t][g] = (const uint4*)(at[g]);
    params.dst[t] = (uint4*)(at[8]);
    params.chunks[t] = int(at[9]);
  }
  LaunchKernel(dim3((unsigned)(ctas), (unsigned)(sel.size(0))), 1024, sel.device(), 0)(
      k::steal_kernel, params);
}

inline void muse_spark_nvfp4_prefill_steal_plan(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView base,
    tvm::ffi::TensorView lmap,
    tvm::ffi::TensorView own,
    tvm::ffi::TensorView sel,
    int64_t rank) {
  using namespace host;
  namespace k = muse_spark::nvfp4_prefill;
  const k::StealParams params{
      (const int32_t*)(ids.data_ptr()), (const int32_t*)(base.data_ptr()),
      (int32_t*)(lmap.data_ptr()), (int64_t*)(own.data_ptr()),
      (int32_t*)(sel.data_ptr()), int(ids.size(0)), int(sel.size(0)), int(rank), int(ids.size(1))};
  LaunchKernel(dim3(1), 1024, ids.device(), 0)(k::steal_plan_kernel, params);
}

inline void muse_spark_nvfp4_prefill_route_map(
    tvm::ffi::TensorView in,
    tvm::ffi::TensorView lmap,
    tvm::ffi::TensorView own,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView lids,
    tvm::ffi::TensorView mask,
    int64_t step) {
  namespace k = muse_spark::nvfp4_prefill;
  const int rows = int(ids.size(0));
  host::RuntimeCheck(in.size(1) == 16 && ids.size(1) == 8 && mask.size(1) == 128, "bad arguments");
  const k::MapParams params{
      (const int32_t*)(in.data_ptr()), (const int32_t*)(lmap.data_ptr()),
      (const int64_t*)(own.data_ptr()), (int32_t*)(ids.data_ptr()),
      (int32_t*)(scores.data_ptr()), (int32_t*)(lids.data_ptr()),
      (uint64_t*)(mask.data_ptr()), rows, int(step)};
  host::LaunchKernel(dim3((rows + 127) / 128), 1024, ids.device(), 0)(k::route_map_kernel, params);
}

inline void muse_spark_nvfp4_prefill_gemm(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView c,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView gs,
    tvm::ffi::TensorView sorted,
    tvm::ffi::TensorView offs,
    int64_t fuse_silu,
    int64_t launch_index,
    int64_t num_ctas,
    int64_t use_tile_kernel) {
  using namespace host;
  namespace k = muse_spark::nvfp4_prefill;

  SymbolicSize K{"size_k"};
  SymbolicSize N{"size_n"};
  SymbolicSize NC{"size_c"};
  SymbolicSize E{"num_experts"};
  SymbolicSize KT{"k_tiles"};
  SymbolicSize N2{"packed_n"};
  SymbolicSize numel_{"numel"};
  SymbolicSize offs_{"offs"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({numel_, K}).with_dtype<bf16_t>().with_device(device_).verify(a);
  TensorMatcher({numel_, NC}).with_dtype<bf16_t>().with_device(device_).verify(c);
  TensorMatcher({E, KT, N2}).with_dtype<int32_t>().with_device(device_).verify(w);
  TensorMatcher({E, KT, N}).with_dtype<uint8_t>().with_device(device_).verify(s);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs);
  TensorMatcher({numel_}).with_dtype<int32_t>().with_device(device_).verify(sorted);
  TensorMatcher({offs_}).with_dtype<int32_t>().with_device(device_).verify(offs);

  const int size_k = int(K.unwrap());
  const int size_n = int(N.unwrap());
  const int num_experts = int(E.unwrap());
  const int64_t k_tiles = KT.unwrap();
  const int size_c = int(NC.unwrap());
  RuntimeCheck(
      size_k % 256 == 0 && size_n % 128 == 0 && k_tiles * 16 == size_k && N2.unwrap() == 2 * size_n &&
          num_experts <= k::kMaxExperts && launch_index >= 0 && 2 * launch_index + 1 < k::kTileCounters &&
          offs_.unwrap() >= num_experts + 1 + k::kTileCounters && num_ctas >= 1 &&
          a.stride(1) == 1 && a.stride(0) == size_k && c.stride(1) == 1 && c.stride(0) == size_c &&
          size_c == (fuse_silu != 0 ? size_n / 2 : size_n) && w.is_contiguous() && s.is_contiguous() &&
          ((uintptr_t)(a.data_ptr()) | (uintptr_t)(c.data_ptr()) |
           (uintptr_t)(w.data_ptr()) | (uintptr_t)(s.data_ptr())) % 16 == 0,
      "bad shapes");

  k::GemmParams params{};
  const uint64_t rows = uint64_t(numel_.unwrap());
  for (int i = 0; i < 4; ++i) {
    const cuuint64_t dims[2] = {cuuint64_t(size_k), rows};
    const cuuint64_t strides[1] = {2ull * size_k};
    const cuuint32_t box[2] = {64, i < 3 ? 64u << i : cuuint32_t(k::kMidRows)};
    const CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
    k::encode_tensor_map(
        &params.map_a[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.data_ptr(), dims, strides, box, swizzle);
  }
  {
    const CUtensorMapSwizzle none = CU_TENSOR_MAP_SWIZZLE_NONE;
    const cuuint64_t steps_k = cuuint64_t(num_experts) * k_tiles;
    const cuuint64_t parts = cuuint64_t(size_n) / 64;
    const cuuint64_t w_dims[3] = {128, parts, steps_k};
    const cuuint64_t w_strides[2] = {512, 8ull * size_n};
    const cuuint32_t w_box[3] = {128, 2, 4};
    k::encode_tensor_map(
        &params.map_w, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, w.data_ptr(), w_dims, w_strides, w_box, none);
    const cuuint64_t s_dims[3] = {64, parts, steps_k};
    const cuuint64_t s_strides[2] = {64, (cuuint64_t)(size_n)};
    const cuuint32_t s_box[3] = {64, 2, 4};
    k::encode_tensor_map(
        &params.map_s, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, s.data_ptr(), s_dims, s_strides, s_box, none);
    for (int i = 0; i < 2; ++i) {
      const cuuint32_t w_ss[3] = {128, 2, 8u << i};
      k::encode_tensor_map(
          &params.map_wss[i], CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, w.data_ptr(), w_dims, w_strides, w_ss, none);
      const cuuint32_t s_ss[3] = {64, 2, 8u << i};
      k::encode_tensor_map(
          &params.map_sss[i], CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, s.data_ptr(), s_dims, s_strides, s_ss, none);
    }
  }
  params.c = (uint16_t*)(c.data_ptr());
  params.gs = (const uint16_t*)(gs.data_ptr());
  params.sorted = (const int32_t*)(sorted.data_ptr());
  params.offs = (const int32_t*)(offs.data_ptr());
  params.next_tile = (int32_t*)(offs.data_ptr()) + num_experts + 1 + 2 * launch_index;
  params.size_k = size_k;
  params.size_n = size_n;
  params.num_experts = num_experts;
  params.fuse_silu = fuse_silu != 0 ? 1 : 0;
  params.split_small = params.fuse_silu;

  constexpr int kSmemBytes = k::smem_bytes(k::kActStage);
  constexpr int kSmallSmemBytes = k::smem_bytes(k::kSmallActStage);
  CHECK_CUDA(cudaFuncSetAttribute(k::gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  CHECK_CUDA(cudaFuncSetAttribute(k::gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmallSmemBytes));
  const DLDevice device = device_.unwrap();
  if (use_tile_kernel != 0) {
    constexpr int kMidSmemBytes = k::smem_bytes(k::kMidActStage);
    CHECK_CUDA(cudaFuncSetAttribute(k::tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMidSmemBytes));
    LaunchKernel(dim3((unsigned)(2 * num_ctas)), k::kThreads, device, kMidSmemBytes)(k::tile_kernel, params);
    return;
  }
  LaunchKernel(dim3((unsigned)(num_ctas)), k::kThreads, device, kSmemBytes)(k::gemm_kernel<false>, params);
  if (params.split_small) {
    params.next_tile += 1;
    LaunchKernel(dim3((unsigned)(2 * num_ctas)), k::kThreads, device, kSmallSmemBytes)(
        k::gemm_kernel<true>, params);
  }
}

}  // namespace sglang
