// sm_90a wgmma MoE GEMM on Marlin NVFP4 codes or BF16: Marlin numerics, other FP32 sum order.
// moe_wna16_marlin_gemm numerics: exact BF16 weights x 2^112, FP32 accumulation, BF16 sum x BF16 global scale.
// Tile: 128 features x narrowest N (32..256) covering valid rows; 2-CTA clusters; warpgroup 0: TMA + 3 drain warps.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "silu_mul_like_stock.cuh"
#include <cstdint>

namespace sglang {

namespace marlin_nvfp4_moe_wgmma {

constexpr int kMarlinTileN = 64, kMarlinTileBytes = 512;
constexpr int kNumConsumers = 2, kBlockN = kNumConsumers * kMarlinTileN;
constexpr int kBlockM = 256;
constexpr int kBlockK = 64;
constexpr int kStepsPerStage = kBlockK / 16;
constexpr int kRowGranularity = 32;
constexpr int kClusterSize = 2;
constexpr int kNumThreads = 128 + kNumConsumers * 128;
constexpr int kProducerRegs = 40, kConsumerRegs = 232;  // 128 x 40 + 256 x 232 <= 64K registers

constexpr int kRowsBytes = kBlockM * kBlockK * 2, kRowsPerCta = kBlockM / kClusterSize;
constexpr int kGroupM = 2;
constexpr int kConsumerCodesBytes = kStepsPerStage * kMarlinTileBytes, kConsumerScalesBytes = kStepsPerStage * kMarlinTileN;
constexpr int kCodesBytes = kNumConsumers * kConsumerCodesBytes, kScalesBytes = kNumConsumers * kConsumerScalesBytes;
constexpr int kConsumerWeightBytes = kMarlinTileN * kBlockK * 2;
template <bool kBf16>
constexpr int kStageCopyBytes = kRowsBytes + (kBf16 ? kNumConsumers * kConsumerWeightBytes : kCodesBytes + kScalesBytes);
template <bool kBf16>
constexpr int kStageBytes = (kStageCopyBytes<kBf16> + 1023) / 1024 * 1024;
constexpr int kStagingBytes = kBlockM * kMarlinTileN * 2;

// Marlin's BF16 weights are 2^-126 x value; a 2^112 lift keeps FP32 sums normal.
constexpr uint32_t kScaleLiftBf16Exponent = 112u << 7;
constexpr float kGlobalScaleShift = 0x1p-112f;

struct Params {
  CUtensorMap a_map;
  CUtensorMap c_map;
  CUtensorMap codes_map, scales_map;
  CUtensorMap weights_map;
  bf16_t* __restrict__ c;
  const bf16_t* __restrict__ global_scale;
  const int32_t* __restrict__ sorted_token_ids;
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ num_tokens_post_padded;
  int32_t* __restrict__ tile_counter;
  int n, k, num_valid_tokens;
  bool c_rows_sorted;
  bool silu_and_mul;
  int64_t stride_cm;
};

struct Tile {
  int m_block, n_block;
};

SGL_DEVICE Tile tile_at(const Params& p, int tile, int first_m_block, int num_m_blocks) {
  const int num_n_pairs = p.n / (kBlockN * kClusterSize);
  const int group_first_m = tile / (kGroupM * num_n_pairs) * kGroupM;
  const int group_size_m = min(num_m_blocks - group_first_m, kGroupM);
  const int in_group = tile % (kGroupM * num_n_pairs);
  return {first_m_block + group_first_m + in_group % group_size_m,
          in_group / group_size_m * kClusterSize + static_cast<int>(blockIdx.x % kClusterSize)};
}

SGL_DEVICE int marlin_tile_of(const Params& p, int n_block, int consumer) {
  return p.silu_and_mul ? n_block + consumer * (p.n / 2 / kMarlinTileN) : n_block * kNumConsumers + consumer;
}

SGL_DEVICE void tma_load_2d(uint32_t dst, const CUtensorMap* map, int k, int row, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(k), "r"(row), "r"(device::ptx::to_shared(bar)) : "memory");
}

SGL_DEVICE void tma_load_2d_multicast(uint32_t dst, const CUtensorMap* map, int k, int row, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(k), "r"(row), "r"(device::ptx::to_shared(bar)),
               "h"(static_cast<uint16_t>((1u << kClusterSize) - 1)) : "memory");
}

SGL_DEVICE void cluster_arrive_if(uint64_t* bar, bool pred) {
  asm volatile(
      "{\n.reg .pred p;\n.reg .b32 r;\nsetp.ne.b32 p, %1, 0;\n"
      "mapa.shared::cluster.u32 r, %0, 0;\n@p mbarrier.arrive.shared::cluster.b64 _, [r];\n"
      "mapa.shared::cluster.u32 r, %0, 1;\n@p mbarrier.arrive.shared::cluster.b64 _, [r];\n}"
      ::"r"(device::ptx::to_shared(bar)), "r"(static_cast<int>(pred)) : "memory");
}

SGL_DEVICE void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;" ::: "memory");
}

SGL_DEVICE void tma_store_2d(const CUtensorMap* map, uint32_t src, int col, int row) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
               ::"l"(map), "r"(col), "r"(row), "r"(src) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

SGL_DEVICE void tma_store_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

SGL_DEVICE void consumer_sync(int consumer) {
  asm volatile("bar.sync %0, 128;" ::"r"(consumer + 1) : "memory");
}

SGL_DEVICE void stmatrix_x4_trans(uint32_t addr, const uint32_t (&v)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               ::"r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
}

SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
  return out;
}

SGL_DEVICE void fence_proxy_async() {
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

template <uint32_t kRegs>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs));
}

template <uint32_t kRegs>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs));
}

SGL_DEVICE uint64_t smem_desc_k_major_sw128(uint32_t smem_addr) {
  constexpr uint64_t kStrideBytes = 1024;
  constexpr uint64_t kSwizzle128B = 1;
  return static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4) | (uint64_t{1} << 16) | ((kStrideBytes >> 4) << 32) | (kSwizzle128B << 62);
}

#define WG_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define WG_D16(i) WG_D4(i), WG_D4(i + 4), WG_D4(i + 8), WG_D4(i + 12)
#define WG_D32(i) WG_D16(i), WG_D16(i + 16)
#define WG_R10(b) "%" #b "0, %" #b "1, %" #b "2, %" #b "3, %" #b "4, %" #b "5, %" #b "6, %" #b "7, %" #b "8, %" #b "9, "
#define WG_R0 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, "
#define WG_MMA(n, d_regs, a_regs, desc, pred)                                                                        \
  "{\n.reg .pred p;\nsetp.ne.b32 p, " pred ", 0;\nwgmma.mma_async.sync.aligned.m64n" #n "k16.f32.bf16.bf16 {" d_regs \
  "}, {" a_regs "}, " desc ", p, 1, 1, 0;\n}\n"
#define WG_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(static_cast<int>(accumulate))

template <int kRows>
SGL_DEVICE void wgmma_rs(float (&d)[kBlockM / 2], const uint32_t (&a)[4], uint64_t desc_b, bool accumulate) {
  if constexpr (kRows == 256) {
    asm volatile(WG_MMA(256, WG_R0 WG_R10(1) WG_R10(2) WG_R10(3) WG_R10(4) WG_R10(5) WG_R10(6) WG_R10(7) WG_R10(8) WG_R10(9) WG_R10(10) WG_R10(11) "%120, %121, %122, %123, %124, %125, %126, %127", "%128, %129, %130, %131", "%132", "%133") : WG_D32(0), WG_D32(32), WG_D32(64), WG_D32(96) : WG_IN);
  } else if constexpr (kRows == 224) {
    asm volatile(WG_MMA(224, WG_R0 WG_R10(1) WG_R10(2) WG_R10(3) WG_R10(4) WG_R10(5) WG_R10(6) WG_R10(7) WG_R10(8) WG_R10(9) WG_R10(10) "%110, %111", "%112, %113, %114, %115", "%116", "%117") : WG_D32(0), WG_D32(32), WG_D32(64), WG_D16(96) : WG_IN);
  } else if constexpr (kRows == 192) {
    asm volatile(WG_MMA(192, WG_R0 WG_R10(1) WG_R10(2) WG_R10(3) WG_R10(4) WG_R10(5) WG_R10(6) WG_R10(7) WG_R10(8) "%90, %91, %92, %93, %94, %95", "%96, %97, %98, %99", "%100", "%101") : WG_D32(0), WG_D32(32), WG_D32(64) : WG_IN);
  } else if constexpr (kRows == 160) {
    asm volatile(WG_MMA(160, WG_R0 WG_R10(1) WG_R10(2) WG_R10(3) WG_R10(4) WG_R10(5) WG_R10(6) "%70, %71, %72, %73, %74, %75, %76, %77, %78, %79", "%80, %81, %82, %83", "%84", "%85") : WG_D32(0), WG_D32(32), WG_D16(64) : WG_IN);
  } else if constexpr (kRows == 128) {
    asm volatile(WG_MMA(128, WG_R0 WG_R10(1) WG_R10(2) WG_R10(3) WG_R10(4) WG_R10(5) "%60, %61, %62, %63", "%64, %65, %66, %67", "%68", "%69") : WG_D32(0), WG_D32(32) : WG_IN);
  } else if constexpr (kRows == 96) {
    asm volatile(WG_MMA(96, WG_R0 WG_R10(1) WG_R10(2) WG_R10(3) "%40, %41, %42, %43, %44, %45, %46, %47", "%48, %49, %50, %51", "%52", "%53") : WG_D32(0), WG_D16(32) : WG_IN);
  } else if constexpr (kRows == 64) {
    asm volatile(WG_MMA(64, WG_R0 WG_R10(1) WG_R10(2) "%30, %31", "%32, %33, %34, %35", "%36", "%37") : WG_D32(0) : WG_IN);
  } else if constexpr (kRows == 32) {
    asm volatile(WG_MMA(32, WG_R0 "%10, %11, %12, %13, %14, %15", "%16, %17, %18, %19", "%20", "%21") : WG_D16(0) : WG_IN);
  }
  static_assert(kRows % 32 == 0 && kRows <= 256);
}

#undef WG_D4
#undef WG_D16
#undef WG_D32
#undef WG_R10
#undef WG_R0
#undef WG_MMA
#undef WG_IN

// Two scale bytes -> BF16 x 2^112 (0 below 0x80, as in Marlin); `sign`: `select` with prmt's sign bit.
SGL_DEVICE uint32_t lifted_scales_bf16x2(uint32_t scale_bytes, uint32_t select, uint32_t sign) {
  const uint32_t x = prmt(scale_bytes, select), keep = prmt(scale_bytes, sign);
  return (((x & 0x007F007Fu) << 4) + (0x40004000u + kScaleLiftBf16Exponent * 0x10001u)) & keep;
}

SGL_DEVICE uint32_t bf16x2_mul(uint32_t x, uint32_t y) {
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(x), "r"(y));
  return out;
}

// Code word -> A fragment (BF16 of 2^-126 x value); `scales`: rows g, g + 8 in low, high half.
SGL_DEVICE void dequant_fragment(uint32_t q, uint32_t scales, uint32_t (&a)[4]) {
  const uint32_t scale_row_g = prmt(scales, 0x1010), scale_row_g8 = prmt(scales, 0x3232);
  constexpr uint32_t kKeep = 0x81C081C0u;
  a[0] = bf16x2_mul(q & kKeep, scale_row_g);
  a[1] = bf16x2_mul((q << 4) & kKeep, scale_row_g8);
  a[2] = bf16x2_mul(__funnelshift_l(q, q, 10) & kKeep, scale_row_g);
  a[3] = bf16x2_mul(((q << 6) ^ (q >> 2)) & kKeep, scale_row_g8);
}

struct SharedStorage {
  uint8_t *stages, *staging;
  uint64_t *full, *empty;
  uint64_t* staged;
  uint64_t* drained;
  uint4* tile_info;
  uint32_t* drain_tile;
  int* claimed;
  uint64_t* claim_full;
};

constexpr uint32_t kNoTile = ~0u;

struct RingState {
  int stage = 0;
  uint32_t phase = 0;

  template <int kStages>
  SGL_DEVICE void advance() {
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
  }
};

template <int kStages, bool kBf16>
SGL_DEVICE void produce_tile(const Params& p, const SharedStorage& smem, RingState& ring, const Tile& tile, int rows) {
  int marlin_tiles[kNumConsumers];
#pragma unroll
  for (int c = 0; c < kNumConsumers; ++c)
    marlin_tiles[c] = marlin_tile_of(p, tile.n_block, c);
  const int expert = p.expert_ids[tile.m_block], expert_k16_row = expert * (p.k / 16);
  const float scale = kBf16 ? 1.0f : static_cast<float>(p.global_scale[expert]) * kGlobalScaleShift;
  const int half = static_cast<int>(blockIdx.x % kClusterSize);
  for (int kb = 0; kb < p.k / kBlockK; ++kb) {
    uint64_t* full = &smem.full[ring.stage];
    device::ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase);
    if (kb == 0) smem.tile_info[ring.stage] = make_uint4(rows, __float_as_uint(scale), tile.m_block, tile.n_block);
    const uint32_t base = device::ptx::to_shared(smem.stages + ring.stage * kStageBytes<kBf16>);
    device::ptx::mbar_arrive_expect_tx(full, kStageCopyBytes<kBf16>);
    tma_load_2d_multicast(base + half * (kRowsBytes / kClusterSize), &p.a_map, kb * kBlockK, tile.m_block * kBlockM + half * kRowsPerCta, full);
#pragma unroll
    for (int c = 0; c < kNumConsumers && kBf16; ++c) {
      const int weight_row = expert * p.n + marlin_tiles[c] * kMarlinTileN;
      tma_load_2d(base + kRowsBytes + c * kConsumerWeightBytes, &p.weights_map, kb * kBlockK, weight_row, full);
    }
#pragma unroll
    for (int c = 0; c < kNumConsumers && !kBf16; ++c) {
      const int k16_row = expert_k16_row + kb * kStepsPerStage;
      tma_load_2d(base + kRowsBytes + c * kConsumerCodesBytes, &p.codes_map, marlin_tiles[c] * kMarlinTileBytes / 4, k16_row, full);
      tma_load_2d(base + kRowsBytes + kCodesBytes + c * kConsumerScalesBytes, &p.scales_map, marlin_tiles[c] * kMarlinTileN, k16_row, full);
    }
    ring.advance<kStages>();
  }
}

SGL_DEVICE int claim_tile(const Params& p, const SharedStorage& smem, int slot, uint32_t phase) {
  if (blockIdx.x % kClusterSize == 0) {
    const int tile = atomicAdd(p.tile_counter, 1);
    asm volatile(
        "{\n.reg .b32 r;\nmapa.shared::cluster.u32 r, %0, 1;\nst.shared::cluster.u32 [r], %1;\n"
        "mapa.shared::cluster.u32 r, %2, 1;\nmbarrier.arrive.release.cluster.shared::cluster.b64 _, [r];\n}"
        ::"r"(device::ptx::to_shared(&smem.claimed[slot])), "r"(tile), "r"(device::ptx::to_shared(&smem.claim_full[slot])) : "memory");
    return tile;
  }
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}" ::"r"(device::ptx::to_shared(&smem.claim_full[slot])), "r"(phase) : "memory");
  return smem.claimed[slot];
}

template <int kStages, bool kBf16>
SGL_DEVICE void produce(const Params& p, const SharedStorage& smem, int first_m_block, int num_m_blocks) {
  const int num_tiles = num_m_blocks * (p.n / (kBlockN * kClusterSize));
  RingState ring;
  ring.phase = 1;
  for (int claim = 0;; ++claim) {
    const int tile_idx = claim_tile(p, smem, claim % 2, claim / 2 % 2);
    if (tile_idx >= num_tiles) break;
    const Tile tile = tile_at(p, tile_idx, first_m_block, num_m_blocks);
    const int32_t* routes = p.sorted_token_ids + tile.m_block * kBlockM;
    int rows = kRowGranularity;
#pragma unroll
    for (int r = kRowGranularity; r < kBlockM; r += kRowGranularity)
      rows += routes[r] < p.num_valid_tokens ? kRowGranularity : 0;
    produce_tile<kStages, kBf16>(p, smem, ring, tile, rows);
  }
  device::ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase);
  smem.tile_info[ring.stage].x = 0;
  device::ptx::mbar_arrive(&smem.full[ring.stage]);
}

template <int kStages, bool kBf16, int kRows>
SGL_DEVICE void mainloop(const Params& p, const SharedStorage& smem, float (&acc)[kBlockM / 2], RingState& ring) {
  const int consumer = threadIdx.x / 128 - 1, warp = threadIdx.x / 32 % 4, lane = threadIdx.x % 32;
  const int code_offset = kRowsBytes + consumer * kConsumerCodesBytes + (4 * lane + warp) * 4;
  const int scale_offset = kRowsBytes + kCodesBytes + consumer * kConsumerScalesBytes + 8 * (lane / 4) + 4 * (warp / 2);
  const uint32_t scale_select = 0x4240 + 0x0101 * (warp % 2), scale_sign = 0xAA88 + 0x1111 * (warp % 2);
  const auto load_step = [&](int step) {
    const uint8_t* stage_ptr = smem.stages + ring.stage * kStageBytes<kBf16>;
    return make_uint2(*reinterpret_cast<const uint32_t*>(stage_ptr + code_offset + step * kMarlinTileBytes),
                      *reinterpret_cast<const uint32_t*>(stage_ptr + scale_offset + step * kMarlinTileN));
  };

  uint32_t frag[kStepsPerStage][4];
  device::ptx::mbar_wait_parity(&smem.full[ring.stage], ring.phase);
  uint2 next = kBf16 ? uint2{} : load_step(0);
  const int num_k_stages = p.k / kBlockK;
  for (int kb = 0; kb < num_k_stages; ++kb) {
    const uint32_t rows_addr = device::ptx::to_shared(smem.stages + ring.stage * kStageBytes<kBf16>);
#pragma unroll
    for (int step = 0; step < kStepsPerStage; ++step) {
      [[maybe_unused]] const uint2 now = next;
      if constexpr (kBf16) {
        const int row = 16 * warp + lane % 16, chunk = 2 * step + lane / 16;
        ldmatrix_x4(frag[step], rows_addr + kRowsBytes + consumer * kConsumerWeightBytes + row * 128 + (chunk ^ (row % 8)) * 16);
      }
      if (step + 1 < kStepsPerStage) {
        if constexpr (!kBf16) next = load_step(step + 1);
      } else if (kb + 1 < num_k_stages) {
        ring.advance<kStages>();
        device::ptx::mbar_wait_parity(&smem.full[ring.stage], ring.phase);
        if constexpr (!kBf16) next = load_step(0);
      }
      if constexpr (!kBf16) dequant_fragment(now.x, lifted_scales_bf16x2(now.y, scale_select, scale_sign), frag[step]);
      wgmma_fence();
      wgmma_rs<kRows>(acc, frag[step], smem_desc_k_major_sw128(rows_addr + step * 32), kb > 0 || step > 0);
      wgmma_commit();
      wgmma_wait<1>();
      cluster_arrive_if(&smem.empty[(ring.stage + kStages - 1) % kStages], step == 0 && kb > 0 && threadIdx.x % 128 == 0);
    }
  }
  wgmma_wait<0>();
  cluster_arrive_if(&smem.empty[ring.stage], threadIdx.x % 128 == 0);
  ring.advance<kStages>();
}

template <int kRows>
SGL_DEVICE void stage_outputs(const float (&acc)[kBlockM / 2], uint32_t staging, uint32_t global_scale_x2) {
  const int warp = threadIdx.x / 32 % 4, lane = threadIdx.x % 32, half = (lane / 8) % 2;
#pragma unroll
  for (int col = 0; col < kRows / 8; col += 2) {
    uint32_t v[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int i = 4 * (col + m / 2) + 2 * (m % 2);
      v[m] = bf16x2_mul(pack_bf16x2(acc[i], acc[i + 1]), global_scale_x2);
    }
    const int row = 8 * (col + lane / 16) + lane % 8, chunk = 2 * warp + half;
    stmatrix_x4_trans(staging + row * 128 + (chunk ^ (row % 8)) * 16, v);
  }
}

constexpr int kNumDrainThreads = 96;

SGL_DEVICE void silu_and_mul_staged(uint8_t* gate_tile, const uint8_t* up_tile) {
  const int thread = threadIdx.x - 32;
#pragma unroll 1
  for (int i = thread; i < kStagingBytes / 16; i += kNumDrainThreads) {
    uint4 g = reinterpret_cast<const uint4*>(gate_tile)[i];
    const uint4 u = reinterpret_cast<const uint4*>(up_tile)[i];
    uint32_t* gw = reinterpret_cast<uint32_t*>(&g);
    const uint32_t* uw = reinterpret_cast<const uint32_t*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&gw[j]);
      const __nv_bfloat162 uv = *reinterpret_cast<const __nv_bfloat162*>(&uw[j]);
      gw[j] = pack_bf16x2(silu_mul_like_stock(__low2float(gv), __low2float(uv)), silu_mul_like_stock(__high2float(gv), __high2float(uv)));
    }
    reinterpret_cast<uint4*>(gate_tile)[i] = g;
  }
}

SGL_DEVICE void drain_sync() {
  asm volatile("bar.sync 3, %0;" ::"n"(kNumDrainThreads) : "memory");
}

SGL_DEVICE void drain_outputs(const Params& p, const SharedStorage& smem) {
  const int thread = threadIdx.x - 32;
  uint32_t phase = 0;
  for (;;) {
    device::ptx::mbar_wait_parity(&smem.staged[0], phase);
    const uint32_t staged_tile = smem.drain_tile[0];
    if (staged_tile == kNoTile) return;
    const Tile tile{static_cast<int>(staged_tile & 0xFFFF), static_cast<int>(staged_tile >> 16)};
    if (p.silu_and_mul) {
      device::ptx::mbar_wait_parity(&smem.staged[1], phase);
      silu_and_mul_staged(smem.staging, smem.staging + kStagingBytes);
      fence_proxy_async();
      drain_sync();
      if (threadIdx.x == 32) {
        tma_store_2d(&p.c_map, device::ptx::to_shared(smem.staging), tile.n_block * kMarlinTileN, tile.m_block * kBlockM);
        tma_store_wait_read();
      }
      drain_sync();
      if (threadIdx.x % 32 == 0) {
#pragma unroll
        for (int c = 0; c < kNumConsumers; ++c)
          device::ptx::mbar_arrive(&smem.drained[c]);
      }
      phase ^= 1;
      continue;
    }
#pragma unroll
    for (int consumer = 0; consumer < kNumConsumers; ++consumer) {
      const uint8_t* staging = smem.staging + consumer * kStagingBytes;
      bf16_t* out = p.c + marlin_tile_of(p, tile.n_block, consumer) * kMarlinTileN;
      if (consumer > 0) device::ptx::mbar_wait_parity(&smem.staged[consumer], phase);
      for (int i = thread; i < kStagingBytes / 16; i += kNumDrainThreads) {
        const int row = i / 8, chunk = i % 8;
        const int route = p.sorted_token_ids[tile.m_block * kBlockM + row];
        if (route >= p.num_valid_tokens) continue;
        const uint4 v = *reinterpret_cast<const uint4*>(staging + row * 128 + (chunk ^ (row % 8)) * 16);
        *reinterpret_cast<uint4*>(out + route * p.stride_cm + chunk * 8) = v;
      }
      __syncwarp();
      if (threadIdx.x % 32 == 0) device::ptx::mbar_arrive(&smem.drained[consumer]);
    }
    phase ^= 1;
  }
}

template <int kStages, bool kBf16, int kRows>
SGL_DEVICE void consume_tile(const Params& p, const SharedStorage& smem, const Tile& tile, float scale, float (&acc)[kBlockM / 2],
                             RingState& ring, uint32_t& drained_phase) {
  const int consumer = threadIdx.x / 128 - 1;
  const bool leader = threadIdx.x % 128 == 0;
  mainloop<kStages, kBf16, kRows>(p, smem, acc, ring);
  uint8_t* staging = smem.staging + consumer * kStagingBytes;
  if (p.c_rows_sorted && !p.silu_and_mul) {
    if (leader) tma_store_wait_read();
    consumer_sync(consumer);
  } else {
    device::ptx::mbar_wait_parity(&smem.drained[consumer], drained_phase);
    drained_phase ^= 1;
  }
  stage_outputs<kRows>(acc, device::ptx::to_shared(staging), pack_bf16x2(scale, scale));
  if (p.c_rows_sorted && !p.silu_and_mul) {
    fence_proxy_async();
    consumer_sync(consumer);
    if (leader) {
      tma_store_2d(&p.c_map, device::ptx::to_shared(staging), marlin_tile_of(p, tile.n_block, consumer) * kMarlinTileN, tile.m_block * kBlockM);
    }
  } else {
    consumer_sync(consumer);
    if (leader) {
      smem.drain_tile[consumer] = tile.m_block | tile.n_block << 16;
      device::ptx::mbar_arrive(&smem.staged[consumer]);
    }
  }
}

template <int kStages, bool kBf16, int kRows>
SGL_DEVICE void dispatch_rows(int rows, const Params& p, const SharedStorage& smem, const Tile& tile, float scale,
                              float (&acc)[kBlockM / 2], RingState& ring, uint32_t& drained_phase) {
  if constexpr (kRows > kRowGranularity) {
    if (rows < kRows) return dispatch_rows<kStages, kBf16, kRows - kRowGranularity>(rows, p, smem, tile, scale, acc, ring, drained_phase);
  }
  consume_tile<kStages, kBf16, kRows>(p, smem, tile, scale, acc, ring, drained_phase);
}

template <int kStages, bool kBf16>
SGL_DEVICE void consume(const Params& p, const SharedStorage& smem) {
  RingState ring;
  uint32_t drained_phase = 1;
  float acc[kBlockM / 2];
  for (;;) {
    device::ptx::mbar_wait_parity(&smem.full[ring.stage], ring.phase);
    const uint4 info = smem.tile_info[ring.stage];
    if (info.x == 0) break;
    const Tile tile{static_cast<int>(info.z), static_cast<int>(info.w)};
    dispatch_rows<kStages, kBf16, kBlockM>(info.x, p, smem, tile, __uint_as_float(info.y), acc, ring, drained_phase);
  }
  const int consumer = threadIdx.x / 128 - 1;
  if (p.silu_and_mul || !p.c_rows_sorted) {
    device::ptx::mbar_wait_parity(&smem.drained[consumer], drained_phase);
    if (threadIdx.x % 128 == 0) {
      smem.drain_tile[consumer] = kNoTile;
      device::ptx::mbar_arrive(&smem.staged[consumer]);
    }
  }
  if (threadIdx.x % 128 == 0) tma_store_wait_read();
}

// Persistent: thread 0 claims tiles and issues TMA, warps 1-3 drain, warpgroups 1-2 consume (one 64-feature tile each).
template <int kStages, bool kBf16>
__global__ void __cluster_dims__(kClusterSize, 1, 1) __launch_bounds__(kNumThreads, 1)
    gemm_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* staging = smem_raw + kStages * kStageBytes<kBf16>;
  uint64_t* barriers = reinterpret_cast<uint64_t*>(staging + kNumConsumers * kStagingBytes);
  const SharedStorage smem{smem_raw, staging, barriers, barriers + kStages, barriers + 2 * kStages,
                           barriers + 2 * kStages + kNumConsumers,
                           reinterpret_cast<uint4*>(barriers + 2 * kStages + 2 * kNumConsumers),
                           reinterpret_cast<uint32_t*>(barriers + 2 * kStages + 2 * kNumConsumers + 2 * kStages),
                           reinterpret_cast<int*>(barriers + 2 * kStages + 2 * kNumConsumers + 2 * kStages) + kNumConsumers,
                           barriers + 4 * kStages + 2 * kNumConsumers + 2};
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      device::ptx::mbar_init(&smem.full[s], 1);
      device::ptx::mbar_init(&smem.empty[s], kNumConsumers * kClusterSize);
    }
    for (int c = 0; c < kNumConsumers; ++c) {
      device::ptx::mbar_init(&smem.staged[c], 1);
      device::ptx::mbar_init(&smem.drained[c], kNumDrainThreads / 32);
    }
    for (int slot = 0; slot < 2; ++slot)
      device::ptx::mbar_init(&smem.claim_full[slot], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  const int num_padded = p.num_tokens_post_padded[0], first_m_block = p.num_tokens_post_padded[1];
  const int num_m_blocks = num_padded / kBlockM - first_m_block;
  if (threadIdx.x < 128) {
    setmaxnreg_dec<kProducerRegs>();
    if (threadIdx.x == 0) {
      produce<kStages, kBf16>(p, smem, first_m_block, num_m_blocks);
    } else if (threadIdx.x >= 32 && (p.silu_and_mul || !p.c_rows_sorted)) {
      drain_outputs(p, smem);
    }
  } else {
    setmaxnreg_inc<kConsumerRegs>();
    consume<kStages, kBf16>(p, smem);
  }
  cluster_sync();
}

// a_sorted[i] = a[route / top_k] for sorted positions with a valid route.
__global__ void gather_rows_kernel(const bf16_t* __restrict__ a, bf16_t* __restrict__ a_sorted,
                                   const int32_t* __restrict__ sorted_token_ids, const int32_t* __restrict__ num_tokens_post_padded,
                                   int64_t stride_a, int64_t stride_sorted, int k, int top_k, int num_valid_tokens) {
  const int first = num_tokens_post_padded[1] * kBlockM, end = num_tokens_post_padded[0], vecs_per_row = k / 8;
  for (int position = first + blockIdx.x; position < end; position += gridDim.x) {
    const int route = sorted_token_ids[position];
    uint4* dst = reinterpret_cast<uint4*>(a_sorted + position * stride_sorted);
    if (route >= num_valid_tokens) {
      if (sorted_token_ids[position / kRowGranularity * kRowGranularity] >= num_valid_tokens) continue;
      for (int v = threadIdx.x; v < vecs_per_row; v += blockDim.x)
        dst[v] = uint4{};
      continue;
    }
    const uint4* src = reinterpret_cast<const uint4*>(a + (route / top_k) * stride_a);
    for (int v = threadIdx.x; v < vecs_per_row; v += blockDim.x)
      dst[v] = src[v];
  }
}

inline CUtensorMap make_map(const void* base, CUtensorMapDataType dtype, uint64_t cols, uint64_t rows, uint64_t row_stride_bytes,
                            uint32_t box_cols, uint32_t box_rows, CUtensorMapSwizzle swizzle) {
  CUtensorMap map{};
  const uint64_t dim[2] = {cols, rows}, stride[1] = {row_stride_bytes};
  const uint32_t box[2] = {box_cols, box_rows}, elem_stride[2] = {1, 1};
  const CUresult result = cuTensorMapEncodeTiled(&map, dtype, 2, const_cast<void*>(base), dim, stride, box, elem_stride,
                                                 CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(result == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(result));
  return map;
}

inline CUtensorMap make_rows_map(const tvm::ffi::TensorView& t, uint32_t box_rows) {
  return make_map(t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, t.size(1), t.size(0), t.stride(0) * 2, kBlockK, box_rows,
                  CU_TENSOR_MAP_SWIZZLE_128B);
}

template <int kStages, bool kBf16>
void launch(const Params& params, DLDevice device, int64_t num_ctas) {
  constexpr size_t kSmemBytes = kStages * kStageBytes<kBf16> + kNumConsumers * kStagingBytes + (2 * kStages + 2 * kNumConsumers) * sizeof(uint64_t) +
                                kStages * sizeof(uint4) + 2 * kNumConsumers * sizeof(uint32_t) + 2 * sizeof(uint64_t);
  const auto kernel_fn = gemm_kernel<kStages, kBf16>;
  static const bool smem_opt_in = [&] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    return true;
  }();
  (void)smem_opt_in;
  host::LaunchKernel(static_cast<unsigned>(num_ctas / kClusterSize * kClusterSize), kNumThreads, device, kSmemBytes)(kernel_fn, params);
}

}

template <int kStages, bool kBf16 = false>
void marlin_nvfp4_moe_wgmma_gemm(tvm::ffi::TensorView a, tvm::ffi::TensorView c,
                                 tvm::ffi::TensorView codes,
                                 tvm::ffi::TensorView scales, tvm::ffi::TensorView global_scale,
                                 tvm::ffi::TensorView sorted_token_ids, tvm::ffi::TensorView expert_ids,
                                 tvm::ffi::TensorView num_tokens_post_padded,
                                 tvm::ffi::TensorView tile_counter,
                                 int64_t num_valid_tokens, bool c_rows_sorted, bool silu_and_mul, int64_t num_ctas) {
  using namespace host;
  namespace kernel = marlin_nvfp4_moe_wgmma;

  SymbolicSize E{"num_experts"}, K16{"k_tiles"}, N8{"code_bytes_per_k16"}, N{"size_n"}, K{"size_k"}, R{"c_rows"}, P{"padded"}, B{"blocks"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({P, K}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(a);
  SymbolicSize C{"c_cols"};
  TensorMatcher({R, C}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(c);
  if constexpr (kBf16) {
    TensorMatcher({E, N, K}).with_dtype<bf16_t>().with_device(device_).verify(codes);
  } else {
    TensorMatcher({E, K16, N8}).with_dtype<uint8_t>().with_device(device_).verify(codes);
    TensorMatcher({E, K16, N}).with_dtype<uint8_t>().with_device(device_).verify(scales);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(global_scale);
  }
  TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(sorted_token_ids);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
  TensorMatcher({2}).with_dtype<int32_t>().with_device(device_).verify(num_tokens_post_padded);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(tile_counter);

  const int64_t size_n = N.unwrap(), size_k = K.unwrap();
  RuntimeCheck(C.unwrap() == (silu_and_mul ? size_n / 2 : size_n), "c must have N (N / 2 under silu_and_mul) columns");
  RuntimeCheck(!silu_and_mul || c_rows_sorted, "silu_and_mul writes sorted rows");
  if constexpr (!kBf16) {
    RuntimeCheck(K16.unwrap() * 16 == size_k, "codes / scales must cover K in k16 rows");
    RuntimeCheck(N8.unwrap() == 8 * size_n, "codes must hold 8 bytes per output feature per k16 row");
  }
  RuntimeCheck(size_n % (kernel::kBlockN * kernel::kClusterSize) == 0, "N must be a multiple of ", kernel::kBlockN * kernel::kClusterSize);
  RuntimeCheck(size_k % kernel::kBlockK == 0, "K must be a multiple of ", kernel::kBlockK);
  RuntimeCheck(size_k >= kStages * kernel::kBlockK, "K must span at least ", kStages, " stages");
  if constexpr (kBf16) {
    RuntimeCheck(codes.is_contiguous(), "weights must be contiguous");
  } else {
    RuntimeCheck(codes.is_contiguous() && scales.is_contiguous(), "codes / scales must be contiguous");
  }
  RuntimeCheck(a.stride(0) * 2 % 16 == 0, "a rows must be 16-byte aligned for TMA");

  const kernel::Params params{
      .a_map = kernel::make_rows_map(a, kernel::kRowsPerCta),
      .c_map = c_rows_sorted ? kernel::make_rows_map(c, kernel::kBlockM) : CUtensorMap{},
      .codes_map = kBf16 ? CUtensorMap{}
                         : kernel::make_map(codes.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32, 2 * size_n, E.unwrap() * K16.unwrap(),
                                            8 * size_n, kernel::kMarlinTileBytes / 4, kernel::kStepsPerStage, CU_TENSOR_MAP_SWIZZLE_NONE),
      .scales_map = kBf16 ? CUtensorMap{}
                          : kernel::make_map(scales.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, size_n, E.unwrap() * K16.unwrap(),
                                             size_n, kernel::kMarlinTileN, kernel::kStepsPerStage, CU_TENSOR_MAP_SWIZZLE_NONE),
      .weights_map = !kBf16 ? CUtensorMap{}
                            : kernel::make_map(codes.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, size_k, E.unwrap() * size_n,
                                               size_k * 2, kernel::kBlockK, kernel::kMarlinTileN, CU_TENSOR_MAP_SWIZZLE_128B),
      .c = static_cast<bf16_t*>(c.data_ptr()),
      .global_scale = kBf16 ? nullptr : static_cast<const bf16_t*>(global_scale.data_ptr()),
      .sorted_token_ids = static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
      .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
      .num_tokens_post_padded = static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
      .tile_counter = static_cast<int32_t*>(tile_counter.data_ptr()),
      .n = static_cast<int>(size_n),
      .k = static_cast<int>(size_k),
      .num_valid_tokens = static_cast<int>(num_valid_tokens),
      .c_rows_sorted = c_rows_sorted,
      .silu_and_mul = silu_and_mul,
      .stride_cm = c.stride(0),
  };
  kernel::launch<kStages, kBf16>(params, device_.unwrap(), num_ctas);
}

void marlin_nvfp4_moe_wgmma_gather_rows(tvm::ffi::TensorView a, tvm::ffi::TensorView a_sorted, tvm::ffi::TensorView sorted_token_ids,
                                        tvm::ffi::TensorView num_tokens_post_padded, int64_t top_k, int64_t num_valid_tokens,
                                        int64_t num_ctas) {
  using namespace host;
  SymbolicSize T{"tokens"}, K{"size_k"}, P{"padded"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, K}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(a);
  TensorMatcher({P, K}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(a_sorted);
  TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(sorted_token_ids);
  TensorMatcher({2}).with_dtype<int32_t>().with_device(device_).verify(num_tokens_post_padded);
  RuntimeCheck(K.unwrap() % 8 == 0 && a.stride(0) % 8 == 0 && a_sorted.stride(0) % 8 == 0, "rows must be 16-byte aligned");
  LaunchKernel(static_cast<unsigned>(num_ctas), 256, device_.unwrap())(
      marlin_nvfp4_moe_wgmma::gather_rows_kernel, static_cast<const bf16_t*>(a.data_ptr()), static_cast<bf16_t*>(a_sorted.data_ptr()),
      static_cast<const int32_t*>(sorted_token_ids.data_ptr()), static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
      a.stride(0), a_sorted.stride(0), static_cast<int>(K.unwrap()), static_cast<int>(top_k), static_cast<int>(num_valid_tokens));
}

}
