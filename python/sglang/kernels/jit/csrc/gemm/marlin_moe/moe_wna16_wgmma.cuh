// Grouped NVFP4 x BF16 expert GEMM on Hopper wgmma, for batches with many tokens per expert.
//
// One dequantization serves up to 256 rows (Marlin: 64); Marlin-layout weights are wgmma register A;
// activations are smem B: out^T[n, rows] = W_e[n, K] x X^T[K, rows].
// CTA per SM; item = expert tile (32..256 rows) x 128 weight rows.
// One TMA producer warpgroup, two consumer warpgroups of 64 weight rows.
//
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
// License 2.0: the persistent item queue, ring protocol, wgmma register fragments and transposed epilogue.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "../marlin/fp4_words.h"
#include "../marlin/wgmma_ptx.h"
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

namespace sglang {

namespace device::moe_wgmma {

namespace ptx {

using namespace marlin::ptx;

SGL_DEVICE void bar_sync(uint32_t id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}

/// One 2D tile of global memory into smem, completing on `bar`.
SGL_DEVICE void cp_async_bulk_tensor_2d(void* dst_smem, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
          "r"(to_shared(dst_smem)),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(to_shared(bar))
      : "memory");
}

/// One 2D tile of smem into global memory; the group ends at cp_async_bulk_commit_group.
SGL_DEVICE void cp_async_bulk_tensor_2d_s2g(const CUtensorMap* tmap, int32_t x, int32_t y, const void* src_smem) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];" ::"l"(tmap),
               "r"(x),
               "r"(y),
               "r"(to_shared(src_smem))
               : "memory");
}

SGL_DEVICE void cp_async_bulk_commit_group() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

/// Blocks until every committed store has read its shared-memory source.
SGL_DEVICE void cp_async_bulk_wait_group_read() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

SGL_DEVICE void cp_async_bulk_wait_group() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

SGL_DEVICE void stmatrix_m8n8_x4_trans(void* smem, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(to_shared(smem)),
               "r"(r[0]),
               "r"(r[1]),
               "r"(r[2]),
               "r"(r[3])
               : "memory");
}

}  // namespace ptx

constexpr int kStageK = 64;          // K elements per ring stage: four k16 steps
constexpr int kNTileRows = 128;      // weight rows per item
constexpr int kCodeRowBytes = 1024;  // codes of one k16 step for one n-tile
constexpr int kScaleRowBytes = 128;  // block scales of one k16 step for one n-tile
constexpr int kStageCodeBytes = 4 * kCodeRowBytes;
constexpr int kStageScaleBytes = 4 * kScaleRowBytes;
constexpr int kMaxTileRows = 256;
// One more width, or 96 rows in the grouped path, and ptxas serializes every wgmma in the kernel (C7512).
constexpr int kNumWidths = 6;
constexpr int kTileRows[kNumWidths] = {32, 64, 96, 128, 160, kMaxTileRows};

constexpr int kNumSlots = 4;
// One stage at 256 rows, two at 96, four at 32.
constexpr int kSlotBytes = 37 * 1024;
constexpr int kRingOffset = 2048;
constexpr int kOutOffset = kRingOffset + kNumSlots * kSlotBytes;
constexpr int kOutRowBytes = kNTileRows;  // 64 bf16 columns per warpgroup
constexpr int kOutBytes = 2 * kMaxTileRows * kOutRowBytes;
// Hardware constraint: a 128B-swizzled box starts on an 8-row atom.
constexpr int kSmemAlign = 1024;
constexpr int kSmemBytes = kOutOffset + kOutBytes + kSmemAlign;
static_assert(kOutOffset % kSmemAlign == 0);

constexpr int kProducerThreads = 128;
constexpr int kConsumerThreads = 256;
constexpr int kThreads = kProducerThreads + kConsumerThreads;
constexpr int kProducerRegs = 40;
constexpr int kConsumerRegs = 232;
static_assert(
    kProducerThreads * kProducerRegs + kConsumerThreads * kConsumerRegs <= 65536, "over the SM register file");

// Index into the per-width tensor maps.
constexpr int width_index(int rows) {
  return rows == kMaxTileRows ? kNumWidths - 1 : rows / 32 - 1;
}

// Stages per ring slot: 32-row tiles stream weights, so they keep the most bytes in flight per TMA op.
constexpr int stages_per_slot(int rows) {
  return rows <= 32 ? 4 : rows <= 96 ? 2 : 1;
}
constexpr int slot_index(int stages) {
  return stages == 4 ? 0 : stages == 2 ? 1 : 2;
}

static_assert(4 * (32 * 128 + kStageCodeBytes + kStageScaleBytes) <= kSlotBytes);
static_assert(2 * (96 * 128 + kStageCodeBytes + kStageScaleBytes) <= kSlotBytes);
static_assert(1 * (128 * 128 + kStageCodeBytes + kStageScaleBytes) <= kSlotBytes);
static_assert(1 * (256 * 128 + kStageCodeBytes + kStageScaleBytes) <= kSlotBytes);

struct GemmParams {
  CUtensorMap x_map[kNumWidths];
  CUtensorMap out_map[kNumWidths];
  CUtensorMap code_map[3];
  CUtensorMap scale_map[3];
  const int4* tiles;  // (expert, first row, rows, 0)
  const int* num_tiles;
  const uint16_t* global_scale;  // bf16 [experts]
  int* counter;
  int items_per_tile;
  int stages;  // K / kStageK
  // Unknown to ptxas, so these stay IMAD on the full-rate FMA pipe instead of shifts on the half-rate integer pipe.
  uint32_t mul_nibble0, mul_nibble1;  // marlin::kFp4MulNibble0, marlin::kFp4MulNibble1
  uint32_t mul_scale, mul_scale_top;  // 16, 7
};

struct SharedHeader {
  uint64_t slot_full[kNumSlots];
  uint64_t slot_empty[kNumSlots];
  uint64_t item_full[2];
  uint64_t item_empty[2];
  int item[2];
};
static_assert(sizeof(SharedHeader) <= kRingOffset);

// wgmma descriptor of a 128B-swizzled B tile: rows of kStageK bf16, 8-row atoms of 1024 B.
SGL_DEVICE uint64_t b_descriptor(uint32_t smem) {
  constexpr uint64_t kLbo = uint64_t{1} << 16;
  constexpr uint64_t kSbo = uint64_t{1024 >> 4} << 32;
  constexpr uint64_t kSwizzle128 = uint64_t{1} << 62;
  return ((smem & 0x3FFFFu) >> 4) | kLbo | kSbo | kSwizzle128;
}

SGL_DEVICE uint32_t bf16x2_bits(__nv_bfloat162 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

SGL_DEVICE __nv_bfloat162 bits_bf16x2(uint32_t v) {
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}

// Marlin dequant_fp8_scales<nv_bfloat162, kFE4M3fn>: low byte of each half to BF16.
SGL_DEVICE uint32_t decode_scales(uint32_t bytes, const GemmParams& p) {
  const uint32_t y = bytes * p.mul_scale;
  return (y & 0x08000800u) * p.mul_scale_top + y;
}

// Eight FP4 codes of one Marlin word to one lane's wgmma A fragment, times the block scales of its two rows.
template <bool kEncodedWords>
SGL_DEVICE void decode_fragment(uint32_t q, uint32_t scales, const GemmParams& p, uint32_t (&a)[4]) {
  uint32_t code[4];
  marlin::fp4_word_unpack<kEncodedWords>(q, code, p.mul_nibble0, p.mul_nibble1);
  const __nv_bfloat162 s = bits_bf16x2(scales);
  const __nv_bfloat162 s_row = __low2bfloat162(s), s_row8 = __high2bfloat162(s);
  a[0] = bf16x2_bits(__hmul2(bits_bf16x2(code[0]), s_row));
  a[1] = bf16x2_bits(__hmul2(bits_bf16x2(code[1]), s_row8));
  a[2] = bf16x2_bits(__hmul2(bits_bf16x2(code[2]), s_row));
  a[3] = bf16x2_bits(__hmul2(bits_bf16x2(code[3]), s_row8));
}

// Marlin's output rounding: FP32 sum to BF16, then a BF16 multiply by the expert's global scale.
SGL_DEVICE __nv_bfloat162 round_scaled(float c0, float c1, __nv_bfloat162 global_scale) {
  return __hmul2(__floats2bfloat162_rn(c0, c1), global_scale);
}

// SiLU(gate) * up with the instructions of the activation kernel's --use_fast_math build, flush-to-zero included, on
// the BF16 values Marlin would write. Spelled out because that flag would also flush the accumulator sums Marlin keeps.
SGL_DEVICE float silu_mul_fast_math(float gate, float up) {
  float r;
  asm("{\n.reg .f32 t;\nmul.ftz.f32 t, %1, 0fBFB8AA3B;\nex2.approx.ftz.f32 t, t;\nadd.ftz.f32 t, t, 0f3F800000;\n"
      "div.approx.ftz.f32 t, %1, t;\nmul.ftz.f32 %0, %2, t;\n}\n"
      : "=f"(r)
      : "f"(gate), "f"(up));
  return r;
}

SGL_DEVICE __nv_bfloat162 silu_mul(__nv_bfloat162 gate, __nv_bfloat162 up) {
  const float2 g = __bfloat1622float2(gate), u = __bfloat1622float2(up);
  return __floats2bfloat162_rn(silu_mul_fast_math(g.x, u.x), silu_mul_fast_math(g.y, u.y));
}

template <int kRows, bool kGated>
SGL_DEVICE void write_out(
    const GemmParams& p,
    float (&acc)[128],
    __nv_bfloat162 global_scale,
    uint8_t* out,
    int consumer,
    int lane,
    int ntile,
    int first_row) {
  const int warpgroup = consumer >> 7, warp = (consumer >> 5) & 3;
  const int row8 = lane & 7;
  if constexpr (kGated) {
    // Weight rows g and g+8 are gate and up of one output column, so both warpgroups share 16 B of each out row.
    const int chunk = warpgroup * 4 + warp;
#pragma unroll
    for (int j4 = 0; j4 < kRows / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const __nv_bfloat162 gate = round_scaled(acc[4 * jj], acc[4 * jj + 1], global_scale);
        const __nv_bfloat162 up = round_scaled(acc[4 * jj + 2], acc[4 * jj + 3], global_scale);
        r[u] = bf16x2_bits(silu_mul(gate, up));
      }
      const int row = 8 * (4 * j4 + (lane >> 3)) + row8;
      ptx::stmatrix_m8n8_x4_trans(out + row * kOutRowBytes + ((chunk ^ row8) << 4), r);
    }
  } else {
    // Each warpgroup fills its own 64-column box; 128B swizzle, so a row's 16 B chunks XOR with the row.
    uint8_t* box = out + warpgroup * kRows * kOutRowBytes;
#pragma unroll
    for (int j2 = 0; j2 < kRows / 16; ++j2) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int ai = 4 * (2 * j2 + u);
        r[2 * u] = bf16x2_bits(round_scaled(acc[ai], acc[ai + 1], global_scale));
        r[2 * u + 1] = bf16x2_bits(round_scaled(acc[ai + 2], acc[ai + 3], global_scale));
      }
      const int m = lane >> 3;
      const int row = 8 * (2 * j2 + (m >> 1)) + row8;
      const int chunk = warp * 2 + (m & 1);
      ptx::stmatrix_m8n8_x4_trans(box + row * kOutRowBytes + ((chunk ^ row8) << 4), r);
    }
  }
  ptx::fence_proxy_async_shared();
  ptx::bar_sync(1, kConsumerThreads);
  if (consumer == 0) {
    const CUtensorMap* map = &p.out_map[width_index(kRows)];
    if constexpr (kGated) {
      ptx::cp_async_bulk_tensor_2d_s2g(map, ntile * (kNTileRows / 2), first_row, out);
    } else {
      ptx::cp_async_bulk_tensor_2d_s2g(map, ntile * kNTileRows, first_row, out);
      ptx::cp_async_bulk_tensor_2d_s2g(map, ntile * kNTileRows + kNTileRows / 2, first_row, out + kRows * kOutRowBytes);
    }
    ptx::cp_async_bulk_commit_group();
  }
}

template <bool kEncodedWords, int kRows, bool kGated>
SGL_DEVICE void consumer_item(
    const GemmParams& p,
    SharedHeader* header,
    uint8_t* ring,
    uint8_t* out,
    int& slot,
    uint32_t& phase,
    int expert,
    int first_row,
    int ntile) {
  constexpr int kStagesPerSlot = stages_per_slot(kRows);
  constexpr int kXBytes = kRows * 128;
  constexpr bool kGroupStage = kRows <= 128 && kRows != 96;
  // Even and odd k16 steps accumulate apart, as Marlin's two warp rows do, so FP32 rounding follows Marlin's. The wide
  // tiles have no registers for that.
  constexpr int kAccSets = kGroupStage ? 2 : 1;

  const int consumer = threadIdx.x - kProducerThreads;
  const int warpgroup = consumer >> 7, warp = (consumer >> 5) & 3, lane = consumer & 31;
  const int group = lane >> 2;
  const int code_offset = warpgroup * (kCodeRowBytes / 2) + lane * 16 + warp * 4;
  const int scale_offset = warpgroup * (kScaleRowBytes / 2) + group * 8 + (warp >> 1) * 4;
  const uint32_t scale_select = (warp & 1) ? 0x4341u : 0x4240u;  // [byte, 0, byte + 2, 0]

  float acc[2][128];
#pragma unroll
  for (int set = 0; set < kAccSets; ++set) {
#pragma unroll
    for (int i = 0; i < kRows / 2; ++i)
      acc[set][i] = 0.f;
  }

  // wgmma reads its A registers after issue, so the group in flight keeps its own fragments.
  constexpr int kSlotsPerPass = kStagesPerSlot == 1 ? 2 : 1;
  uint32_t fragments[2][4][4];
  int prev = -1;
  for (int pass = 0; pass < p.stages / (kStagesPerSlot * kSlotsPerPass); ++pass) {
#pragma unroll
    for (int sub = 0; sub < kSlotsPerPass; ++sub) {
      ptx::mbar_wait_parity(&header->slot_full[slot], phase);
      uint8_t* st = ring + slot * kSlotBytes;
      const uint8_t* codes = st + kStagesPerSlot * kXBytes;
      const uint8_t* scales = codes + kStagesPerSlot * kStageCodeBytes;
      const uint64_t desc0 = b_descriptor(ptx::to_shared(st));
#pragma unroll
      for (int kk = 0; kk < kStagesPerSlot; ++kk) {
        const int buf = (sub + kk) & 1;
        const uint64_t desc = desc0 + (uint64_t)(kk * kXBytes >> 4);
        const auto decode = [&](int j, uint32_t(&a)[4]) {
          const int row = kk * 4 + j;
          const uint32_t q = *reinterpret_cast<const uint32_t*>(codes + row * kCodeRowBytes + code_offset);
          const uint32_t s = *reinterpret_cast<const uint32_t*>(scales + row * kScaleRowBytes + scale_offset);
          decode_fragment<kEncodedWords>(q, decode_scales(__byte_perm(s, 0u, scale_select), p), p, a);
        };
        if constexpr (kGroupStage) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            decode(j, fragments[buf][j]);
          ptx::wgmma_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j)
            ptx::wgmma_rs_f32_bf16<kRows>(acc[j & 1], fragments[buf][j], desc + 2 * j);
          ptx::wgmma_commit_group();
          ptx::wgmma_wait_group<1>();
          if (kk == 0 && prev >= 0) ptx::mbar_arrive(&header->slot_empty[prev]);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            decode(j, fragments[j & 1][0]);
            ptx::wgmma_fence();
            ptx::wgmma_rs_f32_bf16<kRows>(acc[0], fragments[j & 1][0], desc + 2 * j);
            ptx::wgmma_commit_group();
            ptx::wgmma_wait_group<1>();
            if (kk == 0 && j == 0 && prev >= 0) ptx::mbar_arrive(&header->slot_empty[prev]);
          }
        }
      }
      prev = slot;
      if (++slot == kNumSlots) {
        slot = 0;
        phase ^= 1;
      }
    }
  }
  ptx::wgmma_wait_group<0>();
  ptx::mbar_arrive(&header->slot_empty[prev]);

  if constexpr (kAccSets == 2) {
#pragma unroll
    for (int i = 0; i < kRows / 2; ++i)
      acc[0][i] += acc[1][i];
  }

  // The previous item's store still reads the out buffer.
  if (consumer == 0) ptx::cp_async_bulk_wait_group_read();
  ptx::bar_sync(1, kConsumerThreads);
  const __nv_bfloat162 global_scale = __bfloat162bfloat162(__ushort_as_bfloat16(p.global_scale[expert]));
  write_out<kRows, kGated>(p, acc[0], global_scale, out, consumer, lane, ntile, first_row);
}

SGL_DEVICE void producer_loop(const GemmParams& p, SharedHeader* header, uint8_t* ring, int num_items) {
  int k = 0, slot = 0;
  uint32_t item_phase = 0, phase = 0;
  while (true) {
    ptx::mbar_wait_parity(&header->item_empty[k], item_phase ^ 1);
    const int item = atomicAdd(p.counter, 1);
    header->item[k] = item;
    ptx::mbar_arrive(&header->item_full[k]);
    if (item >= num_items) return;

    const int4 tile = p.tiles[item / p.items_per_tile];
    const int ntile = item % p.items_per_tile;
    const int expert = tile.x, first_row = tile.y, rows = tile.z;
    const int stages_slot = stages_per_slot(rows);
    const int x_bytes = rows * 128;
    const int width = width_index(rows), s_index = slot_index(stages_slot);
    const uint32_t bytes = stages_slot * (x_bytes + kStageCodeBytes + kStageScaleBytes);
    const int first_k_row = expert * p.stages * 4;
    for (int stage = 0; stage < p.stages; stage += stages_slot) {
      ptx::mbar_wait_parity(&header->slot_empty[slot], phase ^ 1);
      ptx::mbar_arrive_expect_tx(&header->slot_full[slot], bytes);
      uint8_t* st = ring + slot * kSlotBytes;
      uint64_t* bar = &header->slot_full[slot];
      for (int kk = 0; kk < stages_slot; ++kk) {
        ptx::cp_async_bulk_tensor_2d(st + kk * x_bytes, &p.x_map[width], (stage + kk) * kStageK, first_row, bar);
      }
      uint8_t* codes = st + stages_slot * x_bytes;
      const int k_row = first_k_row + stage * 4;
      ptx::cp_async_bulk_tensor_2d(codes, &p.code_map[s_index], ntile * (kCodeRowBytes / 8), k_row, bar);
      ptx::cp_async_bulk_tensor_2d(
          codes + stages_slot * kStageCodeBytes, &p.scale_map[s_index], ntile * (kScaleRowBytes / 8), k_row, bar);
      if (++slot == kNumSlots) {
        slot = 0;
        phase ^= 1;
      }
    }
    k ^= 1;
    if (k == 0) item_phase ^= 1;
  }
}

template <bool kEncodedWords, bool kGated>
SGL_DEVICE void consumer_loop(const GemmParams& p, SharedHeader* header, uint8_t* ring, uint8_t* out, int num_items) {
  int k = 0, slot = 0;
  uint32_t item_phase = 0, phase = 0;
  while (true) {
    ptx::mbar_wait_parity(&header->item_full[k], item_phase);
    const int item = header->item[k];
    ptx::bar_sync(1, kConsumerThreads);
    ptx::mbar_arrive(&header->item_empty[k]);
    if (item >= num_items) break;
    k ^= 1;
    if (k == 0) item_phase ^= 1;

    const int4 tile = p.tiles[item / p.items_per_tile];
    const int ntile = item % p.items_per_tile;
    const auto run_item = [&]<int kRows>() {
      consumer_item<kEncodedWords, kRows, kGated>(p, header, ring, out, slot, phase, tile.x, tile.y, ntile);
    };
    switch (tile.z) {
      case 32:
        run_item.template operator()<32>();
        break;
      case 64:
        run_item.template operator()<64>();
        break;
      case 96:
        run_item.template operator()<96>();
        break;
      case 128:
        run_item.template operator()<128>();
        break;
      case 160:
        run_item.template operator()<160>();
        break;
      default:
        run_item.template operator()<256>();
        break;
    }
  }
  if (threadIdx.x == kProducerThreads) ptx::cp_async_bulk_wait_group();
}

template <bool kEncodedWords, bool kGated>
__global__ void __launch_bounds__(kThreads, 1) moe_wgmma_gemm_kernel(const __grid_constant__ GemmParams p) {
  extern __shared__ __align__(kSmemAlign) uint8_t smem_raw[];
  const uint32_t raw = ptx::to_shared(smem_raw);
  uint8_t* smem = smem_raw + (((raw + kSmemAlign - 1) & ~(kSmemAlign - 1u)) - raw);
  auto* header = reinterpret_cast<SharedHeader*>(smem);
  uint8_t* ring = smem + kRingOffset;
  uint8_t* out = smem + kOutOffset;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < kNumSlots; ++s) {
      ptx::mbar_init(&header->slot_full[s], 1);
      ptx::mbar_init(&header->slot_empty[s], kConsumerThreads);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      ptx::mbar_init(&header->item_full[k], 1);
      ptx::mbar_init(&header->item_empty[k], kConsumerThreads);
    }
    ptx::fence_barrier_init();
  }
  __syncthreads();
  const int num_items = *p.num_tiles * p.items_per_tile;
  if (threadIdx.x < kProducerThreads) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegs));
    if (threadIdx.x == 0) producer_loop(p, header, ring, num_items);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsumerRegs));
    consumer_loop<kEncodedWords, kGated>(p, header, ring, out, num_items);
  }
}

// Aligner expert-id runs use the widest fitting tile; width_mask bit i allows i + 1 blocks.
__global__ void moe_wgmma_plan_kernel(
    int32_t* __restrict__ expert_ids,
    int32_t max_blocks,
    const int32_t* __restrict__ num_rows,
    int4* __restrict__ tiles,
    int32_t* __restrict__ num_tiles,
    int32_t* __restrict__ counters,
    int32_t block_rows,
    int32_t width_mask) {
  const int num_blocks = *num_rows / block_rows;
  int n = 0;
  for (int b = 0; b < num_blocks;) {
    const int expert = expert_ids[b];
    int run = 1;
    while (b + run < num_blocks && expert_ids[b + run] == expert)
      ++run;
    // A negative expert marks blocks of dropped routes, which some aligners emit: no tile.
    for (int left = expert < 0 ? 0 : run, block = b; left > 0;) {
      int blocks = min(left, kMaxTileRows / block_rows);
      while (!((width_mask >> (blocks - 1)) & 1))
        --blocks;
      tiles[n++] = make_int4(expert, block * block_rows, blocks * block_rows, 0);
      block += blocks;
      left -= blocks;
    }
    b += run;
  }
  // -1 marks the unused blocks for the filtered activation kernel.
  for (int b = num_blocks; b < max_blocks; ++b)
    expert_ids[b] = -1;
  *num_tiles = n;
  counters[0] = 0;
  counters[1] = 0;
}

// Row copies between tile order and caller order. kToTiles: dst[row] = src[id / top_k]; else dst[id] = src[row].
template <bool kToTiles>
__global__ void __launch_bounds__(256) moe_wgmma_rows_kernel(
    const int4* __restrict__ src,
    int4* __restrict__ dst,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ num_rows,
    int32_t row_vecs,
    int32_t num_routes,
    int32_t top_k,
    int32_t* __restrict__ route_to_row) {
  const int rows = *num_rows;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int id = sorted_ids[row];
    if (id >= num_routes) continue;
    // A row has one block and a route one row: one thread per row writes its own element.
    if (kToTiles && route_to_row != nullptr && threadIdx.x == 0) route_to_row[id] = row;
    const int64_t src_row = kToTiles ? id / top_k : row;
    const int64_t dst_row = kToTiles ? row : id;
    for (int v = threadIdx.x; v < row_vecs; v += blockDim.x) {
      dst[dst_row * row_vecs + v] = src[src_row * row_vecs + v];
    }
  }
}

}  // namespace device::moe_wgmma

/// \brief One expert GEMM over tile-ordered rows, in place of `moe_wna16_marlin_gemm`.
template <bool kEncodedWords>
inline void moe_wgmma_gemm(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView num_tiles,
    tvm::ffi::TensorView counter,
    bool gated) {
  using namespace host;
  namespace d = device::moe_wgmma;

  auto Rows = SymbolicSize{"rows"};
  auto E = SymbolicSize{"experts"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  const int64_t k = x.size(1), n = scales.size(2), out_n = gated ? n / 2 : n;
  CHECK_HOST(k % (4 * d::kStageK) == 0 && n % d::kNTileRows == 0) << "K = " << k << ", N = " << n;
  TensorMatcher({Rows, k})  //
      .with_dtype<bf16_t>()
      .with_device(device_)
      .verify(x);
  TensorMatcher({Rows, out_n})  //
      .with_dtype<bf16_t>()
      .with_device(device_)
      .verify(out);
  TensorMatcher({E, k / 16, 2 * n})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(weight);
  TensorMatcher({E, k / 16, n})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device(device_)
      .verify(scales);
  TensorMatcher({E})  //
      .with_dtype<bf16_t>()
      .with_device(device_)
      .verify(global_scale);
  TensorMatcher({-1, 4})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(tiles);
  TensorMatcher({1})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(num_tiles)
      .verify(counter);
  const auto rows = static_cast<uint64_t>(Rows.unwrap()), k_rows = static_cast<uint64_t>(E.unwrap() * k / 16);
  const auto bf16_map = [&](const tvm::ffi::TensorView& t, uint32_t box_width, uint32_t tile_rows) {
    const auto width = static_cast<uint64_t>(t.size(1));
    return marlin::make_2d_map(
        t.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        width,
        rows,
        width * 2,
        box_width,
        tile_rows,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE);
  };
  const auto word_map = [&](const tvm::ffi::TensorView& t, uint64_t row_bytes, uint32_t box_bytes, uint32_t box_rows) {
    return marlin::make_2d_map(
        t.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT64,
        row_bytes / 8,
        k_rows,
        row_bytes,
        box_bytes / 8,
        box_rows,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE);
  };
  d::GemmParams params{};
  for (int i = 0; i < d::kNumWidths; ++i) {
    params.x_map[i] = bf16_map(x, d::kStageK, d::kTileRows[i]);
    params.out_map[i] = bf16_map(out, d::kNTileRows / 2, d::kTileRows[i]);
  }
  for (int i = 0; i < 3; ++i) {
    const uint32_t box_rows = (4u >> i) * 4;
    params.code_map[i] = word_map(weight, 2 * n * sizeof(int32_t), d::kCodeRowBytes, box_rows);
    params.scale_map[i] = word_map(scales, n, d::kScaleRowBytes, box_rows);
  }
  params.tiles = static_cast<const int4*>(tiles.data_ptr());
  params.num_tiles = static_cast<const int*>(num_tiles.data_ptr());
  params.global_scale = static_cast<const uint16_t*>(global_scale.data_ptr());
  params.counter = static_cast<int*>(counter.data_ptr());
  params.items_per_tile = n / d::kNTileRows;
  params.stages = k / d::kStageK;
  params.mul_nibble0 = device::marlin::kFp4MulNibble0;
  params.mul_nibble1 = device::marlin::kFp4MulNibble1;
  params.mul_scale = 16;
  params.mul_scale_top = 7;

  const DLDevice dev = device_.unwrap();
  const auto launch = [&]<auto kernel>() {
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, d::kSmemBytes);
    LaunchKernel(runtime::get_sm_count(dev.device_id), d::kThreads, dev, d::kSmemBytes)(kernel, params);
  };
  if (gated) {
    launch.template operator()<d::moe_wgmma_gemm_kernel<kEncodedWords, true>>();
  } else {
    launch.template operator()<d::moe_wgmma_gemm_kernel<kEncodedWords, false>>();
  }
}

inline void moe_wgmma_plan(
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_rows,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView num_tiles,
    tvm::ffi::TensorView counters,
    int64_t block_rows,
    int64_t width_mask) {
  using namespace host;
  auto B = SymbolicSize{"blocks"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({B})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(expert_ids);
  TensorMatcher({B, 4})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(tiles);
  TensorMatcher({1})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(num_rows)
      .verify(num_tiles);
  TensorMatcher({2})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(counters);
  // Every allowed width must be a GEMM tile, and bit 0 must be set: the search steps down to one block.
  namespace d = device::moe_wgmma;
  bool widths_ok = block_rows > 0 && d::kMaxTileRows % block_rows == 0 && (width_mask & 1) != 0;
  for (int64_t i = 0; widths_ok && i < d::kMaxTileRows / block_rows; ++i) {
    if ((width_mask >> i) & 1) {
      bool found = false;
      for (const int rows : d::kTileRows)
        found |= rows == (i + 1) * block_rows;
      widths_ok = found;
    }
  }
  CHECK_HOST(widths_ok) << "block_rows = " << block_rows << ", width_mask = " << width_mask;
  LaunchKernel(1, 1, device_.unwrap())(
      d::moe_wgmma_plan_kernel,
      static_cast<int32_t*>(expert_ids.data_ptr()),
      static_cast<int32_t>(expert_ids.size(0)),
      static_cast<const int32_t*>(num_rows.data_ptr()),
      static_cast<int4*>(tiles.data_ptr()),
      static_cast<int32_t*>(num_tiles.data_ptr()),
      static_cast<int32_t*>(counters.data_ptr()),
      static_cast<int32_t>(block_rows),
      static_cast<int32_t>(width_mask));
}

inline void moe_wgmma_rows(
    tvm::ffi::TensorView src,
    tvm::ffi::TensorView dst,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView num_rows,
    int64_t num_routes,
    int64_t top_k,
    bool to_tiles,
    tvm::ffi::Optional<tvm::ffi::TensorView> route_to_row) {
  using namespace host;
  auto W = SymbolicSize{"row_width"};
  auto S = SymbolicSize{"sorted_rows"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  // Separate matchers: an unbound size binds on its first verify, and the two sides differ in rows.
  TensorMatcher({-1, W})  //
      .with_dtype<bf16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(src);
  TensorMatcher({-1, W})  //
      .with_dtype<bf16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(dst);
  TensorMatcher({S})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(sorted_ids);
  TensorMatcher({1})  //
      .with_dtype<int32_t>()
      .with_device(device_)
      .verify(num_rows);
  const int64_t row_bytes = W.unwrap() * static_cast<int64_t>(sizeof(bf16_t));
  const int64_t tile_rows = (to_tiles ? dst : src).size(0), token_rows = (to_tiles ? src : dst).size(0);
  CHECK_HOST(row_bytes % 16 == 0 && top_k > 0 && num_routes >= 0 && tile_rows >= S.unwrap())
      << "row bytes " << row_bytes << ", top_k " << top_k << ", " << tile_rows << " tile rows";
  CHECK_HOST(token_rows * (to_tiles ? top_k : 1) >= num_routes) << token_rows << " rows for " << num_routes << " routes";
  int32_t* map = nullptr;
  if (route_to_row.has_value()) {  // the gather's: tile row of each copied route
    CHECK_HOST(to_tiles);
    TensorMatcher({num_routes}).with_dtype<int32_t>().with_device(device_).verify(route_to_row.value());
    map = static_cast<int32_t*>(route_to_row.value().data_ptr());
  }
  const DLDevice device = device_.unwrap();
  const auto grid = 2 * host::runtime::get_sm_count(device.device_id);
  const auto launch = [&](auto kernel) {
    LaunchKernel(grid, 256, device)(
        kernel,
        static_cast<const int4*>(src.data_ptr()),
        static_cast<int4*>(dst.data_ptr()),
        static_cast<const int32_t*>(sorted_ids.data_ptr()),
        static_cast<const int32_t*>(num_rows.data_ptr()),
        static_cast<int32_t>(row_bytes / 16),
        static_cast<int32_t>(num_routes),
        static_cast<int32_t>(top_k),
        map);
  };
  if (to_tiles) {
    launch(device::moe_wgmma::moe_wgmma_rows_kernel<true>);
  } else {
    launch(device::moe_wgmma::moe_wgmma_rows_kernel<false>);
  }
}

}  // namespace sglang
