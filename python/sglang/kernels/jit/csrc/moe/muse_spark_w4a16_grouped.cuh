// Muse Spark routed experts, large batches (prefill) on SM90: grouped W4A16 GEMMs that dequantize the packed
// NVFP4 weights in registers and feed them to wgmma as the register A operand.
//
// The GEMM follows the prefill expert kernel of vjeux's Open Kernel Challenge 2026 `muse_prefill_layer`
// (https://github.com/vjeux/okc-2026, commit f35a41e; Copyright vjeux; Apache License, Version 2.0,
// https://www.apache.org/licenses/LICENSE-2.0; challenge submissions are Apache-2.0 by the challenge terms):
// weights as the register A operand of m64nNk16 wgmma, tokens bulk-copied into a 128B-swizzled ring, one producer
// warp and two consumer warpgroups, SwiGLU in the GEMM1 epilogue.
// SPDX-SnippetBegin
// SPDX-License-Identifier: Apache-2.0
// SPDX-SnippetCopyrightText: Copyright vjeux
// SPDX-SnippetName: vjeux okc-2026 muse_prefill_layer expert GEMM (structure; rewritten for SGLang)
//
// Changes for SGLang (2026-11): reads the fused kernel's packed weights in place (K permuted per 64-K chunk), table
// scale decode, the dequantize + BF16 GEMM path's rounding points, atomic-claimed tiles in fixed K order.
// SPDX-SnippetEnd
#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/runtime.cuh>  // For runtime::get_sm_count
#include <sgl_kernel/utils.cuh>    // For LaunchKernel, CHECK_CUDA

#include <cuda.h>
#include <cudaTypedefs.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

// token tiles: any multiple of 16 rows (CUTLASS's extended m64nNk16 set)
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include "cute/arch/mma_sm90.hpp"
#include "muse_spark_w4a16_scales.cuh"
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>

namespace sglang {
namespace {
namespace muse_w4a16_grouped {

constexpr int kHidden = 4096;                // K of both GEMMs (hidden and intermediate size)
constexpr int kStages = kHidden / 64;        // 64-K stages per item
constexpr int kPieceScales = muse_w4a16_scales::kPieceScaleBytes;
constexpr int kPiece = 2048 + kPieceScales;  // one 16-row block x 256 K: 2 KB codes + block scales
constexpr int kScaleBytes = kPiece - 2048;   // block scales of one 16-row block x 256 K
constexpr int kBlockBytes = 16 * kPiece;     // one 16-row block over all of K
// Items of 256 weight rows x <= 128 tokens, not 128 x 256: a stage reads 28 instead of 38 KB from L2.
constexpr int kTileRows = 128;               // largest token tile
constexpr int kTileStep = 16;                // token tile widths are multiples of this
constexpr int kItemBlocks = 16;              // 16-row weight blocks per item; warp q owns blocks q and q + 8
constexpr int kSlotX = kTileRows * 128;      // token tile x 64 K, bf16, 128B-swizzled rows
constexpr int kCodeBytes = kItemBlocks * 512;
constexpr int kSlot = kSlotX + kCodeBytes + 4096;  // + codes and scales of the item's blocks (1024-aligned)
constexpr int kWeightBytes = kCodeBytes + kItemBlocks * kScaleBytes;  // weight bytes per stage
constexpr int kNumSlots = 5;
constexpr int kItemOff = 128;   // after the barriers: the item of each ring slot's first stage
constexpr int kTileOff = 256;   // and its tile (expert, first row, rows, scale as float bits)
constexpr int kRingOff = 2048;  // barriers, then the scale table at 1024
constexpr int kStagingOff = kRingOff + kNumSlots * kSlot;
// epilogue staging: GEMM1 two planes of 128 B rows; GEMM2 rows of 256 bf16 + 16 B pad, then 1 KB alignment slack
constexpr int kStagingRow = 528;
constexpr int kSmemBytes = kStagingOff + kTileRows * kStagingRow + 1024;
constexpr int kThreads = 384;  // warpgroup 0: producer warp; warpgroups 1 and 2: 128 weight rows each
static_assert(kSlot % 1024 == 0 && kRingOff % 1024 == 0, "slots must stay 1024-aligned for the 128B swizzle");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
// 2-D tensor-map box at element coordinates (c0, c1) -> shared memory, completing on `bar`
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
          "r"(dst),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(bar)
      : "memory");
}
// shared -> global bulk copy (own bulk group); keep the source until wait_bulk_reads()
__device__ __forceinline__ void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void wait_bulk_reads() {
  asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
// make generic-proxy shared writes visible to bulk copies after the next barrier
__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

// wgmma descriptor of a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

template <int N>
using RsOp = decltype(cute::SM90::GMMA::rs_op_selector<
                      cute::bfloat16_t,
                      cute::bfloat16_t,
                      float,
                      cute::Shape<cute::_64, cute::Int<N>, cute::_16>>());

template <int N, size_t... I>
__device__ __forceinline__ void
wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc, std::index_sequence<I...>) {
  RsOp<N>::fma(a[0], a[1], a[2], a[3], desc, d[I]...);
}

// One word (8 E2M1 codes of a k16 A fragment) -> 4 bf16x2 (e2m1 * 2^-126, as dq4) times the block scales * 2^64.
__device__ __forceinline__ void decode_a(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = bmul2(q & M, sg);
  a[1] = bmul2((q * 16u) & M, sg8);
  a[2] = bmul2(__funnelshift_l(q, q, 10) & M, sg);
  a[3] = bmul2(((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u), sg8);
}

// Position of intermediate column c (0..63 within a 64-K chunk) in the permuted chunk: the packer stores lane t's
// k16 step s at K = 16 t + 4 s + {0, 1, 2, 3}, i.e. MMA k index 2 t + 8 hi + u <-> K = 16 t + 4 s + 2 hi + u.
__device__ __forceinline__ int kperm_pos(int c) {
  return 16 * ((c >> 2) & 3) + 8 * ((c >> 1) & 1) + 2 * (c >> 4) + (c & 1);
}

struct Params {
  CUtensorMap codes;    // packed weights [E][blocks][16 pieces][kPiece] as uint64 [E * blocks][kBlockBytes / 8]:
  CUtensorMap scales;   // boxes of kItemBlocks blocks x one stage's 512 B of codes / one piece's scales
  const float* gscale;  // [E] expert global scale
  const uint32_t* lut;  // [256] e4m3 byte -> bf16x2 (value * 2^64)
  const uint8_t* x;     // [64 stages][rows][128 B]: gathered tokens (GEMM1) or intermediate (GEMM2)
  uint8_t* out;         // GEMM1: intermediate in the x layout; GEMM2: bf16 [rows][4096]
  const int4* tiles;    // [0].x = tile count; [1 + i] = (expert, first row, rows, 0)
  int* next;            // tiles[0].y / .z (GEMM1 / GEMM2), zeroed by gather: items claimed beyond the first gridDim.x
  int64_t rows;         // row capacity (stride of a 64-K stage plane)
  int blocks;           // 16-row blocks per expert (512 for gate/up, 256 for down)
  uint32_t sc_off4;     // W4A16_SC6: block scale offset byte, in all four bytes
};

// Ring position shared by the producer and the consumers: both walk the same items and stages in order.
struct Ring {
  int slot = 0;
  uint32_t phase = 0;
  __device__ __forceinline__ void advance() {
    if (++slot == kNumSlots) slot = 0, phase ^= 1;
  }
};

// One thread; items are claimed dynamically, published with their tile at kItemOff / kTileOff[slot] with the slot's
// first stage; num_items ends the consumers.
__device__ __forceinline__ void producer(const Params& p, uint8_t* base, int num_items, int ntiles_w) {
  const uint32_t bars = smem_u32(base), ring = smem_u32(base + kRingOff);
  int* slot_item = reinterpret_cast<int*>(base + kItemOff);
  int4* slot_tile = reinterpret_cast<int4*>(base + kTileOff);
  Ring r;
  for (int item = blockIdx.x;; r.advance()) {
    const int next = item < num_items ? gridDim.x + atomicAdd(p.next, 1) : num_items;
    const int4 ti = item < num_items ? p.tiles[1 + item / ntiles_w] : make_int4(0, 0, 0, 0);
    const float cs = item < num_items ? p.gscale[ti.x] * 0x1p62f : 0.f;
    mbar_wait(bars + 64 + 8 * r.slot, r.phase ^ 1);
    slot_item[r.slot] = min(item, num_items);
    slot_tile[r.slot] = make_int4(ti.x, ti.y, ti.z, __float_as_int(cs));
    if (item >= num_items) {
      mbar_arrive(bars + 8 * r.slot);
      return;
    }
    const int block0 = ti.x * p.blocks + kItemBlocks * (item % ntiles_w);
    const uint8_t* x = p.x + (int64_t)ti.y * 128;
    const uint32_t xbytes = ti.z * 128;
    for (int ks = 0; ks < kStages; ++ks) {
      if (ks > 0) {
        r.advance();
        mbar_wait(bars + 64 + 8 * r.slot, r.phase ^ 1);
      }
      const uint32_t full = bars + 8 * r.slot, slot = ring + r.slot * kSlot;
      const int col = (ks >> 2) * (kPiece / 8);
      mbar_expect_tx(full, xbytes + kWeightBytes);
      tma_2d(slot + kSlotX, &p.codes, col + (ks & 3) * 64, block0, full);
      tma_2d(slot + kSlotX + kCodeBytes, &p.scales, col + 2048 / 8, block0, full);
      bulk_g2s(slot, x + (int64_t)ks * p.rows * 128, xbytes, full);
    }
    item = next;
  }
}

// One item: 256 weight rows (warp q: 16-row blocks q and q + 8, one m64 wgmma each per warpgroup) x N token columns.
template <int N, bool kGated>
__device__ __forceinline__ void consume_item(const Params& p, uint8_t* base, Ring& r, int4 ti, int wt) {
  const int ctid = threadIdx.x - 128, q = ctid >> 5, lane = ctid & 31, g = lane >> 2, t = lane & 3;
  const uint32_t bars = smem_u32(base);
  const uint32_t* lut = reinterpret_cast<const uint32_t*>(base + 1024);
  float acc[2][N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[0][i] = acc[1][i] = 0.f;
  uint32_t a[2][2][4];
  int prev = 0;
  for (int ks = 0; ks < kStages; ++ks, r.advance()) {
    mbar_wait(bars + 8 * r.slot, r.phase);
    const uint8_t* slot = base + kRingOff + r.slot * kSlot;
    const uint32_t* wq = reinterpret_cast<const uint32_t*>(slot + kSlotX + q * 512 + lane * 16);
    uint32_t sg[2], sg8[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int blk = q + 8 * h;
      const uint2 sc =
          muse_w4a16_scales::load_block_scales(slot + kSlotX + kCodeBytes + blk * kScaleBytes, lane, p.sc_off4);
      const uint32_t sw = ((ks & 2) ? sc.y : sc.x) >> ((ks & 1) * 16);
      sg[h] = lut[sw & 0xFF], sg8[h] = lut[(sw >> 8) & 0xFF];
    }
    const uint64_t desc = desc_sw128(smem_u32(slot));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      decode_a(wq[s], sg[0], sg8[0], a[s & 1][0]);
      decode_a(wq[1024 + s], sg[1], sg8[1], a[s & 1][1]);
      cute::warpgroup_arrive();
#pragma unroll
      for (int h = 0; h < 2; ++h)
        wgmma_rs<N>(acc[h], a[s & 1][h], desc + 2 * s, std::make_index_sequence<N / 2>{});
      cute::warpgroup_commit_batch();
      cute::warpgroup_wait<1>();
    }
    if (ks > 0) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 64 + 8 * prev);
    }
    prev = r.slot;
  }
  cute::warpgroup_wait<0>();
  __syncwarp();
  if (lane == 0) mbar_arrive(bars + 64 + 8 * prev);

  const float cs = __int_as_float(ti.w);
  uint8_t* stg = base + kStagingOff;
  const int n = ti.z;
  wait_bulk_reads();
  consumer_sync();  // the previous item's copy-out has read the staging buffer
  if constexpr (kGated) {
    const int pos = kperm_pos(8 * q + g);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const int tok = 8 * j + 2 * t + b;
          const float gate = round_bf16(acc[h][4 * j + b] * cs), up = round_bf16(acc[h][4 * j + 2 + b] * cs);
          const float y = __fdividef(gate, 1.f + __expf(-gate)) * up;
          *reinterpret_cast<__nv_bfloat16*>(
              stg + h * kSlotX + tok * 128 + (((pos >> 3) ^ (tok & 7)) << 4) + (pos & 7) * 2) = __float2bfloat16_rn(y);
        }
    fence_async_smem();
    consumer_sync();
    if (ctid < 2)
      bulk_s2g(p.out + ((int64_t)(2 * wt + ctid) * p.rows + ti.y) * 128, smem_u32(stg + ctid * kSlotX), n * 128);
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c0 = 128 * h + 16 * q + g;
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          __nv_bfloat16* row = reinterpret_cast<__nv_bfloat16*>(stg + (8 * j + 2 * t + b) * kStagingRow);
          row[c0] = __float2bfloat16_rn(acc[h][4 * j + b] * cs);
          row[c0 + 8] = __float2bfloat16_rn(acc[h][4 * j + 2 + b] * cs);
        }
    }
    fence_async_smem();
    consumer_sync();
    if (ctid < n)
      bulk_s2g(p.out + ((ti.y + ctid) * (int64_t)kHidden + wt * 256) * 2, smem_u32(stg + ctid * kStagingRow), 512);
  }
}

// consume_item at the narrowest width N >= ti.z
template <int N, bool kGated>
__device__ __forceinline__ void consume_tile(const Params& p, uint8_t* base, Ring& r, int4 ti, int wt) {
  if constexpr (N < kTileRows)
    if (ti.z > N) return consume_tile<N + kTileStep, kGated>(p, base, r, ti, wt);
  consume_item<N, kGated>(p, base, r, ti, wt);
}

template <bool kGated>
__global__ void __launch_bounds__(kThreads, 1) grouped_gemm(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  const uint32_t bars = smem_u32(base);
  if (threadIdx.x < kNumSlots) {
    mbar_init(bars + 8 * threadIdx.x, 1);       // full: the producer's expect_tx
    mbar_init(bars + 64 + 8 * threadIdx.x, 8);
  }
  for (int i = threadIdx.x; i < 256; i += kThreads)
    reinterpret_cast<uint32_t*>(base + 1024)[i] = p.lut[i];
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  __syncthreads();
  const int ntiles_w = kGated ? 32 : 16;
  const int num_items = p.tiles[0].x * ntiles_w;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) producer(p, base, num_items, ntiles_w);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int* slot_item = reinterpret_cast<const int*>(base + kItemOff);
  for (Ring r;;) {
    mbar_wait(bars + 8 * r.slot, r.phase);
    const int item = slot_item[r.slot];
    if (item >= num_items) {
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");  // this thread's copy-outs are complete
      return;
    }
    const int4 ti = reinterpret_cast<const int4*>(base + kTileOff)[r.slot];
    consume_tile<kTileStep, kGated>(p, base, r, ti, item % ntiles_w);
  }
}

// Gather routed rows in moe_align order (block size 8, so a row's swizzle phase is row & 7 in every tile) as
// [64-K stage][row][128 B], permuted like the weights and swizzled; pad rows are zero. Block 0's first warp also
// writes the tile list: per local expert, the fewest tiles of at most 128 rows, of equal width (multiple of 16).
__global__ void __launch_bounds__(256) gather_rows(
    const uint4* __restrict__ hidden,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ block_experts,
    const int32_t* __restrict__ num_rows_ptr,
    uint4* __restrict__ xt,
    int32_t* __restrict__ slot_rows,
    int4* __restrict__ tiles,
    int64_t rows,
    int num_slots,
    int top_k,
    int num_local) {
  const int num_rows = num_rows_ptr[0];
  if (blockIdx.x == 0 && threadIdx.x < 32) {
    const int e = threadIdx.x, nblk = num_rows / 8;
    int lo = 0, hi = 0;
    for (int step = 1 << 30; step > 0; step >>= 1) {
      if (lo + step <= nblk && block_experts[lo + step - 1] < e) lo += step;
      if (hi + step <= nblk && block_experts[hi + step - 1] <= e) hi += step;
    }
    const int count = e < num_local ? 8 * (hi - lo) : 0;
    const int nt = (count + kTileRows - 1) / kTileRows;
    const int width = (count + nt * kTileStep - 1) / max(nt * kTileStep, 1) * kTileStep;
    int first = nt;
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, first, d);
      if (e >= d) first += v;
    }
    first -= nt;
    for (int i = 0; i < nt; ++i)
      tiles[1 + first + i] = make_int4(e, 8 * lo + i * width, min(width, count - i * width), 0);
    if (e == 31) tiles[0] = make_int4(first + nt, 0, 0, 0);
  }
  const int64_t groups = (int64_t)num_rows * kStages * 8;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < groups; i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t row = i / (kStages * 8);
    const int ks = static_cast<int>(i / 8 % kStages);
    const int v = static_cast<int>(i % 8);
    const int slot = __ldg(sorted_ids + row);
    uint4 out = make_uint4(0, 0, 0, 0);
    if (slot < num_slots) {
      const uint32_t* __restrict__ src = reinterpret_cast<const uint32_t*>(hidden + (int64_t)(slot / top_k) * (kHidden / 8) + ks * 8);
      out = make_uint4(src[v], src[v + 8], src[v + 16], src[v + 24]);
      if (ks == 0 && v == 0) slot_rows[slot] = static_cast<int32_t>(row);
    }
    xt[((int64_t)ks * rows + row) * 8 + (v ^ (row & 7))] = out;
  }
}

}  // namespace muse_w4a16_grouped

/**
 * \brief Expert-sorted row gather and tile list for MuseSparkW4A16Grouped::gemm.
 *
 * \param hidden        bf16 [T, 4096]
 * \param sorted_ids    int32 [>= R] moe_align (block size 8) route of each sorted row; pads hold T * top_k
 * \param block_experts int32 [R / 8] local expert of each 8-row block (R: the row capacity)
 * \param num_rows      int32 [>= 1] device count of sorted rows (multiple of 8)
 * \param xt            bf16 [R * 4096] gathered rows, [64-K stage][R][64] permuted and swizzled
 * \param slot_rows     int32 [T * top_k] sorted row of each local route (other entries are left unwritten)
 * \param tiles         int32 [>= 4 * (2 + R / 128 + E)] tile list
 */
struct MuseSparkW4A16Grouped {
  static void encode_weight_map(CUtensorMap* map, void* base, int64_t num_blocks, uint32_t cols) {
    using namespace host;
    static const auto encode = [] {
      void* sym = nullptr;
      cudaDriverEntryPointQueryResult status;
      RuntimeDeviceCheck(
          cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
      RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
      return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
    }();
    namespace k = muse_w4a16_grouped;
    const cuuint64_t gdim[2] = {k::kBlockBytes / 8, static_cast<cuuint64_t>(num_blocks)};
    const cuuint64_t gstride[1] = {k::kBlockBytes};
    const cuuint32_t box[2] = {cols, k::kItemBlocks}, estride[2] = {1, 1};
    const CUresult res = encode(
        map,
        CU_TENSOR_MAP_DATA_TYPE_UINT64,
        2,
        base,
        gdim,
        gstride,
        box,
        estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  }

  static void gather(
      const tvm::ffi::TensorView hidden,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView block_experts,
      const tvm::ffi::TensorView num_rows,
      const tvm::ffi::TensorView xt,
      const tvm::ffi::TensorView slot_rows,
      const tvm::ffi::TensorView tiles,
      int64_t top_k,
      int64_t num_local) {
    using namespace host;
    namespace k = muse_w4a16_grouped;
    auto T = SymbolicSize{"num_tokens"};
    auto B = SymbolicSize{"row_blocks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, k::kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(hidden);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(block_experts);
    for (const auto& v : {sorted_ids, num_rows, slot_rows, tiles})
      TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(v);
    TensorMatcher({-1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(xt);
    const int64_t rows = 8 * B.unwrap();
    RuntimeCheck(sorted_ids.size(0) >= rows && xt.size(0) == rows * k::kHidden, "gather: row capacity mismatch");
    RuntimeCheck(slot_rows.size(0) >= T.unwrap() * top_k, "gather: slot_rows too small");
    RuntimeCheck(tiles.size(0) >= 4 * (2 + rows / k::kTileRows + num_local), "gather: tile list too small");
    RuntimeCheck(num_local > 0 && num_local <= 32, "gather: 1..32 local experts");
    const DLDevice dev = device.unwrap();
    const int64_t work = (rows * k::kStages * 8 + 255) / 256;
    const int64_t grid = std::max<int64_t>(1, std::min<int64_t>(work, 8 * runtime::get_sm_count(dev.device_id)));
    LaunchKernel(dim3(static_cast<unsigned>(grid)), 256, dev)(
        k::gather_rows,
        static_cast<const uint4*>(hidden.data_ptr()),
        static_cast<const int32_t*>(sorted_ids.data_ptr()),
        static_cast<const int32_t*>(block_experts.data_ptr()),
        static_cast<const int32_t*>(num_rows.data_ptr()),
        static_cast<uint4*>(xt.data_ptr()),
        static_cast<int32_t*>(slot_rows.data_ptr()),
        static_cast<int4*>(tiles.data_ptr()),
        rows,
        static_cast<int>(T.unwrap() * top_k),
        static_cast<int>(top_k),
        static_cast<int>(num_local));
  }

  /**
   * \brief out = GEMM over the tile list: gate/up (SwiGLU, intermediate in the x layout) or down (bf16 rows).
   *
   * \param w         uint8 [E, blocks * 16 * kPiece] packed weights (fused-kernel layout)
   * \param gscale    fp32 [E] expert global scale
   * \param scale_lut int32 [256] e4m3 byte -> bf16x2 (value * 2^64)
   * \param x         bf16 [R * 4096] in the gather layout
   * \param out       bf16 [R * 4096]
   * \param tiles     int32 tile list written by gather (one gemm per direction: its item counter is consumed)
   * \param scale_offset W4A16_SC6: the byte added to every stored 6-bit block scale
   */
  static void gemm(
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView gscale,
      const tvm::ffi::TensorView scale_lut,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView tiles,
      bool gate_up,
      int64_t scale_offset) {
    using namespace host;
    namespace k = muse_w4a16_grouped;
    auto E = SymbolicSize{"num_local_experts"};
    auto B = SymbolicSize{"weight_bytes"};
    auto N = SymbolicSize{"elements"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, B}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device).verify(gscale);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(device).verify(scale_lut);
    TensorMatcher({N}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x).verify(out);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(tiles);
    const int blocks = gate_up ? 2 * k::kHidden / 16 : k::kHidden / 16;
    RuntimeCheck(B.unwrap() == (int64_t)blocks * k::kBlockBytes, "grouped gemm: packed weight size");
    RuntimeCheck(N.unwrap() % (8 * k::kHidden) == 0, "grouped gemm: whole 8-row blocks");
    k::Params p{};
    encode_weight_map(&p.codes, w.data_ptr(), E.unwrap() * blocks, 512 / 8);
    encode_weight_map(&p.scales, w.data_ptr(), E.unwrap() * blocks, k::kScaleBytes / 8);
    p.gscale = static_cast<const float*>(gscale.data_ptr());
    p.lut = static_cast<const uint32_t*>(scale_lut.data_ptr());
    p.x = static_cast<const uint8_t*>(x.data_ptr());
    p.out = static_cast<uint8_t*>(out.data_ptr());
    p.tiles = static_cast<const int4*>(tiles.data_ptr());
    p.next = static_cast<int*>(tiles.data_ptr()) + (gate_up ? 1 : 2);
    p.rows = N.unwrap() / k::kHidden;
    p.blocks = blocks;
    p.sc_off4 = W4A16_SC6 ? static_cast<uint32_t>(scale_offset) * 0x01010101u : 0u;
    const auto kernel = gate_up ? k::grouped_gemm<true> : k::grouped_gemm<false>;
    static const bool attr_set = [] {
      for (auto f : {k::grouped_gemm<true>, k::grouped_gemm<false>})
        CHECK_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, k::kSmemBytes));
      return true;
    }();
    (void)attr_set;
    const DLDevice dev = device.unwrap();
    const auto ctas = static_cast<unsigned>(runtime::get_sm_count(dev.device_id));
    LaunchKernel(dim3(ctas), k::kThreads, dev, k::kSmemBytes)(kernel, p);
  }
};

}  // namespace
}  // namespace sglang
