// Prefill-size NVFP4 W4A16 routed experts for Muse Spark: grouped GEMMs over
// routes sorted by expert, reading Marlin's repacked MoE weights in place.
//
// The scheme of decode_moe.cuh's fat_gemm_kernel at prefill sizes: swap AB on
// wgmma, each Marlin word decoded into the register A operand of its warp, the
// routes' activations the shared B operand. A CTA runs two warpgroups on one
// tile of up to 256 routes of one expert; each decodes one 64-column weight
// tile per stage, so the weights never round-trip through memory as BF16.
// CTA pairs (clusters of two) on the same tile multicast its activation rows,
// halving their L2 reads; gemm1's caller packs the routes' rows densely first.
//
// Every weight is decoded to 2^-19 times the bf16 value nvfp4_marlin_dequant
// writes (Marlin's bits times 2^119), exactly: see kScaleBiasBf16x2. The
// accumulators are scaled back by 2^19, so the products are those of the
// dequant + torch._grouped_mm path and only the fp32 summation order differs.
// The epilogues round like that path: gemm1 applies the global scale and SiLU
// as scale_rows_silu_and_mul does; gemm2 stores bf16(acc).

#pragma once

#include <sgl_kernel/mbarrier.cuh>

#include <cudaTypedefs.h>

#include "decode_moe.cuh"

namespace sglang {

namespace muse_spark {

namespace prefill_moe {

using decode_moe::cp_async_16;
using decode_moe::dequant_word;
using decode_moe::kRedStride;
using decode_moe::kTileK;
using decode_moe::kTileN;
using decode_moe::kTileVecs;
using decode_moe::scale_pair_to_bf16;
using decode_moe::smem_addr;
using decode_moe::swizzle128_desc;
using decode_moe::wgmma_commit;
using decode_moe::wgmma_fence;
using decode_moe::wgmma_rs;
using decode_moe::wgmma_wait;

// One producer warpgroup, two consumer warpgroups of one 64-column weight tile each.
inline constexpr int kProducerThreads = 128;
inline constexpr int kConsumerThreads = 256;
inline constexpr int kThreads = kProducerThreads + kConsumerThreads;
// Register split: 128 x 56 + 256 x 224 fills the SM's 64K.
inline constexpr int kProducerRegs = 56;
inline constexpr int kConsumerRegs = 224;
inline constexpr int kMaxRows = 256;  // routes per tile: the largest wgmma N
inline constexpr int kBoxRows = 64;   // activation rows per TMA box
inline constexpr int kCluster = 2;    // CTAs sharing a tile's activation loads
inline constexpr int kStageK = 64;    // k per pipeline stage: one 128-byte bf16 row
inline constexpr int kStages = 5;
inline constexpr int kStageTiles = kStageK / kTileK;
inline constexpr int kRowBytes = kMaxRows * kStageK * 2;
inline constexpr int kWTileBytes = kStageTiles * (kTileVecs * 16 + kTileN);  // codes + scales
// Ring stage: the routes' [256][128 B] activations, then each warpgroup's
// codes and scales, rounded up to the swizzle's 1 KB atom.
inline constexpr int kStageBytes = (kRowBytes + 2 * kWTileBytes + 1023) / 1024 * 1024;
// nvfp4_marlin_dequant multiplies code * scale by 2^119. Here the scales take
// 2^100 (bf16x2) once per word instead, and the accumulators 2^19. Over every
// code and scale this decodes to exactly 2^-19 times dequant's weight, zeros
// included (Marlin's flush of subnormal E4M3 scales): a larger factor would
// leave some of those flushed products nonzero.
inline constexpr uint32_t kScaleBiasBf16x2 = 0x71807180u;
inline constexpr float kAccScale = 524288.0f;  // 2^19

struct Params {
  CUtensorMap act;                          // [num_rows, K] bf16: kStageK x kBoxRows boxes, 128-byte swizzle
  const uint4* __restrict__ weight;         // Marlin tiles [E, K / 16, NW * 2] int32
  const uint8_t* __restrict__ scale;        // Marlin-processed E4M3 [E, K / 16, NW]
  const bf16_t* __restrict__ global_scale;  // [E] (gemm1 only)
  const int32_t* __restrict__ tiles;        // [num_tiles, 2]: first row, expert << 16 | rows (<= 256)
  bf16_t* __restrict__ out;                 // [num_rows, n_out]
};

/// \brief acc (64 weight columns x kN routes) += a * the kN routes of `desc`,
/// as m64n128k16 pieces and one m64n64k16 for an odd 64.
template <int kN>
SGL_DEVICE void wgmma_routes(float (&acc)[kN / 2], const uint32_t (&a)[4], uint64_t desc) {
#pragma unroll
  for (int i = 0; i < kN / 128; ++i)
    wgmma_rs<128>(*reinterpret_cast<float (*)[64]>(acc + 64 * i), a, desc + i * 128 * 128 / 16);
  if constexpr (kN % 128 != 0)
    wgmma_rs<64>(*reinterpret_cast<float (*)[32]>(acc + kN / 2 - 32), a, desc + (kN - 64) * 128 / 16);
}

/// \brief Hand registers from the producer warpgroup to the consumers (PTX setmaxnreg).
template <int kRegs>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kRegs));
}

template <int kRegs>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kRegs));
}

/// \brief Arrive on `bar` once this thread's earlier cp.async copies land.
SGL_DEVICE void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(bar)) : "memory");
}

/// \brief Sync the two consumer warpgroups (named barrier 1).
SGL_DEVICE void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(2 * 128) : "memory");
}

SGL_DEVICE uint32_t cluster_rank() {
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

/// \brief Shared-window address `addr` in cluster CTA `rank`'s shared memory.
SGL_DEVICE uint32_t cluster_addr(uint32_t addr, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
  return out;
}

SGL_DEVICE void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

/// \brief Arrive on an mbarrier of any CTA of the cluster. Only smem reads precede
/// it, so it needs no cluster-scope release (which costs ~15% of the GEMM).
SGL_DEVICE void cluster_arrive(uint32_t cluster_bar) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(cluster_bar) : "memory");
}

/// \brief TMA box at (x, y) of `map` into shared offset `dst` of every CTA in
/// `mask`, each completing its own mbarrier at offset `bar`.
SGL_DEVICE void tma_load_multicast(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar, uint16_t mask) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(bar),
      "h"(mask)
      : "memory");
}

/**
 * \brief One CTA computes 128 output columns of one tile (grid row y) of up
 * to 256 consecutive GEMM rows, all routed to one expert. The CTA pair x, x ^ 1
 * shares the tile's rows.
 *
 * Warpgroup 0 only loads: each CTA's thread 0 multicasts every other 64-row
 * box of each stage's activations to the pair (128-byte-swizzled K-major rows);
 * all threads cp.async the CTA's own Marlin tiles; the stage's `full` mbarrier
 * counts both. A stage is refilled once both CTAs' consumers have released
 * it, so each consumer warp arrives on `empty` in both. Consumer warpgroup c owns 64 weight
 * columns (gemm1, kGated: the gate tile x for c = 0 and the up tile x +
 * n_out / 64 for c = 1; gemm2: tile 2x + c). Per stage it decodes its codes
 * while its previous stage's wgmmas run, issues the stage's wgmmas, and frees
 * the previous stage on its `empty` mbarrier once those wgmmas finish.
 * kDecodeOrder: the weights' words are in decode order (decode_moe.cuh e2m1x8_to_bf16).
 */
template <int kK, int kNW, bool kGated, bool kDecodeOrder>
__global__ __launch_bounds__(kThreads, 1) __cluster_dims__(kCluster, 1, 1) void grouped_gemm_kernel(
    const Params __grid_constant__ p) {
#if defined(__CUDA_ARCH__) && !(__CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL))
  __trap();  // wgmma needs sm_90a; the host only launches this kernel on SM90.
#else
  using namespace device;
  constexpr int kNOut = kGated ? kNW / 2 : kNW;
  constexpr int kKTiles = kK / kTileK;
  constexpr int kChunks = kK / kStageK;
  constexpr int kWStride = kNW / kTileN * kTileVecs;  // uint4 per k tile
  static_assert(kK % kStageK == 0 && kChunks % 2 == 0 && kNOut % (2 * kTileN) == 0);
  static_assert(2 * kMaxRows * kRedStride * 4 <= kStages * kStageBytes);
  extern __shared__ uint8_t s_raw[];
  // full[s]: stage s landed (one arrival per producer thread, one more with the
  // activation bytes); empty[s]: the pair's consumers' wgmmas are done with it
  // (one arrival per consumer warp of either CTA).
  __shared__ uint64_t full[kStages], empty[kStages];
  uint8_t* smem = s_raw + (1024 - smem_addr(s_raw) % 1024) % 1024;

  const int tid = threadIdx.x;
  const int lane = tid % kWarpThreads;
  const uint32_t rank = cluster_rank();
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      ptx::mbar_init(&full[s], kProducerThreads + 1);
      ptx::mbar_init(&empty[s], kCluster * kConsumerThreads / kWarpThreads);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // The pair's barriers are initialized before either multicasts into the other.
  cluster_sync();
  const int row0 = p.tiles[2 * blockIdx.y];
  const int expert = p.tiles[2 * blockIdx.y + 1] >> 16;
  const int count = p.tiles[2 * blockIdx.y + 1] & 0xFFFF;
  const uint32_t ring = smem_addr(smem);
  // 64-column weight tile of consumer c.
  auto n_tile = [&](int c) -> int {
    const int x = blockIdx.x;
    return kGated ? x + c * (kNOut / kTileN) : 2 * x + c;
  };

  auto produce = [&]<int kN>() {
    setmaxnreg_dec<kProducerRegs>();
    // Thread `tid` copies the 16 code bytes of lane tid % 32 of k tile tid / 32
    // of both consumers' n-tiles, and for tid < 32 16 scale bytes of one.
    const int64_t expert_tiles = static_cast<int64_t>(expert) * kKTiles;
    const uint4* w_src[2];
#pragma unroll
    for (int c = 0; c < 2; ++c)
      w_src[c] = p.weight + (expert_tiles + tid / 32) * kWStride + n_tile(c) * kTileVecs + lane;
    const int s_c = tid / 16 % 2;
    const uint8_t* s_src = p.scale + (expert_tiles + tid / 4 % kStageTiles) * kNW + n_tile(s_c) * kTileN + tid % 4 * 16;
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      const int s = chunk % kStages;
      if (chunk >= kStages) ptx::mbar_wait_parity(&empty[s], (chunk / kStages - 1) & 1);
      const uint32_t st = ring + s * kStageBytes;
      // Box rows past `count` belong to other tiles or lie out of bounds (zero
      // filled); their columns are never stored.
      if (tid == 0) {
        ptx::mbar_arrive_expect_tx(&full[s], kN * kStageK * 2);
        for (int b = rank; b < kN / kBoxRows; b += kCluster)
          tma_load_multicast(
              st + b * kBoxRows * 128,
              &p.act,
              chunk * kStageK,
              row0 + b * kBoxRows,
              smem_addr(&full[s]),
              (1 << kCluster) - 1);
      }
#pragma unroll
      for (int c = 0; c < 2; ++c)
        cp_async_16(st + kRowBytes + c * kWTileBytes + tid * 16, w_src[c] + chunk * kStageTiles * kWStride);
      if (tid < 2 * 4 * kStageTiles)
        cp_async_16(
            st + kRowBytes + s_c * kWTileBytes + kStageTiles * kTileVecs * 16 + tid % 16 * 16,
            s_src + static_cast<int64_t>(chunk * kStageTiles) * kNW);
      cp_async_arrive(&full[s]);
    }
  };

  auto consume = [&]<int kN>() {
    setmaxnreg_inc<kConsumerRegs>();
    const int ctid = tid - kProducerThreads;
    const int c = ctid / 128;
    const int warp = ctid / kWarpThreads % 4;
    const int g = lane / 4;
    const int t = lane % 4;
    float acc[kN / 2];
#pragma unroll
    for (int i = 0; i < kN / 2; ++i)
      acc[i] = 0.0f;
    // One wgmma group per stage, decoded while the previous stage's group runs
    // (its fragments in the other register set).
    uint32_t a0[kStageTiles][4], a1[kStageTiles][4];
    auto stage = [&](int chunk, uint32_t (&ac)[kStageTiles][4]) {
      const int s = chunk % kStages;
      ptx::mbar_wait_parity(&full[s], (chunk / kStages) & 1);
      const uint8_t* st = smem + s * kStageBytes;
      const uint8_t* wst = st + kRowBytes + c * kWTileBytes;
#pragma unroll
      for (int j = 0; j < kStageTiles; ++j) {
        const uint32_t word = *reinterpret_cast<const uint32_t*>(wst + j * kTileVecs * 16 + lane * 16 + warp * 4);
        // Word w's scales are pair w % 2 of scale word w / 2 (scale_to_bf16).
        const uint32_t sq =
            *reinterpret_cast<const uint32_t*>(wst + kStageTiles * kTileVecs * 16 + j * kTileN + 8 * g + warp / 2 * 4);
        const uint32_t sf = scale_pair_to_bf16<kDecodeOrder>(sq, warp % 2);
        dequant_word<kDecodeOrder>(word, decode_moe::scale_bf16x2<false>(sf, kScaleBiasBf16x2), ac[j]);
      }
      const uint64_t desc = swizzle128_desc(smem_addr(st));
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < kStageTiles; ++j)
        wgmma_routes<kN>(acc, ac[j], desc + 2 * j);
      wgmma_commit();
      wgmma_wait<1>();
      if (chunk > 0 && lane < kCluster) cluster_arrive(cluster_addr(smem_addr(&empty[(chunk - 1) % kStages]), lane));
    };
    for (int chunk = 0; chunk < kChunks; chunk += 2) {
      stage(chunk, a0);
      stage(chunk + 1, a1);
    }
    wgmma_wait<0>();
    // Both CTAs' consumers are done with their rings: every load has landed and
    // no multicast or arrival targets this CTA any more.
    cluster_sync();

    // acc[4 j + {0, 1, 2, 3}]: column 16 warp + g (+ 8 for 2, 3) of the
    // consumer's tile, routes 8 j + 2 t (+ 1 for 1, 3).
    float* red = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int j = 0; j < kN / 8; ++j) {
      float* r = red + (c * kMaxRows + 8 * j + 2 * t) * kRedStride + 16 * warp + g;
      r[0] = acc[4 * j] * kAccScale;
      r[kRedStride] = acc[4 * j + 1] * kAccScale;
      r[8] = acc[4 * j + 2] * kAccScale;
      r[kRedStride + 8] = acc[4 * j + 3] * kAccScale;
    }
    consumer_sync();
    // Thread `ctid` stores 4 columns at a time: 16 per 64-column row.
    if constexpr (kGated) {
      const bf16x2_t gs = __bfloat162bfloat162(p.global_scale[expert]);
      for (int i = ctid; i < count * 16; i += kConsumerThreads) {
        const int r = i / 16;
        const int col = i % 16 * 4;
        const float4 gate4 = *reinterpret_cast<const float4*>(red + r * kRedStride + col);
        const float4 up4 = *reinterpret_cast<const float4*>(red + (kMaxRows + r) * kRedStride + col);
        const float2 gate_in[2] = {make_float2(gate4.x, gate4.y), make_float2(gate4.z, gate4.w)};
        const float2 up_in[2] = {make_float2(up4.x, up4.y), make_float2(up4.z, up4.w)};
        bf16x2_t res[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 gate = __bfloat1622float2(__hmul2(__float22bfloat162_rn(gate_in[h]), gs));
          const float2 up = __bfloat1622float2(__hmul2(__float22bfloat162_rn(up_in[h]), gs));
          // scale_rows_silu_and_mul's math, with the activation kernels' flags.
          res[h] =
              __floats2bfloat162_rn(gate.x / (1.0f + expf(-gate.x)) * up.x, gate.y / (1.0f + expf(-gate.y)) * up.y);
        }
        bf16_t* dst = p.out + static_cast<int64_t>(row0 + r) * kNOut + blockIdx.x * kTileN + col;
        *reinterpret_cast<uint2*>(dst) = reinterpret_cast<const uint2&>(res);
      }
    } else {
      for (int i = ctid; i < 2 * count * 16; i += kConsumerThreads) {
        const int part = i / (count * 16);
        const int r = i % (count * 16) / 16;
        const int col = i % 16 * 4;
        const float4 v = *reinterpret_cast<const float4*>(red + (part * kMaxRows + r) * kRedStride + col);
        const bf16x2_t res[2] = {
            __float22bfloat162_rn(make_float2(v.x, v.y)), __float22bfloat162_rn(make_float2(v.z, v.w))};
        bf16_t* dst = p.out + static_cast<int64_t>(row0 + r) * kNOut + n_tile(part) * kTileN + col;
        *reinterpret_cast<uint2*>(dst) = reinterpret_cast<const uint2&>(res);
      }
    }
  };

  auto run = [&]<int kN>() {
    if (tid < kProducerThreads) {
      produce.template operator()<kN>();
      cluster_sync();
    } else {
      consume.template operator()<kN>();
    }
  };
  if (count > 192) {
    run.template operator()<256>();
  } else if (count > 128) {
    run.template operator()<192>();
  } else if (count > 64) {
    run.template operator()<128>();
  } else {
    run.template operator()<64>();
  }
#endif
}

/// \brief Number the rows of the segments in `segs` 0.. and record, for each row,
/// its route slot, its weight source and its activation row; slot_rows[slot] = row.
/// segs is [num_segs][3]: source, first sorted position, first row (ascending).
__global__ void rows_kernel(
    const int64_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ segs,
    int num_segs,
    int num_rows,
    int topk,
    int64_t* __restrict__ row_slots,
    int32_t* __restrict__ row_sources,
    int32_t* __restrict__ act_index,
    int32_t* __restrict__ slot_rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= num_rows) return;
  int lo = 0, hi = num_segs - 1;  // last segment starting at or before row
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (segs[3 * mid + 2] <= row) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int64_t slot = sorted_slots[segs[3 * lo + 1] + (row - segs[3 * lo + 2])];
  row_slots[row] = slot;
  row_sources[row] = segs[3 * lo];
  act_index[row] = static_cast<int32_t>(slot / topk);
  slot_rows[slot] = row;
}

/// \brief `act` ([rows, kK] bf16, row-major) as kStageK x kBoxRows TMA boxes in
/// the 128-byte-swizzled K-major layout the wgmma descriptors read.
inline CUtensorMap act_tensor_map(const void* act, int64_t rows, int64_t k) {
  static const auto encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(status == cudaDriverEntryPointSuccess && fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap map;
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(k) * 2};
  const cuuint32_t box[2] = {kStageK, kBoxRows};
  const cuuint32_t elem_strides[2] = {1, 1};
  const CUresult res = encode(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(act),
      dims,
      strides,
      box,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  return map;
}

}  // namespace prefill_moe

}  // namespace muse_spark

/**
 * \brief Grouped GEMM launcher; see `prefill_moe::grouped_gemm_kernel`.
 * gemm1 (kGated): out = SiLU(gate * gs) * (up * gs) per row's expert;
 * gemm2: out = bf16(act @ W^T).
 */
template <int kK, int kNW, bool kGated, bool kDecodeOrder>
void muse_spark_prefill_moe_gemm(
    tvm::ffi::TensorView act,           // [num_rows, kK] bf16, row-major
    tvm::ffi::TensorView weight,        // [E, kK / 16, kNW * 2] int32
    tvm::ffi::TensorView scale,         // [E, kK / 16, kNW] fp8 (Marlin-processed)
    tvm::ffi::TensorView global_scale,  // [E] bf16
    tvm::ffi::TensorView tiles,         // [num_tiles, 2] int32
    tvm::ffi::TensorView out) {         // [num_rows, n_out] bf16
  using namespace host;
  using namespace muse_spark::prefill_moe;
  constexpr int kNOut = kGated ? kNW / 2 : kNW;
  constexpr int kGridX = kNOut / (kGated ? kTileN : 2 * kTileN);
  static_assert(kGridX % kCluster == 0);
  SymbolicSize Rows{"num_rows"}, E{"num_experts"}, Tiles{"num_tiles"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({Rows, kK}).with_strides({kK, 1}).with_dtype<bf16_t>().with_device(device_).verify(act);
  TensorMatcher({E, kK / kTileK, 2 * kNW}).with_dtype<int32_t>().with_device(device_).verify(weight);
  TensorMatcher({E, kK / kTileK, kNW}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(scale);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(global_scale);
  TensorMatcher({Tiles, 2}).with_dtype<int32_t>().with_device(device_).verify(tiles);
  TensorMatcher({Rows, kNOut}).with_dtype<bf16_t>().with_device(device_).verify(out);
  if (Tiles.unwrap() == 0) return;

  const Params params{
      .act = act_tensor_map(act.data_ptr(), Rows.unwrap(), kK),
      .weight = static_cast<const uint4*>(weight.data_ptr()),
      .scale = static_cast<const uint8_t*>(scale.data_ptr()),
      .global_scale = static_cast<const bf16_t*>(global_scale.data_ptr()),
      .tiles = static_cast<const int32_t*>(tiles.data_ptr()),
      .out = static_cast<bf16_t*>(out.data_ptr()),
  };
  constexpr auto kernel = grouped_gemm_kernel<kK, kNW, kGated, kDecodeOrder>;
  // +1 KB to align the ring to the swizzle atom.
  constexpr int kSmem = kStages * kStageBytes + 1024;
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  const dim3 grid(kGridX, static_cast<unsigned>(Tiles.unwrap()));
  LaunchKernel(grid, kThreads, device_.unwrap(), kSmem)(kernel, params);
}

// Rows of a prefill MoE plan; see rows_kernel.
inline void muse_spark_prefill_moe_rows(
    tvm::ffi::TensorView sorted_slots,  // [num_slots] int64 route slots sorted by expert
    tvm::ffi::TensorView segs,          // [num_segs, 3] int32
    int64_t topk,
    tvm::ffi::TensorView row_slots,     // [num_rows] int64
    tvm::ffi::TensorView row_sources,   // [num_rows] int32
    tvm::ffi::TensorView act_index,     // [num_rows] int32
    tvm::ffi::TensorView slot_rows) {   // [num_slots] int32, -1 for rows not planned
  using namespace host;
  SymbolicSize Slots{"num_slots"}, Segs{"num_segs"}, Rows{"num_rows"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({Slots}).with_dtype<int64_t>().with_device(device_).verify(sorted_slots);
  TensorMatcher({Segs, 3}).with_dtype<int32_t>().with_device(device_).verify(segs);
  TensorMatcher({Rows}).with_dtype<int64_t>().with_device(device_).verify(row_slots);
  TensorMatcher({Rows}).with_dtype<int32_t>().with_device(device_).verify(row_sources);
  TensorMatcher({Rows}).with_dtype<int32_t>().with_device(device_).verify(act_index);
  TensorMatcher({Slots}).with_dtype<int32_t>().with_device(device_).verify(slot_rows);
  const auto num_rows = static_cast<int>(Rows.unwrap());
  if (num_rows == 0) return;
  constexpr int kBlock = 256;
  LaunchKernel((num_rows + kBlock - 1) / kBlock, kBlock, device_.unwrap())(
      muse_spark::prefill_moe::rows_kernel,
      static_cast<const int64_t*>(sorted_slots.data_ptr()),
      static_cast<const int32_t*>(segs.data_ptr()),
      static_cast<int>(Segs.unwrap()),
      num_rows,
      static_cast<int>(topk),
      static_cast<int64_t*>(row_slots.data_ptr()),
      static_cast<int32_t*>(row_sources.data_ptr()),
      static_cast<int32_t*>(act_index.data_ptr()),
      static_cast<int32_t*>(slot_rows.data_ptr()));
}

}  // namespace sglang
