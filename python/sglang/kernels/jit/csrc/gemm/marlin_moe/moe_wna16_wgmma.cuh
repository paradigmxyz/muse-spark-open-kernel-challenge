#pragma once

#ifndef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/arch/mma_sm90.hpp>
#include <cutlass/arch/barrier.h>
#include <sgl_kernel/scalar_type.hpp>
#include <tvm/ffi/container/tensor.h>

#include "../marlin/dequant.h"
#include "../marlin/marlin.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace sglang {

namespace device::moe_wgmma {

namespace cg = cooperative_groups;
namespace gmma = cute::SM90::GMMA;

inline constexpr uint32_t kWarpSize = 32;
inline constexpr uint32_t kThreads = 128;
inline constexpr uint32_t kNTileFeatures = 64;
inline constexpr uint32_t kStripFeatures = 16;
inline constexpr uint32_t kTileStrips = kNTileFeatures / kStripFeatures;
inline constexpr uint32_t kTileFeatures = kThreads / kWarpSize * kNTileFeatures;
inline constexpr uint32_t kStepK = 16;
inline constexpr uint32_t kStageK = 64;
inline constexpr uint32_t kStageSteps = kStageK / kStepK;
inline constexpr uint32_t kNTileStepBytes = 512;
inline constexpr uint32_t kStepWeightBytes = kTileFeatures / kNTileFeatures * kNTileStepBytes;
inline constexpr uint32_t kStageWeightBytes = kStageSteps * kStepWeightBytes;
inline constexpr uint32_t kStepScaleBytes = kTileFeatures;
inline constexpr uint32_t kChunkBytes = 16;
inline constexpr uint32_t kChunkElems = kChunkBytes / sizeof(bf16_t);
inline constexpr uint32_t kRowBytes = kStageK * sizeof(bf16_t);
inline constexpr uint32_t kRowChunks = kRowBytes / kChunkBytes;
inline constexpr uint32_t kSwizzleRows = 8;
inline constexpr uint32_t kSwizzleAtomBytes = kSwizzleRows * kRowBytes;
inline constexpr uint32_t kFragCols = 8;
inline constexpr uint32_t kSmemOptIn = 227 * 1024;
template <uint32_t kN, uint32_t kWG>
inline constexpr uint32_t kRowPtrs = (kN * kRowChunks + kThreads * kWG - 1) / (kThreads * kWG);

static_assert(kThreads * kChunkBytes == kStepWeightBytes, "a warpgroup copies one k16 step's weights, a chunk each");
static_assert(kSwizzleAtomBytes == 1024, "the 128-byte swizzle's atom");

template <uint32_t kN>
inline constexpr bool kWide = kN == 256;
template <uint32_t kN>
inline constexpr uint32_t kCtaFeatures = kWide<kN> ? 2 * kNTileFeatures : kTileFeatures;
template <uint32_t kN>
inline constexpr uint32_t kCtaStepWeightBytes = kCtaFeatures<kN> / kNTileFeatures * kNTileStepBytes;
template <uint32_t kN, uint32_t kWG>
inline constexpr uint32_t kStrips = kWide<kN> ? 1 : kTileStrips / kWG;

template <uint32_t kN>
struct Stage {
  static_assert(kN % 8 == 0 && kN >= 8 && (kN <= 64 || kN == 128 || kN == 256), "block 8..64 in steps of 8, 128, 256");
  static constexpr uint32_t kTokenBytes = kN * kRowBytes;
  static constexpr uint32_t kWeightOffset = kTokenBytes;
  static constexpr uint32_t kScaleOffset = kWeightOffset + kStageSteps * kCtaStepWeightBytes<kN>;
  static constexpr uint32_t kScaleBytes = kStageSteps * kCtaFeatures<kN>;
  static constexpr uint32_t kBytes = (kScaleOffset + kScaleBytes + kSwizzleAtomBytes - 1) & ~(kSwizzleAtomBytes - 1);
};

inline constexpr uint32_t kNarrowBlock = 32;
template <uint32_t kN, uint32_t kWG>
inline constexpr bool kDecodedScales = kWG == 2 || kN <= kNarrowBlock;
inline constexpr uint32_t kDecodedScaleBufBytes = 2048;
template <uint32_t kN, uint32_t kWG>
inline constexpr uint32_t kScaleBufBytes = kDecodedScales<kN, kWG> ? kDecodedScaleBufBytes : 0;

SGL_DEVICE_HOST constexpr uint32_t smem_bytes(uint32_t stage_bytes, uint32_t num_stages, uint32_t scale_buf_bytes) {
  return stage_bytes * num_stages + kSwizzleAtomBytes + scale_buf_bytes;
}

template <uint32_t kN>
inline constexpr uint32_t kWarpgroups = kN > 64 ? 2 : 1;
inline constexpr uint32_t kNarrowStages = 4;
template <uint32_t kWG>
inline constexpr uint32_t kRingBudget = (kWG == 1 ? 110 : 224) * 1024;
template <uint32_t kN>
inline constexpr uint32_t kGateBytes = kN * kCtaFeatures<kN> * sizeof(bf16_t);
template <uint32_t kN, bool kFusedSilu>
inline constexpr uint32_t kNumStages =
    kFusedSilu           ? std::max(2u, (kRingBudget<2> - kSwizzleAtomBytes - kGateBytes<kN>) / Stage<kN>::kBytes)
    : kN <= kNarrowBlock ? kNarrowStages
                         : (kRingBudget<kWarpgroups<kN>> - kSwizzleAtomBytes) / Stage<kN>::kBytes;

template <uint32_t kN>
using RsAtom = decltype(gmma::rs_op_selector<
                        cute::bfloat16_t,
                        cute::bfloat16_t,
                        float,
                        cute::Shape<cute::_64, cute::Int<kN>, cute::_16>>());

template <uint32_t kN, size_t... kI>
SGL_DEVICE void wgmma_rs_unpack(
    float (&d)[kN / 2], const uint32_t (&a)[4], uint64_t desc, gmma::ScaleOut scale_d, std::index_sequence<kI...>) {
  RsAtom<kN>::fma(a[0], a[1], a[2], a[3], desc, d[kI]..., scale_d);
}

template <uint32_t kN>
SGL_DEVICE void wgmma_rs(float (&d)[kN / 2], const uint32_t (&a)[4], uint64_t desc, bool accumulate) {
  wgmma_rs_unpack<kN>(d, a, desc, static_cast<gmma::ScaleOut>(accumulate), std::make_index_sequence<kN / 2>{});
}

template <typename T, uint32_t kRows, uint32_t kCols>
SGL_DEVICE void fence_operands(T (&regs)[kRows][kCols]) {
#pragma unroll
  for (uint32_t i = 0; i < kRows; ++i)
#pragma unroll
    for (uint32_t j = 0; j < kCols; ++j)
      cute::warpgroup_fence_operand(regs[i][j]);
}

inline constexpr uint32_t kDescAddrMask = (1u << 18) - 1;
inline constexpr uint32_t kDescUnitShift = 4;

SGL_DEVICE uint64_t make_desc_sw128(uint32_t smem_addr) {
  cute::GmmaDescriptor desc;
  desc.bitfield.start_address_ = static_cast<uint16_t>((smem_addr & kDescAddrMask) >> kDescUnitShift);
  desc.bitfield.leading_byte_offset_ = 1;
  desc.bitfield.stride_byte_offset_ = kSwizzleAtomBytes >> kDescUnitShift;
  desc.bitfield.layout_type_ = static_cast<uint8_t>(gmma::LayoutType::B128);
  return desc.desc_;
}
inline constexpr uint32_t kDescStepK = kStepK * sizeof(bf16_t) >> kDescUnitShift;

struct Params {
  const bf16_t* __restrict__ a;
  bf16_t* __restrict__ c;
  const uint8_t* __restrict__ weight;
  const uint8_t* __restrict__ scales;
  const bf16_t* __restrict__ global_scale;
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ num_post_pad;
  uint32_t size_k;
  uint32_t size_n;
  uint32_t top_k;
  uint32_t num_slots;
  uint32_t num_blocks;
};

SGL_DEVICE const uint8_t* expert_weights(const Params& p, int32_t expert) {
  return p.weight + static_cast<size_t>(expert) * p.size_n * p.size_k / 2;
}

SGL_DEVICE const uint8_t* expert_scales(const Params& p, int32_t expert) {
  return p.scales + static_cast<size_t>(expert) * (p.size_k / kStepK) * p.size_n;
}

SGL_DEVICE nv_bfloat162 as_bf162(uint32_t bits) {
  return reinterpret_cast<const nv_bfloat162&>(bits);
}
SGL_DEVICE uint32_t as_u32(nv_bfloat162 pair) {
  return reinterpret_cast<const uint32_t&>(pair);
}

inline constexpr uint32_t kE2m1Bits = 0x81C081C0;
inline constexpr uint32_t kRotA1 = 10, kRotA2 = 13;
inline constexpr uint32_t kA3Bits = 0x001B001B;
inline constexpr uint32_t kA3Spread = 0x1084;

SGL_DEVICE void dequant_word(int32_t word, nv_bfloat162 s, uint32_t (&a)[4]) {
  const uint32_t q = word;
  const nv_bfloat162 s0 = __bfloat162bfloat162(s.x);
  const nv_bfloat162 s1 = __bfloat162bfloat162(s.y);
  a[0] = as_u32(__hmul2(as_bf162(q & kE2m1Bits), s0));
  a[1] = as_u32(__hmul2(as_bf162(__funnelshift_l(q, q, kRotA1) & kE2m1Bits), s1));
  a[2] = as_u32(__hmul2(as_bf162(__funnelshift_l(q, q, kRotA2) & kE2m1Bits), s0));
  a[3] = as_u32(__hmul2(as_bf162((q & kA3Bits) * kA3Spread & kE2m1Bits), s1));
}

template <typename Q, typename Sc, uint32_t kS>
SGL_DEVICE void dequant_k16(const Q& q, const Sc& sc, uint32_t (&a)[kS][4]) {
  static_assert(sizeof(Q) == kS * sizeof(int32_t), "a word a strip");
  const auto* words = reinterpret_cast<const int32_t*>(&q);
  nv_bfloat162 s[kS];
  if constexpr (sizeof(Sc) == sizeof(s)) {
    __builtin_memcpy(s, &sc, sizeof(s));
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kS / 2; ++j)
      device::marlin::dequant_fp8_scales<nv_bfloat162, host::kFE4M3fn.id()>(
          reinterpret_cast<const int32_t*>(&sc)[j], s + 2 * j);
  }
#pragma unroll
  for (uint32_t j = 0; j < kS; ++j)
    dequant_word(words[j], s[j], a[j]);
}

template <uint32_t kN, uint32_t kNw, uint32_t kWG>
struct StageCopies {
  static constexpr uint32_t kCta = kThreads * kWG;
  static constexpr uint32_t kChunks = kNw * kRowChunks;
  static_assert(kThreads / kWarpSize == kStageSteps, "a warp of the first warpgroup copies a k16 row of weights");
  static constexpr uint32_t kCopyWGs = kWide<kN> ? kWG : 1;
  static constexpr uint32_t kCopyStride = kCopyWGs * kWarpSize * kChunkBytes;
  static constexpr uint32_t kWeightCopies = kCtaStepWeightBytes<kN> / kCopyStride;
  static constexpr uint32_t kScaleChunks = Stage<kN>::kScaleBytes / kChunkBytes;
  static constexpr uint32_t kRowCopies = (kChunks + kCta - 1) / kCta;

  const bf16_t* rows[kRowCopies];
  const uint8_t* weights;
  const uint8_t* scales;
  uint32_t weight_stage_bytes, scale_stage_bytes;

  SGL_DEVICE StageCopies(
      const bf16_t* const (&rows)[kRowPtrs<kN, kWG>],
      const uint8_t* weight_tile,
      const uint8_t* scale_tile,
      const Params& p,
      uint32_t first) {
#pragma unroll
    for (uint32_t i = 0; i < kRowCopies; ++i)
      this->rows[i] = rows[i] + first * kStageK;
    const uint32_t tid = threadIdx.x, warp = tid / kWarpSize % kStageSteps, lane = tid % kWarpSize;
    constexpr uint32_t kStepScaleChunks = kCtaFeatures<kN> / kChunkBytes;
    const uint32_t k_tile_bytes = p.size_n * (kNTileStepBytes / kNTileFeatures);
    weight_stage_bytes = kStageSteps * k_tile_bytes;
    scale_stage_bytes = kStageSteps * p.size_n;
    weights = weight_tile + static_cast<size_t>(first) * weight_stage_bytes + warp * k_tile_bytes + lane * kChunkBytes +
              tid / kThreads % kCopyWGs * kNTileStepBytes;
    scales = scale_tile + static_cast<size_t>(first) * scale_stage_bytes +
             (tid / kStepScaleChunks % kStageSteps) * p.size_n + tid % kStepScaleChunks * kChunkBytes;
    if constexpr (kWide<kN>) {
      weights -= weight_stage_bytes;
      scales -= scale_stage_bytes;
    }
  }

  template <uint32_t kAhead = 0>
  SGL_DEVICE void load(uint8_t* dst, bool live) {
    if constexpr (kWide<kN>) {
      weights += weight_stage_bytes;
      scales += scale_stage_bytes;
    }
    const uint32_t tid = threadIdx.x, r = tid / kRowChunks, col = tid % kRowChunks, lane = tid % kWarpSize;
#pragma unroll
    for (uint32_t i = 0; i < kRowCopies; ++i) {
      device::marlin::cp_async4_pred(
          dst + r * kRowBytes + ((col ^ (r % kSwizzleRows)) * kChunkBytes) + i * (kCta / kRowChunks) * kRowBytes,
          rows[i] + kAhead * kStageK,
          live && (kChunks % kCta == 0 || tid + i * kCta < kChunks));
      if constexpr (!kWide<kN>) rows[i] += kStageK;
    }
    uint8_t* const weight_dst = dst + Stage<kN>::kWeightOffset +
                                tid / kWarpSize % kStageSteps * kCtaStepWeightBytes<kN> +
                                tid / kThreads % kCopyWGs * kNTileStepBytes + lane * kChunkBytes;
#pragma unroll
    for (uint32_t j = 0; j < kWeightCopies; ++j)
      device::marlin::cp_async4_pred(
          weight_dst + j * kCopyStride, weights + j * kCopyStride, live && (kCopyWGs == kWG || tid < kThreads));
    device::marlin::cp_async4_pred(
        dst + Stage<kN>::kScaleOffset + tid % kScaleChunks * kChunkBytes, scales, live && tid < kScaleChunks);
    if constexpr (!kWide<kN>) {
      weights += weight_stage_bytes;
      scales += scale_stage_bytes;
    }
  }

  SGL_DEVICE void advance_rows(uint32_t stages) {
#pragma unroll
    for (uint32_t i = 0; i < kRowCopies; ++i)
      rows[i] += stages * kStageK;
  }

  SGL_DEVICE void retarget(ptrdiff_t row_delta, ptrdiff_t weight_delta, ptrdiff_t scale_delta) {
#pragma unroll
    for (uint32_t i = 0; i < kRowCopies; ++i)
      rows[i] += row_delta;
    weights += weight_delta;
    scales += scale_delta;
  }
};

template <uint32_t kN, uint32_t kWG = 1>
SGL_DEVICE void point_rows(const Params& p, const int32_t* block_ids, const bf16_t* (&rows)[kRowPtrs<kN, kWG>]) {
  const uint32_t tid = threadIdx.x;
  static_assert(kThreads % kRowChunks == 0, "a thread's chunks share a column");
#pragma unroll
  for (uint32_t i = 0; i < kRowPtrs<kN, kWG>; ++i) {
    const uint32_t id = static_cast<uint32_t>(block_ids[(tid + i * kThreads * kWG) / kRowChunks % kN]);
    const size_t row = id < p.num_slots ? id / p.top_k : 0;
    rows[i] = p.a + row * p.size_k + tid % kRowChunks * kChunkElems;
  }
}

template <uint32_t kN, uint32_t kWG = 1>
SGL_DEVICE void
gather_rows(const Params& p, uint32_t block, int32_t* block_ids, const bf16_t* (&rows)[kRowPtrs<kN, kWG>]) {
  if (threadIdx.x < kN) block_ids[threadIdx.x] = p.sorted_ids[block * kN + threadIdx.x];
  __syncthreads();
  point_rows<kN, kWG>(p, block_ids, rows);
}

template <uint32_t kWG>
using RawStepScales = std::conditional_t<kWG == 1, int2, uint32_t>;
template <uint32_t kWG>
using DecodedStepScales = std::conditional_t<kWG == 1, uint4, uint2>;
inline constexpr uint32_t kQuadScaleBytes = 8;
template <uint32_t kWG>
inline constexpr uint32_t kQuadScaleBytesWG = kQuadScaleBytes / kWG;
inline constexpr uint32_t kQuadLanes = 4;
inline constexpr uint32_t kWarpQuads = kWarpSize / kQuadLanes;
template <uint32_t kWG>
inline constexpr uint32_t kWarpScaleBytes = kStageSteps * kWarpQuads * sizeof(DecodedStepScales<kWG>);
static_assert(kThreads / kWarpSize * kWarpScaleBytes<1> == kDecodedScaleBufBytes, "one warpgroup's buffers");
static_assert(2 * kThreads / kWarpSize * kWarpScaleBytes<2> == kDecodedScaleBufBytes, "two warpgroups' buffers");

template <uint32_t kN>
SGL_DEVICE uint32_t wide_scale_word(const uint8_t* raw, uint32_t warp, uint32_t wg, uint32_t lane) {
  const uint32_t kk = lane / kWarpQuads, quad = lane % kWarpQuads;
  return *reinterpret_cast<const uint32_t*>(
      raw + kk * kCtaFeatures<kN> + wg * kNTileFeatures + quad * kQuadScaleBytes + warp / 2 * sizeof(uint32_t));
}

template <uint32_t kN, uint32_t kWG>
SGL_DEVICE void decode_stage_scales(const uint8_t* raw, uint8_t* buf, uint32_t warp, uint32_t wg, uint32_t lane) {
  constexpr uint32_t kHalves = kQuadScaleBytesWG<kWG> / sizeof(uint32_t);
  constexpr uint32_t kItems = kWarpScaleBytes<kWG> / sizeof(uint2);
  static_assert(kItems % kWarpSize == 0, "whole items a lane");
#pragma unroll
  for (uint32_t r = 0; r < kItems / kWarpSize; ++r) {
    const uint32_t i = lane + r * kWarpSize;
    const uint32_t kk = i / (kWarpQuads * kHalves), quad = i / kHalves % kWarpQuads, half = i % kHalves;
    const uint32_t word = *reinterpret_cast<const uint32_t*>(
        raw + kk * kStepScaleBytes + warp * kNTileFeatures + quad * kQuadScaleBytes +
        (kWG == 1 ? half : wg) * sizeof(uint32_t));
    nv_bfloat162 s[2];
    device::marlin::dequant_fp8_scales<nv_bfloat162, host::kFE4M3fn.id()>(static_cast<int32_t>(word), s);
    *reinterpret_cast<uint2*>(buf + i * sizeof(uint2)) = make_uint2(as_u32(s[0]), as_u32(s[1]));
  }
}

template <uint32_t kN, uint32_t kWG, bool kDecoded>
struct StageScales {
  using Decoded = std::conditional_t<kWide<kN>, uint32_t, DecodedStepScales<kWG>>;
  using Step = std::conditional_t<kDecoded, Decoded, RawStepScales<kWG>>;
  static constexpr bool kPrefetch = !kDecoded || kWG == 1 || kWide<kN>;
  static constexpr uint32_t kDecodeStep = kPrefetch ? kStageSteps - 2 : kStageSteps - 1;

  const uint8_t* smem;
  uint8_t* buf;
  uint32_t warp, wg, lane;

  SGL_DEVICE Step step(uint32_t slot, uint32_t kk) const {
    if constexpr (kDecoded) {
      return *reinterpret_cast<const Step*>(buf + (kk * kWarpQuads + lane / kQuadLanes) * sizeof(Step));
    } else {
      return *reinterpret_cast<const Step*>(
          smem + slot + Stage<kN>::kScaleOffset + kk * kStepScaleBytes + warp * kNTileFeatures +
          (lane / kQuadLanes) * kQuadScaleBytes + wg * sizeof(Step));
    }
  }

  template <bool kWord = false>
  SGL_DEVICE void decode(uint32_t x) const {
    if constexpr (kDecoded) {
      __syncwarp();
      if constexpr (kWide<kN>) {
        nv_bfloat162 s[2];
        device::marlin::dequant_fp8_scales<nv_bfloat162, host::kFE4M3fn.id()>(
            static_cast<int32_t>(kWord ? x : word(x)), s);
        *reinterpret_cast<uint32_t*>(buf + lane * sizeof(uint32_t)) = as_u32(warp % 2 ? s[1] : s[0]);
      } else {
        decode_stage_scales<kN, kWG>(smem + x + Stage<kN>::kScaleOffset, buf, warp, wg, lane);
      }
      __syncwarp();
    }
  }
  SGL_DEVICE uint32_t word(uint32_t slot) const {
    return wide_scale_word<kN>(smem + slot + Stage<kN>::kScaleOffset, warp, wg, lane);
  }
};

template <int32_t kPending>
SGL_DEVICE void stage_barrier() {
  device::marlin::cp_async_wait<kPending>();
  cutlass::arch::fence_view_async_shared();
  __syncthreads();
}

template <uint32_t kNw, uint32_t kStripsWG>
SGL_DEVICE void
issue_k16(float (&acc)[kStripsWG][kNw / 2], uint32_t (&a)[kStripsWG][4], uint64_t desc, bool accumulate) {
  fence_operands(acc);
  fence_operands(a);
  cute::warpgroup_arrive();
#pragma unroll
  for (uint32_t j = 0; j < kStripsWG; ++j)
    wgmma_rs<kNw>(acc[j], a[j], desc, accumulate);
  cute::warpgroup_commit_batch();
}

template <int32_t kPending, typename Acc>
SGL_DEVICE void wait_k16(Acc& acc) {
  cute::warpgroup_wait<kPending>();
  fence_operands(acc);
}

template <uint32_t kN, uint32_t kNw, uint32_t kStages, uint32_t kWG>
SGL_DEVICE void fill_ring(uint8_t* smem, StageCopies<kN, kNw, kWG>& copies, uint32_t num_k_stages) {
#pragma unroll
  for (uint32_t s = 0; s < kStages - 1; ++s) {
    copies.load(smem + s * Stage<kN>::kBytes, s < num_k_stages);
    if constexpr (kWide<kN>) copies.advance_rows(1);
    device::marlin::cp_async_fence();
  }
}

template <uint32_t kN, uint32_t kWG>
using StepWeights = std::conditional_t<kWide<kN>, int32_t, std::conditional_t<kWG == 1, int4, int2>>;

template <uint32_t kN, uint32_t kWG>
SGL_DEVICE StepWeights<kN, kWG>
step_weights(const uint8_t* stage, uint32_t kk, uint32_t tid, uint32_t warp, uint32_t wg, uint32_t lane) {
  using Q = StepWeights<kN, kWG>;
  if constexpr (kWide<kN>)
    return *reinterpret_cast<const Q*>(
        stage + Stage<kN>::kWeightOffset + kk * kCtaStepWeightBytes<kN> + wg * kNTileStepBytes + lane * kChunkBytes +
        warp * sizeof(Q));
  else
    return *reinterpret_cast<const Q*>(
        stage + Stage<kN>::kWeightOffset + kk * kStepWeightBytes + tid * kChunkBytes + wg * sizeof(Q));
}

inline constexpr uint32_t kMmaSyncBlock = 8;
template <uint32_t kN, uint32_t kNw, uint32_t kWG>
inline constexpr bool kMmaSync = kWG == 1 && kN <= kMmaSyncBlock && kNw == kFragCols;

SGL_DEVICE void mma_k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  cute::SM80_16x8x16_F32BF16BF16F32_TN::fma(
      d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1], d[0], d[1], d[2], d[3]);
}

SGL_DEVICE void load_b_k16(const uint8_t* src, uint32_t (&b)[2]) {
  cute::SM75_U32x2_LDSM_N::copy(*reinterpret_cast<const cute::uint128_t*>(src), b[0], b[1]);
}

template <int32_t kPending>
SGL_DEVICE void ring_barrier() {
  device::marlin::cp_async_wait<kPending>();
  __syncthreads();
}

template <uint32_t kN, uint32_t kNw, uint32_t kStages>
SGL_DEVICE void mainloop_mma(
    uint8_t* smem,
    const bf16_t* const (&rows)[kRowPtrs<kN, 1>],
    const uint8_t* weight_tile,
    const uint8_t* scale_tile,
    const Params& p,
    uint32_t first,
    uint32_t num_k_stages,
    uint8_t* scale_buf,
    float (&acc)[kTileStrips][kNw / 2]) {
  using namespace device::marlin;
  using S = Stage<kN>;
  static_assert(kStages >= 3, "a stage in flight past the one being read");
  static_assert(kDecodedScales<kN, 1>, "the warp's decoded scales");
  static_assert(kNw == kFragCols, "one 8-token group");
  const uint32_t tid = threadIdx.x, warp = tid / kWarpSize, lane = tid % kWarpSize;
  StageCopies<kN, kNw, 1> copies(rows, weight_tile, scale_tile, p, first);
  fill_ring<kN, kNw, kStages, 1>(smem, copies, num_k_stages);
  constexpr uint32_t kRingBytes = kStages * S::kBytes;
  const auto slot_after = [](uint32_t slot) { return slot + S::kBytes == kRingBytes ? 0 : slot + S::kBytes; };
  uint32_t slot = 0, prev_slot = kRingBytes - S::kBytes;
  const auto load_next = [&](uint32_t s) {
    copies.load(smem + prev_slot, s + kStages - 1 < num_k_stages);
    cp_async_fence();
  };
  const uint32_t row = lane % kSwizzleRows;
  const uint8_t* b_row = smem + row * kRowBytes;
  const uint32_t b_chunk = (lane / kSwizzleRows % 2) ^ row;
  using Scales = StageScales<kN, 1, true>;
  const Scales scales{smem, scale_buf + warp * kWarpScaleBytes<1>, warp, 0, lane};
#pragma unroll
  for (uint32_t j = 0; j < kTileStrips; ++j)
#pragma unroll
    for (uint32_t i = 0; i < kNw / 2; ++i)
      acc[j][i] = 0.0f;
  ring_barrier<kStages - 2>();
  scales.decode(0);
  StepWeights<kN, 1> q = step_weights<kN, 1>(smem, 0, tid, warp, 0, lane);
  typename Scales::Step sc = scales.step(0, 0);
#pragma unroll 1
  for (uint32_t s = 0; s < num_k_stages; ++s) {
    const uint32_t next_slot = slot_after(slot);
#pragma unroll
    for (uint32_t kk = 0; kk < kStageSteps; ++kk) {
      uint32_t b[2];
      load_b_k16(b_row + slot + (b_chunk ^ (2 * kk)) * kChunkBytes, b);
      uint32_t a[kTileStrips][4];
      dequant_k16(q, sc, a);
      if (kk < kStageSteps - 1) {
        q = step_weights<kN, 1>(smem + slot, kk + 1, tid, warp, 0, lane);
        sc = scales.step(slot, kk + 1);
      } else {
        q = step_weights<kN, 1>(smem + next_slot, 0, tid, warp, 0, lane);
        sc = scales.step(next_slot, 0);
      }
#pragma unroll
      for (uint32_t j = 0; j < kTileStrips; ++j)
        mma_k16(acc[j], a[j], b);
      if (kk == 0) {
        ring_barrier<kStages - 3>();
        load_next(s);
      }
      if (kk == Scales::kDecodeStep) scales.decode(s + 1 < num_k_stages ? next_slot : slot);
    }
    prev_slot = slot;
    slot = next_slot;
  }
  cp_async_wait<0>();
  __syncthreads();
}

template <uint32_t kV>
using U32 = std::integral_constant<uint32_t, kV>;

template <uint32_t kStages, uint32_t kStageBytes, bool kWhole, typename Copies, typename F, typename R>
SGL_DEVICE void
run_ring(uint32_t num_k_stages, Copies& copies, uint64_t desc, F&& run_stage, bool chained, R&& retarget) {
  constexpr uint32_t kRingBytes = kStages * kStageBytes;
  const uint32_t whole = kWhole ? num_k_stages - num_k_stages % kStages : 0;
  if constexpr (kWhole) {
    const uint32_t loop_end = chained ? whole - kStages : whole;
#pragma unroll 1
    for (uint32_t s = 0; s < whole; s += kStages) {
      const bool last = chained && s == loop_end;
      [&]<uint32_t... kR>(std::integer_sequence<uint32_t, kR...>) {
        ((run_stage(
              s + kR,
              U32<kR * kStageBytes>{},
              U32<(kR + 1) % kStages * kStageBytes>{},
              U32<(kR + kStages - 1) % kStages * kStageBytes>{},
              U32<kR>{},
              desc + (kR * kStageBytes >> kDescUnitShift)),
          kR == 0 && last ? retarget() : void()),
         ...);
      }(std::make_integer_sequence<uint32_t, kStages>{});
      copies.advance_rows(kStages);
    }
  }
  uint32_t slot = 0, prev_slot = kRingBytes - kStageBytes;
#pragma unroll 1
  for (uint32_t s = whole; s < num_k_stages; ++s) {
    const uint32_t next_slot = slot + kStageBytes == kRingBytes ? 0 : slot + kStageBytes;
    run_stage(
        s,
        slot,
        next_slot,
        std::conditional_t<kWhole, uint32_t, std::reference_wrapper<uint32_t>>(prev_slot),
        U32<0>{},
        desc);
    if constexpr (kWhole) copies.advance_rows(1);
    desc = desc + (next_slot >> kDescUnitShift) - (slot >> kDescUnitShift);
    prev_slot = slot;
    slot = next_slot;
  }
}

SGL_DEVICE uint8_t* opaque(uint8_t* p) {
  asm volatile("" : "+l"(p));
  return p;
}

template <uint32_t kN, uint32_t kNw, uint32_t kStages, bool kDrainFree, uint32_t kWG = 1, uint32_t kG1 = 0>
SGL_DEVICE void mainloop(
    uint8_t* smem,
    const bf16_t* const (&rows)[kRowPtrs<kN, kWG>],
    const uint8_t* weight_tile,
    const uint8_t* scale_tile,
    const Params& p,
    uint32_t first,
    uint32_t num_k_stages,
    uint8_t* scale_buf,
    float (&acc)[kStrips<kN, kWG>][kNw / 2]) {
  if constexpr (kMmaSync<kN, kNw, kWG>) {
    return mainloop_mma<kN, kNw, kStages>(smem, rows, weight_tile, scale_tile, p, first, num_k_stages, scale_buf, acc);
  }
  using namespace device::marlin;
  using S = Stage<kN>;
  static_assert(!kDrainFree || kStages >= 3, "the drain-free ring needs a stage in flight past the one being read");
  constexpr int32_t kInFlight = kWG == 2 ? 2 : 1;
  static_assert(kInFlight < static_cast<int32_t>(kStageSteps), "the stage barrier sits inside the stage");
  const uint32_t tid = kWG == 1 ? threadIdx.x : threadIdx.x % kThreads, warp = tid / kWarpSize, lane = tid % kWarpSize;
  const uint32_t wg = kWG == 1 ? 0 : threadIdx.x / kThreads;
  constexpr bool kOut = kG1 == 1, kIn = kG1 == 2;
  const bool chained = kG1 && num_k_stages % kStages == 0 && num_k_stages >= kStages;
  StageCopies<kN, kNw, kWG> copies(rows, weight_tile, scale_tile, p, first + (kIn && chained ? kStages - 1 : 0));
  if (!(kIn && chained)) fill_ring<kN, kNw, kStages, kWG>(smem, copies, num_k_stages);
  if constexpr (kDrainFree) stage_barrier<kStages - 2>();
  const uint64_t desc = make_desc_sw128(static_cast<uint32_t>(__cvta_generic_to_shared(kIn ? opaque(smem) : smem)));
  using Q = StepWeights<kN, kWG>;
  const auto weights_of = [&](uint32_t slot, uint32_t kk) {
    return step_weights<kN, kWG>(smem + slot, kk, tid, warp, wg, lane);
  };
  using Scales = StageScales<kN, kWG, kDecodedScales<kN, kWG>>;
  const Scales scales{smem, scale_buf + threadIdx.x / kWarpSize * kWarpScaleBytes<kWG>, warp, wg, lane};
  Q q;
  typename Scales::Step sc;
  if constexpr (kDrainFree) {
    scales.decode(0);
    q = weights_of(0, 0);
    if constexpr (Scales::kPrefetch) sc = scales.step(0, 0);
  }
  const auto run_stage = [&](uint32_t s, auto slot, auto next_slot, auto prev_slot, auto ahead, uint64_t desc) {
    if constexpr (!kDrainFree) {
      stage_barrier<kStages - 2>();
      copies.load(smem + prev_slot, s + kStages - 1 < num_k_stages);
      cp_async_fence();
      scales.decode(slot);
      q = weights_of(slot, 0);
      sc = scales.step(slot, 0);
    }
    uint32_t word;
#pragma unroll
    for (uint32_t kk = 0; kk < kStageSteps; ++kk) {
      uint32_t a[kStrips<kN, kWG>][4];
      if constexpr (!Scales::kPrefetch) sc = scales.step(slot, kk);
      dequant_k16(q, sc, a);
      if (kk < kStageSteps - 1) {
        q = weights_of(slot, kk + 1);
        if constexpr (Scales::kPrefetch) sc = scales.step(slot, kk + 1);
      } else if constexpr (kDrainFree) {
        q = weights_of(next_slot, 0);
        if constexpr (Scales::kPrefetch) sc = scales.step(next_slot, 0);
      }
      issue_k16<kNw>(acc, a, desc + kk * kDescStepK, (s | kk) != 0);
      if constexpr (kDrainFree) {
        wait_k16<kInFlight>(acc);
        const uint32_t decode_slot = s + 1 < num_k_stages ? uint32_t{next_slot} : uint32_t{slot};
        if (kk == kInFlight - 1) {
          stage_barrier<kStages - 3>();
          if constexpr (kWide<kN>) word = scales.word(decode_slot);
          copies.template load<decltype(ahead)::value>(
              smem + prev_slot, s + kStages - 1 < num_k_stages || (kOut && chained));
          cp_async_fence();
        }
        if (kk == Scales::kDecodeStep) {
          static_assert(kInFlight - 1 < static_cast<int32_t>(Scales::kDecodeStep), "stage s + 1 visible by then");
          scales.template decode<kWide<kN>>(kWide<kN> ? word : decode_slot);
        }
      } else if (kk < kStageSteps - 1) {
        wait_k16<1>(acc);
      } else {
        wait_k16<0>(acc);
      }
    }
  };
  const auto retarget = [&] {
    if constexpr (kOut) {
      const ptrdiff_t up = p.size_n / 2 / kCtaFeatures<kN>, back = num_k_stages;
      copies.retarget(
          -back * kStageK,
          up * kCtaStepWeightBytes<kN> - back * copies.weight_stage_bytes,
          up * kCtaFeatures<kN> - back * copies.scale_stage_bytes);
    }
  };
  run_ring<kStages, S::kBytes, kWide<kN>>(num_k_stages, copies, desc, run_stage, kOut && chained, retarget);
  wait_k16<0>(acc);
  if (!(kOut && chained)) cp_async_wait<0>();
  __syncthreads();
}

template <uint32_t kN, uint32_t kSplit>
SGL_DEVICE void store_tile(
    uint8_t* smem,
    const float (&acc)[kTileStrips][kN / 2],
    bf16_t global_scale,
    const int32_t* block_ids,
    uint32_t feature_tile,
    uint32_t rank,
    const Params& p) {
  const uint32_t tid = threadIdx.x, lane = tid % kWarpSize, g = lane / kQuadLanes, t = lane % kQuadLanes;
  const uint32_t warp = tid / kWarpSize;
  bf16_t* out = reinterpret_cast<bf16_t*>(smem);
  const nv_bfloat162 gs = __bfloat162bfloat162(global_scale);
#pragma unroll
  for (int32_t j = 0; j < static_cast<int32_t>(kTileStrips); ++j) {
    if (kSplit > 1 && static_cast<uint32_t>(j) % kSplit != rank) continue;
    const uint32_t f = warp * kNTileFeatures + j * kStripFeatures + g;
#pragma unroll
    for (uint32_t i = 0; i < kN / kFragCols; ++i) {
#pragma unroll
      for (uint32_t e = 0; e < 2; ++e) {
        const uint32_t token = i * kFragCols + t * 2 + e;
        const nv_bfloat162 v = __hmul2(__floats2bfloat162_rn(acc[j][4 * i + e], acc[j][4 * i + 2 + e]), gs);
        out[token * kTileFeatures + f] = v.x;
        out[token * kTileFeatures + f + kStripFeatures / 2] = v.y;
      }
    }
  }
  __syncthreads();
  constexpr uint32_t kRowStores = kTileFeatures / kChunkElems;
#pragma unroll
  for (uint32_t idx = tid; idx < kN * kRowStores; idx += kThreads) {
    const uint32_t r = idx / kRowStores, col = idx % kRowStores;
    const uint32_t id = static_cast<uint32_t>(block_ids[r]);
    const uint32_t strip = (col % (kNTileFeatures / kChunkElems)) / (kStripFeatures / kChunkElems);
    const bool owned = kSplit == 1 || strip % kSplit == rank;
    if (owned && id < p.num_slots) {
      *reinterpret_cast<int4*>(
          p.c + static_cast<size_t>(id) * p.size_n + feature_tile * kTileFeatures + col * kChunkElems) =
          *reinterpret_cast<const int4*>(out + r * kTileFeatures + col * kChunkElems);
    }
  }
}

template <uint32_t kNw, uint32_t kSplit>
SGL_DEVICE void reduce_split(uint8_t* smem, float (&acc)[kTileStrips][kNw / 2], uint32_t rank) {
  const cg::cluster_group cluster = cg::this_cluster();
  const uint32_t tid = threadIdx.x;
  const auto offset = [&](int32_t j, uint32_t c) {
    return ((j * (kNw / kFragCols) + c) * kThreads + tid) * kChunkBytes;
  };
#pragma unroll
  for (int32_t j = 0; j < static_cast<int32_t>(kTileStrips); ++j)
#pragma unroll
    for (uint32_t c = 0; c < kNw / kFragCols; ++c)
      *reinterpret_cast<float4*>(smem + offset(j, c)) =
          make_float4(acc[j][4 * c], acc[j][4 * c + 1], acc[j][4 * c + 2], acc[j][4 * c + 3]);
  cluster.sync();
#pragma unroll
  for (int32_t j = 0; j < static_cast<int32_t>(kTileStrips); ++j) {
    if (static_cast<uint32_t>(j) % kSplit != rank) continue;
#pragma unroll
    for (uint32_t c = 0; c < kNw / kFragCols; ++c) {
      const float4* mine = reinterpret_cast<const float4*>(smem + offset(j, c));
      float4 v[kSplit];
#pragma unroll
      for (uint32_t q = 0; q < kSplit; ++q)
        v[q] = *cluster.map_shared_rank(mine, static_cast<int32_t>(q));
      float4 sum = v[0];
#pragma unroll
      for (uint32_t q = 1; q < kSplit; ++q) {
        sum.x += v[q].x;
        sum.y += v[q].y;
        sum.z += v[q].z;
        sum.w += v[q].w;
      }
      acc[j][4 * c] = sum.x;
      acc[j][4 * c + 1] = sum.y;
      acc[j][4 * c + 2] = sum.z;
      acc[j][4 * c + 3] = sum.w;
    }
  }
}

template <uint32_t kN>
inline constexpr uint32_t kOutRowChunks = kCtaFeatures<kN> / kChunkElems;
inline constexpr uint32_t kTwoWgThreads = 2 * kThreads;

template <uint32_t kN>
SGL_DEVICE uint32_t out_offset_two_wg(uint32_t row, uint32_t chunk) {
  return (row * kOutRowChunks<kN> + (chunk ^ (row % kSwizzleRows))) * kChunkElems;
}

template <uint32_t kN, uint32_t kWG>
SGL_DEVICE uint32_t strip_feature_two_wg(uint32_t warp, uint32_t wg, uint32_t j) {
  if constexpr (kWide<kN>) return wg * kNTileFeatures + warp * kStripFeatures;
  return warp * kNTileFeatures + (wg * kStrips<kN, kWG> + j) * kStripFeatures;
}

template <uint32_t kN, uint32_t kNw = kN, uint32_t kS = kStrips<kN, 2>>
SGL_DEVICE void pack_outputs_two_wg(const float (&acc)[kS][kNw / 2], bf16_t global_scale, uint32_t (&v)[kS][kNw / 4]) {
  const nv_bfloat162 gs = __bfloat162bfloat162(global_scale);
#pragma unroll
  for (uint32_t j = 0; j < kS; ++j)
#pragma unroll
    for (uint32_t i = 0; i < kNw / kFragCols; ++i)
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        const nv_bfloat162 x = __hmul2(__floats2bfloat162_rn(acc[j][4 * i + 2 * h], acc[j][4 * i + 2 * h + 1]), gs);
        v[j][2 * i + h] = reinterpret_cast<const uint32_t&>(x);
      }
}

template <uint32_t kN, uint32_t kNw = kN, uint32_t kS = kStrips<kN, 2>>
SGL_DEVICE void store_fragments_two_wg(bf16_t* out, const uint32_t (&v)[kS][kNw / 4]) {
  const uint32_t tid = threadIdx.x % kThreads, warp = tid / kWarpSize, lane = tid % kWarpSize;
  const uint32_t wg = threadIdx.x / kThreads, tile = lane / kSwizzleRows, row = lane % kSwizzleRows;
  constexpr uint32_t kTileGroups = 2;
#pragma unroll
  for (uint32_t j = 0; j < kS; ++j) {
    const uint32_t chunk = strip_feature_two_wg<kN, 2>(warp, wg, j) / kChunkElems + tile % kTileGroups;
#pragma unroll
    for (uint32_t i = 0; i < kNw / kFragCols; i += kTileGroups) {
      const uint32_t token = (i + tile / kTileGroups) * kFragCols + row;
      cute::SM90_U16x8_STSM_T::copy(
          v[j][2 * i],
          v[j][2 * i + 1],
          v[j][2 * i + 2],
          v[j][2 * i + 3],
          *reinterpret_cast<cute::uint128_t*>(out + out_offset_two_wg<kN>(token, chunk)));
    }
  }
}

template <uint32_t kN, uint32_t kNw = kN>
SGL_DEVICE void
copy_out_two_wg(const bf16_t* out, const int32_t* block_ids, uint32_t feature_tile, uint32_t out_n, const Params& p) {
  constexpr uint32_t kChunks = kOutRowChunks<kN>;
#pragma unroll
  for (uint32_t idx = threadIdx.x; idx < kNw * kChunks; idx += kTwoWgThreads) {
    const uint32_t r = idx / kChunks, col = idx % kChunks;
    const uint32_t id = static_cast<uint32_t>(block_ids[r]);
    if (id < p.num_slots) {
      bf16_t* dst = p.c + static_cast<size_t>(id) * out_n + feature_tile * kCtaFeatures<kN> + col * kChunkElems;
      *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(out + out_offset_two_wg<kN>(r, col));
    }
  }
}

template <uint32_t kN, uint32_t kNw = kN>
SGL_DEVICE void store_tile_two_wg(
    uint8_t* smem,
    const float (&acc)[kStrips<kN, 2>][kNw / 2],
    bf16_t global_scale,
    const int32_t* block_ids,
    uint32_t feature_tile,
    const Params& p) {
  bf16_t* out = reinterpret_cast<bf16_t*>(smem);
  uint32_t v[kStrips<kN, 2>][kNw / 4];
  pack_outputs_two_wg<kN, kNw>(acc, global_scale, v);
  store_fragments_two_wg<kN, kNw>(out, v);
  __syncthreads();
  copy_out_two_wg<kN, kNw>(out, block_ids, feature_tile, p.size_n, p);
}

template <uint32_t kN, uint32_t kNw, uint32_t kStages, uint32_t kSplit, bool kDrainFree, bool kUsePDL, uint32_t kWG = 1>
SGL_DEVICE void tile_body(
    const Params& p,
    const int32_t* block_ids,
    uint8_t* smem,
    const bf16_t* const (&rows)[kRowPtrs<kN, kWG>],
    const uint8_t* weight_tile,
    const uint8_t* scale_tile,
    int32_t expert,
    uint32_t feature_tile,
    uint32_t rank) {
  static_assert(kWG == 1 || kSplit == 1, "two warpgroups: unsplit only");
  float acc[kStrips<kN, kWG>][kNw / 2];
  const uint32_t num_k_stages = p.size_k / kStageK / kSplit;
  mainloop<kN, kNw, kStages, kDrainFree, kWG>(
      smem,
      rows,
      weight_tile,
      scale_tile,
      p,
      rank * num_k_stages,
      num_k_stages,
      smem + kStages * Stage<kN>::kBytes,
      acc);
  PDLTriggerSecondary<kUsePDL>();
  if constexpr (kWG == 2) {
    store_tile_two_wg<kN, kNw>(smem, acc, p.global_scale[expert], block_ids, feature_tile, p);
  } else if constexpr (kSplit == 1) {
    store_tile<kNw, 1>(smem, acc, p.global_scale[expert], block_ids, feature_tile, 0, p);
  } else {
    constexpr uint32_t kPartBytes = kTileStrips * (kNw / kFragCols) * kThreads * sizeof(float4);
    static_assert(kPartBytes + kNw * kTileFeatures * 2 <= kStages * Stage<kN>::kBytes, "split-K buffers over the ring");
    reduce_split<kNw, kSplit>(smem, acc, rank);
    cg::this_cluster().barrier_arrive();
    store_tile<kNw, kSplit>(smem + kPartBytes, acc, p.global_scale[expert], block_ids, feature_tile, rank, p);
    cg::this_cluster().barrier_wait();
  }
}

template <uint32_t kN>
SGL_DEVICE bool rows_at_or_above(uint32_t row, const int32_t* block_ids, const Params& p) {
  const uint32_t tid = threadIdx.x;
  return __syncthreads_or(tid >= row && tid < kN && static_cast<uint32_t>(block_ids[tid]) < p.num_slots) != 0;
}

inline constexpr uint32_t kWideWidthStep = 32;
inline constexpr uint32_t kLatencyWidestCut = 32;

template <uint32_t kN, uint32_t kNw, uint32_t kStep, uint32_t kWidest = kN, typename F>
SGL_DEVICE void by_width(const Params& p, const int32_t* block_ids, F&& run) {
  if constexpr (kNw >= kN || kNw > kWidest) {
    run(std::integral_constant<uint32_t, kN>{});
  } else if (!rows_at_or_above<kN>(kNw, block_ids, p)) {
    run(std::integral_constant<uint32_t, kNw>{});
  } else {
    by_width<kN, kNw + kStep, kStep, kWidest>(p, block_ids, run);
  }
}

struct RowPick {
  uint32_t warp_live[2 * kThreads / kWarpSize];
  int2 picked;
};

template <uint32_t kN, uint32_t kWG>
SGL_DEVICE bool pick_row_block(const Params& p, RowPick& s, uint32_t& block, int32_t& expert) {
  constexpr uint32_t kCta = kThreads * kWG;
  const uint32_t tid = threadIdx.x, lane = tid % kWarpSize, warp = tid / kWarpSize;
  const uint32_t live_end = min(p.num_blocks, static_cast<uint32_t>(p.num_post_pad[0]) / kN);
  const uint32_t share = (p.num_blocks + kCta - 1) / kCta;
  const uint32_t begin = min(tid * share, live_end), end = min(begin + share, live_end);
  uint32_t count = 0;
#pragma unroll 4
  for (uint32_t b = begin; b < end; ++b)
    count += p.expert_ids[b] >= 0;
  uint32_t inclusive = count;
#pragma unroll
  for (uint32_t d = 1; d < kWarpSize; d <<= 1) {
    const uint32_t v = __shfl_up_sync(~0u, inclusive, d);
    if (lane >= d) inclusive += v;
  }
  if (lane == kWarpSize - 1) s.warp_live[warp] = inclusive;
  if (tid == 0) s.picked = make_int2(-1, -1);
  __syncthreads();
  uint32_t rank = inclusive - count;
  for (uint32_t w = 0; w < warp; ++w)
    rank += s.warp_live[w];
  if (blockIdx.y >= rank && blockIdx.y < rank + count) {
    for (uint32_t b = begin; b < end; ++b) {
      const int32_t e = p.expert_ids[b];
      if (e < 0) continue;
      if (rank++ == blockIdx.y) {
        s.picked = make_int2(static_cast<int32_t>(b), e);
        break;
      }
    }
  }
  __syncthreads();
  block = static_cast<uint32_t>(s.picked.x);
  expert = s.picked.y;
  return s.picked.x >= 0;
}

SGL_DEVICE float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

template <uint32_t kN, uint32_t kNw = kN, uint32_t kS = kStrips<kN, 2>>
SGL_DEVICE void store_tile_silu_two_wg(
    uint8_t* smem,
    const uint32_t* gate,
    const float (&acc)[kS][kNw / 2],
    bf16_t global_scale,
    const int32_t* block_ids,
    uint32_t feature_tile,
    const Params& p) {
  uint32_t v[kS][kNw / 4];
  pack_outputs_two_wg<kN, kNw>(acc, global_scale, v);
#pragma unroll
  for (uint32_t j = 0; j < kS; ++j)
#pragma unroll
    for (uint32_t k = 0; k < kNw / 4; ++k) {
      const uint32_t g = gate[(j * (kNw / 4) + k) * kTwoWgThreads + threadIdx.x];
      const nv_bfloat162 gv = reinterpret_cast<const nv_bfloat162&>(g);
      const nv_bfloat162 up = reinterpret_cast<const nv_bfloat162&>(v[j][k]);
      const nv_bfloat162 y = __halves2bfloat162(
          __float2bfloat16_rn(silu_f32(__bfloat162float(gv.x)) * __bfloat162float(up.x)),
          __float2bfloat16_rn(silu_f32(__bfloat162float(gv.y)) * __bfloat162float(up.y)));
      v[j][k] = reinterpret_cast<const uint32_t&>(y);
    }
  bf16_t* out = reinterpret_cast<bf16_t*>(smem);
  store_fragments_two_wg<kN, kNw>(out, v);
  __syncthreads();
  copy_out_two_wg<kN, kNw>(out, block_ids, feature_tile, p.size_n / 2, p);
}

template <uint32_t kN, uint32_t kNw = kN, uint32_t kS = kStrips<kN, 2>>
SGL_DEVICE void park_gate(uint32_t* gate, const float (&acc)[kS][kNw / 2], bf16_t global_scale) {
  uint32_t v[kS][kNw / 4];
  pack_outputs_two_wg<kN, kNw>(acc, global_scale, v);
#pragma unroll
  for (uint32_t j = 0; j < kS; ++j)
#pragma unroll
    for (uint32_t k = 0; k < kNw / 4; ++k)
      gate[(j * (kNw / 4) + k) * kTwoWgThreads + threadIdx.x] = v[j][k];
}

template <
    uint32_t kN,
    uint32_t kStages,
    uint32_t kSplit,
    bool kLatencyBound,
    bool kUsePDL,
    uint32_t kWG = 1,
    bool kFusedSilu = false,
    uint32_t kRouteN = kN>
SGL_DEVICE void kernel_body(const Params& p, int32_t* block_ids, RowPick* pick, uint8_t* smem_raw) {
  static_assert(kWG == 1 || (!kLatencyBound && kSplit == 1), "two warpgroups: the unsplit throughput-bound form");
  uint8_t* smem =
      smem_raw +
      ((kSwizzleAtomBytes - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) % kSwizzleAtomBytes)) %
       kSwizzleAtomBytes);
  uint32_t block = blockIdx.y;
  const uint32_t feature_tile = blockIdx.x / kSplit;
  const uint32_t rank = kSplit > 1 ? cg::this_cluster().block_rank() : 0;

  PDLWaitPrimary<kUsePDL>();
  int32_t expert;
  if constexpr (kLatencyBound) {
    if (!pick_row_block<kN, kWG>(p, *pick, block, expert)) return;
  } else {
    if (block * kN >= static_cast<uint32_t>(p.num_post_pad[0])) return;
    static_assert(kRouteN % kN == 0 && (kRouteN == kN || !kLatencyBound), "routing blocks of whole parts");
    expert = p.expert_ids[block / (kRouteN / kN)];
    if (expert < 0) return;
    if constexpr (kRouteN != kN)
      if (static_cast<uint32_t>(p.sorted_ids[block * kN]) >= p.num_slots) return;
  }

  const bf16_t* rows[kRowPtrs<kN, kWG>];
  gather_rows<kN, kWG>(p, block, block_ids, rows);
  const uint8_t* weight_tile = expert_weights(p, expert) + feature_tile * kCtaStepWeightBytes<kN>;
  const uint8_t* scale_tile = expert_scales(p, expert) + feature_tile * kCtaFeatures<kN>;
  if constexpr (kFusedSilu) {
    const uint8_t* weights = expert_weights(p, expert);
    const uint8_t* scales = expert_scales(p, expert);
    constexpr uint32_t kW = kCtaStepWeightBytes<kN>, kF = kCtaFeatures<kN>;
    const uint32_t up_tile = feature_tile + p.size_n / 2 / kF;
    bf16_t* gate = reinterpret_cast<bf16_t*>(smem + kStages * Stage<kN>::kBytes);
    uint8_t* scale_buf = smem + kStages * Stage<kN>::kBytes + kN * kF * sizeof(bf16_t);
    const uint32_t num_k_stages = p.size_k / kStageK;
    const bf16_t global_scale = p.global_scale[expert];
    const auto run = [&](auto width) {
      constexpr uint32_t kNw = decltype(width)::value;
      float acc[kStrips<kN, kWG>][kNw / 2];
      mainloop<kN, kNw, kStages, true, kWG, kWide<kN>>(
          smem, rows, weights + feature_tile * kW, scales + feature_tile * kF, p, 0, num_k_stages, scale_buf, acc);
      park_gate<kN, kNw>(reinterpret_cast<uint32_t*>(gate), acc, global_scale);
      point_rows<kN, kWG>(p, block_ids, rows);
      mainloop<kN, kNw, kStages, true, kWG, kWide<kN> * 2>(
          smem, rows, weights + up_tile * kW, scales + up_tile * kF, p, 0, num_k_stages, scale_buf, acc);
      PDLTriggerSecondary<kUsePDL>();
      store_tile_silu_two_wg<kN, kNw>(
          smem, reinterpret_cast<const uint32_t*>(gate), acc, global_scale, block_ids, feature_tile, p);
    };
    by_width<kN, kWideWidthStep, kWideWidthStep>(p, block_ids, run);
  } else if constexpr (kLatencyBound) {
    by_width<kN, kFragCols, kFragCols, kLatencyWidestCut>(p, block_ids, [&](auto width) {
      tile_body<kN, decltype(width)::value, kStages, kSplit, true, kUsePDL>(
          p, block_ids, smem, rows, weight_tile, scale_tile, expert, feature_tile, rank);
    });
  } else if constexpr (kWG == 2) {
    by_width<kN, kWideWidthStep, kWideWidthStep>(p, block_ids, [&](auto width) {
      tile_body<kN, decltype(width)::value, kStages, 1, true, kUsePDL, kWG>(
          p, block_ids, smem, rows, weight_tile, scale_tile, expert, feature_tile, rank);
    });
  } else {
    tile_body<kN, kN, kStages, kSplit, false, kUsePDL, kWG>(
        p, block_ids, smem, rows, weight_tile, scale_tile, expert, feature_tile, rank);
  }
}

/// \brief One block x kCtaFeatures<kN> features x K / kSplit per CTA.
template <
    uint32_t kN,
    uint32_t kStages,
    uint32_t kSplit,
    bool kLatencyBound,
    bool kUsePDL,
    uint32_t kWG = 1,
    uint32_t kRouteN = kN>
__global__ void __launch_bounds__(kThreads* kWG) moe_wna16_wgmma_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  __shared__ int32_t block_ids[kN];
  __shared__ RowPick pick;
  kernel_body<kN, kStages, kSplit, kLatencyBound, kUsePDL, kWG, false, kRouteN>(p, block_ids, &pick, smem_raw);
}

/// \brief G1 with SiLU-and-mul fused: the gate and up K loops, then `silu(gate) * up`.
template <uint32_t kN, uint32_t kStages, bool kUsePDL>
__global__ void __launch_bounds__(kTwoWgThreads) moe_wna16_wgmma_silu_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  __shared__ int32_t block_ids[kN];
  kernel_body<kN, kStages, 1, false, kUsePDL, 2, true>(p, block_ids, nullptr, smem_raw);
}

}  // namespace device::moe_wgmma

namespace detail {

struct Checked {
  device::moe_wgmma::Params params;
  int64_t num_blocks;
  int64_t grid_rows;
  DLDevice device;
};

template <uint32_t kN, bool kFusedSilu>
struct Layout {
  static constexpr uint32_t kWG = device::moe_wgmma::kWarpgroups<kN>;
  static constexpr uint32_t kStages = device::moe_wgmma::kNumStages<kN, kFusedSilu>;
  static constexpr uint32_t kSmem =
      device::moe_wgmma::smem_bytes(
          device::moe_wgmma::Stage<kN>::kBytes, kStages, device::moe_wgmma::kScaleBufBytes<kN, kWG>) +
      (kFusedSilu ? device::moe_wgmma::kGateBytes<kN> : 0);
  static constexpr uint32_t kStaticSmem = kN * sizeof(int32_t) + (kFusedSilu ? 0 : sizeof(device::moe_wgmma::RowPick));
  static_assert(kSmem + kStaticSmem <= device::moe_wgmma::kSmemOptIn, "shared memory over SM90's opt-in limit");
};

inline int64_t live_block_bound(int64_t num_blocks, int64_t experts, int64_t slots, int64_t block_size) {
  return std::min(num_blocks, experts + (slots + block_size - 1) / block_size);
}

template <int64_t kN, int64_t kRouteN = kN>
Checked check_and_pack(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView c,
    tvm::ffi::TensorView b_q_weight,
    tvm::ffi::TensorView b_scales,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    int64_t top_k,
    int64_t c_div) {
  using namespace host;
  namespace dev = device::moe_wgmma;
  auto M = SymbolicSize{"size_m"}, K = SymbolicSize{"size_k"}, CN = SymbolicSize{"c_n"}, N = SymbolicSize{"size_n"};
  auto E = SymbolicSize{"num_experts"}, KG = SymbolicSize{"k_groups"}, NW = SymbolicSize{"weight_ints"};
  auto MK = SymbolicSize{"size_m_x_top_k"}, P = SymbolicSize{"padded_slots"}, B = SymbolicSize{"blocks"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  constexpr int64_t kAlign = dev::kChunkBytes;
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(kAlign).verify(a);
  TensorMatcher({MK, CN}).with_dtype<bf16_t>().with_device(device).ensure_alignment(kAlign).verify(c);
  TensorMatcher({E, KG, NW}).with_dtype<int32_t>().with_device(device).ensure_alignment(kAlign).verify(b_q_weight);
  TensorMatcher({E, KG, N}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(kAlign).verify(b_scales);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(global_scale);
  TensorMatcher({P}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);

  const int64_t size_m = M.unwrap(), size_k = K.unwrap(), size_n = N.unwrap();
  CHECK_HOST(MK.unwrap() == size_m * top_k) << "c rows " << MK.unwrap();
  CHECK_HOST(CN.unwrap() * c_div == size_n) << "c width " << CN.unwrap();
  CHECK_HOST(KG.unwrap() * dev::kStepK == size_k) << "weight k " << KG.unwrap() * dev::kStepK;
  CHECK_HOST(NW.unwrap() == size_n * 2) << "weight n " << NW.unwrap() / 2;
  CHECK_HOST(CN.unwrap() % dev::kTileFeatures == 0) << "c width " << CN.unwrap();
  CHECK_HOST(size_n * dev::kStageWeightBytes / dev::kTileFeatures <= UINT32_MAX) << "size_n " << size_n;
  CHECK_HOST(size_k > 0 && size_k % dev::kStageK == 0) << "size_k " << size_k;
  CHECK_HOST(top_k > 0) << "top_k " << top_k;
  const int64_t num_blocks = P.unwrap() / kN;
  CHECK_HOST(B.unwrap() * (kRouteN / kN) >= num_blocks) << "expert_ids " << B.unwrap();
  constexpr int64_t kMaxGridY = 65535;
  CHECK_HOST(num_blocks <= kMaxGridY) << "blocks " << num_blocks;
  const dev::Params params{
      static_cast<const bf16_t*>(a.data_ptr()),
      static_cast<bf16_t*>(c.data_ptr()),
      static_cast<const uint8_t*>(b_q_weight.data_ptr()),
      static_cast<const uint8_t*>(b_scales.data_ptr()),
      static_cast<const bf16_t*>(global_scale.data_ptr()),
      static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
      static_cast<const int32_t*>(expert_ids.data_ptr()),
      static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
      static_cast<uint32_t>(size_k),
      static_cast<uint32_t>(size_n),
      static_cast<uint32_t>(top_k),
      static_cast<uint32_t>(size_m * top_k),
      static_cast<uint32_t>(num_blocks),
  };
  return {params, num_blocks, live_block_bound(num_blocks, E.unwrap(), size_m * top_k, kN), device.unwrap()};
}

template <auto kKernel, uint32_t kSmem, uint32_t kWG, bool kUsePDL>
void launch(const Checked& checked, dim3 grid, uint32_t cluster_x) {
  host::runtime::set_max_dynamic_smem_per_device<kKernel>(checked.device, kSmem);
  host::LaunchKernel launch(grid, device::moe_wgmma::kThreads * kWG, checked.device, kSmem);
  launch.enable_pdl(kUsePDL);
  if (cluster_x > 0) launch.enable_cluster(dim3(cluster_x, 1, 1));
  launch(kKernel, checked.params);
}

}  // namespace detail

/// \brief A GEMM CTA's dynamic and static shared memory (the op's resident-CTA model).
template <int64_t kN>
int64_t moe_wna16_wgmma_cta_smem_bytes() {
  using L = detail::Layout<static_cast<uint32_t>(kN), false>;
  return L::kSmem + L::kStaticSmem;
}

/// \brief Host launcher: `c[sorted id] = a[sorted id / top_k] @ dequant(W[expert])^T` per live block, SiLU-fused or not
template <int64_t kN, int64_t kSplit, bool kLatencyBound, bool kUsePDL, bool kFusedSilu, int64_t kRouteN = kN>
void moe_wna16_wgmma_gemm(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView c,
    tvm::ffi::TensorView b_q_weight,
    tvm::ffi::TensorView b_scales,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    int64_t top_k) {
  using namespace host;
  namespace dev = device::moe_wgmma;
  constexpr auto kNu = static_cast<uint32_t>(kN);
  constexpr auto kSplitU = static_cast<uint32_t>(kSplit);
  using L = detail::Layout<kNu, kFusedSilu>;
  static_assert(L::kStages >= 2, "need at least two stages");
  static_assert(kSplit == 1 || kSplit == 2 || kSplit == 4, "K split must be 1, 2 or 4");
  static_assert(L::kWG == 1 || (kSplit == 1 && !kLatencyBound), "two warpgroups: unsplit, throughput-bound");
  static_assert(!kFusedSilu || L::kWG == 2, "the fused G1: two warpgroups, block 128, 256");
  constexpr int64_t kOutDiv = kFusedSilu ? 2 : 1;
  static_assert(kRouteN == kN || !kFusedSilu, "the fused G1 at its own routing");
  const auto checked = detail::check_and_pack<kN, kRouteN>(
      a, c, b_q_weight, b_scales, global_scale, sorted_token_ids, expert_ids, num_tokens_post_padded, top_k, kOutDiv);
  CHECK_HOST(checked.params.size_k / dev::kStageK % kSplit == 0) << "size_k " << checked.params.size_k;
  if (checked.params.num_slots == 0 || checked.num_blocks == 0) return;

  constexpr auto kernel = [] {
    if constexpr (kFusedSilu)
      return dev::moe_wna16_wgmma_silu_kernel<kNu, L::kStages, kUsePDL>;
    else
      return dev::moe_wna16_wgmma_kernel<kNu, L::kStages, kSplitU, kLatencyBound, kUsePDL, L::kWG, kRouteN>;
  }();
  const int64_t rows = kLatencyBound ? checked.grid_rows : checked.num_blocks;
  const dim3 grid((checked.params.size_n / kOutDiv / dev::kCtaFeatures<kNu>)*kSplitU, static_cast<uint32_t>(rows));
  constexpr uint32_t kCluster = kSplitU > 1 || kLatencyBound ? kSplitU : 0;
  detail::launch<kernel, L::kSmem, L::kWG, kUsePDL>(checked, grid, kCluster);
}

}  // namespace sglang
