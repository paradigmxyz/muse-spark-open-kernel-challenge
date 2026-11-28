/// \file hopper_nvfp4_wide_staged_gemm.cuh
/// \brief NVFP4 expert GEMM on Hopper warpgroup MMAs:
/// `c[row, N] = a[row, K] @ w_e[N, K]^T` for blocks of 128 or 256 rows that share an expert,
/// FP32 accumulation. The weight is the 64-row register operand of a warpgroup MMA,
/// dequantized from Marlin-packed words with placed code bits; the block's rows are its
/// shared-memory operand.
///
/// Exactness: the arithmetic is Marlin's (the same dequantized bf16 weights and scale multiply,
/// bf16 products accumulated in FP32, one rounding to bf16, then the global scale in bf16). A
/// CTA sums over all of K in order, so an element's result depends on nothing but its row and
/// its expert: not on the block size, the batch or the launch. Marlin splits K between CTAs by
/// its launch geometry and adds the partial sums, so its bits differ from these in the last
/// place while the error against an FP32 reference is the same.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/scalar_type.hpp>
#include <sgl_kernel/utils.cuh>

#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>

#include "../elementwise/activation.cuh"
#include "marlin/dequant.h"
#include "marlin/marlin.cuh"
#include "marlin/marlin_dtypes.cuh"
#include <tvm/ffi/container/tensor.h>

#include <cutlass/arch/barrier.h>

#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>

namespace sglang {
namespace nvfp4_wide_staged {

using namespace cute;
using bf16 = cutlass::bfloat16_t;

template <int kStages, int kTokens_>
struct Config {
  static constexpr int kTokens = kTokens_;  // rows of a block: columns of the MMA
  static constexpr int kOutputs = 64;     // output columns of a warpgroup: rows of the MMA
  static constexpr int kTileK = 64;       // K columns per stage
  static constexpr int kWarpGroups = 2;   // each computes its own 64 output columns
  static constexpr int kThreads = 128 * kWarpGroups;
  using SmemLayoutX =
      decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<kTokens>, Int<kTileK>, Int<kStages>>{}));
  struct SharedStorage {
    cute::array_aligned<bf16, cute::cosize_v<SmemLayoutX>> x;
    int32_t rows[kTokens];
    int32_t sources[kTokens];
    int32_t rows_end[kTokens / 32];  // one past the last real row among each 32
    // Per stage, the packed words and scales of each warpgroup's four 16-column blocks of K.
    alignas(16) uint32_t words[kStages][kWarpGroups][kTileK / 16][128];
    alignas(16) uint32_t scales[kStages][kWarpGroups][kTileK / 16][16];
    cutlass::arch::ClusterTransactionBarrier full[kStages];  // a stage's copies have landed
    cutlass::arch::ClusterBarrier empty[kStages];  // every thread is done with the stage
  };
};

/// The MMA of 64 weight rows with the first `kRows` rows of a block.
template <int kRows>
struct RowsMma;
template <>
struct RowsMma<16> {
  using Op = SM90_64x16x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>;
};
template <>
struct RowsMma<32> {
  using Op = SM90_64x32x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>;
};
template <>
struct RowsMma<64> {
  using Op = SM90_64x64x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>;
};
template <>
struct RowsMma<128> {
  using Op = SM90_64x128x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>;
};
template <>
struct RowsMma<192> {
  using Op = SM90_64x192x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>;
};
template <>
struct RowsMma<256> {
  using Op = SM90_64x256x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::K>;
};

struct Params {
  const bf16* __restrict__ a;
  bf16* __restrict__ c;
  const uint32_t* __restrict__ w;        // [experts][K / 16][2 * N] packed FP4 words, Marlin layout, placed bits
  const uint8_t* __restrict__ scales;    // [experts][K / 16][N] E4M3, Marlin layout
  const uint16_t* __restrict__ scale2;   // [experts] bf16
  // Experts from `num_local` on are copies of other ranks' experts, in tensors of their own.
  const uint32_t* __restrict__ w_pulled;
  const uint8_t* __restrict__ scales_pulled;
  const uint16_t* __restrict__ scale2_pulled;
  int32_t num_local;
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ counts;    // [padded rows, inactive blocks]
  int32_t num_rows;                      // routes: a sorted id below it is a real row
  int32_t top_k;                         // routes per row of a
};

/// \tparam kStages      Stages of the pipeline; the K loop is unrolled over them.
template <int kStages, int kLag, bool kSiluAndMul, int N, int K, int kTokens, bool kBlockRows, bool kBlockOut, bool kPulled>
__global__ void __launch_bounds__(Config<kStages, kTokens>::kThreads)
    nvfp4_wide_staged_gemm_kernel(const Params params, const __grid_constant__ CUtensorMap a_tiles) {
  using C = Config<kStages, kTokens>;
  using namespace device::marlin;
  constexpr int kAhead = kStages - kLag;  // tiles between a fetch and its use
  static_assert(kLag >= 1 && kAhead >= 1);
  constexpr int kBlocksK = K / 16;
  constexpr int kTilesK = K / C::kTileK;
  constexpr int kColumnsC = kSiluAndMul ? N / 2 : N;
  static_assert(kStages >= 2 && kTilesK % kStages == 0);

  const int block = params.counts[1] + blockIdx.y;
  if (block >= params.counts[0] / C::kTokens) return;

  extern __shared__ char shared_memory[];
  auto& storage = *reinterpret_cast<typename C::SharedStorage*>(shared_memory);
  Tensor sX = make_tensor(make_smem_ptr(storage.x.data()), typename C::SmemLayoutX{});

  const int tid = threadIdx.x;
  const int warp = (tid / 32) % 4;   // within the warpgroup
  const int lane = tid % 32;
  const int column_tile =
      kSiluAndMul ? blockIdx.x + (tid / 128) * (N / (2 * C::kOutputs)) : blockIdx.x * C::kWarpGroups + tid / 128;
  const bool pulled = kPulled && params.expert_ids[block] >= params.num_local;
  const int64_t expert = params.expert_ids[block] - (pulled ? params.num_local : 0);
  const uint32_t* weight = pulled ? params.w_pulled : params.w;
  const uint8_t* weight_scales = pulled ? params.scales_pulled : params.scales;

  for (int row_i = tid; row_i < C::kTokens; row_i += C::kThreads) {
    const int id = params.sorted_ids[block * C::kTokens + row_i];
    storage.rows[row_i] = id;
    storage.sources[row_i] = id < params.num_rows ? id / params.top_k : -1;
    const uint32_t real = __ballot_sync(0xffffffffu, id < params.num_rows);
    if (lane == 0) storage.rows_end[row_i / 32] = real != 0 ? row_i + 32 - __clz(real) : 0;
  }
  if (tid == 0) {
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
      storage.full[stage].init(C::kThreads);
      storage.empty[stage].init(C::kThreads);
    }
  }
  cutlass::arch::fence_barrier_init();
  __syncthreads();
  constexpr int kCopies = C::kTokens * 8 / C::kThreads;
  constexpr uint32_t kStageBytes = C::kTokens * C::kTileK * sizeof(bf16);
  const bf16* copy_from[kCopies];  // this round's first tile
  uint32_t copy_to[kCopies];
  bool copy_row[kCopies];
#pragma unroll
  for (int i = 0; i < kCopies; ++i) {
    const int token = (i * C::kThreads + tid) / 8;
    copy_row[i] = storage.sources[token] >= 0;
    copy_from[i] = params.a + static_cast<int64_t>(storage.sources[token]) * K + (tid % 8) * 8;
    copy_to[i] = static_cast<uint32_t>(__cvta_generic_to_shared(&sX(token, (tid % 8) * 8, 0)));
  }
  const uint32_t tile_to = static_cast<uint32_t>(__cvta_generic_to_shared(storage.x.data()));
  constexpr int kWordsW = 2 * N;  // per 16 columns of K
  constexpr int kWordsS = N / 4;
  static_assert(C::kTileK / 16 == 4);
  const uint32_t* w_from = weight + (expert * kBlocksK + warp) * kWordsW + column_tile * 128 + lane * 4;
  const uint32_t* s_from = reinterpret_cast<const uint32_t*>(weight_scales) + (expert * kBlocksK + warp) * kWordsS +
                           column_tile * 16 + (lane % 4) * 4;
  const uint32_t w_to =
      static_cast<uint32_t>(__cvta_generic_to_shared(&storage.words[0][tid / 128][warp][lane * 4]));
  const uint32_t s_to =
      static_cast<uint32_t>(__cvta_generic_to_shared(&storage.scales[0][tid / 128][warp][(lane % 4) * 4]));
  constexpr uint32_t kWordsStage = sizeof(storage.words[0]), kScalesStage = sizeof(storage.scales[0]);
  // `copies` (an Int<>): how many of this thread's row copies can hold one of the MMA's rows.
  const auto fetch = [&](const int tile_of_round, const int round, const bool refill, const auto copies) {
    constexpr int kSteps = C::kTileK / 16;
    const int stage = tile_of_round % kStages;
    if (refill) storage.empty[stage].wait(((round + tile_of_round / kStages) & 1) ^ 1);
    if constexpr (kBlockRows) {
      if (tid == 0) {
        storage.full[stage].expect_transaction(kStageBytes);
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
            " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(tile_to + stage * kStageBytes),
            "l"(&a_tiles),
            "r"((round * kStages + tile_of_round) * C::kTileK),
            "r"(block * C::kTokens),
            "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&storage.full[stage])))
            : "memory");
      }
    } else {
#pragma unroll
      for (int i = 0; i < decltype(copies)::value; ++i) {
        if (copy_row[i]) {
          asm volatile(
              "cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(copy_to[i] + stage * kStageBytes),
              "l"(copy_from[i] + tile_of_round * C::kTileK));
        }
      }
    }
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(w_to + stage * kWordsStage),
        "l"(w_from + static_cast<int64_t>(tile_of_round * kSteps) * kWordsW));
    if (lane < 4) {
      asm volatile(
          "cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s_to + stage * kScalesStage),
          "l"(s_from + static_cast<int64_t>(tile_of_round * kSteps) * kWordsS));
    }
    cutlass::arch::cpasync_barrier_arrive_noinc(reinterpret_cast<uint64_t*>(&storage.full[stage]));
  };

  const uint32_t scale_value_rotation = warp % 2 == 0 ? 4 : 28;
  const uint32_t scale_sign_rotation = warp % 2 == 0 ? 7 : 31;

  const auto multiply = [&](const auto rows_tag) __attribute__((always_inline)) {
  constexpr int kRows = decltype(rows_tag)::value;
  using TiledMma = decltype(make_tiled_mma(typename RowsMma<kRows>::Op{}));
  using SmemLayoutRows =
      decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<kRows>, Int<C::kTileK>>{}));
  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_slice(tid % 128);
  Tensor tCrC = partition_fragment_C(tiled_mma, Shape<Int<C::kOutputs>, Int<kRows>>{});
  clear(tCrC);
  tiled_mma.accumulate_ = GMMA::ScaleOut::One;

  Tensor dummy = make_tensor(
      make_smem_ptr(static_cast<bf16*>(nullptr)),
      Shape<Int<C::kOutputs>, Int<C::kTileK>>{},
      Stride<Int<C::kTileK>, _1>{});
  Tensor rW = thr_mma.partition_fragment_A(dummy);
  static_assert(decltype(size(rW))::value == 8 * (C::kTileK / 16));
  // Rows past a narrower MMA's are padding: the copies that could only hold them are not in its loop.
  const Int<kRows < C::kTokens ? (kRows * 8 + C::kThreads - 1) / C::kThreads : kCopies> copies{};

  const auto dequantize = [&](uint32_t* frag, const int stage) {
#pragma unroll
    for (int i = 0; i < C::kTileK / 16; ++i) {
      const uint32_t raw_w = storage.words[stage][tid / 128][i][lane * 4 + warp];
      const uint32_t raw_s = storage.scales[stage][tid / 128][i][(lane / 4) * 2 + warp / 2];
      bf16x2_t b0[2], b1[2];
      dequant_fp4_placed(raw_w, b0, b1);
      const uint32_t scale_bits =  // dequant_fp8_scales
          (__funnelshift_l(raw_s, raw_s, scale_value_rotation) & 0x07F007F0) |
          (__funnelshift_l(raw_s, raw_s, scale_sign_rotation) & 0x40004000);
      const bf16x2_t scale = *reinterpret_cast<const bf16x2_t*>(&scale_bits);
      const bf16x2_t s0 = __low2bfloat162(scale);
      const bf16x2_t s1 = __high2bfloat162(scale);
      b0[0] = __hmul2(b0[0], s0);
      b0[1] = __hmul2(b0[1], s0);
      b1[0] = __hmul2(b1[0], s1);
      b1[1] = __hmul2(b1[1], s1);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(b0);
      const uint32_t* r1 = reinterpret_cast<const uint32_t*>(b1);
      frag[4 * i + 0] = r0[0];
      frag[4 * i + 1] = r1[0];
      frag[4 * i + 2] = r0[1];
      frag[4 * i + 3] = r1[1];
    }
  };

#pragma unroll
  for (int tile = 0; tile < kAhead; ++tile) fetch(tile, 0, false, copies);
  warpgroup_fence_operand(tCrC);
  for (int round = 0; round < kTilesK / kStages; ++round) {
    const bool last_round = round + 1 == kTilesK / kStages;
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
      if (stage + kAhead < kStages || !last_round) fetch(stage + kAhead, round, round > 0 || stage + kAhead >= kStages, copies);
      storage.full[stage].wait(round & 1);
      dequantize(reinterpret_cast<uint32_t*>(rW.data()), stage);
      Tensor sXs = make_tensor(make_smem_ptr(storage.x.data() + stage * (C::kTokens * C::kTileK)), SmemLayoutRows{});
      Tensor tCrX = thr_mma.make_fragment_B(thr_mma.partition_B(sXs));
      warpgroup_fence_operand(rW);
      warpgroup_arrive();
#pragma unroll
      for (int i = 0; i < C::kTileK / 16; ++i) {
        cute::gemm(tiled_mma, rW(_, _, i), tCrX(_, _, i), tCrC);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(tCrC);
      warpgroup_fence_operand(rW);
      storage.empty[stage].arrive();
    }
#pragma unroll
    for (int i = 0; i < decltype(copies)::value; ++i) copy_from[i] += kStages * C::kTileK;
    w_from += kStages * (C::kTileK / 16) * kWordsW;
    s_from += kStages * (C::kTileK / 16) * kWordsS;
  }

  const uint16_t scale2_bits = (pulled ? params.scale2_pulled : params.scale2)[expert];
  const bf16_t global_scale = *reinterpret_cast<const bf16_t*>(&scale2_bits);
  Tensor coords = thr_mma.partition_C(make_identity_tensor(Shape<Int<C::kOutputs>, Int<kRows>>{}));
  constexpr int kValues = decltype(size(tCrC))::value;
  if constexpr (kSiluAndMul) {
    static_assert(sizeof(storage.x) >= 128 * kValues * sizeof(bf16_t));
    bf16_t* crossing = reinterpret_cast<bf16_t*>(storage.x.data()) + tid % 128;
    const bool holds_gate = tid < 128;
    constexpr int kHalf = kValues / 2;
    const auto pass = [&](const auto first) __attribute__((always_inline)) {
#pragma unroll
      for (int i = decltype(first)::value; i < decltype(first)::value + kHalf; ++i) {
        crossing[i * 128] = __hmul(__float2bfloat16(tCrC(i)), global_scale);
      }
    };
    const auto finish = [&](const auto first) __attribute__((always_inline)) {
#pragma unroll
      for (int i = decltype(first)::value; i < decltype(first)::value + kHalf; ++i) {
        const int at = get<1>(coords(i));
        const int row = storage.rows[at];
        if (row < params.num_rows) {
          const float own = __bfloat162float(__hmul(__float2bfloat16(tCrC(i)), global_scale));
          const float peer = __bfloat162float(crossing[i * 128]);
          const float gate = holds_gate ? own : peer;
          const float up = holds_gate ? peer : own;
          const bf16_t value = __float2bfloat16(apply_activation_f32<ActivationKind::kSiLU>(gate) * up);
          const int column = static_cast<int>(blockIdx.x) * C::kOutputs + get<0>(coords(i));
          const int64_t to = kBlockOut ? block * C::kTokens + at : row;
          *reinterpret_cast<bf16_t*>(params.c + to * kColumnsC + column) = value;
        }
      }
    };
    __syncthreads();  // both warpgroups are done reading the stages
    if (holds_gate) {
      pass(Int<kHalf>{});
    } else {
      pass(Int<0>{});
    }
    __syncthreads();
    if (holds_gate) {
      finish(Int<0>{});
    } else {
      finish(Int<kHalf>{});
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    const int at = get<1>(coords(i));
    const int row = storage.rows[at];
    if (row < params.num_rows) {
      const bf16_t value = __hmul(__float2bfloat16(tCrC(i)), global_scale);
      const int column = column_tile * C::kOutputs + get<0>(coords(i));
      const int64_t to = kBlockOut ? block * C::kTokens + at : row;
      *reinterpret_cast<bf16_t*>(params.c + to * kColumnsC + column) = value;
    }
  }
  };

  int rows_end = 0;
#pragma unroll
  for (int i = 0; i < C::kTokens / 32; ++i) rows_end = max(rows_end, storage.rows_end[i]);
  if (rows_end <= 16) {
    multiply(Int<16>{});
  } else if (rows_end <= 32) {
    multiply(Int<32>{});
  } else if (rows_end <= 64) {
    multiply(Int<64>{});
  } else if (rows_end <= 128 || C::kTokens == 128) {
    multiply(Int<128>{});
  } else if (rows_end <= 192) {
    multiply(Int<192>{});
  } else {
    multiply(Int<C::kTokens>{});
  }
}

template <int kStages, int kLag, bool kSiluAndMul, int N, int K, int kTokens, bool kBlockRows, bool kBlockOut, bool kPulled>
struct HopperNvfp4WideStagedGemm {
  static_assert(kTokens == 128 || kTokens == 256);
  static_assert(N % (Config<kStages, kTokens>::kOutputs * Config<kStages, kTokens>::kWarpGroups) == 0);
  static_assert(K % Config<kStages, kTokens>::kTileK == 0);

  static void run(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView c,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView scale2,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView counts,
      const int64_t top_k,
      const int64_t max_blocks,     // of the alignment
      const int64_t active_blocks,  // the most of them that `counts` can name
      const tvm::ffi::TensorView w_pulled,
      const tvm::ffi::TensorView scales_pulled,
      const tvm::ffi::TensorView scale2_pulled,
      const int64_t num_local) {
    using namespace host;
    using C = Config<kStages, kTokens>;
    const auto params = Params{
        .a = static_cast<const bf16*>(a.data_ptr()),
        .c = static_cast<bf16*>(c.data_ptr()),
        .w = static_cast<const uint32_t*>(w.data_ptr()),
        .scales = static_cast<const uint8_t*>(scales.data_ptr()),
        .scale2 = static_cast<const uint16_t*>(scale2.data_ptr()),
        .w_pulled = static_cast<const uint32_t*>(w_pulled.data_ptr()),
        .scales_pulled = static_cast<const uint8_t*>(scales_pulled.data_ptr()),
        .scale2_pulled = static_cast<const uint16_t*>(scale2_pulled.data_ptr()),
        .num_local = static_cast<int32_t>(num_local),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .num_rows = static_cast<int32_t>(kBlockOut ? a.size(0) * top_k : c.size(0)),
        .top_k = static_cast<int32_t>(top_k),
    };
    RuntimeCheck(c.size(1) * (kSiluAndMul ? 2 : 1) == N && a.size(1) == K, "shapes other than the module's");
    static_assert(!(kBlockRows && kBlockOut));
    if constexpr (kBlockOut) RuntimeCheck(c.size(0) >= max_blocks * C::kTokens, "fewer rows of c than blocks of rows");
    CUtensorMap a_tiles{};
    if constexpr (kBlockRows) {
      RuntimeCheck(a.size(0) >= max_blocks * C::kTokens && top_k == 1, "fewer rows of a than blocks of rows");
      void* encode = nullptr;
      cudaDriverEntryPointQueryResult status;
      RuntimeDeviceCheck(
          cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &encode, 12000, cudaEnableDefault, &status));
      RuntimeCheck(status == cudaDriverEntryPointSuccess && encode != nullptr, "cuTensorMapEncodeTiled unavailable");
      const cuuint64_t dims[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(a.size(0))};
      const cuuint64_t strides[1] = {static_cast<cuuint64_t>(K) * sizeof(bf16)};
      const cuuint32_t box[2] = {C::kTileK, C::kTokens};
      const cuuint32_t steps[2] = {1, 1};
      const CUresult result = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(encode)(
          &a_tiles, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(a.data_ptr()), dims, strides, box, steps,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      RuntimeCheck(result == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(result));
    }
    const auto kernel =
        nvfp4_wide_staged_gemm_kernel<kStages, kLag, kSiluAndMul, N, K, kTokens, kBlockRows, kBlockOut, kPulled>;
    const int smem = static_cast<int>(sizeof(typename C::SharedStorage));
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const cudaStream_t stream = LaunchKernel::resolve_device(a.device());
    kernel<<<dim3(N / (C::kOutputs * C::kWarpGroups), static_cast<unsigned>(active_blocks)), C::kThreads, smem, stream>>>(
        params, a_tiles);  // either way a CTA covers kWarpGroups tiles of the weight's rows
    RuntimeDeviceCheck(cudaGetLastError());
  }
};

}  // namespace nvfp4_wide_staged
}  // namespace sglang
