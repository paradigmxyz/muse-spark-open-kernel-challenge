#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>

#include <cute/tensor.hpp>
#include <cutlass/bfloat16.h>
#include <sgl_kernel/scalar_type.hpp>

#include "../../elementwise/activation.cuh"
#include "marlin_template.h"
#include <type_traits>
#include <utility>

namespace sglang {

namespace device::marlin_moe {

// A thread block owns kLargeMTileN weight columns x kLargeMTileM routes of one expert and walks K by kLargeMStageK.
constexpr int kLargeMTileM = 128;
constexpr int kLargeMTileN = 256;
constexpr int kLargeMStageK = 64;
constexpr int kLargeMStages = 6;
// wgmma batches, one per k16 block, a consumer leaves in flight while it dequantizes the next block.
constexpr int kLargeMMmaBatches = 2;
// Warpgroup 0 fetches stages; each consumer warpgroup dequantizes and multiplies 128 of the columns.
constexpr int kLargeMConsumers = kLargeMTileN / 128;
constexpr int kLargeMThreads = 128 * (1 + kLargeMConsumers);
// Sizes the shared-memory block tables, one entry per expert plus the end; thread e finds bound[e].
// Any value below kLargeMThreads works; 255 keeps each table at 256 ints.
constexpr int kLargeMMaxExperts = 255;
static_assert(kLargeMMaxExperts < kLargeMThreads);

using LargeMElement = cutlass::bfloat16_t;
// Activations of one stage, [route][k]: the wgmma B operand, while the dequantized weights are its register A operand.
using LargeMSmemLayoutA = decltype(cute::tile_to_shape(
    cute::GMMA::Layout_K_SW128_Atom<LargeMElement>{},
    cute::Shape<cute::Int<kLargeMTileM>, cute::Int<kLargeMStageK>>{},
    cute::Step<cute::_1, cute::_2>{}));
// wgmma over the first kRoutes routes of a stage; a tile with at most 64 rows takes the narrow one.
template <int kRoutes>
using LargeMMma = std::conditional_t<
    kRoutes == 128,
    cute::SM90_64x128x16_F32BF16BF16_RS<cute::GMMA::Major::K, cute::GMMA::Major::K>,
    cute::SM90_64x64x16_F32BF16BF16_RS<cute::GMMA::Major::K, cute::GMMA::Major::K>>;
static_assert(kLargeMTileM == 128 && kLargeMStageK == 64);

// Packed weights and block scales of one stage, in 16-byte vectors.
constexpr int kLargeMShBq = kLargeMTileN * kLargeMStageK / 32;
constexpr int kLargeMShS = kLargeMTileN * kLargeMStageK / 256;
// Output staging of one consumer, [route][128 columns] in bfloat16.
constexpr int kLargeMShOut = kLargeMTileM * 128 / 8;

struct LargeMSharedStorage {
  cute::array_aligned<LargeMElement, cute::cosize_v<LargeMSmemLayoutA>, 1024> a[kLargeMStages];
  int4 b_quant[kLargeMStages][kLargeMShBq];
  int4 scales[kLargeMStages][kLargeMShS];
  int4 out[kLargeMConsumers][kLargeMShOut];
  // Routes of each consumer's tile rows, or -1, by tile parity; one tile's epilogue overlaps the next one's writes.
  int route[2][kLargeMConsumers][kLargeMTileM];
  uint64_t full[kLargeMStages];
  uint64_t empty[kLargeMStages];
  int bound[kLargeMMaxExperts + 1];
  int work[kLargeMMaxExperts + 1];
};

struct LargeMTile {
  int expert;
  int n_tile;
  // First sorted route slot of the tile and the slots it covers.
  int slot0;
  int rows;
};

__device__ inline LargeMTile large_m_tile(const LargeMSharedStorage& sh, int work, int& expert, int moe_block_size) {
  while (work >= sh.work[expert + 1])
    expert++;
  const int expert_rows = (sh.bound[expert + 1] - sh.bound[expert]) * moe_block_size;
  const int m_tiles = div_ceil(expert_rows, kLargeMTileM);
  // Consecutive work items share a column tile, so the blocks running together reuse one slice of the weights.
  const int n_tile = (work - sh.work[expert]) / m_tiles;
  const int m_tile = (work - sh.work[expert]) % m_tiles;
  return {
      expert,
      n_tile,
      sh.bound[expert] * moe_block_size + m_tile * kLargeMTileM,
      min(kLargeMTileM, expert_rows - m_tile * kLargeMTileM)};
}

// First weight column of 64-column group g of column tile n_tile;
// with kSiluAndMul, groups 0 and 1 hold the gate and groups 2 and 3 the up columns of the tile's 128 outputs.
template <bool kSiluAndMul>
__device__ inline int large_m_group_col(int n_tile, int g, int prob_n) {
  if constexpr (kSiluAndMul) {
    return g / 2 * (prob_n / 2) + n_tile * (kLargeMTileN / 2) + 64 * (g % 2);
  } else {
    return n_tile * kLargeMTileN + 64 * g;
  }
}

__device__ inline uint32_t large_m_smem(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ inline void large_m_wait(uint64_t* bar, int phase) {
  uint32_t done;
  do {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(done)
        : "r"(large_m_smem(bar)), "r"(phase)
        : "memory");
  } while (!done);
}

__device__ inline void large_m_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(large_m_smem(bar)) : "memory");
}

// Zero-fills the 16 bytes when src_bytes is 0.
__device__ inline void large_m_cp_async(uint32_t dst, const void* src, int src_bytes = 16) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

template <int N>
__device__ inline void large_m_fence(float (&reg)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++)
    asm volatile("" : "+f"(reg[i])::"memory");
}

template <int kRoutes, size_t... I>
__device__ inline void
large_m_wgmma(const uint32_t (&a)[4], uint64_t desc_b, float (&acc)[kRoutes / 2], std::index_sequence<I...>) {
  LargeMMma<kRoutes>::fma(a[0], a[1], a[2], a[3], desc_b, acc[I]...);
}

/**
 * \brief NVFP4 expert GEMM for many routes per expert, over Marlin-packed weights and block tables.
 *
 * Warpgroup 0 streams activations, packed weights and block scales through a ring of shared memory stages.
 * The consumers dequantize each stage's weights into wgmma register fragments and multiply them by warpgroup MMA.
 * A weight is thus expanded once per tile of kLargeMTileM routes.
 * Weights are dequantized, scaled and rounded with the same operations as the Marlin kernel.
 * Block expert ids must ascend within the padded token count, with -1 blocks first.
 * With kSiluAndMul, C is silu_and_mul of the product, whose first prob_n / 2 columns are the gate.
 */
template <bool kSiluAndMul>
__global__ void __launch_bounds__(kLargeMThreads, 1) nvfp4_large_m_gemm_kernel(
    const nv_bfloat16* __restrict__ A,
    const int4* __restrict__ B,
    const int4* __restrict__ S,
    const uint16_t* __restrict__ scale2_ptr,
    nv_bfloat16* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids_ptr,
    const int32_t* __restrict__ expert_ids_ptr,
    const int32_t* __restrict__ num_tokens_past_padded_ptr,
    int moe_block_size,
    int top_k,
    int num_routes,
    int num_experts,
    int prob_n,
    int prob_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  using scalar_t = nv_bfloat16;
  using Dtype = ScalarType<scalar_t>;
  using scalar_t2 = typename Dtype::scalar_t2;
  using FragB = typename Dtype::FragB;
  using FragS = typename Dtype::FragS;

  constexpr int stage_k_blocks = kLargeMStageK / 16;
  constexpr int consumer_warps = 4 * kLargeMConsumers;

  extern __shared__ __align__(1024) char sh_raw[];
  LargeMSharedStorage& sh = *reinterpret_cast<LargeMSharedStorage*>(sh_raw);

  const int tid = threadIdx.x;
  const int num_blocks = num_tokens_past_padded_ptr[0] / moe_block_size;
  const int n_tiles = prob_n / kLargeMTileN;

  // sh.bound[e] is the first block of expert e; thread e searches for it.
  if (tid <= num_experts) {
    int lo = 0, hi = num_blocks;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (expert_ids_ptr[mid] < tid) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    sh.bound[tid] = lo;
  }
  if (tid < kLargeMStages) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(large_m_smem(&sh.full[tid])), "r"(128));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(large_m_smem(&sh.empty[tid])), "r"(consumer_warps));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    int work = 0;
    for (int e = 0; e < num_experts; e++) {
      sh.work[e] = work;
      work += div_ceil((sh.bound[e + 1] - sh.bound[e]) * moe_block_size, kLargeMTileM) * n_tiles;
    }
    sh.work[num_experts] = work;
  }
  __syncthreads();
  const int total_work = sh.work[num_experts];
  const int num_stages = prob_k / kLargeMStageK;
  const int a_gl_stride = prob_k / 8;
  const int b_gl_stride = prob_n / 2;
  const int s_gl_stride = prob_n / 16;
  const int warpgroup = __shfl_sync(0xffffffff, tid / 128, 0);
  int slot = 0, phase = 0, expert = 0;

  if (warpgroup == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::);
    const int4* a_int4 = reinterpret_cast<const int4*>(A);
    // Thread tid copies 16-byte chunk tid % 8 of rows tid / 8 + 16 * i; those rows share one swizzle phase.
    auto sh_a0 = cute::make_tensor(cute::make_smem_ptr(sh.a[0].data()), LargeMSmemLayoutA{});
    const uint32_t a_dst = large_m_smem(&sh_a0(tid / 8, 8 * (tid % 8)));
    constexpr int a_rows_per_thread = kLargeMTileM * 8 / 128;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      const LargeMTile tile = large_m_tile(sh, work, expert, moe_block_size);
      // Source pointers of this thread's copies, advanced by one stage after each.
      const int4* a_src[a_rows_per_thread];
      int a_bytes[a_rows_per_thread];
#pragma unroll
      for (int i = 0; i < a_rows_per_thread; i++) {
        const int row = tid / 8 + 16 * i;
        const int route = row < tile.rows ? sorted_token_ids_ptr[tile.slot0 + row] : num_routes;
        a_src[i] = a_int4 + (route < num_routes ? (route / top_k) * a_gl_stride + tid % 8 : 0);
        a_bytes[i] = route < num_routes ? 16 : 0;
      }
      const int4* b_src[stage_k_blocks];
#pragma unroll
      for (int k = 0; k < stage_k_blocks; k++) {
        b_src[k] = B + static_cast<int64_t>(tile.expert) * (prob_n / 32) * prob_k +
                   large_m_group_col<kSiluAndMul>(tile.n_tile, tid / 32, prob_n) / 2 + tid % 32 +
                   static_cast<int64_t>(k) * b_gl_stride;
      }
      const int4* s_src = S + static_cast<int64_t>(tile.expert) * (prob_k / 16) * s_gl_stride +
                          large_m_group_col<kSiluAndMul>(tile.n_tile, tid % 16 / 4, prob_n) / 16 + tid % 4 +
                          tid / 16 * s_gl_stride;
      for (int stage = 0; stage < num_stages; stage++) {
        large_m_wait(&sh.empty[slot], phase ^ 1);
#pragma unroll
        for (int i = 0; i < a_rows_per_thread; i++) {
          large_m_cp_async(a_dst + slot * sizeof(sh.a[0]) + i * 16 * (2 * kLargeMStageK), a_src[i], a_bytes[i]);
          a_src[i] += kLargeMStageK / 8;
        }
#pragma unroll
        for (int k = 0; k < stage_k_blocks; k++) {
          large_m_cp_async(large_m_smem(&sh.b_quant[slot][k * 128 + tid]), b_src[k]);
          b_src[k] += stage_k_blocks * b_gl_stride;
        }
        if (tid < kLargeMShS) {
          large_m_cp_async(large_m_smem(&sh.scales[slot][tid]), s_src);
        }
        s_src += stage_k_blocks * s_gl_stride;
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(large_m_smem(&sh.full[slot]))
                     : "memory");
        if (++slot == kLargeMStages) {
          slot = 0;
          phase ^= 1;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::);
  const int consumer = warpgroup - 1;
  const int ct = tid % 128;
  const int warp = ct / 32;
  const int lane = ct % 32;
  // Warp w of a consumer takes ints 2 * (w % 2) and 2 * (w % 2) + 1 of 64-column group 2 * consumer + w / 2;
  // int j of a Marlin vector holds rows 16 * j + lane / 4 + {0, 8} of a wgmma A fragment.
  const int group = 2 * consumer + warp / 2;
  const int pair = warp % 2;
  const int bq_index = group * 32 + lane;
  const int s_index = (group * 8 + lane / 4) * 2 + pair;

  auto sh_a0 = cute::make_tensor(cute::make_smem_ptr(sh.a[0].data()), LargeMSmemLayoutA{});
  auto thr_mma = cute::make_tiled_mma(LargeMMma<kLargeMTileM>{}).get_slice(ct);
  auto frag_b = thr_mma.partition_fragment_B(sh_a0);
  uint64_t desc_b[stage_k_blocks];
#pragma unroll
  for (int k = 0; k < stage_k_blocks; k++)
    desc_b[k] = frag_b(0, 0, k).desc_;
  // Descriptor addresses count 16-byte units.
  constexpr uint64_t desc_stage_step = sizeof(sh.a[0]) / 16;

  static_assert(kLargeMMmaBatches < stage_k_blocks);
  uint32_t frag_a[stage_k_blocks][2][4];
  char* sh_out = reinterpret_cast<char*>(sh.out[consumer]);

  for (int work = blockIdx.x, parity = 0; work < total_work; work += gridDim.x, parity ^= 1) {
    const LargeMTile tile = large_m_tile(sh, work, expert, moe_block_size);
    int* sh_route = sh.route[parity][consumer];
    {
      const int route = ct < tile.rows ? sorted_token_ids_ptr[tile.slot0 + ct] : num_routes;
      sh_route[ct] = route < num_routes ? route : -1;
    }
    auto run_tile = [&](auto routes) {
      constexpr int kRoutes = decltype(routes)::value;
      // Accumulator t holds MMA t over the first kRoutes routes.
      float acc[2][kRoutes / 2];
#pragma unroll
      for (int t = 0; t < 2; t++) {
#pragma unroll
        for (int i = 0; i < kRoutes / 2; i++)
          acc[t][i] = 0.0f;
      }
      int release = -1;
      for (int stage = 0; stage < num_stages; stage++) {
        large_m_wait(&sh.full[slot], phase);
        int2 b_quant_stage[stage_k_blocks];
        int s_quant_stage[stage_k_blocks];
#pragma unroll
        for (int k = 0; k < stage_k_blocks; k++) {
          b_quant_stage[k] = reinterpret_cast<const int2*>(&sh.b_quant[slot][k * 128 + bq_index])[pair];
          s_quant_stage[k] = reinterpret_cast<const int*>(sh.scales[slot] + k * 16)[s_index];
        }
#pragma unroll
        for (int k = 0; k < stage_k_blocks; k++) {
          const int2 b_quant = b_quant_stage[k];
          const int s_quant = s_quant_stage[k];
          FragS frag_s[2];
          dequant_fp8_scales<scalar_t2, host::kFE4M3fn.id()>(s_quant, reinterpret_cast<scalar_t2*>(&frag_s));
#pragma unroll
          for (int t = 0; t < 2; t++) {
            FragB frag_w[2];
            const int b_quant_1 = t == 0 ? b_quant.x : b_quant.y;
            const int b_quant_0 = b_quant_1 << 8;
            dequant<scalar_t2, host::kFE2M1f.id(), true>(b_quant_0, reinterpret_cast<scalar_t2*>(&frag_w[0]));
            dequant<scalar_t2, host::kFE2M1f.id(), true>(b_quant_1, reinterpret_cast<scalar_t2*>(&frag_w[1]));
            scale<scalar_t>(frag_w[0], frag_s[t], 0);
            scale<scalar_t>(frag_w[1], frag_s[t], 1);
            uint32_t* a = frag_a[k][t];
            a[0] = reinterpret_cast<const uint32_t&>(frag_w[0][0]);
            a[1] = reinterpret_cast<const uint32_t&>(frag_w[1][0]);
            a[2] = reinterpret_cast<const uint32_t&>(frag_w[0][1]);
            a[3] = reinterpret_cast<const uint32_t&>(frag_w[1][1]);
          }
          large_m_fence(acc[0]);
          large_m_fence(acc[1]);
          cute::warpgroup_arrive();
#pragma unroll
          for (int t = 0; t < 2; t++) {
            large_m_wgmma<kRoutes>(
                frag_a[k][t], desc_b[k] + slot * desc_stage_step, acc[t], std::make_index_sequence<kRoutes / 2>{});
          }
          cute::warpgroup_commit_batch();
          // All but the newest kLargeMMmaBatches batches are done;
          // from k + 1 == kLargeMMmaBatches on, those include every batch of the previous stage.
          cute::warpgroup_wait<kLargeMMmaBatches>();
          large_m_fence(acc[0]);
          large_m_fence(acc[1]);
          if (k + 1 == kLargeMMmaBatches && release >= 0 && lane == 0) large_m_arrive(&sh.empty[release]);
        }
        release = slot;
        if (++slot == kLargeMStages) {
          slot = 0;
          phase ^= 1;
        }
      }
      cute::warpgroup_wait<0>();
      large_m_fence(acc[0]);
      large_m_fence(acc[1]);
      if (release >= 0 && lane == 0) large_m_arrive(&sh.empty[release]);

      // Row 16 * w + 8 * h + lane / 4 of MMA t is column 64 * (w / 2) + 32 * (w % 2) + 16 * t + 8 * h + lane / 4.
      // Its elements 4 * j + 2 * h + {0, 1} hold routes 8 * j + 2 * (lane % 4) + {0, 1};
      // transposed 8x8 stores write them as [route][column].
      const scalar_t2 global_scale = Dtype::num2num2(*reinterpret_cast<const scalar_t*>(&scale2_ptr[tile.expert]));
      // With kSiluAndMul, both consumers read both staging buffers.
      const auto sync_staging = [&] {
        if constexpr (kSiluAndMul) {
          asm volatile("bar.sync 1, 256;\n" ::: "memory");
        } else {
          asm volatile("bar.sync %0, 128;\n" ::"r"(1 + consumer) : "memory");
        }
      };
      sync_staging();
#pragma unroll
      for (int t = 0; t < 2; t++) {
#pragma unroll
        for (int jj = 0; jj < kRoutes / 16; jj++) {
          uint32_t r[4];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int j = 2 * jj + q / 2;
            const int h = q % 2;
            const scalar_t2 res = __hmul2(
                Dtype::nums2num2(Dtype::float2num(acc[t][4 * j + 2 * h]), Dtype::float2num(acc[t][4 * j + 2 * h + 1])),
                global_scale);
            r[q] = reinterpret_cast<const uint32_t&>(res);
          }
          const int row = 8 * (2 * jj + lane / 16) + lane % 8;
          const int chunk = 8 * (warp / 2) + 4 * (warp % 2) + 2 * t + (lane / 8) % 2;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(
                           large_m_smem(sh_out + row * 256 + 16 * (chunk ^ (row % 8)))),
                       "r"(r[0]),
                       "r"(r[1]),
                       "r"(r[2]),
                       "r"(r[3])
                       : "memory");
        }
      }
      sync_staging();
      if constexpr (kSiluAndMul) {
        // The same activation arithmetic as silu_and_mul, on the gate staged by consumer 0 and the up by consumer 1.
        const int u = 128 * consumer + ct;
        nv_bfloat16* c_tile = C + tile.n_tile * (kLargeMTileN / 2) + 8 * (u % 16);
#pragma unroll 2
        for (int i = 0; i < kRoutes / 16; i++) {
          const int row = 16 * i + u / 16;
          const int route = sh_route[row];
          if (route >= 0) {
            const int offset = row * 256 + 16 * ((u % 16) ^ (row % 8));
            const int4 gate = *reinterpret_cast<const int4*>(reinterpret_cast<const char*>(sh.out[0]) + offset);
            const int4 up = *reinterpret_cast<const int4*>(reinterpret_cast<const char*>(sh.out[1]) + offset);
            int4 act;
#pragma unroll
            for (int j = 0; j < 8; j++) {
              const float gate_f32 = device::cast<fp32_t>(reinterpret_cast<const bf16_t*>(&gate)[j]);
              const float up_f32 = device::cast<fp32_t>(reinterpret_cast<const bf16_t*>(&up)[j]);
              reinterpret_cast<bf16_t*>(&act)[j] =
                  device::cast<bf16_t>(apply_activation_f32<ActivationKind::kSiLU>(gate_f32) * up_f32);
            }
            *reinterpret_cast<int4*>(c_tile + static_cast<int64_t>(route) * (prob_n / 2)) = act;
          }
        }
      } else {
        nv_bfloat16* c_tile = C + tile.n_tile * kLargeMTileN + consumer * 128 + 8 * (ct % 16);
#pragma unroll 4
        for (int i = 0; i < kRoutes / 8; i++) {
          const int row = 8 * i + ct / 16;
          const int route = sh_route[row];
          if (route >= 0) {
            *reinterpret_cast<int4*>(c_tile + static_cast<int64_t>(route) * prob_n) =
                *reinterpret_cast<const int4*>(sh_out + row * 256 + 16 * ((ct % 16) ^ (row % 8)));
          }
        }
      }
    };
    if (tile.rows > 64) {
      run_tile(std::integral_constant<int, 128>{});
    } else {
      run_tile(std::integral_constant<int, 64>{});
    }
  }
#endif
}

}  // namespace device::marlin_moe

/**
 * \brief Launches the large-M NVFP4 expert GEMM on sm90; arguments follow moe_wna16_marlin_gemm.
 *
 * \param a Activations [size_m, size_k], bfloat16.
 * \param c Output [size_m * top_k, size_n], or [size_m * top_k, size_n / 2] with apply_silu_and_mul;
 *          only routed rows are written.
 * \param b_q_weight Marlin-packed E2M1 weights [num_experts, size_k / 16, 2 * size_n].
 * \param b_scales Marlin-permuted E4M3 block scales [num_experts, size_k / 16, size_n].
 * \param global_scale Marlin-processed per-expert scales [num_experts].
 * \param sorted_token_ids Route ids grouped by expert and padded to moe_block_size,
 *                         as moe_align_block_size returns them.
 * \param expert_ids Local expert of each block of sorted_token_ids, ascending, with any -1 blocks first.
 * \param num_tokens_post_padded Padded route count [1].
 * \param moe_block_size Rows per block of sorted_token_ids.
 * \param top_k Routes per row of a; a route id r reads row r / top_k.
 * \param apply_silu_and_mul Write silu_and_mul of the product, rounded as that kernel rounds it,
 *                           instead of the product.
 */
void moe_nvfp4_large_m_gemm(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView c,
    tvm::ffi::TensorView b_q_weight,
    tvm::ffi::TensorView b_scales,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    int64_t moe_block_size,
    int64_t top_k,
    bool apply_silu_and_mul) {
  using namespace host;
  using namespace device::marlin_moe;

  auto size_m = SymbolicSize{"size_m"};
  auto size_n = SymbolicSize{"size_n"};
  auto size_k = SymbolicSize{"size_k"};
  auto num_experts = SymbolicSize{"num_experts"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({size_m, size_k}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(a);
  TensorMatcher({-1, -1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(c);
  TensorMatcher({num_experts, -1, size_n}).with_device(device).ensure_alignment(16).verify(b_scales);
  TensorMatcher({num_experts}).with_dtype<bf16_t>().with_device(device).verify(global_scale);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  device.verify(b_q_weight.device());

  const DLDevice dl_device = device.unwrap();
  // The kernel body is compiled for sm90 only.
  CHECK_HOST(runtime::get_sm_version(dl_device.device_id) == 90) << "moe_nvfp4_large_m_gemm needs sm90";

  const int64_t m = size_m.unwrap();
  const int64_t n = size_n.unwrap();
  const int64_t k = size_k.unwrap();
  const int64_t experts = num_experts.unwrap();
  CHECK_HOST(n % kLargeMTileN == 0 && k % kLargeMStageK == 0) << "unsupported size_n=" << n << ", size_k=" << k;
  CHECK_HOST(experts <= kLargeMMaxExperts) << "unsupported num_experts=" << experts;
  CHECK_HOST(c.size(0) == m * top_k) << "c rows=" << c.size(0) << ", size_m * top_k=" << m * top_k;
  CHECK_HOST(c.size(1) == (apply_silu_and_mul ? n / 2 : n)) << "c columns=" << c.size(1) << ", size_n=" << n;
  CHECK_HOST(b_scales.size(1) == k / 16 && b_scales.is_contiguous()) << "b_scales needs one scale per 16 weights";
  CHECK_HOST(b_q_weight.is_contiguous() && b_q_weight.dim() == 3 && b_q_weight.size(0) == experts);
  CHECK_HOST(b_q_weight.size(1) == k / 16 && b_q_weight.size(2) == 2 * n) << "b_q_weight is not Marlin-packed FP4";
  CHECK_HOST(moe_block_size > 0 && sorted_token_ids.size(0) / moe_block_size <= expert_ids.size(0));
  CHECK_HOST(m * top_k <= INT32_MAX && m * (k / 8) <= INT32_MAX && experts * (k / 16) * (n / 16) <= INT32_MAX);
  if (m == 0) return;

  cudaStream_t stream = LaunchKernel::resolve_device(dl_device);
  int sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
  constexpr int shared_bytes = sizeof(LargeMSharedStorage);
  const auto kernel = apply_silu_and_mul ? nvfp4_large_m_gemm_kernel<true> : nvfp4_large_m_gemm_kernel<false>;
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  kernel<<<sms, kLargeMThreads, shared_bytes, stream>>>(
      static_cast<const nv_bfloat16*>(a.data_ptr()),
      static_cast<const int4*>(b_q_weight.data_ptr()),
      static_cast<const int4*>(b_scales.data_ptr()),
      static_cast<const uint16_t*>(global_scale.data_ptr()),
      static_cast<nv_bfloat16*>(c.data_ptr()),
      static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
      static_cast<const int32_t*>(expert_ids.data_ptr()),
      static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
      static_cast<int>(moe_block_size),
      static_cast<int>(top_k),
      static_cast<int>(m * top_k),
      static_cast<int>(experts),
      static_cast<int>(n),
      static_cast<int>(k));
}

}  // namespace sglang
