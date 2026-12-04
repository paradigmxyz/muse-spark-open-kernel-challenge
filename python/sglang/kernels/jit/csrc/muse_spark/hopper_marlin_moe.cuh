#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/scalar_type.hpp>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include "../gemm/marlin/dequant.h"
#include "../gemm/marlin/marlin.cuh"
#include "../gemm/marlin/marlin_dtypes.cuh"

#include <cuda_bf16.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace muse_marlin_moe {

using namespace device::marlin;

constexpr __host__ __device__ int div_ceil(int a, int b) {
  return (a + b - 1) / b;
}

__device__ __forceinline__ void mma_bf16(
    const typename ScalarType<nv_bfloat16>::FragA& a_frag,
    const typename ScalarType<nv_bfloat16>::FragB& frag_b,
    typename ScalarType<nv_bfloat16>::FragC& frag_c) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(&a_frag);
  const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
  float* c = reinterpret_cast<float*>(&frag_c);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mma_trans_bf16(
    const typename ScalarType<nv_bfloat16>::FragA& a_frag,
    const typename ScalarType<nv_bfloat16>::FragB& frag_b,
    const typename ScalarType<nv_bfloat16>::FragB& frag_b2,
    typename ScalarType<nv_bfloat16>::FragC& frag_c) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(&a_frag);
  const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
  const uint32_t* b2 = reinterpret_cast<const uint32_t*>(&frag_b2);
  float* c = reinterpret_cast<float*>(&frag_c);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(b[0]), "r"(b2[0]), "r"(b[1]), "r"(b2[1]), "r"(a[0]), "r"(a[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <int count>
__device__ __forceinline__ void ldsm_bf16(typename ScalarType<nv_bfloat16>::FragA& frag_a, const void* smem_ptr) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if constexpr (count == 4) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem));
  } else {
    static_assert(count == 2);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a[0]), "=r"(a[1]) : "r"(smem));
  }
}

__device__ __forceinline__ void scale_bf16(
    typename ScalarType<nv_bfloat16>::FragB& frag_b,
    typename ScalarType<nv_bfloat16>::FragS& frag_s,
    int i) {
  using scalar_t2 = typename ScalarType<nv_bfloat16>::scalar_t2;
  scalar_t2 s = ScalarType<nv_bfloat16>::num2num2(reinterpret_cast<nv_bfloat16*>(&frag_s)[i]);
  frag_b[0] = __hmul2(frag_b[0], s);
  frag_b[1] = __hmul2(frag_b[1], s);
}

__device__ __forceinline__ void barrier_acquire(int* lock, int count) {
  if (threadIdx.x == 0) {
    int state = -1;
    do {
      asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(lock));
    } while (state != count);
  }
  __syncthreads();
}

__device__ __forceinline__ void barrier_release(int* lock, bool reset = false) {
  __syncthreads();
  if (threadIdx.x == 0) {
    if (reset) {
      lock[0] = 0;
      return;
    }
    int val = 1;
    asm volatile("fence.acq_rel.gpu;\n");
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" : : "l"(lock), "r"(val));
  }
}

// ============================================================================
// Specialized SM90 NVFP4 Persistent Marlin Kernel with:
//   1. kFuseSwiGLU: Fuses gate [0..4095] + up [4096..8191] + SwiGLU in 1 launch
//      directly on Marlin's existing w13 & w13_scales (ZERO extra weight VRAM!)
//   2. Compact L2-resident dense rows between GEMM1+SwiGLU and GEMM2 (kDenseIn)
//   3. Dynamic CTA-uniform valid_m skipping (active_m_blocks) so bsm=64 reads
//      hot experts 1.0x while cold experts execute only 1 m16 MMA instead of 4!
// ============================================================================
template <
    int threads,
    int thread_m_blocks,
    int thread_n_blocks,
    int thread_k_blocks,
    bool m_block_size_8,
    bool kFuseSwiGLU,
    bool kDenseIn>
__global__ void MuseMarlinKernel(
    const int4* __restrict__ A,
    const int4* __restrict__ B,
    int4* __restrict__ C,
    int4* __restrict__ C_tmp,
    const int4* __restrict__ scales_ptr,
    const uint16_t* __restrict__ scale2_ptr,
    const int32_t* __restrict__ sorted_token_ids_ptr,
    const int32_t* __restrict__ expert_ids_ptr,
    const int32_t* __restrict__ num_tokens_past_padded_ptr,
    int top_k,
    int num_groups,
    int prob_m,
    int prob_n,
    int prob_k,
    int* __restrict__ locks,
    int max_shared_mem) {
  using scalar_t = nv_bfloat16;
  using Dtype = ScalarType<scalar_t>;
  using scalar_t2 = typename Dtype::scalar_t2;
  using FragA = typename Dtype::FragA;
  using FragB = typename Dtype::FragB;
  using FragC = typename Dtype::FragC;
  using FragS = typename Dtype::FragS;

  static_assert(thread_m_blocks == 1 || !m_block_size_8);
  static_assert(!kFuseSwiGLU || (thread_n_blocks == 8 || thread_n_blocks == 16));
  constexpr int stages = pipe_stages;  // 4
  constexpr int group_blocks = 1;      // NVFP4 group_size = 16
  constexpr int pack_factor = 8;       // 32 / 4
  constexpr int moe_block_size = m_block_size_8 ? 8 : (16 * thread_m_blocks);
  constexpr auto w_type_id = host::kFE2M1f.id();
  constexpr auto s_type_id = host::kFE4M3fn.id();

  extern __shared__ int4 sh[];

  const int2 counts = __ldg(reinterpret_cast<const int2*>(num_tokens_past_padded_ptr));
  const int num_tokens_past_padded = counts.x;
  const int inactive_prefix_blocks = counts.y;
  int parallel = num_tokens_past_padded / moe_block_size - inactive_prefix_blocks;
  if (parallel <= 0) {
    device::PDLWaitPrimary<true>();
    device::PDLTriggerSecondary<true>();
    return;
  }

  expert_ids_ptr += inactive_prefix_blocks;
  sorted_token_ids_ptr += inactive_prefix_blocks * moe_block_size;

  const int scales_expert_stride = prob_n * (prob_k / 16) / 16;
  const int k_tiles = prob_k / 16 / thread_k_blocks;
  const int n_tiles = prob_n / 16 / thread_n_blocks;
  const int iters = div_ceil(k_tiles * n_tiles * parallel, gridDim.x);

  int slice_row = (iters * blockIdx.x) % k_tiles;
  int slice_col_par = (iters * blockIdx.x) / k_tiles;
  int slice_col = slice_col_par;
  int slice_iters = 0;
  int slice_count = 0;
  int slice_idx = 0;

  int par_id = 0;
  int block_id = 0;
  int64_t expert_id = 0;
  int old_expert_id = 0;
  int64_t B_expert_off = 0;
  scalar_t2 global_scale;

  int4* sh_block_sorted_ids_int4 = sh;
  int4* sh_rd_block_sorted_ids_int4 = sh_block_sorted_ids_int4 + moe_block_size / 4;
  int4* sh_block_topk_weights_int4 = sh_rd_block_sorted_ids_int4 + moe_block_size / 4;
  int4* sh_new = sh_block_topk_weights_int4 + moe_block_size / 2 + moe_block_size;
  int32_t* sh_block_sorted_ids = reinterpret_cast<int32_t*>(sh_block_sorted_ids_int4);
  int32_t* sh_rd_block_sorted_ids = reinterpret_cast<int32_t*>(sh_rd_block_sorted_ids_int4);

  int32_t block_num_valid_tokens = 0;
  int32_t active_m_blocks = 1;
  int32_t active_m_rows = 16;
  int32_t locks_off = 0;

  if (slice_col_par >= n_tiles) {
    slice_col = slice_col_par % n_tiles;
    par_id = slice_col_par / n_tiles;
  }
  if (parallel * n_tiles >= static_cast<int>(gridDim.x)) {
    locks_off = blockIdx.x;
  } else {
    locks_off = (iters * blockIdx.x) / k_tiles - 1;
  }

  const int prob_m_top_k = prob_m * top_k;

  auto read_moe_block_data = [&](int bid) {
    cp_async4_pred(
        sh_block_sorted_ids_int4 + threadIdx.x,
        reinterpret_cast<const int4*>(sorted_token_ids_ptr) + (bid * moe_block_size / 4 + threadIdx.x),
        threadIdx.x < moe_block_size / 4);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    if (threadIdx.x >= threads - 32) {
      constexpr int size_per_thread = div_ceil(moe_block_size, 32);
      const int lane_id = threadIdx.x - (threads - 32);
      int local_count = 0;
#pragma unroll
      for (int i = 0; i < size_per_thread; i++) {
        const int j = lane_id * size_per_thread + i;
        if (j < moe_block_size) {
          if (sh_block_sorted_ids[j] < prob_m_top_k) local_count++;
        }
      }
      const int total_valid = __reduce_add_sync(0xffffffff, local_count);
      if (lane_id == 0) reinterpret_cast<int*>(sh_new)[0] = total_valid;
    }

    if constexpr (!kDenseIn) {
      if (threadIdx.x < moe_block_size) {
        sh_rd_block_sorted_ids[threadIdx.x] = sh_block_sorted_ids[threadIdx.x] / top_k;
      }
    }
    __syncthreads();

    block_num_valid_tokens = reinterpret_cast<int*>(sh_new)[0];
    if constexpr (thread_m_blocks == 1) {
      active_m_blocks = 1;
      active_m_rows = moe_block_size;
    } else {
      active_m_blocks = max(1, (block_num_valid_tokens + 15) >> 4);
      active_m_rows = active_m_blocks * 16;
    }
    __syncthreads();
  };

  auto update_next_moe_block_data = [&]() {
    if (par_id >= parallel) return;
    old_expert_id = static_cast<int>(expert_id);
    block_id = par_id;
    expert_id = expert_ids_ptr[block_id];

    const uint16_t val = scale2_ptr[expert_id];
    global_scale = Dtype::num2num2(*reinterpret_cast<const scalar_t*>(&val));

    B_expert_off = expert_id * prob_n * prob_k / (pack_factor * 4);
    scales_ptr += (expert_id - old_expert_id) * scales_expert_stride;
    read_moe_block_data(block_id);
  };

  auto init_slice = [&]() {
    slice_iters = iters * (blockIdx.x + 1) - (k_tiles * slice_col_par + slice_row);
    if (slice_iters < 0 || slice_col_par >= n_tiles * parallel) slice_iters = 0;
    if (slice_iters == 0) return;
    if (slice_row + slice_iters > k_tiles) slice_iters = k_tiles - slice_row;
    slice_count = 1;
    slice_idx = 0;
    int col_first = iters * div_ceil(k_tiles * slice_col_par, iters);
    if (col_first <= k_tiles * (slice_col_par + 1)) {
      int col_off = col_first - k_tiles * slice_col_par;
      slice_count = div_ceil(k_tiles - col_off, iters);
      if (col_off > 0) slice_count++;
      int delta_first = iters * blockIdx.x - col_first;
      if (delta_first < 0 || (col_off == 0 && delta_first == 0))
        slice_idx = slice_count - 1;
      else {
        slice_idx = slice_count - 1 - delta_first / iters;
        if (col_off > 0) slice_idx--;
      }
    }
    if (parallel * n_tiles >= static_cast<int>(gridDim.x)) {
      if (slice_count > 1 && slice_idx == slice_count - 1) locks_off++;
    } else {
      locks_off++;
    }
    if (slice_col == n_tiles) {
      slice_col = 0;
      par_id++;
      update_next_moe_block_data();
    }
  };

  update_next_moe_block_data();
  init_slice();

  // A sizes/strides
  const int a_gl_stride = prob_k / 8;
  constexpr int a_sh_stride = 16 * thread_k_blocks / 8;
  constexpr int a_gl_rd_delta_o = 16 * thread_k_blocks / 8;
  const int a_gl_rd_delta_i = a_gl_stride * (threads / a_gl_rd_delta_o);
  constexpr int a_rows_per_iter = threads / a_gl_rd_delta_o;
  constexpr int a_sh_wr_delta = a_sh_stride * a_rows_per_iter;
  constexpr int a_sh_rd_delta_o = 2 * ((threads / 32) / (thread_n_blocks / 4));
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16;
  constexpr int a_sh_stage = a_sh_stride * (16 * thread_m_blocks);
  constexpr int a_sh_wr_iters = div_ceil(a_sh_stage, a_sh_wr_delta);

  // B sizes/strides
  const int b_gl_stride = 16 * prob_n / (pack_factor * 4);
  constexpr int b_sh_stride = ((thread_n_blocks * 16) * 16 / pack_factor) / 4;
  constexpr int b_sh_stride_threads = b_sh_stride;
  const int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
  const int b_gl_rd_delta_i = b_gl_stride * (threads / b_sh_stride_threads);
  constexpr int b_sh_wr_delta = threads;
  constexpr int b_sh_rd_delta = threads;
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;
  constexpr int b_sh_wr_iters = b_sh_stage / b_sh_wr_delta;

  // Scale sizes/strides (NVFP4: 8-bit E4M3, group_blocks == 1 < thread_k_blocks)
  const int s_gl_stride = prob_n / 16;
  constexpr int s_sh_stride = 16 * thread_n_blocks / 16;  // == thread_n_blocks
  constexpr int s_tb_groups = thread_k_blocks;
  constexpr int s_sh_stage = s_tb_groups * s_sh_stride;
  const int s_gl_rd_delta = s_gl_stride;
  constexpr int tb_k = 16 * thread_k_blocks;
  constexpr int k_iter_size = tb_k / b_sh_wr_iters;

  const int a_gl_rd_row = threadIdx.x / a_gl_rd_delta_o;
  int a_gl_rd_col = a_gl_rd_delta_o * slice_row + threadIdx.x % a_gl_rd_delta_o;
  const int a_sh_wr = a_sh_stride * a_gl_rd_row + (threadIdx.x % a_gl_rd_delta_o);
  int a_sh_rd = a_sh_stride * ((threadIdx.x % 32) % (16 / (m_block_size_8 ? 2 : 1))) +
                (threadIdx.x % 32) / (16 / (m_block_size_8 ? 2 : 1));
  a_sh_rd += 2 * ((threadIdx.x / 32) / (thread_n_blocks / 4));

  const int b_sh_wr = threadIdx.x;
  const int b_sh_rd = threadIdx.x;
  const int s_sh_wr = threadIdx.x;
  const bool s_sh_wr_pred = threadIdx.x < s_sh_stage;
  const int s_sh_rd = 8 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) + (threadIdx.x % 32) / 4;

  const int4* B_ptr[b_sh_wr_iters];
  int s_gl_rd = 0;

  auto reset_b_s_ptrs = [&]() {
    const int b_row_in_tile = threadIdx.x / b_sh_stride_threads;
    const int b_col = threadIdx.x % b_sh_stride_threads;
    int col_off_b;
    if constexpr (kFuseSwiGLU) {
      constexpr int b_half_sh = b_sh_stride / 2;
      const int b_half_gl = b_gl_stride / 2;
      col_off_b = (b_col < b_half_sh) ? (b_half_sh * slice_col + b_col)
                                      : (b_half_gl + b_half_sh * slice_col + (b_col - b_half_sh));
    } else {
      col_off_b = b_sh_stride * slice_col + b_col;
    }
    const int b_gl_rd = b_gl_stride * b_row_in_tile + b_gl_rd_delta_o * slice_row + col_off_b;
#pragma unroll
    for (int i = 0; i < b_sh_wr_iters; i++) {
      B_ptr[i] = B + b_gl_rd_delta_i * i + b_gl_rd;
    }

    const int s_grp = threadIdx.x / s_sh_stride;
    const int s_col = threadIdx.x % s_sh_stride;
    int col_off_s;
    if constexpr (kFuseSwiGLU) {
      constexpr int s_half_sh = s_sh_stride / 2;
      const int s_half_gl = s_gl_stride / 2;
      col_off_s = (s_col < s_half_sh) ? (s_half_sh * slice_col + s_col)
                                      : (s_half_gl + s_half_sh * slice_col + (s_col - s_half_sh));
    } else {
      col_off_s = s_sh_stride * slice_col + s_col;
    }
    s_gl_rd = s_gl_stride * (thread_k_blocks * slice_row + s_grp) + col_off_s;
  };
  reset_b_s_ptrs();

  auto transform_a = [&](int i) {
    int row = i / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ (row % 8);
  };
  int a_sh_wr_trans[a_sh_wr_iters];
#pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++) {
    a_sh_wr_trans[i] = transform_a(a_sh_wr_delta * i + a_sh_wr);
  }
  int a_sh_rd_trans[b_sh_wr_iters][thread_m_blocks];
#pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++) {
#pragma unroll
    for (int j = 0; j < thread_m_blocks; j++) {
      a_sh_rd_trans[i][j] = transform_a(a_sh_rd_delta_o * i + a_sh_rd_delta_i * j + a_sh_rd);
    }
  }

  constexpr int sh_red_size = (2 * thread_n_blocks + 1) * 16 * thread_m_blocks;
  constexpr int sh_b_size = stages * b_sh_stage;
  constexpr int sh_b_red_size = (sh_red_size > sh_b_size) ? sh_red_size : sh_b_size;
  constexpr int sh_s_size = stages * s_sh_stage;
  int4* sh_b = sh_new;
  int4* sh_red = sh_new;
  int4* sh_s = sh_new + sh_b_red_size;
  int4* sh_a = sh_s + sh_s_size;
  constexpr int shm_size_used = moe_block_size + sh_s_size + sh_b_red_size;
  const int sh_a_max_row = ((max_shared_mem - 1024) / 16 - shm_size_used) / (thread_k_blocks * 2);

  FragA frag_a[2][thread_m_blocks];
  I4 frag_b_quant[2][1];
  FragC frag_c[thread_m_blocks][4][2];
  FragS frag_s[2][4];

  auto zero_accums = [&]() {
#pragma unroll
    for (int i = 0; i < thread_m_blocks * 4 * 2 * 4; i++) {
      reinterpret_cast<float*>(frag_c)[i] = 0.0f;
    }
  };

  bool should_load_a = true;
  int max_num_stage_groups = max(((sh_a_max_row - moe_block_size) / moe_block_size + 1) / stages, 1);

  auto fetch_to_shared = [&](int pipe, int a_off, bool pred = true, int pipe_a = 0) {
    if (pred) {
      if (should_load_a) {
        int4* sh_a_stage = sh_a + moe_block_size * a_sh_stride * pipe_a;
#pragma unroll
        for (int i = 0; i < a_sh_wr_iters; i++) {
          const int row = a_rows_per_iter * i + a_gl_rd_row;
          int64_t src_row = 0;
          if constexpr (kDenseIn) {
            src_row = static_cast<int64_t>(block_id) * moe_block_size + row;
          } else {
            if (!m_block_size_8 || row < 8) src_row = sh_rd_block_sorted_ids[row];
          }
          const int64_t true_idx = src_row * a_gl_stride + a_gl_rd_col + a_gl_rd_delta_o * a_off;
          cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]], &A[true_idx], row < block_num_valid_tokens);
        }
      }

      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
#pragma unroll
      for (int i = 0; i < b_sh_wr_iters; i++) {
        cp_async4(&sh_b_stage[b_sh_wr_delta * i + b_sh_wr], B_ptr[i] + B_expert_off);
        B_ptr[i] += b_gl_rd_delta_o;
      }

      int4* sh_s_stage = sh_s + s_sh_stage * pipe;
      if (s_sh_wr_pred) {
        cp_async4(&sh_s_stage[s_sh_wr], &scales_ptr[s_gl_rd]);
      }
      s_gl_rd += s_gl_rd_delta * s_tb_groups;
    }
    cp_async_fence();
  };

  auto wait_for_stage = [&]() {
    cp_async_wait<stages - 2>();
    __syncthreads();
  };

  auto fetch_to_registers = [&](int k, int pipe, int pipe_a = 0) {
    int4* sh_a_stage = sh_a + moe_block_size * a_sh_stride * pipe_a;
#pragma unroll
    for (int i = 0; i < thread_m_blocks; i++) {
      ldsm_bf16<m_block_size_8 ? 2 : 4>(frag_a[k % 2][i], &sh_a_stage[a_sh_rd_trans[k % b_sh_wr_iters][i]]);
    }
    int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    frag_b_quant[k % 2][0] = *reinterpret_cast<I4*>(&sh_b_stage[b_sh_rd_delta * (k % b_sh_wr_iters) + b_sh_rd]);
  };

  auto fetch_scales_to_registers = [&](int k, int full_pipe) {
    const int pipe = full_pipe % stages;
    const int warp_id = threadIdx.x / 32;
    constexpr int n_warps = thread_n_blocks / 4;
    const int warp_row = warp_id / n_warps;
    const int cur_k = warp_row * 16 + k_iter_size * (k % b_sh_wr_iters);
    const int cur_group_id = cur_k / 16;
    int4* sh_s_stage = sh_s + s_sh_stage * pipe;
    reinterpret_cast<int2*>(&frag_s[k % 2])[0] =
        reinterpret_cast<int2*>(sh_s_stage)[s_sh_rd + cur_group_id * (2 * s_sh_stride)];
  };

  auto matmul = [&](int k) {
    const int k2 = k % 2;
    const int s_quant_0 = reinterpret_cast<int*>(frag_s[k2])[0];
    const int s_quant_1 = reinterpret_cast<int*>(frag_s[k2])[1];
    dequant_fp8_scales<scalar_t2, s_type_id>(s_quant_0, reinterpret_cast<scalar_t2*>(&frag_s[k2]));
    dequant_fp8_scales<scalar_t2, s_type_id>(s_quant_1, reinterpret_cast<scalar_t2*>(&frag_s[k2]) + 2);

#pragma unroll
    for (int j = 0; j < 4; j++) {
      FragB frag_b0, frag_b1;
      const int b_quant_1 = frag_b_quant[k2][0][j];
      const int b_quant_0 = b_quant_1 << 8;
      dequant<scalar_t2, w_type_id, true>(b_quant_0, reinterpret_cast<scalar_t2*>(&frag_b0));
      dequant<scalar_t2, w_type_id, true>(b_quant_1, reinterpret_cast<scalar_t2*>(&frag_b1));
      scale_bf16(frag_b0, frag_s[k2][j], 0);
      scale_bf16(frag_b1, frag_s[k2][j], 1);

#pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        if constexpr (m_block_size_8) {
          mma_trans_bf16(frag_a[k2][i], frag_b0, frag_b1, frag_c[i][j][0]);
        } else {
          mma_bf16(frag_a[k2][i], frag_b0, frag_c[i][j][0]);
          mma_bf16(frag_a[k2][i], frag_b1, frag_c[i][j][1]);
        }
      }
    }
  };

  auto thread_block_reduce = [&]() {
    constexpr int red_off = threads / b_sh_stride_threads / 2;
    if constexpr (red_off >= 1) {
      const int red_idx = threadIdx.x / b_sh_stride_threads;
      constexpr int red_sh_stride = b_sh_stride_threads * 4 * 2;
      constexpr int red_sh_delta = b_sh_stride_threads;
      const int red_sh_rd = red_sh_stride * red_idx + (threadIdx.x % b_sh_stride_threads);

#pragma unroll
      for (int m_block = 0; m_block < thread_m_blocks; m_block++) {
#pragma unroll
        for (int i = red_off; i > 0; i /= 2) {
          if (i <= red_idx && red_idx < 2 * i) {
#pragma unroll
            for (int j = 0; j < 4 * 2; j += (m_block_size_8 ? 2 : 1)) {
              const int red_sh_wr = red_sh_delta * j + (red_sh_rd - red_sh_stride * i);
              if (i < red_off) {
                float* c_rd = reinterpret_cast<float*>(&sh_red[red_sh_delta * j + red_sh_rd]);
                float* c_wr = reinterpret_cast<float*>(&sh_red[red_sh_wr]);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                  reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + j][k] += c_rd[k] + c_wr[k];
                }
              }
              sh_red[red_sh_wr] = reinterpret_cast<int4*>(&frag_c)[4 * 2 * m_block + j];
            }
          }
          __syncthreads();
        }
        if (red_idx == 0) {
#pragma unroll
          for (int i = 0; i < 4 * 2; i += (m_block_size_8 ? 2 : 1)) {
            float* c_rd = reinterpret_cast<float*>(&sh_red[red_sh_delta * i + red_sh_rd]);
#pragma unroll
            for (int j = 0; j < 4; j++) {
              reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + i][j] += c_rd[j];
            }
          }
        }
        __syncthreads();
      }
    }
  };

  auto global_reduce_fp32 = [&](bool first, bool last) {
    constexpr int tb_m = thread_m_blocks * 16;
    constexpr int tb_n = thread_n_blocks * 16;
    constexpr int c_size = tb_m * tb_n * sizeof(float) / 16;
    constexpr int active_threads = 32 * thread_n_blocks / 4;
    if (threadIdx.x >= active_threads) return;

    constexpr int num_floats = thread_m_blocks * 4 * 2 * 4;
    constexpr int th_size = num_floats * sizeof(float) / 16;
    const int c_cur_offset = locks_off * c_size;

    if (!first) {
      float* frag_c_ptr = reinterpret_cast<float*>(&frag_c);
#pragma unroll
      for (int k = 0; k < th_size; k++) {
        if constexpr (m_block_size_8) {
          if (k % 2) continue;
        } else {
          if (k / 8 * 16 + (threadIdx.x % 32) / 4 >= block_num_valid_tokens) continue;
        }
        sh_red[threadIdx.x] = C_tmp[c_cur_offset + active_threads * k + threadIdx.x];
        const float* sh_c_ptr = reinterpret_cast<const float*>(&sh_red[threadIdx.x]);
#pragma unroll
        for (int f = 0; f < 4; f++) {
          frag_c_ptr[k * 4 + f] += sh_c_ptr[f];
        }
      }
    }

    if (!last) {
      const int4* frag_c_ptr = reinterpret_cast<const int4*>(&frag_c);
#pragma unroll
      for (int k = 0; k < th_size; k++) {
        if constexpr (m_block_size_8) {
          if (k % 2) continue;
        } else {
          if (k / 8 * 16 + (threadIdx.x % 32) / 4 >= block_num_valid_tokens) continue;
        }
        C_tmp[c_cur_offset + active_threads * k + threadIdx.x] = frag_c_ptr[k];
      }
    }
  };

  auto write_result = [&]() {
    constexpr int c_sh_stride = 2 * thread_n_blocks + 1;
    int c_sh_wr;
    if constexpr (m_block_size_8) {
      c_sh_wr = (8 * c_sh_stride) * ((threadIdx.x % 32) % 4 * 2) + (threadIdx.x % 32) / 4;
      c_sh_wr += 64 * (threadIdx.x / 32);
    } else {
      c_sh_wr = (4 * c_sh_stride) * ((threadIdx.x % 32) / 4) + (threadIdx.x % 32) % 4;
      c_sh_wr += 32 * (threadIdx.x / 32);
    }

    auto write_elem = [&](int idx, float c0, float c1) {
      scalar_t2 res = Dtype::nums2num2(Dtype::float2num(c0), Dtype::float2num(c1));
      res = __hmul2(res, global_scale);
      if constexpr (m_block_size_8) {
        reinterpret_cast<scalar_t*>(sh_red)[idx] = res.x;
        reinterpret_cast<scalar_t*>(sh_red)[idx + 8 * c_sh_stride] = res.y;
      } else {
        reinterpret_cast<scalar_t2*>(sh_red)[idx] = res;
      }
    };

    if (threadIdx.x / 32 < thread_n_blocks / 4) {
#pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        if (thread_m_blocks == 1 || i < active_m_blocks) {
#pragma unroll
          for (int j = 0; j < 4; j++) {
            if constexpr (m_block_size_8) {
              const int wr = c_sh_wr + 16 * j;
              write_elem(wr, frag_c[i][j][0][0], frag_c[i][j][0][1]);
              write_elem(wr + 8, frag_c[i][j][0][2], frag_c[i][j][0][3]);
            } else {
              const int wr = c_sh_wr + 8 * j;
              write_elem(wr + (4 * c_sh_stride) * 0 + 0, frag_c[i][j][0][0], frag_c[i][j][0][1]);
              write_elem(wr + (4 * c_sh_stride) * 8 + 0, frag_c[i][j][0][2], frag_c[i][j][0][3]);
              write_elem(wr + (4 * c_sh_stride) * 0 + 4, frag_c[i][j][1][0], frag_c[i][j][1][1]);
              write_elem(wr + (4 * c_sh_stride) * 8 + 4, frag_c[i][j][1][2], frag_c[i][j][1][3]);
            }
          }
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    __syncthreads();

    if constexpr (kFuseSwiGLU) {
      // sh_red[r * c_sh_stride + 0..thread_n_blocks-1] == gate, [+ thread_n_blocks..] == up!
      constexpr int rows_per_step = threads / thread_n_blocks;
      const int r_init = threadIdx.x / thread_n_blocks;
      const int u = threadIdx.x % thread_n_blocks;
      const int c_out_stride = (prob_n / 2) / 8;
      for (int r = r_init; r < block_num_valid_tokens; r += rows_per_step) {
        const int4 g_u4 = sh_red[r * c_sh_stride + u];
        const int4 u_u4 = sh_red[r * c_sh_stride + thread_n_blocks + u];
        const bf16x2_t* gp = reinterpret_cast<const bf16x2_t*>(&g_u4);
        const bf16x2_t* up = reinterpret_cast<const bf16x2_t*>(&u_u4);
        int4 out_u4;
        bf16x2_t* op = reinterpret_cast<bf16x2_t*>(&out_u4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const fp32x2_t gf = __bfloat1622float2(gp[p]);
          const fp32x2_t uf = __bfloat1622float2(up[p]);
          const float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
          const float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
          op[p] = __float22bfloat162_rn(make_float2(y0, y1));
        }
        const int64_t dst_row = static_cast<int64_t>(block_id) * moe_block_size + r;
        C[dst_row * c_out_stride + slice_col * thread_n_blocks + u] = out_u4;
      }
    } else {
      constexpr int cols_int4 = 2 * thread_n_blocks;
      constexpr int rows_per_step = threads / cols_int4;
      const int r_init = threadIdx.x / cols_int4;
      const int u = threadIdx.x % cols_int4;
      const int c_gl_stride = prob_n / 8;
      for (int r = r_init; r < block_num_valid_tokens; r += rows_per_step) {
        const int64_t sorted_row = sh_block_sorted_ids[r];
        C[sorted_row * c_gl_stride + slice_col * cols_int4 + u] = sh_red[r * c_sh_stride + u];
      }
    }
    __syncthreads();
  };

  auto start_pipes = [&]() {
#pragma unroll
    for (int i = 0; i < stages - 1; i++) {
      fetch_to_shared(i, i, i < slice_iters, i);
    }
    zero_accums();
    wait_for_stage();
    fetch_to_registers(0, 0);
    fetch_scales_to_registers(0, 0);
    a_gl_rd_col += a_gl_rd_delta_o * (stages - 1);
  };

  device::PDLWaitPrimary<true>();

  if (slice_iters) {
    start_pipes();
  }

  while (slice_iters) {
    for (int stage_group_id = 0; stage_group_id < max_num_stage_groups; stage_group_id++) {
#pragma unroll
      for (int pipe = 0; pipe < stages;) {
#pragma unroll
        for (int k = 0; k < b_sh_wr_iters; k++) {
          const int idx_r = (pipe >= stages && stage_group_id == max_num_stage_groups - 1)
                                ? (pipe - stages)
                                : (pipe + stage_group_id * stages);
          fetch_to_registers(k + 1, pipe % stages, idx_r);
          fetch_scales_to_registers(k + 1, pipe);
          if (k == b_sh_wr_iters - 2) {
            const int idx_w = (pipe >= 1 && stage_group_id == max_num_stage_groups - 1)
                                  ? (pipe - 1)
                                  : (pipe + (stage_group_id + 1) * stages - 1);
            fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages, idx_w);
            pipe++;
            wait_for_stage();
          }
          matmul(k);
        }
        slice_iters--;
        if (slice_iters == 0) break;
      }
      a_gl_rd_col += a_gl_rd_delta_o * stages;
      if (slice_iters == 0) break;
    }

    if (slice_iters == 0) {
      cp_async_wait<0>();
      const bool last = (slice_idx == slice_count - 1);
      thread_block_reduce();

      if (slice_count > 1) {
        barrier_acquire(&locks[locks_off], slice_idx);
        global_reduce_fp32(slice_idx == 0, last);
        barrier_release(&locks[locks_off], last);
      }

      if (last) {
        write_result();
      }

      const int old_slice_row = slice_row;
      slice_row = 0;
      slice_col_par++;
      slice_col++;
      init_slice();

      if (slice_col == 0 || old_slice_row || prob_k > thread_k_blocks * 16 * stages * max_num_stage_groups) {
        should_load_a = true;
      } else {
        should_load_a = false;
      }

      if (slice_iters) {
        a_gl_rd_col = (threadIdx.x % a_gl_rd_delta_o);
        reset_b_s_ptrs();
        start_pipes();
      }
    }
  }
  device::PDLTriggerSecondary<true>();
}

inline int compute_cache_bytes(int thread_m_blocks, int thread_n, int thread_k) {
  const int tb_m = thread_m_blocks * 16;
  const int sh_meta = tb_m * 4 * 3;
  const int sh_a = 4 * (tb_m * thread_k) * 2;
  const int sh_b = 4 * (thread_k * thread_n / 8) * 4;
  const int sh_red = tb_m * (thread_n + 8) * 2;
  const int sh_s = 4 * (thread_k / 16) * thread_n * 2;
  return max(sh_b, sh_red) + sh_a + sh_s + sh_meta;
}

template <bool kFuseSwiGLU, bool kDenseIn>
inline void launch_muse_marlin(
    const void* A,
    const void* B,
    void* C,
    void* C_tmp,
    const void* scales,
    const void* global_scale,
    const void* sorted_token_ids,
    const void* expert_ids,
    const void* num_tokens_post_padded,
    void* workspace,
    int moe_block_size,
    int top_k,
    int prob_m,
    int prob_n,
    int prob_k,
    int blocks_per_sm_override,
    int config_id,
    DLDevice dl_dev) {
  const int dev = dl_dev.device_id;
  cudaStream_t stream = host::LaunchKernel::resolve_device(dl_dev);

  static int cached_dev = -1;
  static int cached_sms = 0;
  static int cached_max_smem = 0;
  if (dev != cached_dev) {
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, dev));
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&cached_max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    cached_dev = dev;
  }

  const int thread_m_blocks = (moe_block_size + 15) / 16;
  const bool m8 = (moe_block_size == 8);

  using KernelPtr = void (*)(
      const int4*, const int4*, int4*, int4*, const int4*, const uint16_t*,
      const int32_t*, const int32_t*, const int32_t*, int, int, int, int, int, int*, int);
  KernelPtr kernel = nullptr;
  int num_threads = 128;
  int thread_n = 128;
  int thread_k = 64;

  // config_id:
  //   0 = narrow-N / high-K small-batch (N=64 for w2, N=128 for fused w13; K=128)
  //   1 = balanced 128-thread (N=128, K=64)
  //   2 = wide 256-thread (N=256, K=64 for M>=2; or N=128, K=128 for M==1)
  if (thread_m_blocks == 1 && m8) {
    if constexpr (!kFuseSwiGLU) {
      if (config_id == 0) {
        kernel = MuseMarlinKernel<128, 1, 4, 8, true, false, kDenseIn>;
        num_threads = 128; thread_n = 64; thread_k = 128;
      } else if (config_id == 2) {
        kernel = MuseMarlinKernel<256, 1, 8, 8, true, false, kDenseIn>;
        num_threads = 256; thread_n = 128; thread_k = 128;
      } else if (config_id == 3) {
        kernel = MuseMarlinKernel<128, 1, 8, 8, true, false, kDenseIn>;
        num_threads = 128; thread_n = 128; thread_k = 128;
      } else {
        kernel = MuseMarlinKernel<128, 1, 8, 4, true, false, kDenseIn>;
        num_threads = 128; thread_n = 128; thread_k = 64;
      }
    } else {
      if (config_id == 3) {
        kernel = MuseMarlinKernel<128, 1, 8, 8, true, true, kDenseIn>;
        num_threads = 128; thread_n = 128; thread_k = 128;
      } else if (config_id == 0 || config_id == 2) {
        kernel = MuseMarlinKernel<256, 1, 8, 8, true, true, kDenseIn>;
        num_threads = 256; thread_n = 128; thread_k = 128;
      } else {
        kernel = MuseMarlinKernel<128, 1, 8, 4, true, true, kDenseIn>;
        num_threads = 128; thread_n = 128; thread_k = 64;
      }
    }
  } else if (thread_m_blocks == 1) {
    if constexpr (!kFuseSwiGLU) {
      if (config_id == 0) {
        kernel = MuseMarlinKernel<128, 1, 4, 8, false, false, kDenseIn>;
        num_threads = 128; thread_n = 64; thread_k = 128;
      } else if (config_id == 2) {
        kernel = MuseMarlinKernel<256, 1, 8, 8, false, false, kDenseIn>;
        num_threads = 256; thread_n = 128; thread_k = 128;
      } else {
        kernel = MuseMarlinKernel<128, 1, 8, 4, false, false, kDenseIn>;
        num_threads = 128; thread_n = 128; thread_k = 64;
      }
    } else {
      if (config_id == 3) {
        kernel = MuseMarlinKernel<128, 1, 8, 8, false, true, kDenseIn>;
        num_threads = 128; thread_n = 128; thread_k = 128;
      } else if (config_id == 2) {
        kernel = MuseMarlinKernel<256, 1, 8, 8, false, true, kDenseIn>;
        num_threads = 256; thread_n = 128; thread_k = 128;
      } else {
        kernel = MuseMarlinKernel<128, 1, 8, 4, false, true, kDenseIn>;
        num_threads = 128; thread_n = 128; thread_k = 64;
      }
    }
  } else if (thread_m_blocks == 2) {
    if (config_id == 2) {
      kernel = MuseMarlinKernel<256, 2, 16, 4, false, kFuseSwiGLU, kDenseIn>;
      num_threads = 256; thread_n = 256; thread_k = 64;
    } else {
      kernel = MuseMarlinKernel<128, 2, 8, 4, false, kFuseSwiGLU, kDenseIn>;
      num_threads = 128; thread_n = 128; thread_k = 64;
    }
  } else {
    host::RuntimeCheck(thread_m_blocks == 4, "Unsupported moe_block_size=", moe_block_size);
    if (config_id == 2) {
      kernel = MuseMarlinKernel<256, 4, 16, 4, false, kFuseSwiGLU, kDenseIn>;
      num_threads = 256; thread_n = 256; thread_k = 64;
    } else {
      kernel = MuseMarlinKernel<128, 4, 8, 4, false, kFuseSwiGLU, kDenseIn>;
      num_threads = 128; thread_n = 128; thread_k = 64;
    }
  }

  const int req_smem = compute_cache_bytes(thread_m_blocks, thread_n, thread_k) + 1536;
  int max_bps = std::min(4, cached_max_smem / req_smem);
  if (num_threads == 256) max_bps = std::min(max_bps, 2);
  max_bps = std::max(max_bps, 1);

  int bps = (blocks_per_sm_override > 0) ? std::min(blocks_per_sm_override, max_bps) : max_bps;
  int smem = cached_max_smem;
  if (bps > 1) smem = cached_max_smem / bps - 1024;

  host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const int blocks = cached_sms * bps;
  host::LaunchKernel(blocks, num_threads, dl_dev, smem).enable_pdl(true)(
      kernel,
      static_cast<const int4*>(A),
      static_cast<const int4*>(B),
      static_cast<int4*>(C),
      static_cast<int4*>(C_tmp),
      static_cast<const int4*>(scales),
      static_cast<const uint16_t*>(global_scale),
      static_cast<const int32_t*>(sorted_token_ids),
      static_cast<const int32_t*>(expert_ids),
      static_cast<const int32_t*>(num_tokens_post_padded),
      top_k,
      prob_k / 16,
      prob_m,
      prob_n,
      prob_k,
      static_cast<int*>(workspace),
      smem);
}

template <int kLocalExperts = 32>
__global__ void __launch_bounds__(256) moe_route_align_dual_local32_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ local_start_ptr,
    int32_t* __restrict__ local_ids_out,
    int32_t* __restrict__ sorted_cold,
    int32_t* __restrict__ experts_cold,
    int32_t* __restrict__ n_pad_cold,
    int32_t* __restrict__ sorted_hot,
    int32_t* __restrict__ experts_hot,
    int32_t* __restrict__ n_pad_hot,
    int numel,
    int bsm_cold,
    int bsm_hot,
    int hot_thresh,
    int max_pad_cold,
    int max_pad_hot) {
  __shared__ int counts[kLocalExperts];
  __shared__ int base_pos[kLocalExperts];
  __shared__ bool is_hot[kLocalExperts];
  __shared__ int cursors[kLocalExperts];

  const int tid = threadIdx.x;
  if (tid < kLocalExperts) counts[tid] = 0;

  const int4 fill4 = make_int4(numel, numel, numel, numel);
  int4* sc4 = reinterpret_cast<int4*>(sorted_cold);
  for (int i = tid; i < max_pad_cold / 4; i += 256) sc4[i] = fill4;
  int4* sh4 = reinterpret_cast<int4*>(sorted_hot);
  for (int i = tid; i < max_pad_hot / 4; i += 256) sh4[i] = fill4;
  __syncthreads();

  const int local_start = __ldg(local_start_ptr);

  if (numel <= 4096) {
    int item_lid[16];
    int item_rank[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int idx = tid + r * 256;
      if (idx < numel) {
        const int gid = topk_ids[idx];
        const uint32_t rel = static_cast<uint32_t>(gid - local_start);
        const int lid = (rel < static_cast<uint32_t>(kLocalExperts)) ? static_cast<int>(rel) : -1;
        local_ids_out[idx] = lid;
        item_lid[r] = lid;
        item_rank[r] = (lid >= 0) ? atomicAdd(&counts[lid], 1) : -1;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int sum_cold = 0;
      int sum_hot = 0;
#pragma unroll
      for (int e = 0; e < kLocalExperts; ++e) {
        const int c = counts[e];
        const bool hot = (c > hot_thresh);
        is_hot[e] = hot;
        if (c == 0) {
          base_pos[e] = 0;
        } else if (hot) {
          base_pos[e] = sum_hot;
          const int pad_c = ((c + bsm_hot - 1) / bsm_hot) * bsm_hot;
          for (int blk = sum_hot / bsm_hot; blk < (sum_hot + pad_c) / bsm_hot; ++blk) {
            experts_hot[blk] = e;
          }
          sum_hot += pad_c;
        } else {
          base_pos[e] = sum_cold;
          const int pad_c = ((c + bsm_cold - 1) / bsm_cold) * bsm_cold;
          for (int blk = sum_cold / bsm_cold; blk < (sum_cold + pad_c) / bsm_cold; ++blk) {
            experts_cold[blk] = e;
          }
          sum_cold += pad_c;
        }
      }
      *reinterpret_cast<int2*>(n_pad_cold) = make_int2(sum_cold, 0);
      *reinterpret_cast<int2*>(n_pad_hot) = make_int2(sum_hot, 0);
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int idx = tid + r * 256;
      if (idx < numel) {
        const int lid = item_lid[r];
        if (lid >= 0) {
          const int pos = base_pos[lid] + item_rank[r];
          if (is_hot[lid]) {
            sorted_hot[pos] = idx;
          } else {
            sorted_cold[pos] = idx;
          }
        }
      }
    }
  } else {
    for (int idx = tid; idx < numel; idx += 256) {
      const int gid = topk_ids[idx];
      const uint32_t rel = static_cast<uint32_t>(gid - local_start);
      const int lid = (rel < static_cast<uint32_t>(kLocalExperts)) ? static_cast<int>(rel) : -1;
      local_ids_out[idx] = lid;
      if (lid >= 0) atomicAdd(&counts[lid], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int sum_cold = 0;
      int sum_hot = 0;
      for (int e = 0; e < kLocalExperts; ++e) {
        const int c = counts[e];
        const bool hot = (c > hot_thresh);
        is_hot[e] = hot;
        if (c == 0) {
          cursors[e] = 0;
        } else if (hot) {
          cursors[e] = sum_hot;
          const int pad_c = ((c + bsm_hot - 1) / bsm_hot) * bsm_hot;
          for (int blk = sum_hot / bsm_hot; blk < (sum_hot + pad_c) / bsm_hot; ++blk) {
            experts_hot[blk] = e;
          }
          sum_hot += pad_c;
        } else {
          cursors[e] = sum_cold;
          const int pad_c = ((c + bsm_cold - 1) / bsm_cold) * bsm_cold;
          for (int blk = sum_cold / bsm_cold; blk < (sum_cold + pad_c) / bsm_cold; ++blk) {
            experts_cold[blk] = e;
          }
          sum_cold += pad_c;
        }
      }
      *reinterpret_cast<int2*>(n_pad_cold) = make_int2(sum_cold, 0);
      *reinterpret_cast<int2*>(n_pad_hot) = make_int2(sum_hot, 0);
    }
    __syncthreads();
    for (int idx = tid; idx < numel; idx += 256) {
      const int lid = local_ids_out[idx];
      if (lid >= 0) {
        const int pos = atomicAdd(&cursors[lid], 1);
        if (is_hot[lid]) {
          sorted_hot[pos] = idx;
        } else {
          sorted_cold[pos] = idx;
        }
      }
    }
  }
}

}  // namespace muse_marlin_moe

struct MuseHopperMarlinMoeOps {
  using TensorView = tvm::ffi::TensorView;

  static void moe_route_align_dual_local32(
      TensorView topk_ids,
      TensorView local_start,
      TensorView local_ids_out,
      TensorView sorted_cold,
      TensorView experts_cold,
      TensorView n_pad_cold,
      TensorView sorted_hot,
      TensorView experts_hot,
      TensorView n_pad_hot,
      int64_t bsm_cold,
      int64_t bsm_hot,
      int64_t hot_thresh) {
    const int numel = static_cast<int>(topk_ids.size(0) * topk_ids.size(1));
    if (numel == 0) return;
    host::LaunchKernel(1, 256, topk_ids.device())(
        muse_marlin_moe::moe_route_align_dual_local32_kernel<32>,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<const int32_t*>(local_start.data_ptr()),
        static_cast<int32_t*>(local_ids_out.data_ptr()),
        static_cast<int32_t*>(sorted_cold.data_ptr()),
        static_cast<int32_t*>(experts_cold.data_ptr()),
        static_cast<int32_t*>(n_pad_cold.data_ptr()),
        static_cast<int32_t*>(sorted_hot.data_ptr()),
        static_cast<int32_t*>(experts_hot.data_ptr()),
        static_cast<int32_t*>(n_pad_hot.data_ptr()),
        numel,
        static_cast<int>(bsm_cold),
        static_cast<int>(bsm_hot),
        static_cast<int>(hot_thresh),
        static_cast<int>(sorted_cold.size(0)),
        static_cast<int>(sorted_hot.size(0)));
  }

  static void fused_moe_marlin_w4a16(
      TensorView a,
      TensorView w13,
      TensorView w13_s,
      TensorView w13_gs,
      TensorView w2,
      TensorView w2_s,
      TensorView w2_gs,
      TensorView sorted_ids,
      TensorView expert_ids,
      TensorView num_tokens_padded,
      TensorView workspace,
      TensorView c_tmp,
      TensorView cache2_dense,
      TensorView y_out,
      int64_t moe_block_size,
      int64_t top_k,
      int64_t w13_bps,
      int64_t w13_cfg,
      int64_t w2_bps,
      int64_t w2_cfg) {
    const int prob_m = static_cast<int>(a.size(0));
    if (prob_m == 0) return;
    const int size_k = static_cast<int>(a.size(1));            // 4096
    const int inter_n = static_cast<int>(cache2_dense.size(1));  // 4096
    const int gemm1_n = inter_n * 2;                           // 8192
    auto dev = a.device();

    // 1. Fused GEMM1 (gate + up) + SwiGLU -> compact sequential cache2_dense!
    muse_marlin_moe::launch_muse_marlin<true, false>(
        a.data_ptr(),
        w13.data_ptr(),
        cache2_dense.data_ptr(),
        c_tmp.data_ptr(),
        w13_s.data_ptr(),
        w13_gs.data_ptr(),
        sorted_ids.data_ptr(),
        expert_ids.data_ptr(),
        num_tokens_padded.data_ptr(),
        workspace.data_ptr(),
        static_cast<int>(moe_block_size),
        static_cast<int>(top_k),
        prob_m,
        gemm1_n,
        size_k,
        static_cast<int>(w13_bps),
        static_cast<int>(w13_cfg),
        dev);

    // 2. GEMM2 reading compact L2-resident cache2_dense -> y_out [T*8, 4096]!
    muse_marlin_moe::launch_muse_marlin<false, true>(
        cache2_dense.data_ptr(),
        w2.data_ptr(),
        y_out.data_ptr(),
        c_tmp.data_ptr(),
        w2_s.data_ptr(),
        w2_gs.data_ptr(),
        sorted_ids.data_ptr(),
        expert_ids.data_ptr(),
        num_tokens_padded.data_ptr(),
        workspace.data_ptr(),
        static_cast<int>(moe_block_size),
        1,
        prob_m * static_cast<int>(top_k),
        size_k,
        inter_n,
        static_cast<int>(w2_bps),
        static_cast<int>(w2_cfg),
        dev);
  }
};

}  // namespace sglang
