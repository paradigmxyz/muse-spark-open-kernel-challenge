// SPDX-License-Identifier: Apache-2.0
/**
 * \brief Hopper (SM90) NVLS PullPlane multicast top-k gather & speculative decision broadcast.
 *
 * 1. `topk_gather`: Fuses shard-local `(vals, local_ids)` offset + dtype conversion,
 *    NVSwitch `multimem.st` all-gather across TP ranks, exact tie-breaking global top-k
 *    (`torch.topk` semantics: descending float value, lowest global index on ties, including
 *    `+0.0 == -0.0`), and optional unary logit multiplier + tanh softcapping.
 * 2. `broadcast_pair`: Broadcasts `(accept_len [bs] int32, bonus [bs] int64)` from TP rank 0
 *    across the TP group in a single 1-CTA NVLS multicast round-trip.
 *
 * Both kernels synchronize exclusively via `device::distributed::McBarrier` on static
 * `CustomAllReduceV2` pull-plane symmetric buffers and are 100% CUDA-graph capture/replay safe.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sglang {
namespace dflash_topk_gather {

inline constexpr int kThreads = 256;
inline constexpr int32_t kPadPosTag = 0x40000000;

struct Cand {
  float val;
  int32_t id;
  int32_t src_pos;
};

__device__ __forceinline__ void st_multicast_relaxed_16B(void* mc_addr, const uint4& val) {
  asm volatile(
      "multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
      :
      : "l"(mc_addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
      : "memory");
}

__device__ __forceinline__ uint4 ld_peer_relaxed_16B(const void* addr) {
  uint4 val;
  asm volatile(
      "ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
      : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
      : "l"(addr)
      : "memory");
  return val;
}

__device__ __forceinline__ float load_val_as_f32(
    const void* ptr, int64_t idx, int val_dtype) {
  if (val_dtype == 0) {
    return static_cast<const float*>(ptr)[idx];
  } else if (val_dtype == 1) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
  } else {
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  }
}

__device__ __forceinline__ int32_t load_id_as_i32(
    const void* ptr, int64_t idx, bool id_is_i64) {
  if (id_is_i64) {
    return static_cast<int32_t>(static_cast<const int64_t*>(ptr)[idx]);
  }
  return static_cast<const int32_t*>(ptr)[idx];
}

__device__ __forceinline__ bool cand_better(const Cand& a, const Cand& b) {
  const bool a_real = a.src_pos < kPadPosTag;
  const bool b_real = b.src_pos < kPadPosTag;
  if (a_real != b_real) {
    return a_real;
  }
  const bool a_nan = (__float_as_uint(a.val) & 0x7fffffffU) > 0x7f800000U;
  const bool b_nan = (__float_as_uint(b.val) & 0x7fffffffU) > 0x7f800000U;
  if (a_nan != b_nan) {
    return a_nan;
  }
  if (a_nan && b_nan) {
    return a.src_pos < b.src_pos;
  }
  if (a.val > b.val) {
    return true;
  }
  if (a.val < b.val) {
    return false;
  }
  return a.src_pos < b.src_pos;
}

template <uint32_t kWorld, int kPow2>
__global__ void __launch_bounds__(kThreads) dflash_topk_gather_kernel(
    const void* __restrict__ vals_ptr,
    const void* __restrict__ ids_ptr,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    const uint8_t* __restrict__ local_ws,
    uint8_t* __restrict__ mc_ws,
    device::distributed::Semaphore* sem_local,
    device::distributed::Semaphore* sem_mc,
    int num_rows,
    int k,
    int32_t col_offset,
    int val_dtype,
    bool id_is_i64,
    bool apply_mul,
    float output_multiplier,
    bool apply_softcap,
    float softcap,
    uint32_t rank) {
  __shared__ Cand smem[kPow2];

  const int tid = threadIdx.x;
  const int bx = blockIdx.x;
  const int gstride = gridDim.x;
  const int k_pad = (k + 1) & ~1;
  const int pairs_per_rank = k_pad >> 1;
  const int total_cands = static_cast<int>(kWorld) * k_pad;
  const int total_pairs = total_cands >> 1;

  const auto barrier = device::distributed::McBarrier(sem_local, sem_mc, kWorld, 2);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  barrier.arrive_rel_acq(0);
  __syncthreads();

  for (int row = bx; row < num_rows; row += gstride) {
    const int64_t row_base = static_cast<int64_t>(row) * k;
    const size_t mc_row_rank_off =
        (static_cast<size_t>(row) * kWorld + rank) * static_cast<size_t>(pairs_per_rank) * 16;
    for (int p = tid; p < pairs_per_rank; p += kThreads) {
      const int j0 = 2 * p;
      const int j1 = j0 + 1;
      const float v0 = load_val_as_f32(vals_ptr, row_base + j0, val_dtype);
      const int32_t id0 = load_id_as_i32(ids_ptr, row_base + j0, id_is_i64) + col_offset;
      float v1 = -INFINITY;
      int32_t id1 = 0x7fffffff;
      if (j1 < k) {
        v1 = load_val_as_f32(vals_ptr, row_base + j1, val_dtype);
        id1 = load_id_as_i32(ids_ptr, row_base + j1, id_is_i64) + col_offset;
      }
      const uint4 u = make_uint4(
          __float_as_uint(v0),
          static_cast<uint32_t>(id0),
          __float_as_uint(v1),
          static_cast<uint32_t>(id1));
      st_multicast_relaxed_16B(mc_ws + mc_row_rank_off + static_cast<size_t>(p) * 16, u);
    }
  }

  __syncthreads();
  barrier.arrive_rel_acq(1);
  __syncthreads();

  for (int row = bx; row < num_rows; row += gstride) {
    const uint8_t* row_ws =
        local_ws + static_cast<size_t>(row) * static_cast<size_t>(total_pairs) * 16;
    for (int p = tid; p < (kPow2 >> 1); p += kThreads) {
      const int idx0 = 2 * p;
      const int idx1 = idx0 + 1;
      if (p < total_pairs) {
        const uint4 u = ld_peer_relaxed_16B(row_ws + static_cast<size_t>(p) * 16);
        const int col0 = idx0 % k_pad;
        const int col1 = idx1 % k_pad;
        smem[idx0] = Cand{
            __uint_as_float(u.x),
            static_cast<int32_t>(u.y),
            col0 < k ? idx0 : (kPadPosTag + idx0)};
        smem[idx1] = Cand{
            __uint_as_float(u.z),
            static_cast<int32_t>(u.w),
            col1 < k ? idx1 : (kPadPosTag + idx1)};
      } else {
        smem[idx0] = Cand{-INFINITY, 0x7fffffff, kPadPosTag + idx0};
        smem[idx1] = Cand{-INFINITY, 0x7fffffff, kPadPosTag + idx1};
      }
    }
    __syncthreads();

    for (int size = 2; size <= kPow2; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        for (int i = tid; i < (kPow2 >> 1); i += kThreads) {
          const int pos = 2 * i - (i & (stride - 1));
          const int partner = pos ^ stride;
          const bool want_better_first = ((pos & size) == 0);
          const Cand a = smem[pos];
          const Cand b = smem[partner];
          const bool a_beats_b = cand_better(a, b);
          if (want_better_first ? !a_beats_b : a_beats_b) {
            smem[pos] = b;
            smem[partner] = a;
          }
        }
        __syncthreads();
      }
    }

    const int64_t out_base = static_cast<int64_t>(row) * k;
    for (int j = tid; j < k; j += kThreads) {
      float v = smem[j].val;
      if (apply_mul) {
        v *= output_multiplier;
      }
      if (apply_softcap) {
        v = tanhf(v / softcap) * softcap;
      }
      out_vals[out_base + j] = v;
      out_ids[out_base + j] = static_cast<int64_t>(smem[j].id);
    }
    __syncthreads();
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <uint32_t kWorld>
__global__ void __launch_bounds__(kThreads) broadcast_pair_i32_i64_kernel(
    int32_t* __restrict__ accept_len,
    int64_t* __restrict__ bonus,
    int bs,
    const uint8_t* __restrict__ local_ws,
    uint8_t* __restrict__ mc_ws,
    uint32_t rank,
    device::distributed::Semaphore* sem_local,
    device::distributed::Semaphore* sem_mc) {
  const int tid = threadIdx.x;
  const auto barrier = device::distributed::McBarrier(sem_local, sem_mc, kWorld, 2);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  barrier.arrive_rel_acq(0);
  __syncthreads();

  if (rank == 0) {
    for (int i = tid; i < bs; i += kThreads) {
      const uint64_t b = static_cast<uint64_t>(bonus[i]);
      const uint32_t a = static_cast<uint32_t>(accept_len[i]);
      const uint4 u = make_uint4(
          static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32), a, 0u);
      st_multicast_relaxed_16B(mc_ws + static_cast<size_t>(i) * 16, u);
    }
  }

  __syncthreads();
  barrier.arrive_rel_acq(1);
  __syncthreads();

  if (rank != 0) {
    for (int i = tid; i < bs; i += kThreads) {
      const uint4 u = ld_peer_relaxed_16B(local_ws + static_cast<size_t>(i) * 16);
      const uint64_t b =
          static_cast<uint64_t>(u.x) | (static_cast<uint64_t>(u.y) << 32);
      bonus[i] = static_cast<int64_t>(b);
      accept_len[i] = static_cast<int32_t>(u.z);
    }
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <uint32_t kWorld>
__global__ void __launch_bounds__(kThreads) broadcast_commit_accept_kernel(
    int32_t* __restrict__ accept_len,
    int64_t* __restrict__ bonus,
    const int64_t* __restrict__ candidates,
    const void* __restrict__ prefix_lens,
    int64_t prefix_stride,
    bool prefix_is_i64,
    int32_t* __restrict__ commit_lens_out,
    int64_t* __restrict__ out_tokens_out,
    int64_t* __restrict__ new_seq_lens_out,
    int bs,
    int block_size,
    const uint8_t* __restrict__ local_ws,
    uint8_t* __restrict__ mc_ws,
    uint32_t rank,
    device::distributed::Semaphore* sem_local,
    device::distributed::Semaphore* sem_mc) {
  __shared__ int32_t smem_a[256];
  __shared__ int64_t smem_b[256];
  const int tid = threadIdx.x;
  const auto barrier = device::distributed::McBarrier(sem_local, sem_mc, kWorld, 2);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  barrier.arrive_rel_acq(0);
  __syncthreads();

  if (rank == 0) {
    for (int i = tid; i < bs; i += kThreads) {
      const uint64_t b = static_cast<uint64_t>(bonus[i]);
      const uint32_t a = static_cast<uint32_t>(accept_len[i]);
      const uint4 u = make_uint4(
          static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32), a, 0u);
      st_multicast_relaxed_16B(mc_ws + static_cast<size_t>(i) * 16, u);
    }
  }

  __syncthreads();
  barrier.arrive_rel_acq(1);
  __syncthreads();

  for (int i = tid; i < bs; i += kThreads) {
    int32_t a;
    int64_t b;
    if (rank == 0) {
      a = accept_len[i];
      b = bonus[i];
    } else {
      const uint4 u = ld_peer_relaxed_16B(local_ws + static_cast<size_t>(i) * 16);
      const uint64_t bu =
          static_cast<uint64_t>(u.x) | (static_cast<uint64_t>(u.y) << 32);
      a = static_cast<int32_t>(u.z);
      b = static_cast<int64_t>(bu);
      accept_len[i] = a;
      bonus[i] = b;
    }
    const int32_t cl = a + 1;
    commit_lens_out[i] = cl;
    const int64_t pref = prefix_is_i64
        ? static_cast<const int64_t*>(prefix_lens)[static_cast<int64_t>(i) * prefix_stride]
        : static_cast<int64_t>(
              static_cast<const int32_t*>(prefix_lens)[static_cast<int64_t>(i) * prefix_stride]);
    new_seq_lens_out[i] = pref + static_cast<int64_t>(cl);
    if (bs <= 256) {
      smem_a[i] = a;
      smem_b[i] = b;
    } else {
      const size_t base = static_cast<size_t>(i) * block_size;
      for (int col = 0; col < block_size; ++col) {
        int64_t tok = (col < block_size - 1) ? candidates[base + col + 1] : 0;
        if (col == a) {
          tok = b;
        }
        out_tokens_out[base + col] = tok;
      }
    }
  }

  if (bs <= 256) {
    __syncthreads();
    const int total = bs * block_size;
    for (int idx = tid; idx < total; idx += kThreads) {
      const int row = idx / block_size;
      const int col = idx - row * block_size;
      const int32_t a = smem_a[row];
      int64_t tok =
          (col < block_size - 1)
              ? candidates[static_cast<size_t>(row) * block_size + col + 1]
              : 0;
      if (col == a) {
        tok = smem_b[row];
      }
      out_tokens_out[idx] = tok;
    }
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <typename... KArgs, typename... Args>
inline void launch_pdl(
    void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g;
  cfg.blockDim = b;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  host::RuntimeDeviceCheck(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}

template <uint32_t kWorld, int kPow2>
inline void launch_topk_pow2(
    dim3 grid,
    cudaStream_t st,
    const void* vals_ptr,
    const void* ids_ptr,
    int64_t* out_ids,
    float* out_vals,
    const uint8_t* local_ws,
    uint8_t* mc_ws,
    device::distributed::Semaphore* sem_local,
    device::distributed::Semaphore* sem_mc,
    int num_rows,
    int k,
    int32_t col_offset,
    int val_dtype,
    bool id_is_i64,
    bool apply_mul,
    float output_multiplier,
    bool apply_softcap,
    float softcap,
    uint32_t rank) {
  launch_pdl(
      dflash_topk_gather_kernel<kWorld, kPow2>,
      grid,
      dim3(kThreads),
      0,
      st,
      vals_ptr,
      ids_ptr,
      out_ids,
      out_vals,
      local_ws,
      mc_ws,
      sem_local,
      sem_mc,
      num_rows,
      k,
      col_offset,
      val_dtype,
      id_is_i64,
      apply_mul,
      output_multiplier,
      apply_softcap,
      softcap,
      rank);
}

template <uint32_t kWorld>
inline void dispatch_topk_pow2(
    int total_cands,
    dim3 grid,
    cudaStream_t st,
    const void* vals_ptr,
    const void* ids_ptr,
    int64_t* out_ids,
    float* out_vals,
    const uint8_t* local_ws,
    uint8_t* mc_ws,
    device::distributed::Semaphore* sem_local,
    device::distributed::Semaphore* sem_mc,
    int num_rows,
    int k,
    int32_t col_offset,
    int val_dtype,
    bool id_is_i64,
    bool apply_mul,
    float output_multiplier,
    bool apply_softcap,
    float softcap,
    uint32_t rank) {
  if (total_cands <= 64) {
    launch_topk_pow2<kWorld, 64>(
        grid, st, vals_ptr, ids_ptr, out_ids, out_vals, local_ws, mc_ws,
        sem_local, sem_mc, num_rows, k, col_offset, val_dtype, id_is_i64,
        apply_mul, output_multiplier, apply_softcap, softcap, rank);
  } else if (total_cands <= 128) {
    launch_topk_pow2<kWorld, 128>(
        grid, st, vals_ptr, ids_ptr, out_ids, out_vals, local_ws, mc_ws,
        sem_local, sem_mc, num_rows, k, col_offset, val_dtype, id_is_i64,
        apply_mul, output_multiplier, apply_softcap, softcap, rank);
  } else if (total_cands <= 256) {
    launch_topk_pow2<kWorld, 256>(
        grid, st, vals_ptr, ids_ptr, out_ids, out_vals, local_ws, mc_ws,
        sem_local, sem_mc, num_rows, k, col_offset, val_dtype, id_is_i64,
        apply_mul, output_multiplier, apply_softcap, softcap, rank);
  } else if (total_cands <= 512) {
    launch_topk_pow2<kWorld, 512>(
        grid, st, vals_ptr, ids_ptr, out_ids, out_vals, local_ws, mc_ws,
        sem_local, sem_mc, num_rows, k, col_offset, val_dtype, id_is_i64,
        apply_mul, output_multiplier, apply_softcap, softcap, rank);
  } else if (total_cands <= 1024) {
    launch_topk_pow2<kWorld, 1024>(
        grid, st, vals_ptr, ids_ptr, out_ids, out_vals, local_ws, mc_ws,
        sem_local, sem_mc, num_rows, k, col_offset, val_dtype, id_is_i64,
        apply_mul, output_multiplier, apply_softcap, softcap, rank);
  } else {
    launch_topk_pow2<kWorld, 2048>(
        grid, st, vals_ptr, ids_ptr, out_ids, out_vals, local_ws, mc_ws,
        sem_local, sem_mc, num_rows, k, col_offset, val_dtype, id_is_i64,
        apply_mul, output_multiplier, apply_softcap, softcap, rank);
  }
}

}  // namespace dflash_topk_gather

struct MuseSparkDFlashTopk {
  static void topk_gather(
      const tvm::ffi::TensorView vals,
      const tvm::ffi::TensorView local_ids,
      const tvm::ffi::TensorView out_ids,
      const tvm::ffi::TensorView out_vals,
      int64_t col_offset,
      bool apply_mul,
      double output_multiplier,
      bool apply_softcap,
      double softcap,
      const host::distributed::CommunicatorRef comm_ref) {
    using namespace host;
    using namespace dflash_topk_gather;

    auto N_sym = SymbolicSize{"num_rows"};
    auto K_sym = SymbolicSize{"k"};
    auto val_dt = SymbolicDType{};
    val_dt.set_options<fp32_t, bf16_t, fp16_t>();
    auto id_dt = SymbolicDType{};
    id_dt.set_options<int32_t, int64_t>();
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({N_sym, K_sym}).with_dtype(val_dt).with_device(device_).verify(vals);
    TensorMatcher({N_sym, K_sym}).with_dtype(id_dt).with_device(device_).verify(local_ids);
    TensorMatcher({N_sym, K_sym}).with_dtype<int64_t>().with_device(device_).verify(out_ids);
    TensorMatcher({N_sym, K_sym}).with_dtype<fp32_t>().with_device(device_).verify(out_vals);

    const int num_rows = static_cast<int>(N_sym.unwrap());
    const int k = static_cast<int>(K_sym.unwrap());
    if (num_rows == 0 || k == 0) {
      return;
    }
    RuntimeCheck(k >= 1 && k <= 256, "dflash_topk_gather requires 1 <= k <= 256, got ", k);

    const auto& comm_obj = *comm_ref.get();
    RuntimeCheck(comm_obj.has_pull(), "dflash_topk_gather requires pull plane");
    const auto& pull = comm_obj.get_pull_obj();
    const uint32_t nb = comm_obj.get_pull_blocks();
    const int k_pad = (k + 1) & ~1;
    const int total_cands = static_cast<int>(pull.world_size) * k_pad;
    const int64_t req_bytes = static_cast<int64_t>(num_rows) * total_cands * 8;
    RuntimeCheck(
        nb > 0 && pull.mc_workspace != nullptr && pull.mc_semaphore != nullptr,
        "dflash_topk_gather requires active multicast pull workspace");
    RuntimeCheck(
        req_bytes <= pull.num_bytes,
        "dflash_topk_gather payload exceeds pull workspace: ",
        req_bytes,
        " > ",
        pull.num_bytes);
    RuntimeCheck(
        total_cands <= 2048,
        "dflash_topk_gather total_cands exceeds 2048: ",
        total_cands);

    const DLDataType vdt = val_dt.unwrap();
    int val_dtype = 0;
    if (vdt.code == kDLFloat && vdt.bits == 32) {
      val_dtype = 0;
    } else if (vdt.code == kDLBfloat && vdt.bits == 16) {
      val_dtype = 1;
    } else {
      val_dtype = 2;
    }
    const bool id_is_i64 = (id_dt.unwrap().bits == 64);

    cudaStream_t st = LaunchKernel::resolve_device(device_.unwrap());
    const uint32_t gblocks = std::min<uint32_t>(nb, static_cast<uint32_t>(num_rows));

    if (pull.world_size == 8) {
      dispatch_topk_pow2<8>(
          total_cands,
          dim3(gblocks),
          st,
          vals.data_ptr(),
          local_ids.data_ptr(),
          static_cast<int64_t*>(out_ids.data_ptr()),
          static_cast<float*>(out_vals.data_ptr()),
          pull.workspaces[pull.rank],
          pull.mc_workspace,
          pull.semaphores[pull.rank],
          pull.mc_semaphore,
          num_rows,
          k,
          static_cast<int32_t>(col_offset),
          val_dtype,
          id_is_i64,
          apply_mul,
          static_cast<float>(output_multiplier),
          apply_softcap,
          static_cast<float>(softcap),
          pull.rank);
    } else if (pull.world_size == 4) {
      dispatch_topk_pow2<4>(
          total_cands,
          dim3(gblocks),
          st,
          vals.data_ptr(),
          local_ids.data_ptr(),
          static_cast<int64_t*>(out_ids.data_ptr()),
          static_cast<float*>(out_vals.data_ptr()),
          pull.workspaces[pull.rank],
          pull.mc_workspace,
          pull.semaphores[pull.rank],
          pull.mc_semaphore,
          num_rows,
          k,
          static_cast<int32_t>(col_offset),
          val_dtype,
          id_is_i64,
          apply_mul,
          static_cast<float>(output_multiplier),
          apply_softcap,
          static_cast<float>(softcap),
          pull.rank);
    } else {
      RuntimeCheck(false, "Unsupported world_size=", pull.world_size);
    }
  }

  static void broadcast_pair(
      const tvm::ffi::TensorView accept_len,
      const tvm::ffi::TensorView bonus,
      const host::distributed::CommunicatorRef comm_ref) {
    using namespace host;
    using namespace dflash_topk_gather;

    auto B_sym = SymbolicSize{"bs"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({B_sym}).with_dtype<int32_t>().with_device(device_).verify(accept_len);
    TensorMatcher({B_sym}).with_dtype<int64_t>().with_device(device_).verify(bonus);

    const int bs = static_cast<int>(B_sym.unwrap());
    if (bs == 0) {
      return;
    }

    const auto& comm_obj = *comm_ref.get();
    RuntimeCheck(comm_obj.has_pull(), "broadcast_pair requires pull plane");
    const auto& pull = comm_obj.get_pull_obj();
    const uint32_t nb = std::min<uint32_t>(
        comm_obj.get_pull_blocks(), comm_obj.get_pull_multicast_blocks());
    const int64_t req_bytes = static_cast<int64_t>(bs) * 16;
    RuntimeCheck(
        nb > 0 && pull.mc_workspace != nullptr && pull.mc_semaphore != nullptr &&
            req_bytes <= pull.num_bytes,
        "broadcast_pair pull workspace insufficient");

    cudaStream_t st = LaunchKernel::resolve_device(device_.unwrap());
    if (pull.world_size == 8) {
      launch_pdl(
          broadcast_pair_i32_i64_kernel<8>,
          dim3(1u),
          dim3(kThreads),
          0,
          st,
          static_cast<int32_t*>(accept_len.data_ptr()),
          static_cast<int64_t*>(bonus.data_ptr()),
          bs,
          pull.workspaces[pull.rank],
          pull.mc_workspace,
          pull.rank,
          pull.semaphores[pull.rank],
          pull.mc_semaphore);
    } else if (pull.world_size == 4) {
      launch_pdl(
          broadcast_pair_i32_i64_kernel<4>,
          dim3(1u),
          dim3(kThreads),
          0,
          st,
          static_cast<int32_t*>(accept_len.data_ptr()),
          static_cast<int64_t*>(bonus.data_ptr()),
          bs,
          pull.workspaces[pull.rank],
          pull.mc_workspace,
          pull.rank,
          pull.semaphores[pull.rank],
          pull.mc_semaphore);
    } else {
      RuntimeCheck(false, "Unsupported world_size=", pull.world_size);
    }
  }

  static void broadcast_commit_accept(
      const tvm::ffi::TensorView accept_len,
      const tvm::ffi::TensorView bonus,
      const tvm::ffi::TensorView candidates,
      const tvm::ffi::TensorView prefix_lens,
      const tvm::ffi::TensorView commit_lens_out,
      const tvm::ffi::TensorView out_tokens_out,
      const tvm::ffi::TensorView new_seq_lens_out,
      const host::distributed::CommunicatorRef comm_ref) {
    using namespace host;
    using namespace dflash_topk_gather;

    auto B_sym = SymbolicSize{"bs"};
    auto W_sym = SymbolicSize{"block_size"};
    auto pref_stride_sym = SymbolicSize{"prefix_stride"};
    auto pref_dtype_ = SymbolicDType{};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({B_sym}).with_dtype<int32_t>().with_device(device_).verify(accept_len);
    TensorMatcher({B_sym}).with_dtype<int64_t>().with_device(device_).verify(bonus);
    TensorMatcher({B_sym, W_sym})
        .with_dtype<int64_t>()
        .with_device(device_)
        .verify(candidates);
    TensorMatcher({B_sym})
        .with_strides({pref_stride_sym})
        .with_dtype<int32_t, int64_t>(pref_dtype_)
        .with_device(device_)
        .verify(prefix_lens);
    TensorMatcher({B_sym})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(commit_lens_out);
    TensorMatcher({B_sym, W_sym})
        .with_dtype<int64_t>()
        .with_device(device_)
        .verify(out_tokens_out);
    TensorMatcher({B_sym})
        .with_dtype<int64_t>()
        .with_device(device_)
        .verify(new_seq_lens_out);

    const int bs = static_cast<int>(B_sym.unwrap());
    const int block_size = static_cast<int>(W_sym.unwrap());
    if (bs == 0 || block_size <= 0) {
      return;
    }
    const int64_t pref_stride = pref_stride_sym.unwrap();
    const bool pref_is_i64 = is_type<int64_t>(pref_dtype_.unwrap());

    const auto& comm_obj = *comm_ref.get();
    RuntimeCheck(comm_obj.has_pull(), "broadcast_commit_accept requires pull plane");
    const auto& pull = comm_obj.get_pull_obj();
    const uint32_t nb = std::min<uint32_t>(
        comm_obj.get_pull_blocks(), comm_obj.get_pull_multicast_blocks());
    const int64_t req_bytes = static_cast<int64_t>(bs) * 16;
    RuntimeCheck(
        nb > 0 && pull.mc_workspace != nullptr && pull.mc_semaphore != nullptr &&
            req_bytes <= pull.num_bytes,
        "broadcast_commit_accept pull workspace insufficient");

    cudaStream_t st = LaunchKernel::resolve_device(device_.unwrap());
    if (pull.world_size == 8) {
      launch_pdl(
          broadcast_commit_accept_kernel<8>,
          dim3(1u),
          dim3(kThreads),
          0,
          st,
          static_cast<int32_t*>(accept_len.data_ptr()),
          static_cast<int64_t*>(bonus.data_ptr()),
          static_cast<const int64_t*>(candidates.data_ptr()),
          prefix_lens.data_ptr(),
          pref_stride,
          pref_is_i64,
          static_cast<int32_t*>(commit_lens_out.data_ptr()),
          static_cast<int64_t*>(out_tokens_out.data_ptr()),
          static_cast<int64_t*>(new_seq_lens_out.data_ptr()),
          bs,
          block_size,
          pull.workspaces[pull.rank],
          pull.mc_workspace,
          pull.rank,
          pull.semaphores[pull.rank],
          pull.mc_semaphore);
    } else if (pull.world_size == 4) {
      launch_pdl(
          broadcast_commit_accept_kernel<4>,
          dim3(1u),
          dim3(kThreads),
          0,
          st,
          static_cast<int32_t*>(accept_len.data_ptr()),
          static_cast<int64_t*>(bonus.data_ptr()),
          static_cast<const int64_t*>(candidates.data_ptr()),
          prefix_lens.data_ptr(),
          pref_stride,
          pref_is_i64,
          static_cast<int32_t*>(commit_lens_out.data_ptr()),
          static_cast<int64_t*>(out_tokens_out.data_ptr()),
          static_cast<int64_t*>(new_seq_lens_out.data_ptr()),
          bs,
          block_size,
          pull.workspaces[pull.rank],
          pull.mc_workspace,
          pull.rank,
          pull.semaphores[pull.rank],
          pull.mc_semaphore);
    } else {
      RuntimeCheck(false, "Unsupported world_size=", pull.world_size);
    }
  }
};

}  // namespace sglang
