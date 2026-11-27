#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
namespace sglang {
namespace muse_pf_push {
constexpr int64_t kVecElems = 8;
template <uint32_t kWorld>
struct StoreParams {
  const uint4* __restrict__ src;
  const int64_t* __restrict__ dsts;
  const int64_t* __restrict__ flags;
  int64_t slot_off;
  int64_t base_off;
  int64_t nvec;
  int64_t slot_flag_off;
};
template <uint32_t kWorld>
__global__ void push_store_kernel(const __grid_constant__ StoreParams<kWorld> params) {
  uint4* d[kWorld];
#pragma unroll
  for (uint32_t p = 0; p < kWorld; ++p) {
    d[p] = reinterpret_cast<uint4*>(params.dsts[p] + params.slot_off + params.base_off);
  }
  const int64_t per = (params.nvec + gridDim.x - 1) / gridDim.x;
  const int64_t b = static_cast<int64_t>(blockIdx.x) * per;
  const int64_t e = (b + per < params.nvec) ? (b + per) : params.nvec;
  const int o = static_cast<int>(blockIdx.x % kWorld);
  for (int64_t i = b + threadIdx.x; i < e; i += blockDim.x) {
    const uint4 v = params.src[i];
#pragma unroll
    for (int j = 0; j < (int)kWorld; ++j) d[(o + j) % kWorld][i] = v;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (uint32_t p = 0; p < kWorld; ++p) {
      atomicAdd(reinterpret_cast<unsigned long long*>(params.flags[p] + params.slot_flag_off), 1ULL);
    }
  }
}
template <uint32_t kWorld>
struct JoinStoreParams {
  const float* __restrict__ src;
  const int64_t* __restrict__ dsts;
  const int64_t* __restrict__ flags;
  int64_t slot_off;
  int64_t base_off;
  int64_t nvec;        // output uint4s = m * e / 4
  int64_t row_floats;  // e (fp32 per output row); src row stride is 2 * e
  int64_t slot_flag_off;
};
template <uint32_t kWorld>
__global__ void push_store_join_kernel(const __grid_constant__ JoinStoreParams<kWorld> params) {
  uint4* d[kWorld];
#pragma unroll
  for (uint32_t p = 0; p < kWorld; ++p) {
    d[p] = reinterpret_cast<uint4*>(params.dsts[p] + params.slot_off + params.base_off);
  }
  const int64_t per = (params.nvec + gridDim.x - 1) / gridDim.x;
  const int64_t b = static_cast<int64_t>(blockIdx.x) * per;
  const int64_t e = (b + per < params.nvec) ? (b + per) : params.nvec;
  const int o = static_cast<int>(blockIdx.x % kWorld);
  const int64_t quarters = params.row_floats / 4;
  for (int64_t i = b + threadIdx.x; i < e; i += blockDim.x) {
    const int64_t t = i / quarters;
    const int64_t j = i - t * quarters;
    const float* row = params.src + t * 2 * params.row_floats;
    const float4 h = *reinterpret_cast<const float4*>(row + 4 * j);
    const float4 l = *reinterpret_cast<const float4*>(row + params.row_floats + 4 * j);
    float4 s;
    s.x = h.x + l.x;
    s.y = h.y + l.y;
    s.z = h.z + l.z;
    s.w = h.w + l.w;
    uint4 v;
    __builtin_memcpy(&v, &s, sizeof(v));
#pragma unroll
    for (int j2 = 0; j2 < (int)kWorld; ++j2) d[(o + j2) % kWorld][i] = v;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (uint32_t p = 0; p < kWorld; ++p) {
      atomicAdd(reinterpret_cast<unsigned long long*>(params.flags[p] + params.slot_flag_off), 1ULL);
    }
  }
}
struct WaitParams {
  const int64_t* __restrict__ flags;
  int64_t* __restrict__ state;
  int64_t slot;
  int64_t total;
  int32_t my_rank;
};
__global__ void push_wait_kernel(const __grid_constant__ WaitParams params) {
  if (threadIdx.x == 0) {
    unsigned long long* f = reinterpret_cast<unsigned long long*>(
        params.flags[params.my_rank] + params.slot * 8);
    const unsigned long long target =
        static_cast<unsigned long long>(params.state[params.slot] + params.total);
    while (((volatile unsigned long long*)f)[0] < target) __nanosleep(200);
    __threadfence();
    params.state[params.slot] = static_cast<int64_t>(target);
  }
}
struct PublishParams {
  const int64_t* __restrict__ flags;
  int64_t cum_idx;
  int64_t per_idx;
  int64_t add;
  int32_t dst;
};
// CE-push publish: per destination copy; adds grid to dst's cumulative cell plus per-sender cell.
__global__ void push_publish_kernel(const __grid_constant__ PublishParams params) {
  if (threadIdx.x == 0) {
    unsigned long long* f = reinterpret_cast<unsigned long long*>(params.flags[params.dst]);
    atomicAdd(f + params.cum_idx, (unsigned long long)params.add);
    atomicAdd(f + params.per_idx, (unsigned long long)params.add);
  }
}
}
template <uint32_t kWorld>
struct MuseSparkPrefillPushGather {
  static void
  ce_publish(tvm::ffi::TensorView flags,
             int64_t slot, int64_t grid, int64_t dst, int64_t sender) {
    using namespace host;
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(flags);
    RuntimeCheck(slot == 0 || slot == 1, "two arena slots");
    RuntimeCheck(grid >= 1, "bad publish add");
    const muse_pf_push::PublishParams pp{
        .flags = static_cast<const int64_t*>(flags.data_ptr()),
        .cum_idx = slot,
        .per_idx = 2 + slot * kWorld + sender,
        .add = grid,
        .dst = static_cast<int32_t>(dst),
    };
    LaunchKernel(1, 32, device.unwrap())(muse_pf_push::push_publish_kernel, pp);
  }
  static void
  ce_wait(tvm::ffi::TensorView flags,
          tvm::ffi::TensorView state,
          int64_t slot, int64_t grid, int64_t rank) {
    using namespace host;
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(flags);
    TensorMatcher({2 + 2 * kWorld}).with_dtype<int64_t>().with_device(device).verify(state);
    // slot doubles as the per-sender cell (2 + slot*W + sender): cells 0/1 are cumulative (grid*W), others one grid.
    RuntimeCheck(slot >= 0 && slot < (int64_t)(2 + 2 * kWorld), "bad cell");
    RuntimeCheck(grid >= 1, "bad wait total");
    const muse_pf_push::WaitParams wp{
        .flags = static_cast<const int64_t*>(flags.data_ptr()),
        .state = static_cast<int64_t*>(state.data_ptr()),
        .slot = slot,
        .total = grid * (slot < 2 ? kWorld : 1),
        .my_rank = static_cast<int32_t>(rank),
    };
    LaunchKernel(1, 32, device.unwrap())(muse_pf_push::push_wait_kernel, wp);
  }
  static void
  run(tvm::ffi::TensorView local,
      tvm::ffi::TensorView dsts,
      tvm::ffi::TensorView flags,
      tvm::ffi::TensorView state,
      int64_t slot, int64_t grid, int64_t block, int64_t base_off,
      int64_t rank, int64_t slot_bytes) {
    using namespace host;
    auto M = SymbolicSize{"rows"};
    auto N = SymbolicSize{"cols"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).with_strides({N, 1}).verify(local);
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(dsts);
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(flags);
    TensorMatcher({2 + 2 * kWorld}).with_dtype<int64_t>().with_device(device).verify(state);
    const auto n = N.unwrap();
    RuntimeCheck((M.unwrap() * n) % muse_pf_push::kVecElems == 0,
                 "the gather moves 16 B vectors; pad n to a multiple of 8");
    const auto nvec = static_cast<int64_t>(M.unwrap() * n) / muse_pf_push::kVecElems;
    RuntimeCheck(grid >= 1 && block >= 32 && block <= 1024, "bad launch config");
    RuntimeCheck(slot == 0 || slot == 1, "two arena slots");
    const auto dev = device.unwrap();
    const muse_pf_push::StoreParams<kWorld> sp{
        .src = static_cast<const uint4*>(local.data_ptr()),
        .dsts = static_cast<const int64_t*>(dsts.data_ptr()),
        .flags = static_cast<const int64_t*>(flags.data_ptr()),
        .slot_off = slot * slot_bytes,
        .base_off = base_off,
        .nvec = nvec,
        .slot_flag_off = slot * 8,
    };
    LaunchKernel(static_cast<unsigned>(grid), static_cast<unsigned>(block), dev)(
        muse_pf_push::push_store_kernel<kWorld>, sp);
    const muse_pf_push::WaitParams wp{
        .flags = static_cast<const int64_t*>(flags.data_ptr()),
        .state = static_cast<int64_t*>(state.data_ptr()),
        .slot = slot,
        .total = grid * kWorld,
        .my_rank = static_cast<int32_t>(rank),
    };
    LaunchKernel(1, 32, dev)(muse_pf_push::push_wait_kernel, wp);
  }
  static void
  run_join(tvm::ffi::TensorView local_both,
           tvm::ffi::TensorView dsts,
           tvm::ffi::TensorView flags,
           tvm::ffi::TensorView state,
           int64_t slot, int64_t grid, int64_t block, int64_t base_off,
           int64_t rank, int64_t slot_bytes) {
    using namespace host;
    auto M = SymbolicSize{"rows"};
    auto TwoE = SymbolicSize{"both_cols"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({M, TwoE}).with_dtype<fp32_t>().with_device(device).with_strides({TwoE, 1}).verify(local_both);
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(dsts);
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(flags);
    TensorMatcher({2 + 2 * kWorld}).with_dtype<int64_t>().with_device(device).verify(state);
    RuntimeCheck(TwoE.unwrap() % 2 == 0, "both_cols must be 2 * expert cols");
    const auto e = TwoE.unwrap() / 2;
    RuntimeCheck(e % 4 == 0, "expert cols must be a multiple of 4, got ", e);
    const auto n = TwoE.unwrap();  // bf16 cols of the pushed view
    RuntimeCheck((M.unwrap() * n) % muse_pf_push::kVecElems == 0,
                 "the gather moves 16 B vectors; pad n to a multiple of 8");
    const auto nvec = static_cast<int64_t>(M.unwrap() * e) / 4;
    RuntimeCheck(grid >= 1 && block >= 32 && block <= 1024, "bad launch config");
    RuntimeCheck(slot == 0 || slot == 1, "two arena slots");
    const auto dev = device.unwrap();
    const muse_pf_push::JoinStoreParams<kWorld> jp{
        .src = static_cast<const float*>(local_both.data_ptr()),
        .dsts = static_cast<const int64_t*>(dsts.data_ptr()),
        .flags = static_cast<const int64_t*>(flags.data_ptr()),
        .slot_off = slot * slot_bytes,
        .base_off = base_off,
        .nvec = nvec,
        .row_floats = static_cast<int64_t>(e),
        .slot_flag_off = slot * 8,
    };
    LaunchKernel(static_cast<unsigned>(grid), static_cast<unsigned>(block), dev)(
        muse_pf_push::push_store_join_kernel<kWorld>, jp);
    const muse_pf_push::WaitParams wp{
        .flags = static_cast<const int64_t*>(flags.data_ptr()),
        .state = static_cast<int64_t*>(state.data_ptr()),
        .slot = slot,
        .total = grid * kWorld,
        .my_rank = static_cast<int32_t>(rank),
    };
    LaunchKernel(1, 32, dev)(muse_pf_push::push_wait_kernel, wp);
  }
};
}
