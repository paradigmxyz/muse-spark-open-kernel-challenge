#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/distributed/communicator.cuh>
#include <cstdint>
namespace sglang {
using device::distributed::PullWorkSpace;
using device::distributed::Semaphore;
using host::distributed::CommunicatorRef;
// D7 (T5): the stock pull-plane barrier with a globaltimer bound. A peer that never arrives sets *err; the boot self-test
// (trap = 0) reads err and votes NVLSRS off; serving (trap = 1) traps: a loud CUDA error, never silently stale rows.
template <uint32_t kWorldSize>
struct MuseBoundedBarrier {
  SGL_DEVICE MuseBoundedBarrier(Semaphore* const* sems, uint32_t rank, uint32_t num_arrives)
      : m_counter(0), m_rank(rank), m_sems(sems) {
    const auto counter = sems[rank][blockIdx.x].counter_ptr();
    m_counter = threadIdx.x == rank ? counter->inc(num_arrives * kWorldSize) : 0;
  }
  template <bool kFence>
  SGL_DEVICE void arrive(uint32_t n, uint64_t deadline, int* err, bool trap) const {
    if (const auto tx = threadIdx.x; tx < kWorldSize) {
      const auto sem = &m_sems[tx][blockIdx.x];
      const auto current = m_counter + n * kWorldSize;
      if constexpr (kFence) {
        sem->put_release();
      } else {
        sem->put_relaxed();
      }
      if (tx == m_rank) {
        while ((kFence ? sem->get_acquire() : sem->get_relaxed()) - current < kWorldSize) {
          uint64_t t;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
          if (t > deadline) {
            atomicOr(err, 1);
            if (trap) __trap();
            break;
          }
        }
      }
    }
  }
 private:
  uint32_t m_counter;
  uint32_t m_rank;
  Semaphore* const* m_sems;
};
template <uint32_t kWorldSize>
struct MuseRSRowsParams {
  void* __restrict__ output;
  int* err;
  uint64_t bound_ns;
  uint32_t trap;
  uint32_t num_vecs;
  uint32_t rank;
  PullWorkSpace<kWorldSize> ws;
};
template <typename T, uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void muse_rs_rows_mc_kernel(const __grid_constant__ MuseRSRowsParams<kWorldSize> params) {
  using namespace device;
  using vec_t = AlignedVector<packed_t<T>, 16 / (sizeof(T) * 2)>;
  const auto num_vecs = params.num_vecs;
  const auto mc = reinterpret_cast<vec_t*>(params.ws.mc_workspace) + params.rank * num_vecs;
  PDLWaitPrimary<kUsePDL>();
  uint64_t t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  const auto deadline = t0 + params.bound_ns;
  const auto barrier = MuseBoundedBarrier<kWorldSize>{params.ws.semaphores.data(), params.rank, 2};
  barrier.template arrive<false>(0, deadline, params.err, params.trap != 0);
  __syncthreads();
  const auto num_threads = blockDim.x * gridDim.x;
  for (auto vid = blockIdx.x * blockDim.x + threadIdx.x; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    ptx::ld_multimem_16B(vec, mc, vid);
    vec.store(params.output, vid);
  }
  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.template arrive<true>(1, deadline, params.err, params.trap != 0);
}
template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct MuseRSRowsKernel {
  static void run(const CommunicatorRef comm_ref, const tvm::ffi::TensorView out, int64_t rows, int64_t k,
                  const tvm::ffi::TensorView err, int64_t bound_ns, int64_t trap) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(out.IsContiguous() && is_type<T>(out.dtype()) && out.device().device_type == kDLCUDA);
    CHECK_HOST(rows > 0 && k > 0 && (k * static_cast<int64_t>(sizeof(T))) % 16 == 0) << rows << " x " << k;
    CHECK_HOST(out.numel() == rows * k) << out.numel() << " != " << rows << " x " << k;
    CHECK_HOST(reinterpret_cast<intptr_t>(out.data_ptr()) % 16 == 0);
    CHECK_HOST(err.numel() >= 1 && bound_ns > 0);
    const int64_t block_bytes = rows * k * static_cast<int64_t>(sizeof(T));
    const int64_t num_vecs = block_bytes / 16;
    CHECK_HOST(num_vecs * kWorldSize <= int64_t{0xffffffff}) << num_vecs;
    const auto& pull = comm.get_pull_obj();
    const auto ws = pull.get_workspace<kWorldSize>(block_bytes * kWorldSize);
    CHECK_HOST(ws.mc_workspace != nullptr) << "NVLSRS needs a pull plane with a multicast workspace";
    const auto params = MuseRSRowsParams<kWorldSize>{
        .output = out.data_ptr(),
        .err = static_cast<int*>(err.data_ptr()),
        .bound_ns = static_cast<uint64_t>(bound_ns),
        .trap = static_cast<uint32_t>(trap != 0),
        .num_vecs = static_cast<uint32_t>(num_vecs),
        .rank = pull.rank,
        .ws = ws,
    };
    LaunchKernel(comm.get_pull_multicast_blocks(), 512u, LaunchKernel::resolve_device(out.device()))
        .enable_pdl(kUsePDL)(muse_rs_rows_mc_kernel<T, kWorldSize, kUsePDL>, params);
  }
};
// D8 (T5) NVLSAG: exact all-gather of equal row blocks on the same pull plane and barrier (2 arrivals, the same grid as
// the RS, so the per-block semaphore counters stay paired). Each rank copies its block into its own slot, the fenced
// barrier publishes it, every rank pulls all W slots in rank order with the SAME per-block vector stride it wrote with,
// and a second barrier frees the slots. 16-byte copies only: dtype-agnostic and bitwise the NCCL all-gather.
// U1: strided copy with 8 independent 16 B loads in flight per thread (__ldcg: L2 only, as before); same v <-> thread map.
SGL_DEVICE void muse_copy8(uint4* __restrict__ dst, const uint4* __restrict__ src, uint32_t v, uint32_t step, uint32_t n) {
  for (; v + 7 * step < n; v += 8 * step) {
    uint4 x[8];
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) x[i] = __ldcg(src + v + i * step);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) dst[v + i * step] = x[i];
  }
  for (; v < n; v += step) dst[v] = __ldcg(src + v);
}
template <uint32_t kWorldSize>
struct MuseAGRowsParams {
  void* __restrict__ output;
  const void* __restrict__ input;
  int* err;
  uint64_t bound_ns;
  uint32_t trap;
  uint32_t num_vecs;
  uint32_t rank;
  PullWorkSpace<kWorldSize> ws;
};
template <uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void muse_ag_rows_kernel(const __grid_constant__ MuseAGRowsParams<kWorldSize> params) {
  using namespace device;
  const auto n = params.num_vecs;
  const auto in = static_cast<const uint4*>(params.input);
  const auto out = static_cast<uint4*>(params.output);
  const auto mine = reinterpret_cast<uint4*>(params.ws.workspaces[params.rank]);
  const auto first = blockIdx.x * blockDim.x + threadIdx.x;
  const auto step = blockDim.x * gridDim.x;
  PDLWaitPrimary<kUsePDL>();
  uint64_t t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  const auto deadline = t0 + params.bound_ns;
  const auto barrier = MuseBoundedBarrier<kWorldSize>{params.ws.semaphores.data(), params.rank, 2};
  muse_copy8(mine, in, first, step, n);
  __syncthreads();
  barrier.template arrive<true>(0, deadline, params.err, params.trap != 0);
  __syncthreads();
#pragma unroll 1
  for (uint32_t r = 0; r < kWorldSize; ++r) {
    const auto peer = reinterpret_cast<const uint4*>(params.ws.workspaces[r]);
    muse_copy8(out + r * n, peer, first, step, n);
  }
  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.template arrive<true>(1, deadline, params.err, params.trap != 0);
}
// K1 (T5): the same AG as 4 launches (phase 0, 2, 1, 2) so the copies run on a wide grid and the barrier on the stock one.
template <uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void muse_ag_wide_kernel(const __grid_constant__ MuseAGRowsParams<kWorldSize> params,
                                                              uint32_t phase) {
  const auto n = params.num_vecs;
  const auto in = static_cast<const uint4*>(params.input);
  const auto out = static_cast<uint4*>(params.output);
  const auto first = blockIdx.x * blockDim.x + threadIdx.x;
  const auto step = blockDim.x * gridDim.x;
  device::PDLWaitPrimary<kUsePDL>();
  if (phase == 0) {
    muse_copy8(reinterpret_cast<uint4*>(params.ws.workspaces[params.rank]), in, first, step, n);
    muse_copy8(out + params.rank * n, in, first, step, n);
  } else if (phase == 1 || phase >= 3) {  // E1a (T2): 1 = all peers, 3 = the low half of the ranks, 4 = the high half
#pragma unroll 1
    for (uint32_t r = 0; r < kWorldSize; ++r)
      if (r != params.rank && (phase == 1 || (r < kWorldSize / 2) == (phase == 3))) muse_copy8(out + r * n, reinterpret_cast<const uint4*>(params.ws.workspaces[r]), first, step, n);
  } else {
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const auto barrier = MuseBoundedBarrier<kWorldSize>{params.ws.semaphores.data(), params.rank, 1};
    __syncthreads();
    barrier.template arrive<true>(0, t0 + params.bound_ns, params.err, params.trap != 0);
  }
  device::PDLTriggerSecondary<kUsePDL>();
}
template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct MuseAGRowsKernel {  // T unused: the same template args as the RS (one JIT module)
  static void run(const CommunicatorRef comm_ref, const tvm::ffi::TensorView out, const tvm::ffi::TensorView in,
                  const tvm::ffi::TensorView err, int64_t bound_ns, int64_t trap, int64_t grid, int64_t split) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(grid <= 1024 && split >= 0 && split <= 2 && (split == 0 || grid > 0)) << split;
    CHECK_HOST(in.IsContiguous() && out.IsContiguous() && out.device().device_type == kDLCUDA);
    const int64_t bytes = in.numel() * (in.dtype().bits / 8);
    CHECK_HOST(bytes > 0 && bytes % 16 == 0 && out.numel() * (out.dtype().bits / 8) == bytes * kWorldSize) << bytes;
    CHECK_HOST(reinterpret_cast<intptr_t>(out.data_ptr()) % 16 == 0 && reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0);
    CHECK_HOST(err.numel() >= 1 && bound_ns > 0);
    const int64_t num_vecs = bytes / 16;
    CHECK_HOST(num_vecs * kWorldSize <= int64_t{0xffffffff}) << num_vecs;
    const auto& pull = comm.get_pull_obj();
    const auto params = MuseAGRowsParams<kWorldSize>{
        .output = out.data_ptr(),
        .input = in.data_ptr(),
        .err = static_cast<int*>(err.data_ptr()),
        .bound_ns = static_cast<uint64_t>(bound_ns),
        .trap = static_cast<uint32_t>(trap != 0),
        .num_vecs = static_cast<uint32_t>(num_vecs),
        .rank = pull.rank,
        .ws = pull.get_workspace<kWorldSize>(bytes),
    };
    if (grid <= 0) {
      LaunchKernel(comm.get_pull_multicast_blocks(), 512u, LaunchKernel::resolve_device(out.device()))
          .enable_pdl(kUsePDL)(muse_ag_rows_kernel<kWorldSize, kUsePDL>, params);
      return;
    }
    constexpr uint32_t kSeq[3][4] = {{0, 2, 1, 2}, {0, 2, 3, 9}, {4, 2, 9, 9}};  // E1a: split 0 = today, 1 = stage A, 2 = stage B
    for (const uint32_t ph : kSeq[split])  // split form: no PDL edge (its stages straddle a stream boundary)
      if (ph != 9)
        LaunchKernel(ph == 2 ? comm.get_pull_multicast_blocks() : static_cast<uint32_t>(grid), 512u,
                     LaunchKernel::resolve_device(out.device())).enable_pdl(kUsePDL && split == 0)(muse_ag_wide_kernel<kWorldSize, kUsePDL>, params, ph);
  }
};
}
