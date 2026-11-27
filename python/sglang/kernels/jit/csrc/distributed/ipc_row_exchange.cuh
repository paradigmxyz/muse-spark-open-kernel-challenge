#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/distributed/ptx.cuh>

namespace sglang {

namespace device::ipc_row_exchange {

constexpr int kThreads = 512, kMaxWorld = 8, kMaxTopK = 32;
constexpr uint32_t kWarps = kThreads / 32, kUnroll = 4;

struct Sync {
  uint32_t* peer_flags[kMaxWorld];
  uint32_t* counters;
  uint32_t rank, world;
};

SGL_DEVICE uint32_t now_ns() {
  uint32_t t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t));
  return t;
}

constexpr uint32_t kCallArrivals = 1u << 12;

/// Up to kDirectCTAs CTAs, every CTA publishes its peer stores with a release add to its rank's count in each peer:
/// 1, and CTA 0 the rest of kCallArrivals; CTA 0's first warp then waits. In larger grids an arrival counter finds the
/// last CTA, which adds all of kCallArrivals and waits. Either way each peer's count reaches one more call's. Lane r
/// adds to and waits for rank r.
constexpr uint32_t kDirectCTAs = 128;

SGL_DEVICE void signal_and_wait(const Sync& s, const uint32_t* opened = nullptr) {
  __syncthreads();
  uint32_t add = kCallArrivals;
  if (gridDim.x <= kDirectCTAs) {
    if (threadIdx.x >= 32) return;
    add = blockIdx.x != 0 ? 1 : kCallArrivals - gridDim.x + 1;
  } else {
    __shared__ bool last;
    if (threadIdx.x == 0) {
      ptx::fence_release_sys();
      last = ptx::atomic_add_acq_rel_gpu(&s.counters[1], 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    if (threadIdx.x == 0) s.counters[1] = 0;
  }
  const uint32_t lane = threadIdx.x, w = s.world;
  if (opened && add != 1) {
    const uint32_t took = __shfl_sync(~0u, now_ns() - opened[2], 0);
    if (lane < w) s.peer_flags[lane][w + s.rank] = took;  // the release add below publishes it
  }
  if (lane < w)
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" ::"l"(s.peer_flags[lane] + s.rank), "r"(add) : "memory");
  if (add == 1) return;
  const uint32_t total = s.counters[0] + kCallArrivals;
  __syncwarp();
  if (lane == 0) s.counters[0] = total;
  if (lane < w) {
    const uint32_t* own = s.peer_flags[s.rank] + lane;
    while (int(ptx::load_acquire_sys(own) - total) < 0) {
    }
  }
  __syncwarp();
  if (lane == 0) s.counters[2] = now_ns();
}

template <class Params>
SGL_DEVICE uint32_t route_ranks(const Params& p, uint32_t g, uint32_t lane) {
  uint32_t bit = 0;
  if (lane < p.top_k) {
    const int e = p.ids[uint64_t(g) * p.top_k + lane];
    if (e >= 0 && uint32_t(e) < p.num_experts) bit = 1u << p.dest[e];
  }
  return __reduce_or_sync(~0u, bit);
}

struct GatherParams {
  const uint4* __restrict__ x;
  const int* __restrict__ ids;
  const int* __restrict__ dest;
  uint4* peer_out[kMaxWorld];
  uint32_t* __restrict__ ranks_out;
  Sync sync;
  const uint32_t* opened;
  uint32_t rows, row_vecs, top_k, num_experts;
};

constexpr uint32_t kChunkVecs = 32 * kUnroll;

SGL_DEVICE uint32_t chunks_of(uint32_t row_vecs) {
  return (row_vecs + kChunkVecs - 1) / kChunkVecs;
}

SGL_DEVICE void load_vecs(uint4 (&vals)[kUnroll], const uint4* src, uint32_t v0, uint32_t end) {
  for (uint32_t u = 0; u < kUnroll; ++u)
    if (v0 + u * 32 < end) vals[u] = src[v0 + u * 32];
}

SGL_DEVICE void store_vecs(uint4* dst, const uint4 (&vals)[kUnroll], uint32_t v0, uint32_t end) {
  for (uint32_t u = 0; u < kUnroll; ++u)
    if (v0 + u * 32 < end) dst[v0 + u * 32] = vals[u];
}

__global__ void __launch_bounds__(kThreads) gather_kernel(const __grid_constant__ GatherParams p) {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t chunks = chunks_of(p.row_vecs), items = p.rows * chunks;
  for (uint32_t item = blockIdx.x * kWarps + warp; item < items; item += gridDim.x * kWarps) {
    const uint32_t r = item / chunks, begin = (item - r * chunks) * kChunkVecs;
    const uint32_t end = min(begin + kChunkVecs, p.row_vecs), g = p.sync.rank * p.rows + r;
    const uint32_t ranks = p.ids ? route_ranks(p, g, lane) : (1u << p.sync.world) - 1;
    if (lane == 0 && begin == 0 && p.ranks_out) p.ranks_out[r] = ranks;
    const uint4* src = p.x + uint64_t(r) * p.row_vecs;
    const uint64_t dst_row = uint64_t(g) * p.row_vecs;
    const uint32_t world = p.sync.world, rot = g % world;
    const uint32_t rotated = ((ranks >> rot) | (ranks << (world - rot))) & ((1u << world) - 1);
    for (uint32_t v0 = begin + lane; v0 < end; v0 += 32 * kUnroll) {
      uint4 vals[kUnroll];
      load_vecs(vals, src, v0, end);
      for (uint32_t left = rotated; left != 0; left &= left - 1)
        store_vecs(p.peer_out[(__ffs(left) - 1 + rot) % world] + dst_row, vals, v0, end);
    }
  }
  signal_and_wait(p.sync, p.opened);
}

struct ReduceParams {
  const uint4* __restrict__ partial;
  const int* __restrict__ ids;
  const int* __restrict__ dest;
  uint4* peer_slots[kMaxWorld];
  const uint32_t* __restrict__ ranks;
  uint4* __restrict__ out;
  Sync sync;
  uint32_t rows, rows_max, row_vecs, top_k, num_experts;
};

__global__ void __launch_bounds__(kThreads) push_kernel(const __grid_constant__ ReduceParams p) {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t rank = p.sync.rank, world = p.sync.world;
  const uint32_t chunks = chunks_of(p.row_vecs), items = p.rows * world * chunks;
  for (uint32_t item = blockIdx.x * kWarps + warp; item < items; item += gridDim.x * kWarps) {
    const uint32_t i = item / chunks, owner = (i % world + rank) % world;
    if (owner == rank) continue;
    const uint32_t row = i / world, g = owner * p.rows + row;
    if (p.ids) {
      const uint32_t ranks = route_ranks(p, g, lane);
      if (((ranks >> rank) & 1u) == 0) continue;
    }
    const uint32_t v0 = (item - i * chunks) * kChunkVecs + lane;
    uint4 vals[kUnroll];
    load_vecs(vals, p.partial + uint64_t(g) * p.row_vecs, v0, p.row_vecs);
    store_vecs(p.peer_slots[owner] + (uint64_t(rank) * p.rows_max + row) * p.row_vecs, vals, v0, p.row_vecs);
  }
  signal_and_wait(p.sync);
}

__global__ void __launch_bounds__(kThreads) sum_kernel(const __grid_constant__ ReduceParams p) {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t rank = p.sync.rank, chunks = chunks_of(p.row_vecs), items = p.rows * chunks;
  for (uint32_t item = blockIdx.x * kWarps + warp; item < items; item += gridDim.x * kWarps) {
    const uint32_t r = item / chunks, v0 = (item - r * chunks) * kChunkVecs + lane;
    const uint32_t ranks = p.ranks ? p.ranks[r] : (1u << p.sync.world) - 1;
    float acc[kUnroll][8];
    for (uint32_t u = 0; u < kUnroll; ++u)
      for (int i = 0; i < 8; ++i)
        acc[u][i] = 0.f;
    for (uint32_t left = ranks; left != 0; left &= left - 1) {
      const uint32_t q = __ffs(left) - 1;
      const uint4* src = q == rank ? p.partial + (uint64_t(rank) * p.rows + r) * p.row_vecs
                                   : p.peer_slots[rank] + (uint64_t(q) * p.rows_max + r) * p.row_vecs;
      uint4 in[kUnroll];
      load_vecs(in, src, v0, p.row_vecs);
      for (uint32_t u = 0; u < kUnroll; ++u) {
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&in[u]);
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h[i]);
          acc[u][2 * i] += f.x;
          acc[u][2 * i + 1] += f.y;
        }
      }
    }
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t v = v0 + u * 32;
      if (v >= p.row_vecs) continue;
      uint4 res;
      __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&res);
      for (int i = 0; i < 4; ++i)
        o[i] = __floats2bfloat162_rn(acc[u][2 * i], acc[u][2 * i + 1]);
      p.out[uint64_t(r) * p.row_vecs + v] = res;
    }
  }
}

__global__ void barrier_kernel(const __grid_constant__ Sync s) {
  signal_and_wait(s);
}

struct AllToAllParams {
  const uint4* __restrict__ x;
  uint4* peer_out[kMaxWorld];
  Sync sync;
  uint32_t rows, block_rows, row_vecs;
};

__global__ void __launch_bounds__(kThreads) all_to_all_kernel(const __grid_constant__ AllToAllParams p) {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t world = p.sync.world;
  const uint64_t out_row_vecs = uint64_t(p.row_vecs) * world;
  for (uint32_t i = blockIdx.x * kWarps + warp; i < p.rows * world; i += gridDim.x * kWarps) {
    const uint32_t dest = (i + p.sync.rank) % world, row = i / world;
    const uint4* src = p.x + uint64_t(dest * p.block_rows + row) * p.row_vecs;
    uint4* dst = p.peer_out[dest] + row * out_row_vecs + uint64_t(p.sync.rank) * p.row_vecs;
    for (uint32_t v0 = lane; v0 < p.row_vecs; v0 += 32 * kUnroll) {
      uint4 vals[kUnroll];
      load_vecs(vals, src, v0, p.row_vecs);
      store_vecs(dst, vals, v0, p.row_vecs);
    }
  }
  signal_and_wait(p.sync);
}

}  // namespace device::ipc_row_exchange

namespace host::ipc_row_exchange {

using namespace device::ipc_row_exchange;
using tvm::ffi::Optional;
using TV = tvm::ffi::TensorView;

inline uint32_t* counters_of(TV counters, SymbolicDevice& device) {
  TensorMatcher({3}).with_dtype<int>().with_device<kDLCUDA>(device).verify(counters);
  return static_cast<uint32_t*>(counters.data_ptr());
}

inline Sync make_sync(TV peer_flags, TV counters, TV buffers, uint4** peers, int64_t rank, SymbolicDevice& device) {
  SymbolicSize W{"world"};
  TensorMatcher({W}).with_dtype<int64_t>().with_device<kDLCPU>().verify(peer_flags).verify(buffers);
  const int64_t world = W.unwrap();
  CHECK_HOST(world > 1 && world <= kMaxWorld && rank >= 0 && rank < world) << "rank / world";
  Sync s{};
  const auto* flags = static_cast<const int64_t*>(peer_flags.data_ptr());
  const auto* ptrs = static_cast<const int64_t*>(buffers.data_ptr());
  for (int64_t r = 0; r < world; ++r) {
    s.peer_flags[r] = reinterpret_cast<uint32_t*>(flags[r]);
    if (peers) peers[r] = reinterpret_cast<uint4*>(ptrs[r]);
  }
  s.counters = counters_of(counters, device);
  s.rank = uint32_t(rank);
  s.world = uint32_t(world);
  return s;
}

template <class Params>
void set_routes(Params& p, Optional<TV> ids, Optional<TV> dest, int64_t batch_rows, SymbolicDevice& device) {
  CHECK_HOST(ids.has_value() == dest.has_value()) << "ids / dest";
  if (!ids.has_value()) return;
  SymbolicSize K{"top_k"}, E{"experts"};
  TensorMatcher({batch_rows, K}).with_dtype<int>().with_device<kDLCUDA>(device).verify(ids.value());
  TensorMatcher({E}).with_dtype<int>().with_device<kDLCUDA>(device).verify(dest.value());
  CHECK_HOST(K.unwrap() > 0 && K.unwrap() <= kMaxTopK) << "top_k " << K.unwrap();
  p.ids = static_cast<const int*>(ids.value().data_ptr());
  p.dest = static_cast<const int*>(dest.value().data_ptr());
  p.top_k = uint32_t(K.unwrap());
  p.num_experts = uint32_t(E.unwrap());
}

inline uint32_t* mask_table(Optional<TV> masks, int64_t rows_max, SymbolicDevice& device) {
  if (!masks.has_value()) return nullptr;
  TensorMatcher({rows_max}).with_dtype<int>().with_device<kDLCUDA>(device).verify(masks.value());
  return static_cast<uint32_t*>(masks.value().data_ptr());
}

template <class Kernel, class Params>
void launch(Kernel kernel, const Params& params, int64_t blocks, uint64_t items, DLDevice dev) {
  CHECK_HOST(blocks > 0) << "blocks";
  const uint64_t used = (items + kWarps - 1) / kWarps;
  LaunchKernel(uint32_t(std::max<uint64_t>(1, std::min<uint64_t>(blocks, used))), kThreads, dev)(kernel, params);
}

inline uint64_t host_chunks(uint32_t row_vecs) {
  return (row_vecs + kChunkVecs - 1) / kChunkVecs;
}

inline void gather(
    TV x,
    Optional<TV> ids,
    Optional<TV> dest,
    TV peer_out,
    TV peer_flags,
    TV counters,
    Optional<TV> ranks_out,
    Optional<TV> opened,
    int64_t rank,
    int64_t rows_max,
    int64_t blocks) {
  SymbolicSize N{"rows"}, B{"row_bytes"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({N, B}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(x);
  GatherParams params{};
  params.sync = make_sync(peer_flags, counters, peer_out, params.peer_out, rank, device);
  CHECK_HOST(B.unwrap() % 16 == 0) << "row bytes";
  CHECK_HOST(N.unwrap() <= rows_max) << "rows > " << rows_max;
  set_routes(params, ids, dest, params.sync.world * N.unwrap(), device);
  params.x = static_cast<const uint4*>(x.data_ptr());
  params.ranks_out = mask_table(ranks_out, rows_max, device);
  if (opened.has_value()) params.opened = counters_of(opened.value(), device);
  params.rows = uint32_t(N.unwrap());
  params.row_vecs = uint32_t(B.unwrap() / 16);
  launch(gather_kernel, params, blocks, uint64_t(params.rows) * host_chunks(params.row_vecs), device.unwrap());
}

inline void reduce(
    TV partial,
    Optional<TV> ids,
    Optional<TV> dest,
    TV peer_slots,
    TV peer_flags,
    TV counters,
    Optional<TV> ranks,
    TV out,
    int64_t rank,
    int64_t rows_max,
    int64_t blocks,
    bool push) {
  SymbolicSize M{"batch_rows"}, C{"cols"}, N{"rows"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, C}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(partial);
  TensorMatcher({N, C}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
  ReduceParams params{};
  params.sync = make_sync(peer_flags, counters, peer_slots, params.peer_slots, rank, device);
  CHECK_HOST(M.unwrap() == params.sync.world * N.unwrap()) << "partial rows";
  CHECK_HOST(C.unwrap() % 8 == 0) << "row bytes";
  CHECK_HOST(N.unwrap() <= rows_max) << "rows > slots " << rows_max;
  CHECK_HOST(ids.has_value() == ranks.has_value()) << "ids / ranks";
  set_routes(params, ids, dest, M.unwrap(), device);
  params.partial = static_cast<const uint4*>(partial.data_ptr());
  params.ranks = mask_table(ranks, rows_max, device);
  params.out = static_cast<uint4*>(out.data_ptr());
  params.rows = uint32_t(N.unwrap());
  params.rows_max = uint32_t(rows_max);
  params.row_vecs = uint32_t(C.unwrap() / 8);
  const uint64_t chunks = host_chunks(params.row_vecs);
  if (push) launch(push_kernel, params, blocks, uint64_t(params.rows) * params.sync.world * chunks, device.unwrap());
  launch(sum_kernel, params, blocks, uint64_t(params.rows) * chunks, device.unwrap());
}

inline void all_to_all(
    TV x, TV peer_out, TV peer_flags, TV counters, int64_t rank, int64_t rows_max, int64_t blocks, int64_t rows) {
  SymbolicSize M{"world_rows"}, B{"row_bytes"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, B}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(x);
  AllToAllParams params{};
  params.sync = make_sync(peer_flags, counters, peer_out, params.peer_out, rank, device);
  const int64_t world = params.sync.world;
  CHECK_HOST(M.unwrap() % world == 0) << "rows % world";
  CHECK_HOST(B.unwrap() % 16 == 0) << "row bytes";
  CHECK_HOST(rows >= 0 && rows <= M.unwrap() / world && rows <= rows_max)
      << "rows " << rows << " > " << M.unwrap() / world << " / " << rows_max;
  params.x = static_cast<const uint4*>(x.data_ptr());
  params.rows = uint32_t(rows);
  params.block_rows = uint32_t(M.unwrap() / world);
  params.row_vecs = uint32_t(B.unwrap() / 16);
  launch(all_to_all_kernel, params, blocks, uint64_t(params.rows) * params.sync.world, device.unwrap());
}

inline void barrier(TV peer_flags, TV counters, int64_t rank) {
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  const Sync sync = make_sync(peer_flags, counters, peer_flags, nullptr, rank, device);
  LaunchKernel(1, 32, device.unwrap())(barrier_kernel, sync);
}

}  // namespace host::ipc_row_exchange

}  // namespace sglang
