// Custom all-reduce kernels over the decoupled Communicator storage plane.
//
// Four algorithms are provided behind one entry point:
//   - 1shot_push: lamport-style push of local data to every peer's push
//     workspace, then a local polling reduce (best at small sizes).
//   - 2shot_push: the same lamport push, but each chunk goes only to its
//     owner rank, which reduces it and pushes the sum to every other rank.
//     Same traffic as 2shot_pull, with no barriers and no remote loads.
//   - 1shot_pull: every rank reduces all peers' data (from the symmetric pull
//     workspaces, a CUDA-graph pointer table, or a multicast address).
//   - 2shot_pull: reduce-scatter fused with all-gather; each rank reduces its
//     shard in place so every workspace ends up holding the full result.
//
// Unlike the previous implementation, the kernels carry no storage or IPC
// logic: all pointers arrive via the communication planes (owned by Python)
// and the per-call params. The push and pull families take disjoint params,
// so neither carries the other's pointer table into its grid constants.
//
// The pull family reduces over the pull plane's workspaces, which exist
// because this kernel's callers hand it plain tensors: the host stages the
// input in and copies the result back out. Callers that already allocate
// from symmetric memory (the K3 fused paths) reduce in place instead and
// borrow the plane only to barrier on.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/object.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace sglang {

using device::distributed::PullWorkSpace, device::distributed::PushWorkSpace;
using host::distributed::CommunicatorRef;

inline constexpr uint32_t kMaxWorldSize = device::distributed::kMaxWorldSize;

template <uint32_t kWorldSize>
struct AllReducePushParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  uint32_t num_vecs;
  uint32_t rank;
  PushWorkSpace<kWorldSize> ws;
};

template <uint32_t kWorldSize>
struct AllReducePullParams {
  void* __restrict__ output;
  uint32_t num_vecs;
  uint32_t rank;
  void* const* __restrict__ graph_params;
  PullWorkSpace<kWorldSize> ws;
};

/// `vec_offset` is a *vector index* and must stay folded into the base pointers
/// here: a typed 32-bit bias becomes one widening multiply-add off a
/// constant-bank base, which ptxas keeps on the uniform datapath, so the whole
/// peer table lives in uniform registers. Biasing `vid` at each access instead,
/// or using a 64-bit byte bias (the uniform datapath has no 64-bit add), makes
/// all `kWorldSize` addresses thread-varying and costs 2shot ~12 registers per
/// thread and ~10% throughput.
template <typename V, uint32_t kWorldSize, bool kUseGraph>
struct LoadStoreImpl {
 public:
  static constexpr uint32_t size() {
    return kWorldSize;
  }
  SGL_DEVICE LoadStoreImpl(const AllReducePullParams<kWorldSize>& params, uint32_t vec_offset = 0) {
    if constexpr (kUseGraph) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        m_data[i] = reinterpret_cast<V*>(params.graph_params[i]) + vec_offset;
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        m_data[i] = reinterpret_cast<V*>(params.ws.workspaces[i]) + vec_offset;
      }
    }
  }

  SGL_DEVICE void load_reduce(V& vec, uint32_t vid) const {
    V vecs[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      vecs[i].load(m_data[i], vid);
    }
    vec = device::reduce_vec(vecs);
  }

  /// `load_reduce` for inputs that are known to be +0.0 on every rank whose bit in `mask` is clear: those ranks
  /// are not read and enter the same `reduce_vec` as zero-filled vectors, so the result is bit-identical to
  /// `load_reduce` on the full inputs.
  SGL_DEVICE void load_reduce_masked(V& vec, uint32_t vid, uint32_t mask) const {
    V vecs[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if ((mask >> i) & 1u) {
        vecs[i].load(m_data[i], vid);
      } else {
        vecs[i] = V{};
      }
    }
    vec = device::reduce_vec(vecs);
  }

  SGL_DEVICE void store_multi(const V& val, uint32_t vid) const {
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      val.store(m_data[i], vid);
    }
  }

 private:
  V* m_data[kWorldSize];
};

template <typename V, uint32_t kWorldSize, bool kUseGraph>
struct MultiCastImpl {
 public:
  static_assert(kUseGraph == false);
  static constexpr uint32_t size() {
    return kWorldSize;
  }

  SGL_DEVICE MultiCastImpl(const AllReducePullParams<kWorldSize>& params, uint32_t vec_offset = 0)
      : m_multicast_ptr(reinterpret_cast<V*>(params.ws.mc_workspace) + vec_offset) {}

  SGL_DEVICE void load_reduce(V& vec, uint32_t vid) const {
    device::ptx::ld_multimem_16B(vec, m_multicast_ptr, vid);
  }

  SGL_DEVICE void store_multi(const V& val, uint32_t vid) const {
    return device::ptx::st_multimem_16B(val, m_multicast_ptr, vid);
  }

 private:
  V* m_multicast_ptr;
};

#define ALL_REDUCE_KERNEL __global__ __launch_bounds__(1024, 1)

template <typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_1shot_push_kernel(const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto num_threads = blockDim.x * gridDim.x;
  // Round-robin warps to blocks rather than giving each block a contiguous run.
  // The grid is pinned to the counter array, so once `num_vecs` stops filling
  // `gridDim * blockDim` a block-major index leaves the tail CTAs with nothing
  // to do; that happens over a whole 2x band of sizes, between the point where
  // `choose_block_size` gives up on 512 and the point where 1024 threads fill
  // the grid again.
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;
  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // push to peer
  void* push_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
  }

  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    vec.load(params.input, vid);
    Lamport::clear_pos_zero(vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      ptx::st_relaxed_16B(vec, push_ptrs[i], vid);
    }
  }

  // poll from local
  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec[kWorldSize];
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], vid);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= Lamport::has_pos_zero(vec[i].data());
      }
      if (!has_zero) break;
    } while (true);
    const auto out_vec = reduce_vec(vec);
    out_vec.store(params.output, vid);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], vid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.flip();
}

/// Chunk c of the flat tensor is owned by rank c. A slot (dst, src) holds two
/// `chunk_vecs` halves: [0, chunk) takes src's partial of chunk dst, and
/// [chunk, 2 * chunk) takes src's reduced chunk src. The (r, r) slot is unused:
/// the owner reads its own partial straight from the input.
template <typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_2shot_push_kernel(const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  constexpr uint32_t kFan = kWorldSize - 1;
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
  const auto get_chunk_len = [&](uint32_t c) {  //
    return min(chunk_vecs, num_vecs - min(num_vecs, c * chunk_vecs));
  };
  const auto num_threads = blockDim.x * gridDim.x;
  const auto num_warps = num_threads / kWarpThreads;
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;

  // peer will cover 0..kWorldSize - 1, except for local rank `r`
  const auto peer = (r + 1 + global_warp_id % kFan) % kWorldSize;
  const auto group_warps = num_warps / kFan + (global_warp_id % kFan < num_warps % kFan ? 1 : 0);
  const auto group_tid = (global_warp_id / kFan) * kWarpThreads + lane_id;
  const auto group_stride = group_warps * kWarpThreads;
  const auto peer_len = get_chunk_len(peer);

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // reduce-scatter: my partial of the peer's chunk to its owner
  {
    const auto push_ptr = epoch.slot_ptr(/*dst=*/peer, /*src=*/r);
    for (auto j = group_tid; j < peer_len; j += group_stride) {
      vec_t vec;
      vec.load(params.input, peer * chunk_vecs + j);
      Lamport::clear_pos_zero(vec.data());
      ptx::st_relaxed_16B(vec, push_ptr, j);
    }
  }

  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }

  // reduce my chunk, keep it and fan it out
  const auto my_len = get_chunk_len(r);
  for (auto j = global_tid; j < my_len; j += num_threads) {
    const auto vid = r * chunk_vecs + j;
    vec_t vec[kWorldSize];
    vec_t local_vec;
    local_vec.load(params.input, vid);
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], j);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= ((i != r) & Lamport::has_pos_zero(vec[i].data()));
      }
      if (!has_zero) break;
    } while (true);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i == r) vec[i] = local_vec;
    }
    auto out_vec = reduce_vec(vec);
    // remap before the local store too, so every rank holds identical bits
    Lamport::clear_pos_zero(out_vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_relaxed_16B(out_vec, epoch.slot_ptr(/*dst=*/i, /*src=*/r), chunk_vecs + j);
    }
    out_vec.store(params.output, vid);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], j);
    }
  }

  // all-gather: drain the peer's reduced chunk
  {
    const auto poll_ptr = epoch.slot_ptr(/*dst=*/r, /*src=*/peer);
    for (auto j = group_tid; j < peer_len; j += group_stride) {
      vec_t vec;
      do {
        ptx::ld_relaxed_16B(vec, poll_ptr, chunk_vecs + j);
      } while (Lamport::has_pos_zero(vec.data()));
      vec.store(params.output, peer * chunk_vecs + j);
      ptx::st_global_16B(pos_zero_vec, poll_ptr, chunk_vecs + j);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.flip();
}

template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_1shot_pull_kernel(const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_vecs = params.num_vecs;
  const auto impl = Impl{params};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{
      params.ws.semaphores.data(),
      params.rank,
      /*num_arrives=*/2,
  };
  barrier.arrive_relaxed(/*n=*/0);
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    vec.store(params.output, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_relaxed(/*n=*/1);
}

template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_2shot_pull_kernel(const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_total_vecs = params.num_vecs;
  const auto avg_vecs = num_total_vecs / kWorldSize;
  const auto rem_vecs = num_total_vecs % kWorldSize;
  const auto num_vecs = avg_vecs + (params.rank < rem_vecs ? 1 : 0);
  const auto vec_offset = params.rank * avg_vecs + min(params.rank, rem_vecs);
  const auto impl = Impl{params, vec_offset};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{
      params.ws.semaphores.data(),
      params.rank,
      /*num_arrives=*/2,
  };
  barrier.arrive_relaxed(/*n=*/0);
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    impl.store_multi(vec, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_rel_acq(/*n=*/1);
}

// Reduce-scatter: the first phase of 2shot_pull without its all-gather. Rank r
// reduces vectors [r * n, (r + 1) * n) of the staged inputs, n = num_vecs /
// kWorldSize, and stores them to its own output. Each element is summed in fp32
// over ranks 0..kWorldSize-1 and rounded once (device::reduce_vec). Reads peers'
// workspaces and writes only local memory, so it barriers like 1shot_pull.
template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void reduce_scatter_pull_kernel(const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_vecs = params.num_vecs / kWorldSize;
  const auto impl = Impl{params, params.rank * num_vecs};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{
      params.ws.semaphores.data(),
      params.rank,
      /*num_arrives=*/2,
  };
  barrier.arrive_relaxed(/*n=*/0);
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    vec.store(params.output, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_relaxed(/*n=*/1);
}

template <uint32_t kWorldSize>
struct ReduceScatterMaskedParams {
  AllReducePullParams<kWorldSize> pull;
  const uint8_t* __restrict__ row_mask;  // this rank's rows: bit i set = rank i's row may be nonzero
  uint32_t row_shift;                    // log2(vectors per row)
};

// reduce_scatter_pull_kernel with a per-row rank mask. A rank whose bit is clear for a row staged exactly +0.0
// there (callers guarantee it), so its row is not read: no NVLink load for it. Output bits equal the unmasked
// kernel's. Vectors per row are a power of two and a multiple of the warp size, so the mask is uniform per warp.
template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void reduce_scatter_pull_masked_kernel(
    const __grid_constant__ ReduceScatterMaskedParams<kWorldSize> mparams) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_vecs = mparams.pull.num_vecs / kWorldSize;
  const auto impl = Impl{mparams.pull, mparams.pull.rank * num_vecs};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{
      mparams.pull.ws.semaphores.data(),
      mparams.pull.rank,
      /*num_arrives=*/2,
  };
  barrier.arrive_relaxed(/*n=*/0);
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    const uint32_t mask = mparams.row_mask[vid >> mparams.row_shift];
    vec_t vec;
    impl.load_reduce_masked(vec, vid, mask);
    vec.store(mparams.pull.output, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_relaxed(/*n=*/1);
}

template <uint32_t N>
__global__ void memcpy_kernel(void* __restrict__ dst, const void* __restrict__ src, uint32_t num_vecs) {
  static_assert(N % 4 == 0, "at least 4-bytes aligned for uint32_t load/store");
  using vec_t = device::AlignedVector<uint32_t, N / 4>;
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (tid < num_vecs) {
    vec_t vec;
    vec.load(src, tid);
    vec.store(dst, tid);
  }
}

inline auto choose_block_size(uint32_t num_threads) -> uint32_t {
  static const uint32_t kNumSM = [] {
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    return host::runtime::get_sm_count(device);
  }();
  for (const uint32_t block_size : {128u, 256u, 512u}) {
    if (host::div_ceil(num_threads, block_size) <= kNumSM) return block_size;
  }
  return 1024u;
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct AllReduceKernel {
 private:
  using Tensor = tvm::ffi::Tensor;
  using TensorView = tvm::ffi::TensorView;
  using PushParams = AllReducePushParams<kWorldSize>;
  using PullParams = AllReducePullParams<kWorldSize>;
  using vec_t = device::AlignedVector<packed_t<T>, 16 / (sizeof(T) * 2)>;

 public:
  static Tensor
  run(const CommunicatorRef comm_ref,
      const Tensor in,
      const std::string algo,
      const tvm::ffi::Optional<TensorView> graph_params_opt,
      const bool use_multicast) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(algo == "1shot_pull" || algo == "2shot_pull" || algo == "1shot_push" || algo == "2shot_push") << algo;
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && is_type<T>(in.dtype()) && in.device().device_type == kDLCUDA);
    const auto num_elems_int64 = in.numel();
    const auto num_elems = static_cast<uint32_t>(num_elems_int64);
    const auto nbytes = static_cast<int64_t>(num_elems_int64 * sizeof(T));
    CHECK_HOST(static_cast<int64_t>(num_elems) == num_elems_int64) << num_elems_int64;
    CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0 && nbytes % 16 == 0);
    const auto num_vecs = static_cast<uint32_t>(num_elems / (16 / sizeof(T)));
    const auto stream = LaunchKernel::resolve_device(in.device());
    const auto use_graph = graph_params_opt.has_value();

    if (algo == "1shot_push" || algo == "2shot_push") {
      CHECK_HOST(!use_graph && !use_multicast);
      const auto& push = comm.get_push_obj();
      const auto two_shot = algo == "2shot_push";
      const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
      Tensor out = ffi::empty_like(in);
      const auto params = PushParams{
          .input = in.data_ptr(),
          .output = out.data_ptr(),
          .num_vecs = num_vecs,
          .rank = push.rank,
          .ws = push.get_workspace<kWorldSize>(two_shot ? int64_t{2} * chunk_vecs * 16 : nbytes),
      };
      const auto kernel = two_shot ? all_reduce_2shot_push_kernel<T, kWorldSize, kUsePDL>
                                   : all_reduce_1shot_push_kernel<T, kWorldSize, kUsePDL>;
      // the grid is bound to the counter array and must stay constant
      auto block_size = choose_block_size(num_vecs);
      if (two_shot) {
        // at least `kWorldSize - 1` warps in all, 1 for each peer
        block_size = std::max(block_size, 32u * div_ceil(kWorldSize - 1, push.num_blocks));
      }
      LaunchKernel(push.num_blocks, block_size, stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
      return out;
    }

    const auto& pull = comm.get_pull_obj();
    const auto graph_params = use_graph ? graph_params_opt.value().data_ptr() : nullptr;
    // only 2shot pull + graph mode forces inplace implementation
    const auto is_inplace = use_graph && algo == "2shot_pull";
    Tensor out = is_inplace ? in : ffi::empty_like(in);
    const auto params = PullParams{
        .output = out.data_ptr(),
        .num_vecs = num_vecs,
        .rank = pull.rank,
        .graph_params = static_cast<void* const*>(graph_params),
        // Graph mode reduces over the caller's own registered buffers and only
        // barriers on this plane; the eager modes stage the input through it.
        .ws = pull.get_workspace<kWorldSize>(use_graph ? 0 : nbytes),
    };
    const auto& ws = params.ws;
    CHECK_HOST(!use_multicast || ws.mc_workspace != nullptr) << "multicast needs a plane with an mc workspace";

    const auto cuda_memcpy = [&](void* dst, const void* src) {
      if constexpr (SGL_ARCH_HOPPER_OR_GREATER) {  // PDL memcpy is faster
        // based on micro benchmark, only enable when batch size is small + aligned
        constexpr int64_t threshold_MB = SGL_ARCH_BLACKWELL_OR_GREATER ? 1024 : 8;
        if (nbytes % device::kMaxVecBytes == 0 && nbytes <= threshold_MB * 1024 * 1024) {
          const auto copy_kernel = memcpy_kernel<device::kMaxVecBytes>;
          const uint32_t num_copy_vecs = nbytes / device::kMaxVecBytes;
          const uint32_t num_copy_threads = 128u;
          const uint32_t num_copy_blocks = div_ceil(num_copy_vecs, num_copy_threads);
          LaunchKernel(num_copy_blocks, num_copy_threads, stream)
              .enable_pdl(kUsePDL)(copy_kernel, dst, src, num_copy_vecs);
          return;
        }
      }
      // safe fallback to cudaMemcpyAsync for large size or older architecture
      CHECK_CUDA(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream));
    };
    const uint32_t num_blocks = comm.get_pull_blocks();
    const auto local_workspace = ws.workspaces[pull.rank];

    using LS = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    using LS_GRAPH = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/true>;
    using MC = MultiCastImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    if (algo == "1shot_pull") {
      // first copy to the workspace
      CHECK_HOST(!use_multicast);
      if (!use_graph) cuda_memcpy(local_workspace, in.data_ptr());
      const auto kernel = use_graph ? all_reduce_1shot_pull_kernel<LS_GRAPH, T, kWorldSize, kUsePDL>
                                    : all_reduce_1shot_pull_kernel<LS, T, kWorldSize, kUsePDL>;
      // then launch kernel to reduce and write to output
      LaunchKernel(num_blocks, choose_block_size(num_vecs), stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
    } else /* algo == "2shot_pull" */ {
      const uint32_t avg_vecs = div_ceil(num_vecs, kWorldSize);
      // first copy to the workspace
      if (!use_graph) cuda_memcpy(local_workspace, in.data_ptr());

      // then launch kernel to reduce in the workspace
      if (use_multicast) {
        CHECK_HOST(!use_graph);
        const auto kernel = all_reduce_2shot_pull_kernel<MC, T, kWorldSize, kUsePDL>;
        // NOTE: too much traffic will degrade performance in multicast impl
        constexpr uint32_t kMulticastNumThreads = 512u;
        const auto num_blocks = comm.get_pull_multicast_blocks();
        LaunchKernel(num_blocks, kMulticastNumThreads, stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      } else {
        const auto kernel = use_graph ? all_reduce_2shot_pull_kernel<LS_GRAPH, T, kWorldSize, kUsePDL>
                                      : all_reduce_2shot_pull_kernel<LS, T, kWorldSize, kUsePDL>;
        LaunchKernel(num_blocks, choose_block_size(avg_vecs), stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      }

      // finally copy from the workspace to output
      if (!use_graph) cuda_memcpy(out.data_ptr(), local_workspace);
    }
    return out;
  }
};

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct ReduceScatterKernel {
 private:
  using Tensor = tvm::ffi::Tensor;
  using TensorView = tvm::ffi::TensorView;
  using PullParams = AllReducePullParams<kWorldSize>;
  using vec_t = device::AlignedVector<packed_t<T>, 16 / (sizeof(T) * 2)>;

 public:
  // `out` receives this rank's contiguous 1/kWorldSize share of the summed `in`.
  // The input is staged through the pull workspace, so it must fit there. An `in` that already is the head of
  // this rank's pull workspace (the caller wrote it there) is not copied.
  static void run(const CommunicatorRef comm_ref, const TensorView in, const TensorView out) {
    launch(comm_ref, in, out, nullptr, 0);
  }

  // `run` for a 2-D `out` [rows, cols] with a per-row rank mask: `mask` is uint8 [rows * kWorldSize] over the rows
  // of `in`, identical on every rank; bit i of mask[row] clear promises that rank i's `in` row is all +0.0. Those
  // rows are not read. The result is bit-identical to `run`.
  static void run_masked(const CommunicatorRef comm_ref, const TensorView in, const TensorView out,
                         const TensorView mask) {
    using namespace host;
    CHECK_HOST(out.dim() == 2) << out.dim();
    const auto rows = out.size(0);
    const auto row_bytes = static_cast<int64_t>(out.size(1) * sizeof(T));
    CHECK_HOST(row_bytes % 16 == 0 && row_bytes >= 16 * 32) << row_bytes;
    const auto row_vecs = static_cast<uint32_t>(row_bytes / 16);
    CHECK_HOST((row_vecs & (row_vecs - 1)) == 0) << "vectors per row must be a power of two: " << row_vecs;
    uint32_t row_shift = 0;
    while ((1u << row_shift) < row_vecs) ++row_shift;
    CHECK_HOST(mask.IsContiguous() && is_type<uint8_t>(mask.dtype()) && mask.device().device_type == kDLCUDA);
    CHECK_HOST(mask.numel() == rows * kWorldSize) << mask.numel() << " " << rows;
    launch(comm_ref, in, out, static_cast<const uint8_t*>(mask.data_ptr()), row_shift);
  }

 private:
  // `mask` is null for the dense kernel, else the per-row rank mask of all rows of `in`.
  static void launch(const CommunicatorRef comm_ref, const TensorView in, const TensorView out, const uint8_t* mask,
                     uint32_t row_shift) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && is_type<T>(in.dtype()) && in.device().device_type == kDLCUDA);
    CHECK_HOST(out.IsContiguous() && is_type<T>(out.dtype()) && out.device().device_type == kDLCUDA);
    const auto num_elems_int64 = in.numel();
    const auto num_elems = static_cast<uint32_t>(num_elems_int64);
    const auto nbytes = static_cast<int64_t>(num_elems_int64 * sizeof(T));
    CHECK_HOST(static_cast<int64_t>(num_elems) == num_elems_int64) << num_elems_int64;
    constexpr int64_t kVecBytes = 16;
    CHECK_HOST(nbytes % (kVecBytes * kWorldSize) == 0) << nbytes;
    CHECK_HOST(out.numel() * kWorldSize == num_elems_int64) << out.numel() << " " << num_elems_int64;
    CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0);
    CHECK_HOST(reinterpret_cast<intptr_t>(out.data_ptr()) % 16 == 0);
    const auto num_vecs = static_cast<uint32_t>(nbytes / kVecBytes);
    const auto stream = LaunchKernel::resolve_device(in.device());

    const auto& pull = comm.get_pull_obj();
    const auto params = PullParams{
        .output = out.data_ptr(),
        .num_vecs = num_vecs,
        .rank = pull.rank,
        .graph_params = nullptr,
        .ws = pull.get_workspace<kWorldSize>(nbytes),
    };
    const auto local_workspace = params.ws.workspaces[pull.rank];
    if (in.data_ptr() != static_cast<const void*>(local_workspace)) {
      CHECK_CUDA(cudaMemcpyAsync(local_workspace, in.data_ptr(), nbytes, cudaMemcpyDeviceToDevice, stream));
    }
    using LS = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    const uint32_t num_blocks = comm.get_pull_blocks();
    const uint32_t block_size = choose_block_size(num_vecs / kWorldSize);
    if (mask == nullptr) {
      const auto kernel = reduce_scatter_pull_kernel<LS, T, kWorldSize, kUsePDL>;
      LaunchKernel(num_blocks, block_size, stream).enable_pdl(kUsePDL)(kernel, params);
    } else {
      const auto rows = static_cast<uint32_t>((num_vecs / kWorldSize) >> row_shift);
      const auto mparams = ReduceScatterMaskedParams<kWorldSize>{
          .pull = params,
          .row_mask = mask + static_cast<size_t>(pull.rank) * rows,
          .row_shift = row_shift,
      };
      const auto kernel = reduce_scatter_pull_masked_kernel<LS, T, kWorldSize, kUsePDL>;
      LaunchKernel(num_blocks, block_size, stream).enable_pdl(kUsePDL)(kernel, mparams);
    }
  }
};

}  // namespace sglang
