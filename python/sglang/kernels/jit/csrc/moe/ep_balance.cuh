/// \file ep_balance.cuh
/// \brief Balancing expert work across expert-parallel ranks for large batches.
///
/// Every rank holds the batch's whole routing, so the plan is a function of it that each rank
/// computes for itself, identically: no rank talks to another to agree. Which routes of an
/// expert move is decided per token by a hash, which needs no order among the routes and is the
/// same on owner and helper.
///
/// A route's result does not depend on the rank that computes it, but the rank whose partial
/// sum it joins before the cross-rank reduction would change that sum's rounding. So the helper
/// sends the outputs of the routes it computed back to their owner (`push`, into a buffer of
/// the owner's that the helper has mapped, then `signal`), and the owner, once they are there
/// (`collect`), sums all of its own experts' routes as it would have without help: the result
/// is the unbalanced one bit for bit.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace ep_balance {

constexpr int kMaxRanks = 64;
constexpr int kParts = 6;  // tensors of an expert: two weights, each with scales and a global scale

constexpr int kPlanWidth = 4;
constexpr int kShares = 16;  // an expert's routes move in sixteenths: the top four bits of the hash

/// A token's 16-bit hash: its routes to an expert with share s move iff the hash is below s.
__device__ __forceinline__ uint32_t token_hash(const uint32_t token) {
  return token * 2654435761u >> 16;
}

struct CountParams {
  const int32_t* __restrict__ topk_ids;  // [numel] global expert ids; out of range = no route
  int32_t* counts;                       // [experts, kShares], zeroed: routes per expert and sixteenth of the hash
  int32_t numel;
  int32_t topk;
  int32_t num_experts;
};

/// Routes by expert and by the sixteenth their token's hash falls in: the plan then knows
/// exactly how many routes any share moves. Each CTA counts its part in shared memory first.
__global__ void count_kernel(const CountParams params) {
  extern __shared__ int32_t local[];
  const int entries = params.num_experts * kShares;
  for (int i = threadIdx.x; i < entries; i += blockDim.x) local[i] = 0;
  __syncthreads();
  const int per_cta = (params.numel + gridDim.x - 1) / gridDim.x;
  const int end = min(params.numel, static_cast<int>(blockIdx.x + 1) * per_cta);
  for (int i = blockIdx.x * per_cta + threadIdx.x; i < end; i += blockDim.x) {
    const int32_t e = params.topk_ids[i];
    if (static_cast<uint32_t>(e) < static_cast<uint32_t>(params.num_experts)) {
      atomicAdd(&local[e * kShares + (token_hash(i / params.topk) >> 12)], 1);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < entries; i += blockDim.x) {
    if (local[i] != 0) atomicAdd(&params.counts[i], local[i]);
  }
}

struct PlanParams {
  const int32_t* __restrict__ counts;  // [experts, kShares] from count_kernel
  // [experts, 4]: helper rank << 8 | slot (or -1); share in 1 / 65536; first row of the expert's
  // returned outputs in its owner's buffer; routes that move
  int32_t* plan;   // (written by one thread and read by all: not restrict)
  int32_t* slots;  // [ranks, slots]: the global expert a helper's slot holds, or -1
  int32_t num_experts;
  int32_t ranks;
  int32_t num_slots;      // per rank
  int32_t max_helpers;    // per batch
  int32_t copy_routes;    // what a copy costs its helper, in routes; smaller moves are not made
  int32_t block_rows;     // of the alignment: a helped expert's routes fill whole blocks
  int32_t helper_blocks;  // blocks a helper's slots may hold together
  int32_t return_rows;    // rows of a rank's return buffer
};

/// One CTA.
__global__ void plan_kernel(const PlanParams params) {
  extern __shared__ int32_t below[];
  int32_t* helped = below + params.num_experts * kShares;
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  int32_t* plan = params.plan;
  const int entries = params.num_experts * kShares;
  for (int i = tid; i < entries; i += threads) below[i] = params.counts[i];
  for (int i = tid; i < params.ranks * params.num_slots; i += threads) params.slots[i] = -1;
  __syncthreads();
  for (int e = tid; e < params.num_experts; e += threads) {
    for (int k = 1; k < kShares; ++k) below[e * kShares + k] += below[e * kShares + k - 1];
    helped[e] = 0;
    plan[kPlanWidth * e] = -1;
    plan[kPlanWidth * e + 1] = 0;
    plan[kPlanWidth * e + 2] = 0;
    plan[kPlanWidth * e + 3] = 0;
  }
  __syncthreads();
  if (tid != 0) return;

  const int per_rank = params.num_experts / params.ranks;
  const auto routes_of = [&](const int e) { return below[e * kShares + kShares - 1]; };
  int32_t load[kMaxRanks];
  int32_t used[kMaxRanks];
  int32_t blocks[kMaxRanks];    // in the rank's slots
  int32_t returned[kMaxRanks];  // rows taken in the rank's return buffer
  for (int r = 0; r < params.ranks; ++r) {
    load[r] = 0;
    used[r] = 0;
    blocks[r] = 0;
    returned[r] = 0;
    for (int e = r * per_rank; e < (r + 1) * per_rank; ++e) load[r] += routes_of(e);
  }
  for (int helpers = 0; helpers < params.max_helpers; ++helpers) {
    int busiest = 0;
    for (int r = 1; r < params.ranks; ++r) {
      if (load[r] > load[busiest]) busiest = r;
    }
    int helper = -1;
    for (int r = 0; r < params.ranks; ++r) {
      if (r != busiest && used[r] < params.num_slots && (helper < 0 || load[r] < load[helper])) helper = r;
    }
    int expert = -1;
    for (int e = busiest * per_rank; e < (busiest + 1) * per_rank; ++e) {
      if (!helped[e] && (expert < 0 || routes_of(e) > routes_of(expert))) expert = e;
    }
    if (helper < 0 || expert < 0) break;
    const int32_t wanted = (load[busiest] - load[helper] - params.copy_routes) / 2;
    int32_t share = 0, routes = 0, share_blocks = 0;
    for (int k = kShares; k >= 1; --k) {
      const int32_t moved = below[expert * kShares + k - 1];
      const int32_t moved_blocks = (moved + params.block_rows - 1) / params.block_rows;
      if (moved <= wanted && blocks[helper] + moved_blocks <= params.helper_blocks &&
          returned[busiest] + moved_blocks * params.block_rows <= params.return_rows) {
        share = k;
        routes = moved;
        share_blocks = moved_blocks;
        break;
      }
    }
    if (routes < params.copy_routes) break;
    helped[expert] = 1;
    plan[kPlanWidth * expert] = helper << 8 | used[helper];
    plan[kPlanWidth * expert + 1] = share << 12;
    plan[kPlanWidth * expert + 2] = returned[busiest];
    plan[kPlanWidth * expert + 3] = routes;
    params.slots[helper * params.num_slots + used[helper]] = expert;
    ++used[helper];
    blocks[helper] += share_blocks;
    returned[busiest] += share_blocks * params.block_rows;
    load[busiest] -= routes;
    load[helper] += routes + params.copy_routes;
  }
}

struct RemapParams {
  const int32_t* __restrict__ topk_ids;  // [tokens, topk] global ids
  const int32_t* __restrict__ plan;
  int32_t* __restrict__ local_ids;       // [tokens, topk]: this rank's expert, per_rank + slot, or -1
  int32_t numel;
  int32_t topk;
  int32_t num_experts;
  int32_t per_rank;
  int32_t rank;
};

__global__ void remap_kernel(const RemapParams params) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= params.numel) return;
  const int32_t e = params.topk_ids[i];
  int32_t local = -1;
  if (static_cast<uint32_t>(e) < static_cast<uint32_t>(params.num_experts)) {
    const int32_t code = params.plan[kPlanWidth * e];
    const bool moved =
        code >= 0 && token_hash(i / params.topk) < static_cast<uint32_t>(params.plan[kPlanWidth * e + 1]);
    if (e / params.per_rank == params.rank) {
      if (!moved) local = e - params.rank * params.per_rank;
    } else if (moved && (code >> 8) == params.rank) {
      local = params.per_rank + (code & 255);
    }
  }
  params.local_ids[i] = local;
}

struct SplitParams {
  const int32_t* __restrict__ expert_ids;  // of an alignment's blocks, in expert order
  const int32_t* __restrict__ counts;      // its [padded rows, inactive blocks]
  int32_t* __restrict__ split;             // [2, 2]: that pair up to the first helped block, and from it
  int32_t num_local;
  int32_t block_rows;
};

/// The alignment's blocks in two launches: the rank's own experts, and the ones it helps with.
__global__ void split_kernel(const SplitParams params) {
  __shared__ int32_t first;
  const int end = params.counts[0] / params.block_rows;
  if (threadIdx.x == 0) first = end;
  __syncthreads();
  for (int b = params.counts[1] + threadIdx.x; b < end; b += blockDim.x) {
    if (params.expert_ids[b] >= params.num_local) atomicMin(&first, b);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    params.split[0] = first * params.block_rows;
    params.split[1] = params.counts[1];
    params.split[2] = params.counts[0];
    params.split[3] = first;
  }
}

struct PullParams {
  const int32_t* __restrict__ slots;   // this rank's [slots]
  const int64_t* __restrict__ owners;  // [ranks, kParts]: where each rank's tensors are, as seen from here
  char* scratch[kParts];               // [slots] experts of each tensor
  int64_t bytes[kParts];               // of one expert
  int32_t per_rank;
};

/// A slot's expert, tensor by tensor, by all CTAs of the slot's row of the grid.
__global__ void pull_kernel(const PullParams params) {
  const int slot = blockIdx.y;
  const int32_t expert = params.slots[slot];
  if (expert < 0) return;
  const int owner = expert / params.per_rank;
  const int64_t index = expert % params.per_rank;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
#pragma unroll
  for (int part = 0; part < kParts; ++part) {
    const int64_t bytes = params.bytes[part];
    const char* from = reinterpret_cast<const char*>(params.owners[owner * kParts + part]) + index * bytes;
    char* to = params.scratch[part] + slot * bytes;
    if (bytes % sizeof(uint4) == 0 && reinterpret_cast<uintptr_t>(from) % sizeof(uint4) == 0) {
      for (int64_t i = first; i < bytes / static_cast<int64_t>(sizeof(uint4)); i += stride) {
        reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
      }
    } else {
      for (int64_t i = first; i < bytes; i += stride) to[i] = from[i];
    }
  }
}

/// Where a rank keeps the outputs other ranks computed for it, as seen from this process.
struct ReturnBuffer {
  int32_t* ids;      // [rows]: the route of each returned row, or a value past the routes
  char* rows;        // [rows, row_bytes]
  int32_t* flags;    // [experts per rank]: blocks returned for the expert + 1, or 0
};

struct PushParams {
  const int32_t* __restrict__ slots;        // this rank's [slots]
  const int32_t* __restrict__ plan;
  const int32_t* __restrict__ sorted_ids;   // the helper's alignment
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ counts;       // [padded rows, inactive blocks]
  const int64_t* __restrict__ owners;       // [ranks, 3]: every rank's ReturnBuffer, as addresses
  const char* __restrict__ outputs;         // [routes, row_bytes]: this rank's expert outputs
  int32_t num_routes;
  int32_t row_bytes;
  int32_t block_rows;
  int32_t per_rank;
};

/// The blocks [first, first + count) of local expert `expert` in an alignment (blocks are in
/// expert order), found by the calling CTA together.
__device__ __forceinline__ void expert_blocks(
    const int32_t* expert_ids, const int32_t* counts, const int block_rows, const int expert, int* first, int* count) {
  __shared__ int32_t range[2];
  if (threadIdx.x == 0) {
    range[0] = INT32_MAX;
    range[1] = 0;
  }
  __syncthreads();
  const int end = counts[0] / block_rows;
  for (int b = counts[1] + threadIdx.x; b < end; b += blockDim.x) {
    if (expert_ids[b] == expert) {
      atomicMin(&range[0], b);
      atomicAdd(&range[1], 1);
    }
  }
  __syncthreads();
  *first = range[0];
  *count = range[1];
}

/// The helper's side of the return: each slot's rows, in the order of its blocks, with the
/// routes they belong to, into the owner's buffer.
__global__ void push_kernel(const PushParams params) {
  const int slot = blockIdx.y;
  const int32_t expert = params.slots[slot];
  if (expert < 0) return;
  int first, count;
  expert_blocks(params.expert_ids, params.counts, params.block_rows, params.per_rank + slot, &first, &count);
  const ReturnBuffer owner = *reinterpret_cast<const ReturnBuffer*>(params.owners + 3 * (expert / params.per_rank));
  const int64_t to_row = params.plan[kPlanWidth * expert + 2];
  const int vectors = params.row_bytes / sizeof(uint4);
  const int rows = count * params.block_rows;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int32_t id = params.sorted_ids[static_cast<int64_t>(first) * params.block_rows + row];
    if (threadIdx.x == 0) owner.ids[to_row + row] = id;
    if (id >= params.num_routes) continue;
    const uint4* from = reinterpret_cast<const uint4*>(params.outputs + static_cast<int64_t>(id) * params.row_bytes);
    uint4* to = reinterpret_cast<uint4*>(owner.rows + (to_row + row) * params.row_bytes);
    for (int v = threadIdx.x; v < vectors; v += blockDim.x) to[v] = from[v];
  }
}

/// After the push: tell each owner how many blocks arrived. One CTA per slot.
__global__ void signal_kernel(const PushParams params) {
  const int slot = blockIdx.x;
  const int32_t expert = params.slots[slot];
  if (expert < 0) return;
  int first, count;
  expert_blocks(params.expert_ids, params.counts, params.block_rows, params.per_rank + slot, &first, &count);
  const ReturnBuffer owner = *reinterpret_cast<const ReturnBuffer*>(params.owners + 3 * (expert / params.per_rank));
  if (threadIdx.x == 0) owner.flags[expert % params.per_rank] = count + 1;
}

struct CollectParams {
  const int32_t* __restrict__ plan;   // this rank's experts' rows: [experts per rank, kPlanWidth]
  ReturnBuffer returned;              // this rank's own
  char* __restrict__ outputs;         // [routes, row_bytes]
  int32_t num_routes;
  int32_t row_bytes;
  int32_t block_rows;
  int32_t per_rank;
};

/// The owner's side: wait until every helper of this rank's experts has signalled. One thread.
__global__ void wait_kernel(const CollectParams params) {
  for (int e = 0; e < params.per_rank; ++e) {
    if (params.plan[kPlanWidth * e] < 0) continue;
    const volatile int32_t* flag = params.returned.flags + e;
    while (*flag == 0) {
    }
  }
}

/// Then each helped expert's returned rows go where the owner's own GEMM would have put them.
__global__ void scatter_kernel(const CollectParams params) {
  int e = -1;
  for (int i = 0, helped = 0; i < params.per_rank; ++i) {
    if (params.plan[kPlanWidth * i] >= 0 && helped++ == static_cast<int>(blockIdx.y)) {
      e = i;
      break;
    }
  }
  if (e < 0) return;
  const int64_t from_row = params.plan[kPlanWidth * e + 2];
  const int64_t vectors = params.row_bytes / sizeof(uint4);
  const int64_t units = static_cast<int64_t>(params.returned.flags[e] - 1) * params.block_rows * vectors;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t u = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; u < units; u += stride) {
    const int64_t row = u / vectors, v = u % vectors;
    const int32_t id = params.returned.ids[from_row + row];
    if (id < params.num_routes) {
      reinterpret_cast<uint4*>(params.outputs + static_cast<int64_t>(id) * params.row_bytes)[v] =
          reinterpret_cast<const uint4*>(params.returned.rows + (from_row + row) * params.row_bytes)[v];
    }
  }
}

/// And the flags are free for the next batch.
__global__ void clear_kernel(const CollectParams params) {
  const int e = threadIdx.x;
  if (e < params.per_rank && params.plan[kPlanWidth * e] >= 0) params.returned.flags[e] = 0;
}

struct EpBalance {
  static void plan(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView counts,
      const tvm::ffi::TensorView plan,
      const tvm::ffi::TensorView slots,
      const int64_t max_helpers,
      const int64_t copy_routes,
      const int64_t block_rows,
      const int64_t helper_blocks,
      const int64_t return_rows) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({-1, kPlanWidth}).with_dtype<int32_t>().with_device(device).verify(plan);
    TensorMatcher({plan.size(0), kShares}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(slots);
    RuntimeCheck(
        topk_ids.is_contiguous() && plan.is_contiguous() && slots.is_contiguous() && counts.is_contiguous(),
        "tensors not contiguous");
    const auto num_experts = static_cast<int32_t>(plan.size(0));
    const auto count_params = CountParams{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .counts = static_cast<int32_t*>(counts.data_ptr()),
        .numel = static_cast<int32_t>(topk_ids.numel()),
        .topk = static_cast<int32_t>(topk_ids.size(1)),
        .num_experts = num_experts,
    };
    const auto params = PlanParams{
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .plan = static_cast<int32_t*>(plan.data_ptr()),
        .slots = static_cast<int32_t*>(slots.data_ptr()),
        .num_experts = num_experts,
        .ranks = static_cast<int32_t>(slots.size(0)),
        .num_slots = static_cast<int32_t>(slots.size(1)),
        .max_helpers = static_cast<int32_t>(max_helpers),
        .copy_routes = static_cast<int32_t>(copy_routes),
        .block_rows = static_cast<int32_t>(block_rows),
        .helper_blocks = static_cast<int32_t>(helper_blocks),
        .return_rows = static_cast<int32_t>(return_rows),
    };
    RuntimeCheck(params.ranks <= kMaxRanks && num_experts % params.ranks == 0, "experts do not split over ranks");
    RuntimeCheck(params.ranks < (1 << 23) && params.num_slots <= 256, "plan code overflow");
    const size_t smem = static_cast<size_t>(num_experts) * kShares * sizeof(int32_t);
    RuntimeCheck(smem <= 48 * 1024, "too many experts for the counting kernel");
    constexpr int kThreads = 1024, kRoutesPerThread = 2;
    const auto parts = static_cast<unsigned>(div_ceil(count_params.numel, kThreads * kRoutesPerThread));
    LaunchKernel(dim3(std::max(parts, 1u)), kThreads, device.unwrap(), smem)(count_kernel, count_params);
    const size_t plan_smem = smem + static_cast<size_t>(num_experts) * sizeof(int32_t);
    LaunchKernel(dim3(1), 1024, device.unwrap(), plan_smem)(plan_kernel, params);
  }

  /// `split` [2, 2]: the alignment's `counts` pair up to its first block of an expert from
  /// `num_local` on, and from that block.
  static void split(
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView counts,
      const tvm::ffi::TensorView split,
      const int64_t num_local,
      const int64_t block_rows) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({2, 2}).with_dtype<int32_t>().with_device(device).verify(split);
    RuntimeCheck(split.is_contiguous(), "split is not contiguous");
    const auto params = SplitParams{
        .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .split = static_cast<int32_t*>(split.data_ptr()),
        .num_local = static_cast<int32_t>(num_local),
        .block_rows = static_cast<int32_t>(block_rows),
    };
    LaunchKernel(dim3(1), 256, device.unwrap())(split_kernel, params);
  }

  static void remap(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView plan,
      const tvm::ffi::TensorView local_ids,
      const int64_t ranks,
      const int64_t rank) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({-1, kPlanWidth}).with_dtype<int32_t>().with_device(device).verify(plan);
    TensorMatcher({topk_ids.size(0), topk_ids.size(1)}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    RuntimeCheck(topk_ids.is_contiguous() && plan.is_contiguous() && local_ids.is_contiguous(), "tensors not contiguous");
    const auto params = RemapParams{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .plan = static_cast<const int32_t*>(plan.data_ptr()),
        .local_ids = static_cast<int32_t*>(local_ids.data_ptr()),
        .numel = static_cast<int32_t>(topk_ids.numel()),
        .topk = static_cast<int32_t>(topk_ids.size(1)),
        .num_experts = static_cast<int32_t>(plan.size(0)),
        .per_rank = static_cast<int32_t>(plan.size(0) / ranks),
        .rank = static_cast<int32_t>(rank),
    };
    if (params.numel == 0) return;
    constexpr int kThreads = 256;
    LaunchKernel(dim3((params.numel + kThreads - 1) / kThreads), kThreads, device.unwrap())(remap_kernel, params);
  }

  /// The helper's return of the rows it computed for other ranks' experts: `outputs` [routes,
  /// width], this rank's alignment, and `owners` [ranks, 3]: the addresses of every rank's return
  /// buffer (ids, rows, flags), mapped into this process. The signal follows the rows.
  static void push(
      const tvm::ffi::TensorView slots,
      const tvm::ffi::TensorView plan,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView counts,
      const tvm::ffi::TensorView owners,
      const tvm::ffi::TensorView outputs,
      const int64_t block_rows,
      const int64_t per_rank) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(slots);
    TensorMatcher({-1, kPlanWidth}).with_dtype<int32_t>().with_device(device).verify(plan);
    TensorMatcher({-1, 3}).with_dtype<int64_t>().with_device(device).verify(owners);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(counts);
    RuntimeCheck(outputs.is_contiguous() && owners.is_contiguous() && plan.is_contiguous(), "tensors not contiguous");
    const auto params = PushParams{
        .slots = static_cast<const int32_t*>(slots.data_ptr()),
        .plan = static_cast<const int32_t*>(plan.data_ptr()),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .owners = static_cast<const int64_t*>(owners.data_ptr()),
        .outputs = static_cast<const char*>(outputs.data_ptr()),
        .num_routes = static_cast<int32_t>(outputs.size(0)),
        .row_bytes = static_cast<int32_t>(outputs.size(1) * (outputs.dtype().bits / 8)),
        .block_rows = static_cast<int32_t>(block_rows),
        .per_rank = static_cast<int32_t>(per_rank),
    };
    RuntimeCheck(params.row_bytes % sizeof(uint4) == 0, "rows are not whole 16-byte vectors");
    const auto num_slots = static_cast<unsigned>(slots.size(0));
    constexpr int kThreads = 256;
    const auto columns = static_cast<unsigned>(2 * runtime::get_sm_count(outputs.device().device_id));
    LaunchKernel(dim3(columns, num_slots), kThreads, device.unwrap())(push_kernel, params);
    LaunchKernel(dim3(num_slots), kThreads, device.unwrap())(signal_kernel, params);
  }

  /// The owner's side: wait for the helpers of this rank's experts (`plan`: this rank's rows of
  /// the plan, with at most `max_helped` helped experts), then put the returned rows into
  /// `outputs`. `returned`: this rank's own buffer.
  static void collect(
      const tvm::ffi::TensorView plan,
      const tvm::ffi::TensorView returned_ids,
      const tvm::ffi::TensorView returned_rows,
      const tvm::ffi::TensorView returned_flags,
      const tvm::ffi::TensorView outputs,
      const int64_t block_rows,
      const int64_t max_helped) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, kPlanWidth}).with_dtype<int32_t>().with_device(device).verify(plan);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(returned_ids);
    TensorMatcher({plan.size(0)}).with_dtype<int32_t>().with_device(device).verify(returned_flags);
    RuntimeCheck(plan.is_contiguous() && outputs.is_contiguous() && returned_rows.is_contiguous(), "tensors not contiguous");
    RuntimeCheck(
        returned_rows.size(1) == outputs.size(1) && returned_rows.dtype().bits == outputs.dtype().bits,
        "returned rows are not rows of the outputs");
    const auto params = CollectParams{
        .plan = static_cast<const int32_t*>(plan.data_ptr()),
        .returned = {static_cast<int32_t*>(returned_ids.data_ptr()),
                     static_cast<char*>(returned_rows.data_ptr()),
                     static_cast<int32_t*>(returned_flags.data_ptr())},
        .outputs = static_cast<char*>(outputs.data_ptr()),
        .num_routes = static_cast<int32_t>(outputs.size(0)),
        .row_bytes = static_cast<int32_t>(outputs.size(1) * (outputs.dtype().bits / 8)),
        .block_rows = static_cast<int32_t>(block_rows),
        .per_rank = static_cast<int32_t>(plan.size(0)),
    };
    constexpr int kThreads = 256;
    const auto columns = static_cast<unsigned>(2 * runtime::get_sm_count(outputs.device().device_id));
    LaunchKernel(dim3(1), 1, device.unwrap())(wait_kernel, params);
    const auto helped = static_cast<unsigned>(std::min<int64_t>(max_helped, params.per_rank));
    LaunchKernel(dim3(columns, helped), kThreads, device.unwrap())(scatter_kernel, params);
    LaunchKernel(dim3(1), kThreads, device.unwrap())(clear_kernel, params);
  }

  /// `scratch_i` holds `slots` experts of the i-th tensor; `owners` the address of that tensor on
  /// every rank (valid in this process), experts in the same layout.
  static void pull(
      const tvm::ffi::TensorView slots,
      const tvm::ffi::TensorView owners,
      const tvm::ffi::TensorView scratch_0,
      const tvm::ffi::TensorView scratch_1,
      const tvm::ffi::TensorView scratch_2,
      const tvm::ffi::TensorView scratch_3,
      const tvm::ffi::TensorView scratch_4,
      const tvm::ffi::TensorView scratch_5,
      const int64_t per_rank) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(slots);
    TensorMatcher({-1, kParts}).with_dtype<int64_t>().with_device(device).verify(owners);
    RuntimeCheck(slots.is_contiguous() && owners.is_contiguous(), "tensors not contiguous");
    const tvm::ffi::TensorView* scratch[kParts] = {&scratch_0, &scratch_1, &scratch_2, &scratch_3, &scratch_4, &scratch_5};
    auto params = PullParams{
        .slots = static_cast<const int32_t*>(slots.data_ptr()),
        .owners = static_cast<const int64_t*>(owners.data_ptr()),
        .per_rank = static_cast<int32_t>(per_rank),
    };
    const int64_t num_slots = slots.size(0);
    for (int part = 0; part < kParts; ++part) {
      const auto& t = *scratch[part];
      RuntimeCheck(t.is_contiguous() && t.size(0) == num_slots, "scratch tensor ", part, " does not hold the slots");
      params.scratch[part] = static_cast<char*>(t.data_ptr());
      params.bytes[part] = static_cast<int64_t>(t.numel()) / num_slots * (t.dtype().bits / 8);
    }
    constexpr int kThreads = 256, kColumns = 128;
    LaunchKernel(dim3(kColumns, static_cast<unsigned>(num_slots)), kThreads, device.unwrap())(pull_kernel, params);
  }
};

}  // namespace ep_balance
}  // namespace sglang
