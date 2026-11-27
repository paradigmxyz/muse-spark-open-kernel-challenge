/// \brief Hot-expert load balancing for EP MoE over gathered tokens; every rank derives the same plan.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::hot_expert {

constexpr int kSplitThreads = 1024;
constexpr int kMaxRanks = 8;
constexpr int kMaxExperts = 1024;
// One warp of the split CTA serves each replica.
constexpr int kMaxReplicas = kSplitThreads / 32;
// A replicated expert's routes are counted per span of consecutive routes, so finding its cut scans one span.
constexpr int kSpans = 128;
// Simulated on captured prefill routing: 2 passes leave 1.3-1.5x the wait of 4, 8 gain under a tenth.
constexpr int kReplicaPasses = 4;

struct SplitParams {
  const int32_t* __restrict__ topk_ids;  // [num_routes] physical expert ids; others pass through unchanged
  int32_t* __restrict__ out_ids;         // [num_routes] ids; a replica's routes read its spare slot
  // [num_replicas] (distinct home slot, spare slot num_experts + rank * spares_per_rank + j) in plan order, -1 pads
  const int2* __restrict__ replica_pairs;
  // [num_ranks + 2] or null: a job's time on each rank in percent, then this rank's plan ticks and launches
  int32_t* __restrict__ rank_times;
  int32_t num_replicas;
  int32_t spares_per_rank;
  int32_t num_routes;
  int32_t num_experts;
  int32_t num_ranks;
  int32_t block_m;  // routes per wgmma job
};

/// \brief Jobs each replica takes off its expert's home rank, up to all of the expert's jobs.
SGL_DEVICE void plan_replicas(
    int32_t num_replicas, const int2* ranks, const int32_t* expert_jobs, int32_t* jobs, int32_t* replica_jobs) {
  for (int32_t i = 0; i < num_replicas; ++i)
    replica_jobs[i] = 0;
  for (int32_t pass = 0; pass < kReplicaPasses; ++pass) {
    for (int32_t i = 0; i < num_replicas; ++i) {
      const int32_t home = ranks[i].x, spare = ranks[i].y;
      const int32_t gap = jobs[home] - jobs[spare];
      // Negative: jobs go back to the home rank.
      const int32_t step = gap >= 0 ? min(gap / 2, expert_jobs[i] - replica_jobs[i]) : -min(-gap / 2, replica_jobs[i]);
      replica_jobs[i] += step;
      jobs[home] -= step;
      jobs[spare] += step;
    }
  }
}

__global__ __launch_bounds__(kSplitThreads) void hot_expert_split_kernel(const SplitParams __grid_constant__ p) {
  __shared__ int32_t counts[kMaxExperts];
  __shared__ int32_t jobs[kMaxRanks];
  __shared__ int8_t replica_of[kMaxExperts];
  __shared__ int32_t span_counts[kSpans * kMaxReplicas];  // [span][replica] routes of the replica's home slot
  __shared__ int2 replica_ranks[kMaxReplicas];
  __shared__ int32_t replica_expert_jobs[kMaxReplicas];
  __shared__ int32_t replica_cut[kMaxReplicas];  // jobs planned, then the route index the redirect stops at
  const int32_t tid = threadIdx.x, replica = tid / 32, lane = tid % 32;
  const int32_t local = p.num_experts / p.num_ranks;
  const int32_t span_routes = (p.num_routes + kSpans - 1) / kSpans;
  const int2 pair = replica < p.num_replicas ? p.replica_pairs[replica] : make_int2(-1, -1);
  for (int32_t e = tid; e < p.num_experts; e += blockDim.x) {
    counts[e] = 0;
    replica_of[e] = -1;
  }
  for (int32_t i = tid; i < kSpans * kMaxReplicas; i += blockDim.x)
    span_counts[i] = 0;
  if (tid < kMaxRanks) jobs[tid] = 0;
  __syncthreads();
  if (pair.x >= 0 && lane == 0) replica_of[pair.x] = static_cast<int8_t>(replica);
  __syncthreads();
  // Ids outside [0, num_experts) are not counted and pass through unchanged.
  int32_t* span = span_counts;
  for (int32_t r = tid, span_end = span_routes; r < p.num_routes; r += blockDim.x) {
    for (; r >= span_end; span_end += span_routes)
      span += kMaxReplicas;
    const int32_t id = p.topk_ids[r];
    if (id < 0 || id >= p.num_experts) continue;
    atomicAdd(replica_of[id] < 0 ? &counts[id] : &span[replica_of[id]], 1);
  }
  __syncthreads();
  if (replica < p.num_replicas && lane == 0) {
    int32_t routes = 0;
    for (int32_t s = 0; s < kSpans; ++s)
      routes += span_counts[s * kMaxReplicas + replica];
    // An unused replica is a pair of rank 0 with itself: the plan passes over it.
    replica_ranks[replica] =
        pair.x < 0 ? make_int2(0, 0) : make_int2(pair.x / local, (pair.y - p.num_experts) / p.spares_per_rank);
    replica_expert_jobs[replica] = (routes + p.block_m - 1) / p.block_m;
    if (pair.x >= 0) counts[pair.x] = routes;
  }
  __syncthreads();
  for (int32_t e = tid; e < p.num_experts; e += blockDim.x)
    atomicAdd(&jobs[e / local], (counts[e] + p.block_m - 1) / p.block_m);
  __syncthreads();
  if (tid == 0) {
    // With a table the plan levels the ranks' times: a rank's load is its jobs x its time a job.
    for (int32_t r = 0; p.rank_times && r < p.num_ranks; ++r)
      jobs[r] = jobs[r] * p.rank_times[r] / 100;
    uint64_t start, end;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    plan_replicas(p.num_replicas, replica_ranks, replica_expert_jobs, jobs, replica_cut);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
    if (p.rank_times) {
      // The plan is the same cycles on every rank, so its time is the card's clock; the timer steps by 32 ns (H200).
      p.rank_times[p.num_ranks] += static_cast<int32_t>((end - start) >> 5);
      p.rank_times[p.num_ranks + 1] += 1;
    }
  }
  __syncthreads();
  if (pair.x >= 0) {
    // The replica takes the expert's first routes: whole spans, then the span the cut is in, 32 routes a step.
    // A part-filled last job ends at the expert's last route.
    int32_t routes = min(replica_cut[replica] * p.block_m, counts[pair.x]), r = 0;
    for (const int32_t* count = &span_counts[replica]; *count < routes; count += kMaxReplicas, r += span_routes)
      routes -= *count;
    while (routes > 0) {
      uint32_t hits = __ballot_sync(0xffffffffu, r + lane < p.num_routes && p.topk_ids[r + lane] == pair.x);
      const int32_t found = __popc(hits);
      if (found < routes) {
        routes -= found;
        r += 32;
        continue;
      }
      for (; routes > 1; --routes)
        hits &= hits - 1;
      r += __ffs(hits);
      routes = 0;
    }
    if (lane == 0) replica_cut[replica] = r;
  }
  __syncthreads();
  for (int32_t r = tid; r < p.num_routes; r += blockDim.x) {
    const int32_t id = p.topk_ids[r];
    const int32_t replica_id = id >= 0 && id < p.num_experts ? replica_of[id] : -1;
    p.out_ids[r] = replica_id >= 0 && r < replica_cut[replica_id] ? p.replica_pairs[replica_id].y : id;
  }
}

}  // namespace device::hot_expert

struct HotExpertSplit {
  /// \brief Plan this batch's replica shares and redirect their routes (one CTA).
  static void split(
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView out_ids,
      int64_t num_experts,
      int64_t num_ranks,
      int64_t block_m,
      tvm::ffi::TensorView replica_pairs,
      int64_t spares_per_rank,
      tvm::ffi::Optional<tvm::ffi::TensorView> rank_times) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto tokens = SymbolicSize{"num_tokens"};
    auto top_k = SymbolicSize{"top_k"};
    auto num_replicas = SymbolicSize{"num_replicas"};
    TensorMatcher({tokens, top_k}).with_dtype<int32_t>().with_device(device).verify(topk_ids).verify(out_ids);
    TensorMatcher({num_replicas, 2}).with_dtype<int32_t>().with_device(device).verify(replica_pairs);
    if (rank_times.has_value())
      TensorMatcher({num_ranks + 2}).with_dtype<int32_t>().with_device(device).verify(rank_times.value());
    CHECK_HOST(
        num_ranks <= device::hot_expert::kMaxRanks && num_experts <= device::hot_expert::kMaxExperts &&
        num_experts % num_ranks == 0 && num_replicas.unwrap() <= device::hot_expert::kMaxReplicas &&
        spares_per_rank > 0)
        << "hot_expert_split: " << num_experts << " experts over " << num_ranks << " ranks, " << num_replicas.unwrap()
        << " replicas, " << spares_per_rank << " spares per rank";
    auto params = device::hot_expert::SplitParams{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .out_ids = static_cast<int32_t*>(out_ids.data_ptr()),
        .replica_pairs = static_cast<const int2*>(replica_pairs.data_ptr()),
        .rank_times = rank_times.has_value() ? static_cast<int32_t*>(rank_times.value().data_ptr()) : nullptr,
        .num_replicas = static_cast<int32_t>(num_replicas.unwrap()),
        .spares_per_rank = static_cast<int32_t>(spares_per_rank),
        .num_routes = static_cast<int32_t>(tokens.unwrap() * top_k.unwrap()),
        .num_experts = static_cast<int32_t>(num_experts),
        .num_ranks = static_cast<int32_t>(num_ranks),
        .block_m = static_cast<int32_t>(block_m),
    };
    LaunchKernel(1, device::hot_expert::kSplitThreads, device.unwrap())(
        device::hot_expert::hot_expert_split_kernel, params);
  }
};

}  // namespace sglang
