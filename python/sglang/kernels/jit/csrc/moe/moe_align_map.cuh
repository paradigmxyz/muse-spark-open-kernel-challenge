/**
 * \brief moe_align_block_size with the holder pick and the expert map folded in, for small EP verify batches:
 * mapped_ids = each pair's picked local id (-1 kept), aligned as moe_align_small_numel over num_buckets buckets
 * (bucket 0: unmapped pairs). Within a bucket pairs keep pair-index order, so the result is deterministic. Pair
 * i = r * kThreads + tid (round r); virtual warp v = r * kWarps + warp holds pairs [32 v, 32 v + 32). Shared memory:
 * uint16 counts [kVirtual][num_buckets], then int32 offsets [num_buckets].
 * The holder pick (rank q's spare holds replica[q]): alike on every rank, a rank's load is its distinct touched home
 * experts; touched copies go busiest home first (ties: lower copy rank), each moved when load[copy] + 1 < load[home],
 * to the spare (local id L) there and -1 at home. hist[e] += touched. The map holds this rank's home range only.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace align_map {
inline constexpr uint32_t kMaxBuckets = 2048;
inline constexpr int64_t kMaxSmemBytes = 47 * 1024;

constexpr int64_t align_map_smem_bytes(int64_t threads, int64_t rounds, int64_t num_buckets) {
  return (threads / device::kWarpThreads * rounds * num_buckets + 1) / 2 * 4 + num_buckets * 4;
}

struct AlignMapParams {
  const int32_t* topk_ids;
  const int32_t* __restrict__ expert_map;
  int32_t* mapped_ids;
  int32_t* __restrict__ sorted_ids;
  int32_t* __restrict__ expert_ids;
  int32_t* __restrict__ num_post;
  uint32_t numel;
  uint32_t num_buckets;
  int32_t block_size;
  const int32_t* __restrict__ replica;
  int32_t* __restrict__ hist;
  int32_t num_ranks, local;
};

inline constexpr uint32_t kPickMaxExperts = 256;

template <uint32_t kThreads, uint32_t kRounds>
__device__ __forceinline__ void count(
    const AlignMapParams& p,
    uint16_t* s_count,
    int32_t (&bucket)[kRounds],
    int32_t (&lane_rank)[kRounds],
    uint32_t (&same)[kRounds],
    const int32_t (&picked)[kRounds]) {
  constexpr uint32_t kWarps = kThreads / device::kWarpThreads;
  const uint32_t tid = threadIdx.x, lane = tid % device::kWarpThreads, warp_id = tid / device::kWarpThreads,
                 nb = p.num_buckets;
#pragma unroll
  for (uint32_t r = 0; r < kRounds; ++r) {
    const uint32_t i = r * kThreads + tid;
    bucket[r] = -1;
    if (i < p.numel) bucket[r] = (p.mapped_ids[i] = picked[r]) + 1;
    same[r] = __match_any_sync(~0u, bucket[r]);
    lane_rank[r] = __popc(same[r] & ((1u << lane) - 1u));
  }
  __syncthreads();
#pragma unroll
  for (uint32_t r = 0; r < kRounds; ++r)
    if (bucket[r] >= 0 && lane_rank[r] == 0) s_count[(r * kWarps + warp_id) * nb + bucket[r]] = __popc(same[r]);
  __syncthreads();
}

template <uint32_t kThreads, uint32_t kRounds>
__device__ __forceinline__ void
scan(const AlignMapParams& p, const uint16_t* s_count, int32_t* s_offset, int32_t* s_warp, int32_t& s_total) {
  constexpr uint32_t kWarps = kThreads / device::kWarpThreads, kVirtual = kWarps * kRounds,
                     kPerThread = kMaxBuckets / kThreads;
  const uint32_t tid = threadIdx.x, lane = tid % device::kWarpThreads, warp_id = tid / device::kWarpThreads,
                 nb = p.num_buckets;
  const int32_t bs = p.block_size;
  int32_t padded[kPerThread], local = 0;
#pragma unroll
  for (uint32_t k = 0; k < kPerThread; ++k) {
    int32_t c = 0;
    for (uint32_t w = 0; tid * kPerThread + k < nb && w < kVirtual; ++w)
      c += s_count[w * nb + tid * kPerThread + k];
    local += padded[k] = (c + bs - 1) / bs * bs;
  }
  const int32_t incl = device::warp::inclusive_sum(local);
  if (lane == 31) s_warp[warp_id] = incl;
  __syncthreads();
  if (warp_id == 0) {
    const int32_t w = lane < kWarps ? s_warp[lane] : 0;
    const int32_t w_incl = device::warp::inclusive_sum(w);
    if (lane < kWarps) s_warp[lane] = w_incl - w;
  }
  __syncthreads();
  int32_t offset = s_warp[warp_id] + incl - local;
#pragma unroll
  for (uint32_t k = 0; k < kPerThread; ++k) {
    const uint32_t b = tid * kPerThread + k;
    if (b < nb) {
      s_offset[b] = offset;
      for (int32_t blk = offset / bs; blk < (offset + padded[k]) / bs; ++blk)
        p.expert_ids[blk] = static_cast<int32_t>(b) - 1;
      if (b == nb - 1) s_total = p.num_post[0] = offset + padded[k];
    }
    offset += padded[k];
  }
  __syncthreads();
}

template <uint32_t kThreads>
__device__ __forceinline__ void pad(const AlignMapParams& p, int32_t total) {
  for (int32_t i = threadIdx.x; i < total; i += kThreads)
    p.sorted_ids[i] = static_cast<int32_t>(p.numel);
  __syncthreads();
}

template <uint32_t kThreads, uint32_t kRounds>
__device__ __forceinline__ void scatter(
    const AlignMapParams& p,
    const uint16_t* s_count,
    const int32_t* s_offset,
    const int32_t (&bucket)[kRounds],
    const int32_t (&lane_rank)[kRounds]) {
  constexpr uint32_t kWarps = kThreads / device::kWarpThreads;
  const uint32_t tid = threadIdx.x, warp_id = tid / device::kWarpThreads, nb = p.num_buckets;
#pragma unroll
  for (uint32_t r = 0; r < kRounds; ++r) {
    if (bucket[r] < 0) continue;
    int32_t rank = lane_rank[r];
    for (uint32_t v = 0; v < r * kWarps + warp_id; ++v)
      rank += s_count[v * nb + bucket[r]];
    p.sorted_ids[s_offset[bucket[r]] + rank] = static_cast<int32_t>(r * kThreads + tid);
  }
}

template <uint32_t kThreads, uint32_t kRounds>
__device__ __forceinline__ void holder_pick(const AlignMapParams& p, int32_t (&local_id)[kRounds]) {
  constexpr uint32_t kWords = kPickMaxExperts / 4;
  __shared__ uint32_t s_flag[kWords];
  __shared__ int32_t s_load[device::kWarpThreads], s_moved[device::kWarpThreads];
  const uint32_t tid = threadIdx.x;
  const int32_t R = p.num_ranks, L = p.local;
  int32_t id[kRounds];
#pragma unroll
  for (uint32_t r = 0; r < kRounds; ++r) {
    const uint32_t i = r * kThreads + tid;
    id[r] = i < p.numel ? p.topk_ids[i] : -1;
    local_id[r] = id[r] >= 0 ? p.expert_map[id[r]] : -1;
  }
  int32_t copy = -1;
  if (tid < static_cast<uint32_t>(R)) copy = p.replica[tid];
  for (uint32_t w = tid; w < kWords; w += kThreads)
    s_flag[w] = 0;
  __syncthreads();
  auto* flag = reinterpret_cast<uint8_t*>(s_flag);
#pragma unroll
  for (uint32_t r = 0; r < kRounds; ++r)
    if (id[r] >= 0) flag[id[r]] = 1;
  __syncthreads();
  if (tid < device::kWarpThreads) {
    int32_t home = -1, mine = -1;
    if (tid < static_cast<uint32_t>(R)) {
      int32_t n = 0;
      for (int32_t w = static_cast<int32_t>(tid) * L / 4, end = w + L / 4; w < end; ++w)
        n += __popc(s_flag[w]);
      s_load[tid] = n;
      s_moved[tid] = -1;
      if (copy >= 0 && copy < R * L && flag[copy]) {
        home = copy / L;
        mine = home != static_cast<int32_t>(tid) ? copy : -1;
      }
    }
    __syncwarp();
    for (int32_t round = 0; round < R; ++round) {
      const int32_t key = mine >= 0 ? s_load[home] * 64 + (63 - static_cast<int32_t>(tid)) : -1;
      const int32_t top = __reduce_max_sync(~0u, key);
      if (top < 0) break;
      if (key == top) {
        if (s_load[tid] + 1 < s_load[home]) {
          --s_load[home];
          ++s_load[tid];
          s_moved[tid] = mine;
        }
        mine = -1;
      }
      __syncwarp();
    }
  } else if (p.hist != nullptr) {
    for (int32_t e = tid - device::kWarpThreads; e < R * L; e += kThreads - device::kWarpThreads)
      if (flag[e]) atomicAdd(p.hist + e, 1);
  }
  __syncthreads();
#pragma unroll
  for (uint32_t r = 0; r < kRounds; ++r)
    for (int32_t q = 0; id[r] >= 0 && q < R; ++q)
      if (s_moved[q] == id[r]) local_id[r] = p.expert_map[q * L] >= 0 ? L : -1;
}

}  // namespace align_map

/// \brief One CTA: holder pick, count, scan, pad, scatter.
template <uint32_t kThreads, uint32_t kRounds, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) moe_align_map_kernel(const align_map::AlignMapParams __grid_constant__ p) {
  constexpr uint32_t kWarps = kThreads / device::kWarpThreads, kVirtual = kWarps * kRounds;
  static_assert(kThreads % device::kWarpThreads == 0, "whole warps");
  static_assert(align_map::kMaxBuckets % kThreads == 0, "the scan gives each thread kMaxBuckets / kThreads buckets");
  static_assert(kWarps <= device::kWarpThreads, "the scan's second level is one warp");
  extern __shared__ int32_t smem[];
  const uint32_t nb = p.num_buckets;
  auto* s_count = reinterpret_cast<uint16_t*>(smem);
  int32_t* s_offset = smem + (kVirtual * nb + 1) / 2;
  __shared__ int32_t s_warp[kWarps], s_total;
  for (uint32_t i = threadIdx.x; i < kVirtual * nb; i += kThreads)
    s_count[i] = 0;
  device::PDLWaitPrimary<kUsePDL>();

  int32_t bucket[kRounds], lane_rank[kRounds];
  uint32_t same[kRounds];
  int32_t picked[kRounds];
  align_map::holder_pick<kThreads, kRounds>(p, picked);
  align_map::count<kThreads, kRounds>(p, s_count, bucket, lane_rank, same, picked);
  align_map::scan<kThreads, kRounds>(p, s_count, s_offset, s_warp, s_total);
  align_map::pad<kThreads>(p, s_total);
  align_map::scatter<kThreads, kRounds>(p, s_count, s_offset, bucket, lane_rank);
  device::PDLTriggerSecondary<kUsePDL>();
}

template <uint32_t kThreads, uint32_t kRounds, bool kUsePDL>
struct AlignMapKernel {
  using TV = tvm::ffi::TensorView;
  /// \brief Checks the inputs, then launches one CTA.
  static void
  run(TV topk_ids,
      TV expert_map,
      TV mapped_ids,
      TV sorted_ids,
      TV expert_ids,
      TV num_post,
      int64_t num_buckets,
      int64_t block_size,
      TV replica,
      tvm::ffi::Optional<TV> hist) {
    using namespace host;
    auto N = SymbolicSize{"numel"}, E = SymbolicSize{"num_experts"}, S = SymbolicSize{"sorted_ids"},
         B = SymbolicSize{"expert_ids"}, P = SymbolicSize{"num_post"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(topk_ids).verify(mapped_ids);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(expert_map);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device).verify(num_post);
    auto R = SymbolicSize{"ranks"};
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(replica);
    const int64_t numel = N.unwrap(), smem = align_map::align_map_smem_bytes(kThreads, kRounds, num_buckets);
    CHECK_HOST(numel <= kThreads * kRounds) << "moe_align_map: numel " << numel << " > " << kThreads * kRounds;
    CHECK_HOST(numel > 0) << "moe_align_map: no pairs";
    CHECK_HOST(num_buckets <= align_map::kMaxBuckets)
        << "moe_align_map: num_buckets " << num_buckets << " > " << align_map::kMaxBuckets;
    CHECK_HOST(smem <= align_map::kMaxSmemBytes)
        << "moe_align_map: shared memory " << smem << " B > " << align_map::kMaxSmemBytes;
    CHECK_HOST(block_size > 0) << "moe_align_map: block_size " << block_size;
    const int64_t max_padded = std::min(numel * block_size, numel + num_buckets * (block_size - 1));
    CHECK_HOST(S.unwrap() >= max_padded) << "moe_align_map: sorted_ids " << S.unwrap() << " < " << max_padded;
    CHECK_HOST(B.unwrap() >= max_padded / block_size)
        << "moe_align_map: expert_ids " << B.unwrap() << " < " << max_padded / block_size;
    CHECK_HOST(P.unwrap() == 1) << "moe_align_map: num_post size " << P.unwrap();
    const int64_t ranks = R.unwrap(), global = E.unwrap(), local = global / std::max<int64_t>(ranks, 1);
    CHECK_HOST(global <= align_map::kPickMaxExperts && 0 < ranks && ranks <= device::kWarpThreads)
        << "moe_align_map: holder pick over " << ranks << " ranks, " << global << " experts";
    CHECK_HOST(local % 4 == 0 && ranks * local == global && local + 2 <= num_buckets)
        << "moe_align_map: " << ranks << " x " << local << " experts, " << num_buckets << " buckets";
    auto ptr = [](TV t) { return static_cast<int32_t*>(t.data_ptr()); };
    align_map::AlignMapParams params{
        ptr(topk_ids),
        ptr(expert_map),
        ptr(mapped_ids),
        ptr(sorted_ids),
        ptr(expert_ids),
        ptr(num_post),
        static_cast<uint32_t>(numel),
        static_cast<uint32_t>(num_buckets),
        static_cast<int32_t>(block_size),
        ptr(replica),
        nullptr,
        static_cast<int32_t>(ranks),
        static_cast<int32_t>(local)};
    if (hist.has_value()) {
      TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(hist.value());
      params.hist = ptr(hist.value());
    }
    LaunchKernel(dim3(1), kThreads, device.unwrap(), smem)
        .enable_pdl(kUsePDL)(moe_align_map_kernel<kThreads, kRounds, kUsePDL>, params);
  }
};

}  // namespace sglang
