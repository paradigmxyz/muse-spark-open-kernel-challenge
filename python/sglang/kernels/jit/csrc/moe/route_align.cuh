/**
 * \brief expert_map[topk_ids] and moe_align_block_size's buckets for Marlin, in one launch.
 *
 * One CTA of 1,024 threads. Bucket 0 holds the routes to other ranks' experts (local id -1), bucket 1 + e local
 * expert e, the "+1 offset" convention of moe_align_block_size under expert parallelism. Writes, below n_padded, what
 * moe_align_block_size(local_ids, block_size, num_global_experts) writes, one draw of its atomics order from 65
 * routes: each bucket's routes in route order, then pads (= numel) up to a multiple of block_size; block_experts[j] =
 * bucket - 1; n_padded; and local_ids, which SiLU and the norm read. Nothing at or beyond n_padded is written: Marlin
 * reads below it only.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang::moe_route_align {

namespace details {

constexpr int32_t kThreads = 1024;
constexpr int32_t kWarps = kThreads / 32;
constexpr int32_t kMaxBuckets = 64;          // local experts + 1
constexpr int32_t kPitch = kMaxBuckets + 1;  // per-warp count rows: a warp reading one bucket's column hits 32 banks
constexpr int32_t kMaxGlobal = 256;          // global expert ids

/// \tparam ITERS chunks of 1,024 routes: 1, 2 or 4.
template <int32_t ITERS>
__global__ void __launch_bounds__(kThreads) route_align_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ local_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ block_experts,
    int32_t* __restrict__ n_padded,
    int32_t numel,
    int32_t n_global,
    int32_t block_size,
    int32_t n_buckets) {
  __shared__ int32_t s_map[kMaxGlobal];
  // Routes per (chunk, warp, bucket); then their exclusive prefix per bucket.
  __shared__ int32_t s_wcnt[ITERS][kWarps][kPitch];
  __shared__ int32_t s_cnt[kMaxBuckets];
  __shared__ int32_t s_off[kMaxBuckets + 1];
  const int32_t tid = threadIdx.x, warp = tid >> 5, lane = device::warp::get_lane_id();

  // Route i = it * 1024 + tid. Both global reads are issued before the first wait.
  int32_t gid[ITERS];
#pragma unroll
  for (int32_t it = 0; it < ITERS; ++it) {
    const int32_t i = it * kThreads + tid;
    gid[it] = i < numel ? topk_ids[i] : 0;
  }
  for (int32_t e = tid; e < n_global; e += kThreads)
    s_map[e] = expert_map[e];
  for (int32_t k = tid; k < ITERS * kWarps * kPitch; k += kThreads)
    (&s_wcnt[0][0][0])[k] = 0;
  __syncthreads();

  // Bucket of each route, its rank among the earlier lanes of its warp with its bucket, and per warp the bucket's
  // count.
  int32_t bkt[ITERS], rnk[ITERS];
#pragma unroll
  for (int32_t it = 0; it < ITERS; ++it) {
    const int32_t i = it * kThreads + tid;
    int32_t b = n_buckets;  // a lane past the last route: never counted, never written
    if (i < numel) {
      const int32_t l = gid[it] < 0 ? -1 : s_map[gid[it]];  // a dropped route stays dropped, as in the map lookup
      local_ids[i] = l;
      b = l + 1;
    }
    const unsigned peers = __match_any_sync(0xffffffffu, b);
    rnk[it] = __popc(peers & ((1u << lane) - 1u));
    bkt[it] = b;
    if (b < n_buckets && rnk[it] == 0) s_wcnt[it][warp][b] = __popc(peers);
  }
  __syncthreads();

  // Per bucket (one warp each, lane = warp of the count): exclusive prefix over (chunk, warp), in route order; the
  // total.
  for (int32_t b = warp; b < n_buckets; b += kWarps) {
    int32_t carry = 0;
#pragma unroll
    for (int32_t it = 0; it < ITERS; ++it) {
      const int32_t v = s_wcnt[it][lane][b];
      const int32_t incl = device::warp::inclusive_sum(v, lane);
      s_wcnt[it][lane][b] = carry + incl - v;
      carry += device::warp::broadcast(incl, 31);
    }
    if (lane == 0) s_cnt[b] = carry;
  }
  __syncthreads();

  // Bucket offsets: exclusive prefix of the padded counts (buckets 0-31 on the lanes, then 32-63).
  if (warp == 0) {
    const int32_t c0 = lane < n_buckets ? s_cnt[lane] : 0;
    const int32_t c1 = lane + 32 < n_buckets ? s_cnt[lane + 32] : 0;
    const int32_t p0 = (c0 + block_size - 1) / block_size * block_size;
    const int32_t p1 = (c1 + block_size - 1) / block_size * block_size;
    const int32_t i0 = device::warp::inclusive_sum(p0, lane);
    const int32_t t0 = device::warp::broadcast(i0, 31);
    const int32_t i1 = device::warp::inclusive_sum(p1, lane);
    s_off[lane] = i0 - p0;
    s_off[lane + 32] = t0 + i1 - p1;
    if (lane == 31) s_off[kMaxBuckets] = t0 + i1;
  }
  __syncthreads();

  const int32_t total = s_off[kMaxBuckets];
  if (tid == 0) n_padded[0] = total;
#pragma unroll
  for (int32_t it = 0; it < ITERS; ++it) {
    const int32_t i = it * kThreads + tid;
    if (i < numel) {
      const int32_t b = bkt[it];
      sorted_ids[s_off[b] + s_wcnt[it][warp][b] + rnk[it]] = i;
    }
  }
  // Pads: the tail of each bucket's last block.
  for (int32_t k = tid; k < n_buckets * block_size; k += kThreads) {
    const int32_t b = k / block_size;
    const int32_t p = s_off[b] + s_cnt[b] + k % block_size;
    if (p < s_off[b + 1]) sorted_ids[p] = numel;
  }
  // The bucket holding each block: buckets ending at or before it.
  for (int32_t j = tid; j * block_size < total; j += kThreads) {
    const int32_t start = j * block_size;
    int32_t lo = 0, hi = n_buckets;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_off[mid + 1] <= start)
        lo = mid + 1;
      else
        hi = mid;
    }
    block_experts[j] = lo - 1;
  }
}

}  // namespace details

}  // namespace sglang::moe_route_align

namespace sglang {

/// \brief One MoE call's map and align; every tensor int32, contiguous, on one CUDA device.
/// \param topk_ids [M, K] global expert ids in [-1, G), 1 to 4,096 routes.
/// \param expert_map [G] global id -> local id in [-1, n_buckets - 2], G <= 256; other values are not checked.
/// \param local_ids [M, K] out: expert_map[topk_ids].
/// \param sorted_ids [P] out: sized as moe_align_block_size sizes it (Marlin sizes its reduce buffer from P).
/// \param block_experts [cdiv(P, block_size)] out.
/// \param n_padded [1] out.
/// \param block_size Marlin's block size, at most 64.
/// \param n_buckets local experts + 1, at most 64.
/// \tparam ITERS chunks of 1,024 routes, from moe_route_align.route_chunks: 1, 2 or 4.
template <int32_t ITERS>
struct MoeRouteAlign {
  static_assert(ITERS == 1 || ITERS == 2 || ITERS == 4);

  static void
  run(tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView expert_map,
      tvm::ffi::TensorView local_ids,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView block_experts,
      tvm::ffi::TensorView n_padded,
      int64_t block_size,
      int64_t n_buckets) {
    using namespace host;
    constexpr int64_t kThreads = moe_route_align::details::kThreads;

    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"top_k"};
    auto G = SymbolicSize{"num_global_experts"};
    auto P = SymbolicSize{"max_num_tokens_padded"};
    auto B = SymbolicSize{"max_num_blocks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    TensorMatcher({G}).with_dtype<int32_t>().with_device(device).verify(expert_map);
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(block_experts);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(n_padded);

    const int64_t numel = M.unwrap() * K.unwrap();
    CHECK_HOST(numel > ITERS / 2 * kThreads && numel <= ITERS * kThreads)
        << "moe_route_align<" << ITERS << ">: " << numel << " routes, outside this instantiation's ("
        << ITERS / 2 * kThreads << ", " << ITERS * kThreads << "]";
    CHECK_HOST(G.unwrap() <= moe_route_align::details::kMaxGlobal) << "moe_route_align: at most 256 global experts";
    CHECK_HOST(n_buckets >= 1 && n_buckets <= moe_route_align::details::kMaxBuckets)
        << "moe_route_align: 1 to 64 buckets, got " << n_buckets;
    CHECK_HOST(block_size >= 1 && block_size <= 64) << "moe_route_align: block size 1 to 64, got " << block_size;
    // The most the kernel writes: every bucket's routes padded to a block multiple.
    const int64_t most = std::min(numel * block_size, numel + n_buckets * (block_size - 1));
    CHECK_HOST(P.unwrap() >= most) << "moe_route_align: sorted_ids holds " << P.unwrap() << ", needs " << most;
    CHECK_HOST(B.unwrap() * block_size >= most) << "moe_route_align: block_experts holds " << B.unwrap()
                                                << " blocks, needs " << (most + block_size - 1) / block_size;

    const auto* topk = static_cast<const int32_t*>(topk_ids.data_ptr());
    const auto* map = static_cast<const int32_t*>(expert_map.data_ptr());
    auto* local = static_cast<int32_t*>(local_ids.data_ptr());
    auto* sorted = static_cast<int32_t*>(sorted_ids.data_ptr());
    auto* blocks = static_cast<int32_t*>(block_experts.data_ptr());
    auto* padded = static_cast<int32_t*>(n_padded.data_ptr());
    LaunchKernel(dim3(1), dim3(kThreads), topk_ids.device())(
        moe_route_align::details::route_align_kernel<ITERS>,
        topk,
        map,
        local,
        sorted,
        blocks,
        padded,
        static_cast<int32_t>(numel),
        static_cast<int32_t>(G.unwrap()),
        static_cast<int32_t>(block_size),
        static_cast<int32_t>(n_buckets));
  }
};

}  // namespace sglang
