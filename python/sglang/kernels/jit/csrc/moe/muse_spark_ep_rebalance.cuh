// SP prefill MoE EP rebalancing; all ranks derive the same plan from gathered routing.
// The plan needs no communication and is deterministic; see muse_spark_ep_rebalance.py. kR ranks own kE / kR experts.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cstdint>

namespace sglang {
namespace ep_rebalance {

constexpr int kMaxSlots = 8, kMaxMoves = 32, kMaxBlocks = 32;

struct Config {
  int slots, min_move, first_cost, slot_cost, max_moves, cap, max_lend;
};

template <int kE>
__global__ void hist_kernel(const int32_t* __restrict__ ids, const int32_t* real, int top_k, int num_routes,
                            int block_routes, int32_t* hist) {
  __shared__ int32_t h[kE];
  for (int e = threadIdx.x; e < kE; e += blockDim.x) h[e] = 0;
  __syncthreads();
  const int end = min(min(num_routes, *real * top_k), (blockIdx.x + 1) * block_routes);
  for (int i = blockIdx.x * block_routes + threadIdx.x; i < end; i += blockDim.x)
    if (unsigned(ids[i]) < kE) atomicAdd(&h[ids[i]], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < kE; e += blockDim.x) hist[blockIdx.x * kE + e] = h[e];
}

// Greedy on one thread, integers only, ties to the lowest index: the most loaded rank lends the top token blocks of
// its largest expert to the cheapest rank with a free slot; a rank feeds at most max_lend slots (pull fan-in).
// Out: assign[e][block] rank, slot[r][e], borrowed[r][s] expert, info[r] = {rows, load after, borrowed rows, x},
// x = moves (r 0), stop reason (r 1).
template <int kE, int kR>
__global__ void plan_kernel(const int32_t* __restrict__ hist, int nb, Config cfg, int8_t* assign, int8_t* slot_out,
                            int32_t* borrowed, int32_t* info) {
  constexpr int kEpr = kE / kR;
  __shared__ int32_t cum[(kMaxBlocks + 1) * kE], hi[kE];
  __shared__ int8_t slot[kR * kE];
  __shared__ int4 moves[kMaxMoves];
  __shared__ int num_moves;
  for (int e = threadIdx.x; e < kE; e += blockDim.x) {
    int c = cum[e] = 0;
    for (int b = 0; b < nb; ++b) cum[(b + 1) * kE + e] = c += hist[b * kE + e];
    hi[e] = nb;
    for (int r = 0; r < kR; ++r) slot[r * kE + e] = -1;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int load[kR], used[kR], brows[kR], lent[kR], total = 0, n = 0, stop = 0;
    for (int r = 0; r < kR; ++r) {
      load[r] = used[r] = brows[r] = lent[r] = 0;
      for (int j = 0; j < kEpr; ++j) load[r] += cum[nb * kE + r * kEpr + j];
      info[r * 4] = load[r], total += load[r];
    }
    const int target = (total + kR - 1) / kR;
    for (; n < min(cfg.max_moves, kMaxMoves); ++n) {
      int a = 0;
      for (int r = 1; r < kR; ++r) a = load[r] > load[a] ? r : a;
      const int excess = load[a] - target;
      if (excess < cfg.min_move) { stop = 1; break; }
      int e = a * kEpr, rem = -1;
      for (int x = a * kEpr; x < (a + 1) * kEpr; ++x)
        if (cum[hi[x] * kE + x] > rem) rem = cum[hi[x] * kE + x], e = x;
      if (rem < cfg.min_move) { stop = 2; break; }
      int b = -1, cost = 0;
      for (int r = 0; r < kR; ++r) {
        const bool has = slot[r * kE + e] >= 0;
        if (r == a || (!has && (used[r] >= cfg.slots || lent[a] >= cfg.max_lend))) continue;
        const int c = load[r] + (has ? 0 : cfg.slot_cost + (used[r] == 0 ? cfg.first_cost : 0));
        if (b < 0 || c < cost) b = r, cost = c;
      }
      if (b < 0) { stop = 3; break; }
      const int cap_left = cfg.cap - brows[b], want = min(min(excess, target - cost), cap_left);
      if (want < cfg.min_move) { stop = 4; break; }
      const int h = hi[e], top = cum[h * kE + e];
      int lo = h, dv = 0;
      for (int l = 0; l < h; ++l) {
        const int moved = top - cum[l * kE + e], d = moved > want ? moved - want : want - moved;
        if (moved <= cap_left && (lo == h || d < dv)) lo = l, dv = d;
      }
      const int moved = lo < h ? top - cum[lo * kE + e] : 0;
      if (moved < cfg.min_move) { stop = 5; break; }
      if (slot[b * kE + e] < 0) slot[b * kE + e] = used[b]++, ++lent[a];
      load[a] -= moved, load[b] = cost + moved, brows[b] += moved, hi[e] = lo;
      moves[n] = make_int4(e, lo, h, b);
    }
    num_moves = n;
    for (int r = 0; r < kR; ++r) info[r * 4 + 1] = load[r], info[r * 4 + 2] = brows[r], info[r * 4 + 3] = 0;
    info[3] = n, info[7] = stop;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kE * nb; i += blockDim.x) {
    const int e = i / nb, block = i % nb;
    int r = e / kEpr;
    for (int m = 0; m < num_moves; ++m)
      if (moves[m].x == e && block >= moves[m].y && block < moves[m].z) r = moves[m].w;
    assign[i] = r;
  }
  for (int i = threadIdx.x; i < kR * kMaxSlots; i += blockDim.x) borrowed[i] = -1;
  __syncthreads();
  for (int i = threadIdx.x; i < kR * kE; i += blockDim.x)
    if ((slot_out[i] = slot[i]) >= 0) borrowed[i / kE * kMaxSlots + slot[i]] = i % kE;
}

// own: local expert id of a route this rank computes for itself, bor: its scratch slot if lent here, fin: either.
// Padding tokens' routes stay with their owner; invalid ids go nowhere.
template <int kE, int kR>
__global__ void map_kernel(const int32_t* __restrict__ ids, const int32_t* real, int top_k, int num_routes, int block_routes, int nb,
                           int rank, const int8_t* __restrict__ assign, const int8_t* __restrict__ slot, int32_t* own,
                           int32_t* bor, int32_t* fin) {
  constexpr int kEpr = kE / kR;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_routes; i += gridDim.x * blockDim.x) {
    const int e = ids[i];
    const bool valid = unsigned(e) < kE, owned = valid && e / kEpr == rank;
    const bool mine = valid && (i / top_k < *real ? assign[e * nb + i / block_routes] == rank : owned);
    const int o = mine && owned ? e - rank * kEpr : -1, s = mine && !owned ? slot[rank * kE + e] : -1;
    own[i] = o, bor[i] = s, fin[i] = max(o, s);
  }
}

template <int kBins>
__global__ void route_kernel(const int32_t* __restrict__ own, const int32_t* __restrict__ bor, int num_routes, int num_own,
                             bool scatter, int32_t* counts, int32_t* sorted_ids) {
  __shared__ int32_t next[kBins];
  for (int c = threadIdx.x; c < kBins; c += blockDim.x) next[c] = scatter ? counts[c * gridDim.x + blockIdx.x] : 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_routes; i += gridDim.x * blockDim.x) {
    const int c = own[i] >= 0 ? own[i] : bor[i] >= 0 ? num_own + bor[i] : -1;
    if (c < 0) continue;
    const int position = atomicAdd(&next[c], 1);
    if (scatter) sorted_ids[position] = i;
  }
  if (scatter) return;
  __syncthreads();
  for (int c = threadIdx.x; c < kBins; c += blockDim.x) counts[c * gridDim.x + blockIdx.x] = next[c];
}

template <int kBins>
__global__ void table_kernel(int32_t* counts, int ctas, int num_own, int block_m, int pad, int32_t* sorted_ids,
                             int32_t* expert_ids, int32_t* ntpp) {
  __shared__ int32_t total[kBins], base[kBins + 1];
  const int lane = threadIdx.x % 32;
  for (int c = threadIdx.x / 32; c < kBins; c += blockDim.x / 32) {
    int run = 0;
    for (int g = lane; g - lane < ctas; g += 32) {
      const int v = g < ctas ? counts[c * ctas + g] : 0;
      int x = v;
      for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(~0u, x, d);
        if (lane >= d) x += y;
      }
      if (g < ctas) counts[c * ctas + g] = run + x - v;
      run += __shfl_sync(~0u, x, 31);
    }
    if (lane == 0) total[c] = run;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    base[0] = 0;
    for (int c = 0; c < kBins; ++c) base[c + 1] = base[c] + (total[c] + block_m - 1) / block_m * block_m;
    const int all = base[kBins], own = base[num_own];
    ntpp[0] = all, ntpp[1] = 0, ntpp[2] = own, ntpp[3] = 0, ntpp[4] = all, ntpp[5] = own / block_m;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < ctas * kBins; i += blockDim.x) counts[i] += base[i / ctas];
  for (int c = 0; c < kBins; ++c) {
    for (int p = base[c] + total[c] + threadIdx.x; p < base[c + 1]; p += blockDim.x) sorted_ids[p] = pad;
    for (int b = base[c] / block_m + threadIdx.x; b < base[c + 1] / block_m; b += blockDim.x)
      expert_ids[b] = c < num_own ? c : c - num_own;
  }
}

template <int kE, int kR>
__global__ void copy_kernel(const int32_t* __restrict__ borrowed, const int64_t* __restrict__ peers, int slots,
                            int4 vecs, uint4* d0, uint4* d1, uint4* d2, uint4* d3, const bf16_t* gs13_all,
                            const bf16_t* gs2_all, bf16_t* gs13, bf16_t* gs2) {
  constexpr int kU = 4;
  const int nv[4] = {vecs.x, vecs.y, vecs.z, vecs.w}, stride = gridDim.x * blockDim.x;
  uint4* const dst[4] = {d0, d1, d2, d3};
  for (int s = 0; s < slots; ++s) {
    const int e = borrowed[s];
    if (e < 0) continue;
    if (blockIdx.x + threadIdx.x == 0) gs13[s] = gs13_all[e], gs2[s] = gs2_all[e];
#pragma unroll 1
    for (int t = 0; t < 4; ++t) {
      const uint4* src = reinterpret_cast<const uint4*>(peers[t * kR + e / (kE / kR)]) + int64_t(e % (kE / kR)) * nv[t];
      uint4* out = dst[t] + int64_t(s) * nv[t];
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nv[t]; i += kU * stride) {
        uint4 v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u)
          if (i + u * stride < nv[t]) v[u] = src[i + u * stride];
#pragma unroll
        for (int u = 0; u < kU; ++u)
          if (i + u * stride < nv[t]) out[i + u * stride] = v[u];
      }
    }
  }
}

}

template <int kE, int kR>
void ep_rebalance_plan(tvm::ffi::TensorView ids, tvm::ffi::TensorView real, tvm::ffi::TensorView hist, tvm::ffi::TensorView assign,
                       tvm::ffi::TensorView slot, tvm::ffi::TensorView borrowed, tvm::ffi::TensorView info,
                       int64_t block_tokens, int64_t slots, int64_t min_move, int64_t first_cost, int64_t slot_cost,
                       int64_t max_moves, int64_t cap, int64_t max_lend) {
  using namespace host;
  namespace k = ep_rebalance;
  SymbolicSize T{"tokens"}, K{"top_k"}, B{"blocks"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  TensorMatcher({T, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(dev).verify(ids);
  TensorMatcher({B, kE}).with_dtype<int32_t>().with_device(dev).verify(hist);
  TensorMatcher({kE, B}).with_dtype<int8_t>().with_device(dev).verify(assign);
  TensorMatcher({kR, kE}).with_dtype<int8_t>().with_device(dev).verify(slot);
  TensorMatcher({kR, k::kMaxSlots}).with_dtype<int32_t>().with_device(dev).verify(borrowed);
  TensorMatcher({kR, 4}).with_dtype<int32_t>().with_device(dev).verify(info);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(real);
  const int nb = static_cast<int>(B.unwrap());
  RuntimeCheck(nb <= k::kMaxBlocks && nb * block_tokens >= T.unwrap() && slots <= k::kMaxSlots &&
                   max_moves <= k::kMaxMoves, "ep_rebalance_plan: bad config");
  const k::Config cfg{int(slots), int(min_move), int(first_cost), int(slot_cost), int(max_moves), int(cap), int(max_lend)};
  LaunchKernel(nb, 256, dev.unwrap())(k::hist_kernel<kE>, static_cast<const int32_t*>(ids.data_ptr()),
                                      static_cast<const int32_t*>(real.data_ptr()), int(K.unwrap()),
                                      int(T.unwrap() * K.unwrap()), int(block_tokens * K.unwrap()),
                                      static_cast<int32_t*>(hist.data_ptr()));
  LaunchKernel(1, 256, dev.unwrap())(k::plan_kernel<kE, kR>, static_cast<const int32_t*>(hist.data_ptr()), nb, cfg,
                                     static_cast<int8_t*>(assign.data_ptr()), static_cast<int8_t*>(slot.data_ptr()),
                                     static_cast<int32_t*>(borrowed.data_ptr()), static_cast<int32_t*>(info.data_ptr()));
}

template <int kE, int kR>
void ep_rebalance_map(tvm::ffi::TensorView ids, tvm::ffi::TensorView real, tvm::ffi::TensorView assign, tvm::ffi::TensorView slot,
                      tvm::ffi::TensorView own, tvm::ffi::TensorView bor, tvm::ffi::TensorView fin,
                      int64_t block_tokens, int64_t rank) {
  using namespace host;
  SymbolicSize T{"tokens"}, K{"top_k"}, B{"blocks"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  for (const auto& t : {ids, own, bor, fin})
    TensorMatcher({T, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(dev).verify(t);
  TensorMatcher({kE, B}).with_dtype<int8_t>().with_device(dev).verify(assign);
  TensorMatcher({kR, kE}).with_dtype<int8_t>().with_device(dev).verify(slot);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(real);
  const int routes = static_cast<int>(T.unwrap() * K.unwrap());
  LaunchKernel(std::max(1, std::min((routes + 255) / 256, 1024)), 256, dev.unwrap())(
      ep_rebalance::map_kernel<kE, kR>, static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const int32_t*>(real.data_ptr()), int(K.unwrap()), routes,
      int(block_tokens * K.unwrap()), int(B.unwrap()), int(rank), static_cast<const int8_t*>(assign.data_ptr()),
      static_cast<const int8_t*>(slot.data_ptr()), static_cast<int32_t*>(own.data_ptr()),
      static_cast<int32_t*>(bor.data_ptr()), static_cast<int32_t*>(fin.data_ptr()));
}

template <int kE, int kR>
void ep_rebalance_tables(tvm::ffi::TensorView own, tvm::ffi::TensorView bor, tvm::ffi::TensorView counts,
                         tvm::ffi::TensorView sorted_ids, tvm::ffi::TensorView expert_ids, tvm::ffi::TensorView ntpp,
                         int64_t slots, int64_t block_m) {
  using namespace host;
  namespace k = ep_rebalance;
  constexpr int kOwn = kE / kR, kBins = kOwn + k::kMaxSlots;
  SymbolicSize T{"tokens"}, K{"top_k"}, G{"ctas"}, P{"rows"}, NB{"blocks"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  for (const auto& t : {own, bor}) TensorMatcher({T, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(dev).verify(t);
  TensorMatcher({kBins, G}).with_dtype<int32_t>().with_device(dev).verify(counts);
  TensorMatcher({P}).with_dtype<int32_t>().with_device(dev).verify(sorted_ids);
  TensorMatcher({NB}).with_dtype<int32_t>().with_device(dev).verify(expert_ids);
  TensorMatcher({3, 2}).with_dtype<int32_t>().with_device(dev).verify(ntpp);
  const int routes = static_cast<int>(T.unwrap() * K.unwrap()), ctas = static_cast<int>(G.unwrap());
  RuntimeCheck(slots <= k::kMaxSlots && NB.unwrap() == (P.unwrap() + block_m - 1) / block_m && P.unwrap() >= routes + (kOwn + slots) * (block_m - 1),
               "ep_rebalance_tables: rows");
  const auto o = static_cast<const int32_t*>(own.data_ptr()), b = static_cast<const int32_t*>(bor.data_ptr());
  const auto c = static_cast<int32_t*>(counts.data_ptr()), s = static_cast<int32_t*>(sorted_ids.data_ptr());
  LaunchKernel(ctas, 256, dev.unwrap())(k::route_kernel<kBins>, o, b, routes, kOwn, false, c, s);
  LaunchKernel(1, 1024, dev.unwrap())(k::table_kernel<kBins>, c, ctas, kOwn, int(block_m), routes, s,
                                      static_cast<int32_t*>(expert_ids.data_ptr()), static_cast<int32_t*>(ntpp.data_ptr()));
  LaunchKernel(ctas, 256, dev.unwrap())(k::route_kernel<kBins>, o, b, routes, kOwn, true, c, s);
}

template <int kE, int kR>
void ep_rebalance_copy(tvm::ffi::TensorView borrowed, tvm::ffi::TensorView peers, tvm::ffi::TensorView d0,
                       tvm::ffi::TensorView d1, tvm::ffi::TensorView d2, tvm::ffi::TensorView d3,
                       tvm::ffi::TensorView gs13_all, tvm::ffi::TensorView gs2_all, tvm::ffi::TensorView gs13,
                       tvm::ffi::TensorView gs2, int64_t num_ctas) {
  using namespace host;
  SymbolicSize S{"slots"}, N0{"b0"}, N1{"b1"}, N2{"b2"}, N3{"b3"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  TensorMatcher({ep_rebalance::kMaxSlots}).with_dtype<int32_t>().with_device(dev).verify(borrowed);
  TensorMatcher({4, kR}).with_dtype<int64_t>().with_device(dev).verify(peers);
  TensorMatcher({S, N0}).with_dtype<uint8_t>().with_device(dev).verify(d0);
  TensorMatcher({S, N1}).with_dtype<uint8_t>().with_device(dev).verify(d1);
  TensorMatcher({S, N2}).with_dtype<uint8_t>().with_device(dev).verify(d2);
  TensorMatcher({S, N3}).with_dtype<uint8_t>().with_device(dev).verify(d3);
  for (const auto& t : {gs13_all, gs2_all}) TensorMatcher({kE}).with_dtype<bf16_t>().with_device(dev).verify(t);
  for (const auto& t : {gs13, gs2}) TensorMatcher({S}).with_dtype<bf16_t>().with_device(dev).verify(t);
  const int64_t n[4] = {N0.unwrap(), N1.unwrap(), N2.unwrap(), N3.unwrap()};
  RuntimeCheck(S.unwrap() <= ep_rebalance::kMaxSlots && (n[0] | n[1] | n[2] | n[3]) % 16 == 0, "bad scratch");
  LaunchKernel(num_ctas, 1024, dev.unwrap())(
      ep_rebalance::copy_kernel<kE, kR>, static_cast<const int32_t*>(borrowed.data_ptr()),
      static_cast<const int64_t*>(peers.data_ptr()), int(S.unwrap()),
      make_int4(n[0] / 16, n[1] / 16, n[2] / 16, n[3] / 16), static_cast<uint4*>(d0.data_ptr()),
      static_cast<uint4*>(d1.data_ptr()), static_cast<uint4*>(d2.data_ptr()), static_cast<uint4*>(d3.data_ptr()),
      static_cast<const bf16_t*>(gs13_all.data_ptr()), static_cast<const bf16_t*>(gs2_all.data_ptr()),
      static_cast<bf16_t*>(gs13.data_ptr()), static_cast<bf16_t*>(gs2.data_ptr()));
}

}
