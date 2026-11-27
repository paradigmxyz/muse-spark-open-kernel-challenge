/**
 * \brief Expert-parallel work stealing for large MoE calls: under-loaded ranks compute part of the busiest rank's
 * routes.
 *
 * Under EP without an all-to-all every rank holds every token and the same top-k ids, computes its own experts'
 * routes, sums them per token (finalize), and the ranks add those partial sums, waiting for the busiest rank.
 * Here a helper computes a slice of an owner's routes with copies of the owner's weights and sums them into its own
 * partial sums; the owner skips them. Every route is still computed once, at the same precision, so the collective
 * adds up the same terms; which partial sum holds a moved route depends on the whole call's routing, so the last
 * bits can differ from the unsplit call's. Nothing returns to the owner: no cross-rank wait.
 *
 * Every rank derives the same plan from the same top-k ids: integers only, one warp, fixed order, ties toward the
 * lowest index; no dependence on timing, atomics order or SM count.
 *
 * Per call (caller's stream, fixed launches per token count, CUDA-graph safe): block_counts -> expert_prefix -> plan
 * -> route_index -> pull -> [one expert call: own + borrowed routes] -> [stock finalize]. A slice is one expert's
 * routes over whole token blocks; a token that lists one expert twice has its first such slot moved, the rest stay.
 *
 * Precondition: every EP rank passes the same top-k ids, which alone makes every route run exactly once (differing
 * ids shift the cuts and can drop or repeat routes of the whole call). A moved route uses the helper's copy of its
 * input row and score, so those need the same bits for the result to equal the unsplit call's grouping.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang::muse_spark::ep_steal {

inline constexpr int kMaxSlices = 32;  // plan iterations; >= slots per rank x ranks
inline constexpr int kMaxRanks = 32;   // one warp lane per rank
inline constexpr int kMaxExperts = 1024;
inline constexpr int kMaxBlocks = 1024;  // token blocks per call (the caller sizes blocks to stay under it)
inline constexpr int kMaxTopK = 16;
inline constexpr int kSliceInts = 7;
// slice record fields
inline constexpr int kE = 0, kOwner = 1, kHelper = 2, kTokLo = 3, kTokHi = 4, kN = 5, kSlot = 6;
// meta: [0] number of slices
inline constexpr int kMetaInts = 1;

// Counting: routes per (expert, token block), and their per-expert prefix over blocks.

__global__ void block_counts_kernel(
    const int32_t* __restrict__ ids, int M, int K, int E, int TB, int nb, int32_t* __restrict__ counts_t) {
  __shared__ int hist[kMaxExperts];
  const int b = blockIdx.x;
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    hist[e] = 0;
  __syncthreads();
  const int t0 = b * TB, t1 = min(M, t0 + TB);
  for (int i = t0 * K + threadIdx.x; i < t1 * K; i += blockDim.x) {
    const int e = ids[i];
    bool first = e >= 0 && e < E;
    for (int j = i - i % K; first && j < i; ++j)
      first = ids[j] != e;              // a repeated id in a token counts once
    if (first) atomicAdd(&hist[e], 1);  // integer counts: exact in any order
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    counts_t[e * nb + b] = hist[e];
}

/// prefix[e][b] = routes to expert e in blocks [0, b), for b in [0, nb]. One CTA per expert, nb <= blockDim.
__global__ void expert_prefix_kernel(const int32_t* __restrict__ counts_t, int nb, int32_t* __restrict__ prefix) {
  __shared__ int warp_sum[32];
  const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int v = tid < nb ? counts_t[e * nb + tid] : 0;
  int inc = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, inc, d);
    if (lane >= d) inc += n;
  }
  if (lane == 31) warp_sum[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    int w = lane < (blockDim.x >> 5) ? warp_sum[lane] : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, w, d);
      if (lane >= d) w += n;
    }
    warp_sum[lane] = w;  // inclusive over warps
  }
  __syncthreads();
  inc += warp > 0 ? warp_sum[warp - 1] : 0;
  int32_t* row = prefix + static_cast<int64_t>(e) * (nb + 1);
  if (tid < nb) row[tid] = inc - v;
  if (tid == nb - 1) row[nb] = inc;
  if (nb == 0 && tid == 0) row[0] = 0;
}

// The plan: one warp, integers only, every tie toward the lowest index.

/// Lane-wise (value, index) reduction: the largest value, and among equal values the lowest index.
__device__ __forceinline__ void warp_argmax(int& val, int& idx) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const int v = __shfl_xor_sync(0xffffffffu, val, d), i = __shfl_xor_sync(0xffffffffu, idx, d);
    if (v > val || (v == val && i < idx)) val = v, idx = i;
  }
}

__global__ void plan_kernel(
    const int32_t* __restrict__ prefix,
    int nb,
    int TB,
    int M,
    int E,
    int R,
    int num_local,
    int slots,
    int min_slice,
    int slice_cost,
    int engage_min,
    int32_t* __restrict__ slices,
    int32_t* __restrict__ meta) {
  __shared__ int keep[kMaxExperts];  // routes the owner still computes, per expert
  __shared__ int hib[kMaxExperts];   // the owner keeps blocks [0, hib) of each expert
  __shared__ int load[kMaxRanks], used[kMaxRanks];
  const int lane = threadIdx.x;
  for (int e = lane; e < E; e += 32)
    keep[e] = prefix[static_cast<int64_t>(e) * (nb + 1) + nb], hib[e] = nb;
  __syncwarp();
  if (lane < R) {
    int s = 0;
    for (int e = lane * num_local; e < (lane + 1) * num_local; ++e)
      s += keep[e];
    load[lane] = s, used[lane] = 0;
  }
  __syncwarp();
  int total = lane < R ? load[lane] : 0;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    total += __shfl_xor_sync(0xffffffffu, total, d);
  const int target = (total + R - 1) / R;
  int max0 = lane < R ? load[lane] : 0;  // the busiest rank's load before stealing
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    max0 = max(max0, __shfl_xor_sync(0xffffffffu, max0, d));
  int n = 0;
  for (; n < kMaxSlices; ++n) {
    // Busiest rank: the largest load.
    int ov = lane < R ? load[lane] : -1, o = lane;
    warp_argmax(ov, o);
    if (ov <= target) break;
    // Helper: the smallest load among the other ranks with a free slot, charged slice_cost routes per slice for
    // pulling the expert's weights, so it never ends up later than the target.
    int hv = (lane < R && lane != o && used[lane] < slots) ? -load[lane] : INT32_MIN, h = lane;
    warp_argmax(hv, h);
    if (hv == INT32_MIN || -hv + slice_cost >= target) break;
    const int hl = -hv;
    // Expert: the owner's expert with the most remaining routes.
    int ev = -1, e = E;
    for (int j = o * num_local + lane; j < (o + 1) * num_local; j += 32)
      if (keep[j] > ev) ev = keep[j], e = j;  // ascending j per lane: keeps the lowest id on ties
    warp_argmax(ev, e);
    const int want = min(ov - target, target - hl - slice_cost);
    if (want < min_slice) break;
    // Cut: the largest whole-block tail [b, hib) of the expert's kept routes with at most `want` routes,
    // i.e. the smallest b with prefix[b] >= prefix[hib] - want (prefix is non-decreasing). 32-ary search.
    const int32_t* P = prefix + static_cast<int64_t>(e) * (nb + 1);
    const int hb = hib[e];
    const int thr = P[hb] - want;
    int lo = 0, hi = hb;  // answer in [lo, hi]; P[hi] >= thr holds
    while (lo < hi) {
      const int span = hi - lo;
      const int pos = lo + static_cast<int>((static_cast<int64_t>(lane + 1) * span) / 32);
      const unsigned ok = __ballot_sync(0xffffffffu, P[pos] >= thr);  // monotone in lane; lane 31 probes hi
      const int f = __ffs(ok) - 1;
      const int pf = __shfl_sync(0xffffffffu, pos, f);
      const int pp = f > 0 ? __shfl_sync(0xffffffffu, pos, f - 1) + 1 : lo;
      lo = pp, hi = pf;
    }
    const int cum = P[hb] - P[lo];
    if (cum < min_slice) break;
    if (lane == 0) {
      int32_t* s = slices + n * kSliceInts;
      s[kE] = e, s[kOwner] = o, s[kHelper] = h, s[kTokLo] = lo * TB, s[kTokHi] = hb == nb ? M : hb * TB;
      s[kN] = cum, s[kSlot] = used[h];
      load[o] -= cum, load[h] += cum + slice_cost, keep[e] -= cum, hib[e] = lo;
      used[h] += 1;
    }
    __syncwarp();
  }
  // Engage only if the busiest rank's load (charges included) drops by more than the fixed cost of a stealing call.
  int max1 = lane < R ? load[lane] : 0;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    max1 = max(max1, __shfl_xor_sync(0xffffffffu, max1, d));
  if (max0 - max1 < engage_min) n = 0;
  for (int i = n * kSliceInts + lane; i < kMaxSlices * kSliceInts; i += 32)
    slices[i] = 0;  // whole table defined
  if (lane == 0) meta[0] = n;
}

// Route table: this rank's expert call ids: its own experts' routes minus the moved ones, each borrowed route as
// staged expert num_local + slot, -1 elsewhere. One thread per token.

__global__ void route_index_kernel(
    const int32_t* __restrict__ ids,
    int M,
    int K,
    const int32_t* __restrict__ slices,
    const int32_t* __restrict__ meta,
    int me,
    int num_local,
    int32_t* __restrict__ keep_ids) {
  __shared__ int32_t sl[kMaxSlices * kSliceInts];
  const int ns = meta[0];
  for (int i = threadIdx.x; i < ns * kSliceInts; i += blockDim.x)
    sl[i] = slices[i];
  __syncthreads();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= M) return;
  int kid[kMaxTopK], keep[kMaxTopK];
  for (int k = 0; k < K; ++k)
    kid[k] = ids[t * K + k], keep[k] = kid[k] / num_local == me ? kid[k] : -1;
  for (int s = 0; s < ns; ++s) {
    const int32_t* q = sl + s * kSliceInts;
    if (t < q[kTokLo] || t >= q[kTokHi]) continue;
    int slot_k = -1;
    for (int k = K - 1; k >= 0; --k)
      if (kid[k] == q[kE]) slot_k = k;  // the first slot holding the expert, as block_counts counts it
    if (slot_k < 0) continue;
    // The call subtracts me * num_local, so this is local id num_local + slot: a staged expert past this rank's own
    // experts. As a global id it is rank me + 1's, but every id outside this rank's range is -1 by now.
    keep[slot_k] = q[kHelper] == me ? (me + 1) * num_local + q[kSlot] : -1;
  }
  for (int k = 0; k < K; ++k)
    keep_ids[t * K + k] = keep[k];
}

/// Copy the owner's weight units of each borrowed slice's expert into this rank's staging slot (peer reads over
/// NVLink). Grid (slots, chunks). gs*_all hold every expert's global scales.
__global__ void pull_kernel(
    const int32_t* __restrict__ slices,
    const int32_t* __restrict__ meta,
    int me,
    int num_local,
    const int64_t* __restrict__ peer_w13,
    const int64_t* __restrict__ peer_w2,
    int64_t bytes13,
    int64_t bytes2,
    const bf16_t* __restrict__ gs13_all,
    const bf16_t* __restrict__ gs2_all,
    uint8_t* __restrict__ w13s,
    uint8_t* __restrict__ w2s,
    bf16_t* __restrict__ gs13s,
    bf16_t* __restrict__ gs2s) {
  const int j = blockIdx.x, ns = meta[0];
  int s = -1;
  for (int i = 0; i < ns; ++i)
    if (slices[i * kSliceInts + kHelper] == me && slices[i * kSliceInts + kSlot] == j) s = i;
  if (s < 0) return;
  const int e = slices[s * kSliceInts + kE], o = slices[s * kSliceInts + kOwner];
  const int el = e - o * num_local;
  if (blockIdx.y == 0 && threadIdx.x == 0) gs13s[j] = gs13_all[e], gs2s[j] = gs2_all[e];
  const int4* src13 = reinterpret_cast<const int4*>(reinterpret_cast<const uint8_t*>(peer_w13[o]) + el * bytes13);
  const int4* src2 = reinterpret_cast<const int4*>(reinterpret_cast<const uint8_t*>(peer_w2[o]) + el * bytes2);
  int4* dst13 = reinterpret_cast<int4*>(w13s + j * bytes13);
  int4* dst2 = reinterpret_cast<int4*>(w2s + j * bytes2);
  const int64_t n13 = bytes13 / 16, n2 = bytes2 / 16;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
  for (int64_t v = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x; v < n13 + n2; v += stride) {
    if (v < n13)
      dst13[v] = src13[v];
    else
      dst2[v - n13] = src2[v - n13];
  }
}

template <typename T>
inline T* ptr(const tvm::ffi::TensorView& t) {
  return static_cast<T*>(t.data_ptr());
}

struct EpSteal {
  /// ids [M, K] int32; counts_t [E, nb] int32 out; prefix [E, nb + 1] int32 out.
  static void count(
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView counts_t,
      const tvm::ffi::TensorView prefix,
      int64_t token_block) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"}, K = SymbolicSize{"top_k"}, E = SymbolicSize{"num_experts"},
         NB = SymbolicSize{"num_blocks"}, NB1 = SymbolicSize{"num_blocks_plus_one"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({E, NB}).with_dtype<int32_t>().with_device(device).verify(counts_t);
    TensorMatcher({E, NB1}).with_dtype<int32_t>().with_device(device).verify(prefix);
    const int m = M.unwrap(), k = K.unwrap(), e = E.unwrap(), nb = NB.unwrap(), tb = static_cast<int>(token_block);
    RuntimeCheck(NB1.unwrap() == nb + 1, "prefix must have num_blocks + 1 columns");
    RuntimeCheck(
        nb == static_cast<int>(div_ceil(m, tb)) && nb <= kMaxBlocks,
        "num_blocks must be ceil(M / token_block) <= 1024");
    RuntimeCheck(e <= kMaxExperts && k <= kMaxTopK && tb % 64 == 0, "unsupported expert count, top_k or token block");
    if (m == 0) return;
    LaunchKernel(dim3(nb), 256, device.unwrap())(
        block_counts_kernel, ptr<const int32_t>(ids), m, k, e, tb, nb, ptr<int32_t>(counts_t));
    LaunchKernel(dim3(e), static_cast<unsigned>(div_ceil(nb, 32) * 32), device.unwrap())(
        expert_prefix_kernel, ptr<const int32_t>(counts_t), nb, ptr<int32_t>(prefix));
  }

  /// prefix [E, nb + 1]; slices [kMaxSlices, kSliceInts] out; meta [kMetaInts] out.
  static void plan(
      const tvm::ffi::TensorView prefix,
      const tvm::ffi::TensorView slices,
      const tvm::ffi::TensorView meta,
      int64_t num_tokens,
      int64_t token_block,
      int64_t num_ranks,
      int64_t slots,
      int64_t min_slice,
      int64_t slice_cost,
      int64_t engage_min) {
    using namespace host;
    auto E = SymbolicSize{"num_experts"}, NB1 = SymbolicSize{"num_blocks_plus_one"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, NB1}).with_dtype<int32_t>().with_device(device).verify(prefix);
    TensorMatcher({kMaxSlices, kSliceInts}).with_dtype<int32_t>().with_device(device).verify(slices);
    TensorMatcher({kMetaInts}).with_dtype<int32_t>().with_device(device).verify(meta);
    const int e = E.unwrap(), r = static_cast<int>(num_ranks);
    RuntimeCheck(r >= 2 && r <= kMaxRanks && e % r == 0, "need 2..32 ranks that divide the experts evenly");
    RuntimeCheck(slots >= 1 && slots * r <= kMaxSlices, "slots x ranks must be at most ", kMaxSlices);
    LaunchKernel(dim3(1), 32, device.unwrap())(
        plan_kernel,
        ptr<const int32_t>(prefix),
        static_cast<int>(NB1.unwrap() - 1),
        static_cast<int>(token_block),
        static_cast<int>(num_tokens),
        e,
        r,
        e / r,
        static_cast<int>(slots),
        static_cast<int>(min_slice),
        static_cast<int>(slice_cost),
        static_cast<int>(engage_min),
        ptr<int32_t>(slices),
        ptr<int32_t>(meta));
  }

  /// ids [M, K] int32; keep_ids [M, K] int32 out: this rank's expert call ids.
  static void route_index(
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView slices,
      const tvm::ffi::TensorView meta,
      const tvm::ffi::TensorView keep_ids,
      int64_t me,
      int64_t num_local) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"}, K = SymbolicSize{"top_k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device).verify(ids).verify(keep_ids);
    TensorMatcher({kMaxSlices, kSliceInts}).with_dtype<int32_t>().with_device(device).verify(slices);
    TensorMatcher({kMetaInts}).with_dtype<int32_t>().with_device(device).verify(meta);
    RuntimeCheck(K.unwrap() <= kMaxTopK, "unsupported top_k");
    const int m = M.unwrap();
    if (m == 0) return;
    LaunchKernel(dim3(static_cast<unsigned>(div_ceil(m, 256))), 256, device.unwrap())(
        route_index_kernel,
        ptr<const int32_t>(ids),
        m,
        static_cast<int>(K.unwrap()),
        ptr<const int32_t>(slices),
        ptr<const int32_t>(meta),
        static_cast<int>(me),
        static_cast<int>(num_local),
        ptr<int32_t>(keep_ids));
  }

  /// Staging banks w13s [S, ...] / w2s [S, ...] uint8 (one expert's units each), gs13s / gs2s [S] bf16.
  static void pull(
      const tvm::ffi::TensorView slices,
      const tvm::ffi::TensorView meta,
      const tvm::ffi::TensorView peer_w13,
      const tvm::ffi::TensorView peer_w2,
      const tvm::ffi::TensorView gs13_all,
      const tvm::ffi::TensorView gs2_all,
      const tvm::ffi::TensorView w13s,
      const tvm::ffi::TensorView w2s,
      const tvm::ffi::TensorView gs13s,
      const tvm::ffi::TensorView gs2s,
      int64_t me,
      int64_t num_local,
      int64_t chunks) {
    using namespace host;
    auto S = SymbolicSize{"slots"}, R = SymbolicSize{"num_ranks"}, E = SymbolicSize{"num_experts"};
    auto A1 = SymbolicSize{"w13_tiles"}, B1 = SymbolicSize{"w13_units"}, A2 = SymbolicSize{"w2_tiles"},
         B2 = SymbolicSize{"w2_units"}, U = SymbolicSize{"unit_bytes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R}).with_dtype<int64_t>().with_device(device).verify(peer_w13).verify(peer_w2);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(gs13_all).verify(gs2_all);
    TensorMatcher({S}).with_dtype<bf16_t>().with_device(device).verify(gs13s).verify(gs2s);
    TensorMatcher({S, A1, B1, U}).with_dtype<uint8_t>().with_device(device).verify(w13s);
    TensorMatcher({S, A2, B2, U}).with_dtype<uint8_t>().with_device(device).verify(w2s);
    const int64_t bytes13 = A1.unwrap() * B1.unwrap() * U.unwrap(), bytes2 = A2.unwrap() * B2.unwrap() * U.unwrap();
    RuntimeCheck(bytes13 % 16 == 0 && bytes2 % 16 == 0, "weight units must be whole 16-byte vectors");
    LaunchKernel(dim3(static_cast<unsigned>(S.unwrap()), static_cast<unsigned>(chunks)), 512, device.unwrap())(
        pull_kernel,
        ptr<const int32_t>(slices),
        ptr<const int32_t>(meta),
        static_cast<int>(me),
        static_cast<int>(num_local),
        ptr<const int64_t>(peer_w13),
        ptr<const int64_t>(peer_w2),
        bytes13,
        bytes2,
        ptr<const bf16_t>(gs13_all),
        ptr<const bf16_t>(gs2_all),
        ptr<uint8_t>(w13s),
        ptr<uint8_t>(w2s),
        ptr<bf16_t>(gs13s),
        ptr<bf16_t>(gs2s));
  }
};

}  // namespace sglang::muse_spark::ep_steal
