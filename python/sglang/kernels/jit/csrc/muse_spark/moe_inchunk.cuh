// SPDX-License-Identifier: Apache-2.0
// In-chunk expert balancing for Muse Spark SP prefill (EP 8 x 32 experts). Every rank holds the chunk's routes, so
// each derives the same integer plan (muse_spark_moe_inchunk.plan_reference mirrors it): an idle rank copies a busy
// rank's expert block from the owner's GPU into a replica slot and runs some of that expert's rows.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang::msp_inchunk {

#ifndef MSP_SLOTS
#define MSP_SLOTS 2  // replica slots per rank
#endif
constexpr int RANKS = 8, LOCAL = 32, EXPERTS = RANKS * LOCAL;
constexpr int CLASSES = 64;     // an expert's rows are dealt by token class (moe_grouped.cuh assign_routes)
constexpr int PIECE = 1 << 16;  // bytes a block of the pull copies

// cnt[e] += routes to expert e: a block histogram, then one atomic per expert
__global__ void __launch_bounds__(EXPERTS) count_kernel(const int* __restrict__ ids, int* __restrict__ cnt, int n) {
  __shared__ int hist[EXPERTS];
  hist[threadIdx.x] = 0;
  __syncthreads();
  for (int i = blockIdx.x * 8 * EXPERTS + threadIdx.x; i < n && i < (blockIdx.x + 1) * 8 * EXPERTS; i += EXPERTS)
    atomicAdd(hist + (ids[i] & (EXPERTS - 1)), 1);
  __syncthreads();
  if (hist[threadIdx.x]) atomicAdd(cnt + threadIdx.x, hist[threadIdx.x]);
}

struct PlanArgs {
  const int* cnt;       // [EXPERTS] routes per expert
  const float* scales;  // [2][EXPERTS] every expert's global scales (gate-up, down)
  float* gs13;          // [LOCAL + MSP_SLOTS] this rank's; the plan fills the replica entries
  float* gs2;
  int* tab;  // [EXPERTS] lane | first class << 8 | end class << 16 of the routes this rank runs (0: none)
  int* src;  // [MSP_SLOTS] the expert each replica slot pulls, or -1
  int rank;
  int pull;  // rows of work a pulled block costs its rank
};

// Greedy water-filling in units of rows x CLASSES: the busiest rank hands classes of one expert to the emptiest
// rank with a free slot, until no rank is above mean + pull or a transfer would move less than the pull costs.
__global__ void plan_kernel(PlanArgs a) {
  __shared__ int take[EXPERTS];  // classes the home rank keeps: [0, take)
  __shared__ int sent[EXPERTS];  // ranks holding a replica (bits)
  int load[RANKS], used[RANKS];
  for (int r = 0; r < RANKS; ++r)
    load[r] = used[r] = 0;
  for (int e = 0; e < EXPERTS; ++e) {
    take[e] = CLASSES;
    sent[e] = 0;
    a.tab[e] = (e >> 5) == a.rank ? ((e & 31) | CLASSES << 16) : 0;
    load[e >> 5] += a.cnt[e] * CLASSES;
  }
  for (int j = 0; j < MSP_SLOTS; ++j)
    a.src[j] = -1;
  int mean = 0;
  for (int r = 0; r < RANKS; ++r)
    mean += load[r];
  mean /= RANKS;
  const int cost = a.pull * CLASSES, target = mean + cost;
  const int least = cost > (mean >> 6) ? cost : (mean >> 6);  // a transfer must move more than this
  // ranks with nothing left to hand over
  int dead = 0;
  for (int step = 0; step < RANKS * MSP_SLOTS + RANKS; ++step) {
    int from = -1, to = -1;
    for (int r = 0; r < RANKS; ++r)
      if (!(dead >> r & 1) && (from < 0 || load[r] > load[from])) from = r;
    if (from < 0) break;
    const int excess = load[from] - target;
    for (int r = 0; r < RANKS; ++r)
      if (r != from && used[r] < MSP_SLOTS && (to < 0 || load[r] < load[to])) to = r;
    if (to < 0) break;
    const int room = target - load[to] - cost;
    const int amount = excess < room ? excess : room;
    if (amount <= least) break;  // the emptiest rank has no room worth a pull: no other rank has either
    int best = -1, classes = 0, moved = least;
    for (int e = from * LOCAL; e < (from + 1) * LOCAL; ++e) {
      const int c = a.cnt[e];
      if (c == 0 || (sent[e] >> to & 1)) continue;
      int k = amount / c;
      if (k > take[e]) k = take[e];
      if (k * c > moved) moved = k * c, classes = k, best = e;
    }
    if (best < 0) {
      dead |= 1 << from;
      continue;
    }
    take[best] -= classes;
    sent[best] |= 1 << to;
    load[from] -= moved;
    load[to] += moved + cost;
    if (from == a.rank) a.tab[best] = (best & 31) | take[best] << 16;
    if (to == a.rank) {
      const int j = used[to];
      a.tab[best] = (LOCAL + j) | take[best] << 8 | (take[best] + classes) << 16;
      a.src[j] = best;
      a.gs13[LOCAL + j] = a.scales[best];
      a.gs2[LOCAL + j] = a.scales[EXPERTS + best];
    }
    ++used[to];
  }
}

struct PullArgs {
  const int* src;       // [MSP_SLOTS] expert to copy into replica slot j, or -1
  const int64_t* peer;  // [2][RANKS] every rank's bank base as mapped here (gate-up, down)
  uint8_t* bank[2];     // this rank's banks: LOCAL + MSP_SLOTS expert blocks each
  int64_t bytes[2];     // an expert block
};

// replica slot j <- the owner rank's block of expert src[j], PIECE bytes per block of threads
__global__ void __launch_bounds__(256) pull_kernel(PullArgs a) {
  const int na = (int)(a.bytes[0] / PIECE), nb = (int)(a.bytes[1] / PIECE);
  const int j = blockIdx.x / (na + nb), q = blockIdx.x % (na + nb);
  const int e = a.src[j];
  if (e < 0) return;
  const int b = q >= na;
  const int64_t at = (int64_t)(b ? q - na : q) * PIECE;
  const uint4* from = reinterpret_cast<const uint4*>(a.peer[b * RANKS + (e >> 5)] + (e & 31) * a.bytes[b] + at);
  uint4* to = reinterpret_cast<uint4*>(a.bank[b] + (LOCAL + j) * a.bytes[b] + at);
  for (int i = threadIdx.x; i < PIECE / 16; i += 256)
    to[i] = from[i];
}

using tvm::ffi::TensorView;
void count(TensorView ids, TensorView cnt) {
  using namespace host;
  auto T = SymbolicSize{"tokens"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(dev).verify(ids);
  TensorMatcher({EXPERTS}).with_dtype<int32_t>().with_device(dev).verify(cnt);
  const int n = (int)T.unwrap() * 8;
  LaunchKernel(div_ceil(n, 8 * EXPERTS), EXPERTS, dev.unwrap())(
      count_kernel, (const int*)ids.data_ptr(), (int*)cnt.data_ptr(), n);
}
void plan(
    TensorView cnt,
    TensorView scales,
    TensorView gs13,
    TensorView gs2,
    TensorView tab,
    TensorView src,
    int64_t rank,
    int64_t pull) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({EXPERTS}).with_dtype<int32_t>().with_device(dev).verify(cnt).verify(tab);
  TensorMatcher({2, EXPERTS}).with_dtype<fp32_t>().with_device(dev).verify(scales);
  TensorMatcher({LOCAL + MSP_SLOTS}).with_dtype<fp32_t>().with_device(dev).verify(gs13).verify(gs2);
  TensorMatcher({MSP_SLOTS}).with_dtype<int32_t>().with_device(dev).verify(src);
  CHECK_HOST(rank >= 0 && rank < RANKS && pull >= 0 && pull < (1 << 20)) << "rank or pull cost out of range";
  PlanArgs a;
  a.cnt = (const int*)cnt.data_ptr();
  a.scales = (const float*)scales.data_ptr();
  a.gs13 = (float*)gs13.data_ptr();
  a.gs2 = (float*)gs2.data_ptr();
  a.tab = (int*)tab.data_ptr();
  a.src = (int*)src.data_ptr();
  a.rank = (int)rank;
  a.pull = (int)pull;
  LaunchKernel(1, 1, dev.unwrap())(plan_kernel, a);
}
void pull(TensorView src, TensorView peer, TensorView bank_a, TensorView bank_b) {
  using namespace host;
  auto NA = SymbolicSize{"bank_a"}, NB = SymbolicSize{"bank_b"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({MSP_SLOTS}).with_dtype<int32_t>().with_device(dev).verify(src);
  TensorMatcher({2, RANKS}).with_dtype<int64_t>().with_device(dev).verify(peer);
  TensorMatcher({NA}).with_dtype<uint8_t>().with_device(dev).verify(bank_a);
  TensorMatcher({NB}).with_dtype<uint8_t>().with_device(dev).verify(bank_b);
  PullArgs a;
  a.src = (const int*)src.data_ptr();
  a.peer = (const int64_t*)peer.data_ptr();
  a.bank[0] = (uint8_t*)bank_a.data_ptr();
  a.bank[1] = (uint8_t*)bank_b.data_ptr();
  a.bytes[0] = NA.unwrap() / (LOCAL + MSP_SLOTS);
  a.bytes[1] = NB.unwrap() / (LOCAL + MSP_SLOTS);
  CHECK_HOST(a.bytes[0] % PIECE == 0 && a.bytes[1] % PIECE == 0 && a.bytes[0] > 0 && a.bytes[1] > 0)
      << "bank blocks are not whole 64 KiB pieces";
  const int pieces = (int)((a.bytes[0] + a.bytes[1]) / PIECE);
  LaunchKernel(MSP_SLOTS * pieces, 256, dev.unwrap())(pull_kernel, a);
}

}  // namespace sglang::msp_inchunk
