// Prefill EP balance: the per-call plan that moves the tail of a hot expert's pairs from
// its owner to an under-loaded rank, and the device helpers the grouped GEMM uses to fetch those experts'
// weights and to wait for them.
//
// Every rank holds the same top-k ids, so every rank builds the same per-(expert, 1024-token block) pair
// histogram and runs the same integer plan: no exchange. A split expert e is cut at token cut[e] (a block
// edge): its owner keeps the pairs of tokens < cut[e], the taker computes those of tokens >= cut[e] with
// the expert's weights fetched over NVLink into one of its SLOTS scratch slots. Each (token, k) pair is
// computed by exactly one rank; the post-MoE reduction already sums the ranks' partial outputs.
//
// plan_core() is shared by the device (one warp, lanes = experts / blocks) and a host reference build.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifndef EPB_HD
#define EPB_HD __host__ __device__
#endif

namespace epb {

constexpr int RANKS = 8;
constexpr int EXPERTS = 256;
constexpr int LOCAL = EXPERTS / RANKS;  // rank r owns experts [32 r, 32 r + 32)
constexpr int BLOCK = 1024;             // token block: cuts sit on block edges
constexpr int NBMAX = 32;               // blocks per call the plan handles (T <= 32768); larger calls keep plain EP
constexpr int SLOTS = 4;                // foreign experts per taker (scratch slots)
constexpr int TILE = 144;               // the GEMM's row tile: a smaller move only adds partial tiles
// Pairs charged to a taker per fetched expert, chosen empirically: about 35 us of GEMM work, the fetch's visible
// cost (the NVLink transfer itself takes longer but overlaps the taker's own tiles).
constexpr int OVERHEAD = 300;
// Limit on plan iterations per call (one that cuts less than a tile still counts). At the default owner cap of 3 it
// equals the most splits the cap admits (8 owners x 3).
constexpr int MAX_SPLITS = 24;

struct Params {
  int T;          // tokens in the call
  int gate_t;     // calls below this keep plain EP
  int owner_cap;  // > 0: at most this many experts read from one owner per call (bounds its NVLink egress)
  int slots, tile, overhead, max_splits;
};

EPB_HD inline Params default_params(int T, int gate_t, int owner_cap) {
  Params p;
  p.T = T;
  p.gate_t = gate_t;
  p.owner_cap = owner_cap;
  p.slots = SLOTS;
  p.tile = TILE;
  p.overhead = OVERHEAD;
  p.max_splits = MAX_SPLITS;
  return p;
}

// One call's plan and the per-call device state, in one fixed device buffer per rank (graph-safe).
struct Plan {
  int hist[EXPERTS * NBMAX];  // pairs of expert e among tokens [b BLOCK, (b + 1) BLOCK) at [e * NBMAX + b]
  int cut[EXPERTS];           // the owner keeps tokens < cut[e]; T when e is not split
  int taker[EXPERTS];         // rank that computes tokens >= cut[e], or -1
  int slot[EXPERTS];          // the taker's scratch slot for e, or -1
  int fe[RANKS][SLOTS];       // per rank: the expert in each of its slots, or -1
  int nf[RANKS];              // per rank: slots in use
  int load_before[RANKS], load_after[RANKS];
  int moved, nsplit, active;  // pairs moved, experts split, 1 when the call is balanced at all
  // runtime counters (device): zeroed by the plan kernel unless noted
  int arr[SLOTS];   // fetcher CTAs done with each of this rank's slots (release adds; consumers acquire)
  int fticket;      // fetcher tickets handed out (reset by the W13 launch's last producer)
  int hticket;      // histogram CTAs done (reset by the last one)
};

// ---- the plan -----------------------------------------------------------------------------------------
// State the loop keeps; identical on every lane of the planning warp (scalar code runs redundantly).
struct State {
  int load[RANKS];
  int used[RANKS];   // slots each taker holds
  int given[RANKS];  // experts each owner handed out
  uint32_t tried[RANKS];  // per owner: bit l = expert 32 r + l split or found unsplittable
  int mean, moved, nsplit;
};

#if defined(__CUDA_ARCH__)
// Device: lane l of the planning warp looks at expert 32 hi + l / at block l.
__device__ __forceinline__ int hottest_untried(const int* n, const State& s, int hi) {
  const int l = threadIdx.x & 31;
  const int key = (s.tried[hi] >> l) & 1u ? -1 : (n[hi * LOCAL + l] << 5) | (31 - l);  // n <= 2^20
  const int best = __reduce_max_sync(0xffffffffu, key);
  return best < 0 ? -1 : hi * LOCAL + (31 - (best & 31));
}
// The largest tail of e's blocks [c, nb) holding <= want pairs, the owner keeping block 0: c = the
// smallest b >= 1 whose suffix sum is <= want (suffix sums only grow as b falls). give = 0 if none.
__device__ __forceinline__ void tail_cut(const int* hist, int e, int nb, int want, int& give, int& c) {
  const int l = threadIdx.x & 31;
  int suf = l < nb ? hist[e * NBMAX + l] : 0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_down_sync(0xffffffffu, suf, o);
    if (l + o < 32) suf += v;
  }
  const uint32_t ok = __ballot_sync(0xffffffffu, l >= 1 && l < nb && suf <= want);
  if (!ok) {
    give = 0;
    c = nb;
    return;
  }
  c = __ffs(ok) - 1;
  give = __shfl_sync(0xffffffffu, suf, c);
}
#else
// Host: the same answers by loops.
inline int hottest_untried(const int* n, const State& s, int hi) {
  int best = -1;
  for (int l = 0; l < LOCAL; ++l) {
    if ((s.tried[hi] >> l) & 1u) continue;
    const int e = hi * LOCAL + l;
    if (best < 0 || n[e] > n[best]) best = e;  // ties: the lowest index
  }
  return best;
}
inline void tail_cut(const int* hist, int e, int nb, int want, int& give, int& c) {
  give = 0;
  c = nb;
  int acc = 0;
  for (int b = nb - 1; b >= 1; --b) {
    acc += hist[e * NBMAX + b];
    if (acc > want) break;
    give = acc;
    c = b;
  }
}
#endif

// n[e] = pairs of expert e, already summed from hist. Writes cut/taker/slot/fe/nf/loads/moved/nsplit/active.
// On the device every lane of one warp calls this with the same arguments; lane 0 alone stores.
EPB_HD inline void plan_core(const int* hist, const int* n, int nb, const Params& pp, Plan& P, bool store) {
  State s;
  int total = 0;
  for (int r = 0; r < RANKS; ++r) {
    int l = 0;
    for (int i = 0; i < LOCAL; ++i)
      l += n[r * LOCAL + i];
    s.load[r] = l;
    s.used[r] = 0;
    s.given[r] = 0;
    s.tried[r] = 0u;
    total += l;
    if (store) P.load_before[r] = l;
  }
  s.mean = (total + RANKS - 1) / RANKS;
  s.moved = 0;
  s.nsplit = 0;
  if (store) {
    for (int e = 0; e < EXPERTS; ++e) {
      P.cut[e] = pp.T;
      P.taker[e] = -1;
      P.slot[e] = -1;
    }
    for (int r = 0; r < RANKS; ++r) {
      P.nf[r] = 0;
      for (int k = 0; k < SLOTS; ++k)
        P.fe[r][k] = -1;
    }
  }
  const bool on = pp.T >= pp.gate_t && nb <= NBMAX;
  for (int it = 0; on && it < pp.max_splits; ++it) {
    int hi = 0;
    for (int r = 1; r < RANKS; ++r)
      if (s.load[r] > s.load[hi]) hi = r;  // ties: the lowest rank
    if (pp.owner_cap > 0 && s.given[hi] >= pp.owner_cap) break;
    int lo = -1;
    for (int r = 0; r < RANKS; ++r) {
      if (r == hi || s.used[r] >= pp.slots) continue;
      if (lo < 0 || s.load[r] < s.load[lo]) lo = r;  // ties: the lowest rank
    }
    if (lo < 0) break;
    const int a = s.load[hi] - s.mean, b = s.mean - s.load[lo] - pp.overhead;
    const int want = a < b ? a : b;
    if (want < pp.tile) break;
    const int e = hottest_untried(n, s, hi);
    if (e < 0) break;
    s.tried[hi] |= 1u << (e - hi * LOCAL);
    int give, c;
    tail_cut(hist, e, nb, want, give, c);
    if (give < pp.tile) continue;
    if (store) {
      P.cut[e] = c * BLOCK;
      P.taker[e] = lo;
      P.slot[e] = s.used[lo];
      P.fe[lo][s.used[lo]] = e;
    }
    s.used[lo] += 1;
    s.given[hi] += 1;
    s.load[hi] -= give;
    s.load[lo] += give + pp.overhead;
    s.moved += give;
    s.nsplit += 1;
  }
  if (store) {
    for (int r = 0; r < RANKS; ++r) {
      P.load_after[r] = s.load[r];
      P.nf[r] = s.used[r];
    }
    P.moved = s.moved;
    P.nsplit = s.nsplit;
    P.active = s.nsplit > 0 ? 1 : 0;
  }
}

// Which rank computes pair (token t, expert e) under the plan, and as which local expert index:
// 0..31 for its own experts, 32 + slot for a fetched one; -1 when the pair is not this rank's.
EPB_HD inline int local_index(const Plan& P, int rank, int t, int e) {
  if ((unsigned)e >= (unsigned)EXPERTS) return -1;
  const int own = e / LOCAL;
  if (own == rank) return t < P.cut[e] ? e - rank * LOCAL : -1;
  if (P.taker[e] == rank && t >= P.cut[e]) return LOCAL + P.slot[e];
  return -1;
}

// What the W13 launch's fetcher CTAs copy for this rank's slots: each slot's expert units of both matrices
// from the owner's packed layer (peer addresses, mapped once at load) into the scratch rings, and its two
// global scales. Fixed per layer, so a captured graph keeps it as a kernel parameter.
struct Fetch {
  const uint8_t* src13[RANKS];  // every rank's packed W13 of this layer as mapped here (own rank: unused)
  const uint8_t* src2[RANKS];   // every rank's packed W2 of this layer
  const float* gs13_all;        // [EXPERTS] this layer's W13 global scales, every expert (replicated at load)
  const float* gs2_all;         // [EXPERTS] W2's
  uint8_t* ring13;              // [SLOTS][eb13]
  uint8_t* ring2;               // [SLOTS][eb2]
  float* gsf13;                 // [SLOTS]
  float* gsf2;                  // [SLOTS]
  long long eb13, eb2;          // bytes per expert of each matrix (multiples of 16)
  int rank;
};

#if defined(__CUDACC__)
// ---- device: fetch and the slot flags ----------------------------------------------------------------
// Protocol: a fetcher CTA copies its part of slot s, then (all its threads past a barrier)
// thread 0 fences and release-adds arr[s]; a producer about to load slot s's units acquires arr[s] until
// all `need` fetchers arrived, then fences the async proxy so its TMA / bulk loads see the generic stores.
// Fetchers never wait on anything, so a spinning producer cannot starve them.

// 32-bit indexes: an expert's matrix is < 2^31 / 16 vectors (W13 18 MiB), and a 64-bit tid kept live from here
// across the GEMM spilled to local memory (seen in the SASS).
__device__ __forceinline__ void copy_part(const uint8_t* src, uint8_t* dst, long long nbytes, int part, int nparts,
                                          int tid, int nthr) {
  const int n16 = (int)(nbytes >> 4);
  const int chunk = (n16 + nparts - 1) / nparts;
  const int a = part * chunk, b = min(n16, a + chunk);
  const uint4* s4 = reinterpret_cast<const uint4*>(src) + a;
  uint4* d4 = reinterpret_cast<uint4*>(dst) + a;
  const int n = b - a;
  int i = tid;
  for (; i + 7 * nthr < n; i += 8 * nthr) {  // 8 loads in flight per thread: NVLink latency
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) v[u] = __ldcs(s4 + i + u * nthr);
#pragma unroll
    for (int u = 0; u < 8; ++u) d4[i + u * nthr] = v[u];
  }
  for (; i < n; i += nthr) d4[i] = __ldcs(s4 + i);
}

// Not inlined: the copy loop's registers stay out of the GEMM's allocation (runs once per CTA, at entry).
__device__ __noinline__ void fetch_slots(const Fetch& f, Plan* P, int ticket, int nfetch, int tid, int nthr) {
  const int nf = P->nf[f.rank];
  for (int s = 0; s < nf; ++s) {
    const int e = P->fe[f.rank][s];
    const int own = e / LOCAL, li = e - own * LOCAL;
    copy_part(f.src13[own] + (size_t)li * f.eb13, f.ring13 + (size_t)s * f.eb13, f.eb13, ticket, nfetch, tid, nthr);
    copy_part(f.src2[own] + (size_t)li * f.eb2, f.ring2 + (size_t)s * f.eb2, f.eb2, ticket, nfetch, tid, nthr);
    if (ticket == 0 && tid == 0) {
      f.gsf13[s] = f.gs13_all[e];
      f.gsf2[s] = f.gs2_all[e];
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(&P->arr[s]), "r"(1) : "memory");
    }
  }
}

__device__ __forceinline__ void wait_slot(const Plan* P, int s, int need) {
  const int* c = &P->arr[s];
  int v;
  for (;;) {
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
    if (v >= need) break;
    __nanosleep(128);
  }
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

// ---- device: histogram + plan, one launch ------------------------------------------------------------
// Grid: one CTA per 1024-token block (nb = ceil(T / BLOCK) <= NBMAX CTAs; a larger call launches nothing
// and the host passes no plan). Each CTA counts its block's pairs per expert in shared memory (counts
// only: deterministic whatever the atomics' order) and stores its column. The last CTA to finish (ticket)
// sums the experts and runs plan_core on warp 0. Out-of-range ids (padding) are not counted, as pf_count
// does not count them.
__global__ void __launch_bounds__(1024) ep_plan_kernel(const int* __restrict__ ids, int T, Params pp, Plan* P) {
  __shared__ int h[EXPERTS];
  __shared__ int n[EXPERTS];
  __shared__ int hs[EXPERTS * NBMAX];  // the last CTA's copy of the whole histogram (32 KiB)
  __shared__ int last;
  const int b = blockIdx.x, tid = threadIdx.x;
  const int nb = (T + BLOCK - 1) / BLOCK;
  if (tid < EXPERTS) h[tid] = 0;
  __syncthreads();
  const int t0 = b * BLOCK, t1 = min(T, t0 + BLOCK);
  for (int i = t0 * 8 + tid; i < t1 * 8; i += blockDim.x) {
    const int e = __ldg(ids + i);
    if ((unsigned)e < (unsigned)EXPERTS) atomicAdd(&h[e], 1);
  }
  __syncthreads();
  if (tid < EXPERTS) P->hist[tid * NBMAX + b] = h[tid];
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&P->hticket, 1) == nb - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();  // acquire side of the other CTAs' fence + ticket
  for (int i = tid; i < EXPERTS * NBMAX; i += blockDim.x) {
    const int e = i / NBMAX, bb = i - e * NBMAX;
    hs[i] = bb < nb ? __ldcg(P->hist + i) : 0;
  }
  __syncthreads();
  if (tid < EXPERTS) {
    int s = 0;
    for (int bb = 0; bb < nb; ++bb)
      s += hs[tid * NBMAX + bb];
    n[tid] = s;
  }
  __syncthreads();
  if (tid < 32) plan_core(hs, n, nb, pp, *P, tid == 0);  // warp-wide reductions inside: all 32 lanes call it
  if (tid < SLOTS) P->arr[tid] = 0;
  if (tid == 0) P->hticket = 0;
}
#endif

}  // namespace epb
