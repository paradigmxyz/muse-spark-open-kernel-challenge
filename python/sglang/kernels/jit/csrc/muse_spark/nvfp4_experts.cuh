// Routed NVFP4 experts of one Muse Spark EP rank as one persistent kernel (muse_spark_nvfp4_experts.py); keeps
// every BF16 rounding of the Marlin chain it replaces: only fp32 sum order differs.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "nvfp4_experts_ptx.cuh"
#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

// Measured on H200.
#define DEPTHF 2
#define DQ_GRAB 1
#define DQ_PER_CTA 6
#define DQ1_PER_CTA 1
#define STAG2 300
#define LT_MAXR 3  // runs of at most this many token rows are warmed in L1: about 3 fit next to the ring

namespace sglang {
namespace {

#ifdef MPASS
#ifndef A_PATH_ONLY
#error "MPASS needs the A-only build (A_PATH_ONLY)"
#endif
#define AORD(S_, k) ((int)(S_).vord[k])
#else
#define AORD(S_, k) ((S_).order[(S_).n_wexp + (k)])
#endif

constexpr int NEXP = 32;
constexpr int TOPK = 8;  // router top-k
#ifndef ROW_SLOTS_N
#define ROW_SLOTS_N 8
#endif
constexpr int ROW_SLOTS = ROW_SLOTS_N;  // slots per input row: TOPK, 1 for route rows
static_assert(ROW_SLOTS == 1 || ROW_SLOTS == TOPK, "routing slots per row");
constexpr bool ROUTE_ROWS = ROW_SLOTS == 1;
constexpr int MAX_CTAS = 135;  // max grid of the schedule's per-CTA arrays (H100, H200: 132 SMs)
#ifdef MPASS
constexpr int MAX_CALL_TOKENS = 32;  // vord / vcol bound
#elif defined(A_PATH_ONLY)
constexpr int MAX_CALL_TOKENS = 8;  // one 8-column pass per expert
#endif
constexpr int HD = 4096;
constexpr int NCW = 8;                                          // consumer warps (two warpgroups)
constexpr int KPW = HD / NCW, GPW = KPW / 128, JPW = KPW / 64;  // per consumer warp: K slice, granules, 64-K B groups
constexpr int NSUP = 4;
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
constexpr int NTHREADS = (NCW + NSUP) * 32;  // + support warps (W_*)
constexpr int NPART = 4;                     // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                   // 16 rows x 128 K: 1024 B codes + 128 B scales
constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)
constexpr int ASTG = STAGE;
constexpr int WMT = 16;      // m-tiles per W unit of <= 64 tokens (2 per consumer warp)
constexpr int WMT_WIDE = 8;  // ... wide W unit, 65-128 tokens (1 per consumer warp; token builds)
constexpr int REG_LAUNCH = 168, REG_SUPPORT = 56, REG_CONSUMER = 224;
static_assert(NCW * 32 * REG_CONSUMER + NSUP * 32 * REG_SUPPORT <= ((NCW + NSUP) * 32) * REG_LAUNCH, "register pool");
__host__ __device__ constexpr int wmt(int nv) {
  return nv > 64 && !ROUTE_ROWS ? WMT_WIDE : WMT;
}
constexpr int WSTAGES = HD / 128;  // one 128-K granule each
__host__ __device__ constexpr int wst(int nv) {
  return wmt(nv) * GRAN;
}
constexpr int WMAXN = 128;  // tokens per W pass
#ifdef A_PATH_ONLY
constexpr bool HAS_W_PATH = false;
constexpr int WMIN = 100000;
#else
constexpr bool HAS_W_PATH = true;
constexpr int WMIN = 9;  // W path from this many tokens; <= 9: an A unit holds 8
#endif
constexpr int NSLOT = ROUTE_ROWS ? 3 : 4;  // route rows: three 51,200-B slots (16-m-tile stages at 128 tokens)
constexpr int SLOT = HAS_W_PATH ? wst(WMAXN) + WMAXN * 256 : STAGE;
#ifndef MAXM_N
#define MAXM_N 512  // tokens per launch, or rows in the route-row build; bounds the shared-memory route lists
#endif
constexpr int MAXM = MAXM_N;
constexpr int MAXPAIRS = MAXM * ROW_SLOTS;
#ifndef SCRATCH_PAIRS_N
#error "SCRATCH_PAIRS_N: the row scratch's rows per copy, one value for every build of a process"
#endif
constexpr int SCRATCH_PAIRS = SCRATCH_PAIRS_N;
static_assert(SCRATCH_PAIRS >= MAXPAIRS, "scratch rows");
constexpr int TILE_PAD_ROWS = 16 * ((MAXPAIRS + NEXP * (WMAXN - 1)) / WMAXN) - NEXP;
constexpr int NMT1 = 512, NMT2 = 256;
static_assert(NMT1 == 512 && NMT2 == 256, "NMTSH shifts assume 2^9 / 2^8 m-tiles");
constexpr int CA = 8;  // schedule cost of an A unit
__device__ __forceinline__ int acost(int u) {
  return u * CA;
}
__device__ __forceinline__ int aunit(int c) {
  return c / CA;
}
constexpr unsigned FULL = 0xffffffffu;

constexpr int C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;
constexpr int XPREP_PER_CTA = 1;
constexpr int C_XBLK = 16, XBLOCKS = 32;
__device__ __forceinline__ int pack_rounds_per_block(int total) {
  const int rounds = (total + gridDim.x * 32 - 1) / (gridDim.x * 32);
  return (rounds + XBLOCKS - 1) / XBLOCKS;
}
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
constexpr int C_PREVN = 16;  // ctrl[C_PREVN + copy]: M * ROW_SLOTS of the copy's last call
constexpr size_t CROWS = (size_t)(SCRATCH_PAIRS + 1) * HD;  // elements per copy of inter / zbuf

constexpr int CLR_DELAY_NS = 8000;
constexpr int WC16 = 152, WC32 = 182, WC48 = 208, WC64 = 244;
constexpr int WC80 = ROUTE_ROWS ? 266 : 145, WC96 = ROUTE_ROWS ? 288 : 162, WC112 = ROUTE_ROWS ? 331 : 173,
              WC128 = ROUTE_ROWS ? 370 : 192;
__device__ __forceinline__ int pair_token(const int* row_token, int pair) {
  return ROUTE_ROWS ? __ldg(row_token + pair) : pair / ROW_SLOTS;
}

struct Sched;
__device__ __forceinline__ int list_pair(const Sched& S, int i);

__device__ __forceinline__ int wcost(int nv) {  // W unit schedule cost by token variant
  return nv <= 16    ? WC16
         : nv <= 32  ? WC32
         : nv <= 48  ? WC48
         : nv <= 64  ? WC64
         : nv <= 80  ? WC80
         : nv <= 96  ? WC96
         : nv <= 112 ? WC112
                     : WC128;
}

constexpr int RMAX = 4;      // replica rows after a bank's NEXP experts; arbitrary
constexpr int MAXRANKS = 8;  // replica_moves: a byte per rank in a 64-bit word
constexpr int NO_ID = 1 << 30;
constexpr bool REPLICAS = !ROUTE_ROWS;
#ifdef A_PATH_ONLY
constexpr bool REPLICAS_EARLY = REPLICAS;
#else
constexpr bool REPLICAS_EARLY = false;
#endif

struct Desc {
  int kind;  // 0 stop, 1 A-W13, 2 A-W2, 3 W-W13, 4 W-W2 (posted 3 / 4: W unit done)
  int e, mt, col0, ncols, stage, nv;
  int boff;  // W: byte offset of the pass's tiles in xp / ip
};

struct Sched {
  int cnt[NEXP];
  int off[NEXP + 1];
  int order[NEXP];
#ifdef MPASS
  unsigned char vord[2 * NEXP], vcol[2 * NEXP];  // A entry k: expert, first token column (passes of 8)
#endif
  int nche[NEXP];                     // passes per expert id; completion targets NMT * nche
  int n_active, n_wexp;               // W experts: order[0, n_wexp)
  int wp[NEXP], wnv[NEXP], wc[NEXP];  // per W expert (order index): passes, token variant, unit cost
  int wb[2][NEXP + 1];                // W unit prefix per phase
  int wqoff[NEXP];                    // per W expert: byte offset of its first pass in xp / ip
  int xpre[NEXP + 1];                 // per W expert: prefix of (token, 64-K chunk) packing items
  int nW[2], nA[2];                   // W / A units per phase
  int dp[2];                          // per phase: the last dp A units form a dynamic pool
  int nwb[2], a0[2], a1[2];           // this CTA, per phase: W items, A unit range
  int a2[2], a3[2];                   // ... second A range (no-W phases)
  int w13_ack;                        // W13 done markers the reducer processed
  int rready[2];                      // phase ph's A range is set (cta_range)
  int early;                          // slot 0's weights already requested (A-only phase 0)
  int early2;                         // slot 1's weights (+ loader arrival) requested at kernel start
  int stag2, stag2_e,
      stag2_mt;  // STAG2: slot 1 (bank row, m-tile) left to the loader warp
  unsigned long long stag2_t;
  int first;                // phase 0 items already issued by thread 0
  int cbase;                // this call's counter set: ctrl[cbase + C_*]
  int cpar;                 // this call's inter / zbuf copy (counter set parity)
  size_t coff;              // its element offset
  int cdiff[MAX_CTAS + 1];  // cta_range scratch: W cost difference array
  uint4 tscr[32];           // L1 touches: cp.async destination, never read
  int wcnt[NCW][NEXP];
  int wpos[NCW][NEXP];
  float cred[2][NCW][TOPK];     // combine: per-warp sums of squares per local slot
  float ctopw[8 * ROW_SLOTS];   // combine: topw of this CTA's first 8 tokens (t = b, b + G, ...)
  Desc pdesc[NPART];            // item per partial-sum buffer (consumers -> reducer)
  float gs1[NEXP], gs2[NEXP];   // global scales (x 2^7)
  alignas(16) float postw[HD];  // 1 + post_norm_w
  int ready1[NEXP];             // expert's cnt1 / cnt2 reached its total
  int ready2[NEXP];
  unsigned short pairs[ROUTE_ROWS ? 1 : MAXPAIRS];
  unsigned char eid[ROUTE_ROWS ? 1 : MAXPAIRS];  // local expert per (token, slot), NEXP if not local
  // Replicas (see replica_moves), per call:
  unsigned char amap[NEXP];  // bank row behind a slot: its own or a replica row
  unsigned lent;             // own slots whose routes their replica's host computes
  int hg[RMAX];
  unsigned char ha[RMAX];
  unsigned tm[MAXRANKS];
  int nrep, rep[MAXRANKS * RMAX];
};

__device__ __forceinline__ int list_pair(const Sched& S, int i) {
  return ROUTE_ROWS ? i : (int)S.pairs[i];
}

__device__ __forceinline__ int bank_row(const Sched& S, int e) {
  return REPLICAS ? (int)S.amap[e] : e;
}

struct Hosted {
  int hg[RMAX];
  unsigned ha;  // byte k: Sched::ha[k]
  unsigned lent;
};

__device__ __forceinline__ int local_slot(const Hosted& h, int id, int local_start) {
  const int le = id - local_start;
  int slot = (unsigned)le < (unsigned)NEXP && !(h.lent >> (le & 31) & 1u) ? le : NEXP;
#pragma unroll
  for (int k = 0; REPLICAS && k < RMAX; k++)
    slot = id == h.hg[k] ? (REPLICAS_EARLY ? (int)(h.ha >> (8 * k) & 255u) : NEXP + 1 + k) : slot;
  return slot;
}

struct Moves {
  unsigned lent;   // as Sched::lent
  unsigned alias;  // idle own slots that compute a replica row
  unsigned ha;     // byte k: alias slot of replica row NEXP + k, NEXP if idle
  int hg;          // lane k < RMAX: id of replica row NEXP + k, NO_ID if idle
};

__device__ __forceinline__ int alias_row(unsigned ha, int e) {
  int row = e;
#pragma unroll
  for (int k = 0; k < RMAX; k++)
    row = (int)(ha >> (8 * k) & 255u) == e ? NEXP + k : row;
  return row;
}

struct Routed {
  unsigned long long counts;  // byte r: experts rank r computes
  unsigned own;               // this rank's routed experts
  unsigned entry;             // experts of the lane's table entry's owner
};

__device__ __forceinline__ void add_rank(Routed& routed, int r, unsigned experts, int rank, int ent) {
  routed.counts |= (unsigned long long)__popc(experts) << (8 * r);
  routed.own = r == rank ? experts : routed.own;
  routed.entry = r == (ent & 255) / NEXP ? experts : routed.entry;
}

__device__ __forceinline__ Moves replica_moves(const Routed& routed, int nent, int ent, int rank, int lane) {
  Moves mv{0u, 0u, NEXP * 0x01010101u, NO_ID};
  unsigned long long counts = routed.counts;
  unsigned todo = __ballot_sync(FULL, lane < nent && (routed.entry >> ((ent & 255) % NEXP) & 1u));
  while (todo) {
    const int en = __shfl_sync(FULL, ent, __ffs(todo) - 1);
    todo &= todo - 1;
    const int eg = en & 255, host = en >> 8 & 255, owner = eg / NEXP;
    if ((int)(counts >> (8 * host) & 255) + 1 < (int)(counts >> (8 * owner) & 255)) {
      counts += (1ull << (8 * host)) - (1ull << (8 * owner));
      if (owner == rank) mv.lent |= 1u << (eg % NEXP);
      if (host == rank) {
        const int k = (en >> 16) - NEXP, a = __ffs((~routed.own | mv.lent) & ~mv.alias) - 1;
        mv.alias |= 1u << a;
        mv.ha = (mv.ha & ~(255u << (8 * k))) | (unsigned)a << (8 * k);
        mv.hg = lane == k ? eg : mv.hg;
      }
    }
  }
  return mv;
}

__device__ __forceinline__ void see_id(unsigned long long (&seen)[MAXRANKS / 2], int id, bool valid) {
#pragma unroll
  for (int q = 0; q < MAXRANKS / 2; q++)
    seen[q] |= valid && (unsigned)id / (2 * NEXP) == (unsigned)q ? 1ull << ((unsigned)id % (2 * NEXP)) : 0ull;
}

template <int N>
__device__ __forceinline__ Routed routed_experts(const int (&ids)[N], int nids, int rank, int ent, int lane) {
  Routed routed{};
#pragma unroll
  for (int r = 0; r < MAXRANKS; r++) {
    unsigned m = 0;
#pragma unroll
    for (int j = 0; j < N; j++)
      m |= (32 * j + lane < nids && (unsigned)ids[j] / NEXP == (unsigned)r) ? 1u << ((unsigned)ids[j] % NEXP) : 0u;
    add_rank(routed, r, __reduce_or_sync(FULL, m), rank, ent);
  }
  return routed;
}

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * SLOT;  // partial sums [NPART][NCW][32 lanes] float4
__host__ __device__ constexpr int w13_stage_bytes(int nv) {
  return wmt(nv) * 8 * nv * 2;
}
constexpr int PART_SUMS = NPART * NCW * 32 * 16;
constexpr int W13T = !HAS_W_PATH                                    ? 0
                     : w13_stage_bytes(WMAXN) > w13_stage_bytes(64) ? w13_stage_bytes(WMAXN)
                                                                    : w13_stage_bytes(64);
constexpr int PART_BYTES = PART_SUMS > W13T ? PART_SUMS : W13T;
constexpr int BAR_OFF = PART_OFF + PART_BYTES;
constexpr int NBARS = 4 * NSLOT + 2 * NPART;  // full, empty, desc, bfull per slot; part full/empty
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);
static_assert(SMEM_BYTES <= 232448, "shared memory");
static_assert(
    STAGE <= SLOT && (!HAS_W_PATH || (wst(64) + 64 * 256 <= SLOT && wst(WMAXN) + WMAXN * 256 <= SLOT)), "ring slot");
static_assert(
    !HAS_W_PATH || (PART_BYTES >= w13_stage_bytes(64) && PART_BYTES >= w13_stage_bytes(WMAXN)), "W13 staging tile");
static_assert(NSLOT >= 2, "the first two A units are requested into slots 0 and 1 at kernel start");

struct Params {
  const __nv_bfloat16* x;
  uint8_t* xp;  // W passes' token tiles (W13 B), written at kernel start
  uint8_t* ip;  // W passes' inter tiles (W2 B), written by W13 epilogues
  const int* ids;
  const float* topw;
  const int* row_token;      // route rows: token of each row of this launch
  const int* token_rows;     // route rows: [tokens][TOPK] a token's route rows in its launch, then -1
  const int* launch_tokens;  // route rows: first token per launch, then num_tokens
  const int* launch_counts;  // route rows: [launches][NEXP] rows per local expert
  int launch;                // route rows: this launch's index
  int M, local_start;
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const int* rep;  // [1 + 8 * RMAX] replica table, count 0 without replicas
  const float* postw;
  __nv_bfloat16* inter;  // two copies (by call parity) of [SCRATCH_PAIRS + 1][HD]
  __nv_bfloat16* zbuf;   // two copies, as inter
  __nv_bfloat16* out;
  int* ctrl;
  uint8_t* prevr;  // per copy: local expert per (token, slot) of the copy's last call
};

// largest o < n with wb[o] <= i
__device__ __forceinline__ int wfind(const int* wb, int n, int i) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (wb[mid] <= i)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

#define SNAKE_FLIP(r, ph) (((r) & 1) != 0)
__device__ __forceinline__ void cta_range_body(Sched& S, int ph, int lane) {
  const int G = gridDim.x, b = blockIdx.x;
  const int nA = S.nA[ph] - S.dp[ph], n_wexp = S.n_wexp;
  const int* wb = S.wb[ph];
#pragma unroll 1
  for (int i = lane; i <= G; i += 32)
    S.cdiff[i] = 0;
  __syncwarp();
  int tw = 0;
  if (lane < n_wexp) {  // one W expert per lane (n_wexp <= NEXP = 32)
    const int u0 = wb[lane], u1 = wb[lane + 1], c = S.wc[lane];
    tw = (u1 - u0) * c;
    int r = 0, rG = 0;
#pragma unroll 1
    while (rG + G <= u0) {
      rG += G;
      r++;
    }
#pragma unroll 1
    for (; rG < u1; rG += G, r++) {
      int lo = max(u0, rG) - rG, hi = min(u1, rG + G) - 1 - rG;
      if (SNAKE_FLIP(r, ph)) {
        const int t = G - 1 - hi;
        hi = G - 1 - lo;
        lo = t;
      }
      atomicAdd(&S.cdiff[lo], c);
      atomicAdd(&S.cdiff[hi + 1], -c);
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    tw += __shfl_xor_sync(FULL, tw, d);
  __syncwarp();
  const int Atot = acost(nA);
  const int tau = (Atot + tw + G - 1) / G;
  const int Gp = 0;
  const int K = (G + 31) >> 5;
  const int b0 = lane * K, b1 = min(G, b0 + K);
  int dsum = 0;
#pragma unroll 1
  for (int bb = b0; bb < b1; bb++)
    dsum += S.cdiff[bb];
  int incl = dsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  int C = incl - dsum;
  int capsum = 0, pre_b = 0, cap_b = 0;
#pragma unroll 1
  for (int bb = b0; bb < b1; bb++) {
    C += S.cdiff[bb];
    const int cap = max(0, tau - C - (bb < Gp ? CA : 0));
    if (bb == b) {
      pre_b = capsum;
      cap_b = cap;
    }
    capsum += cap;
  }
  incl = capsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  const int total = __shfl_sync(FULL, incl, 31);
  const int owner = b / K;
  const int pre = __shfl_sync(FULL, incl - capsum + pre_b, owner);
  const int cap = __shfl_sync(FULL, cap_b, owner);
  const float f = total > 0 ? (float)(nA - Gp) / (float)total : 0.f;
  const int a0 = Gp + min(nA - Gp, __float2int_rd((float)pre * f + 0.5f));
  const int a1 = (int)blockIdx.x == G - 1 ? nA : Gp + min(nA - Gp, __float2int_rd((float)(pre + cap) * f + 0.5f));
  if (lane == 0) {
    S.a0[ph] = a0;
    S.a1[ph] = a1;
    S.a2[ph] = 0;
    S.a3[ph] = 0;
    st_release_cta(&S.rready[ph], 1);
  }
  __syncwarp();
}

__device__ __noinline__ void cta_range(Sched& S, int ph, int lane) {
  cta_range_body(S, ph, lane);
}

__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s, bool dry = false) {
  const int n = S.cnt[lane];
#if defined(A_PATH_ONLY) && !defined(MPASS)
  const int key = ((n > 0) << 5) | (31 - lane);
#else
  const int key = (n << 5) | (31 - lane);
#endif
  int rank = 0;
#pragma unroll 8
  for (int k = 0; k < 32; k++)
    rank += __shfl_sync(FULL, key, k) > key;
  const int n_active = __popc(__ballot_sync(FULL, n > 0));
  if (n > 0) S.order[rank] = lane;
#ifdef MPASS
  __syncwarp();  // the order is complete
  int n_a;
  {
    const int ve = lane < n_active ? S.order[lane] : 0;
    const int vp = lane < n_active ? (S.cnt[ve] + 7) >> 3 : 0;
    int vinc = vp;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(FULL, vinc, d);
      if (lane >= d) vinc += t;
    }
#pragma unroll 1
    for (int q = 0; q < vp; q++) {
      S.vord[vinc - vp + q] = (unsigned char)ve;
      S.vcol[vinc - vp + q] = (unsigned char)(8 * q);
    }
    n_a = __shfl_sync(FULL, vinc, 31);
  }
  __syncwarp();
#else
  const int n_a = n_active;
#endif
  if (!__any_sync(FULL, n >= WMIN) && !S.early) {  // (unless requested at kernel start)
    __syncwarp();
    if (lane == 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int NMm = NMT1;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
      const bool two = n_a >= 2 && P < nA;
      const int cP = acost(P), cA = acost(nA);
      const int a0 = two ? aunit(b * cP / G) : aunit(b * cA / G);
      const int a1 = two ? aunit((b + 1) * cP / G) : aunit((b + 1) * cA / G);
      if (a1 > a0) {
#ifdef MPASS
        const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
        const int e = S.order[a0 / NMm], mt = a0 % NMm;  // (S.n_wexp not set yet: no W experts here)
#endif
        if (!dry) {
          mbar_expect_tx(bars_s, ASTG);
          tma_load_ef(ring_s, p.w1 + ((size_t)bank_row(S, e) * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
          mbar_arrive(bars_s);  // the loader's arrival too
#endif
          S.early = 1;
        }
      }
    }
  }
  int incl = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  S.off[lane] = incl - n;
  if (lane == 31) S.off[NEXP] = incl;
  S.ready1[lane] = 0;
  S.ready2[lane] = 0;
  S.nche[lane] = 1;
  __syncwarp();
#ifdef MPASS
  if (lane < n_active) S.nche[S.order[lane]] = (S.cnt[S.order[lane]] + 7) >> 3;  // completion targets NMT x passes
  __syncwarp();
#endif
#ifdef A_PATH_ONLY
  S.wp[lane] = 0;
  S.wnv[lane] = 0;
  S.wc[lane] = 0;
  S.wqoff[lane] = 0;
  S.xpre[lane] = 0;
  S.wb[0][lane] = 0;
  S.wb[1][lane] = 0;
  const int n_wexp = 0;
  if (lane == 31) {
    S.xpre[NEXP] = 0;
    S.wb[0][NEXP] = 0;
    S.wb[1][NEXP] = 0;
    S.nW[0] = 0;
    S.nW[1] = 0;
    S.nA[0] = n_a * NMT1;
    S.nA[1] = n_a * NMT2;
    S.n_active = n_active;
    S.n_wexp = 0;
    S.w13_ack = 0;
  }
#else
  const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
  const bool isw = ne >= WMIN;
  const int n_wexp = __popc(__ballot_sync(FULL, isw));  // a prefix of the order
  int P = 0, nv = 0, cw = 0;
  if (isw) {
    P = (ne + WMAXN - 1) / WMAXN;
    nv = ((ne + P - 1) / P + 15) / 16 * 16;  // wgmma N: 16 .. 64, wide 80 .. 128
    cw = wcost(nv);
    S.nche[S.order[lane]] = P;
  }
  S.wp[lane] = P;
  S.wnv[lane] = nv;
  S.wc[lane] = cw;
  {
    const int bytes = P * nv * 8192, items = isw ? ne * 64 : 0;
    int ib = bytes, ii = items;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int tb = __shfl_up_sync(FULL, ib, d), ti = __shfl_up_sync(FULL, ii, d);
      if (lane >= d) {
        ib += tb;
        ii += ti;
      }
    }
    S.wqoff[lane] = ib - bytes;
    S.xpre[lane] = ii - items;
    if (lane == 31) S.xpre[NEXP] = ii;
  }
  const int u0 = (NMT1 / wmt(nv)) * P, u1 = (NMT2 / wmt(nv)) * P;
  int i0 = u0, i1 = u1, c0 = u0 * cw, c1 = u1 * cw;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t0 = __shfl_up_sync(FULL, i0, d), t1 = __shfl_up_sync(FULL, i1, d);
    if (lane >= d) {
      i0 += t0;
      i1 += t1;
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    c0 += __shfl_xor_sync(FULL, c0, d);
    c1 += __shfl_xor_sync(FULL, c1, d);
  }
  S.wb[0][lane] = i0 - u0;
  S.wb[1][lane] = i1 - u1;
  if (lane == 31) {
    S.wb[0][NEXP] = i0;
    S.wb[1][NEXP] = i1;
    S.nW[0] = i0;
    S.nW[1] = i1;
    S.nA[0] = (n_active - n_wexp) * NMT1;
    S.nA[1] = (n_active - n_wexp) * NMT2;
    S.n_active = n_active;
    S.n_wexp = n_wexp;
    S.w13_ack = 0;
  }
#endif
  __syncwarp();
  if (lane < 2) {  // per phase: this CTA's W rows; no W units: contiguous A split
    const int ph = lane, G = gridDim.x, b = blockIdx.x;
    const int nW = S.nW[ph], nAll = S.nA[ph];  // totals (lane 31, before the syncwarp)
    const int D = nW >= G ? 0 : min(nAll / 4, (ph == 0 || nW > 0 ? DQ_PER_CTA : DQ1_PER_CTA) * G);
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
    int nwb = 0;
    for (int r = 0; r * G < nW; r++)
      if (r * G + (SNAKE_FLIP(r, ph) ? G - 1 - b : b) < nW) nwb = r + 1;
    S.nwb[ph] = nwb;
    if (nW == 0) {
      S.a2[ph] = S.a3[ph] = 0;
      const int NMT = ph == 0 ? NMT1 : NMT2;
      const int P = (n_a - n_wexp + 1) / 2 * NMT;  // first half of the A experts (all A here)
      if (n_a - n_wexp >= 2 && P < nA) {
        // two expert groups, each split over all CTAs
        const int cP = acost(P), cA = acost(nA);
        S.a0[ph] = aunit(b * cP / G);
        S.a1[ph] = aunit((b + 1) * cP / G);
        S.a2[ph] = aunit(cP + b * (cA - cP) / G);
        S.a3[ph] = aunit(cP + (b + 1) * (cA - cP) / G);
      } else {
        const int cA = acost(nA);
        S.a0[ph] = aunit(b * cA / G);
        S.a1[ph] = aunit((b + 1) * cA / G);
      }
      S.rready[ph] = 1;
    } else {
      S.rready[ph] = 0;
    }
  }
}

__device__ void build_pairs7(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * ROW_SLOTS, wi = warp - 1;
  const int seg = ((npairs + NCW - 2) / (NCW - 1) + 31) / 32 * 32;
  const int beg = wi * seg, end = min(npairs, beg + seg);
  int off = S.cnt[lane];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, off, d);
    if (lane >= d) off += t;
  }
  off -= S.cnt[lane];  // this expert's first pair slot
  S.wcnt[wi][lane] = 0;
  __syncwarp();
#pragma unroll 1
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[wi][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 5, %0;" ::"n"((NCW - 1) * 32) : "memory");
  {
    int base = off;
#pragma unroll 1
    for (int w = 0; w < wi; w++)
      base += S.wcnt[w][lane];
    S.wpos[wi][lane] = base;
  }
  __syncwarp();
#pragma unroll 1
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[wi][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[wi][e] += __popc(m);
    __syncwarp();
  }
}

__device__ __forceinline__ int ld_acquire_cta_c(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ int n_items(const Sched& S, int ph) {
  while (!ld_acquire_cta_c(&S.rready[ph]))
    __nanosleep(32);
  return S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
}

__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {
  const int G = gridDim.x, b = blockIdx.x;
  d.stage = 0;
  d.boff = 0;
  const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];  // range ready (callers went through n_items)
  if (HAS_W_PATH && k >= na) {
    const int kw = k - na;
    const int i = kw * G + (SNAKE_FLIP(kw, ph) ? G - 1 - b : b);
    const int* wb = S.wb[ph];
    const int o = wfind(wb, S.n_wexp, i);
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o];
    const int wm = wmt(S.wnv[o]);
    const int U = (ph == 0 ? NMT1 : NMT2) / wm;
    const int r = i - wb[o], ps = r / U, rb = r - ps * U;
    d.kind = 3 + ph;
    d.e = e;
    d.mt = wm * rb;
    d.col0 = ps * cnt / P;
    d.ncols = (ps + 1) * cnt / P - d.col0;
    d.nv = S.wnv[o];
    d.boff = S.wqoff[o] + ps * d.nv * 8192;
  } else {
    const int j = k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
    const int NMT = ph == 0 ? NMT1 : NMT2;
    const int oa = j >> (ph == 0 ? 9 : 8);  // j / NMT (static_assert above)
    const int e = AORD(S, oa);
    d.kind = 1 + ph;
    d.e = e;
    d.mt = j - oa * NMT;
#ifdef MPASS
    d.col0 = S.vcol[oa];
    d.ncols = min(8, S.cnt[e] - d.col0);
#else
    d.col0 = 0;
    d.ncols = S.cnt[e];
#endif
    d.nv = 0;
  }
}

__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
  const int NMT = ph == 0 ? NMT1 : NMT2;
  const int oa = j >> (ph == 0 ? 9 : 8);  // j / NMT
  const int e = AORD(S, oa);
  d.kind = 1 + ph;
  d.e = e;
  d.mt = j - oa * NMT;
#ifdef MPASS
  d.col0 = S.vcol[oa];
  d.ncols = min(8, S.cnt[e] - d.col0);
#else
  d.col0 = 0;
  d.ncols = S.cnt[e];
#endif
  d.nv = 0;
  d.stage = 0;
  d.boff = 0;
}

__device__ void producer(
    const Params& p,
    Sched& S,
    Desc* descs,
    uint32_t ring_s,
    uint32_t bars_s,
    const CUtensorMap* tm1,
    const CUtensorMap* tm2,
    const CUtensorMap* tm1w,
    const CUtensorMap* tm2w) {
  int n = 0;
  const uint64_t pol = l2_evict_first();
  auto emit = [&](Desc d, int ph) {
#ifdef A_PATH_ONLY
    constexpr bool w = false;  // A-only build: no W stages
#else
    const bool w = d.kind >= 3;
#endif
    const uint8_t* base = ph == 0 ? p.w1 + ((size_t)bank_row(S, d.e) * NMT1 + d.mt) * ASTG
                                  : p.w2 + ((size_t)bank_row(S, d.e) * NMT2 + d.mt) * ASTG;
    for (int st = 0; st < (w ? WSTAGES : 1); st++, n++) {
      const int slot = n % NSLOT;
      const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                     descb = bars_s + (2 * NSLOT + slot) * 8;
      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
      d.stage = st;
      descs[slot] = d;
      mbar_arrive(descb);
      if (!w && S.nW[ph] == 0 && n >= DEPTHF) {
        const int m = n - DEPTHF;
        mbar_wait_s(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
      }
      const uint32_t dst = ring_s + slot * SLOT;
      if (!w) {
        mbar_expect_tx(full, ASTG);
#ifdef MPASS
        tma_load_ef(dst, base, ASTG, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
        tma_load_ef(dst, base, ASTG, full, pol);
#endif
      } else {
        const bool wide = wmt(d.nv) == WMT_WIDE;
        mbar_expect_tx(full, wmt(d.nv) * GRAN);  // the token tile: the loader warp's arrival and bytes
        const CUtensorMap* tm = ph == 0 ? (wide ? tm1w : tm1) : (wide ? tm2w : tm2);
        tma_load3_ef(dst, tm, 0, st, bank_row(S, d.e) * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
      }
    }
  };
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    const int k0 = ph == 0 ? S.first : 0;
    n += k0;
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }
    const int D = S.dp[ph], j0 = S.nA[ph] - D;
    while (D > 0) {
      const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      if (u >= D) break;
      for (int q = u; q < min(u + DQ_GRAB, D); q++) {
        Desc d;
        a_item(S, ph, j0 + q, d);
        emit(d, ph);
      }
    }
  }
  const int slot = n % NSLOT;
  mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
  descs[slot].kind = 0;
  mbar_arrive_release(bars_s + (2 * NSLOT + slot) * 8);
  mbar_arrive_release(bars_s + slot * 8);  // consumers read descriptors after the full barrier
}

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  bool xready = false;
  int xready_blk = -1;  // route rows: packing blocks known complete
  int key_prev = -1;
  for (int n = 0;; n++) {
    const int slot = n % NSLOT;
    mbar_wait_s(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // the producer's descriptor (slot is free)
    const Desc d = descs[slot];
    if (d.kind == 0) {
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      break;
    }
#ifdef A_PATH_ONLY
    {  // A-only build: A stages only
#else
    if (d.kind < 3) {  // A stage: the full barrier still takes this warp's arrival
#endif
#ifdef EARLYARR
      if (n >= S.first)  // thread 0 made both arrivals of its early slots
#endif
        mbar_arrive_lane0(bars_s + slot * 8, lane);
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows
        key_prev = key;
        if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {
            const int r = i / (HD * 2 / 32), sct = i % (HD * 2 / 32);
            const int pair = list_pair(S, S.off[d.e] + d.col0 + r);
            const char* row = reinterpret_cast<const char*>(
                d.kind == 1 ? p.x + (size_t)pair_token(p.row_token, pair) * HD : p.inter + S.coff + (size_t)pair * HD);
            cp_async16_ca(smem_u32(S.tscr + lane), row + sct * 32);
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
        }
      }
      continue;
    }
    if (d.stage == 0 && lane == 0) {
      const bool w13 = d.kind == 3;
      if (ROUTE_ROWS && w13) {
        int o = 0;
        while (S.order[o] != d.e)
          o++;
        const int last = S.xpre[o] + 64 * (d.col0 + d.ncols) - 1;
        const int blk = last / ((int)gridDim.x * 32) / pack_rounds_per_block(S.xpre[S.n_wexp]);
        if (blk > xready_blk) {
          int ns = 64;
          while (ld_acquire(p.ctrl + S.cbase + C_XBLK + blk) < (int)gridDim.x) {
            __nanosleep(ns);
            ns = min(ns * 2, 512);
          }
          fence_proxy_async_global();
          xready_blk = blk;
        }
      } else if (!w13 || !xready) {
        const int* ctr = w13 ? p.ctrl + S.cbase + C_XPREP : p.ctrl + S.cbase + C_CNT1 + d.e;
        const int target = w13 ? (int)gridDim.x * XPREP_PER_CTA : NMT1 * S.nche[d.e];
        int ns = 64;
        while (ld_acquire(ctr) < target) {
          __nanosleep(ns);
          ns = min(ns * 2, 512);
        }
        fence_proxy_async_global();
        if (w13) xready = true;
      }
    }
    if (lane == 0) {
      const uint32_t bytes = d.nv * 256;
      mbar_expect_tx(bars_s + slot * 8, bytes);
      tma_load(
          ring_s + slot * SLOT + wst(d.nv),
          (d.kind == 3 ? p.xp : p.ip) + d.boff + (size_t)d.stage * bytes,
          bytes,
          bars_s + slot * 8);
    }
    __syncwarp();
  }
}

__device__ __forceinline__ void pack_item(const Params& p, const Sched& S, int i) {
  {
    const int o = wfind(S.xpre, S.n_wexp, i);
    const int r = i - S.xpre[o];
    const int t = r >> 6, j = r & 63;
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
    const int ps = ((t + 1) * P + cnt - 1) / cnt - 1;
    const int nn = t - ps * cnt / P;
    const int pair = list_pair(S, S.off[e] + t);
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)pair_token(p.row_token, pair) * HD + j * 64);
    uint4 L[8];
#pragma unroll
    for (int q = 0; q < 8; q++)
      L[q] = __ldg(src + q);
    const int jj = j % 2;
    uint8_t* dst = p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / 2) * NV * 256 + (nn >> 3) * 256 + (nn & 7) * 16;
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int w = 2 * (s & 1) + h;
        uint4 v;
        v.x = sel4(L[s >> 1], w);
        v.y = sel4(L[2 + (s >> 1)], w);
        v.z = sel4(L[4 + (s >> 1)], w);
        v.w = sel4(L[6 + (s >> 1)], w);
        *reinterpret_cast<uint4*>(dst + (4 * jj + s) * (NV / 8) * 256 + h * 128) = v;
      }
  }
}

__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.n_wexp];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    pack_item(p, S, i);
  }
}

__device__ void prepack_x_blocks(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.n_wexp], nw = gridDim.x, per_block = pack_rounds_per_block(total);
  const int rounds = (total + nw * 32 - 1) / (nw * 32);
#pragma unroll 1
  for (int k = 0; k < rounds; k++) {
    const int i = (k * nw + (int)blockIdx.x) * 32 + lane;
    if (i < total) pack_item(p, S, i);
    if ((k + 1) % per_block == 0 || k + 1 == rounds) {
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XBLK + k / per_block)
                     : "memory");
    }
  }
}

__device__ void helper(const Params& p, Sched& S, int lane) {
  if (HAS_W_PATH && S.n_wexp > 0) {  // pack this CTA's share of the W13 token tiles off the consumers' path
    asm volatile("bar.sync 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the consumers' pair lists are built
    if (ROUTE_ROWS) {
      prepack_x_blocks(p, S, lane);
    } else {
      prepack_x(p, S, lane);
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
    }
  }
  const bool active = S.cnt[lane] > 0;
  const int t1 = NMT1 * S.nche[lane];
  bool done1 = !active;
  const int npairs = ROUTE_ROWS ? S.off[NEXP] : p.M * ROW_SLOTS, c = S.cpar, c2 = c ^ 1;
  for (int i = blockIdx.x * 32 + lane; i < npairs; i += gridDim.x * 32) {
    int e = ROUTE_ROWS ? __ldg(p.ids + i) - p.local_start : (int)S.eid[i];
    if ((unsigned)e > (unsigned)NEXP) e = NEXP;
    p.prevr[c * SCRATCH_PAIRS + i] = (uint8_t)(e < NEXP && S.cnt[e] >= WMIN ? e + 64 : e);
  }
  if (blockIdx.x == 0 && lane == 0) p.ctrl[C_PREVN + c] = npairs;
  const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);
  int pc = blockIdx.x;           // next candidate pair of the last call
  unsigned todo = 0, wmask = 0;  // local pairs of the current 32 candidates (W experts)
  const unsigned long long t_clear = gtime() + (__ballot_sync(FULL, active) != 0 ? CLR_DELAY_NS : 0);
  bool clr_done = np2 <= (int)blockIdx.x;
  int te0 = -1, te1 = -1;
  if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
    if (S.a1[1] > S.a0[1]) te0 = AORD(S, S.a0[1] / NMT2);
    if (S.a3[1] > S.a2[1]) te1 = AORD(S, S.a2[1] / NMT2);
  }
  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds ~3 rows beside the weight ring)
    for (int t = 0; t < nc; t++) {
      const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)list_pair(S, base + t) * HD);
#pragma unroll 4
      for (int k = lane; k < HD * 2 / 32; k += 32)
        cp_async16_ca(smem_u32(S.tscr + lane), row + k * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  for (;;) {
    if (!clr_done && gtime() >= t_clear) {
      if (todo == 0) {  // next batch: one candidate per lane
        const int q = pc + lane * (int)gridDim.x;
        const int v = q < np2 ? p.prevr[c2 * SCRATCH_PAIRS + q] : NEXP;
        todo = __ballot_sync(FULL, (v & 63) < NEXP);
        wmask = __ballot_sync(FULL, v >= 64);
        if (todo == 0) {
          pc += 32 * gridDim.x;
          clr_done = pc >= np2;
        }
      }
      if (todo != 0) {  // one pair per poll: inter and z rows (8 KB each), 512 B stores
        const int l = __ffs(todo) - 1;
        todo &= todo - 1;
        const size_t row = (size_t)c2 * CROWS + (size_t)(pc + l * (int)gridDim.x) * HD;
        uint4* zr = reinterpret_cast<uint4*>(p.zbuf + row);
        uint4* ir = reinterpret_cast<uint4*>(p.inter + row);
        const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
        const bool aexp = !(wmask >> l & 1);
#pragma unroll 4
        for (int k = lane; k < HD / 8; k += 32) {
          zr[k] = sv;
          if (aexp) ir[k] = sv;
        }
        if (todo == 0) {
          pc += 32 * gridDim.x;
          clr_done = pc >= np2;
        }
      }
    }
    if (!done1 && ld_relaxed(p.ctrl + S.cbase + C_CNT1 + lane) >= t1) {
      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
      done1 = true;
    }
    if (te0 >= 0 && __shfl_sync(FULL, done1, te0)) {
      touch(te0);
      te0 = -1;
    }
    if (te1 >= 0 && __shfl_sync(FULL, done1, te1)) {
      touch(te1);
      te1 = -1;
    }
    if (__all_sync(FULL, done1) && clr_done) break;
    __nanosleep(200);
  }
}

__device__ __forceinline__ void
load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane, uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const int kbase = warp * KPW + 16 * c;
  const bool valid = g < d.ncols;
  const int pair = valid ? list_pair(S, S.off[d.e] + d.col0 + g) : 0;
  if (d.kind == 1) {
    const __nv_bfloat16* src = p.x + (size_t)pair_token(p.row_token, pair) * HD + kbase;
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + kbase;
    int ns = 64;
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < JPW; j++) {
        if (ns == 64) {  // first try through L1; retries bypass it
          bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        } else {
          bq[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        }
        stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
      }
      if (!__any_sync(FULL, stale)) break;
      __nanosleep(ns);
      ns = min(ns * 2, 512);
    }
  }
}

__device__ __forceinline__ void
stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2], float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++)
    acc[k] += acc2[k];
}

__device__ __forceinline__ void st_el_b16(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(a), "h"(__bfloat16_as_ushort(v)), "l"(pol)
               : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ float swiglu_a(float g, float u) {
  return g / (1.f + __expf(-g)) * u;
}
__device__ __forceinline__ void
epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const int ca = 2 * c, cb = ca + 1;
  // columns past the unit's tokens write a scratch row
  const int pa = ca < d.ncols ? list_pair(S, base + min(ca, d.ncols - 1)) : SCRATCH_PAIRS;
  const int pb = cb < d.ncols ? list_pair(S, base + min(cb, d.ncols - 1)) : SCRATCH_PAIRS;
  if (d.kind == 1) {
    const float gsc = S.gs1[d.e];
    const int f = 8 * d.mt + g;
    const float ga = rb(rb(v[0]) * gsc), gb = rb(rb(v[1]) * gsc), ua = rb(rb(v[2]) * gsc), ub = rb(rb(v[3]) * gsc);
    __nv_bfloat16* inter = p.inter + S.coff;
    {
      const uint64_t pol = pol_evict_last();
      st_el_b16(inter + (size_t)pa * HD + f, to_bf16(swiglu_a(ga, ua)), pol);
      st_el_b16(inter + (size_t)pb * HD + f, to_bf16(swiglu_a(gb, ub)), pol);
    }
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = gsc, w1 = gsc;
    __nv_bfloat16* zbuf = p.zbuf + S.coff;
    zbuf[(size_t)pa * HD + f0] = to_bf16(rb(v[0]) * w0);
    zbuf[(size_t)pa * HD + f1] = to_bf16(rb(v[2]) * w1);
    zbuf[(size_t)pb * HD + f0] = to_bf16(rb(v[1]) * w0);
    zbuf[(size_t)pb * HD + f1] = to_bf16(rb(v[3]) * w1);
  }
  __syncwarp();
  if (lane == 0 && d.ncols > 0)
    atomicAdd(p.ctrl + S.cbase + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);  // ncols 0: dry pass
}

template <int NV>
__device__ __forceinline__ void
epilogue_w13c(const Sched& S, const Desc& d, float (&acc)[NV / 2], int mtl, unsigned char* T, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = S.gs1[d.e];
  const int k = 8 * mtl + g;
  const int ks = (4 * (k >> 6) + (k >> 2 & 3)) & (wmt(NV) == WMT_WIDE ? 3 : 7);
  unsigned char* ptr = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16;
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float ga = rb(rb(acc[4 * q + h]) * gsc), ua = rb(rb(acc[4 * q + 2 + h]) * gsc);
        *reinterpret_cast<__nv_bfloat16*>(ptr + (j + q) * 256 + h * 16) =
            __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++)
      acc[i] = acc[i + 8];
  }
}
template <int NV>
__device__ __forceinline__ void
epilogue_wc(const Params& p, const Sched& S, const Desc& d, float (&acc)[NV / 2], int mt, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const float gsc = S.gs2[d.e];
  const int f = 16 * mt + g;
  const float w0 = gsc, w1 = gsc;
  __nv_bfloat16* zb = p.zbuf + S.coff + f;
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * (j + q) + 2 * c + h;
        const size_t row = (size_t)(col < d.ncols ? list_pair(S, base + min(col, d.ncols - 1)) : SCRATCH_PAIRS) * HD;
        zb[row] = to_bf16(rb(acc[4 * q + h]) * w0);
        zb[row + 8] = to_bf16(rb(acc[4 * q + 2 + h]) * w1);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++)
      acc[i] = acc[i + 8];
  }
}

template <int NV>
__device__ __forceinline__ void run_w(
    const Params& p,
    const Sched& S,
    const Desc& d,
    const unsigned char* ring,
    uint32_t ring_s,
    uint32_t bars_s,
    int n0,
    int warp,
    int lane,
    float4* part,
    int na) {
  float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++) {
    acc0[i] = 0.f;
    acc1[i] = 0.f;
  }
  constexpr int NST = WSTAGES;
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
  {
    constexpr int WUR = 2;
#pragma unroll WUR
    for (int st = 0; st < NST; st++) {
      const int n = n0 + st, slot = (int)((unsigned)n % NSLOT);
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
      const uint64_t d0 = bdesc(ring_s + slot * SLOT + wst(NV));
      const unsigned char* ga = ring + slot * SLOT + m0 * GRAN;
      const unsigned char* gb = ring + slot * SLOT + m1 * GRAN;
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
      uint4 qa[2], qb[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      }
      if constexpr (NV == 16) {
        constexpr int NG = NV / 16;
        const uint32_t tb =
            ring_s + slot * SLOT + wst(NV) + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s = 0; s < 4; s++) {
            uint32_t A[8], b[NG][4];
#pragma unroll
            for (int g = 0; g < NG; g++)
              ldsm_x4w(tb + (4 * jj + s) * (NV / 8) * 256 + g * 512, b[g][0], b[g][1], b[g][2], b[g][3]);
            dequant(sel4(qa[jj], s), Sga, Sha, A[0], A[1], A[2], A[3]);
            dequant(sel4(qb[jj], s), Sgb, Shb, A[4], A[5], A[6], A[7]);
#pragma unroll
            for (int g = 0; g < NG; g++) {
              mma16816(acc0 + 8 * g, A[0], A[1], A[2], A[3], b[g][0], b[g][1]);
              mma16816(acc0 + 8 * g + 4, A[0], A[1], A[2], A[3], b[g][2], b[g][3]);
            }
#pragma unroll
            for (int g = 0; g < NG; g++) {
              mma16816(acc1 + 8 * g, A[4], A[5], A[6], A[7], b[g][0], b[g][1]);
              mma16816(acc1 + 8 * g + 4, A[4], A[5], A[6], A[7], b[g][2], b[g][3]);
            }
          }
        }
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      } else {
        constexpr int GS = NV >= 48 ? 2 : 4;  // k-steps per commit group (register budget)
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s0 = 0; s0 < 4; s0 += GS) {
            uint32_t A[GS][8];
#pragma unroll
            for (int u = 0; u < GS; u++) {
              dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
              dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
            }
            wg_fence();
#pragma unroll
            for (int u = 0; u < GS; u++) {
              const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) |
                                    (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
              wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
              wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
            }
            wg_commit();
            wg_wait<1>();
          }
        }
        wg_wait<0>();
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      }
    }
  }
  if (d.kind == 3) {
    static_assert(NV * 256 <= PART_BYTES, "run_w: the W13 staging tile holds a whole W2 token-tile stage");
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);
    epilogue_w13c<NV>(S, d, acc1, m1, T, lane);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    const uint4* src = reinterpret_cast<const uint4*>(T);
    uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT) * NV * 256);
#pragma unroll
    for (int i = 0; i < NV / 16; i++)
      dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // the tile is read before the next partials land
  } else {
    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
  }
}

template <int NV>
__device__ __forceinline__ void run_wide(
    const Params& p,
    const Sched& S,
    const Desc& d,
    const unsigned char* ring,
    uint32_t ring_s,
    uint32_t bars_s,
    int n0,
    int warp,
    int lane,
    float4* part,
    int na) {
  float acc[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++)
    acc[i] = 0.f;
#pragma unroll 1
  for (int st = 0; st < WSTAGES; st++) {
    const int n = n0 + st, slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // as in run_w
    const uint64_t d0 = bdesc(ring_s + slot * SLOT + wst(NV));
    const unsigned char* ga = ring + slot * SLOT + warp * GRAN;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    uint4 qa[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++)
      qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
    constexpr int GS = 2;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][4];
#pragma unroll
        for (int u = 0; u < GS; u++)
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) |
                                (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc, A[u][0], A[u][1], A[u][2], A[u][3], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
  }
  if (d.kind == 3) {
    static_assert(NV * 128 <= PART_BYTES, "run_wide: the W13 staging tile holds half a W2 token-tile stage");
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc, (d.mt & (WMT - 1)) + warp, T, lane);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    const uint4* src = reinterpret_cast<const uint4*>(T);
    uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT_WIDE) * NV * 128);
    for (int i = warp * 32 + lane; i < NV * 8; i += NCW * 32)
      dst[i] = src[i];
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // the tile is read before the next partials land
  } else {
    epilogue_wc<NV>(p, S, d, acc, d.mt + warp, lane);
  }
}

__device__ __forceinline__ void post(
    Sched& S,
    float4* part,
    uint32_t bars_s,
    int na,
    const Desc& d,
    const float* acc,
    int warp,
    int lane,
    bool pe_ok = false) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
  if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

__device__ void consumer(
    const Params& p,
    Sched& S,
    const Desc* descs,
    const unsigned char* ring,
    uint32_t ring_s,
    float4* part,
    uint32_t bars_s,
    int warp,
    int lane) {
  int n = 0, na = 0, nw13 = 0;
  for (;;) {
    int slot = n % NSLOT;
    Desc d;
    {
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, loader arrival, descriptor
      d = descs[slot];
    }
    if (d.kind == 0) break;
    if (d.kind <= 2) {
      uint4 bq[8][2];
      if constexpr (ROUTE_ROWS) {
#pragma unroll
        for (int i = 0; i < 8; i++)
          bq[i][0] = bq[i][1] = make_uint4(0u, 0u, 0u, 0u);
      }
      int key_prev = -1, tok_prev = -2;
      for (;;) {
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
        if (key != key_prev) {
          const int tok = d.kind == 1 && (lane >> 2) < d.ncols
                              ? pair_token(p.row_token, list_pair(S, S.off[d.e] + d.col0 + (lane >> 2)))
                              : -1;
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev)))
            load_b(p, S, d, warp, lane, bq);
          key_prev = key;
          tok_prev = tok;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        stage_mma(ring + slot * SLOT, warp, lane, bq, acc);
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        post(S, part, bars_s, na++, d, acc, warp, lane);
        n++;
        slot = n % NSLOT;
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        d = descs[slot];
        if (d.kind == 0 || d.kind > 2) break;
      }
      if (d.kind == 0) break;
    }
#ifndef A_PATH_ONLY
    switch (d.nv) {
      case 16:
        run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 32:
        run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 48:
        run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 64:
        run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 80:
        if constexpr (ROUTE_ROWS)
          run_w<80>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        else
          run_wide<80>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 96:
        if constexpr (ROUTE_ROWS)
          run_w<96>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        else
          run_wide<96>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 112:
        if constexpr (ROUTE_ROWS)
          run_w<112>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        else
          run_wide<112>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      default:
        if constexpr (ROUTE_ROWS)
          run_w<128>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        else
          run_wide<128>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
    }
#endif
    n += WSTAGES;
    if (d.kind == 3) {
      while (*reinterpret_cast<volatile int*>(&S.w13_ack) < nw13)
        __nanosleep(32);
      nw13++;
      asm volatile("bar.arrive 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    post(S, part, bars_s, na++, d, nullptr, warp, lane);
  }
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}

__device__ void reducer(const Params& p, Sched& S, float4* part, uint32_t bars_s, int lane, int rk = 0) {
#ifndef A_PATH_ONLY
  if (S.nW[1] > 0) cta_range(S, 1, lane);  // phase 0's: warp 0 at kernel start
#endif
  for (int n = -2;; n++) {
    const int b = (n + NPART) % NPART;
    const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
    if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
    Desc d;
    if (n >= 0) {
      d = S.pdesc[b];
    } else {
      d.kind = n == -2 ? 2 : 1;
      d.e = 0;
      d.mt = 0;
      d.col0 = 0;
      d.ncols = 0;
      d.nv = 0;
      d.stage = 0;
      d.boff = 0;
    }
    if (d.kind == 0) {
      break;
    }
#ifdef A_PATH_ONLY
    if (true) {  // A-only build
#else
    if (d.kind <= 2) {
#endif
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 t = part[(b * NCW + w) * 32 + lane];
        v[0] += t.x;
        v[1] += t.y;
        v[2] += t.z;
        v[3] += t.w;
      }
      __syncwarp();
      if (lane == 0 && n >= 0) mbar_arrive(pempty);
      epilogue(p, S, d, lane, v);
    } else {
      if (d.kind == 3) {
        asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
        if (lane == 0) {
          __threadfence();
          atomicAdd(p.ctrl + S.cbase + C_CNT1 + d.e, wmt(d.nv));
          *reinterpret_cast<volatile int*>(&S.w13_ack) = S.w13_ack + 1;
        }
      } else if (lane == 0) {
        atomicAdd(p.ctrl + S.cbase + C_CNT2 + d.e, wmt(d.nv));
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pempty);
    }
  }
}

__device__ __forceinline__ const uint4* route_z(const __nv_bfloat16* zbase, int row, int r) {
  const int z_row = ROUTE_ROWS ? __shfl_sync(FULL, row, r) : row + r;
  return reinterpret_cast<const uint4*>(zbase + (size_t)z_row * HD);
}

__device__ __forceinline__ unsigned stage_token(
    const Params& p,
    const Sched& S,
    const __nv_bfloat16* zbase,
    int t,
    int row_entry,
    int lane,
    uint4* stage,
    int& row,
    float& topw) {
  unsigned okm;
  if (ROUTE_ROWS) {
    row = row_entry;
    okm = __ballot_sync(FULL, row >= 0);
    topw = row >= 0 ? __ldg(p.topw + row) : 0.f;
  } else {
    row = t * ROW_SLOTS;
    const int e = lane < ROW_SLOTS ? (int)S.eid[row + lane] : NEXP;
    okm = __ballot_sync(FULL, e < NEXP);
  }
#pragma unroll 1
  for (unsigned m = okm; m; m &= m - 1) {
    const int r = __ffs(m) - 1;
    const uint4* z = route_z(zbase, row, r);
    cp_async16(smem_u32(stage + r * 64 + lane), z);
    cp_async16(smem_u32(stage + r * 64 + 32 + lane), z + 1);
  }
  return okm;
}

__device__ __forceinline__ uint32_t sent_bits(uint32_t w) {
  return (~w - 0x00010001u) & w & 0x80008000u;
}
__device__ __forceinline__ bool has_sent8(const uint4& a, const uint4& b) {
  return ((sent_bits(a.x) | sent_bits(a.y) | sent_bits(a.z) | sent_bits(a.w)) |
          (sent_bits(b.x) | sent_bits(b.y) | sent_bits(b.z) | sent_bits(b.w))) != 0u;
}

__device__ __forceinline__ int token_row(const Params& p, int t, int lane) {
  return lane < TOPK ? __ldg(p.token_rows + (t * TOPK + lane)) : -1;
}

__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;              // features per warp
  constexpr int STAGE_U4 = NCW * TOPK * 64;  // uint4 of one staging buffer: [warp][route][2][32 lanes]
  static_assert(NSLOT * SLOT >= 2 * STAGE_U4 * 16, "two staging buffers in the ring");
  const int f = warp * FPW + lane * 16;
  float pw[16];
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float4 v = *reinterpret_cast<const float4*>(S.postw + f + q);
    pw[q] = v.x;
    pw[q + 1] = v.y;
    pw[q + 2] = v.z;
    pw[q + 3] = v.w;
  }
  const __nv_bfloat16* zbase = p.zbuf + S.coff + f;  // read once: S.coff reloads after each cp.async
  uint4* stages = reinterpret_cast<uint4*>(ring) + (size_t)warp * TOPK * 64;
  const int tok0 = ROUTE_ROWS ? __ldg(p.launch_tokens + p.launch) : 0;
  const int ntok = ROUTE_ROWS ? __ldg(p.launch_tokens + p.launch + 1) - tok0 : p.M;
  if ((int)blockIdx.x < ntok) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int row0 = 0, row0_next = 0, token_row_next = -1;
  unsigned okm = 0, okm_next = 0;
  float topw = 0.f, topw_next = 0.f;
  if (ROUTE_ROWS && (int)blockIdx.x < ntok) {
    const int t = tok0 + blockIdx.x;
    okm = stage_token(p, S, zbase, t, token_row(p, t, lane), lane, stages, row0, topw);
    asm volatile("cp.async.commit_group;" ::: "memory");
    if ((int)(blockIdx.x + gridDim.x) < ntok) token_row_next = token_row(p, t + gridDim.x, lane);
  }
  int it = 0;
  for (int j = blockIdx.x; j < ntok; j += gridDim.x, it++) {
    const int t = tok0 + j;
    uint4* stage = stages + (ROUTE_ROWS ? (it & 1) * STAGE_U4 : 0);
    if (ROUTE_ROWS) {
      okm_next = 0;
      if (j + (int)gridDim.x < ntok)
        okm_next = stage_token(
            p, S, zbase, t + gridDim.x, token_row_next, lane, stages + ((it + 1) & 1) * STAGE_U4, row0_next, topw_next);
      if (j + 2 * (int)gridDim.x < ntok) token_row_next = token_row(p, t + 2 * gridDim.x, lane);
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
    } else {
      okm = stage_token(p, S, zbase, t, 0, lane, stage, row0, topw);
      asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    }
    float* cred = S.cred[it & 1][warp];
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      uint4 z0 = stage[r * 64 + lane], z1 = stage[r * 64 + 32 + lane];
      for (int ns = 32; __any_sync(FULL, has_sent8(z0, z1)); ns = min(ns * 2, 128)) {  // not written yet
        const uint4* zb = route_z(zbase, row0, r);  // (retry path only: off the common path)
        __nanosleep(ns);
        z0 = __ldcg(zb);
        z1 = __ldcg(zb + 1);
        stage[r * 64 + lane] = z0;
        stage[r * 64 + 32 + lane] = z1;
      }
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        const float ax = a.x * pw[2 * q], ay = a.y * pw[2 * q + 1];
        s += ax * ax + ay * ay;
      }
      zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        const float ax = a.x * pw[8 + 2 * q], ay = a.y * pw[9 + 2 * q];
        s += ax * ax + ay * ay;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[r] = s;
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float coef = 0.f;
    if (okm >> lane & 1) {
      float tot = 0.f;
#pragma unroll
      for (int ww = 0; ww < NCW; ww++)
        tot += S.cred[it & 1][ww][lane];
      if (!ROUTE_ROWS) topw = it < 8 ? S.ctopw[it * ROW_SLOTS + lane] : __ldg(p.topw + row0 + lane);
      coef = topw * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++)
      o[q] = 0.f;
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      const float cf = __shfl_sync(FULL, coef, r);
      const uint4 z[2] = {stage[r * 64 + lane], stage[r * 64 + 32 + lane]};
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        o[2 * q] += cf * (a.x * pw[2 * q]);
        o[2 * q + 1] += cf * (a.y * pw[2 * q + 1]);
      }
    }
    uint4 ov[2];
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int q = 0; q < 8; q++)
      oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    op[0] = ov[0];
    op[1] = ov[1];
    okm = okm_next;
    row0 = row0_next;
    topw = topw_next;
  }
}

__device__ __forceinline__ void
warp0_schedule(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  build_order(S, lane, p, ring_s, bars_s, false);
  __syncwarp();
#ifndef A_PATH_ONLY
  if (S.nW[0] > 0) cta_range_body(S, 0, lane);
#endif
  if (lane == 0) {
    S.first = 0;
    if (S.a1[0] > S.a0[0]) {
      Desc d;
      get_item(S, 0, 0, d);
      descs[0] = d;
      mbar_arrive(bars_s + (2 * NSLOT) * 8);
      if (!S.early) {
        mbar_expect_tx(bars_s, ASTG);
        tma_load_ef(ring_s, p.w1 + ((size_t)bank_row(S, d.e) * NMT1 + d.mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
        mbar_arrive(bars_s);
#endif
      }
      S.first = 1;
      // the second slot too
      if (S.nW[0] == 0 && n_items(S, 0) > 1) {
        Desc d1;
        get_item(S, 0, 1, d1);
        descs[1] = d1;
        mbar_arrive(bars_s + (2 * NSLOT + 1) * 8);
        if (!S.early2) {  // (else requested at kernel start, with the loader's arrival)
          mbar_expect_tx(bars_s + 8, ASTG);
          tma_load_ef(
              ring_s + SLOT,
              p.w1 + ((size_t)bank_row(S, d1.e) * NMT1 + d1.mt) * ASTG,
              ASTG,
              bars_s + 8,
              l2_evict_first());
#ifdef EARLYARR
          mbar_arrive(bars_s + 8);
#endif
        }
        S.first = 2;
      }
    }
  }
}

__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(
    const Params p,
    const __grid_constant__ CUtensorMap tm1,
    const __grid_constant__ CUtensorMap tm2,
    const __grid_constant__ CUtensorMap tm1w,
    const __grid_constant__ CUtensorMap tm2w) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (ROUTE_ROWS && __ldg(p.launch_tokens + p.launch) == __ldg(p.launch_tokens + p.launch + 1)) return;
  const int npairs = p.M * ROW_SLOTS;
  const int nlist = ROUTE_ROWS ? 0 : npairs;
  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
  constexpr int NIDV = 4;
  int idv[NIDV];
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    idv[u] = i < nlist ? __ldg(p.ids + i) : 0;
  }
#ifdef A_PATH_ONLY
  constexpr int NIDW = MAX_CALL_TOKENS * ROW_SLOTS / 32;
  int idw[NIDW];
  idw[0] = idv[0];
#pragma unroll
  for (int j = 1; j < NIDW; j++)
    idw[j] = (warp == 0 && 32 * j + lane < npairs) ? __ldg(p.ids + 32 * j + lane) : 0;
#endif
  const bool reps = REPLICAS && warp == 0;
  int rep_n = reps ? __ldg(p.rep) : 0, rep_e = reps ? __ldg(p.rep + 1 + lane) : 0;

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, 2);  // producer (weights) + loader (token tile, or a plain arrival)
      mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    for (int b = 0; b < NPART; b++) {
      mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
      mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < NEXP) S.cnt[tid] = ROUTE_ROWS ? __ldg(p.launch_counts + p.launch * NEXP + tid) : 0;
  if (tid == 0) {
    S.early = 0;
    S.early2 = 0;
    S.stag2 = 0;
  }
  Moves mv{0u, 0u, NEXP * 0x01010101u, NO_ID};
#ifdef A_PATH_ONLY
  if (REPLICAS && warp == 0) {
    Routed routed{};
    if (rep_n > 0) routed = routed_experts(idw, npairs, p.local_start / NEXP, rep_e, lane);
    mv = replica_moves(routed, rep_n, rep_e, p.local_start / NEXP, lane);
  }
#else
  if (REPLICAS && warp == 0) {
    const bool here = lane < rep_n && (rep_e >> 8 & 255) == p.local_start / NEXP;
#pragma unroll
    for (int k = 0; k < RMAX; k++) {
      const int id = __reduce_max_sync(FULL, here && (rep_e >> 16) == NEXP + k ? rep_e & 255 : -1);
      if (lane == k) S.hg[k] = id < 0 ? NO_ID : id;
    }
    if (lane < MAXRANKS) S.tm[lane] = 0u;
    S.rep[lane] = rep_e;
    if (lane == 0) S.nrep = rep_n;
  }
#endif
#if defined(A_PATH_ONLY) && !defined(MPASS)
  if (p.M <= 8 && warp == 0) {
    const int le = idw[0] - p.local_start, le2 = idw[1] - p.local_start;
    const unsigned lm = (__reduce_or_sync(
                             FULL,
                             ((lane < npairs && (unsigned)le < (unsigned)NEXP) ? 1u << le : 0u) |
                                 ((32 + lane < npairs && (unsigned)le2 < (unsigned)NEXP) ? 1u << le2 : 0u)) &
                         ~mv.lent) |
                        mv.alias;
    const int n_a = __popc(lm);
    if (lane == 0 && n_a > 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
      const bool two = n_a >= 2 && P < nA;
      const int cP = acost(P), cA = acost(nA);
      const int a0 = two ? aunit(b * cP / G) : aunit(b * cA / G);
      const int a1 = two ? aunit((b + 1) * cP / G) : aunit((b + 1) * cA / G);
      if (a1 > a0) {
        const int e = (int)__fns(lm, 0, a0 / NMT1 + 1), mt = a0 % NMT1;
        mbar_expect_tx(bars_s, ASTG);
        tma_load_ef(ring_s, p.w1 + ((size_t)alias_row(mv.ha, e) * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
        mbar_arrive(bars_s);
#endif
        S.early = 1;
        if (a1 > a0 + 1) {  // phase 0's second item: the range's next A unit
          const int u1 = a0 + 1, e1 = (int)__fns(lm, 0, u1 / NMT1 + 1), mt1 = u1 % NMT1;
          S.stag2_e = alias_row(mv.ha, e1);
          S.stag2_mt = mt1;
          S.stag2_t = gtime();
          S.stag2 = 1;
          S.early2 = 1;
        }
      }
    }
  }
#endif
#ifdef A_PATH_ONLY
  if (REPLICAS && warp == 0) {  // (after the first weights: the other warps read these past the barrier)
    S.amap[lane] = (unsigned char)alias_row(mv.ha, lane);
    if (lane < RMAX) {
      S.hg[lane] = mv.hg;
      S.ha[lane] = (unsigned char)(mv.ha >> (8 * lane) & 255u);
    }
    if (lane == 0) S.lent = mv.lent;
  }
#endif
  __syncthreads();
  Hosted hosted{};
  if (REPLICAS) {
#pragma unroll
    for (int k = 0; k < RMAX; k++) {
      hosted.hg[k] = S.hg[k];
      hosted.ha |= REPLICAS_EARLY ? (unsigned)S.ha[k] << (8 * k) : 0u;
    }
    hosted.lent = REPLICAS_EARLY ? S.lent : 0u;
    if (!REPLICAS_EARLY) rep_n = S.nrep;
  }
  unsigned long long seen[MAXRANKS / 2] = {};
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    if (i < nlist) S.eid[i] = (unsigned char)local_slot(hosted, idv[u], p.local_start);
    if (!REPLICAS_EARLY && rep_n > 0) see_id(seen, idv[u], i < nlist);
  }
#ifndef A_PATH_ONLY  // the A-only builds take at most 256 routing ids: the loads above cover them
  constexpr int NIDG = 8;
#pragma unroll 1
  for (int i0 = tid + NIDV * NTHREADS; i0 < nlist; i0 += NIDG * NTHREADS) {
    int idg[NIDG];
#pragma unroll
    for (int u = 0; u < NIDG; u++) {
      const int i = i0 + u * NTHREADS;
      idg[u] = i < nlist ? __ldg(p.ids + i) : 0;
    }
#pragma unroll
    for (int u = 0; u < NIDG; u++) {
      const int i = i0 + u * NTHREADS;
      if (i < nlist) S.eid[i] = (unsigned char)local_slot(hosted, idg[u], p.local_start);
      if (rep_n > 0) see_id(seen, idg[u], i < nlist);
    }
  }
  if (rep_n > 0) {
#pragma unroll
    for (int r = 0; r < MAXRANKS; r++) {
      const unsigned m = __reduce_or_sync(FULL, (unsigned)(seen[r / 2] >> (32 * (r % 2))));
      if (lane == 0 && m) atomicOr(&S.tm[r], m);
    }
  }
#else
  static_assert(MAX_CALL_TOKENS * ROW_SLOTS <= NIDV * NTHREADS, "routing ids of the A-only builds");
#endif
  if (tid == 0) {
    S.cpar = (int)(gen / gridDim.x & 1u);
    S.cbase = CSET0 + CSET * S.cpar;
    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
  if (REPLICAS && !REPLICAS_EARLY) {
    Routed routed{};
    if (rep_n > 0) {
      rep_e = S.rep[lane];
#pragma unroll
      for (int r = 0; r < MAXRANKS; r++)
        add_rank(routed, r, S.tm[r], p.local_start / NEXP, rep_e);
    }
    mv = replica_moves(routed, rep_n, rep_e, p.local_start / NEXP, lane);
    if (warp == 0) S.amap[lane] = (unsigned char)alias_row(mv.ha, lane);
  }
#pragma unroll 1
  for (int b = warp * 32; b < nlist; b += NTHREADS) {
    const int i = b + lane;
    int e = i < nlist ? S.eid[i] : NEXP;
    if (REPLICAS && !REPLICAS_EARLY && rep_n > 0) {
      const int moved = e < NEXP   ? ((mv.lent >> e & 1u) ? NEXP : e)
                        : e > NEXP ? (int)(mv.ha >> (8 * (e - NEXP - 1)) & 255u)
                                   : NEXP;
      if (moved != e) S.eid[i] = (unsigned char)moved;
      e = moved;
    }
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (warp != 0) {
    if (warp < NCW) {
      for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32)
        cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
      if (tid - 32 < NEXP) {
        cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + bank_row(S, tid - 32));
        cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + bank_row(S, tid - 32));
      }
      for (int i = tid - 32; !ROUTE_ROWS && i < 8 * ROW_SLOTS; i += NCW * 32 - 32) {
        const int t = blockIdx.x + (i / ROW_SLOTS) * gridDim.x;
        if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * ROW_SLOTS + i % ROW_SLOTS);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const size_t xbytes = ROUTE_ROWS ? 0 : (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128;
         o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
    if (warp == W_LOAD && lane == 0 && *reinterpret_cast<volatile int*>(&S.stag2)) {
      const unsigned long long t1 = S.stag2_t + STAG2;
      while (gtime() < t1) {
      }
      mbar_expect_tx(bars_s + 8, ASTG);
      tma_load_ef(
          ring_s + SLOT, p.w1 + ((size_t)S.stag2_e * NMT1 + S.stag2_mt) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#ifdef EARLYARR
      mbar_arrive(bars_s + 8);
#endif
    }
    if (!ROUTE_ROWS && warp < NCW) {
      build_pairs7(S, p, warp, lane);
    }
  }
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
  __syncthreads();
  if (warp >= NCW) {
    // registers to the consumer warpgroups
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2, &tm1w, &tm2w);
      __syncwarp();
    } else if (warp == W_HELP) {
      helper(p, S, lane);
    } else if (warp == W_RED) {
      reducer(p, S, part, bars_s, lane);
    } else {
      loader(p, S, descs, ring_s, bars_s, lane);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
    if (S.n_wexp > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    combine(p, S, ring, warp, lane);
  }
  __syncthreads();
  if (tid == 0) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
  }
}

}  // namespace

}  // namespace sglang
