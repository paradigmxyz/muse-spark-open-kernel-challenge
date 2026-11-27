"""Expert sharing between EP ranks in long prefill (Muse Spark NVFP4 experts on sm_90a), planned on the GPU.

A light rank takes runs of rows of heavy ranks' hot experts: the giver copies the expert's packed weights into a slot of
the taker and skips those rows; the taker runs the same kernels on them and its final kernel adds them to its own routes
of the same tokens. A pair's output row depends only on its token's row and the expert's weights, so a taken row is the
row the owner computes, and every route is computed and added once (own norm and routing weight, FP32) in the partial
sum of the rank that computed it. Only the reduce groups the terms differently, so the last bits can differ from the
unshared forward's (the norm's sums of squares stay float atomics in arrival order). A kernel plans from THIS layer's
gathered routes, which every rank counts alike: all write the same plan, the host decides nothing. Every rank issues the
same launches (a kernel with no part in the plan returns) on 3 streams, [..] being a wait or check:
  main: count, plan, mark, own routing and gather, merge, [own copies out], gate/up, down, [both side streams], final.
  give: weights, scales, notes and flags to the takers' slots; behind the GEMM launches, [every taker's word].
  take: [slots filled, notes = this plan's runs], words to the givers, taken rows' gather, gate/up, down, [no slot rewritten].
Plans that differ stop the server, never drop or double a route: a taker traps on a note that is not its plan's run,
and a wait of WAIT_S traps instead of hanging. A prefill GEMM block holds nearly all of an SM's registers, so a copy
block beside them would wait for their grid: copies leave right after the plan and are done before the rank's own GEMMs.
forward() runs for T >= T_MIN where live() holds. Needs --enable-layernorm-sp and prefill CUDA graphs with
--cuda-graph-max-bs-prefill under T_MIN (else setup() allocates nothing and every forward runs the plain path). Off with
SGLANG_ENABLE_MUSE_SPARK_MOE_SHARE=0 or under SGLANG_ENABLE_DETERMINISTIC_INFERENCE (see DET)."""

import logging
import os
from itertools import accumulate

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_sm90_launch import Kernels, tensor_map

# fmt: off

_LOG = logging.getLogger(__name__)
ON = envs.SGLANG_ENABLE_MUSE_SPARK_MOE_SHARE.get()
DET = envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()  # stock fixes the reduce order there: no route-dependent grouping
T_MIN = 8192
UNIT, MIN_ROWS = 128, 1024  # a move: whole prefill-kernel units, at least MIN_ROWS rows
SLOTS = 2  # experts a rank takes per layer
WAIT_S = 20
WKEYS = ("w13p8", "s13p", "w2n8", "s2")
PAGE = 4096  # each shared-buffer piece starts on this boundary
NO_MC = "TORCH_SYMM_MEM_DISABLE_MULTICAST"  # torch reads it at every rendezvous
_states = []
_S = None  # None: not set up; False: off; else the shared state
DD = ON and envs.SGLANG_ENABLE_MUSE_SPARK_MOE_SHARE_PUSH.get()
# the pull (moe_share_xpull_u) beside the gate/up GEMM: its SMs and its shared memory (moe_wgt's
# 167,008 B or moe_wgs's 93,280 B do not fit beside it)
PULL = ON and envs.SGLANG_ENABLE_MUSE_SPARK_MOE_SHARE_PULL.get() and envs.SGLANG_ENABLE_MUSE_SPARK_MOE_SHARE_PULL_U.get()
PULL_U_SMS, PULL_U_SMEM = 4, 150 * 1024

BLK = 512
MOVES = 8 * SLOTS  # most moves in one layer: each fills one slot
# ls (64-bit words, this rank's): the copy kernel's list, at LS_PUB the stores, at LS_FLAG the slots' flag addresses
LS_PUB = 1 + 12 * MOVES
LS_FLAG = LS_PUB + 2 + 10 * MOVES
_SRC = (
  f"#define BLK {BLK}\n#define SLOTS {SLOTS}\n#define MOVES {MOVES}\n#define SHARE_UNIT {UNIT}\n"
  f"#define SHARE_MIN_ROWS {MIN_ROWS}\n#define WAIT_NS {WAIT_S * 10**9}ull\n#define LS_PUB {LS_PUB}\n#define LS_FLAG {LS_FLAG}\n"
  + r"""
typedef unsigned long long u64;
typedef unsigned int u32;
// pl (ints, this rank's): the layer's plan and this rank's part
#define PL_EPOCH 0  // this layer's call number, equal on all ranks; never 0 (a cleared flag)
#define PL_N 1      // moves
#define PL_NRUN 2   // runs this rank marks: given away or taken
#define PL_UNITS 3  // 128-row units this rank takes
#define PL_NACK 4   // runs this rank gives away
#define PL_MOVE 8   // per move: giver, taker, rows, expert, its rows given before, taker's slot
#define PL_RUN (PL_MOVE + 6 * MOVES)  // per run: expert, first, end (among its tokens), slot row, slot (-1: given away), other rank
#define PL_ACK (PL_RUN + 6 * MOVES)   // per run given away: the flag word for its taker's word
// lay (64-bit words, set once): each rank's buffer [8], then where its pieces are
#define LAY_W 8
#define LAY_WB 12
#define LAY_GS 16
#define LAY_RUN 17  // the givers' notes: 3 ints per slot
#define LAY_FLAG 18 // flag words: slot s filled [SLOTS], then rank t's word for its slot s [8][SLOTS]
#define LAY_DDR 19  // the push (DD below; 0 when off): rows received [2][world][rmax][KD] bf16,
#define LAY_DDS 20  // their stamps [2][world][rmax],
#define LAY_DDW 21  // words: [s] rank s's rows are in, [8] the taken rows are, [9] moe_dd_comb's ticket
#define LAY_XS 22   // the pull, 0 when off: own rows [2][rmax][KD] bf16 (normed)
#define LAY_XSF 23  // [2] flags: the call each half is for

// PLAN_C begin: integer plan (compares world x values: the mean is total / world). It levels load = rows + cg per run
// given away + ct once it takes: the heaviest rank gives whole units of its hottest expert to the lightest rank with a
// free slot. A giver gives <= `most` rows and never takes, a taker takes <= `cap` rows (its room) and never gives.
// Ties: lowest rank, lowest expert; <= world x slots moves. cnt: rows per expert (rank e / (experts / world) owns e).
__device__ __forceinline__ int share_plan(const int* cnt, int* left, int experts, int world, int most, int slots, int cg,
                                          int ct, int cap, int* out) {
  const int per = experts / world;
  long long eff[8], total = 0;
  int open_[8], given[8], took[8], n = 0;
  for (int r = 0; r < world; ++r) {
    eff[r] = 0; open_[r] = slots; given[r] = 0; took[r] = 0;
    for (int k = 0; k < per; ++k) { left[r * per + k] = cnt[r * per + k]; eff[r] += cnt[r * per + k]; }
    total += eff[r];
  }
  for (;;) {
    int d = 0, t = -1;
    for (int r = 1; r < world; ++r) if (eff[r] > eff[d]) d = r;
    if (took[d]) break;
    for (int r = 0; r < world; ++r) if (open_[r] && r != d && !given[r] && (t < 0 || eff[r] < eff[t])) t = r;
    if (t < 0) break;
    int e = d * per;
    for (int k = 1; k < per; ++k) if (left[d * per + k] > left[e]) e = d * per + k;
    const int tc = open_[t] == slots ? ct : 0;
    const long long tot = total + cg + tc;
    long long m = world * (eff[d] + cg) - tot;  // world x (load - mean)
    const long long b = tot - world * (eff[t] + tc), c = (long long)world * left[e], g = (long long)world * (most - given[d]);
    const long long h = (long long)world * (cap - took[t]);
    if (b < m) m = b;
    if (c < m) m = c;
    if (g < m) m = g;
    if (h < m) m = h;
    if (m < 0) break;
    const int mv = (int)(m / ((long long)world * SHARE_UNIT)) * SHARE_UNIT;
    if (mv < SHARE_MIN_ROWS || mv <= cg) break;
    int* o = out + 6 * n;
    o[0] = d; o[1] = t; o[2] = mv; o[3] = e; o[4] = cnt[e] - left[e]; o[5] = slots - open_[t];
    eff[d] += cg - mv; eff[t] += mv + tc; total = tot; left[e] -= mv; --open_[t]; given[d] += mv; took[t] += mv; ++n;
  }
  return n;
}
// The next call's number, skipping 0 ('cleared' in a flag word).
__device__ __forceinline__ u32 share_next(u32 e) { return e + 1u ? e + 1u : 1u; }
// PLAN_C end

// One thread waits for another rank to store this layer's number in this rank's flag word.
__device__ void share_await(const u32* flag, u32 epoch) {
  u64 t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (;;) {
    u32 v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
    if (v == epoch) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 > WAIT_NS) asm volatile("trap;");  // the other rank never came
    __nanosleep(64);
  }
  __threadfence_system();
}

// Rows per expert (global ids) per block of BLK tokens.
extern "C" __global__ void __launch_bounds__(1024) moe_share_count(const int* ids, int npairs, int* blk) {
  __shared__ int h[256];
  if (threadIdx.x < 256) h[threadIdx.x] = 0;
  __syncthreads();
  const int p0 = blockIdx.x * (8 * BLK), p1 = min(npairs, p0 + 8 * BLK);
  for (int p = p0 + threadIdx.x; p < p1; p += 1024) {
    const u32 e = (u32)ids[p];
    if (e < 256u) atomicAdd(&h[e], 1);  // an id outside the experts is no rank's row
  }
  __syncthreads();
  if (threadIdx.x < 256) blk[blockIdx.x * 256 + threadIdx.x] = h[threadIdx.x];
}

// The plan (pl) from the counts, and this rank's part: its runs for moe_share_mark and the lists (ls) of what it sends
// per run given away (weights, scales, note) to the taker's slot, whose flag it clears first.
extern "C" __global__ void __launch_bounds__(256) moe_share_plan(const int* blk, int nblk, int rank, int world, int most,
    int slots, int cg, int ct, int cap, const u64* lay, const unsigned char* w0, const unsigned char* w1,
    const unsigned char* w2, const unsigned char* w3, const u32* gs13, const u32* gs2, int lstart, int* pl, u64* ls) {
  __shared__ int cnt[256], left[256];
  int s = 0;
  for (int b = 0; b < nblk; ++b) s += blk[b * 256 + threadIdx.x];
  cnt[threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.x) return;
  const int n = share_plan(cnt, left, 256, world, most, slots, cg, ct, cap, pl + PL_MOVE);
  const unsigned char* wsrc[4] = {w0, w1, w2, w3};
  int nrun = 0, start = 0, ng = 0;
  for (int i = 0; i < n; ++i) {
    const int* m = pl + PL_MOVE + 6 * i;
    const int d = m[0], t = m[1], mv = m[2], e = m[3], slot = m[5];
    if (d != rank && t != rank) continue;
    int* r = pl + PL_RUN + 6 * nrun++;
    r[0] = e; r[1] = m[4]; r[2] = m[4] + mv; r[3] = start; r[4] = d == rank ? -1 : slot; r[5] = d == rank ? t : d;
    if (t == rank) { start += mv; continue; }
    const u64 dst = lay[t];
    for (int k = 0; k < 4; ++k) {
      const u64 nb = lay[LAY_WB + k];
      u64* q = ls + 1 + 3 * (4 * ng + k);
      q[0] = (u64)wsrc[k] + (u64)(e - lstart) * nb; q[1] = dst + lay[LAY_W + k] + (u64)slot * nb; q[2] = nb;
    }
    u64* q = ls + LS_PUB + 2 + 10 * ng;
    q[0] = dst + lay[LAY_GS] + 4 * slot; q[1] = gs13[e - lstart];
    q[2] = dst + lay[LAY_GS] + 4 * (SLOTS + slot); q[3] = gs2[e - lstart];
    for (int k = 0; k < 3; ++k) { q[4 + 2 * k] = dst + lay[LAY_RUN] + 4 * (3 * slot + k); q[5 + 2 * k] = (u32)(k == 2 ? mv : m[3 + k]); }
    ls[LS_FLAG + ng] = dst + lay[LAY_FLAG] + 4 * slot;
    *(volatile u32*)ls[LS_FLAG + ng] = 0;  // the slot is being rewritten: its last reader checks the flag after its rows
    pl[PL_ACK + ng++] = SLOTS + t * SLOTS + slot;
  }
  __threadfence_system();
  ls[0] = 4 * ng; ls[LS_PUB] = 5 * ng; ls[LS_PUB + 1] = ng;
  pl[PL_N] = n; pl[PL_NRUN] = nrun; pl[PL_UNITS] = start / SHARE_UNIT; pl[PL_NACK] = ng;
  pl[PL_EPOCH] = (int)share_next((u32)pl[PL_EPOCH]);
}

// Copies a list's segments (16-byte multiples).
extern "C" __global__ void __launch_bounds__(512) moe_share_copy(const u64* list) {
  __shared__ u64 seg[3];
  const int n = (int)list[0];
  if (n == 0) return;
  const u64 CH = 262144;
  for (u64 c = blockIdx.x;; c += gridDim.x) {
    if (threadIdx.x == 0) {
      u64 k = c;
      seg[2] = 0;
      for (int i = 0; i < n; ++i) {
        const u64 nb = list[3 + 3 * i], nc = (nb + CH - 1) / CH;
        if (k < nc) { seg[0] = list[1 + 3 * i] + k * CH; seg[1] = list[2 + 3 * i] + k * CH; seg[2] = min(CH, nb - k * CH); break; }
        k -= nc;
      }
    }
    __syncthreads();
    const u64 nb = seg[2];
    const uint4* src = (const uint4*)seg[0];
    uint4* dst = (uint4*)seg[1];
    __syncthreads();
    if (nb == 0) return;
    for (u64 i = threadIdx.x; i < nb / 16; i += blockDim.x) dst[i] = src[i];
  }
}

// After the copies (stream order), one thread: the list's stores, then this layer's number to the takers' flags.
extern "C" __global__ void moe_share_pub(const u64* ls, const int* pl) {
  const u64* list = ls + LS_PUB;
  const int ns = (int)list[0], nf = (int)list[1];
  for (int i = 0; i < ns; ++i) *(u32*)list[2 + 2 * i] = (u32)list[3 + 2 * i];
  __threadfence_system();
  for (int i = 0; i < nf; ++i) *(volatile u32*)ls[LS_FLAG + i] = (u32)pl[PL_EPOCH];
  __threadfence_system();
}

// A thread per token: own[pair] = its expert, -1 if given away; spos[pair] = its slot row if taken here (stok[row] = its token; moves are whole units, so none is stale), else -1.
// Zeroes the sums of squares (ss, sqs); block 0 writes the slots' unit table and its counters.
extern "C" __global__ void __launch_bounds__(BLK) moe_share_mark(const int* ids, int ntok, const int* blk, const int* pl,
    int* own, int* spos, int* stok, float* ss, float* sqs, int* units, int* nunits, int* done, int ndone) {
  __shared__ int tot[MOVES][BLK / 32], pre[MOVES];
  const int nrun = pl[PL_NRUN];
  const int* run = pl + PL_RUN;
  const int t = blockIdx.x * BLK + threadIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if ((int)threadIdx.x < nrun) {
    int s = 0;
    for (int b = 0; b < (int)blockIdx.x; ++b) s += blk[b * 256 + run[6 * threadIdx.x]];
    pre[threadIdx.x] = s;
  }
  int id[8], at[MOVES], before[MOVES];
  for (int i = 0; i < 8; ++i) id[i] = t < ntok ? ids[8 * t + i] : -1;
  for (int j = 0; j < nrun; ++j) {
    int k = -1;
    for (int i = 0; i < 8; ++i)
      if (id[i] == run[6 * j]) k = i;
    const unsigned m = __ballot_sync(0xffffffffu, k >= 0);
    at[j] = k;
    before[j] = __popc(m & ((1u << lane) - 1u));
    if (lane == 0) tot[j][w] = __popc(m);
  }
  __syncthreads();
  if (t < ntok) {
    int sp[8];
    for (int i = 0; i < 8; ++i) sp[i] = -1;
    for (int j = 0; j < nrun; ++j) {
      if (at[j] < 0) continue;
      int r = pre[j] + before[j];
      for (int i = 0; i < w; ++i) r += tot[j][i];
      const int* q = run + 6 * j;
      if (r >= q[1] && r < q[2]) {
        if (q[4] < 0) id[at[j]] = -1;
        else { sp[at[j]] = q[3] + r - q[1]; stok[sp[at[j]]] = t; }
      }
    }
    for (int i = 0; i < 8; ++i) { own[8 * t + i] = id[i]; spos[8 * t + i] = sp[i]; ss[8 * t + i] = 0.f; }
    sqs[t] = 0.f;
  }
  if (blockIdx.x) return;
  for (int u = threadIdx.x; u < ndone; u += BLK) {
    done[u] = 0;
    for (int j = 0; j < nrun; ++j) {
      const int* q = run + 6 * j;
      if (q[4] >= 0 && SHARE_UNIT * u >= q[3] && SHARE_UNIT * u < q[3] + q[2] - q[1]) {
        units[3 * u] = q[4]; units[3 * u + 1] = SHARE_UNIT * u; units[3 * u + 2] = SHARE_UNIT;
      }
    }
  }
  if (threadIdx.x == 0) { nunits[0] = pl[PL_UNITS]; nunits[1] = 0; }
}

// One thread. mode 0, a giver: every run it gave away is taken (its taker's word). mode 1, a taker before its slots'
// rows: each slot's weights are in and its note is this plan's run (else the plans differ: stop); the giver gets its
// word. mode 2, a taker after those rows: no slot was rewritten while it read it.
extern "C" __global__ void moe_share_wait(const int* pl, u32* flag, const int* note, const u64* lay, int rank, int mode) {
  const u32 epoch = (u32)pl[PL_EPOCH];
  for (int i = 0; mode == 0 && i < pl[PL_NACK]; ++i) share_await(flag + pl[PL_ACK + i], epoch);
  for (int j = 0; mode && j < pl[PL_NRUN]; ++j) {
    const int* q = pl + PL_RUN + 6 * j;
    const int s = q[4];
    if (s < 0) continue;
    if (mode == 2) {
      if (*(volatile u32*)(flag + s) != epoch) asm volatile("trap;");
      continue;
    }
    share_await(flag + s, epoch);
    if (note[3 * s] != q[0] || note[3 * s + 1] != q[1] || note[3 * s + 2] != q[2] - q[1]) asm volatile("trap;");
    *(volatile u32*)(lay[q[5]] + lay[LAY_FLAG] + 4 * (SLOTS + rank * SLOTS + s)) = epoch;
  }
  __threadfence_system();
  if (mode == 2 && lay[LAY_DDW]) *(volatile u32*)(lay[rank] + lay[LAY_DDW] + 32) = epoch;  // the push may add them
}

// A taker, after its own gather read pos: its taken pairs get rows from row top as positions, for the final kernel.
extern "C" __global__ void __launch_bounds__(512) moe_share_merge(const int* spos, int npairs, int* pos, int top, const int* pl) {
  if (!pl[PL_UNITS]) return;
  for (int p = blockIdx.x * 512 + threadIdx.x; p < npairs; p += gridDim.x * 512)
    if (spos[p] >= 0) pos[p] = spos[p] + top;
}

// DD, the push: a rank sums a token's local routes as moe_final_c (slot order, FP32, one BF16 rounding) into its owner's
// slot [rank][row]; the owner adds them in rank order (FP32, one rounding). PL_EPOCH picks the half, stamps the rows.
#define KD 4096      // the prefill module's KD
#define DD_NEED 288  // a unit's count once its down rows are out (gate/up 8 warps x NRT 32 + down 2 warpgroups x NRT 16)
typedef unsigned short u16;
__device__ __forceinline__ float dd_f(u32 h) { return __uint_as_float(h << 16); }  // the BF16 in the low half
__device__ __forceinline__ u32 dd_bf2(float a, float b) {  // BF16(a) low, BF16(b) high, round to nearest even
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint4 dd_pack(const float* a) {
  return make_uint4(dd_bf2(a[0], a[1]), dd_bf2(a[2], a[3]), dd_bf2(a[4], a[5]), dd_bf2(a[6], a[7]));
}
// acc += moe_final_c's terms y (1 + w) r of a route's 16 columns
__device__ __forceinline__ void dd_add(float* acc, uint4 a, uint4 b, float r, const float* wf) {
  const u32 q[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int k = 0; k < 16; ++k) acc[k] += dd_f(q[k >> 1] >> (k & 1) * 16) * wf[k] * r;
}

// DD_SMS CTAs beside the down GEMM (their PDL dependent) push the tokens in the order of the last own unit of their
// local routes, taken routes last: lane 0 waits for DD_NEED counts on every unit up to the token's. The last CTA tells
// every owner its rows are in.
extern "C" __global__ void __launch_bounds__(1024, 1) moe_dd_comb(const u16* Y, const int* __restrict__ pos,
    const int* __restrict__ own, int lo, const int* __restrict__ units2, const int* __restrict__ nunits2,
    const float* __restrict__ tw, const float* sumsq, const u16* __restrict__ nw1, const int* done, int t,
    int top, const int* __restrict__ pl, const u64* __restrict__ lay, int rank, int world, int rmax) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ int sm[];
  __shared__ int nfin;
  __shared__ u64 ob[8], os[8];  // per owner: this rank's slot rows and stamps in this half
  float* wfs = (float*)sm;  // 1 + w widened
  int* ex = sm + KD + KD / 16;  // per local expert: first row, first big unit, big units, small unit
  int* hist = ex + 128;
  const int tid = threadIdx.x, n0 = nunits2[0], nu = n0 + nunits2[1], G = gridDim.x;
  const int nt = (t - (int)blockIdx.x + G - 1) / G;
  u32* ord = (u32*)(hist + nu + 1);  // the pushed tokens in key order: key << 16 | token
  short* key = (short*)(ord + nt);  // token i's last own unit; nu: a taken route; -1: not pushed
  const u32 e = (u32)pl[PL_EPOCH];
  u32* w = (u32*)(lay[rank] + lay[LAY_DDW]);
  for (int c = tid; c < KD; c += 1024) wfs[c + (c >> 4)] = dd_f(nw1[c]);
  if (tid < 32) { ex[tid] = ex[32 + tid] = 1 << 30; ex[64 + tid] = 0; ex[96 + tid] = -1; }
  if (tid < world) {
    const u64 h = ((u64)(e & 1) * world + rank) * rmax;
    ob[tid] = lay[tid] + lay[LAY_DDR] + h * KD * 2;
    os[tid] = lay[tid] + lay[LAY_DDS] + h * 4;
  }
  for (int k = tid; k <= nu; k += 1024) hist[k] = 0;
  __syncthreads();
  for (int i = tid; i < nu; i += 1024) {  // an expert's big units are in a row, first rows first
    const int x = units2[3 * i];
    atomicMin(ex + x, units2[3 * i + 1]);
    if (i < n0) { atomicMin(ex + 32 + x, i); atomicAdd(ex + 64 + x, 1); }
    else ex[96 + x] = i;
  }
  __syncthreads();
  for (int i = tid; i < nt; i += 1024) {
    const int j = blockIdx.x + G * i;
    int k = -1;
    for (int s = 0; s < 8; ++s) {
      const int q = pos[8 * j + s];
      if (q >= top) k = nu;
      else if (q >= 0 && k < nu) {
        const int x = own[8 * j + s] - lo, u = (q - ex[x]) / SHARE_UNIT;
        k = max(k, u < ex[64 + x] ? ex[32 + x] + u : ex[96 + x]);
      }
    }
    key[i] = (short)k;
    if (k >= 0) atomicAdd(hist + k, 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int per = (nu + 32) / 32, k0 = tid * per, k1 = min(nu + 1, k0 + per);
    int c = 0, x;
    for (int k = k0; k < k1; ++k) c += hist[k];
    x = c;
    for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(~0u, x, d); if (tid >= d) x += y; }
    if (tid == 31) nfin = x;
    x -= c;
    for (int k = k0; k < k1; ++k) { const int h = hist[k]; hist[k] = x; x += h; }
  }
  __syncthreads();
  for (int i = tid; i < nt; i += 1024) {
    const int k = key[i];
    if (k >= 0) ord[atomicAdd(hist + k, 1)] = (u32)k << 16 | (blockIdx.x + G * i);
  }
  __syncthreads();
  const int nit = 8 * nfin, rows = (t + world - 1) / world, lane = tid & 31, wid = tid >> 5;
  const int col = (wid & 7) * 512 + lane * 16;
  const float* wf = wfs + col + (col >> 4);
  int wm = -1, pn = -1;  // lane 0: every own unit <= wm is done
  u32 kn = 0;
  bool tr = false;  // lane 0: the taken rows are in
  float wn = 0.f;
  if (wid < nit) {
    kn = ord[wid >> 3];
    if (lane < 8) { pn = pos[8 * (kn & 0xFFFF) + lane]; wn = tw[8 * (kn & 0xFFFF) + lane]; }
  }
  for (int it = wid; it < nit; it += 32) {
    const int j = kn & 0xFFFF, k = kn >> 16, p = pn;
    const float rw = wn;
    if (it + 32 < nit) {
      kn = ord[(it + 32) >> 3];
      pn = -1;
      if (lane < 8) { pn = pos[8 * (kn & 0xFFFF) + lane]; wn = tw[8 * (kn & 0xFFFF) + lane]; }
    }
    if (lane == 0)  // own units up to the token's are down (a taken route: the take chain's word too)
      for (u64 t0 = 0, now;;) {
        const bool ou = wm < min(k, nu - 1);
        if (!ou && (tr || k < nu)) break;
        int v;
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ou ? done + wm + 1 : (const int*)w + 8) : "memory");
        if (ou ? v >= DD_NEED : (int)((u32)v - e) >= 0) {
          if (ou) ++wm;
          else tr = true;
          continue;
        }
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (!t0) t0 = now;
        if (now - t0 > WAIT_NS) asm volatile("trap;");
        __nanosleep(32);
      }
    __syncwarp();  // lane 0's acquire before every lane's loads
    unsigned mm = __ballot_sync(~0u, lane < 8 && p >= 0);  // the local routes, slot order
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    while (mm) {
      const int la = __ffs(mm) - 1;
      mm &= mm - 1;
      const bool two = mm != 0;
      const int lb = two ? __ffs(mm) - 1 : la;
      if (two) mm &= mm - 1;
      const int pa = __shfl_sync(~0u, p, la), pb = __shfl_sync(~0u, p, lb);
      const float wa = __shfl_sync(~0u, rw, la), wb = __shfl_sync(~0u, rw, lb);
      const uint4* ya = (const uint4*)(Y + (size_t)pa * KD + col);
      const uint4* yb = (const uint4*)(Y + (size_t)pb * KD + col);
      const uint4 a0 = __ldcg(ya), a1 = __ldcg(ya + 1);
      const float sa = __ldcg(sumsq + pa);
      uint4 b0 = a0, b1 = a1;
      float sb = sa;
      if (two) { b0 = __ldcg(yb); b1 = __ldcg(yb + 1); sb = __ldcg(sumsq + pb); }
      dd_add(acc, a0, a1, wa * rsqrtf(sa * (1.0f / KD) + 1e-8f), wf);
      if (two) dd_add(acc, b0, b1, wb * rsqrtf(sb * (1.0f / KD) + 1e-8f), wf);
    }
    const int o = j / rows, r = j - o * rows;
    uint4* d = (uint4*)(ob[o] + (u64)r * KD * 2) + (col >> 3);
    d[0] = dd_pack(acc);
    d[1] = dd_pack(acc + 8);
    if (col == 0) ((u32*)os[o])[r] = e;
  }
  __syncthreads();  // every row of this CTA is stored
  if (tid == 0) {
    __threadfence_system();
    if (atomicInc(w + 9, gridDim.x - 1) == gridDim.x - 1) {  // the last CTA (the ticket wraps to 0)
      __threadfence_system();
      for (int s = 0; s < world; ++s)
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"((u32*)(lay[s] + lay[LAY_DDW]) + rank), "r"(e) : "memory");
    }
  }
}

// The owner: row r = the sum, in rank order, of the slots [s][r] with this call's stamp, FP32, one rounding (no slot:
// 0, a reduce-scatter pad).
extern "C" __global__ void __launch_bounds__(512) moe_dd_sum(u16* __restrict__ out, const int* __restrict__ pl,
    const u64* __restrict__ lay, int rank, int world, int rows, int rmax) {
  const u32 e = (u32)pl[PL_EPOCH];
  const u64 b = lay[rank];
  if ((int)threadIdx.x < world) {  // rank s's rows of this call are in (it may be one call ahead: wrap-safe >=)
    const u32* f = (const u32*)(b + lay[LAY_DDW]) + threadIdx.x;
    u64 t0, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (u32 v;;) {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
      if ((int)(v - e) >= 0) break;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      if (now - t0 > WAIT_NS) asm volatile("trap;");
      __nanosleep(64);
    }
  }
  __syncthreads();
  const size_t h = (size_t)(e & 1) * world * rmax;  // this call's half
  const u32* st = (const u32*)(b + lay[LAY_DDS]) + h;
  const uint4* rv = (const uint4*)(b + lay[LAY_DDR]) + h * (KD / 8) + threadIdx.x;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    float acc[8] = {};
    for (int s = 0; s < world; ++s) {
      const size_t i = (size_t)s * rmax + row;
      if (__ldcg(st + i) != e) continue;
      const uint4 v = __ldcg(rv + i * (KD / 8));
      const u32 q[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += dd_f(q[k >> 1] >> (k & 1) * 16);
    }
    ((uint4*)(out + (size_t)row * KD))[threadIdx.x] = dd_pack(acc);
  }
}

// The pull: after rmsnorm wrote this rank's rows into half h (stream order), flag h = the number of the call the next
// plan starts. One thread.
extern "C" __global__ void moe_share_xpub(const int* pl, const u64* lay, int rank, int h) {
  __threadfence_system();
  *(volatile u32*)((u32*)(lay[rank] + lay[LAY_XSF]) + h) = share_next((u32)pl[PL_EPOCH]);
  __threadfence_system();
}

// moe_xgather without the gathered rows, beside gate/up: a CTA a unit (units2 order), a warp a row q from owner
// o = stok[q] / rpr's half h (rmax rows) once o published it for this call, moe_xgather's K order; lanes fence, lane 0
// counts rdy[unit]. One CTA an SM; dependents start at once.
extern "C" __global__ void __launch_bounds__(1024, 1) moe_share_xpull_u(const int* __restrict__ units,
    const int* __restrict__ nunits, const int* __restrict__ stok, int rpr, int rmax, int h, const int* __restrict__ pl,
    const u64* __restrict__ lay, int* __restrict__ rdy, u32* __restrict__ xg) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int nu = nunits[0] + nunits[1], lane = threadIdx.x & 31;
  const int sl = 4 * (lane >> 4) + 8 * (lane & 3) + ((lane >> 2) & 3);
  const u32 e = (u32)pl[PL_EPOCH];
  u32 seen = 0;  // owners seen published
  for (int u = blockIdx.x; u < nu; u += gridDim.x) {
    const int q0 = __ldcg(units + 3 * u + 1), q1 = q0 + __ldcg(units + 3 * u + 2);
    for (int q = q0 + (threadIdx.x >> 5); q < q1; q += 32) {
      const int tok = __ldcg(stok + q), o = tok / rpr;
      if (!(seen >> o & 1)) {
        if (lane == 0) share_await((const u32*)(lay[o] + lay[LAY_XSF]) + h, e);
        __syncwarp();
        seen |= 1u << o;
      }
      const u32* src = (const u32*)(lay[o] + lay[LAY_XS]) + ((size_t)h * rmax + tok - o * rpr) * (KD / 2) + lane;
      u32* dst = xg + (size_t)q * (KD / 2) + lane;
#pragma unroll 1
      for (int r0 = 0; r0 < KD / 64; r0 += 16) {
        u32 v[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) v[k] = __ldcg(src + (r0 + k) * 32);  // not L1: peer rows
#pragma unroll
        for (int k = 0; k < 16; ++k) dst[(r0 + k) * 32] = __shfl_sync(~0u, v[k], sl);
      }
      __threadfence();
      __syncwarp();
      if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(rdy + u) : "memory");
    }
  }
}
"""
)
_NAMES = ("moe_share_count", "moe_share_plan", "moe_share_copy", "moe_share_pub", "moe_share_mark", "moe_share_wait", "moe_share_merge",
     "moe_dd_comb", "moe_dd_sum", "moe_share_xpub", "moe_share_xpull_u")  # fmt: skip
DD_SMS = 12

def dd_smem(tmax: int, maxu: int) -> int:
  """moe_dd_comb's shared memory (>= 150 KB: no prefill GEMM block beside it)."""
  return max(150 * 1024, 4 * (4096 + 256 + 128 + maxu + 1) + 6 * -(-tmax // DD_SMS))
# moe_share_wait may wait resident beside a GEMM block: few registers
_K = Kernels(
  "muse_spark_moe_share",
  lambda name: (_SRC, {"compute_capability": "90a", "nvcc_options": ["--maxrregcount=24"] if name == "moe_share_wait" else None}),
)

def register(st: dict) -> None:
  """muse_spark_nvfp4_moe_sm90.enable() names every MoE layer's state, in model order."""
  st["share_idx"] = len(_states)
  _states.append(st)

def live() -> bool:
  """This forward may share: gathered routes (sequence-parallel), not captured, not stock's deterministic mode."""
  from sglang.srt.runtime_context import get_forward

  return not DET and not torch.cuda.is_current_stream_capturing() and bool(get_forward().sp_active)

def _pieces(pf, st: dict, tmax: int) -> tuple:
  """A rank's part of the shared buffer -> (bytes per piece, page-aligned starts, total): what the other ranks write
    and this rank's own state (so nothing stays in torch's pool: the capture's first warmup, where setup runs, sizes the
    graph pool from it)."""
  p = 8 * tmax
  rows = p + tmax  # own rows from 0 (at most p), taken rows from p (at most tmax)
  size = {k: SLOTS * st[k][0:1].numel() * st[k].element_size() for k in WKEYS}
  size |= {"gs": 8 * SLOTS, "note": 12 * SLOTS, "flag": 36 * SLOTS, "y": rows * pf.KD * 2, "ss": rows * 4}
  size |= {"blk": -(-tmax // BLK) * 1024, "own": p * 4, "spos": p * 4, "stok": tmax * 4, "unit": (4 * (tmax // UNIT) + 2) * 4}
  size |= {"pl": PAGE, "ls": 8 * (LS_FLAG + MOVES), "lay": 8 * 32}
  if DD:
    w = 256 // pf.N_LOCAL
    size |= {"ddr": 4 * pf.KD * w * -(-tmax // w), "dds": 8 * w * -(-tmax // w), "ddw": 40}
  if PULL:
    size |= {"xs": 4 * pf.KD * -(-tmax // (256 // pf.N_LOCAL)), "xsf": 8}
  at = list(accumulate((-(-n // PAGE) * PAGE for n in size.values()), initial=0))
  return size, dict(zip(size, at)), at[-1]

def _state(pf, st: dict, raw, peers: list, rank: int, tmax: int) -> dict:
  """This rank's shared state: raw = its part of the shared buffer, peers = every rank's part as mapped here."""
  bf, i32, f32, p, maxu = torch.bfloat16, torch.int32, torch.float32, 8 * tmax, tmax // UNIT
  size, off, _ = _pieces(pf, st, tmax)
  sms = torch.cuda.get_device_properties(raw.device).multi_processor_count
  part = {k: raw[off[k] : off[k] + n] for k, n in size.items()}
  for k in ("flag", "pl", "ls", "unit") + (("dds", "ddw") if DD else ()) + (("xsf",) if PULL else ()):
    part[k].zero_()
  lay = part["lay"].view(torch.int64)
  lay[: len(peers)] = torch.tensor(peers)
  lay[8:19] = torch.tensor([off[k] for k in WKEYS] + [size[k] // SLOTS for k in WKEYS] + [off[k] for k in ("gs", "note", "flag")])
  lay[19:22] = torch.tensor([off[k] for k in ("ddr", "dds", "ddw")] if DD else [0, 0, 0])  # the buffer is not zeroed
  lay[22:24] = torch.tensor([off["xs"], off["xsf"]] if PULL else [0, 0])
  slot = {"fast": True}
  for k in WKEYS:
    slot[k] = part[k].view(st[k].dtype).view((SLOTS,) + tuple(st[k].shape[1:]))
  gs = part["gs"].view(f32)
  slot["gs13"], slot["gs2"] = gs[:SLOTS], gs[SLOTS:]
  for codes, scales, tiles, box in (("w13p8", "s13p", 512, 8), ("w2n8", "s2", 256, 16)):  # as pf.prepare()
    slot["tm_" + codes] = tensor_map(slot[codes], 1, (256, pf.NSTEP, SLOTS * tiles), (512, 512 * pf.NSTEP), (256, 1, box), 0)
    slot["tm_" + scales] = tensor_map(slot[scales], 1, (64, pf.NSTEP, SLOTS * tiles // 2), (128, 128 * pf.NSTEP), (64, 1, 8), 0)
  unit, ss = part["unit"].view(i32), part["ss"].view(f32)
  return {
    "world": len(peers), "rank": rank, "tmax": tmax, "p": p, "maxu": maxu, "slots": SLOTS, "keep": raw, "slot": slot,
    "y": part["y"].view(bf).view(p + tmax, pf.KD), "ss": ss, "blk": part["blk"].view(i32), "own": part["own"].view(i32),
    "pl": part["pl"].view(i32), "ls": part["ls"].view(torch.int64), "lay": lay, "flag": part["flag"].view(i32),
    "note": part["note"].view(i32),
    # the slots' pf.route_prep() tables
    "sprep": {"max_units": maxu, "units2": unit[: 3 * maxu], "nunits2": unit[3 * maxu : 3 * maxu + 2],
         "done": unit[3 * maxu + 2 :], "pos": part["spos"].view(i32), "stok": part["stok"].view(i32), "sumsq": ss[p:]},
    "give": torch.cuda.Stream(), "take": torch.cuda.Stream(),
    "sms": sms, "copy": (44, 512),  # copy kernel CTAs and threads
    # the plan's charges in GEMM rows: per run given away (its copy: ~0.08 ms = 590 rows measured), and per take
    # a share of the forward's rows (with the push a taker ends late, so it gets less than a level share)
    "cost": (300, 3 / 64), "drows": -(-tmax // len(peers)),
    # the pull's halves, taken in turn (every rank counts the same calls)
    "xs": part["xs"].view(bf).view(2, -1, pf.KD) if PULL else None, "calls": 0,
  }  # fmt: skip

def setup(pf, st: dict):
  """At the first live call after load, on every rank at the same point: the buffers the ranks share, or off for all."""
  global _S
  from sglang.srt.distributed import all_tp_ranks
  from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
      _allocate_symmetric_memory,
  )
  from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe_sm90 import _warm_cap
  from sglang.srt.model_executor.cuda_graph_config import Backend
  from sglang.srt.runtime_context import get_exec, get_parallel

  g, cg = get_parallel().tp_group, get_exec().graph.cuda_graph_config
  # A prefill graph bucket of T_MIN rows or more would replay long prefill and never run this step; without
  # prefill graphs (or known buckets) no capture warm-up runs this allocation.
  bs = None if cg is None else cg.prefill.bs
  usable = bool(bs) and cg.prefill.backend != Backend.DISABLED and max(bs) < T_MIN
  world, rank, s, tmax = g.world_size, g.rank_in_group, None, _warm_cap()
  # a taker decodes a giver's scales with its own kernel form: all layers on all ranks must be on the fast one
  ok = ON and world > 1 and world * pf.N_LOCAL == 256 and all(x["fast"] and "nw1" in x for x in _states)
  ok = ok and st["local"] == (rank * pf.N_LOCAL, pf.N_LOCAL)  # the plan reads an expert's rank from its id
  if ok and not usable:
    _LOG.info("muse_spark_moe_share: off, it needs prefill CUDA graphs whose largest bucket is under %d rows", T_MIN)
    ok = False
  ok = all_tp_ranks(ok, "muse_spark_moe_share")  # before the shared buffers: all ranks allocate them or none
  global DD  # the push's token order is 16-bit, its CTA one an SM
  DD = DD and tmax < 65536 and dd_smem(tmax, pf.N_LOCAL + -(-8 * tmax // pf.UNIT_TOKENS)) <= 227 * 1024
  try:
    if ok:
      total = _pieces(pf, st, tmax)[2]
      # no NVLink multicast object: the buffer is addressed per peer only, and a rank failing to join one would
      # block the others in torch's rendezvous for good
      old = os.environ.get(NO_MC)
      os.environ[NO_MC] = "1"
      try:
        raw, sig = _allocate_symmetric_memory(total, st["w13p8"].device, g.cpu_group)
      finally:
        del os.environ[NO_MC]
        if old is not None:
          os.environ[NO_MC] = old
      s = _state(pf, st, raw, [sig.get_buffer(i, [total], torch.uint8).data_ptr() for i in range(world)], rank, tmax)
      s["sig"] = sig
      for name in _NAMES:  # get() sets the shared memory once
        smem = dd_smem(tmax, pf.N_LOCAL + -(-8 * tmax // pf.UNIT_TOKENS)) if name == "moe_dd_comb" else 0
        _K.get(name, PULL_U_SMEM if name == "moe_share_xpull_u" else smem)
      if PULL:  # the gate/up rdy builds: now, never inside a forward (the waits trap after WAIT_S)
        for n48 in (False, True):
          pf._KERNELS_R.get(pf._wgt_name(1, True, n48), pf.WGT_SMEM)
        pf._KERNELS_R.get(pf._wgs_name(1, True), pf.WGS_SMEM[1])
  except Exception as exc:  # noqa: BLE001 - this rank votes no
    ok = False
    _LOG.warning("muse_spark_moe_share is unusable on this rank: %r", exc)
  _S = s if all_tp_ranks(ok, "muse_spark_moe_share") else False
  _LOG.info(
    "muse_spark_moe_share: %s (rank %d of %d, this rank %s, forwards up to %d rows, unit pull %s)",
    "on" if _S else "off", rank, world, "ok" if ok else "no", tmax, "on" if PULL else "off",
  )  # fmt: skip
  return _S

def publish(x, w, eps: float):
  """The pull's first step: this rank's rows x, rmsnormed as forward() would after the gather (row-wise: same
    bits), into its next half of the shared buffer + that half's flag. -> those rows."""
  from sgl_kernel import rmsnorm

  S = _S
  h = S["half"] = S["calls"] & 1
  S["calls"] += 1
  out = S["xs"][h][: x.shape[0]]
  rmsnorm(x.contiguous(), w, eps, out=out)
  _K.launch("moe_share_xpub", (1, 1, 1), (1, 1, 1), [S["pl"], S["lay"], S["rank"], h])
  return out

def _units(pf, prep: dict, state: dict, x, xg, inter, y, sms: int, mid=None, push=None, pull=None, rdy=None) -> None:
  """pf.experts() from the gather to the down GEMM: rows to y, sums of squares to prep["sumsq"]. mid: called behind
    the gather (gate/up then launches plain, behind what mid issued or waited for). mid=None, the slots' chain: whole
    units only, so the two launches for units of at most pf.WGS_MAX tokens are skipped (the next launch must then be
    plain to wait for the whole chain). push: issued before the down GEMM. pull: (rows a rank, rows a half, half): x is
    this rank's rows; each row comes from its owner. rdy (with pull): the rows land unit by unit beside gate/up,
    the pull's programmatic dependents on the other SMs, each unit waiting in rdy."""
  m, max_units, fast = prep["m"], prep["max_units"], state["fast"]
  p = m * 8
  if rdy is None:  # else the unit pull below, behind mid()
    pf._launch("moe_xgather", (min((p + 7) // 8, 8 * sms), 1, 1), (256, 1, 1), [x, prep["pos"], p, xg], pdl=True)
  if mid:
    mid()
  if rdy is not None:
    _K.launch("moe_share_xpull_u", (PULL_U_SMS, 1, 1), (1024, 1, 1),
         [prep["units2"], prep["nunits2"], prep["stok"], *pull, _S["pl"], _S["lay"], rdy, xg], PULL_U_SMEM)  # fmt: skip
  for mode, codes, scales, gs, xin, items in ((1, "tm_w13p8", "tm_s13p", "gs13", xg, 32), (2, "tm_w2n8", "tm_s2", "gs2", inter, 16)):
    if push and mode == 2:
      push()
      sms -= DD_SMS
    args = [pf._tmap_rows(xin), pf._tmap_rows(xin, 64), pf._tmap_rows(xin, 32), state[codes], state[scales], state[gs],
        prep["units2"], prep["nunits2"], inter, y, prep["sumsq"], state["nw1"], prep["done"]]  # fmt: skip
    la, n = pf._launch, sms
    if rdy is not None and mode == 1:  # gate/up's build with the rdy wait; the unit pull keeps its SMs
      la, n, args = pf._launch_r, sms - PULL_U_SMS, args + [rdy]
    la(pf._wgt_name(mode, fast, m >= pf.N48_MIN), (min(max_units * items, n), 1, 1), (384, 1, 1), args, pf.WGT_SMEM,
         pdl=not mid or mode == 2 or rdy is not None)  # fmt: skip
    if mid:
      la(pf._wgs_name(mode, fast), (min(max_units * items, pf.WGS_CTAS[mode] * n), 1, 1), (384, 1, 1), args, pf.WGS_SMEM[mode], pdl=True)

def forward(pf, st: dict, x, ids, tw, lo: int):
  """pf.experts(x, pf.route_prep(ids, tw, lo, st), st) with this layer's shares: bfloat16 [T, 4096] (DD: this
    rank's rows of the cross-rank sum, as sp_reduce_scatter's)."""
  S = _S if _S is not None else setup(pf, st)
  t = ids.shape[0]
  if not S or t > S["tmax"] or torch.cuda.is_current_stream_capturing():
    return pf.experts(x, pf.route_prep(ids, tw, lo, st), st)
  pull = (x.shape[0], S["xs"].shape[1], S["half"]) if x.shape[0] < t else None  # x: publish()'s rows of this rank
  p, nb, sms, slot, sp, top, pl = 8 * t, -(-t // BLK), S["sms"], S["slot"], S["sprep"], S["p"], S["pl"]
  main, give, take = torch.cuda.current_stream(), S["give"], S["take"]
  wait = lambda mode: _K.launch("moe_share_wait", (1, 1, 1), (1, 1, 1), [pl, S["flag"], S["note"], S["lay"], S["rank"], mode])  # noqa: E731
  main.wait_stream(give)  # the layer before no longer reads its lists and tables
  main.wait_stream(take)
  _K.launch("moe_share_count", (nb, 1, 1), (1024, 1, 1), [ids, p, S["blk"]])
  _K.launch("moe_share_plan", (1, 1, 1), (256, 1, 1),
       [S["blk"], nb, S["rank"], S["world"], S["tmax"], S["slots"], S["cost"][0], int(S["cost"][1] * t), t, S["lay"]] + [st[k] for k in WKEYS]
       + [st["gs13"], st["gs2"], lo, pl, S["ls"]])  # fmt: skip
  give.wait_stream(main)
  with torch.cuda.stream(give):
    _K.launch("moe_share_copy", (S["copy"][0], 1, 1), (S["copy"][1], 1, 1), [S["ls"]])
    _K.launch("moe_share_pub", (1, 1, 1), (1, 1, 1), [S["ls"], pl])
  _K.launch("moe_share_mark", (nb, 1, 1), (BLK, 1, 1),
       [ids, t, S["blk"], pl, S["own"], sp["pos"], sp["stok"], S["ss"], sp["sumsq"], sp["units2"], sp["nunits2"], sp["done"], S["maxu"]])  # fmt: skip
  slot["nw1"], sp["m"] = st["nw1"], t
  # one work-buffer pair for both chains: a taker's own rows end below t (the mean), its taken ones (at most t) use the last t
  xg = torch.empty((p, pf.KD), dtype=torch.bfloat16, device=x.device)
  inter = torch.empty((p, pf.KD), dtype=torch.bfloat16, device=x.device)
  srdy = torch.zeros(S["maxu"], dtype=torch.int32, device=x.device) if pull else None  # the slots' rows landed, per unit
  take.wait_stream(main)
  with torch.cuda.stream(take):
    wait(1)
    _units(pf, sp, slot, x, xg[p - t :], inter[p - t :], S["y"][top:], sms - DD * DD_SMS, pull=pull, rdy=srdy)  # the SMs the own push leaves
    wait(2)
  prep = pf.route_prep(S["own"][:p].view(t, 8), tw, lo, st)
  prep["sumsq"] = S["ss"]  # the taken rows' sums of squares sit above this rank's own

  def mid():  # behind its own gather: the taken pairs' positions; its GEMMs start once its copies are out
    _K.launch("moe_share_merge", (sms, 1, 1), (512, 1, 1), [sp["pos"], p, prep["pos"], top, pl])
    main.wait_stream(give)

  def push():  # between the two GEMMs, programmatic edges both ways
    _K.launch("moe_dd_comb", (DD_SMS, 1, 1), (1024, 1, 1),
         [S["y"], prep["pos"], S["own"], lo, prep["units2"], prep["nunits2"], prep["tw"], prep["sumsq"], st["nw1"],
         prep["done"], t, top, pl, S["lay"], S["rank"], S["world"], S["drows"]],
         dd_smem(S["tmax"], prep["max_units"]), pdl=True)  # fmt: skip

  rdy = torch.zeros(prep["max_units"], dtype=torch.int32, device=x.device) if pull else None  # the own rows landed, per unit
  _units(pf, prep, st, x, xg, inter, S["y"], sms, mid, push if DD else None, pull, rdy)
  with torch.cuda.stream(give):  # a run nobody takes would be a dropped route: every taker's word
    wait(0)
  main.wait_stream(give)
  main.wait_stream(take)
  if DD:
    rows = -(-t // S["world"])
    out = torch.empty((rows, pf.KD), dtype=torch.bfloat16, device=x.device)
    _K.launch("moe_dd_sum", (4 * sms, 1, 1), (512, 1, 1), [out, pl, S["lay"], S["rank"], S["world"], rows, S["drows"]])
    return out
  out = torch.empty((t, pf.KD), dtype=torch.bfloat16, device=x.device)
  # behind both side streams, never a programmatic dependent
  pf._launch(pf.FIN_NAME, (min(2 * t, pf._fin_ctas(sms)), 1, 1), (256, 1, 1),
       [S["y"], prep["pos"], prep["tw"], prep["sumsq"], st["nw1"], out, 2 * t])  # fmt: skip
  return out
