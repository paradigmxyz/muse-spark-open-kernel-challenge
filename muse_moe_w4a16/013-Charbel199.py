# okc: problem=muse_moe_w4a16
"""Routed experts of Muse Spark (muse_moe_w4a16) on H200: top-8 of 256 experts, 32 local ones (EP8), hidden 4096,
expert width 4096, NVFP4 weights (E2M1 codes, E4M3 16-wide block scales, an FP32 global scale per expert), BF16
activations. Per local route (token t, expert e, weight g):
    h = silu(x[t] @ W1[e].T) * (x[t] @ W3[e].T);  y = h @ W2[e].T;  out[t] += g * rmsnorm(y * (1 + post_norm_w))

Design
- prepare() repacks the weights losslessly: codes into the mma / wgmma register-fragment order (8 E2M1 codes per
  32-bit word placed so that 4 mask / rotate ops turn them into BF16 bits), block scales as exact 8-bit e5m3 values
  or, when every scale allows it, 6-bit fields (E4M3 byte - 64). The kernels dequantize in registers (one HMUL2 by
  the block scale) and apply the global scale in FP32 in the epilogue. Blocks whose scale is zero get zero codes.
- Every call routes on the GPU (no host sync, CUDA-graph safe): pairs (token, expert) are sorted into per-expert
  slots and split into chunks; the kernels are chained with programmatic dependent launch (PDL), and the consumers
  of GEMM2's output (the norm) spin on self-validating words instead of waiting for the whole grid.
- Persistent state between calls (counters, flags, handoff buffers) is always returned to its idle value by the
  call that used it.

Dispatch (M = tokens per call; larger calls run in 512-token slices)
    M == 1          moe_d1h            one fused kernel: GEMM1 + GEMM2 + norm, 128 CTAs, register-resident partial y
    2 <= M <= 64    moe_gemm (G1, G2)  mma.sync m16n8k16, stream of (chunk, 32-row tile) items claimed from a queue;
                    + moe_norm_sum     hot32-capable instances when M > 16 (an expert can get 17+ pairs)
    65 <= M <= 512  moe_route_ws -> moe_gather_ws -> moe_ws (G1, G2) -> moe_norm_sum: warp-specialized wgmma,
                    TMA (cp.async.bulk) producers, stream-K split by a measured cost model
Scored shapes: decode M = 1 / 16 / 32 and verify M = 8 / 128 / 256.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config


# Common helpers, routing and the small-M path (GEMM kernels, norm, host launch).
CUDA_SMALL = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

#define KDIM 4096              // hidden size: GEMM1's K, GEMM2's N
#define GROUPS (KDIM / 64)     // 64-wide K groups
#define WARPS 4                // small-M GEMM CTA: 4 warps
#define GPW (GROUPS / WARPS)   // K groups per warp
#define UNITS 16               // K steps per small-M item: one K group per warp each
#define NE_MAX 32              // local experts
#define MAXCH 1024             // chunk table capacity

// Small M: GEMM1's CTA 0 publishes the routing tables GEMM2 needs, inside done1 (zeroed by the norm every call):
// [0, 32) valid | cnt << 16 | off per local expert, [32] valid | total chunks, [33, 33 + 128) valid | chunk descriptor.
// Every word validates itself (bit 31), so a reader needs no flag and no ordering between words.
#define PT_OFF (MAXCH + 4)
#define PT_WORDS (33 + 128)
__device__ __forceinline__ unsigned ld_relaxed_u32(const unsigned* p) {
  unsigned v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_relaxed_u32(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
// Self-validating GEMM2 -> norm handoff (no fence, no grid dependency for the token CTAs): y travels as 32-bit words
// {bf16, bf16} in a persistent buffer whose every word is YEMPTY between calls; GEMM2 never stores YEMPTY (ycanon), the
// norm CTA owning a word spins until it is not YEMPTY, uses it and stores YEMPTY back. pos works the same way
// (-1 = not yet written, -2 = not a local route). Relaxed (strong) 32-bit accesses: each word is single-copy atomic.
#define YEMPTY 0xFFFFFFFFu
__device__ __forceinline__ uint32_t ycanon(uint32_t w) { return w == YEMPTY ? 0x7FFF7FFFu : w; }   // (NaN, NaN) either way
__device__ __forceinline__ uint4 ld_relaxed_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_v4(void* p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t lanemask_lt() {
  uint32_t m; asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m)); return m;
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// NVFP4 dequantization. A lane's 32-bit code word holds 8 E2M1 codes placed (at repack) so that 4 masks / rotates give
// four BF16x2 words whose bits are the codes' sign / exponent / mantissa (a value of E2M1 * 2^-126); one HMUL2 by the
// block scale (BF16x2, scale * 2^119 or 2^112, applied with the global scale in the epilogue) then gives the weights.
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s2) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s2)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s2) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s2)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t ldg32_stream(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// Activation loads. x (GEMM1) is never written during the call: non-coherent path is fine. inter (GEMM2) is written by
// GEMM1, whose lifetime overlaps GEMM2's under PDL, so the .nc path may serve stale lines: use a coherent load.
template <bool G1>
__device__ __forceinline__ uint4 ldx(const uint4* p) {
  if (G1) return __ldg(p);
  return __ldca(p);
}

// Routing shared by the small-M GEMM kernels (identical in every CTA: deterministic, no atomics): cnt / off per local
// expert, and the chunk table (chunks of <= CHUNK pairs of one expert) as packed descriptors; wcnt is scratch.
struct Routing {
  int cnt[NE_MAX];
  int off[NE_MAX];
  int wcnt[WARPS][NE_MAX];
  int total_chunks;
  int chunk_d[MAXCH];         // expert | first slot << 5 | pair count << 18
};
#define CH_SET(R_, idx, e_, slot_, pc_) ((R_).chunk_d[idx] = (e_) | ((slot_) << 5) | ((pc_) << 18))
#define CD_E(d) ((int)((d) & 31))
#define CD_SLOT(d) ((int)(((d) >> 5) & 8191))
#define CD_PC(d) ((int)(((d) >> 18) & 63))

// Lanes whose key equals k (k in [0, 32)), from the 5 warp-wide ballots of the key bits and the ballot of valid lanes.
// The ballots are the same in every lane, so any lane can evaluate this for any k (e.g. its own lane index).
__device__ __forceinline__ uint32_t key_mask(int k, const uint32_t (&bm)[5], uint32_t vm) {
  uint32_t m = vm;
#pragma unroll
  for (int b = 0; b < 5; ++b) m &= ((k >> b) & 1) ? bm[b] : ~bm[b];
  return m;
}

// All 128 threads (L <= 512 routes). Each warp owns a contiguous range of 32-id batches and keeps its ids in registers
// (one load round trip). Pass 1: lane e counts expert e over the warp's batches, and keeps per batch its rank among the
// lanes with its key and the count of expert `lane`. Warp 0 scans counts -> offsets, per-warp bases and the chunk table.
// Pass 2 (SORT): slot = this warp's running base for the expert (lane e's, one shuffle) + rank, so slots follow the flat
// (token, k) order like a stable counting sort; fills sorted_token[slot] = token and (one CTA) pos_out[flat] = slot | -2.
// Collectives stay out of data-dependent branches: every warp runs 4 fixed steps, out-of-range ids are invalid.
// post2() runs right after the chunk table is complete.
template <int CHUNK, bool SORT, class Post2>
__device__ void route(Routing& R, int (*wc)[NE_MAX], const int* __restrict__ ids, int L, int ls, int ne, int* sorted_token,
                      int* pos_out, Post2 post2) {
  constexpr int RB = 4, NW = WARPS;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (L == 8) {
    // One token: its local routes in route order, one pair (= one chunk) each; slot = rank among the local routes.
    if (warp == 0) {
      const int key = lane < 8 ? __ldg(ids + lane) - ls : -1;
      const bool valid = (unsigned)key < (unsigned)ne;
      const uint32_t vm = __ballot_sync(0xffffffffu, valid);
      const int slot = __popc(vm & lanemask_lt());
      R.cnt[lane] = 0; R.off[lane] = 0;
      __syncwarp();
      if (valid) {
        R.cnt[key] = 1; R.off[key] = slot;
        CH_SET(R, slot, key, slot, 1);
        if (SORT) sorted_token[slot] = 0;
      }
      if (SORT && pos_out && lane < 8) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + lane), valid ? (unsigned)slot : (unsigned)-2);
      if (lane == 0) R.total_chunks = __popc(vm);
    }
    __syncthreads();
    return;
  }
  const int nb = (L + 31) >> 5;
  const int b0 = warp * nb / NW, nbw = (warp + 1) * nb / NW - b0;
  const int nbmax = (nb + NW - 1) / NW;   // same in every warp (depends on L only): uniform early exit
  int key[RB];
  // every load issued before any use: a use between the loads made each one wait for the previous round trip
#pragma unroll
  for (int k = 0; k < RB; ++k) key[k] = k < nbmax ? __ldg(ids + min((b0 + k) * 32 + lane, L - 1)) : 0;   // clamped
#pragma unroll
  for (int k = 0; k < RB; ++k) { const int i = (b0 + k) * 32 + lane; key[k] = (k < nbw && i < L) ? key[k] - ls : -1; }
  int cnt = 0;
  int rk[RB], ck[RB];   // per batch: this lane's rank among the lanes with its key, count of expert `lane`
#pragma unroll
  for (int k = 0; k < RB; ++k) {
    if (k >= nbmax) break;
    const bool valid = (unsigned)key[k] < (unsigned)ne;
    uint32_t bm[5];
#pragma unroll
    for (int b = 0; b < 5; ++b) bm[b] = __ballot_sync(0xffffffffu, (key[k] >> b) & 1);
    if (SORT) {
      const uint32_t vm = __ballot_sync(0xffffffffu, valid);
      ck[k] = __popc(key_mask(lane, bm, vm));
      rk[k] = __popc(key_mask(key[k] & 31, bm, vm) & lanemask_lt());
      cnt += ck[k];
    } else
    cnt += __popc(key_mask(lane, bm, __ballot_sync(0xffffffffu, valid)));
  }
  wc[warp][lane] = lane < ne ? cnt : 0;
  __syncthreads();
  if (warp == 0) {
    int c[NW], ct = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = wc[w][lane]; ct += c[w]; }
    int inc = ct;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    const int off = inc - ct;
    R.cnt[lane] = ct; R.off[lane] = off;
    int base = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { wc[w][lane] = base; base += c[w]; }
    // Longest items first (LPT): hot32 chunks (17..32 pairs, CHUNK 32 only), then hot chunks (9..16 pairs), then plain
    // ones (1..8), each class in expert order, so both GEMMs' queues end with short items (GEMM2 inherits the order
    // through the published table).
    if constexpr (CHUNK == 32) {
      const int n32 = ct / 32 + (ct % 32 > 16 ? 1 : 0);
      const int rr = (ct % 32 > 16) ? 0 : ct % 32;              // pairs left after the hot32 chunks
      const int nhot = rr > 8 ? 1 : 0, nrest = (rr > 0 && rr <= 8) ? 1 : 0;
      int tinc = n32, hinc = nhot, rinc = nrest;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, tinc, o);
        const int v = __shfl_up_sync(0xffffffffu, hinc, o), w = __shfl_up_sync(0xffffffffu, rinc, o);
        if (lane >= o) { tinc += u; hinc += v; rinc += w; }
      }
      const int T32 = __shfl_sync(0xffffffffu, tinc, 31), H = T32 + __shfl_sync(0xffffffffu, hinc, 31);
      for (int j = 0; j < n32; ++j) CH_SET(R, tinc - n32 + j, lane, off + 32 * j, min(ct - 32 * j, 32));
      if (nhot) CH_SET(R, T32 + hinc - 1, lane, off + 32 * n32, rr);
      if (nrest) CH_SET(R, H + rinc - 1, lane, off + 32 * n32, rr);
      if (lane == 31) R.total_chunks = H + rinc;
    } else {
      const int nhot = ct / 16 + (ct % 16 > 8 ? 1 : 0);
      const int nrest = (ct % 16 > 0 && ct % 16 <= 8) ? 1 : 0;
      int hinc = nhot, rinc = nrest;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, hinc, o), w = __shfl_up_sync(0xffffffffu, rinc, o);
        if (lane >= o) { hinc += v; rinc += w; }
      }
      const int H = __shfl_sync(0xffffffffu, hinc, 31);
      for (int j = 0; j < nhot; ++j) CH_SET(R, hinc - nhot + j, lane, off + 16 * j, min(ct - 16 * j, 16));
      if (nrest) CH_SET(R, H + rinc - 1, lane, off + (ct & ~15), ct & 15);
      if (lane == 31) R.total_chunks = H + rinc;
    }
  }
  __syncthreads();
  post2();
  if (SORT) {
    int base = wc[warp][lane];   // lane e: next slot of expert e for this warp
#pragma unroll
    for (int k = 0; k < RB; ++k) {
      if (k >= nbmax) break;
      const int i = (b0 + k) * 32 + lane;
      const bool valid = (unsigned)key[k] < (unsigned)ne;
      const int slot = __shfl_sync(0xffffffffu, base, key[k] & 31) + rk[k];
      base += ck[k];
      if (valid) {
        sorted_token[slot] = i >> 3;
        if (pos_out) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)slot);
      } else if (pos_out && k < nbw && i < L) {
        st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)-2);
      }
    }
    __syncthreads();
  }
}

// =====================================================================================================================
// Small M (2..64 tokens): GEMM1 and GEMM2 as two persistent mma.sync kernels plus the norm kernel, chained with PDL.
// Items = (chunk, 32-row tile); a chunk holds <= 16 (or, with H32E, <= 32) pairs of one expert. Every CTA routes the
// tokens itself (route()), takes item blockIdx.x first and then claims items from a global queue (balances unequal
// item costs). An item runs one of three bodies: plain (<= 8 pairs: warp w = K quarter, one n8 tile), hot (9..16 pairs:
// both n8 tiles, each dequantized word feeds 2 MMAs) and hot32 (17..32 pairs: warp = token half x K half). The warps
// reduce through smem and the epilogue stores straight from the reduction registers.
// G1: rows are [16 gate, 16 up] of tile `tile`; writes bf16 silu(g) * u to inter[slot][tile * 16 + r].
// G2: bf16 y[slot][tile * 32 + r] as self-validating words for the norm. GEMM2 waits per chunk for GEMM1's tile counters
// (done1[chunk]), so it streams its weights while GEMM1 still runs.
// part / icnt / nsm / nw / ssq are unused, chunkdep is always 1 and rtab always null: the parameter list and the
// runtime tests on them are kept so the generated code stays exactly that of the measured kernels.
// =====================================================================================================================
template <bool G1, bool S6, bool H32E>
__global__ void __launch_bounds__(128, G1 ? 6 : 5)
moe_gemm(const int* __restrict__ ids, int L, int ls, int ne,
         const uint4* __restrict__ wp, const uint32_t* __restrict__ sp, const uint32_t* __restrict__ sp6, const float* __restrict__ gs,
         const __nv_bfloat16* __restrict__ xin, void* __restrict__ out, int* __restrict__ pos_out,
         int ntiles, float* __restrict__ part, int* __restrict__ icnt, int nsm,
         const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq, int* __restrict__ done1, int chunkdep,
         const int* __restrict__ rtab) {
  constexpr int MT = 2;                 // m16 tiles per item (32 rows)
  constexpr int WD = G1 ? 3 : 2;        // plain body: weights / activations prefetched WD / XD K groups ahead
  constexpr int XD = G1 ? 1 : 2;
  constexpr int CLA = 10;               // the next item is claimed CLA K steps before the current one ends
  extern __shared__ int smem_dyn[];
  __shared__ Routing R;
  __shared__ float red[WARPS * MT * 2 * 4 * 32];
  __shared__ __align__(16) uint4 s_pfd[32];   // sink of the first item's L2 prefetch (cp.async), never read
  (void)s_pfd;

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;

  int* sorted_token = smem_dyn;
  if (G1 && rtab) {
    // routing tables published by a previous kernel (unused: rtab is null)
    cudaGridDependencySynchronize();
    constexpr int CB = 8;
    int c0 = 0, c1 = 0, tc = 0;
    if (threadIdx.x < 32) { c0 = __ldcg(rtab + threadIdx.x); c1 = __ldcg(rtab + 32 + threadIdx.x); }
    if (threadIdx.x == 0) tc = __ldcg(rtab + 64);
    int ch[MAXCH / 128];
#pragma unroll
    for (int k = 0; k < MAXCH / 128; ++k) ch[k] = __ldcg(rtab + 65 + k * 128 + threadIdx.x);
    for (int base = 0; base < L; base += 128 * CB) {
      int v[CB];
#pragma unroll
      for (int k = 0; k < CB; ++k) { const int i = base + k * 128 + threadIdx.x; v[k] = i < L ? __ldcg(rtab + 65 + MAXCH + i) : 0; }
#pragma unroll
      for (int k = 0; k < CB; ++k) { const int i = base + k * 128 + threadIdx.x; if (i < L) sorted_token[i] = v[k]; }
    }
    if (threadIdx.x < 32) { R.cnt[threadIdx.x] = c0; R.off[threadIdx.x] = c1; }
    if (threadIdx.x == 0) R.total_chunks = tc;
#pragma unroll
    for (int k = 0; k < MAXCH / 128; ++k) R.chunk_d[k * 128 + threadIdx.x] = ch[k];
    __syncthreads();
  } else {
    bool have = false;
    if (!G1 && chunkdep && L != 8) {
      // GEMM2: the tables GEMM1's CTA 0 published (long before this CTA starts), one round trip of relaxed loads
      const unsigned* pt = reinterpret_cast<const unsigned*>(done1 + PT_OFF);
      const int t = threadIdx.x;
      const unsigned wtot = ld_relaxed_u32(pt + 32);
      const unsigned wco = t < 32 ? ld_relaxed_u32(pt + t) : 0x80000000u;
      const unsigned wch = ld_relaxed_u32(pt + 33 + t);
      const int total = (int)(wtot & 0x7fffffffu);
      const bool ok = (wtot >> 31) && total <= 128 && (wco >> 31) && (t >= total || (wch >> 31));
      have = __syncthreads_and(ok);
      if (have) {
        if (t < 32) { R.cnt[t] = (int)((wco >> 16) & 0x7fffu); R.off[t] = (int)(wco & 0xffffu); }
        if (t == 0) R.total_chunks = total;
        if (t < total) R.chunk_d[t] = (int)(wch & 0x7fffffffu);
        __syncthreads();
      }
    }
    // GEMM1: as soon as the chunk table exists, every warp L2-prefetches its own K quarter of the CTA's first item
    // (item blockIdx.x): 3 K groups of codes (lanes 0-11) and their scales (lanes 12-13), 256 B per lane
    auto post2 = [&]() {
      if constexpr (G1) {
        const int ac0 = blockIdx.x >> 8, tile0 = blockIdx.x & 255;   // 256 tiles per GEMM1 chunk
        const unsigned d0 = (unsigned)R.chunk_d[ac0];   // (a stale descriptor still gives an in-bounds address)
        const int e0 = CD_E(d0);
        const bool hot0 = CD_PC(d0) > 8;
        const size_t gq = (size_t)(e0 * 256 + tile0) * GROUPS + warp * GPW;   // this warp's first K group
        const char* cb = reinterpret_cast<const char*>(wp) + gq * (MT * 512);
        const char* sb = (hot0 || !S6) ? reinterpret_cast<const char*>(sp) + gq * 128 : reinterpret_cast<const char*>(sp6) + gq * 96;
        constexpr int CL = 12, SL = 2;   // code / scale lanes (256 B each)
        if (lane < CL + SL) {
          const char* a = lane < CL ? cb + lane * 256 : sb + (lane - CL) * 256;
          asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(&s_pfd[lane])), "l"(a) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
    if (!have)
      route<H32E ? 32 : 16, G1>(R, R.wcnt, ids, L, ls, ne, sorted_token, blockIdx.x == 0 ? pos_out : nullptr, post2);
    if (G1 && chunkdep && L != 8 && blockIdx.x == 0) {
      // publish for GEMM2 (route() ended with a barrier, so R is complete); no fence: each word validates itself
      unsigned* pt = reinterpret_cast<unsigned*>(done1 + PT_OFF);
      const int t = threadIdx.x;
      if (t < 32) st_relaxed_u32(pt + t, 0x80000000u | ((unsigned)R.cnt[t] << 16) | (unsigned)R.off[t]);
      if (t == 0) st_relaxed_u32(pt + 32, 0x80000000u | (unsigned)R.total_chunks);
      if (t < R.total_chunks && t < 128)
        st_relaxed_u32(pt + 33 + t, 0x80000000u | (unsigned)R.chunk_d[t]);
    }
  }
  // PDL: let the next kernel launch as SMs free up; GEMM2 only waits for GEMM1's output after its own routing setup.
  // (done1 is zero on entry: prepare() zeroes it and the norm's control CTA re-zeroes it.)
  cudaTriggerProgrammaticLaunchCompletion();
  bool dep_pending = !G1;   // GEMM2: weights may be fetched before GEMM1 finishes; its output may not

  const int P = gridDim.x;
  const int NTL = (G1 ? 512 : 256) / MT;   // tiles per chunk
  const int N = R.total_chunks * NTL;
  __shared__ int s_next[2];
  int* qctr = done1 + MAXCH + (G1 ? 0 : 1);
  int dyn_item = blockIdx.x;
  for (int stp = 0; dyn_item < N; ++stp) {
    // Thread 0 claims the next item CLA steps before this one ends but publishes it (smem) only at this item's end:
    // storing it right away made warp 0 wait out the atomic's round trip before its loads, and every item's end
    // barrier then waited for warp 0.
    int claimed = 0;
    const int item = dyn_item;
    const int ac = item / NTL, tile = item - ac * NTL;
    const unsigned cdw = (unsigned)R.chunk_d[ac];
    const int e = CD_E(cdw);
    const int pbase = CD_SLOT(cdw);          // the chunk's first slot
    const int pcount = CD_PC(cdw);
    const float scale = __ldg(gs + ls + e) * 128.f;
    const int gstart = warp * UNITS;         // this warp's first K group

    auto item_done = [&](const int ac_) {
      if (threadIdx.x == 0) s_next[stp & 1] = claimed;   // read by every thread after the barrier
      __syncthreads();
      // this chunk has one more finished tile, after its stores are visible: thread 96 passed the barrier above after
      // every thread's stores of the item, so its release is cumulative over them (PTX causality order through
      // bar.sync). Warp 3 sends it: its fence (MEMBAR.ALL.GPU, ~1000 cycles under load) delays the warp's next item,
      // and warp 3 has the least item-end work.
      if (G1 && chunkdep && threadIdx.x == 96) {
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done1 + ac_) : "memory");
      }
    };

    // Plain item (<= 8 pairs): warp w = K groups 16w..16w+15 of both m16 tiles; one n8 tile of pairs.
    auto body = [&]() {
      constexpr int RS = WD + 1, RX = XD + 1;   // weight / activation register ring stages
      constexpr bool Q6 = S6;
      // the item's output base (element offset of pair 0, column 0 of the tile), made opaque so it is kept instead of
      // re-derived from e / pbase / tile after the K loop
      int obase = pbase * KDIM + tile * (G1 ? MT * 8 : 32);
      asm volatile("" : "+r"(obase));
      // B rows for this lane (pair g); invalid pairs re-read pair 0 and are discarded
      int p = g;
      if (p >= pcount) p = 0;
      const int slot = pbase + p;
      const int row = G1 ? sorted_token[slot] : slot;
      const uint4* xq = reinterpret_cast<const uint4*>(xin + (size_t)row * KDIM + t * 16 + gstart * 64);

      float acc[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[m][c] = 0.f;

      const size_t g0 = (size_t)(e * NTL + tile) * GROUPS + gstart;
      const uint4* wq = wp + g0 * MT * 32 + lane;        // + m * 32 + gi * MT * 32
      const uint32_t* sq = sp + g0 * 32 + lane;          // + gi * 32
      // 6-bit scales: [tile][16 blocks of 4 K groups][3 words][32 lanes]; this warp's blocks start at gstart / 4
      const uint32_t K6 = 0x78007800u | ((uint32_t)ntiles >> 24);   // (opaque: a register)
      const uint32_t* q6 = sp6 + g0 * 24 + lane;          // g0 = 4 x block index: + block * 96 + word * 32
      // s6w holds the scale words of two 4-group blocks (parity b & 1): group 4(b+2)+j's load lands in block b's slot j
      // at step 4b+8+j-(RS-1), which must come after step 4b+3 (the last use of block b): RS-1 <= 4
      static_assert(!Q6 || RS - 1 <= 4, "6-bit scale ring: weight prefetch distance must be <= 4");
      uint4 wbuf[RS][MT];
      uint32_t sbuf[RS];
      uint32_t s6w[2][3];                                // (Q6) the words of blocks b (parity b & 1), loaded with groups 4b+j
      uint4 xbuf[RX][1][2];                              // [stage][n8 tile][half] (keeping the size-1 n8 dimension keeps ptxas's register allocation)
      // One K group gi: prefetch weights gi+RS-1 and activations gi+RX-1 into the stages freed last step, then
      // dequantize + MMA.
      auto step = [&](const int gi) {
        if (gi == UNITS - CLA && threadIdx.x == 0) claimed = P + atomicAdd(qctr, 1);
        const int r = gi % RS, nb = (gi + RS - 1) % RS;
        if (gi + RS - 1 < UNITS) {
#pragma unroll
          for (int m = 0; m < MT; ++m) wbuf[nb][m] = ldg_stream(wq + m * 32 + (gi + RS - 1) * MT * 32);
          if (Q6) {
            const int gp = gi + RS - 1;
            if ((gp & 3) != 3) s6w[(gp >> 2) & 1][gp & 3] = ldg32_stream(q6 + (gp >> 2) * 96 + (gp & 3) * 32);
          } else {
            sbuf[nb] = ldg32_stream(sq + (gi + RS - 1) * 32);
          }
        }
        if (gi + RX - 1 < UNITS) {
          const int xn = (gi + RX - 1) % RX;
          xbuf[xn][0][0] = ldx<G1>(xq + (gi + RX - 1) * 8);
          xbuf[xn][0][1] = ldx<G1>(xq + (gi + RX - 1) * 8 + 1);
        }
        const int xc = gi % RX;
        uint32_t s2[MT];
        if (Q6) {
          // BF16x2 multipliers scale * 2^112: field << 4 | 0x7800 per half (field = E4M3 byte - 64). K6 lives in a
          // register so each mask-and-OR is one LOP3; group 4b+3's field is spread over the other three words
          const int bb = (gi >> 2) & 1;
          if ((gi & 3) != 3) {
            const uint32_t w = s6w[bb][gi & 3];
            s2[0] = (w & 0x03F003F0u) | K6;
            s2[MT - 1] = ((w >> 6) & 0x03F003F0u) | K6;
          } else {
            const uint32_t t6 = s6w[bb][2] * 16u + s6w[bb][0], t7 = s6w[bb][2] * 4u + s6w[bb][1];
            s2[0] = ((t6 << 4) & 0x03F003F0u) | K6;
            s2[MT - 1] = ((t7 << 4) & 0x03F003F0u) | K6;
          }
        } else {
          const uint32_t sw = sbuf[r];
#pragma unroll
          for (int m = 0; m < MT; ++m) s2[m] = __byte_perm(sw, 0u, m ? 0x4342u : 0x4140u) * 16u + 0x76807680u;   // scale * 2^119
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            const uint4 wv = wbuf[r][m];
            const uint32_t q = j == 0 ? wv.x : j == 1 ? wv.y : j == 2 ? wv.z : wv.w;
            const uint32_t r0 = q & 0x81C081C0u;
            const uint32_t r1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
            const uint32_t r2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
            const uint32_t r3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
            const uint32_t a0 = bmul_lo(r0, s2[m]), a1 = bmul_hi(r1, s2[m]), a2 = bmul_lo(r2, s2[m]), a3 = bmul_hi(r3, s2[m]);
            const uint4 xa4 = xbuf[xc][0][j >> 1];
            const uint32_t b0 = (j & 1) ? xa4.z : xa4.x;
            const uint32_t b1 = (j & 1) ? xa4.w : xa4.y;
            mma16816(acc[m], a0, a1, a2, a3, b0, b1);
          }
        }
      };

#pragma unroll
      for (int pre = 0; pre < RS - 1; ++pre) {
#pragma unroll
        for (int m = 0; m < MT; ++m) wbuf[pre][m] = ldg_stream(wq + m * 32 + pre * MT * 32);
        if (Q6) {
          if ((pre & 3) != 3) s6w[(pre >> 2) & 1][pre & 3] = ldg32_stream(q6 + (pre >> 2) * 96 + (pre & 3) * 32);
        } else {
          sbuf[pre] = ldg32_stream(sq + pre * 32);
        }
      }
      if (!G1 && chunkdep) {
        // GEMM2: wait until GEMM1 has finished every tile of this chunk (its whole intermediate rows). An acquire
        // load (orders this CTA's later loads after GEMM1's release) instead of a volatile poll + full fence, which
        // also waited for this warp's weight prefetches already in flight.
        if (threadIdx.x == 0) {
          int dn;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dn) : "l"(done1 + ac) : "memory");
            if (dn >= 2 * NTL) break;
            __nanosleep(100);
          }
        }
        __syncthreads();
        dep_pending = true;
      }
      if (dep_pending) {
        if (!chunkdep) cudaGridDependencySynchronize();
        dep_pending = false;
        // keep every activation load after the wait (no hoisting above it)
        uintptr_t ad = reinterpret_cast<uintptr_t>(xq);
        asm volatile("" : "+l"(ad) :: "memory");
        xq = reinterpret_cast<const uint4*>(ad);
      }
#pragma unroll
      for (int pre = 0; pre < RX - 1; ++pre) { xbuf[pre][0][0] = ldx<G1>(xq + pre * 8); xbuf[pre][0][1] = ldx<G1>(xq + pre * 8 + 1); }
#pragma unroll
      for (int gi = 0; gi < UNITS; ++gi) step(gi);

      // Cross-warp K reduction. GEMM1 stores transposed (lane ^ c) so that thread t then sums gate (m-tile 0) and up
      // (m-tile 1) of the same (pair, column).
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[((warp * MT + m) * 4 + c) * 32 + (G1 ? (lane ^ c) : lane)] = acc[m][c];
      __syncthreads();
      constexpr int NV = MT * 4 * 32;
      float sv[2];
      if constexpr (G1) {
        // thread t sums gate (m = 0) and up (m = 1) of pair t / 16, column t % 16: accumulator element c (rows
        // g + 8 (c >> 1), pair 2 t' + (c & 1)) of lane ln = 4 g + t', stored at lane ln ^ c
        int tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int pr = tid >> 4, rc = tid & 15;
        const int c = ((rc >> 3) << 1) | (pr & 1), ln = (((rc & 7) << 2) | (pr >> 1)) ^ c;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < WARPS; ++w) sum += red[w * NV + (k * 4 + c) * 32 + ln];
          sv[k] = sum;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < WARPS; ++w) sum += red[w * NV + threadIdx.x + k * 128];
          sv[k] = sum;
        }
      }
      if constexpr (G1) {
        int tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int pr = tid >> 4, rc = tid & 15;
        if (pr < pcount) {
          const float sc = Q6 ? scale * 128.f : scale;
          const float gt = sv[0] * sc, up = sv[1] * sc;
          const float h = gt / (1.f + __expf(-gt)) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(pbase + pr) * KDIM + tile * (MT * 8) + rc] = __float2bfloat16(h);
        }
      } else {
        // thread (warp, lane) holds y rows r (sv[0]) and r + 16 (sv[1]) of pair p (r, p from an opaque thread index:
        // computed here, not kept live across the K loop). y words {row, row + 1}: row r + 1 sits in lane + 4 (same
        // pair); even-r lanes store rows r, r+1 and r+16, r+17
        int tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int r = ((tid >> 2) & 7) + ((tid >> 6) << 3), p = (tid & 3) * 2 + ((tid >> 5) & 1);
        const float sc = Q6 ? scale * 128.f : scale;
        const float v0 = sv[0] * sc, v1 = sv[1] * sc;
        const size_t ob = (size_t)(obase + p * KDIM + r);
        const float n0 = __shfl_down_sync(0xffffffffu, v0, 4), n1 = __shfl_down_sync(0xffffffffu, v1, 4);
        if (!((lane >> 2) & 1) && p < pcount) {
          uint32_t* yq = reinterpret_cast<uint32_t*>(out);
          const size_t yb = ob >> 1;
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, n0), b1 = __floats2bfloat162_rn(v1, n1);
          st_relaxed_u32(yq + yb, ycanon(*reinterpret_cast<const uint32_t*>(&b0)));
          st_relaxed_u32(yq + yb + 8, ycanon(*reinterpret_cast<const uint32_t*>(&b1)));
        }
      }
      item_done(ac);
    };

    // Hot item (9..16 pairs): warp = K quarter, both n8 tiles (16 accumulators): each dequantized word feeds 2 MMAs and
    // the activations are read once per item. Hot32 item (17..32 pairs): warp = (token half warp >> 1) x (K half
    // warp & 1), 32 K groups each. Register-lean: a 2-stage weight ring, activations in 4 half-group stages, blocks
    // of 2 K groups with the last block peeled (code size matters for these kernels).
    auto hbody = [&](auto h32c) {
      constexpr bool H32 = decltype(h32c)::value;
      constexpr int HG = H32 ? GROUPS / 2 : GROUPS / WARPS;   // K groups per warp
      constexpr int RSH = 2, RXH = 4;                         // weight stages, activation half-stages
      constexpr int HU = 2;                                   // K groups per block
      constexpr int HL = HU + HG % HU;                        // the peeled last block
      static_assert(HU == HG || (HU % RSH == 0 && (2 * HU) % RXH == 0 && RSH <= HU + 1 && RXH <= 2 * HU + 1),
                    "hot ring sizes must divide the unroll");
      const int gst = H32 ? (warp & 1) * HG : warp * HG;
      const uint4* xq[2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int p = (H32 ? (warp >> 1) * 16 : 0) + nt * 8 + g;
        if (p >= pcount) p = 0;
        const int slot = pbase + p;
        const int row = G1 ? sorted_token[slot] : slot;
        xq[nt] = reinterpret_cast<const uint4*>(xin + (size_t)row * KDIM + t * 16 + gst * 64);
      }
      float acc[2][2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[m][nt][c] = 0.f;
      const size_t g0 = (size_t)(e * NTL + tile) * GROUPS + gst;
      const uint4* wq = wp + g0 * MT * 32 + lane;          // + m * 32 + gi * MT * 32
      const uint32_t* sq = sp + g0 * 32 + lane;            // + gi * 32
      uint4 wbuf[RSH][2];
      uint32_t sbuf[RSH];
      uint4 xbuf[RXH][2];
#pragma unroll
      for (int pre = 0; pre < RSH - 1; ++pre) {
#pragma unroll
        for (int m = 0; m < 2; ++m) wbuf[pre][m] = ldg_stream(wq + m * 32 + pre * MT * 32);
        sbuf[pre] = ldg32_stream(sq + pre * 32);
      }
      if (!G1 && chunkdep) {
        // GEMM2: wait until GEMM1 has finished every tile of this chunk (as the plain body)
        if (threadIdx.x == 0) {
          int dn;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dn) : "l"(done1 + ac) : "memory");
            if (dn >= 2 * NTL) break;
            __nanosleep(100);
          }
        }
        __syncthreads();
        dep_pending = true;
      }
      if (dep_pending) {
        if (!chunkdep) cudaGridDependencySynchronize();
        dep_pending = false;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uintptr_t ad = reinterpret_cast<uintptr_t>(xq[nt]);
          asm volatile("" : "+l"(ad) :: "memory");
          xq[nt] = reinterpret_cast<const uint4*>(ad);
        }
      }
#pragma unroll
      for (int pre = 0; pre < RXH - 1; ++pre)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) xbuf[pre][nt] = ldx<G1>(xq[nt] + (pre >> 1) * 8 + (pre & 1));
      // NB groups from group go; LAST: the final block (prefetch guards resolved at compile time)
      auto blk = [&](auto lastc, const int go) {
        constexpr bool LAST = decltype(lastc)::value;
        constexpr int NB = LAST ? HL : HU;
        const uint4* wqb = wq + go * MT * 32;
        const uint32_t* sqb = sq + go * 32;
        const uint4* xqb[2] = {xq[0] + go * 8, xq[1] + go * 8};
#pragma unroll
        for (int u = 0; u < NB; ++u) {
          const int r = u % RSH;
          if (go + u == HG - CLA && threadIdx.x == 0) claimed = P + atomicAdd(qctr, 1);
          if (!LAST || u + RSH - 1 < NB) {
            const int nb = (u + RSH - 1) % RSH;
#pragma unroll
            for (int m = 0; m < 2; ++m) wbuf[nb][m] = ldg_stream(wqb + m * 32 + (u + RSH - 1) * MT * 32);
            sbuf[nb] = ldg32_stream(sqb + (u + RSH - 1) * 32);
          }
          const uint32_t sw = sbuf[r];
          uint32_t s2[2];
#pragma unroll
          for (int m = 0; m < 2; ++m) s2[m] = __byte_perm(sw, 0u, m ? 0x4342u : 0x4140u) * 16u + 0x76807680u;   // scale * 2^119
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int hl = 2 * u + hh + RXH - 1;             // block-local half-stage index to prefetch
            if (!LAST || hl < 2 * NB) {
#pragma unroll
              for (int nt = 0; nt < 2; ++nt) xbuf[hl % RXH][nt] = ldx<G1>(xqb[nt] + (hl >> 1) * 8 + (hl & 1));
            }
            const int xc = (2 * u + hh) % RXH;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
              const int j = 2 * hh + jj;
#pragma unroll
              for (int m = 0; m < 2; ++m) {
                const uint4 wv = wbuf[r][m];
                const uint32_t q = j == 0 ? wv.x : j == 1 ? wv.y : j == 2 ? wv.z : wv.w;
                const uint32_t r0 = q & 0x81C081C0u;
                const uint32_t r1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
                const uint32_t r2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
                const uint32_t r3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
                const uint32_t a0 = bmul_lo(r0, s2[m]), a1 = bmul_hi(r1, s2[m]), a2 = bmul_lo(r2, s2[m]), a3 = bmul_hi(r3, s2[m]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                  const uint4 xa4 = xbuf[xc][nt];
                  mma16816(acc[m][nt], a0, a1, a2, a3, jj ? xa4.z : xa4.x, jj ? xa4.w : xa4.y);
                }
              }
            }
          }
        }
      };
#pragma unroll 1
      for (int go = 0; go < HG - HL; go += HU) blk(std::false_type{}, go);
      blk(std::true_type{}, HG - HL);
      // cross-warp K reduction: warp layout [m][nt][c][lane] (512 floats); output v = (m, nt, c, lane)
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 4; ++c) red[(((warp * 2 + m) * 2 + nt) * 4 + c) * 32 + lane] = acc[m][nt][c];
      // item values again, from an opaque copy of the item index (cheaper than keeping them live across the loop)
      int it2 = item;
      asm volatile("" : "+r"(it2));
      const int ac2 = it2 / NTL, tile2 = it2 - ac2 * NTL;
      const unsigned cdw2 = (unsigned)R.chunk_d[ac2];
      const int e2 = CD_E(cdw2);
      const int pbase2 = CD_SLOT(cdw2);
      const int pcount2 = CD_PC(cdw2);
      const float scale2 = __ldg(gs + ls + e2) * 128.f;
      __syncthreads();
      // thread (warp, lane) holds v = (m, nt) = (k >> 1, k & 1) of row r + 16 m, pair p + 8 nt; hot32: per token half
      // th, the sum of warps 2 th and 2 th + 1
      if constexpr (H32) {
#pragma unroll
        for (int th = 0; th < 2; ++th) {
          float hv[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int v = threadIdx.x + k * 128;
            hv[k] = (red[(2 * th) * 512 + v] + red[(2 * th + 1) * 512 + v]) * scale2;
          }
          int tid = threadIdx.x;
          asm volatile("" : "+r"(tid));
          const int r = ((tid >> 2) & 7) + ((tid >> 6) << 3), p = th * 16 + (tid & 3) * 2 + ((tid >> 5) & 1);
          if (G1) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              if (p + nt * 8 < pcount2) {
                const float gt = hv[nt], up = hv[nt + 2];
                const float h = gt / (1.f + __expf(-gt)) * up;
                reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(pbase2 + p + nt * 8) * KDIM + tile2 * (MT * 8) + r] = __float2bfloat16(h);
              }
            }
          } else {
            float hn[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) hn[k] = __shfl_down_sync(0xffffffffu, hv[k], 4);
            if (!((lane >> 2) & 1)) {
              uint32_t* yq = reinterpret_cast<uint32_t*>(out);
#pragma unroll
              for (int nt = 0; nt < 2; ++nt) {
                if (p + nt * 8 < pcount2) {
                  const size_t yb = ((size_t)(pbase2 + p + nt * 8) * KDIM + tile2 * 32 + r) >> 1;
                  const __nv_bfloat162 b0 = __floats2bfloat162_rn(hv[nt], hn[nt]), b1 = __floats2bfloat162_rn(hv[nt + 2], hn[nt + 2]);
                  st_relaxed_u32(yq + yb, ycanon(*reinterpret_cast<const uint32_t*>(&b0)));
                  st_relaxed_u32(yq + yb + 8, ycanon(*reinterpret_cast<const uint32_t*>(&b1)));
                }
              }
            }
          }
        }
      } else {
        float hv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int v = threadIdx.x + k * 128;
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < WARPS; ++w) sum += red[w * 512 + v];
          hv[k] = sum * scale2;
        }
        int tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int r = ((tid >> 2) & 7) + ((tid >> 6) << 3), p = (tid & 3) * 2 + ((tid >> 5) & 1);
        if (G1) {
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            if (p + nt * 8 < pcount2) {
              const float gt = hv[nt], up = hv[nt + 2];
              const float h = gt / (1.f + __expf(-gt)) * up;
              reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(pbase2 + p + nt * 8) * KDIM + tile2 * (MT * 8) + r] = __float2bfloat16(h);
            }
          }
        } else {
          float hn[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) hn[k] = __shfl_down_sync(0xffffffffu, hv[k], 4);
          if (!((lane >> 2) & 1)) {
            uint32_t* yq = reinterpret_cast<uint32_t*>(out);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              if (p + nt * 8 < pcount2) {
                const size_t yb = ((size_t)(pbase2 + p + nt * 8) * KDIM + tile2 * 32 + r) >> 1;
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(hv[nt], hn[nt]), b1 = __floats2bfloat162_rn(hv[nt + 2], hn[nt + 2]);
                st_relaxed_u32(yq + yb, ycanon(*reinterpret_cast<const uint32_t*>(&b0)));
                st_relaxed_u32(yq + yb + 8, ycanon(*reinterpret_cast<const uint32_t*>(&b1)));
              }
            }
          }
        }
      }
      item_done(ac2);
    };
    if (H32E && pcount > 16) { if constexpr (H32E) hbody(std::true_type{}); }
    else if (pcount > 8) hbody(std::false_type{});
    else body();
    dyn_item = s_next[stp & 1];   // (the body ended with a barrier)
  }
  if (!G1 && chunkdep) cudaGridDependencySynchronize();   // GEMM1 complete and flushed before GEMM2 completes (pos for the norm)
}

// out[t] = sum over local slots s of w_s * rsqrt(mean((y_s (1 + nw))^2) + eps) * y_s * (1 + nw); zeros if none.
// Grid M + 1. Token CTAs (NTH threads x KDIM / NTH columns) never wait for GEMM2's grid: they spin on their own
// self-validating pos and y words (see YEMPTY), which GEMM2 publishes tile by tile, so all but the last-written tiles are
// read while GEMM2 still runs; each word is set back to YEMPTY once used. The sums of squares come from the BF16 y (block
// reduction). The control CTA (blockIdx M) waits for GEMM2's completion, resets the GEMM counters / routing tables, and
// keeps the norm grid from completing before GEMM2.
#define NORM_NS 128                  // spin backoff (ns)
#define NORM_SPIN_LIMIT (1u << 26)   // ~10+ s: a missing word is a bug, trap instead of hanging
#define WS_G2FOFF 8448               // large M: rtab_ws word of chunk 0's GEMM1 -> GEMM2 tile counter
#define WS_G2FN 128                  // large M: counters (>= WS_MAXCH chunks)
__device__ __forceinline__ bool w4ok(const uint4& a) { return a.x != YEMPTY && a.y != YEMPTY && a.z != YEMPTY && a.w != YEMPTY; }
template <int NTH, bool WSR>   // WSR: large-M call (done1 = rtab_ws, the self-validating WS routing table)
__global__ void __launch_bounds__(NTH, 512 / NTH) moe_norm_sum(uint32_t* __restrict__ yq, int* __restrict__ posq,
                                                              const float* __restrict__ topk_w, const __nv_bfloat16* __restrict__ nw,
                                                              __nv_bfloat16* __restrict__ out, float eps, int* __restrict__ done1) {
  constexpr int CPT = KDIM / NTH;    // columns per thread
  constexpr int NV = CPT / 8;        // uint4 (8 bf16) per route and thread
  constexpr int NWP = NTH / 32;      // warps
  static_assert(NV >= 1 && NV * 8 == CPT, "8 * NV columns per thread");
  const int M = gridDim.x - 1;
  if ((int)blockIdx.x == M) {
    cudaGridDependencySynchronize();   // GEMM2 (and before it GEMM1) complete: their counters can be reset
    if constexpr (WSR) {   // the WS routing table's valid bits (bit 31 of rtab_ws[0, 644)), values kept
      for (int i = threadIdx.x; i < 644; i += blockDim.x) done1[i] &= 0x7fffffff;
      // GEMM1 -> GEMM2 chunk counters: GEMM2 is complete, so every GEMM1 count it waited for was performed and no
      // GEMM2 producer polls them any more; zero for the next call
      for (int i = threadIdx.x; i < WS_G2FN; i += blockDim.x) done1[WS_G2FOFF + i] = 0;
    } else {
      for (int i = threadIdx.x; i < PT_OFF + PT_WORDS; i += blockDim.x) done1[i] = 0;   // chunk counters, work queues, published routing
    }
    return;
  }
  const int tkn = blockIdx.x, c0 = threadIdx.x * CPT;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ __align__(16) float red[4][NWP];
  uint4 nv[NV];
#pragma unroll
  for (int v = 0; v < NV; ++v) nv[v] = __ldg(reinterpret_cast<const uint4*>(nw + c0) + v);
  const float4 tw0 = __ldg(reinterpret_cast<const float4*>(topk_w + tkn * 8));
  const float4 tw1 = __ldg(reinterpret_cast<const float4*>(topk_w + tkn * 8) + 1);
  const float tw[8] = {tw0.x, tw0.y, tw0.z, tw0.w, tw1.x, tw1.y, tw1.z, tw1.w};
  // the token's slots (written by the routing long before; spin only in theory)
  int p[8];
  for (unsigned it = 0;; ++it) {
    const uint4 a = ld_relaxed_v4(posq + tkn * 8), b = ld_relaxed_v4(posq + tkn * 8 + 4);
    p[0] = (int)a.x; p[1] = (int)a.y; p[2] = (int)a.z; p[3] = (int)a.w; p[4] = (int)b.x; p[5] = (int)b.y; p[6] = (int)b.z; p[7] = (int)b.w;
    bool ok = true;
#pragma unroll
    for (int k = 0; k < 8; ++k) ok &= (p[k] != -1);
    if (ok) break;
    __nanosleep(NORM_NS);
    if (it > NORM_SPIN_LIMIT) __trap();
  }
  // local routes, compacted (the same in every thread)
  unsigned lm = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) lm |= (p[k] >= 0 ? 1u : 0u) << k;
  const int nloc = __popc(lm);
  int ls_[8];
  float lw[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { ls_[j] = 0; lw[j] = 0.f; }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int jk = __popc(lm & ((1u << k) - 1));
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (((lm >> k) & 1) && jk == j) { ls_[j] = p[k]; lw[j] = tw[k]; }
  }
  __syncthreads();                                   // every thread has its slots: pos can be reset
  if (threadIdx.x < 8) st_relaxed_u32(reinterpret_cast<unsigned*>(posq + tkn * 8 + threadIdx.x), YEMPTY);
  float w1[CPT];
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    const uint32_t nwd[4] = {nv[v].x, nv[v].y, nv[v].z, nv[v].w};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&nwd[h]);
      w1[8 * v + 2 * h] = 1.f + __low2float(b2); w1[8 * v + 2 * h + 1] = 1.f + __high2float(b2);
    }
  }
  float acc[CPT];
#pragma unroll
  for (int i = 0; i < CPT; ++i) acc[i] = 0.f;
#pragma unroll
  for (int gq = 0; gq < 2; ++gq) {                   // local routes in groups of 4 (the second group is rare)
    if (gq * 4 >= nloc) break;
    uint4 yv[4][NV];
    unsigned pend = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) pend |= (gq * 4 + j < nloc ? 1u : 0u) << j;
    // Hot polling: every iteration computes this thread's sum of squares of the just-loaded words of each
    // still-pending route (speculative: NaN while a word is YEMPTY; kept only once all its words are valid) and the
    // warp butterfly over the committed sums. The loop is warp-uniform, so when the last word arrives the code that
    // remains (this iteration's sums and butterfly) is code the warp ran ~one poll period earlier: in cache. (Run once
    // after the arrival, as before, it executed cold: ~80 ns per instruction-cache line, ~2-3 us per warp.)
    float zc[4] = {0.f, 0.f, 0.f, 0.f};
    float C;
    for (unsigned it = 0;; ++it) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if ((pend >> j) & 1) {
          uint32_t* yp = yq + (size_t)ls_[gq * 4 + j] * (KDIM / 2) + c0 / 2;
          uint4 a[NV];
          bool ok = true;
#pragma unroll
          for (int v = 0; v < NV; ++v) { a[v] = ld_relaxed_v4(yp + 4 * v); ok &= w4ok(a[v]); }
          float z = 0.f;
#pragma unroll
          for (int v = 0; v < NV; ++v) {
            const uint32_t uw[4] = {a[v].x, a[v].y, a[v].z, a[v].w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&uw[h]);
              const float a0 = __low2float(b2) * w1[8 * v + 2 * h], a1 = __high2float(b2) * w1[8 * v + 2 * h + 1];
              z += a0 * a0 + a1 * a1;
            }
          }
          if (ok) {
#pragma unroll
            for (int v = 0; v < NV; ++v) yv[j][v] = a[v];
            zc[j] = z;
            pend &= ~(1u << j);
            const uint4 e4 = make_uint4(YEMPTY, YEMPTY, YEMPTY, YEMPTY);
#pragma unroll
            for (int v = 0; v < NV; ++v) st_relaxed_v4(yp + 4 * v, e4);   // consumed: empty again for the next call
          }
        }
      {
        // 4-route butterfly: 6 shuffles. Lane bit 4 picks routes {0,1} / {2,3}, bit 3 the route within the pair;
        // after the xor-16 and xor-8 exchanges lane l holds route 2 * bit4 + bit3 over 4 lanes, xor 4 / 2 / 1 finish.
        const bool b4 = lane & 16, b3 = lane & 8;
        const float A = (b4 ? zc[2] : zc[0]) + __shfl_xor_sync(0xffffffffu, b4 ? zc[0] : zc[2], 16);
        const float B = (b4 ? zc[3] : zc[1]) + __shfl_xor_sync(0xffffffffu, b4 ? zc[1] : zc[3], 16);
        C = (b3 ? B : A) + __shfl_xor_sync(0xffffffffu, b3 ? A : B, 8);
        C += __shfl_xor_sync(0xffffffffu, C, 4);
        C += __shfl_xor_sync(0xffffffffu, C, 2);
        C += __shfl_xor_sync(0xffffffffu, C, 1);
      }
      if (!__any_sync(0xffffffffu, pend)) break;
      __nanosleep(NORM_NS);
      if (it > NORM_SPIN_LIMIT) __trap();
    }
    if ((lane & 7) == 0) red[lane >> 3][warp] = C;     // lanes 0 / 8 / 16 / 24: routes 0..3
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (gq * 4 + j >= nloc) continue;
      float sum;
      if constexpr (NWP % 4 == 0) {
        float4 q[NWP / 4];
#pragma unroll
        for (int w = 0; w < NWP / 4; ++w) q[w] = reinterpret_cast<const float4*>(red[j])[w];
        float s4[NWP / 4];
#pragma unroll
        for (int w = 0; w < NWP / 4; ++w) s4[w] = (q[w].x + q[w].y) + (q[w].z + q[w].w);
#pragma unroll
        for (int st = NWP / 8; st >= 1; st >>= 1)
#pragma unroll
          for (int w = 0; w < st; ++w) s4[w] += s4[w + st];
        sum = s4[0];
      } else {
        sum = 0.f;
#pragma unroll
        for (int w = 0; w < NWP; ++w) sum += red[j][w];
      }
      const float r = rsqrtf(sum * (1.f / KDIM) + eps) * lw[gq * 4 + j];
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        const uint32_t uw[4] = {yv[j][v].x, yv[j][v].y, yv[j][v].z, yv[j][v].w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&uw[h]);
          acc[8 * v + 2 * h] += r * (__low2float(b2) * w1[8 * v + 2 * h]);
          acc[8 * v + 2 * h + 1] += r * (__high2float(b2) * w1[8 * v + 2 * h + 1]);
        }
      }
    }
    if (gq == 0 && nloc > 4) __syncthreads();        // red is reused by the second group
  }
  uint4 o[NV];
  uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
  for (int i = 0; i < CPT / 2; ++i) {
    __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)tkn * KDIM + c0);
#pragma unroll
  for (int v = 0; v < NV; ++v) op[v] = o[v];
}

// Small M: GEMM1 (6 CTAs / SM), GEMM2 (5 CTAs / SM, PDL secondary of GEMM1) and the norm (PDL secondary of GEMM2).
// H32E: more than 128 routes, so an expert can get 17+ pairs: the hot32-capable instances.
template <bool S6, bool H32E>
static void launch_small(const torch::Tensor& ids, const torch::Tensor& x, const torch::Tensor& topk_w,
                         const torch::Tensor& w13p, const torch::Tensor& s13p, const torch::Tensor& s13q, const torch::Tensor& gs13,
                         const torch::Tensor& w2p, const torch::Tensor& s2p, const torch::Tensor& s2q, const torch::Tensor& gs2,
                         const torch::Tensor& nw, torch::Tensor& inter, torch::Tensor& y, torch::Tensor& pos, torch::Tensor& out,
                         torch::Tensor& ssq, torch::Tensor& done1, int ls, int ne, int nsm) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int L = ids.numel(), grid1 = nsm * 6, grid2 = nsm * 5;
  const size_t dyn = (size_t)L * sizeof(int);   // GEMM1: slot -> token table
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(moe_gemm<true, S6, H32E>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    cudaFuncSetAttribute(moe_gemm<false, S6, H32E>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    attr_done = true;
  }
  TORCH_CHECK(dyn <= 64 * 1024, "too many routes");
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t c1 = {};
  c1.gridDim = dim3(grid1); c1.blockDim = dim3(128); c1.dynamicSmemBytes = dyn; c1.stream = stream;
  c1.attrs = pdl; c1.numAttrs = 0;
  cudaLaunchKernelEx(&c1, moe_gemm<true, S6, H32E>,
      ids.data_ptr<int>(), L, ls, ne, reinterpret_cast<const uint4*>(w13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13q.data_ptr()), gs13.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), inter.data_ptr(), pos.data_ptr<int>(), 256,
      (float*)nullptr, (int*)nullptr, nsm, reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), done1.data_ptr<int>(), 1,
      (const int*)nullptr);
  cudaLaunchConfig_t c2 = {};
  c2.gridDim = dim3(grid2); c2.blockDim = dim3(128); c2.dynamicSmemBytes = dyn; c2.stream = stream;
  c2.attrs = pdl; c2.numAttrs = 1;
  cudaLaunchKernelEx(&c2, moe_gemm<false, S6, H32E>,
      ids.data_ptr<int>(), L, ls, ne, reinterpret_cast<const uint4*>(w2p.data_ptr()), reinterpret_cast<const uint32_t*>(s2p.data_ptr()), reinterpret_cast<const uint32_t*>(s2q.data_ptr()), gs2.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), y.data_ptr(), (int*)nullptr, 128,
      (float*)nullptr, (int*)nullptr, nsm, reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), done1.data_ptr<int>(), 1,
      (const int*)nullptr);
  cudaLaunchConfig_t c3 = {};
  c3.gridDim = dim3(x.size(0) + 1); c3.blockDim = dim3(256); c3.dynamicSmemBytes = 0; c3.stream = stream;
  c3.attrs = pdl; c3.numAttrs = 1;
  cudaLaunchKernelEx(&c3, moe_norm_sum<256, false>,
      reinterpret_cast<uint32_t*>(y.data_ptr()), pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f,
      done1.data_ptr<int>());
}

void moe_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                 torch::Tensor w13p, torch::Tensor s13p, torch::Tensor s13q, torch::Tensor gs13,
                 torch::Tensor w2p, torch::Tensor s2p, torch::Tensor s2q, torch::Tensor gs2, int64_t s6,
                 torch::Tensor nw, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                 torch::Tensor ssq, torch::Tensor done1, int64_t ls, int64_t ne, int64_t nsm) {
  TORCH_CHECK(!s6 || (s13q.numel() > 0 && s2q.numel() > 0), "6-bit scales missing");
  TORCH_CHECK(ne <= NE_MAX, "too many local experts");
  TORCH_CHECK(ids.numel() <= WARPS * 4 * 32, "too many routes");
#define LS(S, H) launch_small<S, H>(ids, x, topk_w, w13p, s13p, s13q, gs13, w2p, s2p, s2q, gs2, nw, inter, y, pos, out, ssq, done1, ls, ne, nsm)
  if (ids.numel() > 128) { if (s6) LS(true, true); else LS(false, true); }
  else { if (s6) LS(true, false); else LS(false, false); }
#undef LS
}
"""

# Large-M path.
CUDA_WS = r"""
// =====================================================================================================================
// Large M (65..512 tokens, "WS"): routing kernel -> gather kernel -> warp-specialized stream-K grouped GEMM1 -> GEMM2
// -> norm, all chained with PDL. GEMM CTAs (one per SM, 384 threads): warpgroup 0 holds the producer threads,
// warpgroups 1 and 2 are the consumers. A unit = WS_KGU 64-wide K groups of a 256-row tile of one chunk (<= WS_NMAX
// pairs of one expert): its weights (one producer thread) and activation rows (npad x 128 B per K group, pre-permuted
// to the weights' K order and pre-swizzled to the 128B wgmma layout by the gather; the other producer thread) fill one
// stage of a smem ring through cp.async.bulk completing on the stage's mbarrier; the consumers release it when its
// wgmmas are done. Each consumer warp dequantizes its two m16 tiles (gate + up of the same 16 columns in GEMM1) into
// wgmma register-A fragments and issues m64nNk16 against the smem activations. Units are split over the CTAs by
// measured cost (stream-K); a tile split between CTAs passes FP32 partials to the CTA that holds its first K group.
// =====================================================================================================================
#define WS_S 6        // ring stages; a stage holds one unit's weights and activations
#define WS_KGU 2      // 64-wide K groups per unit (pipeline step)
#define WS_UPT (64 / WS_KGU)   // units per tile
#define WS_A 8192     // codes of one K group of a tile
#define WS_NMAX 64    // pairs per chunk
#define WS_SC 1024    // 8-bit scales of one K group of a tile
#define WS_BMAX (WS_NMAX * 128)
#define WS_AST (WS_KGU * (WS_A + WS_SC))   // weights of a unit: codes WS_KGU x 8 KB, then scales WS_KGU x 1 KB
// 6-bit block scales: a unit = codes 16 KB + lo plane (256 x 32 bits) + hi plane (256 x 16 bits) = 17.5 KB
#define WS_AST6 (WS_KGU * WS_A + 1024 + 512)
#define WS6N 32       // chunks of padded width <= WS6N stream the 6-bit units (wsc), wider ones the 8-bit units (wc)
#define WS_REGP 40    // producer / consumer warpgroup registers (setmaxnreg)
#define WS_REGC 232
static_assert(128 * WS_REGP + 256 * WS_REGC <= 168 * 384, "setmaxnreg budget: the CTA holds 168 x 384 registers (launch_bounds(384, 1))");
#define WS_BST (WS_KGU * WS_BMAX)          // activations of a unit: WS_KGU tiles of WS_NMAX rows x 128 B
#define WS_MAXCH 128
#define WS_P2 (4 + 4 * WS_MAXCH)       // GEMM2 cost prefix of chunk c at rtab[WS_P2 + c]
#define WS_RT_ST (4 + 5 * WS_MAXCH)
// Stream-K cost model (measured per-CTA fits; GEMM1 in ~8 ns units, GEMM2 in ~16 ns units): a tile costs a start
// (epilogue, slower first unit: WS_T0 / WS_T02) plus WS_UPT units of a per-width cost (ws_cost / ws_cost2).
#define WS_T0 146
#define WS_T02 57
#define WS_SLOT (256 * WS_NMAX)
#define WS_THREADS 384
static_assert(WS_THREADS / 32 == 12, "one range start per warp (WS_NB)");

__device__ __forceinline__ uint32_t ws_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t ws_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;               // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;     // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;               // 128B swizzle
  return d;
}
__device__ __forceinline__ void ws_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void ws_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void ws_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ void mbar_wait_a(uint32_t a, int parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(a), "r"(parity) : "memory");
}
// producer waits: suspend (up to the hint, in ns) instead of spinning, so the waiting thread's warp leaves the
// scheduler's issue slots to the consumer warps sharing it
__device__ __forceinline__ void mbar_wait_sleep(uint32_t a, int parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(a), "r"(parity), "n"(20000) : "memory");
}
__device__ __forceinline__ void mbar_arrive_a(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_a(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s_a(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u16 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(ws_u32(b)), "r"(count) : "memory");
}
// weights stream through L2 evict-first; the activations (re-read by every tile of a chunk) evict-last
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, 256;" ::: "memory"); }   // the 256 consumer threads
// barrier 1 over the 256 consumer threads with an AND reduction (the consumers' __syncthreads_and)
__device__ __forceinline__ bool cbar_and(bool p) {
  uint32_t r;
  asm volatile("{\n.reg .pred P1, P2;\nsetp.ne.u32 P1, %1, 0;\nbar.red.and.pred P2, 1, 256, P1;\nselp.u32 %0, 1, 0, P2;\n}"
               : "=r"(r) : "r"((uint32_t)p) : "memory");
  return r != 0;
}

// 16 B cp.async (L2 only, default cache policy: an L2::cache_hint operand once faulted in a producer loop)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
// arrive on a stage barrier once all of this thread's earlier cp.async landed (noinc: the barrier's count includes it)
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_only(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint32_t a, uint32_t cnt) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(cnt) : "memory");
}


// wgmma m64nNk16, A from registers, B (activations) from smem; one specialization per chunk width
template <int N> __device__ __forceinline__ void wgmma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
template <> __device__ __forceinline__ void wgmma_bf16<8>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <> __device__ __forceinline__ void wgmma_bf16<16>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <> __device__ __forceinline__ void wgmma_bf16<32>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <> __device__ __forceinline__ void wgmma_bf16<48>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <> __device__ __forceinline__ void wgmma_bf16<64>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

__device__ __forceinline__ int ws_npad(int pc) {
  return pc <= 8 ? 8 : pc <= 16 ? 16 : pc <= 32 ? 32 : pc <= 48 ? 48 : 64;
}
__device__ __forceinline__ int ws_cost(int np) {
  return np <= 8 ? 60 : np <= 16 ? 67 : np <= 32 ? 82 : np <= 48 ? 94 : 110;
}
__device__ __forceinline__ int ws_cost2(int np) {
  return np <= 8 ? 27 : np <= 16 ? 30 : np <= 32 ? 36 : np <= 48 ? 42 : 48;
}
// width classes, widest first: class k's padded width, and the class of a padded width
#define WS_NCLS 5
__device__ __forceinline__ int ws_clsw(int k) {
  return k == 0 ? 64 : k == 1 ? 48 : k == 2 ? 32 : k == 3 ? 16 : 8;
}
__device__ __forceinline__ int ws_cls(int np) {
  return np >= 64 ? 0 : np >= 48 ? 1 : np >= 32 ? 2 : np >= 16 ? 3 : 4;
}

// Large-M routing (one 1024-thread CTA, launched first). Like route(), but each expert's slot range starts at a multiple
// of 8 (the swizzle period of the activation rows), and chunks hold <= WS_NMAX pairs (full chunks of 64, then one
// partial). Counts (barrier 1); warp e scans expert e's per-warp counts over its lanes (lane = warp index; wc padded
// to 33 columns: conflict-free), keeping the exclusive prefixes in place and the expert's total in s_ct (barrier 2);
// every warp then scans the padded totals itself (lane e: expert e's first slot) and writes its pos words at once
// (pos[route] = slot or -2); warp 0 then writes the chunk table, widest chunks first.
// rtab (self-validating: bit 31 set on every word, cleared by the norm): [0] chunks | [1] GEMM1 total cost |
// [2] slots used | [3] GEMM2 total cost, [4 + 4c] chunk c = {e | npad << 8 | GEMM1 unit cost << 16 | GEMM2 unit cost
// << 24, first slot, pairs, GEMM1 cost prefix}, [WS_P2 + c] GEMM2 cost prefix.
template <int NW>
__global__ void __launch_bounds__(NW * 32) moe_route_ws(const int* __restrict__ ids, int L, int ls, int ne, int lcap,
                                                         int* __restrict__ rtab, int* __restrict__ pos_out) {
  static_assert(NW == 32 && NE_MAX == 32, "warp e scans expert e over the 32 warps");
  cudaTriggerProgrammaticLaunchCompletion();
  __shared__ int wc[NW][NE_MAX + 1];
  __shared__ int s_ct[NE_MAX];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  constexpr int RB = 4;
  const int nb = (L + 31) >> 5;
  const int b0 = warp * nb / NW, nbw = (warp + 1) * nb / NW - b0;
  const int nbmax = (nb + NW - 1) / NW;
  int key[RB];
#pragma unroll
  for (int k = 0; k < RB; ++k) key[k] = k < nbmax ? __ldg(ids + min((b0 + k) * 32 + lane, L - 1)) : 0;
#pragma unroll
  for (int k = 0; k < RB; ++k) { const int i = (b0 + k) * 32 + lane; key[k] = (k < nbw && i < L) ? key[k] - ls : -1; }
  int cnt = 0;
  // per batch, kept for pass 2: this lane's expert's count in the batch (lane = expert) and this lane's rank among the
  // batch's lanes with its key, so pass 2 needs no ballots: slot = shfl(base, key & 31) + rank, base += count
  int rkc[RB], rkr[RB];
#pragma unroll
  for (int k = 0; k < RB; ++k) { rkc[k] = 0; rkr[k] = 0; }
#pragma unroll
  for (int k = 0; k < RB; ++k) {
    if (k >= nbmax) break;
    const bool valid = (unsigned)key[k] < (unsigned)ne;
    uint32_t bm[5];
#pragma unroll
    for (int b = 0; b < 5; ++b) bm[b] = __ballot_sync(0xffffffffu, (key[k] >> b) & 1);
    const uint32_t vm = __ballot_sync(0xffffffffu, valid);
    rkc[k] = __popc(key_mask(lane, bm, vm));
    rkr[k] = __popc(key_mask(key[k] & 31, bm, vm) & lanemask_lt());
    cnt += rkc[k];
  }
  wc[warp][lane] = lane < ne ? cnt : 0;
  __syncthreads();
  {   // column scan: expert `warp` over the warps (lane = warp index)
    const int c = wc[lane][warp];
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
    wc[lane][warp] = inc - c;
    if (lane == 31) s_ct[warp] = inc;
  }
  __syncthreads();
  const int ct = s_ct[lane];
  const int psz = (ct + 7) & ~7;
  int inc = psz;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
  const int offp = inc - psz;
  {
    int base = offp + wc[warp][lane];   // lane e: next slot of expert e for this warp
#pragma unroll
    for (int k = 0; k < RB; ++k) {
      if (k >= nbmax) break;
      const int i = (b0 + k) * 32 + lane;
      const bool valid = (unsigned)key[k] < (unsigned)ne;
      const int slot = __shfl_sync(0xffffffffu, base, key[k] & 31) + rkr[k];
      base += rkc[k];
      if (valid) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)slot);
      else if (k < nbw && i < L) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)-2);
    }
  }
  if (warp == 0) {   // chunk table, widest first; per-class counts packed 10 bits per class into one 64-bit scan
    const int nfull = ct / WS_NMAX, rem = ct - nfull * WS_NMAX;
    const int npr = rem > 0 ? ws_npad(rem) : 0, kr = rem > 0 ? ws_cls(npr) : 0;
    const unsigned long long cntp = (unsigned long long)nfull + (rem > 0 ? 1ull << (10 * kr) : 0ull);
    unsigned long long incp = cntp;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned long long t = __shfl_up_sync(0xffffffffu, incp, o); if (lane >= o) incp += t; }
    const unsigned long long totp = __shfl_sync(0xffffffffu, incp, 31), excp = incp - cntp;
    int o0 = 0, c1 = 0, c2 = 0;
    int offr = 0, cp1r = 0, cp2r = 0;
    int cf1 = 0, cf2 = 0;
#pragma unroll
    for (int k = 0; k < WS_NCLS; ++k) {
      const int tk = (int)((totp >> (10 * k)) & 0x3ff), npk = ws_clsw(k);
      const int k1 = 32 * (WS_UPT * ws_cost(npk) + WS_T0), k2 = 16 * (WS_UPT * ws_cost2(npk) + WS_T02);
      if (k == 0) { cf1 = k1; cf2 = k2; }
      if (k == kr) {
        const int e_ = (int)((excp >> (10 * k)) & 0x3ff) + (k == 0 ? nfull : 0);
        offr = o0 + e_; cp1r = c1 + e_ * k1; cp2r = c2 + e_ * k2;
      }
      o0 += tk; c1 += tk * k1; c2 += tk * k2;
    }
    const int e0 = (int)(excp & 0x3ff);
    const int w0 = ws_cost(WS_NMAX), w20 = ws_cost2(WS_NMAX);
    for (int c = 0; c < nfull; ++c) rtab[WS_P2 + e0 + c] = ((e0 + c) * cf2) | 0x80000000;
    if (rem > 0) rtab[WS_P2 + offr] = cp2r | 0x80000000;
    for (int c = 0; c < nfull; ++c)
      reinterpret_cast<int4*>(rtab + 4)[e0 + c] = make_int4((lane | (WS_NMAX << 8) | (w0 << 16) | (w20 << 24)) | 0x80000000, (offp + c * WS_NMAX) | 0x80000000, WS_NMAX | 0x80000000, ((e0 + c) * cf1) | 0x80000000);
    if (rem > 0)
      reinterpret_cast<int4*>(rtab + 4)[offr] = make_int4((lane | (npr << 8) | (ws_cost(npr) << 16) | (ws_cost2(npr) << 24)) | 0x80000000, (offp + nfull * WS_NMAX) | 0x80000000, rem | 0x80000000, cp1r | 0x80000000);
    if (lane == 31) { rtab[0] = o0 | 0x80000000; rtab[1] = c1 | 0x80000000; rtab[2] = inc | 0x80000000; rtab[3] = c2 | 0x80000000; }
  }
}

// Gather: x -> xs[G][slot][64], each slot's token row permuted within every 64-wide K group to the weights' K order
// (chunk c of group G holds words G * 32 + c + 8u, u = 0..3) with its 16-byte chunks swizzled by slot & 7. Thread task
// j = (token j / 512, K group (j / 8) % 64, chunk j % 8); a warp's 32 tasks share one token. The x words are loaded
// at once, while the routing kernel still runs; then the token's 8 pos words are polled until the routing kernel has
// written them (-1 = not yet), and the chunk is stored once per local route of the token.
#define WS_GATHER_CTAS 264
#define WS_GXT 4      // tasks per thread at most: M <= 512 -> 512 x 512 / (264 x 256) = 3.88
__global__ void __launch_bounds__(256) moe_gather_ws(const int* __restrict__ pos, const uint32_t* __restrict__ x,
                                                     uint4* __restrict__ xs, int lcap, int M) {
  cudaTriggerProgrammaticLaunchCompletion();   // GEMM1 waits for this grid's completion before it reads anything
  const int nthr = gridDim.x * 256, gt = blockIdx.x * 256 + threadIdx.x, ntask = M * 512;
  const int lane = threadIdx.x & 31;
  uint4 v[WS_GXT];
#pragma unroll
  for (int k = 0; k < WS_GXT; ++k) {
    const int j = gt + k * nthr;
    if (j < ntask) {
      const uint32_t* src = x + (size_t)(j >> 9) * 2048 + ((j >> 3) & 63) * 32 + (j & 7);
      v[k].x = __ldg(src); v[k].y = __ldg(src + 8); v[k].z = __ldg(src + 16); v[k].w = __ldg(src + 24);
    }
  }
  int pv[WS_GXT];
#pragma unroll
  for (int k = 0; k < WS_GXT; ++k) {
    const int j = gt + k * nthr;
    pv[k] = j < ntask ? (int)ld_relaxed_u32(reinterpret_cast<const unsigned*>(pos) + (j >> 9) * 8 + (lane & 7)) : -2;
  }
  unsigned spin_ = 0;
  for (;;) {   // the routing kernel writes every route's word (slot or -2); -1 = not yet (the norm resets them)
    bool ok = true;
#pragma unroll
    for (int k = 0; k < WS_GXT; ++k) ok &= pv[k] != -1;
    if (__all_sync(0xffffffffu, ok)) break;
    __nanosleep(100);
    if (++spin_ > NORM_SPIN_LIMIT) __trap();   // a missing pos word is a bug: trap instead of hanging
#pragma unroll
    for (int k = 0; k < WS_GXT; ++k) {
      const int j = gt + k * nthr;
      if (pv[k] == -1) pv[k] = (int)ld_relaxed_u32(reinterpret_cast<const unsigned*>(pos) + (j >> 9) * 8 + (lane & 7));
    }
  }
#pragma unroll
  for (int k = 0; k < WS_GXT; ++k) {
    const int j = gt + k * nthr;
    if (j < ntask) {   // warp-uniform
      unsigned m = __ballot_sync(0xffffffffu, pv[k] >= 0) & 0xffu;
      uint4* dst = xs + (size_t)((j >> 3) & 63) * lcap * 8;
      const int c = j & 7;
      while (m) {
        const int r = __ffs(m) - 1;
        m &= m - 1;
        const int sl = __shfl_sync(0xffffffffu, pv[k], r);
        dst[(size_t)sl * 8 + (c ^ (sl & 7))] = v[k];
      }
    }
  }
}

#define WS_H0 400     // stream-K handicap of CTA 0 (GEMM1 / GEMM2): CTA 0 gets (wtot + h) / P - h of the work
#define WS_H02 40
// Cost-line position of CTA c's range start (c <= P): c W / P; GEMM2 (16 tiles per chunk) with an integer ramp,
// k = 0.03 (KQ / 2^16), so early-entering low-index CTAs get slightly more work (CTA 0 1.03x the mean, the last 0.97x).
__device__ __forceinline__ unsigned ws_ramp_t(int c, int P, int w, int ntiles) {
  if (ntiles == 16) {
    constexpr unsigned KQ = (unsigned)(30 * 65536 / 1000);
    const unsigned T = (unsigned)((unsigned long long)c * (unsigned)w / (unsigned)P);
    const unsigned A = (unsigned)w / (unsigned)P;
    // start(c + 1) - start(c) >= A - (k A + 1) - 1 > 0 needs A >= 3: below 8 no ramp (monotone starts)
    if (A < 8u) return T;
    const unsigned m = (unsigned)(c * (P - c)) * KQ / (unsigned)P;   // <= 4356 x 19660 < 2^27
    return T + (unsigned)(((unsigned long long)A * m) >> 16);
  }
  return (unsigned)((unsigned long long)c * (unsigned)w / (unsigned)P);
}
// First unit of CTA c's range: units are split by cost, contiguous in (chunk, tile, K group) order. A tile costs
// WS_T0 (its start: epilogue, first unit) + WS_UPT units of cost w; ch[].w = cost prefix of the chunk for this GEMM.
__device__ __forceinline__ int ws_ustart(int c, int P, const int4* ch, int nch, int wtot, int ntiles) {
  const unsigned U = ntiles * WS_UPT;
  if (c >= P) return nch * U;
  // CTA 0 handicap h: the cost line is extended by h and the first h of it is nobody's work
  const unsigned hh = ntiles == 32 ? WS_H0 : WS_H02;
  unsigned T = ws_ramp_t(c, P, wtot + hh, ntiles);
  T = T > hh ? T - hh : 0u;
  int lo = 0, hi = nch - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if ((unsigned)ch[mid].w <= T) lo = mid; else hi = mid - 1; }
  const unsigned w = (ch[lo].x >> 16) & 0xff;
  const unsigned t0 = ntiles == 32 ? WS_T0 : WS_T02;   // (GEMM1 has 32 tiles per chunk, GEMM2 16)
  const unsigned tc = WS_UPT * w + t0;
  const unsigned off = T - (unsigned)ch[lo].w;
  const unsigned tile = off / tc, rem = off - tile * tc;
  const unsigned uin = rem <= t0 ? 0u : min((unsigned)WS_UPT, (rem - t0 + w - 1) / w);
  return lo * U + tile * WS_UPT + uin;
}

// ws_ustart computed by one warp (same result in every lane): the chunk holding the boundary is the last one whose cost
// prefix is <= T (prefixes strictly increase, chunk 0's is 0), counted with ballots over the chunk list.
__device__ __forceinline__ int ws_ustart_warp(int c, int P, const int4* ch, int nch, int wtot, int ntiles) {
  const unsigned U = ntiles * WS_UPT;
  if (c >= P) return nch * U;
  if (nch == 0) return 0;
  // CTA 0 handicap h: the cost line is extended by h and the first h of it is nobody's work
  const unsigned hh = ntiles == 32 ? WS_H0 : WS_H02;
  unsigned T = ws_ramp_t(c, P, wtot + hh, ntiles);
  T = T > hh ? T - hh : 0u;
  const int lane = threadIdx.x & 31;
  int cnt = 0;
  for (int j0 = 0; j0 < nch; j0 += 32) {
    const int j = j0 + lane;
    cnt += __popc(__ballot_sync(0xffffffffu, j < nch && (unsigned)ch[j].w <= T));
  }
  const int lo = cnt - 1;
  const unsigned w = (ch[lo].x >> 16) & 0xff;
  const unsigned t0 = ntiles == 32 ? WS_T0 : WS_T02;
  const unsigned tc = WS_UPT * w + t0;
  const unsigned off = T - (unsigned)ch[lo].w;
  const unsigned tile = off / tc, rem = off - tile * tc;
  const unsigned uin = rem <= t0 ? 0u : min((unsigned)WS_UPT, (rem - t0 + w - 1) / w);
  return lo * U + tile * WS_UPT + uin;
}
// GEMM2's activation producer: wait until GEMM1 has completed all 32 tiles of a chunk (each GEMM1 CTA adds its
// completed tiles after a fence.acq_rel.gpu), then order the acquired generic-proxy stores before this thread's TMA reads
__device__ __forceinline__ void ws_g2_wait(const int* cnt) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
  while (v < 32) {
    __nanosleep(64);
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// Range starts of this CTA and the next WS_NB - 1 CTAs (warp w: CTA blockIdx.x + w), computed once at setup: the
// head-piece epilogue finds its partners here instead of re-running ws_ustart at the CTA's end.
#define WS_NB 12
template <int NB = WS_NB>
__device__ __forceinline__ int ws_bnd(const int* bnd, int c, int P, const int4* ch, int nch, int wtot, int ntiles) {
  const int d = c - (int)blockIdx.x;
  return d < NB ? bnd[d] : ws_ustart(c, P, ch, nch, wtot, ntiles);
}

struct WsPipe { int s, ph; };

// One segment (K groups [kb, ke) of one tile) for this consumer warp; then hand off or finish the tile.
template <int N, bool G1, bool S6>
__device__ __forceinline__ void ws_segment(uint32_t k6, uint32_t abase, uint32_t fullb, uint32_t emptyb, uint32_t pdbar, uint64_t dbase, WsPipe& pp,
                                           int kb, int ke, int item, int ntiles, int4 chn, const int4* ch, int nch, int wtot,
                                           const float* __restrict__ gs, int ls, int lcap, __nv_bfloat16* __restrict__ out,
                                           const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq,
                                           float* __restrict__ wsp, int* __restrict__ flags, const int* bnd,
                                           bool tp, uint32_t partb
                                           ) {
  const int tid = threadIdx.x - 128, warp = tid >> 5, lane = tid & 31;   // consumer thread / warp (warpgroups 1, 2)
  constexpr int NBK = G1 ? 8 : 12;   // range starts kept in bnd (GEMM1: 8 consumer warps, GEMM2: all 12 warps)
  const int v = warp >> 2, w = warp & 3;
  float acc[2][N / 2];
#pragma unroll
  for (int b = 0; b < 2; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  // A in two halves (k16 steps 0-1 and 2-3 of both m16 tiles), each its own wgmma group: a half is dequantized while
  // the other half's wgmmas run (wait_group 1), so the weights of one unit only need 32 registers.
  uint32_t H0[2][8], H1[2][8];
  // epilogue inputs, loaded now so their (DRAM-loaded) latency hides behind the K loop
  const int e = chn.x & 0xff, s0 = chn.y, pc = chn.z;
  const int tile = item % ntiles;
  const int g = lane >> 2, t = lane & 3;
  const float sc = __ldg(gs + ls + e) * (S6 ? 16384.f : 128.f);   // 6-bit multipliers are scale * 2^112, 8-bit scale * 2^119
  int h0[2];
  if (!G1) {
#pragma unroll
    for (int b = 0; b < 2; ++b) h0[b] = tile * 256 + (v * 8 + b * 4 + w) * 16 + 2 * g;
  }
  const int P = gridDim.x;
  const bool head = (kb == 0 && ke < WS_UPT);   // the tile continues in the next CTA(s)
  const uint32_t oc0 = ((v * 8 + w) * 32 + lane) * 16, oc1 = ((v * 8 + 4 + w) * 32 + lane) * 16;
  const uint32_t osc = WS_KGU * WS_A + ((v * 4 + w) * 32 + lane) * 4;
  const uint32_t osh = WS_KGU * WS_A + 1024 + ((v * 4 + w) * 32 + lane) * 2;   // (S6) the lane's hi-plane halfword
  int sprev = -1, k = kb;
  auto unit = [&]() {
    const int cs_ = pp.s, par = pp.ph;
    if (++pp.s == WS_S) { pp.s = 0; pp.ph ^= 1; }
    mbar_wait_a(fullb + cs_ * 8, par);
    const uint32_t sa = abase + cs_ * WS_AST;
    const uint64_t dstage = dbase + (uint64_t)(cs_ * (WS_BST >> 4));
    // all of the unit's codes and scales up front: the later K groups' loads hide behind the first group's work
    uint4 cc0[WS_KGU], cc1[WS_KGU];
    uint32_t ccs[WS_KGU];
#pragma unroll
    for (int q = 0; q < WS_KGU; ++q) {
      cc0[q] = lds128(sa + q * WS_A + oc0); cc1[q] = lds128(sa + q * WS_A + oc1);
      if (S6) ccs[q] = q == 0 ? lds32(sa + osc) : lds16(sa + osh);   // lo / hi plane
      else ccs[q] = lds32(sa + q * WS_SC + osc);
    }
#pragma unroll
    for (int q = 0; q < WS_KGU; ++q) {
      const uint4 c0 = cc0[q], c1 = cc1[q];
      const uint32_t cs = ccs[q];
      uint32_t s20, s21;
      if (S6) {
        // 6-bit fields -> BF16x2 multipliers field << 4 | 0x7800 per half (fields at bits 4-9 | 20-25, K6 = 0x78007800)
        constexpr uint32_t M6 = 0x03F003F0u;
        const uint32_t lo = ccs[0], hi = ccs[1];
        if (q == 0) {
          s20 = (lo & M6) | k6;
          s21 = ((lo >> 6) & M6) | k6;
        } else {
          s20 = (((hi & 0xFCFCu) * 0x404u) & M6) | k6;
          s21 = (((lo << 4) + hi * 0x01000001u) & M6) | k6;
        }
      } else {
        s20 = __byte_perm(cs, 0u, 0x4140u) * 16u + 0x76807680u; s21 = __byte_perm(cs, 0u, 0x4342u) * 16u + 0x76807680u;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t (&A)[2][8] = h ? H1 : H0;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + jj;
          const uint32_t q0 = j == 0 ? c0.x : j == 1 ? c0.y : j == 2 ? c0.z : c0.w;
          const uint32_t q1 = j == 0 ? c1.x : j == 1 ? c1.y : j == 2 ? c1.z : c1.w;
          // the statement order steers ptxas's schedule of the unit loop (chosen by measurement, per GEMM)
          if constexpr (G1) {
            A[0][4 * jj + 3] = bmul_hi(((q0 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s20);
            A[1][4 * jj + 3] = bmul_hi(((q1 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s21);
            A[0][4 * jj + 0] = bmul_lo(q0 & 0x81C081C0u, s20);
            A[1][4 * jj + 0] = bmul_lo(q1 & 0x81C081C0u, s21);
            A[0][4 * jj + 1] = bmul_hi(__funnelshift_l(q0, q0, 10) & 0x81C081C0u, s20);
            A[1][4 * jj + 1] = bmul_hi(__funnelshift_l(q1, q1, 10) & 0x81C081C0u, s21);
            A[0][4 * jj + 2] = bmul_lo(__funnelshift_l(q0, q0, 13) & 0x81C081C0u, s20);
            A[1][4 * jj + 2] = bmul_lo(__funnelshift_l(q1, q1, 13) & 0x81C081C0u, s21);
          } else {
            A[0][4 * jj + 3] = bmul_hi(((q0 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s20);
            A[0][4 * jj + 2] = bmul_lo(__funnelshift_l(q0, q0, 13) & 0x81C081C0u, s20);
            A[0][4 * jj + 1] = bmul_hi(__funnelshift_l(q0, q0, 10) & 0x81C081C0u, s20);
            A[0][4 * jj + 0] = bmul_lo(q0 & 0x81C081C0u, s20);
            A[1][4 * jj + 3] = bmul_hi(((q1 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s21);
            A[1][4 * jj + 2] = bmul_lo(__funnelshift_l(q1, q1, 13) & 0x81C081C0u, s21);
            A[1][4 * jj + 1] = bmul_hi(__funnelshift_l(q1, q1, 10) & 0x81C081C0u, s21);
            A[1][4 * jj + 0] = bmul_lo(q1 & 0x81C081C0u, s21);
          }
        }
        ws_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const uint64_t d = dstage + (uint64_t)(q * (WS_BMAX >> 4) + 2 * (2 * h + jj));
          wgmma_bf16<N>(acc[0], A[0][4 * jj], A[0][4 * jj + 1], A[0][4 * jj + 2], A[0][4 * jj + 3], d);
          wgmma_bf16<N>(acc[1], A[1][4 * jj], A[1][4 * jj + 1], A[1][4 * jj + 2], A[1][4 * jj + 3], d);
        }
        ws_commit();
        ws_wait<1>();   // the previous half's group is done (first half: the previous unit's last half)
        // every lane releases its own reads of the previous stage (barrier count 8 warps x 32 lanes), predicated: a
        // branch around it would split the wgmma pipeline (ptxas then adds warpgroup arrives / waits)
        if (q == 0 && h == 0)
          asm volatile("{\n .reg .pred p;\n setp.ge.s32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
                       :: "r"(emptyb + sprev * 8), "r"(sprev) : "memory");
      }
    }
    sprev = cs_;
    ++k;
  };
  while (k < ke) unit();
  ws_wait<0>();
  mbar_arrive_a(emptyb + sprev * 8);   // every lane

  const int ctid = tid;
  if (kb > 0) {   // a later piece of a tile that started in an earlier CTA: hand the partial sums to that CTA
    float* dst = wsp + (size_t)blockIdx.x * WS_SLOT;
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int i = 0; i < N / 2; ++i) dst[(b * (N / 2) + i) * 256 + ctid] = acc[b][i];
    // each warp signals the partial-done barrier (release, CTA scope); a producer-warpgroup thread waits on it and
    // publishes the flag at GPU scope (fence + store), so the consumers never wait for the stores to drain
    __syncwarp();
    if (lane == 0) mbar_arrive_a(pdbar);
    return;
  }
  if (tp) {   // CTA c+1 alone holds the rest: its partial came by TMA into the retired weight stages pp.s, pp.s + 1, ..
    mbar_wait_a(partb, 0);
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int i = 0; i < N / 2; ++i) {
        const int r = b * (N / 2) + i;
        int st = pp.s + r / 16;
        if (st >= WS_S) st -= WS_S;
        acc[b][i] += __uint_as_float(lds32(abase + st * WS_AST + (r % 16) * 1024 + ctid * 4));
      }
  } else if (head) {   // the tile continues in the next CTA(s): add their partial sums
    const int iend = (item + 1) * WS_UPT;
    for (int c2 = blockIdx.x + 1; c2 < P; ++c2) {
      const int u2 = ws_bnd<NBK>(bnd, c2, P, ch, nch, wtot, ntiles);
      if (u2 >= iend) break;
      if (ws_bnd<NBK>(bnd, c2 + 1, P, ch, nch, wtot, ntiles) == u2) continue;   // empty range
      if (ctid == 0) {
        int f;
        do {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + c2) : "memory");
          if (!f) __nanosleep(64);
        } while (!f);
        flags[c2] = 0;
      }
      cbar();
      const float* src = wsp + (size_t)c2 * WS_SLOT;
#pragma unroll
      for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int i = 0; i < N / 2; ++i) acc[b][i] += __ldcg(src + (b * (N / 2) + i) * 256 + ctid);
    }
  }
  if (G1) {
    const int G2 = 2 * tile + v;
    // straight-line: every pair's math unconditional, only the stores predicated; step i stores at the cc base
    // + 8 i rows (slot & 7 = (s0 + 2 t + cc + 8 i) & 7 does not depend on i)
    __nv_bfloat162* ep[2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int sl0 = s0 + 2 * t + cc;
      ep[cc] = reinterpret_cast<__nv_bfloat162*>(out + ((size_t)G2 * lcap + sl0) * 64 + ((g ^ (sl0 & 7)) << 3) + 2 * w);
    }
#pragma unroll
    for (int i = 0; i < N / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const float g0 = acc[0][4 * i + cc] * sc, g1 = acc[0][4 * i + 2 + cc] * sc;
        const float u0 = acc[1][4 * i + cc] * sc, u1 = acc[1][4 * i + 2 + cc] * sc;
        const float h0 = g0 / (1.f + __expf(-g0)) * u0, h1 = g1 / (1.f + __expf(-g1)) * u1;
        const __nv_bfloat162 hv = __floats2bfloat162_rn(h0, h1);
        if (8 * i + 2 * t + cc < pc) ep[cc][i * 256] = hv;   // 8 rows x 64 BF16 = 256 pairs per step
      }
  } else {
    // as GEMM1: base pointers per (b, cc), straight-line conversions, predicated stores (8 rows x KDIM / 2 words
    // per step i)
    unsigned* eq[2][2];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) eq[b][cc] = reinterpret_cast<unsigned*>(out) + (((size_t)(s0 + 2 * t + cc) * KDIM + h0[b]) >> 1);
#pragma unroll
    for (int i = 0; i < N / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const float y0 = acc[b][4 * i + cc] * sc, y1 = acc[b][4 * i + 2 + cc] * sc;
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
          const uint32_t yw = ycanon(*reinterpret_cast<const uint32_t*>(&b2));   // self-validating word (the norm spins on it)
          if (8 * i + 2 * t + cc < pc) st_relaxed_u32(eq[b][cc] + (size_t)i * (4 * KDIM), yw);
        }
      }
  }
}

template <bool G1, bool S6>
__global__ void __launch_bounds__(WS_THREADS, 1)
moe_ws(const int* __restrict__ rtab, const unsigned char* __restrict__ wc, const unsigned char* __restrict__ wsc,
       const float* __restrict__ gs, const __nv_bfloat16* __restrict__ bsrc, int lcap, int ntiles,
       __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq,
       float* __restrict__ wsp, int* __restrict__ flags, int ls, uint32_t k6
       ) {
  constexpr int NTILES = G1 ? 32 : 16;   // 256-row tiles: 8192 (gate/up) or 4096 (down) rows
  // GEMM1: the first weight unit of a CTA goes through the LSU (LK = 1); the LK tests below are kept as written
  // (folding them by hand changes the generated code)
  constexpr int LK = G1 ? 1 : 0;
  ntiles = NTILES;
  extern __shared__ unsigned char ws_raw[];
  // [activation ring: WS_S x WS_BST, 1024-aligned for the 128B swizzle][weight ring: WS_S x WS_AST]
  unsigned char* sm = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(ws_raw) + 1023) & ~(uintptr_t)1023);
  __shared__ __align__(8) uint64_t bar_full[WS_S], bar_empty[WS_S], bar_pd, bar_part;
  __shared__ int4 ch[WS_MAXCH];
  __shared__ int s_bnd[WS_NB];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if constexpr (G1) {
    // GEMM1: producer-first setup. All GEMM1 CTAs start together right after the L2 flush; if every warp first loaded
    // the table and computed the range starts, every CTA reached the producer code (~90 KB into the kernel) at the
    // same time and waited on its first (DRAM) instruction fetch. Here the producer warps branch into their code at
    // once (each role waits for bar_rng inside its own code region, so its first lines are fetched meanwhile); the 8
    // consumer warps load the table, compute the range starts of CTAs blockIdx.x .. + 7 (one per warp) and publish the
    // producers' first-segment data in s_pi / s_pia before one arrive on bar_rng.
    // The first unit of the weights goes through the LSU (cp.async by warps 2-3, 64 lanes), the rest through TMA.
    __shared__ __align__(8) uint64_t bar_rng;
    __shared__ int s_pi[6];   // ub, ue, tmap ? tmapn : -1, wkb, wke, wub
    __shared__ unsigned long long s_pia;   // the first segment's weight source
    if (tid == 0) {
#pragma unroll
      for (int i = 0; i < WS_S; ++i) {
        mbar_init(&bar_full[i], 1 + 64); mbar_init(&bar_empty[i], 8 * 32);
      }
      mbar_init(&bar_pd, 8);
      mbar_init(&bar_part, 1);
      mbar_init(&bar_rng, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();   // the barriers are initialized before any role waits on them
    cudaTriggerProgrammaticLaunchCompletion();
    uint32_t bbase = ws_u32(sm), fullb = ws_u32(bar_full), emptyb = ws_u32(bar_empty), pdbar = ws_u32(&bar_pd);
    asm volatile("" : "+r"(bbase), "+r"(fullb), "+r"(emptyb), "+r"(pdbar));
    const uint32_t abase = bbase + WS_S * WS_BST;
    const uint32_t rngb = ws_u32(&bar_rng);
    if (warp < 4) {   // producer warpgroup
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WS_REGP) : "memory");
      if (warp == 0) {
        if (lane == 0) {   // weight producer
          const uint64_t pw = pol_first();
          int s = 0, ph = 0;
          mbar_wait_sleep(rngb, 0);
          const int ub = s_pi[0], ue = s_pi[1], tmi = s_pi[2];
          const unsigned char* wa = reinterpret_cast<const unsigned char*>(s_pia);
          int kb = s_pi[3], ke = s_pi[4];
          uint32_t UB = (uint32_t)s_pi[5];
          int u = ub;
          const int kl = LK > 0 ? max(0, min(LK, ke - kb)) : 0;
          int nf = kl - WS_S;   // TMA unit index - WS_S: units WS_S .. WS_S + kl - 1 refill a stage the LSU wrote
          if (LK > 0) {   // the TMA continues at unit kl
            wa += kl * UB; kb += kl; u += kl;
            s = kl; if (s == WS_S) { s = 0; ph = 1; }
          }
          for (; u < ue;) {   // per segment (one tile's run of units): addresses advance by a constant per unit
            for (int k = kb; k < ke; ++k) {
              mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
              if (LK > 0) {   // full barrier count 1 + 64: expect the bytes, copy, then the 64 LSU lanes' arrivals
                if ((unsigned)nf < (unsigned)kl) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // LSU (generic) writes -> TMA (async) writes
                ++nf;
                mbar_expect_tx_only(fullb + s * 8, UB);
                bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
                mbar_arrive_cnt(fullb + s * 8, 64);
              } else {
                mbar_expect_tx_a(fullb + s * 8, UB);
                bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
              }
              wa += UB;
              if (++s == WS_S) { s = 0; ph ^= 1; }
            }
            u += ke - kb;
            if (u < ue) {   // next segment: its K range, unit format and source
              const int item = u / WS_UPT, ac = item / ntiles, tile = item - ac * ntiles;
              kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
              const bool six = S6 && ((ch[ac].x >> 8) & 0xff) <= WS6N;
              UB = six ? WS_AST6 : WS_AST;
              wa = (six ? wsc : wc) + ((size_t)((ch[ac].x & 0xff) * ntiles + tile) * WS_UPT + kb) * UB;
            }
          }
          if (tmi >= 0) {   // CTA c+1's partial (its first piece, published early) into the next ring stages
            const int tmapn = tmi;
            const int c1 = blockIdx.x + 1;
            int f;
            do {
              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + c1) : "memory");
              if (!f) __nanosleep(64);
            } while (!f);
            flags[c1] = 0;   // consumed: empty for the next call
            asm volatile("fence.proxy.async.global;" ::: "memory");
            const uint32_t partb = ws_u32(&bar_part);
            mbar_expect_tx_a(partb, (uint32_t)tmapn * 1024u);
            const float* psrc = wsp + (size_t)c1 * WS_SLOT;
            for (int r = 0; r < tmapn; r += 16) {
              mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
              if (LK > 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the stage may hold LSU writes
              bulk_g2s_a(abase + s * WS_AST, psrc + r * 256, (uint32_t)min(16, tmapn - r) * 1024u, partb, pw);
              if (++s == WS_S) { s = 0; ph ^= 1; }
            }
          }
        }
      } else if (warp == 1) {
        if (lane == 0) {   // activation producer
          const uint64_t pb = pol_last();
          const size_t qstep = (size_t)lcap * 64;   // one K group further
          mbar_wait_sleep(rngb, 0);
          const int ub = s_pi[0], ue = s_pi[1];
          int u = ub, kb = 0, ke = 0;
          uint32_t nb = 0;
          const __nv_bfloat16* bb = bsrc;
          auto seg = [&]() {   // segment starting at unit u (u < ue): its K-group range and source
            const int item = u / WS_UPT;
            kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
            const int4 c = ch[item / ntiles];
            nb = (uint32_t)(((c.x >> 8) & 0xff) * 128);
            bb = bsrc + ((size_t)(kb * WS_KGU) * lcap + c.y) * 64;
          };
          if (u < ue) seg();
          cudaGridDependencySynchronize();   // the gathered activations
          int s = 0, ph = 0;
          while (u < ue) {
            for (int k = kb; k < ke; ++k) {
              mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
              mbar_expect_tx_a(fullb + s * 8, WS_KGU * nb);
#pragma unroll
              for (int q = 0; q < WS_KGU; ++q) bulk_g2s_a(bbase + s * WS_BST + q * WS_BMAX, bb + q * qstep, nb, fullb + s * 8, pb);
              bb += WS_KGU * qstep;
              if (++s == WS_S) { s = 0; ph ^= 1; }
            }
            u += ke - kb;
            if (u < ue) seg();
          }
        }
      } else {   // warps 2-3: the first weight unit through the LSU, then warp 2 lane 0 publishes a later piece's partial
        mbar_wait_sleep(rngb, 0);
        const int ub = s_pi[0], ue = s_pi[1];
        if (LK > 0 && warp < 4) {
          const int wkb = s_pi[3], wke = s_pi[4];
          const uint32_t wub = (uint32_t)s_pi[5];
          const int kl = max(0, min(LK, wke - wkb));
          const int lt = tid - 64;   // LSU lane index
          const unsigned char* src = reinterpret_cast<const unsigned char*>(s_pia) + lt * 16;
          uint32_t dst = abase + lt * 16;
          const uint32_t lim = wub - lt * 16;   // this lane copies the unit's bytes at offsets lt x 16 + o, o < lim
          for (int j = 0; j < kl; ++j) {
            for (uint32_t o = 0; o < lim; o += 1024) cp_async16(dst + o, src + o);
            cp_async_arrive_noinc(fullb + j * 8);
            src += wub; dst += WS_AST;
          }
        }
        if (warp == 2 && lane == 0 && ub < ue && ub % WS_UPT != 0) {
          // this CTA's first segment is a later piece of a tile: publish its partial once every consumer warp stored it
          mbar_wait_sleep(pdbar, 0);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(flags + blockIdx.x), "r"(1) : "memory");
        }
      }
      return;
    }

    // consumers (warpgroups 1 and 2): the table, the range starts, the producers' data, then the unit loop
    int ctid = tid - 128;
    asm volatile("" : "+r"(ctid));   // (opaque: not shared with ws_segment's own consumer index)
    int nch, wtot;
    {   // self-validating table: one round trip; spin while a needed word is not yet written
      const int* rt1 = rtab;
      int lim = 128;
      for (;;) {
        const unsigned h0 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1)), h1 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1) + 1);
        const int n_ = (int)(h0 & 0x7fffffffu);
        bool ok = (h0 >> 31) && (h1 >> 31);
        if (ctid < lim) {
          const uint4 c = ld_relaxed_v4(reinterpret_cast<const uint4*>(rt1 + 4) + ctid);
          if (ctid < n_) ok = ok && (c.x >> 31) && (c.y >> 31) && (c.z >> 31) && (c.w >> 31);
          ch[ctid] = make_int4((int)(c.x & 0x7fffffffu), (int)(c.y & 0x7fffffffu), (int)(c.z & 0x7fffffffu), (int)(c.w & 0x7fffffffu));
        }
        if (cbar_and(ok)) {
          if (n_ <= lim) { nch = n_; wtot = (int)(h1 & 0x7fffffffu); break; }
          lim = WS_MAXCH;
          continue;
        }
        __nanosleep(128);
      }
    }
    const int P = gridDim.x;
    {   // range starts of CTAs blockIdx.x .. blockIdx.x + 7, one per consumer warp
      const int b = ws_ustart_warp(blockIdx.x + warp - 4, P, ch, nch, wtot, ntiles);
      if (lane == 0) s_bnd[warp - 4] = b;
    }
    cbar();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WS_REGC) : "memory");
    const int ub = s_bnd[0], ue = s_bnd[1];
    bool tmap = false;
    int tmapn = 0;
    if (ub < ue && (ue % WS_UPT) != 0) {
      const int tstart = (ue / WS_UPT) * WS_UPT;
      if (ub <= tstart && ws_bnd<8>(s_bnd, blockIdx.x + 2, gridDim.x, ch, nch, wtot, ntiles) >= tstart + WS_UPT) {
        tmap = true;
        tmapn = (ch[(tstart / WS_UPT) / ntiles].x >> 8) & 0xff;
      }
    }
    if (tid == 128) {   // the producers' data: range, TMA partial, first segment
      const int wu0 = min(ub, ue - 1);
      const int wit0 = max(wu0, 0) / WS_UPT;
      const int wkb = max(wu0, 0) - wit0 * WS_UPT, wke = min(WS_UPT, wkb + (ue - ub));
      const int wac0 = wit0 / ntiles, wtile0 = wit0 - wac0 * ntiles;
      const int4 cw0 = ch[min(wac0, WS_MAXCH - 1)];
      const bool wsix0 = S6 && ((cw0.x >> 8) & 0xff) <= WS6N;
      const uint32_t wub = wsix0 ? WS_AST6 : WS_AST;
      s_pia = reinterpret_cast<unsigned long long>((wsix0 ? wsc : wc) + ((size_t)((cw0.x & 0xff) * ntiles + wtile0) * WS_UPT + wkb) * wub);
      s_pi[0] = ub; s_pi[1] = ue; s_pi[2] = tmap ? tmapn : -1; s_pi[3] = wkb; s_pi[4] = wke; s_pi[5] = (int)wub;
      mbar_arrive_a(rngb);
    }
    uint64_t dbase = ws_desc(bbase);
    asm volatile("" : "+l"(dbase));
    WsPipe pp{0, 0};
    const uint32_t partb_c = ws_u32(&bar_part);
    int u = ub;
    while (u < ue) {
      const int item = u / WS_UPT, kb = u - item * WS_UPT;
      const int ke = min(WS_UPT, kb + (ue - u));
      const int ac = item / ntiles;
      const int4 chn = ch[ac];
      const bool tp_ = tmap && u + (ke - kb) >= ue;   // the last segment, and its partner's partial comes through TMA
#define WSEG(NN) ws_segment<NN, G1, S6 && (NN <= WS6N)>(k6, abase, fullb, emptyb, pdbar, dbase, pp, kb, ke, item, ntiles, chn, ch, nch, wtot, gs, ls, lcap, out, nw, ssq, wsp, flags, s_bnd, tp_, partb_c)
      {   // the order of this if-chain sets ptxas's layout of the five ws_segment instances
        const int np_ = (chn.x >> 8) & 0xff;
      if (np_ == 32) WSEG(32); else if (np_ == 64) WSEG(64); else if (np_ == 48) WSEG(48); else if (np_ == 16) WSEG(16); else WSEG(8);
      }
#undef WSEG
      u += ke - kb;
    }
    // publish this CTA's completed tiles (first K group in [ub, ue)) per chunk: consumer barrier (every epilogue
    // store done, CTA scope), then one thread's gpu-scope release fence and relaxed counter adds
    cbar();
    if (tid == 128 && ub < ue) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
#define WS_G2RED "red.relaxed.gpu.global.add.s32 [%0], %1;"
      int* cnt = const_cast<int*>(rtab) + WS_G2FOFF;
      int cprev = -1, n = 0;
      for (int u2 = ub; u2 < ue;) {
        const int it = u2 / WS_UPT, kb2 = u2 - it * WS_UPT;
        if (kb2 == 0) {
          const int c_ = it / ntiles;
          if (c_ != cprev) {
            if (n) asm volatile(WS_G2RED :: "l"(cnt + cprev), "r"(n) : "memory");
            cprev = c_; n = 0;
          }
          ++n;
        }
        u2 = min(ue, (it + 1) * WS_UPT);
      }
      if (n) asm volatile(WS_G2RED :: "l"(cnt + cprev), "r"(n) : "memory");
#undef WS_G2RED
    }
    return;
  } else {
  // GEMM2. The routing table was complete before this kernel was launched: read it now, and let only the activation
  // producer wait for GEMM1's output, per chunk.
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < WS_S; ++i) {   // full: 2 producers; empty: 8 consumer warps x 32 lanes
      mbar_init(&bar_full[i], LK > 0 ? 1 + 64 : 2); mbar_init(&bar_empty[i], 8 * 32);
    }
    mbar_init(&bar_pd, 8);   // stream-K partial stored by every consumer warp
    mbar_init(&bar_part, 1);   // the partner's partial in retired weight stages (producer arrival + TMA bytes)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cudaTriggerProgrammaticLaunchCompletion();
  // self-validating table (bit 31 of every word): one round trip; spin while a needed word is not yet written
  int nch, wtot;
  const int* rt1 = rtab;
  int lim = 128;
  for (;;) {
    const unsigned h0 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1)), h1 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1) + 3);
    const int n_ = (int)(h0 & 0x7fffffffu);
    bool ok = (h0 >> 31) && (h1 >> 31);
    if (tid < lim) {
      uint4 c = ld_relaxed_v4(reinterpret_cast<const uint4*>(rt1 + 4) + tid);
      unsigned p2 = 0x80000000u;
      p2 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rtab) + WS_P2 + tid);
      if (tid < n_) ok = ok && (c.x >> 31) && (c.y >> 31) && (c.z >> 31) && (c.w >> 31) && (p2 >> 31);
      int4 cc = make_int4((int)(c.x & 0x7fffffffu), (int)(c.y & 0x7fffffffu), (int)(c.z & 0x7fffffffu), (int)(c.w & 0x7fffffffu));
      {   // GEMM2 costs: unit cost into bits 16-23, its own prefix
        cc.x = (cc.x & 0xffff) | (((cc.x >> 24) & 0xff) << 16);
        cc.w = (int)(p2 & 0x7fffffffu);
      }
      ch[tid] = cc;
    }
    if (__syncthreads_and(ok)) {
      if (n_ <= lim) { nch = n_; wtot = (int)(h1 & 0x7fffffffu); break; }
      lim = WS_MAXCH;   // more chunks than the first round loaded (rare): load them all
      continue;
    }
    __nanosleep(128);
  }
  const int P = gridDim.x;
  {   // range starts of CTAs blockIdx.x .. blockIdx.x + 11, one per warp
    const int b = ws_ustart_warp(blockIdx.x + warp, P, ch, nch, wtot, ntiles);
    if (lane == 0) s_bnd[warp] = b;
  }
  __syncthreads();
  const int ub = s_bnd[0], ue = s_bnd[1];
  // the CTA's last segment is a head piece whose rest lies in CTA c+1 alone (c+2's range starts at or after the tile
  // end): its partial comes through TMA; tmapn = the chunk's padded width = rows of the partial
  bool tmap = false;
  int tmapn = 0;
  if (ub < ue && (ue % WS_UPT) != 0) {
    const int tstart = (ue / WS_UPT) * WS_UPT;
    if (ub <= tstart && ws_bnd(s_bnd, blockIdx.x + 2, gridDim.x, ch, nch, wtot, ntiles) >= tstart + WS_UPT) {
      tmap = true;
      tmapn = (ch[(tstart / WS_UPT) / ntiles].x >> 8) & 0xff;
    }
  }
  // computed once and made opaque, so the compiler keeps them in registers instead of re-deriving them every unit
  uint32_t bbase = ws_u32(sm), fullb = ws_u32(bar_full), emptyb = ws_u32(bar_empty), pdbar = ws_u32(&bar_pd);
  asm volatile("" : "+r"(bbase), "+r"(fullb), "+r"(emptyb), "+r"(pdbar));
  const uint32_t abase = bbase + WS_S * WS_BST;
  uint64_t dbase = ws_desc(bbase);
  asm volatile("" : "+l"(dbase));

  if (warp < 4) {   // producer warpgroup: warp 0 streams the weights, warp 1 the activations (one thread each)
    // the weight producer's first segment (units, unit format, source address) computed before setmaxnreg.dec,
    // warp-uniform in the whole producer warpgroup (no divergence before the .aligned instruction) and made opaque so
    // it stays here; 6-bit units for narrow chunks (width <= WS6N), else 8-bit
    const int wu0 = min(ub, ue - 1);   // (any in-range value when the range is empty: unused then)
    const int wit0 = max(wu0, 0) / WS_UPT;
    int wkb = max(wu0, 0) - wit0 * WS_UPT, wke = min(WS_UPT, wkb + (ue - ub));
    const int wac0 = wit0 / ntiles, wtile0 = wit0 - wac0 * ntiles;
    const int4 cw0 = ch[min(wac0, WS_MAXCH - 1)];
    const bool wsix0 = S6 && ((cw0.x >> 8) & 0xff) <= WS6N;
    uint32_t wub = wsix0 ? WS_AST6 : WS_AST;
    uintptr_t wai = reinterpret_cast<uintptr_t>((wsix0 ? wsc : wc) + ((size_t)((cw0.x & 0xff) * ntiles + wtile0) * WS_UPT + wkb) * wub);
    asm volatile("" : "+l"(wai), "+r"(wkb), "+r"(wke), "+r"(wub));
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WS_REGP) : "memory");
    const int kl = LK > 0 ? max(0, min(LK, wke - wkb)) : 0;
    if (LK > 0 && warp >= 2 && warp < 4) {
      const int lt = tid - 64;   // LSU lane index
      const unsigned char* src = reinterpret_cast<const unsigned char*>(wai) + lt * 16;
      uint32_t dst = abase + lt * 16;
      const uint32_t lim = wub - lt * 16;   // this lane copies the unit's bytes at offsets lt x 16 + o, o < lim
      for (int j = 0; j < kl; ++j) {
        for (uint32_t o = 0; o < lim; o += 1024) cp_async16(dst + o, src + o);
        cp_async_arrive_noinc(fullb + j * 8);
        src += wub; dst += WS_AST;
      }
    }
    if (warp == 0 && lane == 0) {
      const uint64_t pw = pol_first();
      int s = 0, ph = 0;
      const unsigned char* wa = reinterpret_cast<const unsigned char*>(wai);
      int kb = wkb, ke = wke;
      uint32_t UB = wub;   // bytes of a unit in memory and of its copy
      int u = ub;
      int nf = kl - WS_S;
      if (LK > 0) {
        wa += kl * UB; kb += kl; u += kl;
        s = kl; if (s == WS_S) { s = 0; ph = 1; }
      }
      for (; u < ue;) {   // per segment (one tile's run of units): addresses advance by a constant per unit
        for (int k = kb; k < ke; ++k) {
          mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
          if (LK > 0) {
            if ((unsigned)nf < (unsigned)kl) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            ++nf;
            mbar_expect_tx_only(fullb + s * 8, UB);
            bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
            mbar_arrive_cnt(fullb + s * 8, 64);
          } else {
            mbar_expect_tx_a(fullb + s * 8, UB);
            bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
          }
          wa += UB;
          if (++s == WS_S) { s = 0; ph ^= 1; }
        }
        u += ke - kb;
        if (u < ue) {   // next segment: its K range, unit format and source
          const int item = u / WS_UPT, ac = item / ntiles, tile = item - ac * ntiles;
          kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
          const bool six = S6 && ((ch[ac].x >> 8) & 0xff) <= WS6N;
          UB = six ? WS_AST6 : WS_AST;
          wa = (six ? wsc : wc) + ((size_t)((ch[ac].x & 0xff) * ntiles + tile) * WS_UPT + kb) * UB;
        }
      }
      if (tmap) {   // CTA c+1's partial (its first piece, published early) into the next ring stages, as retired
        const int c1 = blockIdx.x + 1;
        int f;
        do {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + c1) : "memory");
          if (!f) __nanosleep(64);
        } while (!f);
        flags[c1] = 0;   // consumed: empty for the next call
        asm volatile("fence.proxy.async.global;" ::: "memory");   // the acquired generic stores -> the TMA's reads
        const uint32_t partb = ws_u32(&bar_part);
        mbar_expect_tx_a(partb, (uint32_t)tmapn * 1024u);
        const float* psrc = wsp + (size_t)c1 * WS_SLOT;
        for (int r = 0; r < tmapn; r += 16) {   // 16 rows of 256 floats (16 KB) per stage
          mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
          if (LK > 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          bulk_g2s_a(abase + s * WS_AST, psrc + r * 256, (uint32_t)min(16, tmapn - r) * 1024u, partb, pw);
          if (++s == WS_S) { s = 0; ph ^= 1; }
        }
      }
    } else if (warp == 1 && lane == 0) {
      // the cache policy and the first segment's source address (chunk table in smem, kernel parameters) are computed
      // BEFORE the dependency wait (made opaque so they stay there): once GEMM1's chunk is complete, only the
      // empty-barrier wait and the copies remain before the first stage's activations go out
      const uint64_t pb = pol_last();
      const size_t qstep = (size_t)lcap * 64;   // one K group further
      int u = ub, kb = 0, ke = 0;
      uint32_t nb = 0;
      const __nv_bfloat16* bb = bsrc;
      auto seg = [&]() {   // segment starting at unit u (u < ue): its K-group range and source
        const int item = u / WS_UPT;
        kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
        const int4 c = ch[item / ntiles];
        nb = (uint32_t)(((c.x >> 8) & 0xff) * 128);
        bb = bsrc + ((size_t)(kb * WS_KGU) * lcap + c.y) * 64;
      };
      if (u < ue) seg();
      uintptr_t bbi = reinterpret_cast<uintptr_t>(bb);
      uint64_t qs = qstep;
      asm volatile("" : "+l"(bbi), "+r"(nb), "+r"(kb), "+r"(ke), "+l"(qs));
      bb = reinterpret_cast<const __nv_bfloat16*>(bbi);
      int s = 0, ph = 0;
      int g2c = -1;   // the chunk whose 32 GEMM1 tiles this thread has seen completed
      while (u < ue) {
        {
          const int c_ = (u / WS_UPT) / ntiles;
          if (c_ != g2c) {
            ws_g2_wait(rtab + WS_G2FOFF + c_);
            g2c = c_;
          }
        }
        for (int k = kb; k < ke; ++k) {
          mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
          mbar_expect_tx_a(fullb + s * 8, WS_KGU * nb);
#pragma unroll
          for (int q = 0; q < WS_KGU; ++q) bulk_g2s_a(bbase + s * WS_BST + q * WS_BMAX, bb + q * qs, nb, fullb + s * 8, pb);
          bb += WS_KGU * qs;
          if (++s == WS_S) { s = 0; ph ^= 1; }
        }
        u += ke - kb;
        if (u < ue) seg();
      }
    } else if (warp == 2 && lane == 0 && ub < ue && ub % WS_UPT != 0) {
      // this CTA's first segment is a later piece of a tile: publish its partial once every consumer warp stored it
      mbar_wait_sleep(pdbar, 0);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(flags + blockIdx.x), "r"(1) : "memory");
    }
    return;
  }

  // consumers (warpgroups 1 and 2). k6 = 0x78007800 comes from a kernel argument: a register (not an immediate), so
  // each 6-bit scale decode (x & M) | K is one LOP3
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WS_REGC) : "memory");
  WsPipe pp{0, 0};
  const uint32_t partb_c = ws_u32(&bar_part);
  int u = ub;
  while (u < ue) {
    const int item = u / WS_UPT, kb = u - item * WS_UPT;
    const int ke = min(WS_UPT, kb + (ue - u));
    const int ac = item / ntiles;
    const int4 chn = ch[ac];
    const bool tp_ = tmap && u + (ke - kb) >= ue;   // the last segment, and its partner's partial comes through TMA
#define WSEG(NN) ws_segment<NN, G1, S6 && (NN <= WS6N)>(k6, abase, fullb, emptyb, pdbar, dbase, pp, kb, ke, item, ntiles, chn, ch, nch, wtot, gs, ls, lcap, out, nw, ssq, wsp, flags, s_bnd, tp_, partb_c)
    {   // the order of this if-chain sets ptxas's layout of the five ws_segment instances
      const int np_ = (chn.x >> 8) & 0xff;
      if (np_ == 32) WSEG(32); else if (np_ == 64) WSEG(64); else if (np_ == 48) WSEG(48); else if (np_ == 16) WSEG(16); else WSEG(8);
    }
#undef WSEG
    u += ke - kb;
  }
  }
}

void moe_forward_ws(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                    torch::Tensor w13c, torch::Tensor w13s, torch::Tensor gs13, torch::Tensor w2c, torch::Tensor w2s, torch::Tensor gs2,
                    torch::Tensor nw, torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                    torch::Tensor ssq, torch::Tensor rtab, torch::Tensor wsp1, torch::Tensor wsp2,
                    torch::Tensor flags1, torch::Tensor flags2, int64_t ls, int64_t ne, int64_t lcap, int64_t nsm, int64_t ws6) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int L = ids.numel(), M = x.size(0);
  const size_t dyn = 1024 + (size_t)WS_S * (WS_BST + WS_AST);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_ws<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    attr = true;
  }
  TORCH_CHECK(ne <= NE_MAX && L <= 32 * 4 * 32 && lcap * 4 <= 64 * 1024 && WS_RT_ST + lcap <= rtab.numel(), "ws routing");
  TORCH_CHECK((size_t)nsm * WS_SLOT <= (size_t)wsp1.numel() && nsm <= flags1.numel(), "ws scratch");
  static_assert(WS_G2FN >= WS_MAXCH, "GEMM1 -> GEMM2 counters");
  TORCH_CHECK(WS_G2FOFF + WS_G2FN <= rtab.numel() && WS_RT_ST + lcap <= WS_G2FOFF, "counters beyond the WS table");
  // 8-bit units (18 KB) in w13c / w2c always; with ws6 also the 6-bit units (17.5 KB) in w13s / w2s
  TORCH_CHECK(w13c.numel() == (int64_t)ne * 32 * WS_UPT * WS_AST && w2c.numel() == (int64_t)ne * 16 * WS_UPT * WS_AST, "ws unit layout");
  TORCH_CHECK(!ws6 || (w13s.numel() == (int64_t)ne * 32 * WS_UPT * WS_AST6 && w2s.numel() == (int64_t)ne * 16 * WS_UPT * WS_AST6), "ws 6-bit unit layout");
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  int* rt = rtab.data_ptr<int>();
  moe_route_ws<32><<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), L, (int)ls, (int)ne, (int)lcap, rt, pos.data_ptr<int>());
  cudaLaunchConfig_t cg = {};
  cg.gridDim = dim3(WS_GATHER_CTAS); cg.blockDim = dim3(256); cg.dynamicSmemBytes = 0; cg.stream = stream;
  cg.attrs = pdl; cg.numAttrs = 1;
  cudaLaunchKernelEx(&cg, moe_gather_ws, (const int*)pos.data_ptr<int>(), reinterpret_cast<const uint32_t*>(x.data_ptr()), reinterpret_cast<uint4*>(xs.data_ptr()), (int)lcap, M);
  cudaLaunchConfig_t c1 = {};
  c1.gridDim = dim3((unsigned)nsm); c1.blockDim = dim3(WS_THREADS); c1.dynamicSmemBytes = dyn; c1.stream = stream;
  c1.attrs = pdl; c1.numAttrs = 1;
#define WSL1(S) cudaLaunchKernelEx(&c1, moe_ws<true, S>, (const int*)rt, reinterpret_cast<const unsigned char*>(w13c.data_ptr()), \
      reinterpret_cast<const unsigned char*>(w13s.data_ptr()), (const float*)gs13.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr()), (int)lcap, 32, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), wsp1.data_ptr<float>(), flags1.data_ptr<int>(), (int)ls, 0x78007800u)
#define WSL2(S) cudaLaunchKernelEx(&c1, moe_ws<false, S>, (const int*)rt, reinterpret_cast<const unsigned char*>(w2c.data_ptr()), \
      reinterpret_cast<const unsigned char*>(w2s.data_ptr()), (const float*)gs2.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), (int)lcap, 16, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), wsp2.data_ptr<float>(), flags2.data_ptr<int>(), (int)ls, 0x78007800u)
  if (ws6) { WSL1(true); WSL2(true); } else { WSL1(false); WSL2(false); }
#undef WSL1
#undef WSL2
  cudaLaunchConfig_t c3 = {};
  c3.gridDim = dim3(M + 1); c3.blockDim = dim3(256); c3.dynamicSmemBytes = 0; c3.stream = stream;
  c3.attrs = pdl; c3.numAttrs = 1;
  static_assert(WS_P2 + WS_MAXCH == 644, "the WS norm clears the valid bits of rtab_ws[0, 644)");
  cudaLaunchKernelEx(&c3, moe_norm_sum<256, true>,
      reinterpret_cast<uint32_t*>(y.data_ptr()), pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f,
      rt);
}
"""

# Decode-1 fused path.
CUDA_D1 = r"""
// =====================================================================================================================
// Decode 1 (M == 1): one fused kernel, 128 CTAs of 16 warps, no grid-wide GEMM1 -> GEMM2 boundary.
// Work = the token's local routes x 256 K-slices of 16 intermediate columns; each CTA owns a contiguous range of
// slices (at most H_NMAX; 128 CTAs give every CTA the same count). Slice s of a route: GEMM1 rows [gate 16s..16s+16,
// up 16s..16s+16] (the small-M w13p layout) give h[16s..16s+16] = silu(gate) * up (BF16), and W2[:, 16s..16s+16] h is
// a partial y over all 4096 outputs (w2f: W2 repacked by K-slice). Per CTA, phase 1 streams the GEMM1 tiles of all its
// slices (warp w: K groups 4w..4w+3 of each tile, partials to smem; the 16th warp to finish a slice reduces its h, no
// CTA barrier), phase 2 the W2 column blocks of its slices (warp w: rows 256w..256w+255) into a register-resident
// partial y: 8 m-tiles share one mma C fragment (m-tile n accumulates into column n: its B operand is h in column n and
// zero elsewhere), split in two chains of 4. A 4-position register ring (1 KB of codes + scales per position) runs
// across both phases; each position is refilled right after it is consumed (phase 1: one slice ahead, phase 2: three
// positions ahead), so loads use base pointers + immediate offsets. Partial y's go to y32[call parity] with red.add.v4
// (FP32) when a CTA's slices of a route end; a 64-bit call counter (atom.acq_rel) elects the last CTA, which
// normalizes and writes out. y32[parity ^ 1] (the next call's) is re-zeroed early in the call, off the tail.
// =====================================================================================================================
#define H_NMAX 16      // slices per CTA: 8 routes x 256 slices over 128 CTAs

__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

__device__ __forceinline__ void dq4(uint32_t q, uint32_t s2, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  const uint32_t r2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
  const uint32_t r3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
  a0 = bmul_lo(r0, s2); a1 = bmul_hi(r1, s2); a2 = bmul_lo(r2, s2); a3 = bmul_hi(r3, s2);
}

__device__ __forceinline__ uint32_t sc_bf2(uint32_t sw, int hi) {
  return __byte_perm(sw, 0u, hi ? 0x4342u : 0x4140u) * 16u + 0x76807680u;   // two e5m3 bytes -> bf16x2 scale * 2^119
}

// acquire load of a CTA-local flag (all lanes poll: no lane-0 branch, no MEMBAR after it)
__device__ __forceinline__ int lds_acquire(const int* p) {
  int v; asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory"); return v;
}

template <bool S6D>
__global__ void __launch_bounds__(512, 1)
moe_d1h(const int* __restrict__ ids, const float* __restrict__ topk_w, int ls, int ne,
        const uint4* __restrict__ w13p, const uint32_t* __restrict__ s13p, const uint32_t* __restrict__ s13q, const float* __restrict__ gs13,
        const uint4* __restrict__ w2f, const uint4* __restrict__ s2f, const float* __restrict__ gs2,
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ nw,
        float* __restrict__ y32, unsigned long long* __restrict__ ctr, __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float part[H_NMAX][16][33];
  __shared__ __align__(16) __nv_bfloat16 hbuf[H_NMAX][16];
  __shared__ int s_cnt[H_NMAX], s_rdy[H_NMAX];
  __shared__ float s_g1[32], s_g2[32];
  __shared__ int s_e[8];
  __shared__ float s_tw[8];
  __shared__ int s_n, s_last, s_par;
  __shared__ unsigned s_base;
  __shared__ float s_red[16][8];
  __shared__ float s_fac[8];
  __shared__ __align__(16) __nv_bfloat16 s_nw[KDIM];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  if (warp == 0) {
    const int key = lane < 8 ? __ldg(ids + lane) - ls : -1;
    const float tw = lane < 8 ? __ldg(topk_w + lane) : 0.f;
    const bool valid = lane < 8 && (unsigned)key < (unsigned)ne;
    const uint32_t vm = __ballot_sync(0xffffffffu, valid);
    const int slot = __popc(vm & lanemask_lt());
    if (valid) { s_e[slot] = key; s_tw[slot] = tw; }
    if (lane == 0) s_n = __popc(vm);
  } else if (warp == 1) {
    if (lane < ne) { s_g1[lane] = __ldg(gs13 + ls + lane) * (S6D ? 16384.f : 128.f); s_g2[lane] = __ldg(gs2 + ls + lane) * 128.f; }
  } else if (warp == 2) {
    if (lane < H_NMAX) { s_cnt[lane] = 0; s_rdy[lane] = 0; }
    if (lane == 0) {
      // calls so far: every call adds exactly gridDim.x; y32 buffer = call parity (the other one is zeroed below)
      unsigned long long c;
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(c) : "l"(ctr) : "memory");
      const unsigned long long cq = (c >> 32) == 0ull && gridDim.x == 132u ? (unsigned long long)((unsigned)c / 132u)
                                  : (c >> 32) == 0ull && gridDim.x == 128u ? (unsigned long long)((unsigned)c >> 7) : c / gridDim.x;
      s_par = (int)(cq & 1ull);
      s_base = (unsigned)cq * gridDim.x;   // low word of this call's first counter value (calls add exactly gridDim.x)
    }
  }
  reinterpret_cast<uint4*>(s_nw)[threadIdx.x] = __ldg(reinterpret_cast<const uint4*>(nw) + threadIdx.x);
  // this warp's activations: K groups 4w..4w+3, lane t's 16 contiguous values per group (same for every slice)
  uint4 xv[4][2];
  {
    const uint4* xq = reinterpret_cast<const uint4*>(x) + warp * 32 + t * 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k][0] = __ldg(xq + k * 8); xv[k][1] = __ldg(xq + k * 8 + 1); }
  }
  __syncthreads();
  const int nloc = s_n, P = gridDim.x, T = nloc * 256;
  // b * T / P with a compile-time P for the grids in use (132 SMs, or 128 CTAs): multiply-high instead of two
  // emulated divisions on every CTA's way to its first weight load (values are non-negative: unsigned)
  const unsigned b0 = blockIdx.x * (unsigned)T, b1 = b0 + (unsigned)T;
  const int q0 = (int)(P == 132 ? b0 / 132u : P == 128 ? b0 >> 7 : b0 / (unsigned)P);
  const int n = (int)(P == 132 ? b1 / 132u : P == 128 ? b1 >> 7 : b1 / (unsigned)P) - q0;
  // y32 is double-buffered by call parity: this call accumulates into y32[par] and zeroes y32[par ^ 1] (used by the
  // next call; the previous call, which read it, has completed), so the last CTA never re-zeroes on the tail
  const int par = s_par;
  // spread over every CTA, ceil(8 KDIM / 4 / P) float4 each: when the first 16 CTAs stored 512 float4 each,
  // they ran ~0.6-0.8 us late in both phases and set the kernel's end
  {
    const int zper = (8 * KDIM / 4 + P - 1) / P, zi = (int)blockIdx.x * zper + (int)threadIdx.x;
    if ((int)threadIdx.x < zper && zi < 8 * KDIM / 4)
      __stcg(reinterpret_cast<float4*>(y32 + (size_t)(par ^ 1) * 8 * KDIM) + zi, make_float4(0.f, 0.f, 0.f, 0.f));
  }
  y32 += (size_t)par * 8 * KDIM;
  // slice tile indices (expert * 256 + slice), lane j of every warp holds slice j's
  int tsl = 0;
  if (lane < n) { const int q = q0 + lane; tsl = s_e[q >> 8] * 256 + (q & 255); }

  uint4 cw[4][2];
  uint32_t sw[4];
  // (S6D) GEMM1 scales: word j (K-group 4w+j) in sw[j].x, j < 3; K-group 4w+3's multipliers p6 / p7 (decoded from the
  // three words at the slice start, before the refills overwrite them)
  uint32_t p6 = 0, p7 = 0;
  const uint32_t K6 = 0x78007800u | ((uint32_t)ne >> 24);   // opaque: one register
  auto ld1 = [&](const int b, const uint4* c, const uint32_t* s) {
    cw[b][0] = ldg_stream(c + b * 64); cw[b][1] = ldg_stream(c + b * 64 + 32);
    if (!S6D || b < 3) sw[b] = ldg32_stream(s + b * 32);
  };
  auto pre1 = [&]() {
    if (S6D) {
      const uint32_t t6 = sw[2] * 16u + sw[0], t7 = sw[2] * 4u + sw[1];
      p6 = ((t6 << 4) & 0x03F003F0u) | K6;
      p7 = ((t7 << 4) & 0x03F003F0u) | K6;
    }
  };
  auto ld2 = [&](const int b, const int k, const uint4* c, const uint32_t* s) {
    cw[b][0] = ldg_stream(c + k * 64); cw[b][1] = ldg_stream(c + k * 64 + 32); sw[b] = ldg32_stream(s + k * 32);
  };
  auto ts_of = [&](int j) { return __shfl_sync(0xffffffffu, tsl, j); };
  auto g1p = [&](int j, const uint4*& c, const uint32_t*& s) {
    const size_t gb = (size_t)ts_of(j) * 64 + warp * 4;
    c = w13p + gb * 64 + lane; s = S6D ? s13q + gb * 24 + lane : s13p + gb * 32 + lane;
  };
  auto g2p = [&](int j, const uint4*& c, const uint32_t*& s) {
    const size_t gb = (size_t)ts_of(j) * 32 + warp * 2;
    c = w2f + gb * 64 + lane; s = reinterpret_cast<const uint32_t*>(s2f) + gb * 32 + lane;
  };
  // phase-2 element offsets of slice j, row group 2 warp: codes (uint4) and scale words (< 2^31 for 32 experts)
  auto g2o = [&](int j) { return (uint32_t)ts_of(j) * 2048u + (uint32_t)warp * 128u + (uint32_t)lane; };
  auto ld2o = [&](const int b, const int k, const uint32_t o) {
    const uint4* c = w2f + (o + (uint32_t)k * 64u);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(s2f) + ((o - (uint32_t)lane) / 2u + (uint32_t)k * 32u + (uint32_t)lane);
    cw[b][0] = ldg_stream(c); cw[b][1] = ldg_stream(c + 32); sw[b] = ldg32_stream(s);
  };

  float acc1[2][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc1[m][c] = 0.f;
  auto use1 = [&](const int k) {
    uint32_t s2a, s2b;
    if (S6D) {
      if (k < 3) { s2a = (sw[k] & 0x03F003F0u) | K6; s2b = ((sw[k] >> 6) & 0x03F003F0u) | K6; }
      else { s2a = p6; s2b = p7; }
    } else {
      s2a = sc_bf2(sw[k], 0); s2b = sc_bf2(sw[k], 1);
    }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const uint32_t b0 = (jj & 1) ? xv[k][jj >> 1].z : xv[k][jj >> 1].x;
      const uint32_t b1 = (jj & 1) ? xv[k][jj >> 1].w : xv[k][jj >> 1].y;
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const uint4 wv = cw[k][m];
        const uint32_t q = jj == 0 ? wv.x : jj == 1 ? wv.y : jj == 2 ? wv.z : wv.w;
        uint32_t a0, a1, a2, a3;
        dq4(q, m ? s2b : s2a, a0, a1, a2, a3);
        mma16816(acc1[m], a0, a1, a2, a3, b0, b1);
      }
    }
  };
  // after slice j's 4 steps: partials to smem; the 16th warp to finish slice j reduces its h (no CTA barrier)
  auto fin1 = [&](const int j) {
    const float pv = t == 0 ? acc1[0][0] : t == 1 ? acc1[0][2] : t == 2 ? acc1[1][0] : acc1[1][2];
    part[j][warp][(t >> 1) * 16 + (t & 1) * 8 + g] = pv;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc1[m][c] = 0.f;
    __syncwarp();
    __threadfence_block();
    int old = 0;
    if (lane == 0) old = atomicAdd(&s_cnt[j], 1);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == 15) {
      __threadfence_block();
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) v += part[j][w][lane];   // lane r < 16: gate row r; lane 16 + r: up row r
      const float u = __shfl_down_sync(0xffffffffu, v, 16);
      if (lane < 16) {
        const float sc = s_g1[s_e[(q0 + j) >> 8]];
        const float gt = v * sc, up = u * sc;
        hbuf[j][lane] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up * 18446744073709551616.f);   // * 2^64 (exact)
      }
      __syncwarp();
      __threadfence_block();
      if (lane == 0) *reinterpret_cast<volatile int*>(&s_rdy[j]) = 1;
    }
  };

  // ---- phase 1: slices 0..n-1, buffer k = GEMM1 step k; refilled with step k of the next slice (or, after the
  // last slice, with phase 2's first four positions: slice 0 groups 0, 1 and slice 1 groups 0, 1)
  if (n > 0) {
    const uint4* c1; const uint32_t* s1;
    g1p(0, c1, s1);
#pragma unroll
    for (int b = 0; b < 4; ++b) ld1(b, c1, s1);
    for (int j = 0; j + 1 < n; ++j) {
      g1p(j + 1, c1, s1);
      pre1();
#pragma unroll
      for (int k = 0; k < 4; ++k) { use1(k); ld1(k, c1, s1); }
      fin1(j);
    }
    const uint4 *c2a, *c2b; const uint32_t *s2a_, *s2b_;
    g2p(0, c2a, s2a_);
    g2p(n > 1 ? 1 : 0, c2b, s2b_);
    pre1();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      use1(k);
      if (k < 2) ld2(k, k, c2a, s2a_);
      else if (k == 2 && n > 1) ld2(k, 0, c2b, s2b_);   // phase-2 positions 0..2; position 3 is loaded by phase 2's first step
    }
    fin1(n - 1);
  }

  // ---- phase 2: G2 position Q = 2j + k (slice j, row group 2 warp + k) in buffer Q % 4, refilled with Q + 4
  float ya[2][4];
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int c = 0; c < 4; ++c) ya[k][c] = 0.f;
  uint32_t bm[8][2];
  // lane (g, t)'s B words are nonzero only for m-tile g: masks m_nn = (g == nn) ? ~0 : 0, built once
  uint32_t bmask[8];
#pragma unroll
  for (int nn = 0; nn < 8; ++nn) bmask[nn] = g == nn ? 0xffffffffu : 0u;
  // route ends inside this CTA's range: n <= 16 slices of 256 per route, so at most one interior route end
  const int jfl0 = ((q0 + 256) & ~255) - q0 - 1;   // last slice of the first route (>= n - 1 if the range has one route)
  for (int j2 = 0; j2 < n; j2 += 2) {
    const uint32_t ona = g2o(min(j2 + 2, n - 1)), onb = g2o(min(j2 + 3, n - 1));
    const uint32_t on1 = g2o(min(j2 + 1, n - 1));
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = j2 + (u >> 1), k = u & 1;
      if (j < n) {
        if (k == 0) {
          while (lds_acquire(&s_rdy[j]) == 0) {}
          const uint32_t* hb = reinterpret_cast<const uint32_t*>(hbuf[j]);
          const uint32_t h0 = hb[t], h1 = hb[4 + t];
#pragma unroll
          for (int nn = 0; nn < 8; ++nn) { bm[nn][0] = h0 & bmask[nn]; bm[nn][1] = h1 & bmask[nn]; }
        }
        // a W2 K-slice is one 16-wide scale block: the mma sums the raw codes (E2M1 * 2^-126) times h * 2^64, and each
        // output's block scale is applied once per position to the fresh accumulator (no HMUL2 in the dequant)
        float cp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int nn = 4 * hh + i;   // m-tile nn accumulates into C column nn; two chains (hh) of 4
            const uint4 wv = cw[u][hh];
            const uint32_t q = i == 0 ? wv.x : i == 1 ? wv.y : i == 2 ? wv.z : wv.w;
            const uint32_t a0 = q & 0x81C081C0u;
            const uint32_t a1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
            const uint32_t a2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
            const uint32_t a3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
            mma16816(cp[hh], a0, a1, a2, a3, bm[nn][0], bm[nn][1]);
          }
        }
        {
          // lane (g, t): bytes 0..3 of its word = scales of (m-tile 2t, row g), (2t, g+8), (2t+1, g), (2t+1, g+8);
          // C fragment c0..c3 = (g, 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1). e5m3 byte b -> fp32 sf * 2^55 = (b << 20) + (173 << 23)
          const uint32_t w = sw[u];
          const float f0 = __uint_as_float(__byte_perm(w, 0u, 0x4440u) * 1048576u + 0x56800000u);
          const float f2 = __uint_as_float(__byte_perm(w, 0u, 0x4441u) * 1048576u + 0x56800000u);
          const float f1 = __uint_as_float(__byte_perm(w, 0u, 0x4442u) * 1048576u + 0x56800000u);
          const float f3 = __uint_as_float(__byte_perm(w, 0u, 0x4443u) * 1048576u + 0x56800000u);
          ya[k][0] = fmaf(f0, cp[0][0] + cp[1][0], ya[k][0]);
          ya[k][1] = fmaf(f1, cp[0][1] + cp[1][1], ya[k][1]);
          ya[k][2] = fmaf(f2, cp[0][2] + cp[1][2], ya[k][2]);
          ya[k][3] = fmaf(f3, cp[0][3] + cp[1][3], ya[k][3]);
        }
        // 3 positions ahead: step (j2, u) refills the buffer consumed by the previous step with position Q + 3 =
        // u 0: (j2 + 1, 1) | u 1, 2: (j2 + 2, u - 1) | u 3: (j2 + 3, 0)
        if (u == 0) { if (j2 + 1 < n) ld2o(3, 1, on1); }
        else if (u < 3) { if (j2 + 2 < n) ld2o(u - 1, u - 1, ona); }
        else { if (j2 + 3 < n) ld2o(2, 0, onb); }
        if (k == 1) {
          const int q = q0 + j;
          if (j == jfl0 || j == n - 1) {   // the CTA's slices span at most... (see jfl0) routes; flush at each route end
            const int slot = q >> 8;
            const float sc = s_g2[s_e[slot]];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              float* yp = y32 + (size_t)slot * KDIM + (warp * 2 + kk) * 128 + 4 * (8 * t + g);
              red_v4(yp, ya[kk][0] * sc, ya[kk][1] * sc, ya[kk][2] * sc, ya[kk][3] * sc);
#pragma unroll
              for (int c = 0; c < 4; ++c) ya[kk][c] = 0.f;
            }
          }
        }
      }
    }
  }

  // the last CTA to finish normalizes: out = sum over local routes r of w_r * rsqrt(mean(z_r^2) + eps) * z_r,
  // z_r = y_r * (1 + nw); then re-zeroes y32 and the counter for the next call
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned d1base = s_base;   // read before the atom (its latency hides under the atom's round trip)
    unsigned long long old;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(ctr) : "memory");
    s_last = (unsigned)old - d1base == (unsigned)(P - 1);   // old is in [base, base + P - 1]: the low words suffice
  }
  __syncthreads();
  if (!s_last) return;
  constexpr int CPT = KDIM / 512;   // columns per thread: 4t..4t+3 and 2048+4t..2048+4t+3 (coalesced)
  const int c0 = threadIdx.x * 4;
  // R = route count at compile time for the common cases (2 and 3 local routes: ~96% of fresh decode-1 routings), so
  // the unused routes cost no arithmetic; R = 8 is the generic path (0..8 routes, predicated by nloc)
  auto norm = [&](auto rc) {
    constexpr int R = decltype(rc)::value;
    auto live = [&](int r) { return R < 8 || r < nloc; };
    float4 yv[R][CPT / 4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int i = 0; i < CPT / 4; ++i)
        yv[r][i] = live(r) ? __ldcg(reinterpret_cast<const float4*>(y32 + (size_t)r * KDIM + c0 + i * 2048)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float w1[CPT];
#pragma unroll
    for (int i = 0; i < CPT; i += 2) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(s_nw + c0 + (i >> 2) * 2048 + (i & 3));
      w1[i] = 1.f + __low2float(b2); w1[i + 1] = 1.f + __high2float(b2);
    }
    float zv[R][CPT], ss[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ss[r] = 0.f;
#pragma unroll
      for (int i = 0; i < CPT / 4; ++i) {
        zv[r][4 * i] = yv[r][i].x * w1[4 * i]; zv[r][4 * i + 1] = yv[r][i].y * w1[4 * i + 1];
        zv[r][4 * i + 2] = yv[r][i].z * w1[4 * i + 2]; zv[r][4 * i + 3] = yv[r][i].w * w1[4 * i + 3];
      }
#pragma unroll
      for (int i = 0; i < CPT; ++i) ss[r] += zv[r][i] * zv[r][i];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (live(r)) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], o);
        if (lane == 0) s_red[warp][r] = ss[r];
      }
    }
    __syncthreads();
    if (threadIdx.x < R) {
      float s = 0.f;
      if (live(threadIdx.x))
        for (int w = 0; w < 16; ++w) s += s_red[w][threadIdx.x];
      s_fac[threadIdx.x] = live(threadIdx.x) ? rsqrtf(s * (1.f / KDIM) + eps) * s_tw[threadIdx.x] : 0.f;
    }
    __syncthreads();
    float o[CPT];
#pragma unroll
    for (int i = 0; i < CPT; ++i) o[i] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float f = s_fac[r];
#pragma unroll
      for (int i = 0; i < CPT; ++i) o[i] += f * zv[r][i];
    }
#pragma unroll
    for (int i = 0; i < CPT; i += 4) {
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 b = __floats2bfloat162_rn(o[i + 2 * h], o[i + 2 * h + 1]);
        ow[h] = *reinterpret_cast<uint32_t*>(&b);
      }
      *reinterpret_cast<uint2*>(out + c0 + (i >> 2) * 2048) = ov;
    }
  };
  if (nloc == 2) norm(std::integral_constant<int, 2>{});
  else if (nloc == 3) norm(std::integral_constant<int, 3>{});
  else norm(std::integral_constant<int, 8>{});
}

void moe_d1f_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                     torch::Tensor w13p, torch::Tensor s13p, torch::Tensor s13q, int64_t s6, torch::Tensor gs13, torch::Tensor w2f, torch::Tensor s2f,
                     torch::Tensor gs2, torch::Tensor nw, torch::Tensor y32, torch::Tensor ctr, torch::Tensor out,
                     int64_t ls, int64_t ne, int64_t nsm) {
  if (nsm > 128) nsm = 128;   // 128 CTAs: every CTA gets the same slice count (T = 256 x routes)
  TORCH_CHECK(ids.numel() == 8 && x.size(0) == 1 && y32.numel() >= 2 * 8 * KDIM && ne <= 32 && nsm >= 128 && 16 * 512 * 4 >= 8 * KDIM &&
              ctr.scalar_type() == torch::kInt64, "d1 path");
  auto stream = at::cuda::getCurrentCUDAStream();
#define D1L(S) moe_d1h<S><<<(unsigned)nsm, 512, 0, stream>>>(ids.data_ptr<int>(), topk_w.data_ptr<float>(), (int)ls, (int)ne, \
      reinterpret_cast<const uint4*>(w13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13q.data_ptr()), gs13.data_ptr<float>(), \
      reinterpret_cast<const uint4*>(w2f.data_ptr()), reinterpret_cast<const uint4*>(s2f.data_ptr()), gs2.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), \
      y32.data_ptr<float>(), reinterpret_cast<unsigned long long*>(ctr.data_ptr<int64_t>()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f)
  TORCH_CHECK(!s6 || s13q.numel() > 0, "6-bit scales missing");
  if (s6) D1L(true); else D1L(false);
#undef D1L
}
"""

CPP_SRC = """
void moe_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                 torch::Tensor w13p, torch::Tensor s13p, torch::Tensor s13q, torch::Tensor gs13,
                 torch::Tensor w2p, torch::Tensor s2p, torch::Tensor s2q, torch::Tensor gs2, int64_t s6,
                 torch::Tensor nw, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                 torch::Tensor ssq, torch::Tensor done1, int64_t ls, int64_t ne, int64_t nsm);
void moe_forward_ws(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                    torch::Tensor w13c, torch::Tensor w13s, torch::Tensor gs13, torch::Tensor w2c, torch::Tensor w2s, torch::Tensor gs2,
                    torch::Tensor nw, torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                    torch::Tensor ssq, torch::Tensor rtab, torch::Tensor wsp1, torch::Tensor wsp2,
                    torch::Tensor flags1, torch::Tensor flags2, int64_t ls, int64_t ne, int64_t lcap, int64_t nsm, int64_t ws6);
void moe_d1f_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                     torch::Tensor w13p, torch::Tensor s13p, torch::Tensor s13q, int64_t s6, torch::Tensor gs13, torch::Tensor w2f, torch::Tensor s2f,
                     torch::Tensor gs2, torch::Tensor nw, torch::Tensor y32, torch::Tensor ctr, torch::Tensor out,
                     int64_t ls, int64_t ne, int64_t nsm);
"""

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(
            name="okc_moe_1200",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SMALL + CUDA_WS + CUDA_D1,
            functions=["moe_forward", "moe_forward_ws", "moe_d1f_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "--use_fast_math"],
            verbose=False,
        )
    return _EXT


# --- lossless repacking -------------------------------------------------------------------------

# Bit positions of each of a lane's 8 codes in its 32-bit word, by (h: row g / g+8, cp: k pair) and element (lo, hi):
# [m, e0, e1, s] source positions. a0 = (h0, cp0), a1 = (h1, cp0), a2 = (h0, cp1), a3 = (h1, cp1). The kernel turns
# them into BF16 bits (m at 6, e0/e1 at 7/8, sign at 15; +16 for the hi element) with 8 integer ops per word:
#   a0: q & M   a1: rotl(q,10) & M   a2: rotl(q,13) & M   a3: ((q & 0x001B001B) * 0x4108) & M   (M = 0x81C081C0)
# (a3's three shifted copies land on distinct bits, so the multiply never carries.)
_BITPOS = {
    (0, 0): ([6, 7, 8, 15], [22, 23, 24, 31]),
    (1, 0): ([28, 29, 30, 5], [12, 13, 14, 21]),
    (0, 1): ([25, 26, 27, 2], [9, 10, 11, 18]),
    (1, 1): ([3, 4, 0, 1], [19, 20, 16, 17]),
}


def _codes_z(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """_codes with the codes of every zero-scale block (E4M3 +-0) zeroed: the block dequantizes to zero either way
    (lossless), and the scale encoders accept zero scales on all-zero blocks only."""
    codes = _codes(w)
    zero = (sf.contiguous().view(torch.uint8) & 0x7F) == 0
    if bool(zero.any()):
        codes = codes.view(*zero.shape, 16).masked_fill(zero.unsqueeze(-1), 0).view(codes.shape)
    return codes


def _codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K/2] -> uint8 codes [R, K], element 2i in the low nibble."""
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def _pack_words(codes: torch.Tensor) -> torch.Tensor:
    """codes uint8 [R, K] -> int32 [R/16, K/64, 32 lanes, 4 kb] in mma-fragment order (bit layout: _BITPOS)."""
    R, K = codes.shape
    c = codes.view(R // 16, 2, 8, K // 64, 4, 4, 2, 2).to(torch.int64)  # [mt, h, g, G, t, j, cp, cl]
    c = c.permute(0, 3, 2, 4, 5, 1, 6, 7)                                  # [mt, G, g, t, j, h, cp, cl]
    words = torch.zeros(c.shape[:-3], dtype=torch.int64, device=codes.device)
    for (h, cp), (lo, hi) in _BITPOS.items():
        for cl, pos in ((0, lo), (1, hi)):
            code = c[..., h, cp, cl]
            for b in range(4):
                words |= ((code >> b) & 1) << pos[b]
    w = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return w.reshape(R // 16, K // 64, 32, 4).contiguous()


def _encode_scales(sf: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """E4M3 block scales [R, K/16] -> exact unsigned e5m3 bytes (exponent + 9, 3-bit mantissa).
    Zero scales are only allowed on all-zero blocks (they then encode as the smallest value)."""
    f = sf.float()
    if not torch.isfinite(f).all() or (f < 0).any():
        raise ValueError("unsupported block scales")
    nz = f > 0
    e = torch.floor(torch.log2(torch.where(nz, f, torch.ones_like(f))))
    mant = torch.where(nz, f / torch.exp2(e) - 1.0, torch.zeros_like(f))
    m8 = torch.round(mant * 8)
    E = e + 9
    if ((m8 - mant * 8).abs() > 0).any() or (E < 0).any() or (E > 31).any() or (m8 > 7).any():
        raise ValueError("block scale not representable")
    if (~nz).any():
        blk = codes.view(codes.shape[0], -1, 16)
        if ((blk & 7) != 0).any(-1)[~nz].any():
            raise ValueError("zero scale on a nonzero block")
    byte = torch.where(nz, E * 8 + m8, torch.zeros_like(f)).to(torch.uint8)
    # check round trip through the kernel's decode: 2^(E+237-127) * (1 + m/8) == sf * 2^119
    dec = torch.exp2(E + 110 - 119) * (1 + m8 / 8)
    if not torch.equal(torch.where(nz, dec, torch.zeros_like(f)), f):
        raise ValueError("scale encoding not exact")
    return byte


def _pack_scales(byte: torch.Tensor) -> torch.Tensor:
    """bytes [R, K/16] -> uint8 [R/16, K/64, 32 lanes, 2 (row g, row g+8)]: lane (g, t) owns K-block G*4 + t."""
    R, KB = byte.shape
    b = byte.view(R // 16, 2, 8, KB // 4, 4)   # [mt, h, g, G, t]
    b = b.permute(0, 3, 2, 4, 1)               # [mt, G, g, t, h]
    return b.reshape(R // 16, KB // 4, 32, 2).contiguous()


TILE_MT = 2


def _repack(w: torch.Tensor, sf: torch.Tensor, row_perm: torch.Tensor | None):
    """Tile-major: codes [R/16/MT tiles, K/64, MT, 32 lanes, 4 words] (1 KB per K-group), scales [tiles, K/64, 32 lanes,
    MT, 2 (row g, row g+8)] (128 B per K-group), so any K-group of a tile can be read on its own."""
    codes = _codes_z(w, sf)
    if row_perm is not None:
        codes, sf = codes[row_perm], sf[row_perm]
    words = _pack_words(codes)                                   # [mt, G, 32, 4]
    MTn, G = words.shape[0], words.shape[1]
    words = words.view(MTn // TILE_MT, TILE_MT, G, 32, 4).permute(0, 2, 1, 3, 4).contiguous()
    sc = _pack_scales(_encode_scales(sf, codes))                 # [mt, G, 32, 2]
    sc = sc.view(MTn // TILE_MT, TILE_MT, G, 32, 2).permute(0, 2, 3, 1, 4).contiguous()
    return words, sc


S6_K = 0x78007800   # BF16x2 exponent constant of the 6-bit multipliers (exponent 240 = E4M3 exponent 8 at scale * 2^112)


def _s6_fields(sf: torch.Tensor, codes: torch.Tensor):
    """E4M3 block scales [R, K/16] -> 6-bit fields (E4M3 byte - 64: scales in [2, 448]) as int64, or None when some scale
    is outside that range (zero scales are allowed on all-zero blocks only, as in the 8-bit encoding)."""
    b = sf.contiguous().view(torch.uint8).to(torch.int64)
    mag, sign = b & 0x7F, b >> 7
    ok = (mag >= 64) & (mag <= 126) & (sign == 0)
    zero = mag == 0
    if not bool((ok | zero).all()):
        return None
    if bool(zero.any()):
        blk = codes.view(codes.shape[0], -1, 16)
        if bool(((blk & 7) != 0).any(-1)[zero].any()):
            return None
    return torch.where(zero, torch.zeros_like(mag), mag - 64)


def _s6_words(F: torch.Tensor) -> torch.Tensor:
    """fields [T, G, 32 lanes, MT (m-tile), 2 (row g / g+8)] -> int32 [T, G/4, 3, 32]: per lane and block of 4 K-groups,
    word j (group 4b+j) = m0 fields at 4..9 | 20..25, m1 at 10..15 | 26..31; group 4b+3 in the free bits 0..3 | 16..19,
    solved so that ((w2 << 4) + w0) & 0x003F003F and ((w2 << 2) + w1) & 0x003F003F are its m0 / m1 fields at 0..5 | 16..21."""
    T, G = F.shape[0], F.shape[1]
    Fb = F.view(T, G // 4, 4, 32, 2, 2)
    w = [(Fb[:, :, j, :, 0, 0] << 4) | (Fb[:, :, j, :, 0, 1] << 20) | (Fb[:, :, j, :, 1, 0] << 10) | (Fb[:, :, j, :, 1, 1] << 26)
         for j in range(3)]
    w0, w1, w2 = w
    alo, ahi, blo, bhi = Fb[:, :, 3, :, 0, 0], Fb[:, :, 3, :, 0, 1], Fb[:, :, 3, :, 1, 0], Fb[:, :, 3, :, 1, 1]
    # m0 of group 3, low half: (w0 + (w2 << 4)) bits 0..3 = w0[0..3], bits 4..5 = w0[4..5] + w2[0..1]
    w0 = w0 | (alo & 15)
    w2 = w2 | ((((alo >> 4) & 3) - ((w0 >> 4) & 3)) & 3)
    # m1 of group 3, low half: (w1 + (w2 << 2)) bits 0..1 = w1[0..1], 2..3 = w1[2..3] + w2[0..1], 4..5 = w1[4..5] + w2[2..3] + c
    w1 = w1 | (blo & 3)
    w1 = w1 | (((((blo >> 2) & 3) - (w2 & 3)) & 3) << 2)
    c4 = ((w1 & 15) + ((w2 & 3) << 2)) >> 4
    w2 = w2 | (((((blo >> 4) & 3) - ((w1 >> 4) & 3) - c4) & 3) << 2)
    # m0 high half: bits 16..19 = w0[16..19] + w2[12..15] + carry(low half), 20..21 = w0[20..21] + w2[16..17] + c
    c16 = ((w0 & 0xFFFF) + ((w2 & 0xFFF) << 4)) >> 16
    w0 = w0 | ((((ahi & 15) - ((w2 >> 12) & 15) - c16) & 15) << 16)
    c20 = (((w0 >> 16) & 15) + ((w2 >> 12) & 15) + c16) >> 4
    w2 = w2 | (((((ahi >> 4) & 3) - ((w0 >> 20) & 3) - c20) & 3) << 16)
    # m1 high half: bits 16..17 = w1[16..17] + w2[14..15] + c, 18..19 = w1[18..19] + w2[16..17] + c, 20..21 = w1[20..21] + w2[18..19] + c
    c16 = ((w1 & 0xFFFF) + ((w2 & 0x3FFF) << 2)) >> 16
    w1 = w1 | ((((bhi & 3) - ((w2 >> 14) & 3) - c16) & 3) << 16)
    c18 = (((w1 >> 16) & 3) + ((w2 >> 14) & 3) + c16) >> 2
    w1 = w1 | (((((bhi >> 2) & 3) - ((w2 >> 16) & 3) - c18) & 3) << 18)
    c20 = (((w1 >> 18) & 3) + ((w2 >> 16) & 3) + c18) >> 2
    w2 = w2 | (((((bhi >> 4) & 3) - ((w1 >> 20) & 3) - c20) & 3) << 18)
    words = torch.stack((w0, w1, w2), dim=2)                         # [T, G/4, 3, 32]
    # exactness: run the kernel's decode on the words and compare with the expected multipliers
    M32 = 0xFFFFFFFF
    exp = (Fb[..., 0] << 4) | (Fb[..., 1] << 20) | S6_K               # [T, G/4, 4, 32, MT]
    dec = torch.empty_like(exp)
    for j in range(3):
        wj = words[:, :, j]
        dec[:, :, j, :, 0] = (wj & 0x03F003F0) | S6_K
        dec[:, :, j, :, 1] = ((wj >> 6) & 0x03F003F0) | S6_K
    dec[:, :, 3, :, 0] = ((((w2 << 4) + w0) & M32 & 0x003F003F) << 4) + S6_K
    dec[:, :, 3, :, 1] = ((((w2 << 2) + w1) & M32 & 0x003F003F) << 4) + S6_K
    if not torch.equal(dec, exp):
        raise ValueError("6-bit scale packing not exact")
    words = words & M32
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).contiguous()


def _repack_s6(w: torch.Tensor, sf: torch.Tensor, row_perm: torch.Tensor | None):
    """6-bit small-M scales [tiles, K/64/4, 3, 32] int32 (same tiles / lanes as _repack), or None if not representable."""
    codes = _codes_z(w, sf)
    if row_perm is not None:
        codes, sf = codes[row_perm], sf[row_perm]
    f = _s6_fields(sf, codes)
    if f is None:
        return None
    sc = _pack_scales(f)                                         # [mt, G, 32, 2]
    MTn, G = sc.shape[0], sc.shape[1]
    sc = sc.view(MTn // TILE_MT, TILE_MT, G, 32, 2).permute(0, 2, 3, 1, 4).contiguous()   # [T, G, lane, MT, h]
    return _s6_words(sc)


def _d1f_rows(dev) -> torch.Tensor:
    """Decode-1 fused GEMM2 row order: m-tile mt (16 rows rho) of 8-m-tile group mt // 8 (128 output rows); m-tile n of
    a group accumulates into mma C column n, so lane (g, t) ends with C[g][2t], C[g][2t+1], C[g+8][2t], C[g+8][2t+1] =
    outputs 4 (8t + g) + 0..3 of the group (one red.add.v4)."""
    mt = torch.arange(256, device=dev).view(-1, 1)
    rho = torch.arange(16, device=dev).view(1, -1)
    n = mt % 8
    r = 4 * (8 * (n // 2) + rho % 8) + n % 2 + 2 * (rho // 8)
    return ((mt // 8) * 128 + r).reshape(-1)


def _repack_d1f(w: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor):
    """W2 by K-slice: codes [slice s (16 K)][group (8 m-tiles)][half (4 m-tiles)][lane][4 words] (1 KB per group),
    word (mt, lane (g, t)) = rows g, g+8 of m-tile mt x K 16s + {2t, 2t+1, 2t+8, 2t+9} (_BITPOS placement);
    scales [s][group][g][n (m-tile)][rows g, g+8] (128 B per group)."""
    codes = _codes_z(w, sf)[rows]
    sfp = sf[rows]
    H, I = codes.shape
    c = codes.view(H // 16, 2, 8, I // 16, 2, 4, 2).to(torch.int64)   # [mt, h, g, s, cp, t, cl]
    c = c.permute(3, 0, 2, 5, 1, 4, 6)                                  # [s, mt, g, t, h, cp, cl]
    words = torch.zeros(c.shape[:4], dtype=torch.int64, device=codes.device)
    for (h, cp), (lo, hi) in _BITPOS.items():
        for cl, pos in ((0, lo), (1, hi)):
            code = c[..., h, cp, cl]
            for b in range(4):
                words |= ((code >> b) & 1) << pos[b]
    w32 = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)          # [s, mt, g, t]
    w32 = w32.reshape(I // 16, H // 128, 2, 4, 32).permute(0, 1, 2, 4, 3).contiguous()   # [s, grp, half, lane, kk]
    byte = _encode_scales(sfp, codes)                                                  # [H, I/16]
    b = byte.view(H // 16, 2, 8, I // 16).permute(3, 0, 2, 1)                         # [s, mt, g, h]
    b = b.reshape(I // 16, H // 128, 8, 8, 2).permute(0, 1, 3, 2, 4).contiguous()     # [s, grp, g, n, h]
    return w32, b


MAXCH = 1024    # chunk table capacity (small M)
WS_NMAX = 64    # pairs per large-M chunk


def _ws_perm_g1(I: int, dev) -> torch.Tensor:
    """WS GEMM1 row order: tile T (256 rows) = m-tiles mi = v*8 + b*4 + w (v: warpgroup, b: 0 gate / 1 up, w: warp), each
    16 rows rho of intermediate columns T*128 + v*64 + q, q = 16w + 4(g>>1) + 2(g&1) + (rho >= 8), g = rho & 7: rows g and
    g+8 of a lane land on adjacent positions of GEMM2's permuted K order, and gate/up of a column sit in one warp."""
    T = torch.arange(I // 128, device=dev).view(-1, 1, 1, 1, 1)
    v = torch.arange(2, device=dev).view(1, -1, 1, 1, 1)
    b = torch.arange(2, device=dev).view(1, 1, -1, 1, 1)
    w = torch.arange(4, device=dev).view(1, 1, 1, -1, 1)
    rho = torch.arange(16, device=dev).view(1, 1, 1, 1, -1)
    g = rho & 7
    q = 16 * w + 4 * (g >> 1) + 2 * (g & 1) + (rho >= 8).long()
    return (T * 128 + v * 64 + q + b * I).reshape(-1)


def _ws_perm_g2(H: int, dev) -> torch.Tensor:
    """WS GEMM2 row order: within each m16 tile, rows rho and rho+8 are outputs 2rho and 2rho+1 (one BF16x2 store)."""
    rho = torch.arange(16, device=dev)
    src = torch.where(rho < 8, 2 * rho, 2 * (rho - 8) + 1)
    return (torch.arange(H // 16, device=dev).view(-1, 1) * 16 + src.view(1, -1)).reshape(-1)


WS6_K = 0x78007800   # BF16x2 exponent constant of the WS 6-bit multipliers (field << 4 | 0x7800 = scale * 2^112)


def _ws6_planes(F: torch.Tensor) -> torch.Tensor:
    """6-bit fields F [..., q, 256 words (v, w, lane), b, h] (int64, 0..62) of a unit -> 1536 bytes [..., lo plane
    256 x u32 | hi plane 256 x u16]. lo: (q0, b0) at 4-9 | 20-25, (q0, b1) at 10-15 | 26-31; hi: (q1, b0) at 2-7 | 10-15;
    (q1, b1) is read as (lo << 4) + hi * 0x01000001 at 4-9 | 20-25, its bits solved low to high into lo 0-3, 16-19 and
    hi 0-1, 8-9 (carries included). The kernel's decode is checked against the fields."""
    f = lambda q, b, h: F[..., q, :, b, h]
    lo = (f(0, 0, 0) << 4) | (f(0, 0, 1) << 20) | (f(0, 1, 0) << 10) | (f(0, 1, 1) << 26)
    hi = (f(1, 0, 0) << 2) | (f(1, 0, 1) << 10)
    h0, h1 = f(1, 1, 0), f(1, 1, 1)
    l0 = (h0 - (hi >> 4)) & 15                                    # T[4:8] = lo[0:4] + hi[4:8]
    lo = lo | l0
    c8 = (l0 + ((hi >> 4) & 15)) >> 4
    hi = hi | ((((h0 >> 4) - ((lo >> 4) & 3) - c8) & 3) << 8)     # T[8:10] = lo[4:6] + hi[8:10] + c8
    M32 = 0xFFFFFFFF
    c20 = ((((lo << 4) + hi + (hi << 24)) & M32) >> 20) & 15      # lo[16:20] = hi[0:2] = 0 so far: the carry into bit 20
    l16 = (h1 - c20) & 15
    lo = lo | (l16 << 16)
    c24 = (l16 + c20) >> 4
    hi = hi | (((h1 >> 4) - ((lo >> 20) & 3) - c24) & 3)          # T[24:26] = lo[20:22] + hi[0:2] + c24
    # exactness: the kernel's decode
    M6, K = 0x03F003F0, WS6_K
    dec = [(lo & M6) | K, ((lo >> 6) & M6) | K, ((((hi & 0xFCFC) * 0x404) & M32) & M6) | K,
           ((((lo << 4) + hi * 0x01000001) & M32) & M6) | K]
    exp = [(f(q, b, 0) << 4) | (f(q, b, 1) << 20) | K for q in (0, 1) for b in (0, 1)]
    if not all(torch.equal(d, x) for d, x in zip(dec, exp)) or bool((hi >> 16).any()) or bool((lo >> 32).any()):
        raise ValueError("WS 6-bit scale planes not exact")
    lo32 = torch.where(lo >= 2**31, lo - 2**32, lo).to(torch.int32).contiguous()
    hi16 = torch.where(hi >= 2**15, hi - 2**16, hi).to(torch.int16).contiguous()
    return torch.cat((lo32.view(torch.uint8), hi16.view(torch.uint8)), dim=-1)


def _repack_ws(w: torch.Tensor, sf: torch.Tensor, perm: torch.Tensor, s6: bool = False):
    """codes [T][G][16 m-tiles][32 lanes][16 B] (8 KB per (tile, K group)); scales [T][G][v][w][32 lanes][b][h] (1 KB),
    or (s6) 6-bit scale planes [T][G/2][1536 B] per unit of 2 K groups (_ws6_planes)."""
    codes = _codes_z(w, sf)[perm]
    sfp = sf[perm]
    words = _pack_words(codes)                                   # [R/16, G, 32, 4]
    R, G = codes.shape[0], words.shape[1]
    Tn = R // 256
    words = words.view(Tn, 16, G, 32, 4).permute(0, 2, 1, 3, 4).contiguous()
    sc = _pack_scales(_encode_scales(sfp, codes))                # [R/16, G, 32, 2]
    sc = sc.view(Tn, 2, 2, 4, G, 32, 2).permute(0, 4, 1, 3, 5, 2, 6).contiguous()
    if s6:   # both: the 8-bit scales (wide chunks) and the 6-bit planes (narrow chunks)
        f = _s6_fields(sfp, codes)
        if f is None:
            raise ValueError("6-bit WS scales requested but a scale does not fit")
        f6 = _pack_scales(f)                                     # [R/16, G, 32, 2] int64 fields
        f6 = f6.view(Tn, 2, 2, 4, G, 32, 2).permute(0, 4, 1, 3, 5, 2, 6).contiguous()   # [T, G, v, w, lane, b, h]
        return words, sc, _ws6_planes(f6.view(Tn, G // 2, 2, 256, 2, 2))
    return words, sc, None


def _ws_units(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """codes [E, T, G, 16, 32, 4] int32 + scales [E, T, G, ...] uint8 (1 KB per K group) -> [E, T, G/2, 18432] bytes;
    or + 6-bit planes [E, T, G/2, 1536] uint8 -> [E, T, G/2, 17920] bytes."""
    E, T, G = codes.shape[:3]
    cb = codes.contiguous().view(torch.uint8).reshape(E, T, G // 2, 2 * 8192)
    sb = scales.contiguous().view(torch.uint8).reshape(E, T, G // 2, -1)
    return torch.cat((cb, sb), dim=-1).contiguous()


def prepare(weights: Weights):
    torch.cuda.synchronize()
    ls, ne = 0, 32
    I = weights["w13"].shape[1] // 2
    dev = weights["w13"].device
    # small M: GEMM1 rows interleaved in 16s: [gate 16j..16j+16, up 16j..16j+16] for j = 0..I/16-1
    j = torch.arange(I // 16, device=dev)
    r = torch.arange(16, device=dev)
    perm = torch.cat((16 * j[:, None] + r, I + 16 * j[:, None] + r), dim=1).flatten()
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(ls, ls + ne):
        a, b = _repack(weights["w13"][e], weights["w13_sf"][e], perm)
        w13p.append(a); s13p.append(b)
        a, b = _repack(weights["w2"][e], weights["w2_sf"][e], None)
        w2p.append(a); s2p.append(b)
    # 6-bit scales when every expert's scales fit (else the 8-bit kernels run)
    s13q, s2q = [], []
    for e in range(ls, ls + ne):
        a = _repack_s6(weights["w13"][e], weights["w13_sf"][e], perm)
        b = _repack_s6(weights["w2"][e], weights["w2_sf"][e], None) if a is not None else None
        if a is None or b is None:
            s13q, s2q = None, None
            break
        s13q.append(a); s2q.append(b)
    ext = _ext()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    state = {
        "ext": ext, "ls": ls, "ne": ne, "sms": sms,
        "w13p": torch.stack(w13p), "s13p": torch.stack(s13p), "gs13": weights["w13_gs"].float().contiguous(),
        "w2p": torch.stack(w2p), "s2p": torch.stack(s2p), "gs2": weights["w2_gs"].float().contiguous(),
        "nw": weights["post_norm_w"].contiguous(),
        "s6": s13q is not None,
        "s13q": torch.stack(s13q) if s13q is not None else torch.zeros((0,), dtype=torch.int32, device=dev),
        "s2q": torch.stack(s2q) if s2q is not None else torch.zeros((0,), dtype=torch.int32, device=dev),
        "ssq": torch.zeros((8 * MAXCH,), dtype=torch.float32, device=dev),   # (kernel argument, unused)
        # small M: per-chunk GEMM1 tile counters, the two item queues and the published routing (zero between calls)
        "done1": torch.zeros((MAXCH + 4 + 33 + 128,), dtype=torch.int32, device=dev),
        # GEMM2 -> norm handoff: y as self-validating {bf16, bf16} words and pos (slot | -2), every word -1 (empty)
        # between calls (the norm empties what it consumed); rows: max routes 4096, WS slot capacity 4352
        "yq": torch.full((4352 * 2048,), -1, dtype=torch.int32, device=dev),
        "posq": torch.full((4096,), -1, dtype=torch.int32, device=dev),
    }
    # large M (WS): 256-row tiles, units of 2 K groups = codes 16 KB + scales 2 KB (8-bit) or 1.5 KB (6-bit planes,
    # used for the narrow chunks when every scale fits 6 bits)
    ws6 = bool(state["s6"])
    state["ws6"] = ws6
    w13c, w13s, w2c, w2s, w13q, w2q = [], [], [], [], [], []
    p1, p2 = _ws_perm_g1(I, dev), _ws_perm_g2(weights["w2"].shape[1], dev)
    for e in range(ls, ls + ne):
        a, b, c = _repack_ws(weights["w13"][e], weights["w13_sf"][e], p1, ws6)
        w13c.append(a); w13s.append(b); w13q.append(c)
        a, b, c = _repack_ws(weights["w2"][e], weights["w2_sf"][e], p2, ws6)
        w2c.append(a); w2s.append(b); w2q.append(c)
    # decode 1: W2 by K-slice, FP32 y accumulators (two, by call parity) and a monotonic call counter
    rows = _d1f_rows(dev)
    w2f, s2f = [], []
    for e in range(ls, ls + ne):
        a, b = _repack_d1f(weights["w2"][e], weights["w2_sf"][e], rows)
        w2f.append(a); s2f.append(b)
    state.update({"w2f": torch.stack(w2f), "s2f": torch.stack(s2f),
                  "y32": torch.zeros((2 * 8 * 4096,), dtype=torch.float32, device=dev),
                  "ctr": torch.zeros((2,), dtype=torch.int64, device=dev)})
    state.update({
        "w13c": _ws_units(torch.stack(w13c), torch.stack(w13s)), "w2c": _ws_units(torch.stack(w2c), torch.stack(w2s)),
        "w13c6": _ws_units(torch.stack(w13c), torch.stack(w13q)) if ws6 else torch.zeros((0,), dtype=torch.uint8, device=dev),
        "w2c6": _ws_units(torch.stack(w2c), torch.stack(w2q)) if ws6 else torch.zeros((0,), dtype=torch.uint8, device=dev),
        # stream-K partials and their per-CTA ready flags (zero between calls)
        "wsp1": torch.zeros((sms * 256 * WS_NMAX,), dtype=torch.float32, device=dev),
        "wsp2": torch.zeros((sms * 256 * WS_NMAX,), dtype=torch.float32, device=dev),
        "flags1": torch.zeros((sms,), dtype=torch.int32, device=dev),
        "flags2": torch.zeros((sms,), dtype=torch.int32, device=dev),
        # routing table (self-validating), then the GEMM1 -> GEMM2 chunk counters at word 8448
        "rtab_ws": torch.zeros((4 + 5 * 128 + 8 * MAXCH,), dtype=torch.int32, device=dev),
    })
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    assert cfg["local_start"] == state["ls"] and cfg["local_count"] == state["ne"]
    if data["hidden_states"].shape[0] > 512:
        # beyond the kernels' routing capacity (512 tokens = 4096 routes): tokens are independent, so run 512-token
        # slices one after another on the stream (each call leaves its device state reset for the next)
        M0 = data["hidden_states"].shape[0]
        outs = [kernel_fn({**data, "hidden_states": data["hidden_states"][i:i + 512], "topk_ids": data["topk_ids"][i:i + 512],
                           "topk_weights": data["topk_weights"][i:i + 512]}, state) for i in range(0, M0, 512)]
        return torch.cat(outs, dim=0)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].float().contiguous()
    M = x.shape[0]
    L = ids.numel()
    st = state
    if M == 1 and L == 8:
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=x.device)
        st["ext"].moe_d1f_forward(ids, x, tw, st["w13p"], st["s13p"], st["s13q"], int(st["s6"]), st["gs13"], st["w2f"], st["s2f"],
                                  st["gs2"], st["nw"], st["y32"], st["ctr"], out, st["ls"], st["ne"], st["sms"])
        return out
    if M > 64:
        lcap = (L + 263) // 8 * 8   # slots: each expert's range padded to a multiple of 8
        xs = torch.empty((64 * lcap * 64,), dtype=torch.bfloat16, device=x.device)
        inter = torch.empty((64 * lcap * 64,), dtype=torch.bfloat16, device=x.device)
        assert lcap <= 4352 and L <= 4096
        out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
        st["ext"].moe_forward_ws(ids, x, tw, st["w13c"], st["w13c6"], st["gs13"], st["w2c"], st["w2c6"], st["gs2"],
                                 st["nw"], xs, inter, st["yq"], st["posq"], out, st["ssq"], st["rtab_ws"],
                                 st["wsp1"], st["wsp2"], st["flags1"], st["flags2"], st["ls"], st["ne"], lcap, st["sms"],
                                 int(st["ws6"]))
        return out
    inter = torch.empty((L, 4096), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    st["ext"].moe_forward(ids, x, tw, st["w13p"], st["s13p"], st["s13q"], st["gs13"], st["w2p"], st["s2p"], st["s2q"],
                          st["gs2"], int(st["s6"]), st["nw"], inter, st["yq"], st["posq"], out, st["ssq"], st["done1"],
                          st["ls"], st["ne"], st["sms"])
    return out
