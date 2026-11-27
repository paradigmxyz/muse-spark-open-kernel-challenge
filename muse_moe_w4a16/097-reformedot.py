# okc: problem=muse_moe_w4a16
"""Routed NVFP4 experts run as CUDA kernels whose weights prepare() repacks into per-lane mma fragment order."""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor          # Holds uint8 [256, 2I, H/2] with gate rows [0, I) then up rows [I, 2I), packed as E2M1.
    w13_sf: torch.Tensor       # Holds float8_e4m3fn [256, 2I, H/16].
    w13_gs: torch.Tensor       # Holds float32 [256].
    w2: torch.Tensor           # Holds uint8 [256, H, I/2].
    w2_sf: torch.Tensor        # Holds float8_e4m3fn [256, H, I/16].
    w2_gs: torch.Tensor        # Holds float32 [256].
    post_norm_w: torch.Tensor  # Holds bfloat16 [H], the post-expert RMSNorm's weight, which the kernels apply as 1 + w.


class Config(TypedDict):
    bs: int           # Holds the token count M.
    d_hidden: int     # H = 4096 is the width at which the MoE block runs its experts.
    d_expert: int     # I = 4096 is the expert width.
    n_experts: int    # The model has 256 experts.
    local_start: int  # This GPU computes experts [local_start, local_start + local_count).
    local_count: int  # One GPU computes 32 experts under 8-way expert parallelism.
    top_k: int        # Each token routes to 8 experts.
    sharding: str     # The sharding value is "ep8".


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # Holds bfloat16 [M, H].
    topk_ids: torch.Tensor       # Holds int32 [M, 8] with global expert ids (0-255).
    topk_weights: torch.Tensor   # Holds float32 [M, 8].
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define TOP_K 8

// Verify blocks share this fixed table to avoid repeated scale conversion.
__device__ __align__(16) const uint32_t universal_scale_lut[256] = {SCALE_TABLE_VALUES};

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<uint32_t*>(&r);
}

// This turns positive normal E4M3 bytes 2P and 2P + 1 into two BF16 scale halves times 2^119.
template <int P>
__device__ __forceinline__ uint32_t eng_scale2(uint32_t sw) { return __byte_perm(sw, 0, P ? 0x4342 : 0x4140) * 16u + 0x77807780u; }

// ptxas folds these half broadcasts into HMUL2 operand selectors, so they add no instruction.
__device__ __forceinline__ uint32_t bf_lo2(uint32_t t) {
  const __nv_bfloat162 r = __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&t));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bf_hi2(uint32_t t) {
  const __nv_bfloat162 r = __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&t));
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void dq_word(uint32_t v, uint32_t s, uint32_t* out) {
  // A packed word holds four BF16 pairs of E2M1 codes (scaled by 2^-126): one in place, two rotated, one spread.
  constexpr uint32_t PAIR = 0x81C081C0u;
  out[0] = hmul2(v & PAIR, s);
  out[1] = hmul2(__funnelshift_r(v, v, 22) & PAIR, s);
  out[2] = hmul2(__funnelshift_r(v, v, 19) & PAIR, s);
  // One multiply by 2^2 + 2^7 + 2^12 moves the fourth pair's bits, because its three shifted copies never overlap.
  out[3] = hmul2(((v & 0x001B001Bu) * 0x1084u) & PAIR, s);
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src));
}

// These copies take a shared-memory address that the caller converts first.
__device__ __forceinline__ void cp_async16s(uint32_t d, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ void cp_async4s(uint32_t d, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src));
}

// Expert weights stream once per call, so evict_first keeps the dirty lines of earlier kernels in L2.
__device__ __forceinline__ void cp_async16w(uint32_t d, const void* src) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "l"(pol));
}

__device__ __forceinline__ void cp_async4w(uint32_t d, const void* src) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;\n" :: "r"(d), "l"(src), "l"(pol));
}

// Stores to this call's scratch buffers keep L2 evict_last, because a later stage of the same call reads them.
__device__ __forceinline__ uint64_t call_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void st_call(float* p, float v, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(p), "r"(__float_as_uint(v)), "l"(policy) : "memory");
}

__device__ __forceinline__ void st_call(__nv_bfloat16* p, __nv_bfloat16 v, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(p), "h"(__bfloat16_as_ushort(v)), "l"(policy) : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }

// Programmatic dependent launch lets a kernel wait for the previous kernel's results and lets the next kernel start early.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// Each fused block signals completion after its output stores.
__device__ __forceinline__ void signal_done(int* c) { asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(c) : "memory"); }

// Each fused block waits for the required producer count.
__device__ __forceinline__ void wait_done(const int* c, int need) {
  if (threadIdx.x == 0) {
    int v;
    // A complete count needs only this acquire load.
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
    if (v < need) {
      // One acquire load after the relaxed polls gives the acquire without a full fence.
      while (true) {
        __nanosleep(64);
        asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
        if (v >= need) break;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
    }
  }
  __syncthreads();
}

// Chain-written activations use the coherent L1 path, not the read-only path.
template <bool FUSED>
__device__ __forceinline__ uint4 ld_x(const uint4* p) { return __ldca(p); }

template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Writes meta = [n_items, n_lead, (expert, first, end) x max_items, route_tok, route_pos]; n_lead items precede full groups.
__global__ void route_kernel(const int* topk_ids, int routes, int local_start, int lc, int gt, int st,
                             int max_items, int* __restrict__ meta, const int* __restrict__ lsp) {
  auto lid = [&](int i) { return lsp ? (topk_ids[i] - *lsp) & 255 : topk_ids[i] - local_start; };
  pdl_wait();
  pdl_trigger();
  extern __shared__ int sm[];
  int* cnt = sm;
  int* base = sm + lc;
  int* items = meta + 2;
  int* route_tok = items + 3 * max_items;
  int* route_pos = route_tok + routes;
  for (int i = threadIdx.x; i <= max_items + routes / TOP_K; i += blockDim.x) route_pos[routes + i] = 0;
  for (int i = threadIdx.x; i < lc; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  // Each thread keeps four expert indices and four route ranks for the final pass.
  constexpr int RPT = 4;
  int le[RPT], rk[RPT];
#pragma unroll
  for (int k = 0; k < RPT; ++k) {
    const int i = threadIdx.x + k * blockDim.x;
    le[k] = i < routes ? lid(i) : -1;
    rk[k] = le[k] >= 0 && le[k] < lc ? atomicAdd(&cnt[le[k]], 1) : -1;
  }
  for (int i = threadIdx.x + RPT * blockDim.x; i < routes; i += blockDim.x) {
    const int e = lid(i);
    route_pos[i] = (e >= 0 && e < lc) ? atomicAdd(&cnt[e], 1) : -1;
  }
  __syncthreads();
  // The first warp scans token and item counts of 32 experts at a time to find each expert's offsets.
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    // Engine 64-token groups move a last group of at most 32 tokens into the lead items.
    auto has_rem = [&](int c) { return gt == 64 && c > st && c % 64 > 0 && c % 64 <= 32; };
    // A first pass counts the experts of at most st tokens, whose single items go before all other items.
    int n_small = 0, n_short = 0, n_rem = 0, n_rw = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int c = e0 + lane < lc ? cnt[e0 + lane] : 0;
      n_small += __popc(__ballot_sync(0xffffffffu, c > 0 && c <= st));
      n_short += __popc(__ballot_sync(0xffffffffu, c > 0 && c <= min(st, 8)));
      n_rem += __popc(__ballot_sync(0xffffffffu, has_rem(c)));
      n_rw += __popc(__ballot_sync(0xffffffffu, has_rem(c) && c % 64 > 8));
    }
    // Engine lead items alternate 9-32-token and 1-8-token items in the backward visit, so wide units share byte-bound rounds.
    auto lead_at = [&](int k, int cls, int rank) {
      if (gt != 64) return k;
      const int n0 = n_small - n_short + n_rw, n1 = n_small + n_rem - n0, r = (cls ? n1 : n0) - 1 - rank, m = min(n0, n1);
      return n0 + n1 - 1 - (r < m ? 2 * r + cls : m + r);
    };
    int n = 0, n_s = 0, n_l = 0, n_r = 0, n_rwr = 0, o = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane, c = e < lc ? cnt[e] : 0, small = c > 0 && c <= st, rem = has_rem(c);
      const int ni = small ? 0 : (c + gt - 1) / gt - rem;
      const unsigned sb = __ballot_sync(0xffffffffu, small), sl = __ballot_sync(0xffffffffu, small && c > 8);
      const unsigned rb = __ballot_sync(0xffffffffu, rem), rwb = __ballot_sync(0xffffffffu, rem && c % 64 > 8);
      int cs = c, ns = ni;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int ct = __shfl_up_sync(0xffffffffu, cs, d), nt = __shfl_up_sync(0xffffffffu, ns, d);
        if (lane >= d) {
          cs += ct;
          ns += nt;
        }
      }
      const int ob = o + cs - c, nb = n_small + n_rem + n + ns - ni;
      if (e < lc) base[e] = ob;
      if (rem) {
        const unsigned lower = (1u << lane) - 1;
        const int wide = c % 64 > 8;
        const int k = lead_at(n_small + n_r + __popc(rb & lower), !wide,
                              wide ? n_small - n_short + n_rwr + __popc(rwb & lower) : n_short + n_r - n_rwr + __popc(rb & ~rwb & lower));
        items[3 * k] = e;
        items[3 * k + 1] = ob + ni * gt;
        items[3 * k + 2] = ob + c;
      }
      if (small) {
        // Items of up to 8 tokens come first, so the reverse engine visit runs the 9-32-token items earlier.
        const unsigned lower = (1u << lane) - 1;
        const int k0 = c > 8 ? n_short + n_l + __popc(sl & lower) : n_s + __popc(sb & ~sl & lower);
        const int k = lead_at(k0, c <= 8, c > 8 ? k0 - n_short : k0);
        items[3 * k] = e;
        items[3 * k + 1] = ob;
        items[3 * k + 2] = ob + c;
      }
      n_s += __popc(sb & ~sl);
      n_l += __popc(sl);
      n_r += __popc(rb);
      n_rwr += __popc(rwb);
      for (int k = 0; k < ni; ++k) {
        items[3 * (nb + k)] = e;
        items[3 * (nb + k) + 1] = ob + k * gt;
        items[3 * (nb + k) + 2] = ob + min((k + 1) * gt, c);
      }
      o += __shfl_sync(0xffffffffu, cs, 31);
      n += __shfl_sync(0xffffffffu, ns, 31);
    }
    if (lane == 0) {
      meta[0] = n_small + n_rem + n;
      meta[1] = n_small + n_rem;
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < RPT; ++k) {
    const int i = threadIdx.x + k * blockDim.x;
    if (i < routes) {
      const int p = rk[k] >= 0 ? base[le[k]] + rk[k] : -1;
      route_pos[i] = p;
      if (p >= 0) route_tok[p] = i / TOP_K;
    }
  }
  for (int i = threadIdx.x + RPT * blockDim.x; i < routes; i += blockDim.x) {
    const int rank = route_pos[i];
    if (rank >= 0) {
      const int p = base[lid(i)] + rank;
      route_pos[i] = p;
      route_tok[p] = i / TOP_K;
    }
  }
}

__device__ __forceinline__ void dq_chunk(uint4 w, uint32_t s_lo, uint32_t s_hi, uint32_t (*a)[4]) {
  // This holds A fragments of four mma k-steps for rows r and r + 8 of a lane's 64-column chunk.
  uint32_t d[4][4];
  dq_word(w.x, s_lo, d[0]);
  dq_word(w.y, s_lo, d[1]);
  dq_word(w.z, s_hi, d[2]);
  dq_word(w.w, s_hi, d[3]);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int h = s >> 1, pp = (s & 1) * 2;
    a[s][0] = d[h][pp];
    a[s][2] = d[h][pp + 1];
    a[s][1] = d[2 + h][pp];
    a[s][3] = d[2 + h][pp + 1];
  }
}

template <int T>
__device__ __forceinline__ void mma_chunk(float (*acc)[4], uint4 w, uint32_t s_lo, uint32_t s_hi,
                                          const uint4 (*xv)[2], int nt) {
  uint32_t d[4][4];
  dq_word(w.x, s_lo, d[0]);
  dq_word(w.y, s_lo, d[1]);
  dq_word(w.z, s_hi, d[2]);
  dq_word(w.w, s_hi, d[3]);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int h = s >> 1, pp = (s & 1) * 2;
    const uint32_t a0 = d[h][pp], a2 = d[h][pp + 1], a1 = d[2 + h][pp], a3 = d[2 + h][pp + 1];
#pragma unroll
    for (int n = 0; n < T; ++n) {
      if (T == 1 || n < nt) {
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[n][h]);
        mma_bf16(acc[n], a0, a1, a2, a3, xw[pp], xw[pp + 1]);
      }
    }
  }
}

constexpr int U = 2;                          // Each pipeline stage holds this many 64-column chunks.
constexpr int STAGE = 2 * U * 32 * 16 + 2 * 32 * 4;  // One warp's stage holds weights [rowgroup][chunk][lane] x 16 B, then scales [rowgroup][lane] x 4 B.

template <int WN, int WK, int T, int NS, int P>
constexpr int gemm_smem() {
  return WN * WK * NS * P * STAGE + 256 * 4 + (WK > 1 ? (WK - 1) * WN * 2 * P * T * 4 * 32 * 4 : 0);
}

// This returns field pair i of words a and x as two BF16 scales times 2^119.
__device__ __forceinline__ uint32_t scale6x2(uint32_t a, uint32_t x, int i) {
  // Each field holds scale byte minus 64, so field f at bit 4 plus 0x7B80 gives the BF16 bits.
  return (i == 0 ? a & 0x03F003F0u : i == 1 ? (a & 0xFC00FC00u) >> 6 : i == 2 ? (x & 0x003F003Fu) << 4
                                                                          : (x & 0x0FC00FC0u) >> 2) + 0x7B807B80u;
}

// Each warp streams 2P row groups and a K slice through a private cp.async ring.
template <int MODE, int WN, int WK, int T, int NS, int P, bool FUSED, bool REC = false, bool SC6 = false, bool ONEP = false>
__device__ __forceinline__ void gemm_body(
    unsigned bid, const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc, const float* __restrict__ gscale,
    const __nv_bfloat16* xin, const int* meta, void* __restrict__ out, int G, int K, int tiles,
    int local_start, int n_out, int up_rg, const int* direct_ids, int lc, int max_items, int split,
    const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part, int* cnt, int need) {
  static_assert(WN == 1 && P == 1, "the weight layout holds the block's two row groups as one pair");
  constexpr int NT = WN * WK * 32;
  constexpr int R = 2 * P;          // Each warp has this many row groups.
  constexpr int WS = P * STAGE;     // One warp's stage holds weights [row group][chunk][lane] x 16 B, then scales [row group][lane] x 4 B.
  extern __shared__ __align__(16) uint8_t smem[];
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + WN * WK * NS * WS);
  float* red = reinterpret_cast<float*>(lut + 256);

  const int tile = bid % tiles;
  // Routing in this call writes both meta and direct_ids.
  if constexpr (!FUSED) pdl_wait();
  // With direct_ids (one token), route j is item j and row j of intermediate buffers, so no routing kernel runs.
  int e, t0, t1, item;
  const int* route_tok = nullptr;
  if (direct_ids) {
    item = bid / tiles;
    e = direct_ids[item];
    if (e - local_start < 0 || e - local_start >= lc) {
      return;
    }
    t0 = item;
    t1 = item + 1;
  } else {
    item = (split == 2 ? meta[1] : 0) + bid / tiles;
    if (item >= meta[split & 1]) {
      return;
    }
    const int* it = meta + 2 + 3 * item;
    e = it[0] + local_start;
    t0 = it[1];
    t1 = it[2];
    route_tok = meta + 2 + 3 * max_items;
  }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int wn = warp % WN, wk = warp / WN;
  // MODE 1 takes gate row groups [0, P) and up groups [P, 2P), and MODE 2 takes 2P W2 groups.
  int rg[R];
#pragma unroll
  for (int j = 0; j < R; ++j)
    rg[j] = MODE == 1 ? (tile * WN + wn) * P + (j % P) + (j < P ? 0 : up_rg) : (tile * WN + wn) * R + j;
  const int C = K / 64, cpw = C / WK, ng = cpw / U, c_begin = wk * cpw;
  // A record holds a stage's codes then scales, and an SC6 pair holds both stages' 6-bit scales then codes.
  constexpr int RW = R * U * 128 + (SC6 ? 48 : R * 32), CS = REC ? 32 : R * 32;
  constexpr int WSTEP = REC ? (SC6 ? 2 : 1) * RW / 4 : U * R * 32, SSTEP = REC ? (SC6 ? 2 : 1) * RW : R * 32;
  // Under ONEP, row group j copies from a fixed offset of wp[0], so wp[1] is never used.
  const uint4* wp[ONEP ? 1 : R];
  const uint32_t* sp[R];
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const size_t pb = (size_t)e * (G / 2) + tile;
    const uint4* rec = wq + (pb * (C / 2) + c_begin / 2) * (RW / 4);
    if (!ONEP || j == 0)
      wp[j] = REC ? rec + (SC6 ? 24 : 0) + j * U * 32 + lane : wq + (pb * C * R + c_begin * R + j) * 32 + lane;
    sp[j] = REC ? reinterpret_cast<const uint32_t*>(rec) + (SC6 ? (j ? 32 + lane / 2 : lane) : R * U * 128 + j * 32 + lane)
                : wsc + (pb * (C / 2) * R + (c_begin / 2) * R + j) * 32 + lane;
  }
  uint8_t* ring = smem + warp * NS * WS;
  const int r = lane / 4, q = lane % 4;
  const int nt = T == 1 ? 1 : (t1 - t0 + 7) / 8;

  const __nv_bfloat16* xrow[T];
#pragma unroll
  for (int n = 0; n < T; ++n) {
    const int p = t0 + n * 8 + r;
    // Lanes past the item's last token read its last token, whose products land in output columns nobody stores.
    const int pc = min(p, t1 - 1);
    xrow[n] = xin + (size_t)(MODE == 1 ? (direct_ids ? 0 : route_tok[pc]) : pc) * K + c_begin * 64 + q * 16;
  }

  // Compile-time ring slots and per-stage pointer steps keep address math out of the loop.
  const uint32_t ring_s = static_cast<uint32_t>(__cvta_generic_to_shared(ring)) + lane * 16;
  int left = ng;
  auto issue = [&](int slot) {
    if (left > 0) {
#pragma unroll
      for (int j = 0; j < R; ++j) {
        // Under SC6, slot parity equals stage parity, so odd stages read the second half of their stage pair.
#pragma unroll
        for (int u = 0; u < U; ++u)
          cp_async16w(ring_s + slot * WS + (j * U + u) * 512,
                      (ONEP ? wp[0] + j * (REC ? U * 32 : 32) : wp[ONEP ? 0 : j]) + u * CS + (SC6 && slot ? R * U * 32 : 0));
        // Under SC6 each lane copies its pair's high word into its own shared word, so lanes never share a word.
        cp_async4w(ring_s - lane * 12 + slot * WS + R * U * 512 + j * 128, sp[j] + (SC6 && slot ? 48 : 0));
      }
    }
    // Pointer steps run without the stage guard, because a pointer past the last stage is never read.
#pragma unroll
    for (int j = 0; j < R; ++j) {
      if (!SC6 || slot == NS - 1) {
        if (!ONEP) wp[ONEP ? 0 : j] += WSTEP;
        sp[j] += SSTEP;
      }
    }
    if (ONEP && (!SC6 || slot == NS - 1)) wp[0] += WSTEP;
    --left;
    cp_async_commit();
  };

  float acc[R][T][4];
#pragma unroll
  for (int i = 0; i < R; ++i)
#pragma unroll
    for (int n = 0; n < T; ++n)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][n][j] = 0.f;

  // Each stage's activations load during the stage before, so their L2 latency never follows the copy wait.
  uint4 xa[U][T][2];
  auto load_x = [&](int u, int ahead) {
#pragma unroll
    for (int n = 0; n < T; ++n) {
      if (T == 1 || n < nt) {
        const uint4* src = reinterpret_cast<const uint4*>(xrow[n] + ahead * U * 64 + u * 64);
        xa[u][n][0] = ld_x<FUSED && MODE == 2>(src);
        xa[u][n][1] = ld_x<FUSED && MODE == 2>(src + 1);
      }
    }
  };
  auto compute = [&](int slot, bool more) {
    cp_async_wait<NS - 2>();
    issue((slot + NS - 1) % NS);
    const uint8_t* st = ring + slot * WS;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(st + R * U * 32 * 16);
    const uint4* ws = reinterpret_cast<const uint4*>(st);
    // This byte permute takes the lane's half of its shared word and the two spare nibbles of fa.
    const uint32_t fa = SC6 ? sc[lane] : 0u, fx = SC6 ? __byte_perm(fa, sc[32 + lane], 0x2504u + 0x202u * (lane & 1)) : 0u;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint4 (&xv)[T][2] = xa[u];
      // The code dequantizes all row groups first so that consecutive mma instructions use independent accumulators.
      uint32_t a[R][4][4];
#pragma unroll
      for (int j = 0; j < R; ++j) {
        uint32_t s_lo, s_hi;
        if constexpr (SC6) {
          const uint32_t s2 = scale6x2(fa, fx, j + 2 * u);
          s_lo = bf_lo2(s2);
          s_hi = bf_hi2(s2);
        } else {
          const uint32_t sv = sc[j * 32 + lane] >> (16 * u);
          s_lo = lut[sv & 0xff];
          s_hi = lut[(sv >> 8) & 0xff];
        }
        dq_chunk(ws[(j * U + u) * 32 + lane], s_lo, s_hi, a[j]);
      }
#pragma unroll
      for (int n = 0; n < T; ++n) {
        if (T > 1 && n >= nt) continue;
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(xv[n]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int h = k >> 1, pp = (k & 1) * 2;
#pragma unroll
          for (int j = 0; j < R; ++j)
            mma_bf16(acc[j][n], a[j][k][0], a[j][k][1], a[j][k][2], a[j][k][3], xw[4 * h + pp], xw[4 * h + pp + 1]);
        }
      }
      if (more) load_x(u, 1);
    }
  };

#pragma unroll
  for (int g = 0; g < NS - 1; ++g) issue(g);
  // The code builds the table while the first weights are in flight.
  for (int i = threadIdx.x; i < 256; i += NT) {
    __nv_fp8_e4m3 f;
    f.__x = static_cast<__nv_fp8_storage_t>(i);
    // This is the block scale times 2^119, so A = E2M1 * scale * 2^-7 stays in BF16's normal range.
    __nv_bfloat16 b = __float2bfloat16(static_cast<float>(f) * 6.646139978924579e35f);
    uint32_t u = *reinterpret_cast<uint16_t*>(&b);
    lut[i] = u | (u << 16);
  }
  __syncthreads();
  // The norm weights of this block's rows load before the main loop, so the epilogue does not wait for them.
  float nw1[R][2];
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int half = 0; half < 2; ++half)
      nw1[j][half] = MODE == 2 && ss_part ? 1.f + __bfloat162float(norm_w[rg[j] * 16 + r + half * 8]) : 0.f;
  if (MODE == 2 && FUSED) wait_done(cnt + item, need);
#pragma unroll
  for (int u = 0; u < U; ++u) load_x(u, 0);
  for (int g = 0; g < ng; g += NS) {
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      if (g + s < ng) {
        compute(s, g + s + 1 < ng);
#pragma unroll
        for (int n = 0; n < T; ++n) xrow[n] += U * 64;
      }
    }
  }
  pdl_trigger();

  if (WK > 1) {
    constexpr int PER = R * T * 4;
    if (wk > 0) {
      float* dst = red + ((wk - 1) * WN + wn) * PER * 32;
#pragma unroll
      for (int i = 0; i < R; ++i)
#pragma unroll
        for (int n = 0; n < T; ++n)
#pragma unroll
          for (int j = 0; j < 4; ++j) dst[((i * T + n) * 4 + j) * 32 + lane] = acc[i][n][j];
    }
    __syncthreads();
    if (wk > 0) return;
#pragma unroll
    for (int kk = 1; kk < WK; ++kk) {
      const float* src = red + ((kk - 1) * WN + wn) * PER * 32;
#pragma unroll
      for (int i = 0; i < R; ++i)
#pragma unroll
        for (int n = 0; n < T; ++n)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[i][n][j] += src[((i * T + n) * 4 + j) * 32 + lane];
    }
  }

  const float s_out = gscale[e] * 128.0f;
  const uint64_t policy = call_policy();
  // MODE 2 sums each token's squares of y * (1 + w) over this block's rows, for the final norm.
  float sq[T][2] = {};
#pragma unroll
  for (int n = 0; n < T; ++n) {
    if (n >= nt) continue;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = t0 + n * 8 + 2 * q + j;
        if (pos >= t1) continue;
#pragma unroll
        for (int i = 0; i < P; ++i) {
          if (MODE == 1) {
            const float gt = acc[i][n][half * 2 + j] * s_out, v = acc[P + i][n][half * 2 + j] * s_out;
            st_call(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)pos * n_out + rg[i] * 16 + r + half * 8,
                    __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * v), policy);
          } else {
            float* y = reinterpret_cast<float*>(out) + (size_t)pos * n_out + r + half * 8;
            const float v0 = acc[2 * i][n][half * 2 + j] * s_out, v1 = acc[2 * i + 1][n][half * 2 + j] * s_out;
            st_call(y + rg[2 * i] * 16, v0, policy);
            st_call(y + rg[2 * i + 1] * 16, v1, policy);
            if (ss_part) {
              const float n0 = v0 * nw1[2 * i][half], n1 = v1 * nw1[2 * i + 1][half];
              sq[n][j] += n0 * n0 + n1 * n1;
            }
          }
        }
      }
    }
  }
  if (MODE == 2 && ss_part) {
#pragma unroll
    for (int n = 0; n < T; ++n) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float v = sq[n][j];
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int pos = t0 + n * 8 + 2 * q + j;
        if (r == 0 && n < nt && pos < t1) st_call(ss_part + (size_t)pos * tiles + tile, v, policy);
      }
    }
  }
  // The output warp orders its stores before the completion signal.
  if (FUSED) {
    __syncwarp();
    if (MODE == 1 && threadIdx.x == 0) signal_done(cnt + item);
    // Each output tile signals completion for every token that it writes.
    if (MODE == 2 && lane < t1 - t0) signal_done(cnt + max_items + route_tok[t0 + lane]);
  }
}

template <int MODE, int WN, int WK, int T, int NS, int P, int MINB>
__global__ void __launch_bounds__(WN * WK * 32, MINB)
gemm_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc, const float* __restrict__ gscale,
            const __nv_bfloat16* xin, const int* meta, void* __restrict__ out,
            int G, int K, int tiles, int local_start, int n_out, int up_rg, const int* direct_ids, int lc,
            int max_items, int split, const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part) {
  gemm_body<MODE, WN, WK, T, NS, P, false>(blockIdx.x, wq, wsc, gscale, xin, meta, out, G, K, tiles, local_start, n_out,
                                           up_rg, direct_ids, lc, max_items, split, norm_w, ss_part, nullptr, 0);
}


// Each final block waits for complete expert outputs before it combines routes.
__device__ __forceinline__ void fused_final(int fb, const float* y, const int* route_pos,
                                            const float* topk_w, const __nv_bfloat16* __restrict__ norm_w,
                                            __nv_bfloat16* __restrict__ out, int H, const float* ss_part,
                                            int parts, const int* tok_cnt, float* scale, float4* stage) {
  const int per = H / 1024, t = fb / per, i = ((fb % per) * 128 + threadIdx.x) * 8;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int pos[TOP_K], n_loc = 0;
#pragma unroll
  for (int j = 0; j < TOP_K; ++j) {
    pos[j] = route_pos[t * TOP_K + j];
    n_loc += pos[j] >= 0;
  }
  float wp1[8];
  const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + i);
#pragma unroll
  for (int k = 0; k < 8; ++k) wp1[k] = 1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&nw)[k]);
  const int j0 = 2 * warp, j1 = j0 + 1, p0 = pos[j0], p1 = pos[j1];
  const float w0 = topk_w[t * TOP_K + j0], w1 = topk_w[t * TOP_K + j1];
  wait_done(tok_cnt + t, n_loc * parts);
  // The first 4 local routes' y vectors copy into free ring memory during the partial-sum reduction.
  for (int j = 0, r = 0; j < TOP_K; ++j) {
    if (pos[j] < 0) continue;
    if (r < 4) {
      const float4* src = reinterpret_cast<const float4*>(y + (size_t)pos[j] * H + i);
      cp_async16(stage + (r * 128 + threadIdx.x) * 2, src);
      cp_async16(stage + (r * 128 + threadIdx.x) * 2 + 1, src + 1);
    }
    ++r;
  }
  cp_async_commit();
  // Each warp adds its two routes' partial sums in a fixed order, reading four adjacent partials per lane.
  float s0 = 0.f, s1 = 0.f;
  for (int k = 4 * lane; k < parts; k += 128) {
    if (p0 >= 0) {
      const float4 a = __ldcg(reinterpret_cast<const float4*>(ss_part + (size_t)p0 * parts + k));
      s0 += (a.x + a.y) + (a.z + a.w);
    }
    if (p1 >= 0) {
      const float4 b = __ldcg(reinterpret_cast<const float4*>(ss_part + (size_t)p1 * parts + k));
      s1 += (b.x + b.y) + (b.z + b.w);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
  }
  if (lane == 0) {
    scale[j0] = w0 * rsqrtf(s0 / H + 1e-8f);
    scale[j1] = w1 * rsqrtf(s1 / H + 1e-8f);
  }
  cp_async_wait<0>();
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int r = 0;
#pragma unroll
  for (int j = 0; j < TOP_K; ++j) {
    if (pos[j] < 0) continue;
    // Each thread reads back only its own copies, so its copy wait orders these reads.
    const float4* src = r < 4 ? stage + (r * 128 + threadIdx.x) * 2
                              : reinterpret_cast<const float4*>(y + (size_t)pos[j] * H + i);
    const float4 u0 = r < 4 ? src[0] : __ldca(src), u1 = r < 4 ? src[1] : __ldca(src + 1);
    ++r;
    const float v[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] += scale[j] * v[k] * wp1[k];
  }
  __align__(16) __nv_bfloat16 o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(acc[k]);
  *reinterpret_cast<uint4*>(out + (size_t)t * H + i) = *reinterpret_cast<uint4*>(o);
}

// One launch runs expert input multiplication, output multiplication, and final combination in dependency order.
template <int WN, int WK, int T, int NS, int P, int MINB, bool LOOP, bool SC6>
__global__ void __launch_bounds__(WN * WK * 32, MINB)
fused_kernel(const uint4* __restrict__ w1, const uint32_t* __restrict__ s1, const float* __restrict__ g1,
             const uint4* __restrict__ w2, const uint32_t* __restrict__ s2, const float* __restrict__ g2,
             const __nv_bfloat16* x, __nv_bfloat16* inter, float* y, const int* meta,
             int G1, int G2, int H, int I, int local_start, int lc, int max_items,
             const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part, int* ticket, int* cnt,
             const float* topk_w, __nv_bfloat16* __restrict__ out, int M, int routes, int cap, int resident) {
  static_assert(WN * WK == 4, "the final blocks need four warps");
  pdl_wait();
  const int n = meta[0];
  const int tiles1 = (G1 / 2) / (WN * P), tiles2 = G2 / (2 * P * WN), work = n * (tiles1 + tiles2);
  const int all = work + M * (H / 1024);
  // A looping side launch runs only the calls whose tickets exceed the grid cap.
  if (LOOP ? all <= cap : all > cap || blockIdx.x >= all) return;
  // First-wave blocks wait 0-2 steps of 3 us, or 2 us from three ticket waves, so the waves end apart.
  if (!LOOP && blockIdx.x < resident && blockIdx.x % 3 > 0 && all >= 2 * resident) {
    const uint64_t delay = static_cast<uint64_t>(blockIdx.x % 3) * (all >= 3 * resident ? 2000 : 3000);
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(256);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < delay);
  }
  // The ticket and route scales share the reduction area to preserve the activation ring position.
  extern __shared__ __align__(16) uint8_t smem[];
  int* slot = reinterpret_cast<int*>(smem + WN * WK * NS * P * STAGE + 256 * 4);
  do {
    // The previous unit's threads must finish with the shared slot before the next ticket overwrites it.
    if (LOOP) __syncthreads();
    // Tickets follow block start order so waiting blocks cannot prevent required producer blocks from starting.
    if (threadIdx.x == 0) *slot = atomicAdd(ticket, 1);
    __syncthreads();
    const int vb = *slot;
    if (LOOP && vb >= all) return;
    if (vb < n * tiles1)
      gemm_body<1, WN, WK, T, NS, P, true, true, SC6, MINB == 6>(vb, w1, s1, g1, x, meta, inter, G1, H, tiles1, local_start, I, G1 / 2,
                                                      nullptr, lc, max_items, 0, nullptr, nullptr, cnt, 0);
    else if (vb < work)
      gemm_body<2, WN, WK, T, NS, P, true, true, SC6, MINB == 6>(vb - n * tiles1, w2, s2, g2, inter, meta, y, G2, I, tiles2, local_start,
                                                      H, G2 / 2, nullptr, lc, max_items, 0, norm_w, ss_part, cnt, tiles1);
    else
      fused_final(vb - work, y, meta + 2 + 3 * max_items + routes, topk_w, norm_w, out, H, ss_part, tiles2,
                  cnt + max_items, reinterpret_cast<float*>(slot), reinterpret_cast<float4*>(smem));
  } while (LOOP);
}

template <int MODE, int MINB, bool NS = false>
__global__ void __launch_bounds__(128, MINB)
gemm_direct_half_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc,
                 const float* __restrict__ gscale, const __nv_bfloat16* xin,
                 const int* direct_ids, void* __restrict__ out, int local_start, int lc,
                 const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part, int wave) {
  constexpr int K = 4096, C = 64, cpw = 16, ng = 8, WS = 1152, tiles = MODE == 1 ? 512 : 256;
  extern __shared__ __align__(16) uint8_t smem[];
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + 8 * WS);
  // With normal scales the LUT space is free, so 12 blocks per SM still fit the per-warp activation copies.
  float* red = NS ? reinterpret_cast<float*>(smem + 8 * WS) : reinterpret_cast<float*>(lut + 256);
  int vb = blockIdx.x, item = vb / tiles;
  int e;
  if constexpr (MODE == 2) {
    const int l8 = threadIdx.x % 32;
    const int id8 = l8 < TOP_K ? direct_ids[l8] : -1;
    const unsigned live = __ballot_sync(0xffffffffu, l8 < TOP_K && id8 - local_start >= 0 && id8 - local_start < lc);
    // Routes at positions 6 and 7 start behind empty blocks, so they move into the highest empty groups below 6.
    const unsigned late = live & 0xC0u, free6 = ~live & 0x3Fu;
    if (late != 0 && __popc(live) <= 6) {
      if (item >= 6) {
        pdl_wait();
        return;
      }
      if (free6 >> item & 1u) {
        const int j = __popc(free6 >> (item + 1));
        if (j >= __popc(late)) {
          pdl_wait();
          return;
        }
        item = __fns(late, 0, j + 1);
      }
    }
    e = __shfl_sync(0xffffffffu, id8, item);
  } else {
    // Two 16-byte loads fetch the eight route ids, so each warp sends two requests into the busy SM queue.
    const int4 i0 = reinterpret_cast<const int4*>(direct_ids)[0], i1 = reinterpret_cast<const int4*>(direct_ids)[1];
    const int ids[TOP_K] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
    unsigned lv = 0;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      lv |= static_cast<unsigned>(ids[k] - local_start >= 0 && ids[k] - local_start < lc) << k;
    }
    const int n = tiles * __popc(lv), t = vb - (wave - n);
    // At two or fewer routes, live items take the last first-wave blocks, because the first blocks crowd a few SMs.
    if (n <= 2 * tiles && 3 * n <= 2 * wave)
      vb = t >= 0 && vb < wave ? (t >= tiles ? 31 - __clz(lv) : __ffs(lv) - 1) * tiles + t % tiles : TOP_K * tiles;
    item = vb / tiles;
    e = -1;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) e = k == item ? ids[k] : e;
  }
  if (e - local_start < 0 || e - local_start >= lc) {
    pdl_wait();
    return;
  }
  const int tile = vb % tiles;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, q = lane % 4;
  const int c_begin = warp * cpw;
  const __nv_bfloat16* xrow = xin + static_cast<size_t>(MODE == 1 ? 0 : item) * K + c_begin * 64 + q * 16;
  const size_t pb = static_cast<size_t>(e) * tiles + tile;
  const uint4* wp = wq + (pb * C + c_begin) * 32 + lane;
  const uint32_t* sp = wsc + (pb * (C / 2) + c_begin / 2) * 32 + lane;
  uint8_t* ring = smem + warp * 2 * WS;
  const uint32_t ring_s = static_cast<uint32_t>(__cvta_generic_to_shared(ring)) + lane * 16;
  int left = ng;
  auto issue = [&](int slot) {
    if (left > 0) {
#pragma unroll
      for (int u = 0; u < U; ++u) cp_async16w(ring_s + slot * WS + u * 512, wp + u * 32);
      cp_async4w(ring_s - lane * 12 + slot * WS + U * 512, sp);
      wp += U * 32;
      sp += 32;
      --left;
    }
    cp_async_commit();
  };
  float acc[4] = {};
  uint4* xs = reinterpret_cast<uint4*>(smem + 8 * WS + 3 * 2 * 32 * 4) + warp * 128;
  const uint4* xsp = xs + q * 2;
  auto compute = [&](int slot) {
    cp_async_wait<0>();
    issue(slot ^ 1);
    const uint8_t* st = ring + slot * WS;
    const uint32_t sv = reinterpret_cast<const uint32_t*>(st + U * 512)[lane];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint4* src = NS ? xsp + u * 8 : reinterpret_cast<const uint4*>(xrow + u * 64);
      const uint4 xv[2] = {NS ? src[0] : __ldca(src), NS ? src[1] : __ldca(src + 1)};
      uint32_t a[4][4];
      if constexpr (NS) {
        const uint32_t t = u ? eng_scale2<1>(sv) : eng_scale2<0>(sv);
        dq_chunk(reinterpret_cast<const uint4*>(st)[u * 32 + lane], bf_lo2(t), bf_hi2(t), a);
      } else {
        const uint32_t sc = sv >> (16 * u);
        dq_chunk(reinterpret_cast<const uint4*>(st)[u * 32 + lane], lut[sc & 0xff], lut[(sc >> 8) & 0xff], a);
      }
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(xv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int h = k >> 1, pp = (k & 1) * 2;
        mma_bf16(acc, a[k][0], a[k][1], a[k][2], a[k][3], xw[4 * h + pp], xw[4 * h + pp + 1]);
      }
    }
    xrow += U * 64;
    xsp += U * 8;
  };
  issue(0);
  if constexpr (!NS) {
    for (int i = threadIdx.x; i < 256; i += 128) {
      __nv_fp8_e4m3 f;
      f.__x = static_cast<__nv_fp8_storage_t>(i);
      __nv_bfloat16 b = __float2bfloat16(static_cast<float>(f) * 6.646139978924579e35f);
      const uint32_t v = *reinterpret_cast<uint16_t*>(&b);
      lut[i] = v | (v << 16);
    }
    __syncthreads();
  }
  float nw[2];
#pragma unroll
  for (int half = 0; half < 2; ++half)
    nw[half] = MODE == 2 ? 1.f + __bfloat162float(norm_w[tile * 16 + r + half * 8]) : 0.f;
  // Only the gate/up output that compute reads needs this wait, because direct_ids is a graph input.
  pdl_wait();
  if constexpr (NS) {
    // Each warp copies its 2 KB activation quarter once, so no stage waits for an L2 activation load.
    const uint4* xq = reinterpret_cast<const uint4*>(xin + static_cast<size_t>(MODE == 1 ? 0 : item) * K + c_begin * 64);
    uint4 t4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) t4[i] = __ldca(xq + lane + 32 * i);
#pragma unroll
    for (int i = 0; i < 4; ++i) xs[lane + 32 * i] = t4[i];
    __syncwarp();
  }
  // A full unroll folds the pointer steps and copy guards into constants; the LUT form would spill.
#pragma unroll (NS ? ng / 2 : 1)
  for (int g = 0; g < ng; g += 2) {
    // The down GEMM triggers the final kernel halfway, so its launch overlaps the second half of this loop.
    if (MODE == 2 && g == ng / 2) pdl_trigger();
    compute(0);
    compute(1);
  }
  if (MODE == 1) pdl_trigger();
  if (warp > 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) red[((warp - 1) * 2 + j) * 32 + lane] = acc[2 * j];
  }
  __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int w = 1; w < 4; ++w)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[2 * j] += red[((w - 1) * 2 + j) * 32 + lane];
  const float scale = gscale[e] * 128.f;
  if constexpr (MODE == 1) {
    if (q == 0) {
      const float gate = acc[0] * scale, up = acc[2] * scale;
      reinterpret_cast<__nv_bfloat16*>(out)[static_cast<size_t>(item) * K + tile * 8 + r] =
          __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
    }
  } else {
    const float v0 = acc[0] * scale, v1 = acc[2] * scale;
    if (q == 0) {
      float* y = reinterpret_cast<float*>(out) + static_cast<size_t>(item) * K + tile * 16 + r;
      y[0] = v0;
      y[8] = v1;
    }
    const float n0 = v0 * nw[0], n1 = v1 * nw[1];
    float square = n0 * n0 + n1 * n1;
#pragma unroll
    for (int offset = 4; offset < 32; offset <<= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
    if (lane == 0) ss_part[static_cast<size_t>(item) * tiles + tile] = square;
  }
}

__device__ __forceinline__ uint64_t smem_desc(const void* p, int lbo, int sbo) {
  // This builds a no-swizzle K-major matrix descriptor from start address, leading (K) and stride (N) byte offsets in 16-byte units.
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)((lbo & 0x3FFFF) >> 4) << 16) | ((uint64_t)((sbo & 0x3FFFF) >> 4) << 32);
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

WGMMA_DEFS

// This holds the main loop and epilogue of gemm_wg_kernel at wgmma width N, with NMAX sizing the shared activation buffers.
template <int MODE, int N, int NMAX, int NS, int MINB, bool NORMAL_SCALES = false>
__device__ __forceinline__ void wg_body(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc,
                                        const float* __restrict__ gscale, const __nv_bfloat16* xin,
                                        const int* route_tok, void* __restrict__ out, int G, int K, int e,
                                        int t0, int t1, int n_out, int rg0, int rg1, uint8_t* smem, const uint32_t* lut,
                                        const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part) {
  constexpr int XST = U * 8 * N * 16;  // One stage of activations holds [chunk][8-column block][token] x 16 bytes.
  constexpr int XPER = 8 * N / 128;    // Each thread loads this many 16-byte activation segments per chunk.
  uint8_t* xs = smem;
  uint8_t* rings = smem + 2 * U * 8 * NMAX * 16;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int C = K / 64, ng = C / U;
  // This code finds the warp's row-group pair in the shared weight layout.
  const size_t pb = (size_t)e * (G / 2) + (MODE == 1 ? rg0 : rg0 / 2);
  const uint4* wp = wq + pb * C * 2 * 32 + lane;
  const uint32_t* sp = wsc + pb * (C / 2) * 2 * 32 + lane;
  uint8_t* ring = rings + warp * NS * STAGE;
  const int r = lane / 4, q = lane % 4;

  // Activation segment j of this thread is token n and physical 8-column segment seg of each chunk.
  const __nv_bfloat16* xsrc[XPER];
  int xoff[XPER];
#pragma unroll
  for (int j = 0; j < XPER; ++j) {
    // Each warp takes 8 tokens and the four segments of one parity, so its transposing stores hit 32 distinct banks.
    const int idx = threadIdx.x + j * 128, wb = idx / 32, n = (wb / 2) * 8 + (idx % 32) / 4, seg = 2 * (idx % 4) + wb % 2;
    // Token slots past the item's end copy its last token, whose products land in output columns nobody stores.
    const int p = min(t0 + n, t1 - 1);
    xsrc[j] = xin + (size_t)(MODE == 1 ? route_tok[p] : p) * K + seg * 8;
    // Each group of eight threads supplies row addresses for one stored matrix.
    xoff[j] = (4 * (wb % 2) + lane / 8) * N * 16 + ((wb / 2) * 8 + lane % 8) * 16;
  }
  // Compile-time buffer and ring slots and per-stage pointer steps keep address math out of the loop.
  uint4 xr[U][XPER];
  auto load_x = [&]() {
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < XPER; ++j) xr[u][j] = __ldca(reinterpret_cast<const uint4*>(xsrc[j] + u * 64));
#pragma unroll
    for (int j = 0; j < XPER; ++j) xsrc[j] += U * 64;
  };
  auto store_x = [&](int slot) {
    uint8_t* dst = xs + slot * XST;
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < XPER; ++j) {
        const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst + u * 8 * N * 16 + xoff[j]));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                     :: "r"(d), "r"(xr[u][j].x), "r"(xr[u][j].y), "r"(xr[u][j].z), "r"(xr[u][j].w) : "memory");
      }
  };
  const uint32_t ring_s = static_cast<uint32_t>(__cvta_generic_to_shared(ring)) + lane * 16;
  int left = ng;
  auto issue = [&](int slot) {
    if (left > 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int u = 0; u < U; ++u) cp_async16s(ring_s + slot * STAGE + (i * U + u) * 512, wp + (u * 2 + i) * 32);
        cp_async4s(ring_s - lane * 12 + slot * STAGE + 2 * U * 512 + i * 128, sp + i * 32);
      }
      wp += U * 2 * 32;
      sp += 2 * 32;
      --left;
    }
    cp_async_commit();
  };
  const uint64_t xdesc = smem_desc(xs, N * 16, 128);

  float acc[2][N / 2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) acc[i][j] = 0.f;

  if constexpr (MODE == 2) {
    if (threadIdx.x < 16) {
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(lut + 256)) + threadIdx.x * 16;
      cp_async16s(dst, norm_w + (rg0 / 8) * 128 + threadIdx.x * 8);
    }
  }
#pragma unroll
  for (int g = 0; g < NS - 1; ++g) issue(g);
  load_x();
  store_x(0);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  load_x();
  auto stage = [&](int g, int slot, int xslot) {
    cp_async_wait<NS - 2>();
    __syncthreads();
    if (g + 1 < ng) store_x(xslot ^ 1);
    if (g + 2 < ng) load_x();
    issue((slot + NS - 1) % NS);
    const uint8_t* st = ring + slot * STAGE;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(st + 2 * U * 32 * 16);
    const uint32_t sc_all[2] = {sc[lane], sc[32 + lane]};
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint32_t a[2][4][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 w = reinterpret_cast<const uint4*>(st)[(i * U + u) * 32 + lane];
        const uint32_t sv = sc_all[i] >> (16 * u);
        uint32_t s_lo, s_hi;
        if constexpr (MODE == 1 && NORMAL_SCALES) {
          // The bias matches the scaled BF16 table for positive normal scale codes.
          const uint32_t codes = __byte_perm(sv, 0, 0x4140);
          const uint32_t bits = codes * 16u + 0x77807780u;
          s_lo = bf_lo2(bits);
          s_hi = bf_hi2(bits);
        } else {
          s_lo = lut[sv & 0xff];
          s_hi = lut[(sv >> 8) & 0xff];
        }
        uint32_t d[4][4];
        dq_word(w.x, s_lo, d[0]);
        dq_word(w.y, s_lo, d[1]);
        dq_word(w.z, s_hi, d[2]);
        dq_word(w.w, s_hi, d[3]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int h = k >> 1, pp = (k & 1) * 2;
          a[i][k][0] = d[h][pp];
          a[i][k][2] = d[h][pp + 1];
          a[i][k][1] = d[2 + h][pp];
          a[i][k][3] = d[2 + h][pp + 1];
        }
      }
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        // The descriptor's start address field counts 16-byte units.
        const uint64_t desc = xdesc + ((xslot * XST + u * 8 * N * 16 + 2 * k * N * 16) >> 4);
#pragma unroll
        for (int i = 0; i < 2; ++i) wgmma_m64<N>(acc[i], a[i][k], desc);
      }
      wg_commit();
      // This fence orders the next tile's stores before its later matrix reads.
      if (u == U - 1 && g + 1 < ng) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      // With MINB > 3 each chunk's wgmma finishes before the code builds the next chunk's fragments, which halves their registers.
      if constexpr (MINB > 3) wg_wait0();
    }
    wg_wait0();
  };
  for (int g = 0; g < ng; g += 2 * NS) {
#pragma unroll
    for (int s = 0; s < 2 * NS; ++s)
      if (g + s < ng) stage(g + s, s % NS, s % 2);
  }
  pdl_trigger();

  // These reads keep norm weights out of registers until the multiplication loop ends.
  const volatile uint16_t* norms = reinterpret_cast<const volatile uint16_t*>(lut + 256);
  float nw[2][2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    nw[0][half] = MODE == 2 ? 1.f + __uint_as_float(static_cast<uint32_t>(norms[(rg0 & 7) * 16 + r + half * 8]) << 16) : 0.f;
    nw[1][half] = MODE == 2 ? 1.f + __uint_as_float(static_cast<uint32_t>(norms[(rg1 & 7) * 16 + r + half * 8]) << 16) : 0.f;
  }
  const float s_out = gscale[e] * 128.0f;
  // Each warp contributes one norm partial for each token across its 32 output rows.
  float sq[N / 8][2] = {};
#pragma unroll
  for (int n = 0; n < N / 8; ++n) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = t0 + n * 8 + 2 * q + j;
        if (pos >= t1) continue;
        const float v0 = acc[0][n * 4 + half * 2 + j] * s_out, v1 = acc[1][n * 4 + half * 2 + j] * s_out;
        if (MODE == 1) {
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pos * n_out + rg0 * 16 + r + half * 8] =
              __float2bfloat16(__fdividef(v0, 1.f + __expf(-v0)) * v1);
        } else {
          float* y = reinterpret_cast<float*>(out) + (size_t)pos * n_out + r + half * 8;
          y[rg0 * 16] = v0;
          y[rg1 * 16] = v1;
          const float n0 = v0 * nw[0][half], n1 = v1 * nw[1][half];
          sq[n][j] += n0 * n0 + n1 * n1;
        }
      }
    }
  }
  if (MODE == 2) {
#pragma unroll
    for (int n = 0; n < N / 8; ++n) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float v = sq[n][j];
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int pos = t0 + n * 8 + 2 * q + j;
        if (r == 0 && pos < t1) ss_part[(size_t)pos * (n_out / 32) + rg0 / 2] = v;
      }
    }
  }
}

// One warpgroup per block computes 64 gate (or W2) rows and 64 up (or next W2) rows of one item.
template <int MODE, int NMAX, int NS, int MINB, bool NORMAL_SCALES = false>
__global__ void __launch_bounds__(128, MINB)
gemm_wg_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc, const float* __restrict__ gscale,
               const __nv_bfloat16* xin, const int* meta, void* __restrict__ out,
               int G, int K, int tiles, int local_start, int n_out, int up_rg, int max_items, int split,
               const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + 2 * U * 8 * NMAX * 16 + 4 * NS * STAGE);

  const int tile = blockIdx.x % tiles;
  // Routing in this call writes meta.
  pdl_wait();
  // Split 0 takes all items, split 1 the first meta[1] items and split 2 the rest.
  const int item = (split == 2 ? meta[1] : 0) + blockIdx.x / tiles;
  if (item >= meta[split & 1]) {
    return;
  }
  // The first weight-copy group includes these table copies.
  if (threadIdx.x < 64) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(lut)) + threadIdx.x * 16;
    cp_async16s(dst, universal_scale_lut + threadIdx.x * 4);
  }

  const int* it = meta + 2 + 3 * item;
  const int e = it[0] + local_start, t0 = it[1], t1 = it[2];
  const int* route_tok = meta + 2 + 3 * max_items;
  const int warp = threadIdx.x / 32;
  const int rg0 = MODE == 1 ? tile * 4 + warp : tile * 8 + 2 * warp;
  const int rg1 = MODE == 1 ? rg0 + up_rg : rg0 + 1;
  // Items of at most 16 tokens use the narrower wgmma, so they compute fewer padding columns.
  if (NMAX > 16 && t1 - t0 > 16)
    wg_body<MODE, NMAX, NMAX, NS, MINB, NORMAL_SCALES>(wq, wsc, gscale, xin, route_tok, out, G, K, e, t0, t1, n_out, rg0, rg1, smem, lut,
                                        norm_w, ss_part);
  else
    wg_body<MODE, 16, NMAX, NS, MINB, NORMAL_SCALES>(wq, wsc, gscale, xin, route_tok, out, G, K, e, t0, t1, n_out, rg0, rg1, smem, lut,
                                      norm_w, ss_part);
}

// Each block scales and adds 1024 columns of one token's routes, and 64 registers fit 1024 blocks in one wave.
__global__ void __launch_bounds__(128, 8)
final_part_kernel(const float* y, const int* route_pos, const float* topk_w,
                  const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, int H,
                  const int* direct_ids, int local_start, int lc, const float* ss_part, int parts) {
  __shared__ float scale[TOP_K];
  const int per = H / 1024, t = blockIdx.x / per, i = ((blockIdx.x % per) * 128 + threadIdx.x) * 8;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int pos[TOP_K];
  float wp1[8], v[TOP_K / 2][8];
  // Routing in this call writes both route_pos and direct_ids.
  pdl_trigger();
  pdl_wait();
#pragma unroll
  for (int j = 0; j < TOP_K; ++j)
    pos[j] = direct_ids ? (direct_ids[j] - local_start >= 0 && direct_ids[j] - local_start < lc ? j : -1)
                        : route_pos[t * TOP_K + j];
  const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + i);
#pragma unroll
  for (int k = 0; k < 8; ++k) wp1[k] = 1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&nw)[k]);
  // The y rows of the first four routes load while the warps reduce the partial sums.
  auto load = [&](int j0) {
#pragma unroll
    for (int j = 0; j < TOP_K / 2; ++j) {
      if (pos[j0 + j] >= 0) {
        const float4* src = reinterpret_cast<const float4*>(y + (size_t)pos[j0 + j] * H + i);
        const float4 u0 = src[0], u1 = src[1];
        v[j][0] = u0.x; v[j][1] = u0.y; v[j][2] = u0.z; v[j][3] = u0.w;
        v[j][4] = u1.x; v[j][5] = u1.y; v[j][6] = u1.z; v[j][7] = u1.w;
      }
    }
  };
  load(0);
  // Warp w adds the partial sums of routes 2 w and 2 w + 1 in a fixed order.
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    const int j = 2 * warp + jj;
    if (pos[j] < 0) continue;
    float s = 0.f;
    // A fixed trip count for 4096 columns issues all four loads at once, in the same sum order.
    if (parts == 128) {
#pragma unroll
      for (int k = 0; k < 4; ++k) s += ss_part[(size_t)pos[j] * 128 + lane + 32 * k];
    } else {
      for (int k = lane; k < parts; k += 32) s += ss_part[(size_t)pos[j] * parts + k];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) scale[j] = topk_w[t * TOP_K + j] * rsqrtf(s / H + 1e-8f);
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  // Routes add in ascending order in two batches of four, as one loop over all eight would.
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h) load(TOP_K / 2);
#pragma unroll
    for (int j = 0; j < TOP_K / 2; ++j) {
      if (pos[h * TOP_K / 2 + j] < 0) continue;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += scale[h * TOP_K / 2 + j] * v[j][k] * wp1[k];
    }
  }
  __align__(16) __nv_bfloat16 o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(acc[k]);
  *reinterpret_cast<uint4*>(out + (size_t)t * H + i) = *reinterpret_cast<uint4*>(o);
}

constexpr int ENG_RING = 4;                    // Weight and activation rings hold four 128-K stages.
constexpr int ENG_WST = 9216;                  // One consumer stage holds 4 warps x (2048 B of codes, then 256 B of scales).
constexpr int ENG_AHALF = 8192;                // An item of at most 32 tokens has 128 K x 32 tokens of BF16 per stage.
constexpr int ENG_ASLOT = 2 * ENG_AHALF;       // A slot holds one 64-token stage, or the stages of the two items that a step spans.
constexpr int ENG_ITEM = 4096 * 64;            // One item's packed activations hold 4096 K x 64 tokens of BF16.
constexpr int ENG_BARS = ENG_RING * ENG_ASLOT + 3 * ENG_RING * ENG_WST;  // Barriers, step slots and unit fields follow the rings.
constexpr int ENG_INFO = ENG_BARS + 37 * 8;
constexpr int ENG_SMEM = ENG_INFO + 12 * 16;

// The engine reads its arguments from the parameter space, so they hold no registers in the consumer loop.
struct EngArgs {
  const uint8_t* r13;
  const uint8_t* r2;
  const float* g13;
  const float* g2;
  const __nv_bfloat16* xp;
  __nv_bfloat16* interp;
  float* y;
  const int* meta;
  int* sync;
  const __nv_bfloat16* norm_w;
  float* ss_part;
  int local_start, H;
};

__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_expect(uint32_t b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t phase) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }"
               :: "r"(b), "r"(phase) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, int bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// This bulk copy carries an L2 policy, so the engine weight stream can take the evict_first priority.
__device__ __forceinline__ void bulk_g2s_h(uint32_t dst, const void* src, int bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
template <int K> __device__ __forceinline__ void wg_waitn() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }

// This turns positive normal E4M3 byte J into BF16x2 of the scale times 2^119, exact as prepare() proves.
template <int J>
__device__ __forceinline__ uint32_t eng_scale(uint32_t sw) { return __byte_perm(sw, 0, 0x4040 | (J << 8) | J) * 16u + 0x77807780u; }

// This computes BF16 pair J of dq_word, so a k16 step decodes only the pairs that it uses.
template <int J>
__device__ __forceinline__ uint32_t dq_pair(uint32_t v, uint32_t s) {
  constexpr uint32_t PAIR = 0x81C081C0u;
  if (J == 0) return hmul2(v & PAIR, s);
  if (J == 1) return hmul2(__funnelshift_r(v, v, 22) & PAIR, s);
  if (J == 2) return hmul2(__funnelshift_r(v, v, 19) & PAIR, s);
  return hmul2(((v & 0x001B001Bu) * 0x1084u) & PAIR, s);
}

// This dequantizes commit group G (two k16 steps) for both 64-row fragments of a warp.
template <int G>
__device__ __forceinline__ void eng_dq(const uint4 (&wv)[2][2], const uint32_t (&sl)[2][2], const uint32_t (&sh)[2][2],
                                       uint32_t (&a)[2][2][4]) {
  constexpr int UU = G / 2;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int k = (G % 2) * 2 + j;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lo = k < 2 ? wv[r][UU].x : wv[r][UU].y, hi = k < 2 ? wv[r][UU].z : wv[r][UU].w;
      if (k & 1) {
        a[r][j][0] = dq_pair<2>(lo, sl[r][UU]);
        a[r][j][2] = dq_pair<3>(lo, sl[r][UU]);
        a[r][j][1] = dq_pair<2>(hi, sh[r][UU]);
        a[r][j][3] = dq_pair<3>(hi, sh[r][UU]);
      } else {
        a[r][j][0] = dq_pair<0>(lo, sl[r][UU]);
        a[r][j][2] = dq_pair<1>(lo, sl[r][UU]);
        a[r][j][1] = dq_pair<0>(hi, sh[r][UU]);
        a[r][j][3] = dq_pair<1>(hi, sh[r][UU]);
      }
    }
  }
}

// Writes item activations as [item][stage][chunk][8-value block][token] x 16 B in the K order that the dequant produces.
__global__ void __launch_bounds__(256)
eng_pack_kernel(const __nv_bfloat16* x, const int* meta, __nv_bfloat16* __restrict__ xp,
                int max_items, int H) {
  pdl_wait();
  pdl_trigger();
  const int s = blockIdx.x % 32;
  const int* route_tok = meta + 2 + 3 * max_items;
  // A small grid loops over the items, so few blocks exit without work.
  for (int item = blockIdx.x / 32; item < meta[0]; item += gridDim.x / 32) {
    const int t0 = meta[3 + 3 * item], cnt = meta[4 + 3 * item] - t0, N = cnt > 32 ? 64 : cnt > 8 ? 32 : 8;
    for (int p = threadIdx.x; p < 16 * N; p += 256) {
      const int b = p & 7, n = (p >> 3) % N, uu = (p >> 3) / N;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (n < cnt) {
        // Value pair q of block b sits at word 8 q + b of the token's 64-K chunk.
        const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)route_tok[t0 + n] * H) + (2 * s + uu) * 32 + b;
        v = make_uint4(src[0], src[8], src[16], src[24]);
      }
      *reinterpret_cast<uint4*>(xp + (size_t)item * ENG_ITEM + s * 128 * N + ((uu * 8 + b) * N + n) * 8) = v;
    }
  }
}

__device__ __forceinline__ void st_call32(void* p, uint32_t value, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;"
               :: "l"(p), "r"(value), "l"(policy) : "memory");
}

// One consumer warpgroup streams a 128-row tile over K, and the unit fields wait in its warps' shared slots.
template <int N, bool WIDE>
__device__ __forceinline__ void eng_unit(const EngArgs& A, int c, int warp, int lane, bool upper) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t bars = sa(smem) + ENG_BARS, wbar = bars + c * 64, abar = bars + 192;
  const uint8_t* rec0 = smem + ENG_RING * ENG_ASLOT + c * ENG_RING * ENG_WST + warp * (ENG_WST / 4);
  // A lane-0 broadcast marks the slot half as warp-uniform, so the descriptors stay in uniform registers.
  const uint32_t half = __shfl_sync(0xffffffffu, upper ? ENG_AHALF : 0, 0);
  uint64_t desc0 = (uint64_t)(((sa(smem) + half) & 0x3FFFF) >> 4) | ((uint64_t)N << 16) | ((uint64_t)8 << 32);
  float acc[2][N / 2];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) acc[r][j] = 0.f;
  // Four commit groups per stage need only two 16-register fragment buffers, so the consumer fits 128 registers.
  uint32_t ag[2][2][2][4];
  uint32_t ph = 0;
  auto stage = [&](int it, auto qc) {
    constexpr int q = decltype(qc)::value;
    // In the wide engine, an opaque base per stage keeps the descriptor adds inside the stage, in uniform registers.
    if constexpr (WIDE) asm volatile("" : "+l"(desc0));
    if constexpr (!(q & 1)) mb_wait(wbar + (q / 2) * 8, ph);
    const uint8_t* rec = rec0 + q * ENG_WST;
    uint4 wv[2][2];
    uint32_t sw[2];
    auto load = [&](int uu) {
#pragma unroll
      for (int r = 0; r < 2; ++r) wv[r][uu] = reinterpret_cast<const uint4*>(rec)[(r * 2 + uu) * 32 + lane];
    };
    auto release = [&] {
      if constexpr (q & 1) {
        // This fence orders both completed stage reads before the producer refills their paired slot.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(wbar + 32 + (q / 2) * 8);
      }
    };
    if constexpr (N == 64) {
#pragma unroll
      for (int r = 0; r < 2; ++r) sw[r] = reinterpret_cast<const uint32_t*>(rec + 2048)[r * 32 + lane];
      load(0);
    } else {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int uu = 0; uu < 2; ++uu) wv[r][uu] = reinterpret_cast<const uint4*>(rec)[(r * 2 + uu) * 32 + lane];
        sw[r] = reinterpret_cast<const uint32_t*>(rec + 2048)[r * 32 + lane];
      }
      release();
    }
    uint32_t sl[2][2], sh[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t t01 = eng_scale2<0>(sw[r]), t23 = eng_scale2<1>(sw[r]);
      sl[r][0] = bf_lo2(t01);
      sh[r][0] = bf_hi2(t01);
      sl[r][1] = bf_lo2(t23);
      sh[r][1] = bf_hi2(t23);
    }
    auto group = [&](auto gc) {
      constexpr int g = decltype(gc)::value, b = g & 1;
      eng_dq<g>(wv, sl, sh, ag[b]);
      if (g == 0) mb_wait(abar + q * 8, ph);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint64_t desc = desc0 + ((q * ENG_ASLOT + (g / 2) * 8 * N * 16 + 2 * ((g % 2) * 2 + j) * N * 16) >> 4);
#pragma unroll
        for (int r = 0; r < 2; ++r) wgmma_m64<N>(acc[r], ag[b][r][j], desc);
      }
      wg_commit();
      if constexpr (N == 64 && g == 1) {
        // A 64-token unit reads its second K chunk only now, so the two chunks never hold registers together.
        load(1);
        release();
      }
      wg_waitn<1>();
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < 2; ++j)
          asm volatile("" : "+r"(ag[b ^ 1][r][j][0]), "+r"(ag[b ^ 1][r][j][1]), "+r"(ag[b ^ 1][r][j][2]), "+r"(ag[b ^ 1][r][j][3]));
      // After the first group's wait, the previous stage's last group is complete, so its activation slot is free.
      if (g == 0 && lane == 0 && (q > 0 || it > 0)) mb_arrive(abar + 32 + ((q + ENG_RING - 1) % ENG_RING) * 8);
    };
    group(std::integral_constant<int, 0>{});
    group(std::integral_constant<int, 1>{});
    group(std::integral_constant<int, 2>{});
    group(std::integral_constant<int, 3>{});
  };
  for (int it = 0; it < 32 / ENG_RING; ++it) {
    stage(it, std::integral_constant<int, 0>{});
    stage(it, std::integral_constant<int, 1>{});
    stage(it, std::integral_constant<int, 2>{});
    stage(it, std::integral_constant<int, 3>{});
    ph ^= 1;
  }
  wg_waitn<0>();
  __syncwarp();
  if (lane == 0) mb_arrive(abar + 32 + (ENG_RING - 1) * 8);
  const volatile int* info = reinterpret_cast<const volatile int*>(smem + ENG_INFO) + (c * 4 + warp) * 4;
  const int item = info[0], tile = info[1], gate = info[2];

  // The epilogue reads its item fields again, so they hold no registers during the main loop.
  const int* items = A.meta + 2;
  const int t0 = items[3 * item + 1], cnt = items[3 * item + 2] - t0, H = A.H;
  const float s_out = (gate ? A.g13 : A.g2)[items[3 * item] + A.local_start] * 128.0f;
  // The down GEMM rereads the SiLU product and the final kernel rereads y and ss_part, so these stores keep evict_last.
  uint64_t cache_policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(cache_policy));
  // A 64-token unit runs the 32-token epilogue twice and moves its upper accumulators down between passes.
  constexpr int NE = N > 32 ? 32 : N;
  auto shift = [&] {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < NE / 2 && N > NE; ++j) acc[r][j] = acc[r][j + NE / 2];
  };
  if (gate) {
    // The SiLU product goes straight into the down GEMM's packed activation layout.
    __nv_bfloat16* dst = A.interp + (size_t)item * ENG_ITEM;
    // Lanes 4 apart hold adjacent rows, so even lanes store first-half pairs and odd lanes second-half pairs.
    const int odd = (lane >> 2) & 1, k = tile * 64 + warp * 16 + (lane / 4 - odd) + 8 * odd, wd = (k & 63) >> 1;
    __nv_bfloat162* pair = reinterpret_cast<__nv_bfloat162*>(
        dst + (k >> 7) * 128 * N + ((((k >> 6) & 1) * 8 + (wd & 7)) * N) * 8 + 2 * (wd >> 3));
#pragma unroll 1
    for (int e = 0; e < N / NE; ++e, shift()) {
#pragma unroll
      for (int t = 0; t < NE / 8; ++t) {
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          float h[2];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float g = acc[0][t * 4 + 2 * hh + cp] * s_out, u = acc[1][t * 4 + 2 * hh + cp] * s_out;
            // This matches SGLang's fast-math SiLU, which tanh.approx would make coarser in the negative tail.
            h[hh] = __fdividef(g, 1.f + __expf(-g)) * u;
          }
          const float other = __shfl_xor_sync(0xffffffffu, odd ? h[0] : h[1], 4);
          const int col = NE * e + 8 * t + 2 * (lane % 4) + cp;
          if (col < cnt) {
            const __nv_bfloat162 v = odd ? __floats2bfloat162_rn(other, h[1]) : __floats2bfloat162_rn(h[0], other);
            st_call32(pair + col * 4, *reinterpret_cast<const uint32_t*>(&v), cache_policy);
          }
        }
      }
    }
    // Down producers read these stores with bulk copies, so a proxy fence and a warp barrier precede the release.
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
  } else {
    float* y = A.y;
    const __nv_bfloat16* norm_w = A.norm_w;
    float* ss_part = A.ss_part;
    const int row0 = (8 * tile + 2 * warp) * 16 + lane / 4;
    float nw[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) nw[r][h] = 1.f + __bfloat162float(norm_w[row0 + 16 * r + 8 * h]);
#pragma unroll 1
    for (int e = 0; e < N / NE; ++e, shift()) {
      float sq[NE / 8][2] = {};
#pragma unroll
      for (int j = 0; j < NE / 2; ++j) {
        const int col = NE * e + 8 * (j / 4) + 2 * (lane % 4) + (j & 1), h = (j % 4) >> 1;
        if (col < cnt) {
          const float v0 = acc[0][j] * s_out, v1 = acc[1][j] * s_out;
          float* yr = y + (size_t)(t0 + col) * H + row0 + 8 * h;
          st_call32(yr, __float_as_uint(v0), cache_policy);
          st_call32(yr + 16, __float_as_uint(v1), cache_policy);
          const float n0 = v0 * nw[0][h], n1 = v1 * nw[1][h];
          sq[j / 4][j & 1] += n0 * n0 + n1 * n1;
        }
      }
#pragma unroll
      for (int t = 0; t < NE / 8; ++t) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          float v = sq[t][jj];
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          const int col = NE * e + 8 * t + 2 * lane + jj;
          if (lane < 4 && col < cnt)
            st_call32(ss_part + (size_t)(t0 + col) * (H / 32) + 4 * tile + warp, __float_as_uint(v), cache_policy);
        }
      }
    }
  }
}

// An idle consumer still waits for and frees each activation stage, because parity waits cannot skip ring phases.
__device__ __forceinline__ void eng_idle(uint32_t abar, int lane) {
  uint32_t ph = 0;
  for (int it = 0; it < 32 / ENG_RING; ++it) {
    for (int q = 0; q < ENG_RING; ++q) {
      mb_wait(abar + q * 8, ph);
      __syncwarp();
      if (lane == 0) mb_arrive(abar + 32 + q * 8);
    }
    ph ^= 1;
  }
}

// A step covers up to three consecutive units of the gate-up list or the down list.
struct EngStep {
  bool gate;
  int tpi, u0, u1;
};

// The reverse visit runs 64-token items first, and pad units (lu >= tpi) end each one on a step boundary.
__device__ __forceinline__ int eng_item(int u, int tpi, int n, int n64, int& lu) {
  const int a = n64 * (tpi + tpi / 32);
  if (u < a) {
    const int k = tpi == 64 ? u / 66 : u / 33;
    lu = u - k * (tpi + tpi / 32);
    return n - 1 - k;
  }
  lu = (u - a) & (tpi - 1);
  return n - 1 - n64 - ((u - a) >> (tpi == 64 ? 6 : 5));
}

// Down steps from d2 on spread the last round over all blocks, larger steps first.
__device__ __forceinline__ EngStep eng_step(int t, int n, int n64, int gsteps, int d2, int q, int r, int kg) {
  EngStep st;
  st.gate = t < gsteps;
  st.tpi = st.gate ? 64 : 32;
  const int s = st.gate ? t : t - gsteps, i = s - d2, qs = max(q, 1);
  const bool tail = !st.gate && i >= 0;
  // Gate steps after the first round hold kg units when kg is below three.
  const int gx = st.gate && kg < 3 && s >= (int)gridDim.x ? s - (int)gridDim.x : -1;
  const int k = gx >= 0 ? kg : !tail ? 3 : i < r ? q + 1 : qs;
  st.u0 = gx >= 0 ? 3 * (int)gridDim.x + kg * gx : !tail ? 3 * s : 3 * d2 + (i < r ? i * (q + 1) : r * (q + 1) + (i - r) * qs);
  st.u1 = min(st.u0 + k, n * st.tpi + n64 * (st.tpi / 32));
  return st;
}

// Ticket order runs each 64-token item's steps before the steps of three narrow items, so wide units share byte-bound rounds.
__device__ __forceinline__ int eng_perm(int t, int n64, int gsteps, int d2) {
  const bool gate = t < gsteps;
  const int s = gate ? t : t - gsteps, a = gate ? 22 : 11, b = gate ? 64 : 32, lim = gate ? gsteps : d2;
  if (!n64 || s >= lim) return t;
  const int m = min(n64, (lim - a * n64) / b), g = s / (a + b), r = s - g * (a + b), x = s - m * (a + b);
  const int q = g < m ? (r < a ? a * g + r : a * n64 + b * g + r - a)
                      : (x < a * (n64 - m) ? a * m + x : a * n64 + b * m + x - a * (n64 - m));
  return gate ? q : gsteps + q;
}

// One block per SM draws steps of three 128-row units from one ticket, all gate-up steps before all down steps.
template <bool WIDE>
__global__ void __launch_bounds__(512, 1) eng_fused_kernel(const __grid_constant__ EngArgs A) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t abase = sa(smem), wbase = abase + ENG_RING * ENG_ASLOT, bars = abase + ENG_BARS;
  volatile int* slots = reinterpret_cast<volatile int*>(smem + ENG_BARS + 36 * 8);
  // Barrier bytes: weight slots at 64 c, activation full 192, activation empty 224, step full 256, step empty 272.
  if (threadIdx.x == 0) {
    for (int c = 0; c < 3; ++c)
      for (int s = 0; s < ENG_RING; ++s) {
        mb_init(bars + (c * 8 + s) * 8, 1);
        mb_init(bars + (c * 8 + 4 + s) * 8, 4);
      }
    for (int s = 0; s < ENG_RING; ++s) {
      mb_init(bars + (24 + s) * 8, 1);
      mb_init(bars + (28 + s) * 8, 12);
    }
    for (int s = 0; s < 2; ++s) {
      mb_init(bars + (32 + s) * 8, 1);
      mb_init(bars + (34 + s) * 8, 15);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Routing and packing in this call write meta and the activations, so every thread waits before it reads them.
  pdl_wait();
  const int* items = A.meta + 2;
  const int g = gridDim.x, n = A.meta[0], n64 = WIDE ? n - A.meta[1] : 0, gu = n * 64 + 2 * n64, du = n * 32 + n64;
  const int gb = (gu + 2) / 3, gr = gu - 3 * g, dr = 32 * (3 * g / 64) / 3;
  // Round-two gate units take one- or two-unit steps when the ready downs leave room and no 64-token item exists.
  const int kg = n64 == 0 && gb > g && gb <= 2 * g ? (gr + dr <= g ? 1 : (gr + 1) / 2 + dr <= g ? 2 : 3) : 3;
  const int gsteps = kg < 3 ? g + (gr + kg - 1) / kg : gb, dsteps = (du + 2) / 3, rem = (gsteps + dsteps) % g;
  // The last-round down units spread over all blocks, so no block idles for a whole step.
  const int d2r = rem <= dsteps ? dsteps - rem : dsteps;
  // When the gates end in round two, only down items with all gates in round one keep three-unit steps.
  const int d2s = gsteps <= 2 * g ? min(d2r, 32 * (3 * (gsteps > g ? g : 0) / 64) / 3) : d2r;
  // Last-round down units start after the 64-token items, which fill whole steps.
  const int d2 = max(d2s, 11 * n64), last = max(0, du - 3 * d2);
  const int q = last / g, r = q ? last % g : last, total = gsteps + d2 + (q ? g : r);
  const uint32_t sfull = bars + 256, sempty = bars + 272;
  // The weight stream takes evict_first, so it does not evict the live dirty lines of earlier kernels.
  uint64_t pf;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pf));
  const int wg = threadIdx.x / 128, warp = (threadIdx.x / 32) % 4, lane = threadIdx.x % 32;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
    if (lane == 0 && warp < 3) {
      int i = 0;
      for (int j = 0;; ++j) {
        mb_wait(sfull + (j & 1) * 8, (j >> 1) & 1);
        const int t = slots[j & 1];
        mb_arrive(sempty + (j & 1) * 8);
        if (t < 0) break;
        const EngStep st = eng_step(t, n, n64, gsteps, d2, q, r, kg);
        const int u = st.u0 + warp;
        int lu = st.tpi;
        const int item = u < st.u1 ? eng_item(u, st.tpi, n, n64, lu) : 0;
        if (lu >= st.tpi) continue;
        const uint8_t* src = (st.gate ? A.r13 : A.r2) + ((size_t)(items[3 * item] + A.local_start) * st.tpi + lu) * 32 * ENG_WST;
        // One bulk copy fills a pair of adjacent weight stages, so each pair needs one barrier phase.
        for (int k = 0; k < 32; k += 2, ++i) {
          const int slot = i & 1;
          const uint32_t full = bars + (warp * 8 + slot) * 8;
          if (i >= ENG_RING / 2) mb_wait(full + 32, ((i >> 1) - 1) & 1);
          mb_expect(full, 2 * ENG_WST);
          bulk_g2s_h(wbase + (warp * ENG_RING + 2 * slot) * ENG_WST, src + k * ENG_WST, 2 * ENG_WST, full, pf);
        }
      }
    } else if (lane == 0) {
      // This thread draws the tickets, so a step waits only for steps that started blocks drew earlier.
      int next = atomicAdd(A.sync, 1), i = 0;
      for (int j = 0;; ++j) {
        const int t = next < total ? eng_perm(next, n64, gsteps, d2) : -1;
        if (j >= 2) mb_wait(sempty + (j & 1) * 8, ((j >> 1) - 1) & 1);
        slots[j & 1] = t;
        mb_arrive(sfull + (j & 1) * 8);
        if (t < 0) break;
        const EngStep st = eng_step(t, n, n64, gsteps, d2, q, r, kg);
        // A step spans one 64-token item, or up to two smaller items in the two slot halves.
        int lu;
        const int ia = eng_item(st.u0, st.tpi, n, n64, lu), ib = eng_item(st.u1 - 1, st.tpi, n, n64, lu);
        if (!st.gate) {
          // Down units wait until all 256 gate-up warps of their items release their intermediate stores.
          for (int it = ib; it <= ia; ++it) {
            int v;
            do {
              asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(A.sync + 1 + it) : "memory");
            } while (v < 256);
          }
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int ca = items[3 * ia + 2] - items[3 * ia + 1], ba = ca > 32 ? 16384 : ca > 8 ? 8192 : 2048;
        const int bb = ib == ia ? 0 : items[3 * ib + 2] - items[3 * ib + 1] > 8 ? 8192 : 2048;
        const __nv_bfloat16* act = st.gate ? A.xp : A.interp;
        const uint8_t* src_a = reinterpret_cast<const uint8_t*>(act + (size_t)ia * ENG_ITEM);
        const uint8_t* src_b = reinterpret_cast<const uint8_t*>(act + (size_t)ib * ENG_ITEM);
        for (int k = 0; k < 32; ++k, ++i) {
          const int slot = i & 3;
          const uint32_t full = bars + (24 + slot) * 8;
          if (i >= ENG_RING) mb_wait(full + 32, ((i >> 2) - 1) & 1);
          mb_expect(full, ba + bb);
          bulk_g2s(abase + slot * ENG_ASLOT, src_a + k * ba, ba, full);
          if (bb) bulk_g2s(abase + slot * ENG_ASLOT + ENG_AHALF, src_b + k * bb, bb, full);
        }
        // A draw after the last activation copy lets blocks that finish first take the next tickets.
        next = atomicAdd(A.sync, 1);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  // Every block of the next launch waits for this whole grid before it reads the outputs.
  pdl_trigger();
  const int c = wg - 1;
  volatile int* info = reinterpret_cast<volatile int*>(smem + ENG_INFO) + (c * 4 + warp) * 4;
  for (int j = 0;; ++j) {
    mb_wait(sfull + (j & 1) * 8, (j >> 1) & 1);
    const int t = slots[j & 1];
    __syncwarp();
    if (lane == 0) mb_arrive(sempty + (j & 1) * 8);
    if (t < 0) break;
    const EngStep st = eng_step(t, n, n64, gsteps, d2, q, r, kg);
    const int u = st.u0 + c;
    int lu = st.tpi, l0;
    const int item = u < st.u1 ? eng_item(u, st.tpi, n, n64, lu) : 0;
    if (lu < st.tpi) {
      if (lane == 0) {
        info[0] = item;
        info[1] = lu;
        info[2] = st.gate ? 1 : 0;
      }
      __syncwarp();
      const int cnt = items[3 * item + 2] - items[3 * item + 1];
      const bool upper = item != eng_item(st.u0, st.tpi, n, n64, l0);
      if (WIDE && cnt > 32) {
        if constexpr (WIDE) eng_unit<64, WIDE>(A, c, warp, lane, false);
      } else if (cnt > 8) {
        eng_unit<32, WIDE>(A, c, warp, lane, upper);
      } else {
        eng_unit<8, WIDE>(A, c, warp, lane, upper);
      }
    } else {
      eng_idle(bars + 192, lane);
    }
    if (st.gate) {
      // The block publishes gate units after all consumer threads finish their stores.
      asm volatile("bar.sync 4, 384;" ::: "memory");
      if (c == 0 && warp == 0 && lane == 0) {
        int l0, l1;
        const int count = st.u1 - st.u0, i0 = eng_item(st.u0, 64, n, n64, l0), first = min(count, 64 - l0);
        auto publish = [&](int item, int units) {
          asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(A.sync + 1 + item), "r"(4 * units) : "memory");
        };
        publish(i0, first);
        const int i1 = first < count ? eng_item(st.u0 + first, 64, n, n64, l1) : 0;
        // Pad units after a 64-token item publish nothing.
        if (first < count && l1 < 64) publish(i1, count - first);
      }
    }
  }
}

// A nonzero priority makes the blocks of this launch start before pending blocks of default-priority launches.
template <bool PDL = true, typename... KArgs, typename... Args>
void launch_pdl_prio(int prio, void (*kernel)(KArgs...), int grid, int block, int smem, cudaStream_t stream,
                     Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = PDL;
  attr[1].id = cudaLaunchAttributePriority;
  attr[1].val.priority = prio;
  cfg.attrs = attr;
  cfg.numAttrs = prio ? 2 : 1;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

// Launches a kernel that may start before the previous kernel ends (it calls pdl_wait before using its results).
template <bool PDL = true, typename... KArgs, typename... Args>
void launch_pdl(void (*kernel)(KArgs...), int grid, int block, int smem, cudaStream_t stream, Args... args) {
  launch_pdl_prio<PDL>(0, kernel, grid, block, smem, stream, args...);
}

template <int MODE, int WN, int WK, int T, int NS, int P, int MINB>
void launch_gemm(const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs, const torch::Tensor& xin,
                 const torch::Tensor& meta, void* out, int max_items, int K, int local_start, int n_out,
                 const int* direct_ids, int lc, int grid_items, int split, const __nv_bfloat16* norm_w, float* ss_part,
                 cudaStream_t stream) {
  const int G = 2 * wq.size(1);
  const int tiles = MODE == 1 ? (G / 2) / (WN * P) : G / (2 * P * WN);
  constexpr int smem = gemm_smem<WN, WK, T, NS, P>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gemm_kernel<MODE, WN, WK, T, NS, P, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  launch_pdl(gemm_kernel<MODE, WN, WK, T, NS, P, MINB>, grid_items * tiles, WN * WK * 32, smem, stream, 
      reinterpret_cast<const uint4*>(wq.data_ptr()), reinterpret_cast<const uint32_t*>(ws.data_ptr()),
      gs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr()), direct_ids ? nullptr : meta.data_ptr<int>(), out, G, K,
      tiles, local_start, n_out, G / 2, direct_ids, lc, max_items, split, norm_w, ss_part);
}

template <int MODE>
void launch_direct_half(const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs,
                        const torch::Tensor& xin, const int* direct_ids, void* out, int local_start, int lc,
                        const __nv_bfloat16* norm_w, float* ss_part, cudaStream_t stream, bool normal) {
  constexpr int smem = 8 * 1152 + 1024 + 3 * 2 * 32 * 4, smem_ns = 8 * 1152 + 3 * 2 * 32 * 4 + 8192;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gemm_direct_half_kernel<MODE, 12>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(gemm_direct_half_kernel<MODE, 12, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ns);
    configured = true;
  }
  // The wave is not a static local, because GNU unique statics are shared by every loaded copy of this library.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(direct_ids) % 16 == 0, "the gate/up kernel loads route ids in 16-byte words");
  int wave = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&wave, normal ? gemm_direct_half_kernel<MODE, 12, true> : gemm_direct_half_kernel<MODE, 12>,
                                                128, normal ? smem_ns : smem);
  wave *= at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  // The down kernel reads direct_ids before its wait, because no kernel writes this graph input.
  launch_pdl<MODE == 2>(normal ? gemm_direct_half_kernel<MODE, 12, true> : gemm_direct_half_kernel<MODE, 12>,
      TOP_K * (MODE == 1 ? 512 : 256), 128, normal ? smem_ns : smem, stream,
      reinterpret_cast<const uint4*>(wq.data_ptr()) + wq.numel() / 8,
      reinterpret_cast<const uint32_t*>(ws.data_ptr()) + ws.numel() / 2,
      gs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr()), direct_ids,
      out, local_start, lc, norm_w, ss_part, wave);
}

template <int MODE, int N, int NS, int MINB, bool NORMAL_SCALES = false>
void launch_gemm_wg(const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs, const torch::Tensor& xin,
                    const torch::Tensor& meta, void* out, int max_items, int K, int local_start, int n_out,
                    int grid_items, int split, const __nv_bfloat16* norm_w, float* ss_part, cudaStream_t stream) {
  const int G = 2 * wq.size(1);
  const int tiles = MODE == 1 ? (G / 2) / 4 : G / 8;
  constexpr int smem = 2 * U * 8 * N * 16 + 4 * NS * STAGE + 256 * 4 + (MODE == 2 ? 256 : 0);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gemm_wg_kernel<MODE, N, NS, MINB, NORMAL_SCALES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(gemm_wg_kernel<MODE, N, NS, MINB, NORMAL_SCALES>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    configured = true;
  }
  launch_pdl(gemm_wg_kernel<MODE, N, NS, MINB, NORMAL_SCALES>, grid_items * tiles, 128, smem, stream,
      reinterpret_cast<const uint4*>(wq.data_ptr()), reinterpret_cast<const uint32_t*>(ws.data_ptr()),
      gs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr()), meta.data_ptr<int>(), out, G, K,
      tiles, local_start, n_out, G / 2, max_items, split, norm_w, ss_part);
}

template <int MODE>
void dispatch_gemm(int cfg, const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs,
                   const torch::Tensor& xin, const torch::Tensor& meta, void* out, int max_items, int K,
                   int local_start, int n_out, const int* direct_ids, int lc, int grid_items, int split,
                   const __nv_bfloat16* norm_w, float* ss_part, cudaStream_t stream) {
#define GEMM_CASE(WN_, WK_, T_, NS_, P_, MINB_)                                                                  \
  case MINB_ * 1000000 + P_ * 10000 + WN_ * 1000 + WK_ * 100 + T_ * 10 + NS_:                                      \
    launch_gemm<MODE, WN_, WK_, T_, NS_, P_, MINB_>(wq, ws, gs, xin, meta, out, max_items, K, local_start, n_out, direct_ids, lc, grid_items, split, norm_w, ss_part, stream); \
    break;
  TORCH_CHECK(!direct_ids || cfg % 1000000 < 100000, "direct routing needs the mma.sync kernel");
  switch (cfg) {
    case 4100322: launch_gemm_wg<MODE, 32, 2, 4>(wq, ws, gs, xin, meta, out, max_items, K, local_start, n_out, grid_items, split, norm_w, ss_part, stream); break;
    case 1100322: launch_gemm_wg<MODE, 32, 2, 1>(wq, ws, gs, xin, meta, out, max_items, K, local_start, n_out, grid_items, split, norm_w, ss_part, stream); break;
    case 14100322:
      if constexpr (MODE == 1)
        launch_gemm_wg<MODE, 32, 2, 4, true>(wq, ws, gs, xin, meta, out, max_items, K, local_start, n_out,
            grid_items, split, norm_w, ss_part, stream);
      else TORCH_CHECK(false, "normal scales require the gate kernel");
      break;
    GEMM_CASE(1, 4, 1, 2, 1, 6)
    default: TORCH_CHECK(false, "unsupported gemm config ", cfg);
  }
#undef GEMM_CASE
}

// The module creates the side stream and its events when it loads, so no graph capture sees their creation.
static cudaStream_t side = [] {
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  return s;
}();
static cudaEvent_t new_event() {
  cudaEvent_t e;
  cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  return e;
}
static cudaEvent_t fork_ev = new_event(), join_ev = new_event();

template <int WN, int WK, int T, int NS, int P, int MINB, bool SC6>
void launch_fused(const torch::Tensor& w13, const torch::Tensor& s13, const torch::Tensor& gs13, const torch::Tensor& w2,
                  const torch::Tensor& s2, const torch::Tensor& gs2, const torch::Tensor& x, const torch::Tensor& inter,
                  const torch::Tensor& y, const int* meta, int max_items, int grid_items, int local_start, int lc,
                  const __nv_bfloat16* norm_w, float* ss_part, int* ticket, int* cnt, const torch::Tensor& topk_w,
                  const torch::Tensor& out, cudaStream_t stream) {
  const int G1 = 2 * w13.size(1), G2 = 2 * w2.size(1), M = x.size(0), H = x.size(1);
  const int tiles = (G1 / 2) / (WN * P) + G2 / (2 * P * WN);
  constexpr int smem = gemm_smem<WN, WK, T, NS, P>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(fused_kernel<WN, WK, T, NS, P, MINB, false, SC6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(fused_kernel<WN, WK, T, NS, P, MINB, true, SC6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  // The grid covers every possible item up to 8 tokens, M + 8 items up to 16, and 7M/8 above.
  const int cap_items = std::min(grid_items, M > 16 ? M * 7 / 8 : M > 8 ? M + 8 : grid_items), cap = cap_items * tiles + M * (H / 1024);
  const int resident = MINB * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  auto run = [&](auto&& go) {
    go(reinterpret_cast<const uint4*>(w13.data_ptr()), reinterpret_cast<const uint32_t*>(s13.data_ptr()),
       gs13.data_ptr<float>(), reinterpret_cast<const uint4*>(w2.data_ptr()),
       reinterpret_cast<const uint32_t*>(s2.data_ptr()), gs2.data_ptr<float>(),
       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
       y.data_ptr<float>(), meta, G1, G2, H, static_cast<int>(inter.size(1)), local_start, lc, max_items, norm_w,
       ss_part, ticket, cnt, topk_w.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M,
       M * TOP_K, cap, resident);
  };
  // The grid_items bound holds for any routing, so only a smaller cap needs the looping fallback.
  const bool fallback = cap_items < grid_items;
  if (fallback) {
    // One resident wave of looping blocks runs all tickets of a call whose items exceed the cap.
    cudaEventRecord(fork_ev, stream);
    cudaStreamWaitEvent(side, fork_ev, 0);
    run([&](auto... a) { fused_kernel<WN, WK, T, NS, P, MINB, true, SC6><<<resident, WN * WK * 32, smem, side>>>(a...); });
    cudaEventRecord(join_ev, side);
  }
  // The one-ticket launch takes the highest priority, so the looping blocks start only after all its blocks start.
  static const int prio = [] {
    int least, greatest;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    return greatest;
  }();
  run([&](auto... a) {
    launch_pdl_prio(fallback ? prio : 0, fused_kernel<WN, WK, T, NS, P, MINB, false, SC6>, cap, WN * WK * 32, smem, stream, a...);
  });
  if (fallback) cudaStreamWaitEvent(stream, join_ev, 0);
}

torch::Tensor moe_direct_half_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w,
                                      torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                                      torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                                      torch::Tensor norm_w, int local_start, int lc, bool normal) {
  constexpr int H = 4096;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int* direct_ids = topk_ids.data_ptr<int>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  auto inter = torch::empty({TOP_K, H}, x.options());
  auto y = torch::empty({TOP_K, H}, x.options().dtype(torch::kFloat32));
  auto ss_part = torch::empty({TOP_K, H / 16}, x.options().dtype(torch::kFloat32));
  launch_direct_half<1>(w13, s13, gs13, x, direct_ids, inter.data_ptr(), local_start, lc, nullptr, nullptr, stream, normal);
  launch_direct_half<2>(w2, s2, gs2, inter, direct_ids, y.data_ptr(), local_start, lc, nwp, ss_part.data_ptr<float>(), stream,
                        normal);
  auto out = torch::empty_like(x);
  launch_pdl(final_part_kernel, H / 1024, 128, 0, stream, y.data_ptr<float>(),
      static_cast<const int*>(nullptr), topk_w.data_ptr<float>(), nwp,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, direct_ids, local_start, lc,
      ss_part.data_ptr<float>(), H / 16);
  return out;
}

torch::Tensor moe_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor w13,
                          torch::Tensor s13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                          torch::Tensor norm_w, int64_t local_start, int64_t lc, int64_t cfg1, int64_t cfg2, int64_t split_tokens,
                          torch::Tensor f13, torch::Tensor f2, bool sc6, bool normal) {
  const int M = x.size(0), H = x.size(1);
  const int I = w13.size(1) * 16;
  const int routes = M * TOP_K;
  if (M == 1 && H == 4096 && I == 4096 && !split_tokens && cfg1 == 6011412 && cfg2 == 6011412)
    return moe_direct_half_forward(x, topk_ids, topk_w, w13, s13, gs13, w2, s2, gs2, norm_w,
        static_cast<int>(local_start), static_cast<int>(lc), normal);
  auto group = [](int64_t cfg) {
    cfg %= 1000000;
    return cfg >= 100000 ? static_cast<int>(cfg / 10 % 100) : static_cast<int>(cfg / 10 % 10) * 8;
  };
  const int gt = group(cfg1);
  TORCH_CHECK(gt == group(cfg2), "both GEMMs need the same token group");
  // One token needs no routing kernel: its top-8 experts are distinct, so each route is its own item.
  const bool direct = M == 1 && cfg1 % 1000000 < 100000 && cfg2 % 1000000 < 100000;
  const int st = static_cast<int>(split_tokens), split = st ? 2 : 0;
  const bool fuse = !direct && !split && cfg1 == 6011412 && cfg2 == 6011412;
  const int max_items = direct ? TOP_K : std::min<int>(lc, routes) + routes / gt;
  const int* direct_ids = direct ? topk_ids.data_ptr<int>() : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // Experts of at most split_tokens tokens run in a side stream, so their GEMMs fill the other stream's tails.
  auto meta = torch::empty({direct ? 1 : 2 + 3 * max_items + 2 * routes + 1 + max_items + M}, x.options().dtype(torch::kInt32));
  if (!direct)
    launch_pdl(route_kernel, 1, 1024, 2 * lc * sizeof(int), stream, topk_ids.data_ptr<int>(), routes, local_start, lc, gt, st,
                                                            max_items, meta.data_ptr<int>(), nullptr);
  auto inter = torch::empty({routes, I}, x.options());
  auto y = torch::empty({routes, H}, x.options().dtype(torch::kFloat32));
  // The final kernel uses these partial square sums to avoid a row reduction.
  auto ss_part = torch::empty({routes, H / 32}, x.options().dtype(torch::kFloat32));
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  float* ssp = ss_part.data_ptr<float>();
  int* sync = direct ? nullptr : meta.data_ptr<int>() + 2 + 3 * max_items + 2 * routes;
  if (split) {
    cudaEventRecord(fork_ev, stream);
    cudaStreamWaitEvent(side, fork_ev, 0);
    const int small_items = std::min<int>(lc, routes);
    dispatch_gemm<1>(cfg1, w13, s13, gs13, x, meta, inter.data_ptr(), max_items, H, local_start, I, nullptr, lc, small_items, 1, nullptr, nullptr, side);
    dispatch_gemm<2>(cfg2, w2, s2, gs2, inter, meta, y.data_ptr(), max_items, I, local_start, H, nullptr, lc, small_items, 1, nwp, ssp, side);
    cudaEventRecord(join_ev, side);
  }
  auto out = torch::empty({M, H}, x.options());
  if (fuse) {
    // This item bound holds for any routing, because each local expert receives at most M tokens.
    const int d = std::min<int>(lc, routes), grid_items = std::min(d + (routes - d) / gt, d * ((M + gt - 1) / gt));
    // Above 16 tokens the calls hold more ticket waves, so seven resident blocks per SM add bytes in flight.
    const int gi = std::min(grid_items, max_items);
    auto go = [&](auto launch) {
      launch(f13, s13, gs13, f2, s2, gs2, x, inter, y, meta.data_ptr<int>(), max_items, gi, local_start, lc, nwp, ssp, sync,
             sync + 1, topk_w, out, stream);
    };
    if (M > 16)
      sc6 ? go(launch_fused<1, 4, 1, 2, 1, 7, true>) : go(launch_fused<1, 4, 1, 2, 1, 7, false>);
    else
      sc6 ? go(launch_fused<1, 4, 1, 2, 1, 6, true>) : go(launch_fused<1, 4, 1, 2, 1, 6, false>);
    return out;
  }
  dispatch_gemm<1>(cfg1, w13, s13, gs13, x, meta, inter.data_ptr(), max_items, H, local_start, I, direct_ids, lc, max_items, split, nullptr, nullptr, stream);
  dispatch_gemm<2>(cfg2, w2, s2, gs2, inter, meta, y.data_ptr(), max_items, I, local_start, H, direct_ids, lc, max_items, split, nwp, ssp, stream);
  if (split) cudaStreamWaitEvent(stream, join_ev, 0);
  const int* route_pos = direct ? nullptr : meta.data_ptr<int>() + 2 + 3 * max_items + routes;
  launch_pdl(final_part_kernel, M * (H / 1024), 128, 0, stream, y.data_ptr<float>(), route_pos, topk_w.data_ptr<float>(),
             nwp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, direct_ids, static_cast<int>(local_start),
             static_cast<int>(lc), ss_part.data_ptr<float>(), H / 32);
  return out;
}

// Routing, activation packing, one engine launch for both GEMMs and the final kernel form one programmatic launch chain.
torch::Tensor moe_engine_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor r13,
                                 torch::Tensor r2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor norm_w,
                                 int64_t local_start, int64_t lc) {
  // Items hold up to 64 tokens above 128 tokens, and every expert is one small item up to 32 tokens.
  const int M = x.size(0), H = x.size(1), routes = M * TOP_K, gt = M > 128 ? 64 : 32, st = M <= 32 ? 32 : 8;
  const int max_items = std::min<int>(lc, routes) + routes / gt;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto meta = torch::empty({2 + 3 * max_items + 2 * routes + 1 + max_items + M}, x.options().dtype(torch::kInt32));
  int* mp = meta.data_ptr<int>();
  launch_pdl(route_kernel, 1, 1024, 2 * lc * sizeof(int), stream, topk_ids.data_ptr<int>(), routes, static_cast<int>(local_start),
             static_cast<int>(lc), gt, st, max_items, mp, static_cast<const int*>(nullptr));
  auto xp = torch::empty({max_items, ENG_ITEM}, x.options());
  auto interp = torch::empty({max_items, ENG_ITEM}, x.options());
  auto y = torch::empty({routes, H}, x.options().dtype(torch::kFloat32));
  auto ss_part = torch::empty({routes, H / 32}, x.options().dtype(torch::kFloat32));
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  static int grid = 0;
  if (!grid) {
    cudaFuncSetAttribute(eng_fused_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ENG_SMEM);
    cudaFuncSetAttribute(eng_fused_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, ENG_SMEM);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&grid, cudaDevAttrMultiProcessorCount, dev);
  }
  launch_pdl(eng_pack_kernel, std::min(max_items, 32) * 32, 256, 0, stream, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
             static_cast<const int*>(mp), reinterpret_cast<__nv_bfloat16*>(xp.data_ptr()), max_items, H);
  // The route kernel clears the ticket and the item counters at this offset in the same call.
  int* sync = mp + 2 + 3 * max_items + 2 * routes;
  const EngArgs args = {reinterpret_cast<const uint8_t*>(r13.data_ptr()), reinterpret_cast<const uint8_t*>(r2.data_ptr()),
                        gs13.data_ptr<float>(), gs2.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xp.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(interp.data_ptr()), y.data_ptr<float>(), mp, sync, nwp,
                        ss_part.data_ptr<float>(), static_cast<int>(local_start), H};
  // Above 128 tokens the wide form adds 64-token items, and the narrow form keeps the two-body engine code.
  launch_pdl(M > 128 ? eng_fused_kernel<true> : eng_fused_kernel<false>, grid, 512, ENG_SMEM, stream, args);
  auto out = torch::empty({M, H}, x.options());
  // At 17-32 tokens, unused dynamic shared memory caps final_part at 4 blocks per SM, so they spread over freed SMs.
  static bool fp_pad = false;
  if (!fp_pad) {
    cudaFuncSetAttribute(final_part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 47104);
    fp_pad = true;
  }
  launch_pdl(final_part_kernel, M * (H / 1024), 128, M <= 32 ? 47104 : 0, stream, y.data_ptr<float>(),
             static_cast<const int*>(mp + 2 + 3 * max_items + routes), topk_w.data_ptr<float>(), nwp,
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, static_cast<const int*>(nullptr),
             static_cast<int>(local_start), static_cast<int>(lc), ss_part.data_ptr<float>(), H / 32);
  return out;
}
"""


def _wgmma_defs():
    """This function emits C++ wrappers for wgmma m64nNk16 BF16 with A in registers, for each token count N."""
    out = ["template <int N> __device__ __forceinline__ void wgmma_m64(float* d, const uint32_t* a, uint64_t desc);"]
    for n in (8, 16, 32, 64):
        regs = n // 2
        d_list = ",".join(f"%{i}" for i in range(regs))
        a_list = ",".join(f"%{regs + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(regs))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_m64<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{.reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 '
            f'{{{d_list}}}, {{{a_list}}}, %{regs + 4}, p, 1, 1, 0;}}\\n"\n'
            f'               : {outs}\n'
            f'               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n'
            "}")
    return "\n".join(out)


def _scale_table_defs():
    """This function maps every FP8 code times 2^119 to two identical BF16 values."""
    values = []
    for code in range(256):
        magnitude = code & 127
        sign = (code & 128) << 8
        if magnitude == 127:
            bits = 0x7fff
        elif magnitude >= 8:
            bits = sign | (((127 - 7 + 119) << 7) + magnitude * 16)
        elif magnitude:
            exponent = magnitude.bit_length() - 1
            bits = sign | ((127 + 119 - 9 + exponent) << 7) | ((magnitude - (1 << exponent)) << (7 - exponent))
        else:
            bits = sign
        values.append(bits | (bits << 16))
    return ", ".join(f"0x{value:08x}u" for value in values)


CUDA_SRC = CUDA_SRC.replace("WGMMA_DEFS", _wgmma_defs())
CUDA_SRC = CUDA_SRC.replace("SCALE_TABLE_VALUES", _scale_table_defs())

CPP_SRC = """
torch::Tensor moe_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor w13,
                          torch::Tensor s13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                          torch::Tensor norm_w, int64_t local_start, int64_t lc, int64_t cfg1, int64_t cfg2, int64_t split_tokens,
                          torch::Tensor f13, torch::Tensor f2, bool sc6, bool normal);
torch::Tensor moe_engine_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor r13,
                                 torch::Tensor r2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor norm_w,
                                 int64_t local_start, int64_t lc);
"""

_ext = None


def _module():
    global _ext
    if _ext is None:
        _ext = load_inline(name="okc_moe_w4a16_v28", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           # The ptxas register usage level 10 measured 0.2-1.7% faster at seven batch sizes from 1 to 256.
                           functions=["moe_forward", "moe_engine_forward"], extra_cuda_cflags=["-O3", "-Xptxas=--register-usage-level=10", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a"])
    return _ext


# This table gives the position of each E2M1 code bit (m, e0, e1, sign) by [parity][pair], matching dq_word in CUDA_SRC.
_POS = [[[6, 7, 8, 15], [28, 29, 30, 5], [25, 26, 27, 2], [4, 0, 1, 3]],
        [[22, 23, 24, 31], [12, 13, 14, 21], [9, 10, 11, 18], [20, 16, 17, 19]]]


def _pack(w, sf):
    """Repacks codes and scales into int32 [E, N/16, K/64, 32, 4] and uint8 [E, N/16, K/128, 32, 2, 2]."""
    n_exp, n, half_k = w.shape
    k = half_k * 2
    g, c = n // 16, k // 64
    pos = torch.tensor(_POS, dtype=torch.int64, device=w.device)
    words = torch.empty((n_exp, g, c, 32, 4), dtype=torch.int32, device=w.device)
    for e in range(n_exp):
        codes = torch.stack((w[e] & 0xF, w[e] >> 4), -1).view(g, 2, 8, c, 4, 2, 4, 2)
        # This permute maps [g, rhalf, r, c, q, h, p, parity] to [g, c, r, q, rhalf, h, parity, p].
        codes = codes.permute(0, 3, 2, 4, 1, 5, 7, 6).to(torch.int64)
        bits = torch.stack([(codes >> b) & 1 for b in range(4)], -1)
        packed = (bits << pos).sum((-1, -2, -3))
        packed = torch.where(packed >= 2**31, packed - 2**32, packed)
        words[e] = packed.reshape(g, c, 32, 4).to(torch.int32)
    # This permute puts each lane's scales for two chunks in 4 bytes as [g, c/2, r, q, chunk, rhalf].
    scales = sf.view(torch.uint8).view(n_exp, g, 2, 8, c // 2, 2, 4).permute(0, 1, 4, 3, 6, 5, 2).contiguous()
    return words, scales


def _pair_layout(words, scales, gate_up):
    """Returns codes [E, pair, chunk pair, chunk, row group, lane] and scales [E, pair, chunk pair, row group, lane]."""
    n_exp, g, c = words.shape[:3]
    sc = scales.reshape(n_exp, g, c // 2, 128).view(torch.int32)
    # Gate row group i pairs with up row group i, and down row groups 2i and 2i + 1 pair.
    if gate_up:
        w = words.view(n_exp, 2, g // 2, c // 2, 2, 32, 4).permute(0, 2, 3, 4, 1, 5, 6)
        s = sc.view(n_exp, 2, g // 2, c // 2, 32).permute(0, 2, 3, 1, 4)
    else:
        w = words.view(n_exp, g // 2, 2, c // 2, 2, 32, 4).permute(0, 1, 3, 4, 2, 5, 6)
        s = sc.view(n_exp, g // 2, 2, c // 2, 32).permute(0, 1, 3, 2, 4)
    return w.contiguous(), s.contiguous()


def _direct_half_bank(words, scales, gate_up):
    """This function appends a lossless weight bank for half-size row tiles."""
    experts, pairs, chunk_pairs = words.shape[:3]
    if gate_up:
        packed = words.view(experts, pairs, chunk_pairs, 2, 2, 32, 2, 2).permute(0, 1, 6, 2, 3, 5, 4, 7)
        packed_scales = scales.view(torch.uint8).view(experts, pairs, chunk_pairs, 2, 32, 2, 2)
        packed_scales = packed_scales.permute(0, 1, 6, 2, 4, 5, 3)
    else:
        packed = words.permute(0, 1, 4, 2, 3, 5, 6)
        packed_scales = scales.permute(0, 1, 3, 2, 4)
    packed = packed.contiguous().view_as(words)
    packed_scales = packed_scales.contiguous().view(experts, -1, 4).view(torch.int32).view_as(scales)
    return torch.cat((words, packed), dim=0), torch.cat((scales, packed_scales), dim=0)


def _fused_records(words, scales):
    """This function returns lossless stage records [E, pair, stage, 576]: codes [row group, chunk, lane], then scales."""
    n_exp, pairs, stages = words.shape[:3]
    codes = words.permute(0, 1, 2, 4, 3, 5, 6).reshape(n_exp, pairs, stages, -1)
    return torch.cat((codes, scales.reshape(n_exp, pairs, stages, -1)), dim=-1).contiguous()


def _scale6_records(rec):
    """Returns stage-pair records [..., stage / 2, 1120] with 6-bit scales, or None for scale bytes outside [64, 126]."""
    scales = rec[..., 512:].contiguous().view(torch.uint8)
    if int(scales.min()) < 64 or int(scales.max()) > 126 or rec.shape[-2] % 8:
        return None
    lead = rec.shape[:-1]
    # Each field holds scale byte minus 64, so bytes 64 to 126 become 6-bit values 0 to 62 without loss.
    f = (scales.view(*lead, 2, 32, 4).transpose(-3, -2).reshape(*lead, 32, 8).to(torch.int64) - 64).unbind(-1)
    # The low word holds fields 0, 1, 4, 5 and the top four bits of fields 6 and 7.
    low = (f[6] >> 2) | (f[0] << 4) | (f[4] << 10) | ((f[7] >> 2) << 16) | (f[1] << 20) | (f[5] << 26)
    # The 16-bit half holds fields 2 and 3 and the two low bits of fields 6 and 7.
    high = (f[2] | ((f[6] & 3) << 6) | (f[3] << 8) | ((f[7] & 3) << 14)).view(*lead, 16, 2)
    pairs = high[..., 0] | (high[..., 1] << 16)
    out = torch.cat((low, pairs), dim=-1)
    out = (out - (out >> 31 << 32)).to(torch.int32).view(*lead[:-1], -1, 2, 48)
    codes = rec[..., :512].reshape(*lead[:-1], -1, 2, 512)
    return torch.cat((out[..., 0, :], out[..., 1, :], codes[..., 0, :], codes[..., 1, :]), dim=-1).contiguous()


def _records(words, scales, gate_up):
    """Returns lossless stage records [E, tile, stage, warp, 576] int32: codes [row half, chunk, lane], then scales [row half, lane]."""
    n_exp, g, c = words.shape[:3]
    sc = scales.reshape(n_exp, g, c // 2, 128).view(torch.int32)
    tiles = g // 8
    # Gate-up warps pair gate and up groups, and down warps take two adjacent groups.
    if gate_up:
        w = words.view(n_exp, 2, tiles, 4, c // 2, 2, 32, 4).permute(0, 2, 4, 3, 1, 5, 6, 7)
        s = sc.view(n_exp, 2, tiles, 4, c // 2, 32).permute(0, 2, 4, 3, 1, 5)
    else:
        w = words.view(n_exp, tiles, 4, 2, c // 2, 2, 32, 4).permute(0, 1, 4, 2, 3, 5, 6, 7)
        s = sc.view(n_exp, tiles, 4, 2, c // 2, 32).permute(0, 1, 4, 2, 3, 5)
    rec = torch.empty((n_exp, tiles, c // 2, 4, 576), dtype=torch.int32, device=words.device)
    rec[..., :512].view(n_exp, tiles, c // 2, 4, 2, 2, 32, 4).copy_(w)
    rec[..., 512:].view(n_exp, tiles, c // 2, 4, 2, 32).copy_(s)
    return rec


def _moe_state(w13_q, w13_sf, w13_gs, w2_q, w2_sf, w2_gs, norm_w):
    """This function returns the packed experts and the compiled extension."""
    state = {"ext": _module(), "gs13": w13_gs.float().contiguous(), "gs2": w2_gs.float().contiguous(),
             "norm_w": norm_w.contiguous()}
    p13, p2 = _pack(w13_q, w13_sf), _pack(w2_q, w2_sf)
    state["w13"], state["s13"] = _pair_layout(*p13, True)
    state["w2"], state["s2"] = _pair_layout(*p2, False)
    state["f13"], state["f2"] = _fused_records(state["w13"], state["s13"]), _fused_records(state["w2"], state["s2"])
    c13, c2 = _scale6_records(state["f13"]), _scale6_records(state["f2"])
    state["sc6"] = c13 is not None and c2 is not None
    if state["sc6"]:
        state["f13"], state["f2"] = c13, c2
    verify_codes, down_codes = w13_sf.view(torch.uint8), w2_sf.view(torch.uint8)
    state["normal_verify_scales"] = int(verify_codes.min()) >= 8 and int(verify_codes.max()) <= 126
    shapes = w13_q.shape[1:] == (8192, 2048) and w2_q.shape[1:] == (4096, 2048)
    # The engine decodes scales arithmetically and streams K = 4096 in 32 stages.
    state["engine"] = (shapes and state["normal_verify_scales"] and int(down_codes.min()) >= 8
                       and int(down_codes.max()) <= 126)
    if shapes:
        state["w13"], state["s13"] = _direct_half_bank(state["w13"], state["s13"], True)
        state["w2"], state["s2"] = _direct_half_bank(state["w2"], state["s2"], False)
    if state["engine"]:
        state["r13"], state["r2"] = _records(*p13, True), _records(*p2, False)
    torch.cuda.synchronize()
    return state


def _moe_call(state, x, topk_ids, topk_w, local_start, lc, cfg):
    """Returns this GPU's routed-expert output as bfloat16 [M, H], with cfg = (gate/up config, down config)."""
    return state["ext"].moe_forward(x, topk_ids, topk_w, state["w13"], state["s13"], state["gs13"], state["w2"],
                                    state["s2"], state["gs2"], state["norm_w"], local_start, lc, cfg[0], cfg[1],
                                    cfg[2] if len(cfg) > 2 else 0, state["f13"], state["f2"], state["sc6"],
                                    state["engine"])


def prepare(weights: Weights):
    return _moe_state(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"], weights["w2_sf"],
                      weights["w2_gs"], weights["post_norm_w"])


def _config(m):
    """Returns the gate-up and down kernel config codes, which pack the template parameters into decimal digits."""
    if m <= 40:
        return 6011412, 6011412
    # From 41 to 112 tokens, a down kernel with one block per SM measured 0.4-4% faster.
    if m <= 112:
        return 4100322, 1100322, 8
    return 4100322, 4100322, 8


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    x = data["hidden_states"]
    # The engine also runs at 17-32 tokens, where one item per expert avoids repeated 8-token passes.
    if state["engine"] and (x.shape[0] > 112 or 16 < x.shape[0] <= 32):
        return state["ext"].moe_engine_forward(x, data["topk_ids"], data["topk_weights"], state["r13"], state["r2"],
                                               state["gs13"], state["gs2"], state["norm_w"], cfg["local_start"],
                                               cfg["local_count"])
    kernel_cfg = _config(x.shape[0])
    if state["normal_verify_scales"] and kernel_cfg[0] == 4100322:
        kernel_cfg = (14100322, *kernel_cfg[1:])
    return _moe_call(state, x, data["topk_ids"], data["topk_weights"], cfg["local_start"], cfg["local_count"],
                     kernel_cfg)
