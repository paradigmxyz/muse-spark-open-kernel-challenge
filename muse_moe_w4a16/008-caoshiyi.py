# okc: problem=muse_moe_w4a16
"""Routed experts of Muse Spark Open (NVFP4 W4A16 SwiGLU experts + post-expert RMSNorm, weighted sum) on H200.

Own CUDA kernels (load_inline), chained with programmatic dependent launch. Every kernel derives the step's routing
itself from topk_ids (a deterministic stable counting sort in shared memory: per-expert segments of positions padded to
8, work items of up to 8 (mma.sync) or 64 (wgmma) routes of one expert), so no align kernel runs.

Up to 23 tokens: moe_gemm, both expert GEMMs in one persistent launch: w13 units (an item x MT m16 rows of w13 over
  the full K) then w2 units, each CTA's w13 units first; a w2 unit's activations wait for its item's w13 counter.
  Producer warp + 4 consumer warps (split K), cp.async.bulk + mbarrier ring, mma.sync m16n8k16 with the weights as
  the A operand (E2M1 -> bf16 by bit placement, times the exact bf16 form of the E4M3 block scale) and tokens as B;
  silu(gate) * up epilogue into the BF16 intermediate, FP32 y. From 3 tokens the CTAs first gather the routed x rows
  into 8-row blocks (one bulk copy per 8 rows per stage); 32-row units up to 8 tokens, 128-row units above. The w2
  units of the items whose w13 completes in the last round are split into k-pieces (FP32 reductions into y).
From 24 tokens: moe_wg, both GEMMs in one persistent wgmma launch: its CTAs first scatter the routed x rows into the
  core-matrix layout (grid counter), two consumer warpgroups dequantize their m16 tiles into registers and run
  m64nNk16 with all of the item's tokens as N (each weight dequantized once per item; tiles of at most 16 tokens run
  per-warp mma.sync m16n8k16 instead, B by ldmatrix from the same stage); tiles are claimed dynamically
  in wgmma width classes (one loop per class); 2 CTAs/SM whenever two fit (4-stage rings), else 1 (8 stages).
9 to 64 tokens (<= 32 local experts): moe_bws, the gather-free form of moe_wg: one route per thread routes the step
  in a few barriers, the routing warp issues the first weight stages and x rows itself, and the producer copies each
  item's activation rows straight from row-major x / inter into K-segment slots (no scatter pass, no grid barrier);
  items wider than the mma.sync widths take moe_wg's wgmma path (rows scattered into the core-matrix input right after
  the routing, per-item row counters); experts with > 32 routes are split into items as in moe_wg.
Then moe_finalize: per token, RMSNorm(y * (1 + w)) of each local route, weighted by the router weight, summed.
Weights are repacked losslessly in prepare (the same E2M1 codes and E4M3 scales, reordered into mma fragment order,
with the K columns permuted inside each k64 chunk so a lane's 16 values per row are one scale block, codes and scales
of a chunk side by side). Tile sizes and paths follow the token count (see _run)."""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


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
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


D = 4096
POST_NORM_EPS = 1e-8
# Most tokens per launch chain (the in-kernel routing tables live in shared memory); larger steps run in slices.
MAX_TOKENS = 512
# moe_wg in one pass up to this many tokens when local_count <= 32 (its route tables then fit beside the 1-CTA form's
# ring); one pass streams each touched expert once, slices would re-stream them
MAX_TOKENS_WG = 1024

_CUDA_SRC = r"""
// NVFP4 (W4A16) routed experts: in-kernel routing, two expert GEMMs (mma.sync, weights as the A operand dequantized
// in registers), post-expert norm + weighted sum.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

#ifndef TL_REC
#define TL_REC(k, p, v) ((void)0)
#endif
namespace okc {

constexpr int KD = 4096;   // hidden = expert width
constexpr int NKC = KD / 64;  // k64 chunks
constexpr int KW = 4;      // consumer warps = k64 chunks per stage
constexpr int NSLAB = NKC / KW;  // stages per unit (full K)
constexpr int MAXLC = 256;
constexpr int EF_MAX_EXPERTS = 12;
#ifndef W2KS
#define W2KS 2
#endif  // most distinct experts per step for which the weight streams use L2 evict_first

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) {
  uint32_t r;
  asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// a * (s.lo, s.lo) / a * (s.hi, s.hi): one scale register for rows g and g + 8 (ptxas folds the broadcast into an
// operand half-select)
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
  return r;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// arrive once `dep` (computed from every smem load of the stage) is available, i.e. the loads completed
__device__ __forceinline__ void mbar_arrive_after(uint64_t* bar, uint32_t dep) {
  asm volatile("{\n.reg .b32 d;\nmov.b32 d, %1;\nmbarrier.arrive.shared::cta.b64 _, [%0];\n}" ::"r"(smem_u32(bar)), "r"(dep)
               : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n }\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT%=;\n }\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void bulk_g2s_pol(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// ---------------------------------------------------------------------------------------------------------------
// Routing, computed by every CTA in shared memory from the step's topk ids (a deterministic stable counting sort, so
// every CTA and every kernel derives the same positions). Local routes are grouped by expert; each expert's segment of
// positions starts at a multiple of 8. A work item is up to `chunk` consecutive positions of one expert.
struct RouteSmem {
  int* cnt;    // [lc] routes per local expert
  int* seg;    // [lc] first position of the expert's segment
  int* ioff;   // [lc] first item of the expert
  int* ptok;   // [P] token at each position (moe_gemm: route / topk), -1 for padding
  uint16_t* pt16;  // moe_wg's tables (route_carve_wg): [P] route index at each position, 0xFFFF for padding
  int4* items; // [maxitems] (local expert, first position, count, 0)
  int* misc;   // [0] = number of items, [1] = positions used
};

__host__ __device__ inline int route_positions(int R, int lc) { return R + 7 * lc + 8; }
__host__ __device__ inline int route_maxitems(int R, int lc, int chunk) { return R / chunk + lc + 1; }
// persistent table bytes
__host__ __device__ inline int route_bytes(int R, int lc, int chunk) {
  return (3 * lc + 4 + route_positions(R, lc)) * 4 + route_maxitems(R, lc, chunk) * 16;
}
// temporary bytes (per-chunk counts + per-route info)
__host__ __device__ inline int route_tmp_bytes(int R, int lc) { return (((R + 31) / 32) * lc + R) * 4; }

__device__ __forceinline__ RouteSmem route_carve(uint8_t* p, int R, int lc, int chunk) {
  RouteSmem rs;
  rs.cnt = reinterpret_cast<int*>(p);
  rs.seg = rs.cnt + lc;
  rs.ioff = rs.seg + lc;
  rs.misc = rs.ioff + lc;
  rs.ptok = rs.misc + 4;
  const int P = route_positions(R, lc);
  uintptr_t ip = reinterpret_cast<uintptr_t>(rs.ptok + P);
  ip = (ip + 15) & ~uintptr_t(15);
  rs.items = reinterpret_cast<int4*>(ip);
  return rs;
}

// moe_wg's tables: 16-bit position -> route entries (R < 65535); gmin > 1: only the CTA's scatter slice (positions
// b + i G, G >= gmin CTAs)
__host__ __device__ inline int route_slice_wg(int R, int lc, int gmin) { return (route_positions(R, lc) + gmin - 1) / gmin; }
__host__ __device__ inline int route_bytes_wg(int R, int lc, int chunk, int gmin = 1) {
  return (3 * lc + 4) * 4 + ((route_slice_wg(R, lc, gmin) * 2 + 15) & ~15) + route_maxitems(R, lc, chunk) * 16;
}
__device__ __forceinline__ RouteSmem route_carve_wg(uint8_t* p, int R, int lc, int chunk, int gmin = 1) {
  RouteSmem rs;
  rs.cnt = reinterpret_cast<int*>(p);
  rs.seg = rs.cnt + lc;
  rs.ioff = rs.seg + lc;
  rs.misc = rs.ioff + lc;
  rs.ptok = nullptr;
  rs.pt16 = reinterpret_cast<uint16_t*>(rs.misc + 4);
  uintptr_t ip = reinterpret_cast<uintptr_t>(rs.pt16 + route_slice_wg(R, lc, gmin));
  ip = (ip + 15) & ~uintptr_t(15);
  rs.items = reinterpret_cast<int4*>(ip);
  return rs;
}

// All threads of the CTA. ids: [R] global expert ids. pos_out (optional, global): route -> position or -1.
template <bool BALLOT>
__device__ void route_build(const int* __restrict__ ids, int R, int ls, int lc, int chunk, RouteSmem rs,
                            int* __restrict__ tmp, int* __restrict__ pos_out, int* __restrict__ rpos = nullptr,
                            int tdiv = 1) {
  const int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
  if constexpr (BALLOT) {
  if (R <= 32 && lc <= 32) {  // few routes: one warp, one barrier, when every expert's routes fit one item
    __shared__ int s_fast;
    if (warp == 0) {
      int e = -1;
      if (lane < R) {
        const int d = __ldg(ids + lane) - ls;
        if (d >= 0 && d < lc) e = d;
      }
      // the present experts in ascending order, one ballot each: count, stable rank, segment start, item index
      unsigned pres = __reduce_or_sync(0xffffffffu, e >= 0 ? 1u << e : 0u);
      const unsigned lt = (1u << lane) - 1u;
      int base = 0, ni = 0, maxc = 0, mybase = 0, idx = 0, rk = 0, c = 0;
      while (pres) {
        const int xe = __ffs(pres) - 1;
        pres &= pres - 1;
        const unsigned bl = __ballot_sync(0xffffffffu, e == xe);
        const int cx = __popc(bl);
        if (e == xe) {
          rk = __popc(bl & lt);
          c = cx;
          mybase = base;
          idx = ni;
        }
        maxc = max(maxc, cx);
        base += (cx + 7) & ~7;
        ++ni;
      }
      const bool lead = e >= 0 && rk == 0;
      const bool fast = maxc <= chunk;
      const int tot = base;
      base = mybase;
      if (lane == 0) s_fast = fast;
      if (fast) {
        for (int i = lane; i < tot; i += 32) rs.ptok[i] = -1;  // positions past tot are never read
        __syncwarp();
        const int p = e >= 0 ? base + rk : -1;
        if (e >= 0) rs.ptok[p] = lane / tdiv;
        if (lane < R) {
          if (pos_out != nullptr) pos_out[lane] = p;
          if (rpos != nullptr) rpos[lane] = p;
        }
        if (lead) rs.items[idx] = make_int4(e, base, c, (idx << 8) | 1);
        if (lane == 0) {
          rs.misc[0] = ni;
          rs.misc[1] = tot;
        }
      }
    }
    __syncthreads();
    if (s_fast) return;
  }
  if (R > 32 && R <= 64 && lc <= 32) {  // RB64: 33-64 routes, two ids per lane
    __shared__ int s_fast;
    if (warp == 0) {
      // RB64: routes lane and 32 + lane (stable order: every first-half route precedes every second-half one)
      int e0 = -1, e1 = -1;
      if (lane < R) {
        const int d = __ldg(ids + lane) - ls;
        if (d >= 0 && d < lc) e0 = d;
      }
      if (lane + 32 < R) {
        const int d = __ldg(ids + lane + 32) - ls;
        if (d >= 0 && d < lc) e1 = d;
      }
      // the present experts in ascending order, one ballot pair each: count, stable rank, segment start, item index
      unsigned pres = __reduce_or_sync(0xffffffffu, (e0 >= 0 ? 1u << e0 : 0u) | (e1 >= 0 ? 1u << e1 : 0u));
      const unsigned lt = (1u << lane) - 1u;
      int base = 0, ni = 0, maxc = 0;
      int mb0 = 0, ix0 = 0, rk0 = 0, c0 = 0, mb1 = 0, ix1 = 0, rk1 = 0, c1 = 0;
      while (pres) {
        const int xe = __ffs(pres) - 1;
        pres &= pres - 1;
        const unsigned bl0 = __ballot_sync(0xffffffffu, e0 == xe), bl1 = __ballot_sync(0xffffffffu, e1 == xe);
        const int cx = __popc(bl0) + __popc(bl1);
        if (e0 == xe) {
          rk0 = __popc(bl0 & lt);
          c0 = cx;
          mb0 = base;
          ix0 = ni;
        }
        if (e1 == xe) {
          rk1 = __popc(bl0) + __popc(bl1 & lt);
          c1 = cx;
          mb1 = base;
          ix1 = ni;
        }
        maxc = max(maxc, cx);
        base += (cx + 7) & ~7;
        ++ni;
      }
      const bool fast = maxc <= chunk;
      const int tot = base;
      if (lane == 0) s_fast = fast;
      if (fast) {
        for (int i = lane; i < tot; i += 32) rs.ptok[i] = -1;  // positions past tot are never read
        __syncwarp();
        const int p0 = e0 >= 0 ? mb0 + rk0 : -1, p1 = e1 >= 0 ? mb1 + rk1 : -1;
        if (e0 >= 0) rs.ptok[p0] = lane / tdiv;
        if (e1 >= 0) rs.ptok[p1] = (lane + 32) / tdiv;
        if (lane < R) {
          if (pos_out != nullptr) pos_out[lane] = p0;
          if (rpos != nullptr) rpos[lane] = p0;
        }
        if (lane + 32 < R) {
          if (pos_out != nullptr) pos_out[lane + 32] = p1;
          if (rpos != nullptr) rpos[lane + 32] = p1;
        }
        if (e0 >= 0 && rk0 == 0) rs.items[ix0] = make_int4(e0, mb0, c0, (ix0 << 8) | 1);
        if (e1 >= 0 && rk1 == 0) rs.items[ix1] = make_int4(e1, mb1, c1, (ix1 << 8) | 1);
        if (lane == 0) {
          rs.misc[0] = ni;
          rs.misc[1] = tot;
        }
      }
    }
    __syncthreads();
    if (s_fast) return;
  }
  } else {
  if (R <= 32) {  // few routes: one warp, one barrier, when every expert's routes fit one item
    __shared__ int s_fast;
    if (warp == 0) {
      int e = -1;
      if (lane < R) {
        const int d = __ldg(ids + lane) - ls;
        if (d >= 0 && d < lc) e = d;
      }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      const int rk = __popc(peers & ((1u << lane) - 1u)), c = __popc(peers);
      const bool lead = e >= 0 && rk == 0;
      const bool fast = __reduce_max_sync(0xffffffffu, e >= 0 ? c : 0) <= chunk;
      if (lane == 0) s_fast = fast;
      int base = 0, idx = 0, tot = 0, ni = 0;
      for (int l = 0; l < R; ++l) {
        const int el = __shfl_sync(0xffffffffu, e, l), cl = __shfl_sync(0xffffffffu, c, l);
        const bool ll = __shfl_sync(0xffffffffu, lead ? 1 : 0, l) != 0;
        if (ll) {
          tot += (cl + 7) & ~7;
          ++ni;
          if (el < e) {
            base += (cl + 7) & ~7;
            ++idx;
          }
        }
      }
      if (fast) {
        for (int i = lane; i < tot; i += 32) rs.ptok[i] = -1;  // positions past tot are never read
        __syncwarp();
        const int p = e >= 0 ? base + rk : -1;
        if (e >= 0) rs.ptok[p] = lane / tdiv;
        if (lane < R) {
          if (pos_out != nullptr) pos_out[lane] = p;
          if (rpos != nullptr) rpos[lane] = p;
        }
        if (lead) rs.items[idx] = make_int4(e, base, c, (idx << 8) | 1);
        if (lane == 0) {
          rs.misc[0] = ni;
          rs.misc[1] = tot;
        }
      }
    }
    __syncthreads();
    if (s_fast) return;
  }
  }
  const int C = (R + 31) >> 5;
  int* ccount = tmp;            // [C][lc]
  int* rinfo = tmp + C * lc;    // [R]
  const int P = route_positions(R, lc);
  for (int i = tid; i < C * lc; i += nth) ccount[i] = 0;
  for (int i = tid; i < P; i += nth) rs.ptok[i] = -1;
  __syncthreads();
  for (int c = warp; c < C; c += nw) {
    const int r = c * 32 + lane;
    int e = -1;
    if (r < R) {
      const int d = __ldg(ids + r) - ls;
      if (d >= 0 && d < lc) e = d;
    }
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int rk = __popc(peers & ((1u << lane) - 1u));
    if (e >= 0 && rk == 0) ccount[c * lc + e] = __popc(peers);
    if (r < R) rinfo[r] = e < 0 ? -1 : ((e << 16) | rk);
  }
  __syncthreads();
  for (int e = tid; e < lc; e += nth) {
    int s = 0;
    for (int c = 0; c < C; ++c) {
      const int v = ccount[c * lc + e];
      ccount[c * lc + e] = s;
      s += v;
    }
    rs.cnt[e] = s;
  }
  __syncthreads();
  if (warp == 0) {
    int base = 0, ibase = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane;
      const int c = e < lc ? rs.cnt[e] : 0;
      const int pad = (c + 7) & ~7, ni = (c + chunk - 1) / chunk;
      int ps = pad, is = ni;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, ps, d), b = __shfl_up_sync(0xffffffffu, is, d);
        if (lane >= d) {
          ps += a;
          is += b;
        }
      }
      if (e < lc) {
        rs.seg[e] = base + ps - pad;
        rs.ioff[e] = ibase + is - ni;
      }
      base += __shfl_sync(0xffffffffu, ps, 31);
      ibase += __shfl_sync(0xffffffffu, is, 31);
    }
    if (lane == 0) {
      rs.misc[0] = ibase;
      rs.misc[1] = base;
    }
  }
  __syncthreads();
  for (int r = tid; r < R; r += nth) {
    const int v = rinfo[r];
    int p = -1;
    if (v >= 0) {
      const int e = v >> 16;
      p = rs.seg[e] + ccount[(r >> 5) * lc + e] + (v & 0xFFFF);
      rs.ptok[p] = r / tdiv;
    }
    if (pos_out != nullptr) pos_out[r] = p;
    if (rpos != nullptr) rpos[r] = p;
  }
  for (int e = tid; e < lc; e += nth) {
    const int c = rs.cnt[e];
    int i = rs.ioff[e];
    // .w: the expert's first item and item count (wg unit order interleaves an expert's items per tile)
    const int nk = (c + chunk - 1) / chunk;
    for (int k = 0; k < nk; ++k, ++i)
      rs.items[i] = make_int4(e, rs.seg[e] + k * chunk, min(chunk, c - k * chunk), (rs.ioff[e] << 8) | nk);
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------------
// Packed weights (prepare): per expert, per unit of MT m16 row tiles, per k64 chunk: MT * 512 B of codes
// ([m][lane][16 B]) then MT * 64 B of block scales ([lane][m][row g, row g+8]). Lane (g, t) of tile m holds rows g and
// g + 8 for physical columns 16t .. 16t+15 of the chunk (one scale block each); its word j (k16 step j) carries the
// codes of columns 16t + 4j .. +3, which the mma treats as logical k 2t, 2t+1 (cols +0, +1) and 2t+8, 2t+9 (+2, +3).
// Activations stay in natural column order: lane (g, t) reads 32 contiguous bytes of token g at column 16t.
//
// inter layout (w13 output, w2 input): element (pos, f) at ((pos / 8) * 16 + f / 256) * 2048 + (pos % 8) * 256 +
// ((f % 256) ^ ((pos & 1) << 3)): a (8-position group, 256-column stage) block is 4 KB contiguous (one copy), and odd
// positions swap the 16 B halves of each 32 B lane piece (conflict-free shared loads).
__device__ __forceinline__ size_t inter_off(int pos, int f) {
  return ((size_t)((pos >> 3) * 16 + (f >> 8))) * 2048 + (pos & 7) * 256 + ((f & 255) ^ ((pos & 1) << 3));
}

constexpr int XROW = 528;  // smem stride of a gathered token row (512 B + 16: conflict-free lane reads)

// KPS: k64 chunks per consumer warp per stage (2: half the bulk copies per byte for the 32-row units)
template <int MT, int NT, int KPS = 1>
struct GemmLay {
  static constexpr int CH = MT * 576;        // one k64 chunk of a unit
  static constexpr int WB = KW * KPS * CH;   // weights of a stage
  static constexpr int XR = KPS * 512 + 16;  // smem stride of a gathered token row (+16: conflict-free lane reads)
  static constexpr int XB = 8 * XR;  // activations of one n8 tile per stage (gathered rows or KPS 8-row blocks)
  static constexpr int STAGE = WB + NT * XB;
  static constexpr int NACC = MT * NT * 4;
  static constexpr int NSL = NKC / (KW * KPS);  // stages per unit (full K)
};

struct GemmArgs {
  const uint8_t* w13;  // packed weights [E][units][NKC][CH]
  const uint8_t* w2;
  const float* gs13;   // [E] global scales
  const float* gs2;
  const int* ids;      // [R] topk ids
  const __nv_bfloat16* xh;  // hidden [T][KD]
  __nv_bfloat16* xg;   // GATHER: the routed rows of x in the blocked layout (inter_off)
  __nv_bfloat16* inter;     // silu(gate) * up, blocked layout (inter_off)
  float* y;            // w2 output [P][KD] fp32
  int* pos_out;        // route -> position (CTA 0 writes it)
  int* gcnt;           // GATHER: CTAs done gathering (zero between steps; moe_finalize re-zeroes it)
  int* done;           // per-item finished w13 units (zero between steps; moe_finalize re-zeroes them)
  int R, topk, ls, lc, chunk;
};

template <int MT, int NT, int S, int KPS>
__host__ __device__ inline int gemm_smem_bytes(int R, int lc, int chunk) {
  using L = GemmLay<MT, NT, KPS>;
  const int ring = S * L::STAGE + (S == 3 ? 8192 : 0);  // (XR1: the 1-token instance's resident x row)
  const int tmp = route_tmp_bytes(R, lc);
  const int base = ((ring > tmp ? ring : tmp) + 15) & ~15;
  return base + 2 * S * 8 + KW * L::NACC * 32 * 4 + route_bytes(R, lc, chunk) + 32;
}
template <int MT, int NT, int S, int KPS>
__host__ __device__ inline int gemm_smem_bytes_ep(int R, int lc, int chunk) {
  return gemm_smem_bytes<MT, NT, S, KPS>(R, lc, chunk);
}

// Both expert GEMMs of the step in one persistent launch (mma.sync, weights as A). Units: (item, MT m16 row tiles, full
// K), the w13 units item-major (early items finish early), then the w2 units, assigned round-robin; every CTA takes its
// w13 units first, so the w2 producers' waits on their item's w13 counter always resolve (all CTAs are co-resident).
// A producer warp streams stages of KW k64 chunks (weights + scales, then the item's activation rows) through an
// S-deep ring; consumer warp kq takes chunk kq of each stage (split K, reduced through shared memory at the unit end).
// w13 epilogue: silu(gate) * up into the blocked intermediate; w2: FP32 y. GATHER: every CTA first copies its slice of
// the routed x rows into 8-row blocks, so a stage needs one bulk copy per 8 rows (else one 512 B copy per row).
template <bool GATHER, int MT, int NT, int S, int KPS, bool DY = false>
__device__ __forceinline__ void moe_gemm_body(GemmArgs A) {
  constexpr bool EPW = !GATHER;  // epilogue warp
  // DY2 (direct-row builds): units after the first claimed from a step counter (see the producer)
  constexpr bool DYN = !GATHER && S == 4 && DY;  // (the 1-token instance keeps static units: balanced, claims cost)
  __shared__ int s_uid[16];       // DY2: the CTA's unit ids by sequence number (producer -> consumers, epilogue)
  __shared__ uint64_t s_ubar;     // DY2: one arrive per published id (unit 1, 2, ..., then -1)
  // DX (the 128-row config): no gather pass / grid barrier; w13 stages copy the routed x rows directly
  constexpr bool DX = GATHER && MT == 8 && S == 2 && NT == 1 && KPS == 1;
  using L = GemmLay<MT, NT, KPS>;
  constexpr int CH = L::CH, WB = L::WB, XB = L::XB, STAGE = L::STAGE, NACC = L::NACC, NSLK = L::NSL, XR = L::XR;
  // activation bytes of a stage: gathered rows (KPS x 512 B each) or the item's 8-row blocks (KPS = 1: the rows' prefix
  // of the block; KPS = 2: both 4 KB blocks of every 8-position group, one copy)
  auto xbytes = [&](bool rows, int cnt) { return rows ? cnt * 512 * KPS : KPS == 1 ? cnt * 512 : ((cnt + 7) >> 3) * 8192; };
  constexpr int UPP1 = 8192 / (16 * MT), UPP2 = 4096 / (16 * MT);
  extern __shared__ __align__(128) uint8_t smem[];
  // XR1 (the 1-token instance): the token's x row resident behind the ring, copied once with the first w13 stage
  constexpr bool XR1 = !GATHER && S == 3;
  constexpr bool IRC = !GATHER && S == 3;  // IR: row-major intermediate, w2 stages copy route rows
  const int ring = S * STAGE + (XR1 ? 8192 : 0), tmpb = route_tmp_bytes(A.R, A.lc);
  uint8_t* after = smem + (((ring > tmpb ? ring : tmpb) + 15) & ~15);
  uint64_t* full = reinterpret_cast<uint64_t*>(after);
  uint64_t* empty = full + S;
  float* red = reinterpret_cast<float*>(empty + S);  // [KW][NACC][32]
  RouteSmem rs = route_carve(reinterpret_cast<uint8_t*>(red + KW * NACC * 32), A.R, A.lc, A.chunk);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == KW * 32) {  // (the producer's lane 0: EH uses the barriers before route_build's __syncthreads)
    for (int i = 0; i < S; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], KW);
    }
    if (DYN) mbar_init(&s_ubar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  pdl_wait();  // the previous step (eager chains) is complete: the counters are shared
  // EH: a 1-token step's first S stages issued before the routing (see mk_eh.py)
  int eh_pre = 0;
  if constexpr (!GATHER && S == 3) {
    if (warp == KW && A.R <= A.topk && A.R <= 8 && A.lc <= 32) {
      int e = -1;
      if (lane < A.R) {
        const int d = __ldg(A.ids + lane) - A.ls;
        if (d >= 0 && d < A.lc) e = d;
      }
      const unsigned pres = __reduce_or_sync(0xffffffffu, e >= 0 ? 1u << e : 0u);
      const int u0 = blockIdx.x;
      if (u0 < __popc(pres) * UPP1) {
        const int ii = u0 / UPP1, tile = u0 - ii * UPP1;
        unsigned p = pres;
        for (int k = 0; k < ii; ++k) p &= p - 1;
        const int xe = __ffs(p) - 1;
        const int cnt = __popc(__ballot_sync(0xffffffffu, e == xe));
        if (lane == 0) {
          const uint64_t pol = policy_evict_first();
          const uint8_t* wsrc = A.w13 + ((size_t)(xe + A.ls) * UPP1 + tile) * NKC * CH;
          for (int it = 0; it < S; ++it) {
            uint8_t* st = smem + it * STAGE;
            mbar_expect_tx(&full[it], WB + (it == 0 ? 8192 : 0));
            bulk_g2s_pol(st, wsrc + (size_t)it * WB, WB, &full[it], pol);
            if (it == 0) bulk_g2s(smem + S * STAGE, A.xh, 8192, &full[0]);  // XR1: the token's row (every route is token 0)
          }
        }
        eh_pre = S;
      }
    }
  }
  // (ballot fast path only in the direct-row build: the gathered builds keep their code)
  route_build<!GATHER>(A.ids, A.R, A.ls, A.lc, A.chunk, rs, reinterpret_cast<int*>(smem), blockIdx.x == 0 ? A.pos_out : nullptr,
                        nullptr, A.topk);
  const int ni = rs.misc[0];
  // w2 units of the items whose w13 units reach the last w13 round run in a thin final phase (their w13 completes
  // last): they are split into W2KS k-pieces (more CTAs stream them), accumulated by FP32 reductions into y (zeroed by
  // the item's w13 units, before the item's completion counter is released)
  const int G = gridDim.x, total1 = ni * UPP1;
  // (32-row-unit configs only: with 128-row units the split's reductions cost more than the thin phase)
  const int isplit = MT != 2 ? ni : max(0, min(ni, (((total1 + G - 1) / G - 1) * G) / UPP1));  // (>= 0: steps without local routes)
  constexpr int KS = GATHER ? W2KS : 2;  // direct-row path: w2 tail K-halves (measured: 4 / 8 pieces slower)
  const int total2a = isplit * UPP2, total = total1 + total2a + (ni - isplit) * UPP2 * KS;
  auto decode = [&](int u, bool& m1, int& tile, int& ii, int& sl0, int& nsl, bool& split) {
    m1 = u < total1;
    split = false;
    sl0 = 0;
    nsl = NSLK;
    if (m1) {
      ii = u / UPP1;
      tile = u - ii * UPP1;
    } else if (MT != 2 || u - total1 < total2a) {
      const int v = u - total1;
      ii = v / UPP2;
      tile = v - ii * UPP2;
    } else {
      const int v = u - total1 - total2a, per = UPP2 * KS;
      ii = isplit + v / per;
      const int r = v - (ii - isplit) * per;
      tile = r / KS;
      nsl = NSLK / KS;
      sl0 = (r - tile * KS) * nsl;
      split = true;
    }
  };
  if constexpr (GATHER && !DX) {  // this CTA's slice of the routed rows of x, into the blocked layout
    const int pend = rs.misc[1];
    for (int p = blockIdx.x; p < pend; p += gridDim.x) {
      const int r = rs.ptok[p];
      if (r < 0) continue;
      const __nv_bfloat16* xr = A.xh + (size_t)r * KD;
      for (int f = threadIdx.x * 8; f < KD; f += blockDim.x * 8)
        *reinterpret_cast<uint4*>(A.xg + inter_off(p, f)) = *reinterpret_cast<const uint4*>(xr + f);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(A.gcnt, 1);
  }

  if constexpr (EPW) {
  if (warp == KW + 1) {  // epilogue warp: reduce the consumers' partials, write the unit's outputs, release
    constexpr int NB = (KW + 1) * 32;
    const int g = lane >> 2, t = lane & 3;
    const int nun = (int)blockIdx.x < total ? (total - 1 - (int)blockIdx.x) / G + 1 : 0;
    int j = 0;
    for (int u = blockIdx.x; u >= 0 && u < total; ++j) {
      bool m1, split;
      int tile, ii, sl0, nsl;
      decode(u, m1, tile, ii, sl0, nsl, split);
      const int4 item = rs.items[ii];
      const int e = item.x + A.ls, start = item.y, cnt = item.z;
      const int nt = (cnt + 7) >> 3;
      const float sc = __ldg((m1 ? A.gs13 : A.gs2) + e) * 8192.f;  // 2^13 (the dequant's 2^-126 * 2^113)
      bar_sync(2, NB);
      // the next unit: DY2 from the ring (the consumers read it from the producer before this barrier)
      const int un = DYN ? s_uid[(j + 1) & 15] : u + G;
      const float* rb = red;
      float v[MT][NT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
        {  // partials as float4 per (warp, tile, lane)
            float4 a = reinterpret_cast<const float4*>(rb)[(m * NT + n) * 32 + lane];
#pragma unroll
            for (int r = 1; r < KW; ++r) {
              const float4 b = reinterpret_cast<const float4*>(rb)[(r * (NACC / 4) + (m * NT + n)) * 32 + lane];
              a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            v[m][n][0] = a.x * sc; v[m][n][1] = a.y * sc; v[m][n][2] = a.z * sc; v[m][n][3] = a.w * sc;
          }
      if (DYN ? un >= 0 : j + 1 < nun) bar_arrive(3, NB);  // buffer free for the next unit
#pragma unroll
      for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if (n >= nt) continue;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int i = n * 8 + 2 * t + h;
            if (i < cnt) {
              const int p = start + i;
              if (m1) {  // rows g / g + 8 are gate / up of feature f
                const int f = tile * (8 * MT) + m * 8 + g;
                const float gt = v[m][n][h], up = v[m][n][2 + h];
                // IR: the 1-token instance keeps the intermediate row-major (its w2 stages copy route rows)
                A.inter[IRC ? (size_t)p * KD + f : inter_off(p, f)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
              } else {
                const int f = tile * (16 * MT) + m * 16 + g;
                if (MT == 2 && split) {
                  atomicAdd(A.y + (size_t)p * KD + f, v[m][n][h]);
                  atomicAdd(A.y + (size_t)p * KD + f + 8, v[m][n][2 + h]);
                } else {
                  A.y[(size_t)p * KD + f] = v[m][n][h];
                  A.y[(size_t)p * KD + f + 8] = v[m][n][2 + h];
                }
              }
            }
          }
        }
      }
      if (m1) {
        if (MT == 2 && ii >= isplit) {  // this unit's slice of the item's y rows, zeroed for the split w2 pieces
          constexpr int FS = KD / UPP1;
          for (int q = lane; q < cnt * FS; q += 32) A.y[(size_t)(start + q / FS) * KD + tile * FS + q % FS] = 0.f;
        }
        __syncwarp();
        if (lane == 0) red_release_add(A.done + ii, 1);  // after the __syncwarp: every lane's stores
      }
      u = un;
    }
    return;
  }
  }
  if (warp == KW) {  // producer
    pdl_trigger();
    if (lane == 0) {
      // L2 policy of the weight streams by the step's weight bytes (cold-L2 ring, measured): evict_first is faster up
      // to ~8 distinct experts (2-3 us: fewer dirty-line write-backs), no hint above (evict_first 2-4% slower; an
      // explicit evict_normal policy is slower still)
      // (the 32-row-unit configs, <= 8 tokens, always touch few experts: evict_first, no per-copy branch)
      int nexp = 0;
      if (MT == 8)
        for (int i = 0; i < ni; ++i) nexp += (rs.items[i].w >> 8) == i;
      const bool ef = MT != 8 || nexp <= EF_MAX_EXPERTS;
      const uint64_t pol = policy_evict_first();
      int it = 0;
      if (GATHER && !DX) {  // weights of the first S stages before waiting for every CTA's rows (static data)
        for (int u = blockIdx.x; u < total && it < S; u += gridDim.x) {
          bool m1, split;
          int tile, ii, sl0, nsl;
          decode(u, m1, tile, ii, sl0, nsl, split);
          const int4 item = rs.items[ii];
          const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + ((size_t)(item.x + A.ls) * (m1 ? UPP1 : UPP2) + tile) * NKC * CH;
          for (int sl = sl0; sl < sl0 + nsl && it < S; ++sl, ++it) {
            mbar_expect_tx(&full[it], WB + xbytes(false, item.z));
            if (ef) bulk_g2s_pol(smem + it * STAGE, wsrc + (size_t)sl * WB, WB, &full[it], pol); else bulk_g2s(smem + it * STAGE, wsrc + (size_t)sl * WB, WB, &full[it]);
          }
        }
        while (ld_acquire(A.gcnt) < (int)gridDim.x) __nanosleep(32);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        it = 0;
      }
      if constexpr (GATHER && MT == 8 && S == 2 && NT == 1 && KPS == 1) {
        // lean loop for the 128-row config (no split units): rounds of S stages with compile-time slots, constant
        // pointer strides, the w2 readiness check hoisted (large_t's producer-issue finding in moe_wg)
        uint32_t ph = 0;    // parity of the current round of S stages
        bool first = !DX;  // the first round's weights were issued before the gather barrier
        for (int u = blockIdx.x; u < total; u += gridDim.x) {
          const bool m1 = u < total1;
          const int v = m1 ? u : u - total1;
          const int ii = m1 ? v / UPP1 : v / UPP2;
          const int tile = m1 ? v - ii * UPP1 : v - ii * UPP2;
          const int4 item = rs.items[ii];
          const uint32_t xb = item.z * 512;
          const uint8_t* wp = (m1 ? A.w13 : A.w2) + ((size_t)(item.x + A.ls) * (m1 ? UPP1 : UPP2) + tile) * NKC * CH;
          const uint8_t* xp = reinterpret_cast<const uint8_t*>(m1 ? A.xg : A.inter) + (size_t)(item.y >> 3) * 16 * 4096;
          const uint8_t* xr[8];  // DX: the item's x rows (w13 units)
          if (DX && m1) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
              xr[i] = reinterpret_cast<const uint8_t*>(A.xh) + (size_t)rs.ptok[item.y + (i < item.z ? i : 0)] * KD * 2;
          }
          bool ready = m1;
#pragma unroll 1
          for (int r = 0; r < NSLK / S; ++r, ph ^= 1u) {
#pragma unroll
            for (int s = 0; s < S; ++s) {
              uint8_t* st = smem + s * STAGE;
              if (!first) {
                mbar_wait(&empty[s], ph ^ 1u);
                mbar_expect_tx(&full[s], WB + xb);
                if (ef) bulk_g2s_pol(st, wp, WB, &full[s], pol); else bulk_g2s(st, wp, WB, &full[s]);
              }
              if (!ready) {  // w2 unit: its activations are this item's w13 output
                while (ld_acquire(A.done + ii) < UPP1) __nanosleep(32);
                asm volatile("fence.proxy.async.global;" ::: "memory");
                ready = true;
              }
              if (DX && m1) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                  if (i < item.z) bulk_g2s(st + WB + i * XR, xr[i] + (size_t)(r * S + s) * 512, 512, &full[s]);
              } else {
                bulk_g2s(st + WB, xp, xb, &full[s]);
              }
              wp += WB;
              xp += 4096;
            }
            first = false;
          }
        }
      } else {
      int wa = 0;  // WA: stages after `it` whose weights are already issued
      bool xr1 = eh_pre > 0;  // XR1: the resident x row is issued
      int cu = 0, csl = 0, c0 = 0, cn = 0;
      int jn = 0, unext = total;  // DY2: units of this CTA so far, the claimed next unit
      for (int u = blockIdx.x; u < total; u = DYN ? unext : u + (int)gridDim.x, ++jn) {
        bool m1, split;
        int tile, ii, sl0, nsl;
        decode(u, m1, tile, ii, sl0, nsl, split);
        if (DYN && jn > 0) {  // publish (consumers wait for it at their previous unit's last stage)
          s_uid[jn & 15] = u;
          mbar_arrive(&s_ubar);
        }
        const int4 item = rs.items[ii];
        const int cnt = item.z, nt = (cnt + 7) >> 3;
        const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + ((size_t)(item.x + A.ls) * (m1 ? UPP1 : UPP2) + tile) * NKC * CH;
        const uint8_t* bsrc = reinterpret_cast<const uint8_t*>(m1 ? A.xg : A.inter);  // blocked activations
        bool ready = m1;
        for (int sl = sl0; sl < sl0 + nsl; ++sl, ++it) {
          if (DYN && sl == sl0 + max(0, nsl - 3)) unext = (int)gridDim.x + atomicAdd(A.gcnt, 1);  // DY2 claim
          if (it < eh_pre) continue;  // EH: issued before the routing
          const int s = it % S;
          uint8_t* st = smem + s * STAGE;
          if (!GATHER && wa > 0) {
            --wa;  // weights + expect_tx issued ahead (WA)
          } else if (!GATHER || it >= S) {
            if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
            mbar_expect_tx(&full[s], WB + ((XR1 && m1) ? (xr1 ? 0 : 8192) : xbytes(!GATHER && (m1 || IRC), cnt)));
            if (ef) bulk_g2s_pol(st, wsrc + (size_t)sl * WB, WB, &full[s], pol); else bulk_g2s(st, wsrc + (size_t)sl * WB, WB, &full[s]);
          }
          if (XR1 && m1) {
            if (!xr1) bulk_g2s(smem + S * STAGE, A.xh, 8192, &full[s]);
            xr1 = true;
          } else if (!GATHER && m1) {  // the item's x rows, one 512 B copy each
            for (int i = 0; i < cnt; ++i) {
              const int tok = S == 3 ? 0 : rs.ptok[item.y + i];  // (the 1-token instance: token 0)
              bulk_g2s(st + WB + (i >> 3) * XB + (i & 7) * XR,
                       reinterpret_cast<const uint8_t*>(A.xh) + ((size_t)tok * KD + sl * 256 * KPS) * 2, 512 * KPS,
                       &full[s]);
            }
          } else {
            if (!ready) {  // w2 unit: its activations are this item's w13 output
              if (!GATHER && S == 3) {  // (1-token instance only)
                // WA: while the counter is pending, the following stages' weights into the ring slots as they free up
                if (wa == 0) { cu = u; csl = sl; c0 = sl0; cn = nsl; }  // cursor: the last stage with issued weights
                while (ld_acquire(A.done + ii) < UPP1) {
                  bool issued = false;
                  if (wa < S - 1) {
                    int nu = cu, nslc = csl + 1, n0 = c0, nn = cn;
                    bool nm1 = false, nsp;
                    int ntile, nii;
                    if (nslc >= c0 + cn) {  // (DY2: never reached: a WA wait is at a unit's first stage, units >= 4 stages)
                      nu = DYN ? total : cu + (int)gridDim.x;
                      if (nu < total) decode(nu, nm1, ntile, nii, n0, nn, nsp);
                      nslc = n0;
                    }
                    const int j = it + wa + 1, sj = j % S;
                    if (nu < total && (j < S || mbar_test(&empty[sj], ((j / S) & 1) ^ 1))) {
                      decode(nu, nm1, ntile, nii, n0, nn, nsp);
                      const int4 nitem = rs.items[nii];
                      const uint8_t* nw = (nm1 ? A.w13 : A.w2) + ((size_t)(nitem.x + A.ls) * (nm1 ? UPP1 : UPP2) + ntile) * NKC * CH;
                      mbar_expect_tx(&full[sj], WB + ((XR1 && nm1) ? 0 : xbytes(nm1 || IRC, nitem.z)));
                      if (ef) bulk_g2s_pol(smem + sj * STAGE, nw + (size_t)nslc * WB, WB, &full[sj], pol);
                      else bulk_g2s(smem + sj * STAGE, nw + (size_t)nslc * WB, WB, &full[sj]);
                      ++wa;
                      cu = nu; csl = nslc; c0 = n0; cn = nn;
                      issued = true;
                    }
                  }
                  if (!issued) __nanosleep(32);
                }
              } else
              while (ld_acquire(A.done + ii) < UPP1) __nanosleep(32);
              asm volatile("fence.proxy.async.global;" ::: "memory");
              ready = true;
            }
            if (IRC) {  // IR: each route's row slice of the row-major intermediate
              for (int i = 0; i < cnt; ++i)
                bulk_g2s(st + WB + (i >> 3) * XB + (i & 7) * XR,
                         reinterpret_cast<const uint8_t*>(A.inter) + ((size_t)(item.y + i) * KD + sl * 256 * KPS) * 2,
                         512 * KPS, &full[s]);
            } else
            for (int n = 0; n < nt; ++n)  // the item's rows of each 8-position block (a prefix of it)
              bulk_g2s(st + WB + n * XB, bsrc + ((size_t)((item.y >> 3) + n) * 16 + sl * KPS) * 4096,
                       KPS == 1 ? min(8, cnt - n * 8) * 512 : 8192, &full[s]);
          }
        }
      }
      if (DYN && jn > 0) {  // DY2: no further unit
        s_uid[jn & 15] = -1;
        mbar_arrive(&s_ubar);
      }
      }
    }
    return;
  }

  // consumers: warp kq takes k64 chunk kq of every stage
  const int kq = warp;
  const int g = lane >> 2, t = lane & 3;
  int it = 0, jl = 0;
  int unc = -1;  // DY2: the next unit (read at the current unit's last stage)
  for (int u = blockIdx.x, jc = 0; u >= 0 && u < total; u = DYN ? unc : u + (int)gridDim.x, ++jc) {
    bool m1, split;
    int tile, ii, sl0, nsl;
    decode(u, m1, tile, ii, sl0, nsl, split);
    const int4 item = rs.items[ii];
    const int e = item.x + A.ls, start = item.y, cnt = item.z;
    const int nt = (cnt + 7) >> 3;
    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[m][n][q] = 0.f;
    // (direct-row build: the stage loop is compiled once per activation layout, so the x loads and their addresses are
    // not predicated per stage)
    // lane offsets inside a stage (direct-row build: hoisted)
    const uint32_t o_w = kq * CH + lane * 16, o_s = kq * CH + MT * 512 + lane * 4;
    const uint32_t o_xr = WB + g * XR + kq * 128 + t * 32, o_xb = WB + g * 512 + kq * 128 + t * 32 + ((g & 1) << 4);
    // U1 (DX): w13 units read dense route rows (XR stride), w2 units the 8-row inter blocks (odd rows' halves swapped)
    const uint32_t ox0 = m1 ? WB + g * XR + kq * 128 + t * 32 : WB + g * 512 + kq * 128 + t * 32 + ((g & 1) << 4);
    const uint32_t ox1 = m1 ? ox0 + 16 : (WB + g * 512 + kq * 128 + t * 32) + (((g & 1) << 4) ^ 16);
    auto stage_loop = [&](auto rows_c) {
      constexpr bool rows = decltype(rows_c)::value;
#pragma unroll 1
    for (int sl = 0; sl < nsl; ++sl, ++it) {
      const int s = GATHER ? it % S : (int)((unsigned)it % S);
      mbar_wait(&full[s], GATHER ? (it / S) & 1 : ((unsigned)it / S) & 1);
      const uint8_t* st = smem + s * STAGE;
      uint4 cwk[KPS][MT];
      uint32_t cswk[KPS][(MT + 1) / 2];
      uint4 cxk[KPS][NT][2];
#pragma unroll
      for (int j2 = 0; j2 < KPS; ++j2) {  // chunk cc = kq + KW j2 of the stage
        const int cc = kq + KW * j2;
#pragma unroll
        for (int m = 0; m < MT; ++m)
          cwk[j2][m] = *reinterpret_cast<const uint4*>(GATHER ? st + cc * CH + m * 512 + lane * 16 : st + o_w + j2 * KW * CH + m * 512);
        if constexpr (MT == 8) {
          const uint4 v = *reinterpret_cast<const uint4*>(st + cc * CH + MT * 512 + lane * 16);
          cswk[j2][0] = v.x; cswk[j2][1] = v.y; cswk[j2][2] = v.z; cswk[j2][3] = v.w;
        } else if constexpr (MT == 4) {
          const uint2 v = *reinterpret_cast<const uint2*>(st + cc * CH + MT * 512 + lane * 8);
          cswk[j2][0] = v.x; cswk[j2][1] = v.y;
        } else {
          static_assert(MT == 2, "MT 2, 4 or 8");
          cswk[j2][0] = *reinterpret_cast<const uint32_t*>(GATHER ? st + cc * CH + MT * 512 + lane * 4 : st + o_s + j2 * KW * CH);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if (NT == 1 || n < nt) {
            if (!GATHER && rows) {
              const uint8_t* xp = (XR1 && m1) ? smem + S * STAGE + kq * 128 + t * 32 + sl * 512 * KPS + j2 * KW * 128
                                      : st + o_xr + j2 * KW * 128;
              cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp);
              cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + 16);
            } else if (!GATHER) {
              const uint8_t* xp = st + j2 * 4096;
              cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp + o_xb);
              cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + (o_xb ^ 16));
            } else if (DX) {  // U1: per-unit x offsets (rows or blocks), one stage loop
              cxk[j2][n][0] = *reinterpret_cast<const uint4*>(st + ox0);
              cxk[j2][n][1] = *reinterpret_cast<const uint4*>(st + ox1);
            } else if (rows) {
              const uint8_t* xp = st + WB + n * XB + g * XR + cc * 128 + t * 32;
              cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp);
              cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + 16);
            } else {  // 8-row block: odd rows have the two 16 B halves of each 32 B lane piece swapped
              const uint8_t* xp = st + WB + n * XB + j2 * 4096 + g * 512 + kq * 128 + t * 32;
              const int sw = (g & 1) << 4;
              cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp + sw);
              cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + (sw ^ 16));
            }
          }
        }
      }
      // DY2: the next unit's id (published by the producer, normally long ago), read BEFORE this unit's last stage
      // is released: the producer cannot then finish the next unit (>= S stages) and publish the one after it
      // before this wait (one arrive per phase of s_ubar at most ahead: parity-safe)
      if (DYN && sl == nsl - 1) {
        mbar_wait(&s_ubar, jc & 1);
        unc = s_uid[(jc + 1) & 15];
      }
      {  // the stage is in registers: hand it back to the producer before the math
        uint32_t dep = 0;
#pragma unroll
        for (int j2 = 0; j2 < KPS; ++j2) {
          dep ^= cswk[j2][0];
#pragma unroll
          for (int m = 0; m < MT; ++m) dep ^= cwk[j2][m].x;
#pragma unroll
          for (int n = 0; n < NT; ++n)
            if (NT == 1 || n < nt) dep ^= cxk[j2][n][0].x ^ cxk[j2][n][1].x;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive_after(&empty[s], dep);
      }
#pragma unroll
      for (int j2 = 0; j2 < KPS; ++j2) {
      const uint4* cw = cwk[j2];
      const uint32_t* csw = cswk[j2];
      uint4 (&cx)[NT][2] = cxk[j2];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        // block scales of rows g, g + 8 -> bf16x2 (s, s) * 2^113 (normal non-negative E4M3)
        const uint32_t sw = csw[m >> 1];
        const uint32_t b0 = (m & 1) * 2, b1 = b0 + 1;
        // (s_g, s_g8) in one register; the multiplies select their half
        const uint32_t sb = prmt(sw, 0u, b0 | (4u << 4) | (b1 << 8) | (4u << 12)) * 16u + 0x74807480u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? cw[m].x : j == 1 ? cw[m].y : j == 2 ? cw[m].z : cw[m].w;
          constexpr uint32_t P = 0x81C081C0u;
          const uint32_t a0 = hmul2_lo(q & P, sb);
          const uint32_t a1 = hmul2_hi(rotr(q, 3) & P, sb);
          const uint32_t a2 = hmul2_lo(rotr(q, 6) & P, sb);
          const uint32_t a3 = hmul2_hi(((q & 0x001B001Bu) * 0x1084u) & P, sb);
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            if (NT == 1 || n < nt) {
              const uint32_t bb0 = j < 2 ? (j == 0 ? cx[n][0].x : cx[n][0].z) : (j == 2 ? cx[n][1].x : cx[n][1].z);
              const uint32_t bb1 = j < 2 ? (j == 0 ? cx[n][0].y : cx[n][0].w) : (j == 2 ? cx[n][1].y : cx[n][1].w);
              mma_bf16(acc[m][n], a0, a1, a2, a3, bb0, bb1);
            }
          }
        }
      }
      }
    }
    };
    if (!GATHER && (m1 || IRC)) stage_loop(std::true_type{}); else stage_loop(std::false_type{});
    if constexpr (EPW) {  // partials to the epilogue warp (one buffer), straight on to the next unit
      constexpr int NB = (KW + 1) * 32;
      if (jl >= 1) bar_sync(3, NB);
      float* rb = red;
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
          reinterpret_cast<float4*>(rb)[(kq * (NACC / 4) + (m * NT + n)) * 32 + lane] =
              make_float4(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
      bar_arrive(2, NB);
      ++jl;
      continue;
    }
    // reduce the KW warps' partial sums; warp kq finishes the (m, n) tiles with (m * NT + n) % KW == kq
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) red[(kq * NACC + (m * NT + n) * 4 + q) * 32 + lane] = acc[m][n][q];
    bar_sync(1, KW * 32);
    const float sc = __ldg((m1 ? A.gs13 : A.gs2) + e) * 8192.f;  // 2^13 (the dequant's 2^-126 * 2^113)
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if ((m * NT + n) % KW != kq || n >= nt) continue;
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float a = 0.f;
#pragma unroll
          for (int r = 0; r < KW; ++r) a += red[(r * NACC + (m * NT + n) * 4 + q) * 32 + lane];
          v[q] = a * sc;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = n * 8 + 2 * t + h;
          if (i < cnt) {
            const int p = start + i;
            if (m1) {  // rows g / g + 8 are gate / up of feature f
              const int f = tile * (8 * MT) + m * 8 + g;
              const float gt = v[h], up = v[2 + h];
              A.inter[inter_off(p, f)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
            } else {
              const int f = tile * (16 * MT) + m * 16 + g;
              if (MT == 2 && split) {
                atomicAdd(A.y + (size_t)p * KD + f, v[h]);
                atomicAdd(A.y + (size_t)p * KD + f + 8, v[2 + h]);
              } else {
                if constexpr (GATHER) {  // bf16 y (the 128-row build has no split w2 pieces)
                  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(A.y);
                  yb[(size_t)p * KD + f] = __float2bfloat16(v[h]);
                  yb[(size_t)p * KD + f + 8] = __float2bfloat16(v[2 + h]);
                } else {
                  A.y[(size_t)p * KD + f] = v[h];
                  A.y[(size_t)p * KD + f + 8] = v[2 + h];
                }
              }
            }
          }
        }
      }
    }
    if (MT == 2 && m1 && ii >= isplit) {  // this unit's slice of the item's y rows, zeroed for the split w2 pieces' reductions
      constexpr int FS = KD / UPP1;
      for (int q = threadIdx.x; q < cnt * FS; q += KW * 32)
        A.y[(size_t)(start + q / FS) * KD + tile * FS + q % FS] = 0.f;
    }
    bar_sync(1, KW * 32);
    if (m1 && threadIdx.x == 0) red_release_add(A.done + ii, 1);  // after the bar_sync: every warp's stores
  }
}

template <bool GATHER, int MT, int NT, int S, int KPS, bool DY = false>
__global__ void __launch_bounds__(GATHER ? 160 : 192) moe_gemm(GemmArgs A) { moe_gemm_body<GATHER, MT, NT, S, KPS, DY>(A); }
// the 3-CTA/SM direct-row launch: register cap by __maxnreg__ only (72 regs, lane offsets kept live)
template <int MT, int NT, int S, int KPS, bool DY = false>
__global__ void __maxnreg__(96) moe_gemm_r3(GemmArgs A) { moe_gemm_body<false, MT, NT, S, KPS, DY>(A); }

// The positions of token tok's local routes (the same positions route_build gives: experts' segments padded to 8,
// stable route order within an expert), computed by the CTA from the step's topk ids. All threads; returns in spos.
__device__ void token_positions(const int* __restrict__ ids, int R, int topk, int ls, int lc, int tok, int* hist,
                                int* rank, int* mye, int* spos) {
  constexpr int MAXPT = 8;  // ids per thread: R <= 8 * blockDim.x (moe_finalize: 512 threads, R <= 4096)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nth = blockDim.x;
  int ev[MAXPT];
#pragma unroll
  for (int k = 0; k < MAXPT; ++k) {  // every id load first (one round trip)
    const int r = tid + k * nth;
    ev[k] = r < R ? __ldg(ids + r) - ls : -1;
  }
  for (int i = tid; i < lc; i += nth) hist[i] = 0;
  if (tid < 8) {
    rank[tid] = 0;
    int e = -1;
    if (tid < topk) {
      const int d = __ldg(ids + tok * topk + tid) - ls;
      if (d >= 0 && d < lc) e = d;
    }
    mye[tid] = e;
  }
  __syncthreads();
  int me[8], rk[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    me[s] = mye[s];
    rk[s] = 0;
  }
  const int r0 = tok * topk;
#pragma unroll
  for (int k = 0; k < MAXPT; ++k) {
    const int e = ev[k], r = tid + k * nth;
    if (e >= 0 && e < lc) {
      atomicAdd(&hist[e], 1);
#pragma unroll
      for (int s = 0; s < 8; ++s) rk[s] += (e == me[s] && r < r0 + s) ? 1 : 0;
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    int v = rk[s];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0 && v) atomicAdd(&rank[s], v);
  }
  __syncthreads();
  if (warp == 0) {  // segment starts: exclusive prefix of the padded counts (lane-strided over the experts)
    int base = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane;
      const int pad = e < lc ? (hist[e] + 7) & ~7 : 0;
      int ps = pad;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, ps, d);
        if (lane >= d) ps += a;
      }
      if (e < lc) hist[e] = base + ps - pad;  // hist now holds the segment starts
      base += __shfl_sync(0xffffffffu, ps, 31);
    }
  }
  __syncthreads();
  if (tid < 8) {
    const int e = mye[tid];
    spos[tid] = e >= 0 ? hist[e] + rank[tid] : -1;
  }
  __syncthreads();
}

// Many tokens (the moe_wg path): the token's local routes compacted, the first NV kept in registers (one pass over
// y), any further ones re-read for the combine; small enough for 2 CTAs per SM (one wave up to 2 x #SMs tokens).
__global__ void __launch_bounds__(512, 2) moe_finalize_c(const float* __restrict__ y, const int* __restrict__ ids, int R,
                                                    int ls, int lc, const int* __restrict__ pos,
                                                    const float* __restrict__ topk_w,
                                                    const __nv_bfloat16* __restrict__ pw, float eps, int topk,
                                                    __nv_bfloat16* __restrict__ out, int* __restrict__ gcnt,
                                                    int* __restrict__ dz, int ndz) {
  constexpr int NV = 4;
  const int tok = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[8][16];
  __shared__ float coef[8], s_tw[8];
  __shared__ int hist[MAXLC], rank[8], mye[8], spos[8];
  float wpw[8];
  if (pos != nullptr) {  // written by the GEMM's CTA 0 after its routing, published by gcnt[3]
    if (tid == 0)
      while (ld_acquire(gcnt + 3) == 0) __nanosleep(64);
    __syncthreads();
    if (tid < 8) spos[tid] = tid < topk ? __ldcg(pos + tok * topk + tid) : -1;
    __syncthreads();
  } else {
    token_positions(ids, R, topk, ls, lc, tok, hist, rank, mye, spos);
  }
  int qp[8], nq = 0;  // positions of the local routes, compacted (block-uniform)
#pragma unroll
  for (int s = 0; s < 8; ++s) qp[s] = -1;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = spos[s];
    if (p >= 0) {
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if (k == nq) qp[k] = p;
      ++nq;
    }
  }
  if (tid < 8) {  // router weights of the compacted routes
    int k = 0;
    for (int s = 0; s < tid; ++s) k += spos[s] >= 0 ? 1 : 0;
    if (spos[tid] >= 0 && tid < topk) s_tw[k] = __ldg(topk_w + tok * topk + tid);
  }
  {
    const uint4 pwv = *reinterpret_cast<const uint4*>(pw + tid * 8);
    const __nv_bfloat16* pwb = reinterpret_cast<const __nv_bfloat16*>(&pwv);
#pragma unroll
    for (int i = 0; i < 8; ++i) wpw[i] = __bfloat162float(pwb[i]) + 1.f;
  }
  if ((tid & 31) == 0) {  // address translations of the token's y rows and its output row, warmed before the wait
    const int w = tid >> 5;
    int p = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k == w) p = qp[k];
    if (w == 8) asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (size_t)tok * KD));
    else if (p >= 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(y + (size_t)p * KD));
  }
  pdl_wait();
  if (gcnt != nullptr && tok == 0 && tid == 0) *gcnt = 0;
  if (dz != nullptr)
    for (int i = tok * 512 + tid; i < ndz; i += gridDim.x * 512) dz[i] = 0;
  float vals[NV][8];
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
    if (qp[k] >= 0) {
      const float* yp = y + (size_t)qp[k] * KD + tid * 8;
      a0 = __ldcg(reinterpret_cast<const float4*>(yp));
      a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
    }
    vals[k][0] = a0.x; vals[k][1] = a0.y; vals[k][2] = a0.z; vals[k][3] = a0.w;
    vals[k][4] = a1.x; vals[k][5] = a1.y; vals[k][6] = a1.z; vals[k][7] = a1.w;
  }
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = vals[k][i] * wpw[i];
      vals[k][i] = a;
      ss += a * a;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss;
  }
  for (int k = NV; k < nq; ++k) {  // rare: more local routes than registers
    const float* yp = y + (size_t)qp[k] * KD + tid * 8;
    const float4 a0 = __ldcg(reinterpret_cast<const float4*>(yp)), a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
    const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += (v[i] * wpw[i]) * (v[i] * wpw[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss;
  }
  __syncthreads();
  if (tid < 8) {
    float ss = 0.f;
    for (int i = 0; i < 16; ++i) ss += red[tid][i];
    coef[tid] = tid < nq ? s_tw[tid] * rsqrtf(ss / KD + eps) : 0.f;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const float c = coef[k];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] += c * vals[k][i];
  }
  for (int k = NV; k < nq; ++k) {
    const float c = coef[k];
    const float* yp = y + (size_t)qp[k] * KD + tid * 8;
    const float4 a0 = __ldcg(reinterpret_cast<const float4*>(yp)), a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
    const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] += c * (v[i] * wpw[i]);
  }
  uint4 ov;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
  for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KD + tid * 8) = ov;
}
// bf16 y (the 128-row build): 8 values at element offset off
__device__ __forceinline__ void ldy_bf16(const float* y, size_t off, float4& a0, float4& a1) {
  const uint4 q = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(y) + off));
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
  const float2 f0 = __bfloat1622float2(h[0]), f1 = __bfloat1622float2(h[1]);
  const float2 f2 = __bfloat1622float2(h[2]), f3 = __bfloat1622float2(h[3]);
  a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
  a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
}
__global__ void __launch_bounds__(512, 2) moe_finalize_cyb(const float* __restrict__ y, const int* __restrict__ ids, int R,
                                                    int ls, int lc, const int* __restrict__ pos,
                                                    const float* __restrict__ topk_w,
                                                    const __nv_bfloat16* __restrict__ pw, float eps, int topk,
                                                    __nv_bfloat16* __restrict__ out, int* __restrict__ gcnt,
                                                    int* __restrict__ dz, int ndz) {
  constexpr int NV = 4;
  const int tok = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[8][16];
  __shared__ float coef[8], s_tw[8];
  __shared__ int hist[MAXLC], rank[8], mye[8], spos[8];
  float wpw[8];
  if (pos != nullptr) {  // written by the GEMM's CTA 0 after its routing, published by gcnt[3]
    if (tid == 0)
      while (ld_acquire(gcnt + 3) == 0) __nanosleep(64);
    __syncthreads();
    if (tid < 8) spos[tid] = tid < topk ? __ldcg(pos + tok * topk + tid) : -1;
    __syncthreads();
  } else {
    token_positions(ids, R, topk, ls, lc, tok, hist, rank, mye, spos);
  }
  int qp[8], nq = 0;  // positions of the local routes, compacted (block-uniform)
#pragma unroll
  for (int s = 0; s < 8; ++s) qp[s] = -1;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = spos[s];
    if (p >= 0) {
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if (k == nq) qp[k] = p;
      ++nq;
    }
  }
  if (tid < 8) {  // router weights of the compacted routes
    int k = 0;
    for (int s = 0; s < tid; ++s) k += spos[s] >= 0 ? 1 : 0;
    if (spos[tid] >= 0 && tid < topk) s_tw[k] = __ldg(topk_w + tok * topk + tid);
  }
  {
    const uint4 pwv = *reinterpret_cast<const uint4*>(pw + tid * 8);
    const __nv_bfloat16* pwb = reinterpret_cast<const __nv_bfloat16*>(&pwv);
#pragma unroll
    for (int i = 0; i < 8; ++i) wpw[i] = __bfloat162float(pwb[i]) + 1.f;
  }
  if ((tid & 31) == 0) {  // address translations of the token's y rows and its output row, warmed before the wait
    const int w = tid >> 5;
    int p = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k == w) p = qp[k];
    if (w == 8) asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (size_t)tok * KD));
    else if (p >= 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const __nv_bfloat16*>(y) + (size_t)p * KD));
  }
  pdl_wait();
  if (gcnt != nullptr && tok == 0 && tid == 0) *gcnt = 0;
  if (dz != nullptr)
    for (int i = tok * 512 + tid; i < ndz; i += gridDim.x * 512) dz[i] = 0;
  float vals[NV][8];
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
    if (qp[k] >= 0) {
      ldy_bf16(y, (size_t)qp[k] * KD + tid * 8, a0, a1);
    }
    vals[k][0] = a0.x; vals[k][1] = a0.y; vals[k][2] = a0.z; vals[k][3] = a0.w;
    vals[k][4] = a1.x; vals[k][5] = a1.y; vals[k][6] = a1.z; vals[k][7] = a1.w;
  }
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = vals[k][i] * wpw[i];
      vals[k][i] = a;
      ss += a * a;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss;
  }
  for (int k = NV; k < nq; ++k) {  // rare: more local routes than registers
    float4 a0, a1;
    ldy_bf16(y, (size_t)qp[k] * KD + tid * 8, a0, a1);
    const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += (v[i] * wpw[i]) * (v[i] * wpw[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss;
  }
  __syncthreads();
  if (tid < 8) {
    float ss = 0.f;
    for (int i = 0; i < 16; ++i) ss += red[tid][i];
    coef[tid] = tid < nq ? s_tw[tid] * rsqrtf(ss / KD + eps) : 0.f;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const float c = coef[k];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] += c * vals[k][i];
  }
  for (int k = NV; k < nq; ++k) {
    const float c = coef[k];
    float4 a0, a1;
    ldy_bf16(y, (size_t)qp[k] * KD + tid * 8, a0, a1);
    const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] += c * (v[i] * wpw[i]);
  }
  uint4 ov;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
  for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KD + tid * 8) = ov;
}
// The moe_wg path up to #SMs tokens: SPL CTAs (a cluster) per token, each over KD / SPL columns; the per-route sums
// of squares are summed across the cluster through distributed shared memory (more SMs read y than one per token).
template <int SPL>
__global__ void __launch_bounds__(512 / SPL) moe_finalize_cl(const float* __restrict__ y, int R, const int* __restrict__ pos,
                                                    const float* __restrict__ topk_w,
                                                    const __nv_bfloat16* __restrict__ pw, float eps, int topk,
                                                    __nv_bfloat16* __restrict__ out, int* __restrict__ gcnt,
                                                    int* __restrict__ dz, int ndz) {
  constexpr int NT = 512 / SPL, NW = NT / 32;
  const int tok = blockIdx.x / SPL, crk = blockIdx.x % SPL, tid = threadIdx.x, col = (crk * NT + tid) * 8;
  if (tid == 0) TL_REC(1, 0, 0);
  __shared__ float red[8][NW];
  __shared__ float part[SPL][8];
  __shared__ int sps[8];
  __shared__ __align__(8) uint64_t pbar;  // the SPL x 8 partial sums of squares, stored by the peers (st.async)
  if (tid == 0) {
    mbar_init(&pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(&pbar, SPL * 8 * 4);
  }
  // every CTA of the cluster has started and initialized its barrier (waited before the first remote store)
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  if (tid == 0)
    while (ld_acquire(gcnt + 3) == 0) __nanosleep(64);
  if (tid < 8) sps[tid] = tid < topk ? __ldcg(pos + tok * topk + tid) : -1;
  __syncthreads();
  int ps[8];
  float twv[8], wpw[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ps[k] = sps[k];
    twv[k] = k < topk ? __ldg(topk_w + tok * topk + k) : 0.f;
  }
  {
    const uint4 pwv = *reinterpret_cast<const uint4*>(pw + col);
    const __nv_bfloat16* pwb = reinterpret_cast<const __nv_bfloat16*>(&pwv);
#pragma unroll
    for (int i = 0; i < 8; ++i) wpw[i] = __bfloat162float(pwb[i]) + 1.f;
  }
  if (tid <= 8) {  // address translations of this CTA's slices of the y rows and the output row, warmed before the wait
    const int p = tid < 8 ? sps[tid] : 0;
    const void* a = tid == 8 ? (const void*)(out + (size_t)tok * KD + crk * NT * 8) : (const void*)(y + (size_t)(p < 0 ? 0 : p) * KD + crk * NT * 8);
    if (p >= 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
  } else if (tid == 9 && dz != nullptr && blockIdx.x * NT < ndz) {  // and of the counters re-zeroed after it
    asm volatile("prefetch.global.L2 [%0];" ::"l"(dz + blockIdx.x * NT));
  } else if (tid == 10 && gcnt != nullptr && blockIdx.x == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gcnt));
  }
  pdl_wait();
  if (tid == 0) TL_REC(1, 1, 0);
  if (gcnt != nullptr && blockIdx.x == 0 && tid == 0) *gcnt = 0;
  if (dz != nullptr)
    for (int i = blockIdx.x * NT + tid; i < ndz; i += gridDim.x * NT) dz[i] = 0;
  float vals[8][8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
    if (ps[k] >= 0) {
      const float* yp = y + (size_t)ps[k] * KD + col;
      a0 = __ldcg(reinterpret_cast<const float4*>(yp));
      a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
    }
    vals[k][0] = a0.x; vals[k][1] = a0.y; vals[k][2] = a0.z; vals[k][3] = a0.w;
    vals[k][4] = a1.x; vals[k][5] = a1.y; vals[k][6] = a1.z; vals[k][7] = a1.w;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = vals[k][i] * wpw[i];
      vals[k][i] = a;
      ss += a * a;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss;
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < 8 * SPL) {  // slot tid % 8's partial of this CTA, into CTA tid / 8's part[crk], counted by its pbar
    const int k = tid & 7, dst = tid >> 3;
    float ss = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) ss += red[k][w];
    uint32_t a = smem_u32(&part[crk][k]), b = smem_u32(&pbar), ra, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(dst));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(b), "r"(dst));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(ra), "r"(__float_as_uint(ss)), "r"(rb)
                 : "memory");
  }
  asm volatile(
      "{\n .reg .pred p;\n PW%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra PW%=;\n }\n" ::"r"(
          smem_u32(&pbar))
      : "memory");
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < SPL; ++r) ss += part[r][k];
    const float c = ps[k] >= 0 ? twv[k] * rsqrtf(ss / KD + eps) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] += c * vals[k][i];
  }
  uint4 ov;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
  for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KD + col) = ov;
  if (tid == 0) TL_REC(1, 255, 0);
}
}  // namespace okc
// wgmma.m64nNk16.f32.bf16.bf16 with A from registers, B (K-major, no swizzle) from a shared-memory descriptor.
// (generated by gen_wgmma.py)
namespace wgr {
__device__ __forceinline__ void fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// low descriptor word: start address >> 4, LBO (K direction) 128 B
__device__ __forceinline__ uint32_t desc_lo(uint32_t saddr) { return ((saddr >> 4) & 0x3FFF) | (8u << 16); }
template <int N, int SBO> struct MMA;
template <int SBO> struct MMA<8, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%8, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<16, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%12, %13};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<24, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%16, %17};\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<32, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%20, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<40, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%24, %25};\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<48, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%28, %29};\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<56, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%32, %33};\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<64, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%36, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<80, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%44, %45};\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<96, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%52, %53};\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<112, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%60, %61};\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<128, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%68, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, dsc, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int N, int SBO> __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t dlo) { MMA<N, SBO>::run(d, a, dlo); }
}  // namespace wgr
// Many tokens: both expert GEMMs in one persistent launch with wgmma. A tile is (work item = up to NMAX routes of one
// expert, 128 packed weight rows) over the full K, so each weight is dequantized once per item for all its tokens. Two
// consumer warpgroups (warp m = m16 tile m of the unit, its A fragments dequantized in registers) run m64nNk16 wgmmas
// with N picked per tile from the item's route count; the activations (core-matrix layout, K-major, columns permuted
// within each k64 chunk to match the packing) are the B operand in shared memory. A producer warp streams stages of two
// k64 chunks (weights + scales, activations). w2 tiles wait for their item's w13 tiles (per-item counters, re-zeroed
// by moe_finalize).
namespace okc {

// Column order of the activations inside a k64 chunk: stored index 16 j + kl (k16 step j, logical k kl) holds physical
// column 16 (kl % 8 / 2) + 4 j + (kl % 2) + 2 (kl / 8) (the lane / scale-block order of the packed weights).
__device__ __forceinline__ int stored_of_phys(int p) {
  const int t = p >> 4, j = (p >> 2) & 3, kh = (p >> 1) & 1, e = p & 1;
  return 16 * j + 2 * t + e + 8 * kh;
}
// Element (pos, f) of a core-matrix activation buffer with rp8 groups of 8 positions: one (k128 step, 8-position group)
// block is 2 KB ([k64 half][8 core matrices of 8 positions x 16 B]), and a work item's groups for one step are adjacent.
__device__ __forceinline__ size_t cm_off(int pos, int f, int rp8) {
  const int sk = stored_of_phys(f & 63);
  return (((size_t)((f >> 7) * rp8 + (pos >> 3)) * 2048 + ((f >> 6) & 1) * 1024 + (sk >> 3) * 128 + (pos & 7) * 16 +
           (sk & 7) * 2) >> 1);
}


constexpr int WG_UPP1_PF = 8192 / 128;           // w13 128-row tiles per expert
constexpr int WG_TILE_PF = (KD / 64) * 8 * 576;   // bytes of one 128-row tile (NKC k64 chunks)
constexpr int WG_PF_BYTES = 4 * 2 * 8 * 576;      // prefetched stages x 2 k64 chunks
// route_build for the wgmma path (same tables and positions as route_build's general path), with the id loads issued
// up front and the per-chunk prefix computed by warp scans instead of one serial loop per expert. R <= 32 * 12 * warps.
// (class, expert)-order ranks of a warp's experts (lane = expert) without a 32-step shuffle chain: the per-class item
// counts by warp reductions, the rank inside the class by ballots over the bits of nk
__device__ __forceinline__ void class_rank(int cl, int nk, int nc, int lane, int& before, int& below) {
  before = 0;
  below = 0;
#pragma unroll
  for (int k = 1; k <= 8; ++k) {
    if (k <= nc) {
      const int sk = (int)__reduce_add_sync(0xffffffffu, (unsigned)(cl < k ? nk : 0));
      if (lane == k) below = sk;
      if (cl == k) before = sk;
    }
  }
  const unsigned lt = __match_any_sync(0xffffffffu, cl) & ((1u << lane) - 1u);
  const unsigned mx = __reduce_max_sync(0xffffffffu, (unsigned)nk);
  for (int b = 0; (mx >> b) != 0u; ++b) before += __popc(__ballot_sync(0xffffffffu, (nk >> b) & 1) & lt) << b;
}
template <bool PTS>
__device__ void route_build_wg(const int* __restrict__ ids, int R, int ls, int lc, int chunk, RouteSmem rs,
                               int* __restrict__ tmp, const uint8_t* __restrict__ pf_w13 = nullptr, int csz = 8,
                               int* __restrict__ pos_out = nullptr) {
  constexpr int MAXK = 15;  // chunks of 32 routes per warp
  const int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
  const int C = (R + 31) >> 5;
  int* ccount = tmp;            // [lc][C] (expert-major: the prefix scan's lanes read consecutive chunks)
  int* rinfo = tmp + C * lc;    // [R]
  const int P = route_positions(R, lc);
  int ev[MAXK];
#pragma unroll
  for (int k = 0; k < MAXK; ++k) {  // every id load of the first batch first (one round trip)
    const int r = (warp + k * nw) * 32 + lane;
    ev[k] = r < R ? __ldg(ids + r) - ls : -1;
  }
  for (int i = tid; i < C * lc; i += nth) ccount[i] = 0;
  const int ptsG = PTS ? (int)gridDim.x : 1, ptsB = PTS ? (int)blockIdx.x : 0;  // PTS: this CTA's slice (positions b + i G)
  for (int i = tid; i < (P + ptsG - 1) / ptsG; i += nth) rs.pt16[i] = 0xFFFF;
  __syncthreads();
  for (int c0 = 0; c0 < C; c0 += MAXK * nw) {  // batches of MAXK chunks per warp (one batch up to 32 MAXK nw routes)
    if (c0 > 0) {
#pragma unroll
      for (int k = 0; k < MAXK; ++k) {
        const int r = (c0 + warp + k * nw) * 32 + lane;
        ev[k] = r < R ? __ldg(ids + r) - ls : -1;
      }
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
      const int c = c0 + warp + k * nw;
      if (c < C) {  // warp-uniform
        const int r = c * 32 + lane;
        const int e = ev[k] >= 0 && ev[k] < lc ? ev[k] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        const int rk = __popc(peers & ((1u << lane) - 1u));
        if (e >= 0 && rk == 0) ccount[e * C + c] = __popc(peers);
        if (r < R) rinfo[r] = e < 0 ? -1 : ((e << 16) | rk);
      }
    }
  }
  __syncthreads();
  auto prefix = [&](auto qn) {  // per expert: QN consecutive chunks per lane (C <= 32 QN)
    constexpr int QN = decltype(qn)::value;
    for (int e = warp; e < lc; e += nw) {  // exclusive prefix over the chunks of expert e (lane: chunks QN lane ..)
      int v[QN], s = 0;
  #pragma unroll
      for (int q = 0; q < QN; ++q) {
        const int c = lane * QN + q;
        v[q] = c < C ? ccount[e * C + c] : 0;
        s += v[q];
      }
      int incl = s;
  #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += a;
      }
      int run = incl - s;
  #pragma unroll
      for (int q = 0; q < QN; ++q) {
        const int c = lane * QN + q;
        if (c < C) ccount[e * C + c] = run;
        run += v[q];
      }
      if (lane == 31) rs.cnt[e] = incl;
    }
  };
  if (C <= 96) prefix(std::integral_constant<int, 3>{});
  else if (C <= 128) prefix(std::integral_constant<int, 4>{});  // up to 4096 routes
  else prefix(std::integral_constant<int, 8>{});  // up to 8192 routes
  __syncthreads();
  if (pf_w13 != nullptr && warp == nw - 1 && nw > 1 && lc <= 32) {
    // the expert counts are known: this CTA's static first w13 tile (tile b of the class-ordered list, as the
    // producer will decode it after the routing) -> its first stages prefetched into L2 while the routing finishes
    const int c = lane < lc ? rs.cnt[lane] : 0;
    const int nk = (c + chunk - 1) / chunk, n8 = (c + 7) >> 3;
    const int nc = 64 / csz;
    const int wmax = c > 0 ? min(c, 8 * ((n8 + nk - 1) / nk)) : 1;
    const int cl = nc - 1 - min((wmax - 1) / csz, nc - 1);
    int before, below_unused;  // items ahead of this expert's in (class, expert) order
    class_rank(cl, nk, nc, lane, before, below_unused);
    const int q = (int)blockIdx.x / WG_UPP1_PF, tile = (int)blockIdx.x % WG_UPP1_PF;
    if (nk > 0 && q >= before && q < before + nk) {
      const uint8_t* src = pf_w13 + ((size_t)(lane + ls) * WG_UPP1_PF + tile) * WG_TILE_PF;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"((uint32_t)WG_PF_BYTES) : "memory");
    }
  }
  if (warp == 0) {
    int base = 0, ibase = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane;
      const int c = e < lc ? rs.cnt[e] : 0;
      const int pad = (c + 7) & ~7, ni = (c + chunk - 1) / chunk;
      int ps = pad, is = ni;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, ps, d), b = __shfl_up_sync(0xffffffffu, is, d);
        if (lane >= d) {
          ps += a;
          is += b;
        }
      }
      if (e < lc) {
        rs.seg[e] = base + ps - pad;
        rs.ioff[e] = ibase + is - ni;
      }
      base += __shfl_sync(0xffffffffu, ps, 31);
      ibase += __shfl_sync(0xffffffffu, is, 31);
    }
    if (lane == 0) {
      rs.misc[0] = ibase;
      rs.misc[1] = base;
    }
  }
  __syncthreads();
  for (int r = tid; r < R; r += nth) {
    const int v = rinfo[r];
    int p = -1;
    if (v >= 0) {
      const int e = v >> 16;
      p = rs.seg[e] + ccount[e * C + (r >> 5)] + (v & 0xFFFF);
      if (!PTS) rs.pt16[p] = (uint16_t)r;
      else if (p % ptsG == ptsB) rs.pt16[p / ptsG] = (uint16_t)r;
    }
    if (pos_out != nullptr) pos_out[r] = p;
  }
  // items: an expert's routes split evenly over its items (multiples of 8 positions), so the items share one wgmma
  // width class and stream the expert's weights together
  for (int e = tid; e < lc; e += nth) {
    const int c = rs.cnt[e];
    int i = rs.ioff[e];
    const int nk = (c + chunk - 1) / chunk, n8 = (c + 7) >> 3;
    for (int k = 0; k < nk; ++k, ++i) {
      const int p0 = 8 * ((k * n8 + nk - 1) / nk), p1 = min(c, 8 * (((k + 1) * n8 + nk - 1) / nk));
      rs.items[i] = make_int4(e, rs.seg[e] + p0, p1 - p0, 0);
    }
  }
  __syncthreads();
}

template <bool PTS, typename CO>
__device__ void route_build_wg_co(const int* __restrict__ ids, int R, int ls, int lc, int chunk, RouteSmem rs,
                               int* __restrict__ tmp, const uint8_t* __restrict__ pf_w13, int csz,
                               int* __restrict__ pos_out, CO co) {
  constexpr int MAXK = 15;  // chunks of 32 routes per warp
  const int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
  const int C = (R + 31) >> 5;
  int* ccount = tmp;            // [lc][C] (expert-major: the prefix scan's lanes read consecutive chunks)
  int* rinfo = tmp + C * lc;    // [R]
  const int P = route_positions(R, lc);
  int ev[MAXK];
#pragma unroll
  for (int k = 0; k < MAXK; ++k) {  // every id load of the first batch first (one round trip)
    const int r = (warp + k * nw) * 32 + lane;
    ev[k] = r < R ? __ldg(ids + r) - ls : -1;
  }
  for (int i = tid; i < C * lc; i += nth) ccount[i] = 0;
  const int ptsG = PTS ? (int)gridDim.x : 1, ptsB = PTS ? (int)blockIdx.x : 0;  // PTS: this CTA's slice (positions b + i G)
  for (int i = tid; i < (P + ptsG - 1) / ptsG; i += nth) rs.pt16[i] = 0xFFFF;
  __syncthreads();
  for (int c0 = 0; c0 < C; c0 += MAXK * nw) {  // batches of MAXK chunks per warp (one batch up to 32 MAXK nw routes)
    if (c0 > 0) {
#pragma unroll
      for (int k = 0; k < MAXK; ++k) {
        const int r = (c0 + warp + k * nw) * 32 + lane;
        ev[k] = r < R ? __ldg(ids + r) - ls : -1;
      }
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
      const int c = c0 + warp + k * nw;
      if (c < C) {  // warp-uniform
        const int r = c * 32 + lane;
        const int e = ev[k] >= 0 && ev[k] < lc ? ev[k] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        const int rk = __popc(peers & ((1u << lane) - 1u));
        if (e >= 0 && rk == 0) ccount[e * C + c] = __popc(peers);
        if (r < R) rinfo[r] = e < 0 ? -1 : ((e << 16) | rk);
      }
    }
  }
  __syncthreads();
  auto prefix = [&](auto qn) {  // per expert: QN consecutive chunks per lane (C <= 32 QN)
    constexpr int QN = decltype(qn)::value;
    for (int e = warp; e < lc; e += nw) {  // exclusive prefix over the chunks of expert e (lane: chunks QN lane ..)
      int v[QN], s = 0;
  #pragma unroll
      for (int q = 0; q < QN; ++q) {
        const int c = lane * QN + q;
        v[q] = c < C ? ccount[e * C + c] : 0;
        s += v[q];
      }
      int incl = s;
  #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += a;
      }
      int run = incl - s;
  #pragma unroll
      for (int q = 0; q < QN; ++q) {
        const int c = lane * QN + q;
        if (c < C) ccount[e * C + c] = run;
        run += v[q];
      }
      if (lane == 31) rs.cnt[e] = incl;
    }
  };
  if (C <= 96) prefix(std::integral_constant<int, 3>{});
  else if (C <= 128) prefix(std::integral_constant<int, 4>{});  // up to 4096 routes
  else prefix(std::integral_constant<int, 8>{});  // up to 8192 routes
  __syncthreads();
  if (pf_w13 != nullptr && warp == nw - 1 && nw > 1 && lc <= 32) {
    // the expert counts are known: this CTA's static first w13 tile (tile b of the class-ordered list, as the
    // producer will decode it after the routing) -> its first stages prefetched into L2 while the routing finishes
    const int c = lane < lc ? rs.cnt[lane] : 0;
    const int nk = (c + chunk - 1) / chunk, n8 = (c + 7) >> 3;
    const int nc = 64 / csz;
    const int wmax = c > 0 ? min(c, 8 * ((n8 + nk - 1) / nk)) : 1;
    const int cl = nc - 1 - min((wmax - 1) / csz, nc - 1);
    int before, below_unused;  // items ahead of this expert's in (class, expert) order
    class_rank(cl, nk, nc, lane, before, below_unused);
    const int q = (int)blockIdx.x / WG_UPP1_PF, tile = (int)blockIdx.x % WG_UPP1_PF;
    if (nk > 0 && q >= before && q < before + nk) {
      const uint8_t* src = pf_w13 + ((size_t)(lane + ls) * WG_UPP1_PF + tile) * WG_TILE_PF;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"((uint32_t)WG_PF_BYTES) : "memory");
    }
  }
  const bool co_w = nw > 1 && lc <= 32;  // the last warp runs the class order meanwhile (from the counts)
  if (co_w && warp == nw - 1) {
    co(lane);
  } else {
  if (warp == 0) {
    int base = 0, ibase = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane;
      const int c = e < lc ? rs.cnt[e] : 0;
      const int pad = (c + 7) & ~7, ni = (c + chunk - 1) / chunk;
      int ps = pad, is = ni;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, ps, d), b = __shfl_up_sync(0xffffffffu, is, d);
        if (lane >= d) {
          ps += a;
          is += b;
        }
      }
      if (e < lc) {
        rs.seg[e] = base + ps - pad;
        rs.ioff[e] = ibase + is - ni;
      }
      base += __shfl_sync(0xffffffffu, ps, 31);
      ibase += __shfl_sync(0xffffffffu, is, 31);
    }
    if (lane == 0) {
      rs.misc[0] = ibase;
      rs.misc[1] = base;
    }
  }
  if (co_w) bar_sync(4, nth - 32);
  else __syncthreads();
  const int nth2 = co_w ? nth - 32 : nth;
  for (int r = tid; r < R; r += nth2) {
    const int v = rinfo[r];
    int p = -1;
    if (v >= 0) {
      const int e = v >> 16;
      p = rs.seg[e] + ccount[e * C + (r >> 5)] + (v & 0xFFFF);
      if (!PTS) rs.pt16[p] = (uint16_t)r;
      else if (p % ptsG == ptsB) rs.pt16[p / ptsG] = (uint16_t)r;
    }
    if (pos_out != nullptr) pos_out[r] = p;
  }
  // items: an expert's routes split evenly over its items (multiples of 8 positions), so the items share one wgmma
  // width class and stream the expert's weights together
  for (int e = tid; e < lc; e += nth2) {
    const int c = rs.cnt[e];
    int i = rs.ioff[e];
    const int nk = (c + chunk - 1) / chunk, n8 = (c + 7) >> 3;
    for (int k = 0; k < nk; ++k, ++i) {
      const int p0 = 8 * ((k * n8 + nk - 1) / nk), p1 = min(c, 8 * (((k + 1) * n8 + nk - 1) / nk));
      rs.items[i].x = e;  // (.w: the class-ordered list, written by the class order)
      rs.items[i].y = rs.seg[e] + p0;
      rs.items[i].z = p1 - p0;
    }
  }
  }
  __syncthreads();
}

struct WgArgs {
  const uint8_t* w13;  // MT = 8 packing
  const float* gs13;
  const uint8_t* w2;
  const float* gs2;
  const int* ids;
  const __nv_bfloat16* xs;  // expert input, core-matrix layout
  __nv_bfloat16* inter;     // silu(gate) * up, core-matrix layout
  float* y;                 // w2 output [pos][KD] fp32
  int* done;                // per-item w13 progress
  const __nv_bfloat16* x;   // hidden states [T][KD]
  __nv_bfloat16* xsw;       // = xs, written by the CTAs' scatter
  int* gcnt;                // CTAs done scattering (zero between steps; moe_finalize re-zeroes it)
  int* pos_out;             // route -> position (CTA 0 writes it, then sets *pflag for the finalize)
  int* pflag;               // 0 at the launch (CTA 0 resets it), 1 once pos_out is written
  int* ctr;                 // [2] tile claim counters of the two GEMMs (zero between steps; in the done buffer)
  int R, topk, ls, lc, rp8;
  int gmin;                 // PTS instance: <= gridDim.x, sizes the CTA's position-table slice
  __nv_bfloat16* inter2;    // moe_bws: the wide items' inter, core-matrix layout
};

constexpr int WG_CH = 8 * 576;           // one k64 chunk of a 128-row unit
constexpr int WG_KCS = 2;                // k64 chunks per stage
constexpr int WG_NST = NKC / WG_KCS;     // stages per tile
constexpr int WG_UPP1 = 8192 / 128, WG_UPP2 = 4096 / 128;
constexpr int WG_CWARPS = 8;
// widths up to WG_MSN run per-warp mma.sync instead of wgmma: no warpgroup coupling of the dequant, and the stage is
// handed back as soon as it is in registers (measured 2-2.5% faster at 96-256 tokens); wider ones keep wgmma, since
// every warp reading the stage's activations (ldmatrix) is shared-memory bound from width 24 on
constexpr int WG_MSN = 16;

template <int NMAX>
struct WgLay {
  static constexpr int OX = WG_KCS * WG_CH;
  static constexpr int STAGE = OX + WG_KCS * (NMAX / 8) * 1024;
};

template <int NMAX, int S>
__host__ __device__ inline int wg_smem_bytes(int R, int lc, int gmin = 1) {
  const int ring = S * WgLay<NMAX>::STAGE;
  const int tmp = route_tmp_bytes(R, lc);
  const int base = ((ring > tmp ? ring : tmp) + 15) & ~15;
  return base + 2 * S * 8 + route_bytes_wg(R, lc, NMAX, gmin) + 32;
}

// A fragments (4 k16 steps) of one m16 tile for one k64 chunk: codes (16 B per lane), block scales of rows g, g + 8.
// k16 == 16, opaque to ptxas (from threadIdx): the scale's shift-add stays an IMAD on the FMA pipe instead of a LEA on
// the ALU pipe, which bounds the dequant (idea from the decode-layer team's moe kernels)
// a * the low / high bf16 of s duplicated (ptxas folds the duplication into the HMUL2 operand select)
__device__ __forceinline__ uint32_t wg_hmul2_h0(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t wg_hmul2_h1(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
  return r;
}
__device__ __forceinline__ void wg_dequant(const uint4 cw, uint32_t s2, uint32_t (&a)[4][4], uint32_t k16) {
  const uint32_t sb = prmt(s2, 0u, 0x4140u) * k16 + 0x74807480u;  // bf16x2 (scale of row g, of row g + 8)
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t q = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
    constexpr uint32_t P = 0x81C081C0u;
    a[j][0] = wg_hmul2_h0(q & P, sb);
    a[j][1] = wg_hmul2_h1(rotr(q, 3) & P, sb);
    a[j][2] = wg_hmul2_h0(rotr(q, 6) & P, sb);
    a[j][3] = wg_hmul2_h1(((q & 0x001B001Bu) * 0x1084u) & P, sb);
  }
}

// One tile (consumer side): the K loop over WG_NST stages, then the epilogue. S divides WG_NST with an even quotient,
// so every tile starts at ring slot 0 with parity 0 and the slot addresses are compile-time offsets.
template <int N, int NMAX, int S, int MSN = WG_MSN>
__device__ __forceinline__ void wg_tile(const uint8_t* smem, uint64_t* full, uint64_t* empty, int m, int lane, bool m1,
                                        int tile, int ii, int e, int start, int cnt, const WgArgs& A,
                                        float (&acc)[NMAX / 2], int nst, bool split, int& rdc) {
  constexpr int STAGE = WgLay<NMAX>::STAGE, OX = WgLay<NMAX>::OX;
  static_assert((WG_NST / 2) % S == 0, "whole ring rounds per piece");
  const int rd0 = rdc;  // ring rounds before this piece (the full barriers' parity)
  rdc += nst / S;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  if constexpr (N <= MSN) {  // mma.sync: warps independent, the stage is released once it is in registers
    float acc2[N / 2];  // the odd k16 steps accumulate here: two independent mma chains per n8 block
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc2[i] = 0.f;
    const uint8_t* wp = smem + m * 512 + lane * 16;
    const uint8_t* sp = smem + 8 * 512 + lane * 16 + m * 2;
    const uint32_t xb = smem_u32(smem + OX) + lane * 16;
    const uint32_t k16 = 16u + (threadIdx.x >> 10);
#pragma unroll 1
    for (int rd = 0; rd < nst / S; ++rd) {
      const uint32_t ph = (rd0 + rd) & 1;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        mbar_wait(&full[s], ph);
        uint4 cw[WG_KCS];
        uint32_t cs[WG_KCS];
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * WG_CH);
          cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * WG_CH);
        }
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          uint32_t bf[N / 8][2][4];  // [n8][k16 pair q] ldmatrix.x4: steps 2q (lo, hi), 2q + 1 (lo, hi)
#pragma unroll
          for (int jb = 0; jb < N / 8; ++jb)
#pragma unroll
            for (int q = 0; q < 2; ++q)
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                           : "=r"(bf[jb][q][0]), "=r"(bf[jb][q][1]), "=r"(bf[jb][q][2]), "=r"(bf[jb][q][3])
                           : "r"(xb + s * STAGE + jb * 2048 + c * 1024 + q * 512));
          if (c == WG_KCS - 1) {  // the stage is in registers: hand it back before the last chunk's math
            uint32_t dep = 0;
#pragma unroll
            for (int c2 = 0; c2 < WG_KCS; ++c2) dep ^= cw[c2].x ^ cs[c2];
#pragma unroll
            for (int jb = 0; jb < N / 8; ++jb) dep ^= bf[jb][0][0] ^ bf[jb][1][0];
            __syncwarp();
            if (lane == 0) mbar_arrive_after(&empty[s], dep);
          }
          uint32_t a[4][4];
          wg_dequant(cw[c], cs[c], a, k16);
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int jb = 0; jb < N / 8; ++jb)
              mma_bf16(*reinterpret_cast<float(*)[4]>((j & 1 ? acc2 : acc) + 4 * jb), a[j][0], a[j][1], a[j][2], a[j][3],
                       bf[jb][j >> 1][(j & 1) * 2], bf[jb][j >> 1][(j & 1) * 2 + 1]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  } else {
  uint32_t a[WG_KCS][4][4];
  const uint8_t* wp = smem + m * 512 + lane * 16;
  const uint8_t* sp = smem + 8 * 512 + lane * 16 + m * 2;
  const uint32_t d0 = wgr::desc_lo(smem_u32(smem + OX));
  const uint32_t k16 = 16u + (threadIdx.x >> 10);  // 16 (threadIdx.x < 1024), opaque to ptxas
#pragma unroll 1
  for (int rd = 0; rd < nst / S; ++rd) {
    const uint32_t ph = (rd0 + rd) & 1;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      mbar_wait(&full[s], ph);
      uint4 cw[WG_KCS];
      uint32_t cs[WG_KCS];
#pragma unroll
      for (int c = 0; c < WG_KCS; ++c) {  // both chunks' fragments up front (one smem latency per stage)
        cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * WG_CH);
        cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * WG_CH);
      }
#pragma unroll
      for (int c = 0; c < WG_KCS; ++c) {
        wg_dequant(cw[c], cs[c], a[c], k16);
        wgr::fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) wgr::mma<N, 2048>(acc, a[c][j], d0 + ((s * STAGE + c * 1024 + j * 256) >> 4));
        wgr::commit();
        wgr::wait<1>();  // the previous group (the other chunk) is done: its registers and stage are free
        if (c == 0 && (s > 0 || rd > 0)) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty[s > 0 ? s - 1 : S - 1]);
        }
      }
    }
  }
  wgr::wait<0>();
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[S - 1]);
  }

  const int g = lane >> 2, t = lane & 3;
  if (m1) {
    const float sc = __ldg(A.gs13 + e) * 8192.f;  // 2^13 (the dequant's 2^-126 * 2^113)
    const int f = tile * 64 + m * 8 + g;
#pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = jb * 8 + 2 * t + h;
        if (col < cnt) {
          const float gt = acc[4 * jb + h] * sc, up = acc[4 * jb + 2 + h] * sc;
          A.inter[cm_off(start + col, f, A.rp8)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
          if (split) A.y[(size_t)(start + col) * KD + f] = 0.f;  // the item's w2 K halves accumulate into y
        }
      }
    }
    // (published by the signal warp: bar.arrive after this tile in WG_LOOP)
  } else {
    const float sc = __ldg(A.gs2 + e) * 8192.f;
    const int f = tile * 128 + m * 16 + g;
#pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = jb * 8 + 2 * t + h;
        if (col < cnt) {
          float* yp = A.y + (size_t)(start + col) * KD + f;
          if (split) {
            atomicAdd(yp, acc[4 * jb + h] * sc);
            atomicAdd(yp + 8, acc[4 * jb + 2 + h] * sc);
          } else {
            yp[0] = acc[4 * jb + h] * sc;
            yp[8] = acc[4 * jb + 2 + h] * sc;
          }
        }
      }
    }
  }
}

// Tiles 0 .. ni*UPP1-1: w13 (item-major), then ni*UPP2 w2 tiles, round-robin over a grid of co-resident CTAs; every
// CTA takes its w13 tiles before its w2 tiles, so the w2 producers' waits always resolve. Within each GEMM a CTA takes
// its tiles grouped by wgmma width (one loop per width: ptxas serializes the wgmmas of a loop holding several widths,
// waiting for every wgmma before the next). CPS: CTAs per SM (2: 4-stage rings, a producer and a signal warp, 96
// registers per thread; widths in steps of 8. 1: 8-stage ring, a producer warpgroup for setmaxnreg; widths in steps of 16).
template <int CPS> __host__ __device__ constexpr int wg_threads() { return CPS == 2 ? 320 : 384; }

// Work assignment: per GEMM, the tiles of the items ordered by wgmma width class (an item's class is that of its
// expert's widest item, so an expert's items stay adjacent and stream its weights together), item-major within a
// class, are claimed dynamically: CTA b starts with w13 tile b, and every CTA claims its next tile from a per-GEMM
// counter while it works on the current one. A CTA's claims increase, so it meets the classes in order and the
// consumers run one loop per (GEMM, class) (ptxas serializes the wgmmas of a loop holding several widths). Every CTA
// finishes its w13 claims before its w2 claims, so the w2 producers' waits on w13 counters always resolve.
template <int CSZ, int NMAX>
__device__ __forceinline__ int wg_cls(const RouteSmem& rs, int ii) {
  const int c = rs.cnt[rs.items[ii].x];
  const int nk = (c + NMAX - 1) / NMAX, n8 = (c + 7) >> 3;
  const int wmax = min(c, 8 * ((n8 + nk - 1) / nk));
  return 64 / CSZ - 1 - min((wmax - 1) / CSZ, 64 / CSZ - 1);  // 0: the widest class (taken first)
}

template <int NMAX, int S, int CPS, int MSN = WG_MSN, bool PTS = false>
__global__ void __launch_bounds__(wg_threads<CPS>(), CPS) moe_wg(WgArgs A) {
  constexpr int STAGE = WgLay<NMAX>::STAGE, OX = WgLay<NMAX>::OX;
  constexpr int CSZ = CPS == 2 ? 8 : 16, NC = 64 / CSZ;
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_cit[NC + 1];          // items before class c in the class-ordered list (items[rank].w)
  __shared__ int s_q[2];                 // claimed tile queue (producer -> consumers), -1: end of the GEMM
  // > 64 tokens: the producer decodes each claim while the previous tile streams and queues it decoded
  constexpr bool QD = MSN < 24;
  __shared__ int4 s_qd[2];               // (QD) the queued tile decoded: (item, tile, K piece)
  __shared__ __align__(8) uint64_t s_qfull[2], s_qempty[2];
  const int ring = S * STAGE, tmpb = route_tmp_bytes(A.R, A.lc);
  uint8_t* after = smem + (((ring > tmpb ? ring : tmpb) + 15) & ~15);
  uint64_t* full = reinterpret_cast<uint64_t*>(after);
  uint64_t* empty = full + S;
  RouteSmem rs = route_carve_wg(reinterpret_cast<uint8_t*>(empty + S), A.R, A.lc, NMAX, PTS ? A.gmin : 1);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) TL_REC(3, 0, 0);
  if (threadIdx.x == 32)  // the x rows into L2 for the scatter (one row per CTA)
    for (int t = blockIdx.x; t < A.R / A.topk; t += gridDim.x)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(A.x + (size_t)t * KD), "r"((uint32_t)(KD * 2)) : "memory");
  // (the previous step's finalize is complete: it does not trigger, so this grid launched after it)
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *A.pflag = 0;
    __threadfence();
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], WG_CWARPS);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(&s_qfull[i], 1);
      mbar_init(&s_qempty[i], WG_CWARPS + 1);  // + the signal warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // the class order (lc <= 32: one warp, lane = expert; its items' ranks in (class, item) order, the class starts)
  // runs on the last warp inside the routing, beside the position-table fill
  route_build_wg_co<PTS>(A.ids, A.R, A.ls, A.lc, NMAX, rs, reinterpret_cast<int*>(smem), A.w13, CSZ,
                 blockIdx.x == 0 ? A.pos_out : nullptr, [&](int ln) {
      const int c = ln < A.lc ? rs.cnt[ln] : 0;
      const int nk = (c + NMAX - 1) / NMAX, n8 = (c + 7) >> 3;
      const int wmax = c > 0 ? min(c, 8 * ((n8 + nk - 1) / nk)) : 1;
      const int cl = NC - 1 - min((wmax - 1) / CSZ, NC - 1);
      int before, below;  // items ahead of this expert's / of class `ln`
      class_rank(cl, nk, NC, ln, before, below);
      int io = nk;  // the expert's first item: exclusive scan of the item counts (rs.ioff is not written yet)
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, io, d);
        if (ln >= d) io += a;
      }
      io -= nk;
      for (int k = 0; k < nk; ++k) rs.items[before + k].w = io + k;
      if (ln <= NC) s_cit[ln] = below;
    });
  if (blockIdx.x == 0 && threadIdx.x == 0) red_release_add(A.pflag, 1);  // after the barrier: every thread's pos_out
  const int ni = rs.misc[0];
  if (A.lc <= 32) {  // (done inside the routing)
  } else {
    int* icls = reinterpret_cast<int*>(smem);  // scratch: the items' classes (the ring is unused until the barrier)
    for (int i = threadIdx.x; i < ni; i += blockDim.x) icls[i] = wg_cls<CSZ, NMAX>(rs, i);
    __syncthreads();
    for (int i = threadIdx.x; i < ni; i += blockDim.x) {  // class-ordered item list (stable)
      const int ci = icls[i];
      int rank = 0;
      for (int j = 0; j < ni; ++j) {
        const int cj = icls[j];
        rank += (cj < ci || (cj == ci && j < i)) ? 1 : 0;
      }
      rs.items[rank].w = i;
    }
    if (threadIdx.x <= NC) {
      int n = 0;
      for (int j = 0; j < ni; ++j) n += icls[j] < (int)threadIdx.x ? 1 : 0;
      s_cit[threadIdx.x] = n;
    }
    __syncthreads();
  }
  // first tile of class c in GEMM ph's list; the w2 tiles of the narrowest classes (c >= FS) are claimed as K halves
  constexpr int FS = NC - 1;
  // the last nq items of the narrowest class: K quarters (2 ring rounds each) instead of halves
  constexpr int PQ = WG_NST / 8 >= S ? 8 : WG_NST / S;  // final-wave pieces per tile (whole ring rounds)
  const int nq = min(s_cit[NC] - s_cit[FS], ((int)gridDim.x + PQ * WG_UPP2 - 1) / (PQ * WG_UPP2));
  auto tst = [&](int ph, int c) {
    return ph ? WG_UPP2 * (s_cit[c] + (c > FS ? s_cit[c] - s_cit[FS] + (PQ - 2) * nq : 0)) : WG_UPP1 * s_cit[c];
  };
  const int total1 = tst(0, NC), total2 = tst(1, NC);
  // first-wave mixing: the last nback CTAs start on the narrowest class's last tiles (back of the w13 list)
  const int nback = NMAX <= 32 && total1 >= 2 * (int)gridDim.x ? min((int)gridDim.x / 2, WG_UPP1 * (s_cit[NC] - s_cit[FS])) : 0;
  const int front_end = total1 - nback;          // dynamic w13 claims stop here
  const int gfront = (int)gridDim.x - nback;     // CTAs with a static front tile; dynamic claims start here
  const bool back_first = (int)blockIdx.x >= gfront;
  if (threadIdx.x == 0) TL_REC(3, 1, ni);
  // tile t of GEMM ph (class c known) -> item, 128-row tile
  // tile t of GEMM ph in class c -> item, 128-row tile, K half (-1: the whole K)
  // half: -1 the whole K, else (first stage << 8) | stages
  auto decode = [&](int ph, int c, int t, int& ii, int& tile, int& half) {
    const int upp = ph ? WG_UPP2 : WG_UPP1;
    int idx = t - tst(ph, c);
    if (!(ph && c >= FS)) {
      const int k = idx / upp;
      ii = rs.items[s_cit[c] + k].w;
      tile = idx - k * upp;
      half = -1;
      return;
    }
    const int nh = (s_cit[NC] - s_cit[FS] - nq) * 2 * upp;  // half pieces before the quarter ones
    if (idx < nh) {
      const int k = idx / (2 * upp), r = idx - k * 2 * upp;
      ii = rs.items[s_cit[c] + k].w;
      tile = r >> 1;
      half = ((r & 1) * (WG_NST / 2) << 8) | (WG_NST / 2);
    } else {
      idx -= nh;
      const int k = idx / (PQ * upp), r = idx - k * PQ * upp;
      ii = rs.items[s_cit[c] + (s_cit[NC] - s_cit[FS] - nq) + k].w;
      tile = r / PQ;
      half = ((r % PQ) * (WG_NST / PQ) << 8) | (WG_NST / PQ);
    }
  };
  auto cls_of = [&](int ph, int t) {
    int c = 0;
    while (c + 1 < NC && tst(ph, c + 1) <= t) ++c;
    return c;
  };

  if (warp >= WG_CWARPS) {  // producer warp (lane 0 issues the copies) and the signal warp (w13 tile releases)
    if constexpr (CPS == 1) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == WG_CWARPS && lane == 0) {
      const uint64_t pol = policy_evict_first();
      uint64_t pol_x;  // activations: evict_last (re-read by every tile of the item)
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      const int b = blockIdx.x, G = gridDim.x;
      int qk = 0;
      auto push = [&](int v, int ii = 0, int tile = 0, int half = 0) {
        const int sl = qk & 1;
        if (qk >= 2) mbar_wait(&s_qempty[sl], ((qk >> 1) & 1) ^ 1);
        s_q[sl] = v;
        if constexpr (QD) s_qd[sl] = make_int4(ii, tile, half, 0);
        mbar_arrive(&s_qfull[sl]);
        ++qk;
      };
      // (no weight stages are issued before the claim loop: pre-issuing the static first tile's stages delays the
      // head's scatter chain; wg_owner npi, d32 / v16 -0.4..-0.6%; the routing's L2 prefetch of that tile stays)
      bool first = false;
      pdl_wait();
      bool scattered = false;
      int rdg = 0;  // ring rounds so far (every tile is a whole number of rounds and starts at slot 0)
      for (int ph = 0; ph < 2; ++ph) {
        const int tot = ph ? total2 : total1;
        int* ctr = A.ctr + ph;
        int t = ph == 0 ? (back_first ? total1 - 1 - (b - gfront) : b) : atomicAdd(ctr, 1);
        int ii = 0, tile = 0, half = 0;  // (QD) t decoded: the next claim is decoded while the current tile streams
        if (QD && t < tot) decode(ph, cls_of(ph, t), t, ii, tile, half);
        while (t < tot) {
          push(t, ii, tile, half);
          // the next claim: w13 in flight during this tile; w2 during its last ring round, so that at the end of the
          // step no claimed piece waits behind a whole tile while other CTAs are already idle
          int nxt = ph == 0 ? gfront + atomicAdd(ctr, 1) : 0;
          if (ph == 0 && nxt >= front_end) nxt = tot;  // (the back tiles were taken statically)
          const bool m1 = ph == 0;
          if constexpr (!QD) decode(ph, cls_of(ph, t), t, ii, tile, half);
          bool ndec = !QD;
          int nii = 0, ntile = 0, nhalf = 0;
          const int upp = m1 ? WG_UPP1 : WG_UPP2;
          const int4 item = rs.items[ii];
          const int n8 = (item.z + 7) >> 3;
          const int sl0 = half >= 0 ? half >> 8 : 0, sl1 = half >= 0 ? sl0 + (half & 255) : WG_NST;
          const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + ((size_t)(item.x + A.ls) * upp + tile) * NKC * WG_CH +
                                (size_t)sl0 * WG_KCS * WG_CH;
          const size_t xstep = (size_t)A.rp8 * 2048;
          const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(m1 ? A.xs : A.inter) + (size_t)(item.y >> 3) * 2048 +
                                sl0 * xstep;
          const uint32_t tx = WG_KCS * (WG_CH + n8 * 1024), xbytes = n8 * 2048;
          bool wait_dep = !m1 || !scattered;
          for (int r = (sl1 - sl0) / S; r > 0; --r, ++rdg) {
            const uint32_t par = (rdg & 1) ^ 1;
            if (ph == 1 && r == 1) nxt = atomicAdd(ctr, 1);
#pragma unroll
            for (int s = 0; s < S; ++s) {
              if (!first) {
                if (rdg > 0) mbar_wait(&empty[s], par);
                mbar_expect_tx(&full[s], tx);
                bulk_g2s_pol(smem + s * STAGE, wsrc, WG_KCS * WG_CH, &full[s], pol);
              }
              if (wait_dep) {
                if (!m1) {  // w2 tile: its activations are this item's w13 output
                  while (ld_acquire(A.done + ii) < WG_UPP1 * WG_CWARPS) __nanosleep(64);
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                if (!scattered) {  // the first activation copy: every CTA's slice of x is in xs
                  while (ld_acquire(A.gcnt) < (int)gridDim.x) __nanosleep(32);
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                  scattered = true;
                }
                wait_dep = false;
              }
              bulk_g2s_pol(smem + s * STAGE + OX, xsrc, xbytes, &full[s], pol_x);
              wsrc += WG_KCS * WG_CH;
              xsrc += xstep;
            }
            first = false;
            if (!ndec && (ph == 0 || r == 1)) {  // (QD) the next claim is known: decode it behind this round's copies
              ndec = true;
              if (nxt < tot) decode(ph, cls_of(ph, nxt), nxt, nii, ntile, nhalf);
            }
          }
          t = nxt;
          if constexpr (QD) {
            ii = nii;
            tile = ntile;
            half = nhalf;
          }
        }
        push(-1);
      }
    } else if (warp == WG_CWARPS + 1) {  // signal warp: one gpu-scope release per w13 tile for its done counter
      int qk = 0, n = 0;
      for (int ph = 0; ph < 2; ++ph) {
        while (true) {
          mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);
          const int t = s_q[qk & 1];
          const int qii = QD ? s_qd[qk & 1].x : 0;  // read before the slot is handed back
          __syncwarp();
          if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);
          ++qk;
          if (t < 0) break;
          if (ph == 0) {
            int ii = qii, tile, half;
            if constexpr (!QD) decode(0, cls_of(0, t), t, ii, tile, half);
            if (n & 1) asm volatile("bar.sync 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");  // the consumers' stores
            else asm volatile("bar.sync 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
            if (lane == 0) red_release_add(A.done + ii, WG_CWARPS);
            ++n;
          }
        }
      }
    }
    return;
  }
  if constexpr (CPS == 1) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  pdl_wait();
  pdl_trigger();
  {  // this CTA's slice of the routed x rows into the core-matrix input layout (cm_off); thread: 16 B rows
    const int ct = threadIdx.x, pend = rs.misc[1];
    if constexpr (!PTS) {  // groups of SPG consecutive positions; SPG adjacent lanes write one core-matrix row's 16 B pieces
      constexpr int SPG = 2, NB = 4;  // pieces per thread per batch
      for (int g0 = blockIdx.x; g0 * SPG < pend; g0 += gridDim.x) {
#pragma unroll 1
        for (int b0 = 0; b0 < 2 * SPG; b0 += NB) {
          uint4 rw[NB];
          int po[NB];
#pragma unroll
          for (int i = 0; i < NB; ++i) {
            const int q = ct + (b0 + i) * WG_CWARPS * 32, e = q % SPG, pc = q / SPG;
            const int c = pc >> 3, rr = pc & 7, j = rr >> 1, kh = rr & 1, p = g0 * SPG + e;
            const int r = p < pend ? rs.pt16[p] : 0xFFFF;
            rw[i] = make_uint4(0u, 0u, 0u, 0u);
            if (r != 0xFFFF) {
              const uint32_t* src = reinterpret_cast<const uint32_t*>(A.x + (size_t)(r / A.topk) * KD + c * 64 + 4 * j + 2 * kh);
              rw[i].x = __ldg(src);
              rw[i].y = __ldg(src + 8);
              rw[i].z = __ldg(src + 16);
              rw[i].w = __ldg(src + 24);
            }
            po[i] = p < pend ? (int)(((size_t)((c >> 1) * A.rp8 + (p >> 3)) * 2048 + (c & 1) * 1024 + rr * 128 + (p & 7) * 16) >> 1) : -1;
          }
#pragma unroll
          for (int i = 0; i < NB; ++i)
            if (po[i] >= 0) *reinterpret_cast<uint4*>(A.xsw + po[i]) = rw[i];
        }
      }
    } else
    for (int p = blockIdx.x; p < pend; p += gridDim.x) {
      const int r = rs.pt16[PTS ? p / (int)gridDim.x : p];
      if (r == 0xFFFF) continue;
      const __nv_bfloat16* xr = A.x + (size_t)(r / A.topk) * KD;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int q = ct + h * WG_CWARPS * 32;  // 16 B row q: k64 chunk q / 8, stored row q % 8
        const int c = q >> 3, rr = q & 7, j = rr >> 1, kh = rr & 1;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(xr + c * 64 + 4 * j + 2 * kh);
        uint4 row;
        row.x = __ldg(src);
        row.y = __ldg(src + 8);
        row.z = __ldg(src + 16);
        row.w = __ldg(src + 24);
        const size_t off = ((size_t)((c >> 1) * A.rp8 + (p >> 3)) * 2048 + (c & 1) * 1024 + rr * 128 + (p & 7) * 16) >> 1;
        *reinterpret_cast<uint4*>(A.xsw + off) = row;
      }
    }
    bar_sync(1, WG_CWARPS * 32);  // the consumers' stores, then one gpu-scope release (cumulative over the barrier)
    if (threadIdx.x == 0) red_release_add(A.gcnt, 1);  // (release: cumulative over the bar_sync above)
  }

  int w13n = 0;  // w13 tiles done (named barrier 2 / 3 alternates)
  int rdc = 0;   // ring rounds consumed so far
  float acc[NMAX / 2];  // shared by every width (each inlined width with its own array costs registers)
  const int m = warp;    // m16 tile of the 128-row tile: warpgroup warp >> 2 owns rows 64*(warp>>2) ..
  int qk = 0;
  // one loop per (GEMM, width class): take queued tiles while they belong to the class
#define WG_LOOP(PH, C)                                                                                             \
  if constexpr (CSZ * (NC - 1 - (C)) < NMAX) { /* (classes wider than NMAX cannot occur) */                        \
    constexpr int NN = CSZ * (NC - (C)) < NMAX ? CSZ * (NC - (C)) : NMAX;                                         \
    const int tend = tst((PH), (C) + 1);                                                  \
    while (true) {                                                                                                 \
      mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);                                                                  \
      const int t = s_q[qk & 1];                                                                                   \
      if (t < 0 || t >= tend) break;                                                                               \
      int ii, tile, half;                                                                                          \
      if constexpr (QD) {                                                                                          \
        const int4 qd = s_qd[qk & 1];                                                                              \
        ii = qd.x; tile = qd.y; half = qd.z;                                                                       \
      } else {                                                                                                     \
        decode((PH), (C), t, ii, tile, half);                                                                      \
      }                                                                                                            \
      __syncwarp();                                                                                                \
      if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);                                                               \
      ++qk;                                                                                                        \
      const int4 item = rs.items[ii];                                                                              \
      if (threadIdx.x == 0) TL_REC(3, 10 + 10 * (PH), (ii << 16) | (tile << 8) | item.z);                           \
      wg_tile<NN, NMAX, S, MSN>(smem, full, empty, m, lane, (PH) == 0, tile, ii, item.x + A.ls, item.y, item.z, A, acc,      \
                            half >= 0 ? (half & 255) : WG_NST, (C) >= FS, rdc); \
      if ((PH) == 0) { /* this tile's inter stores -> the signal warp publishes them */                           \
        if (w13n & 1) asm volatile("bar.arrive 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");                \
        else asm volatile("bar.arrive 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");                           \
        ++w13n;                                                                                                    \
      }                                                                                                            \
      if (threadIdx.x == 0) TL_REC(3, 11 + 10 * (PH), (ii << 16) | (tile << 8) | item.z);                           \
    }                                                                                                              \
  }
#define WG_PHASE(PH)                                                                                               \
  if constexpr (CSZ == 8) {                                                                                        \
    WG_LOOP(PH, 0) WG_LOOP(PH, 1) WG_LOOP(PH, 2) WG_LOOP(PH, 3) WG_LOOP(PH, 4) WG_LOOP(PH, 5) WG_LOOP(PH, 6)         \
    WG_LOOP(PH, 7)                                                                                                 \
  } else {                                                                                                         \
    WG_LOOP(PH, 0) WG_LOOP(PH, 1) WG_LOOP(PH, 2) WG_LOOP(PH, 3)                                                    \
  }                                                                                                                \
  { /* the end marker */                                                                                           \
    __syncwarp();                                                                                                  \
    if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);                                                                 \
    ++qk;                                                                                                          \
  }
  if (back_first) {  // the first tile is a narrowest-class tile from the back of the w13 list
    constexpr int C1 = NC - 1;
    constexpr int NN = CSZ * (NC - C1) < NMAX ? CSZ * (NC - C1) : NMAX;
    mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);
    const int t = s_q[qk & 1];
    int ii, tile, half;
    if constexpr (QD) {
      const int4 qd = s_qd[qk & 1];
      ii = qd.x; tile = qd.y; half = qd.z;
    } else {
      decode(0, C1, t, ii, tile, half);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);
    ++qk;
    const int4 item = rs.items[ii];
    wg_tile<NN, NMAX, S, MSN>(smem, full, empty, m, lane, true, tile, ii, item.x + A.ls, item.y, item.z, A, acc,
                              half >= 0 ? (half & 255) : WG_NST, C1 >= FS, rdc);
    if (w13n & 1) asm volatile("bar.arrive 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
    else asm volatile("bar.arrive 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
    ++w13n;
  }
  WG_PHASE(0)
  WG_PHASE(1)
  if (threadIdx.x == 0) TL_REC(3, 255, 0);
#undef WG_PHASE
#undef WG_LOOP
}

}  // namespace okc
// ---------------------------------------------------------------------------------------------------------------
// moe_bws: the <= 32-token, <= 32-local-expert moe_wg without a gather: no scatter of x and no grid barrier before the
// first weight byte. Every CTA derives the routing in ~3 block barriers (one route per thread), then its producer streams
// the weight stages (weights + scales only) and, per tile, the item's activation rows (x rows for w13, inter rows for
// w2) straight from the row-major global tensors into one of two activation slots (segments of K, sized so that
// cnt * segment fits a slot). The consumers read the mma B fragments from those row-major rows with 128-bit shared
// loads (with the packing's K permutation, lane (g, t) needs physical columns 16t .. 16t + 15 of its token's row in a
// k64 chunk: two 16-byte loads), so all widths run per-warp mma.sync.
namespace okc {

constexpr int BW_S = 4;                       // weight ring stages
constexpr int BW_ST = WG_KCS * WG_CH;         // 9216 B: one weight stage (2 k64 chunks of a 128-row tile)
constexpr int BW_XSLOT = 33280;               // one activation slot: cnt rows x (2 L + 16) B, cnt * L <= 16384
constexpr int BW_NMAX = 32;
constexpr int BW_WC = 8;
constexpr int BW_MSN = 8;  // wider items (9..32 routes) run wgmma on core-matrix activations
#ifndef BW_TPF
#define BW_TPF 0
#endif
#ifndef BW_PF
#define BW_PF 0
#endif                      // route warps (R <= 256)

// stages per segment (L / 128) and the row stride for an item of cnt routes
__device__ __forceinline__ int bw_lsh(int cnt) { return cnt <= 4 ? 5 : cnt <= 8 ? 4 : cnt <= 16 ? 3 : 2; }

__host__ __device__ inline int bw_smem_bytes(int R, int lc) {
  const int P = route_positions(R, lc);
  return BW_S * BW_ST + 2 * BW_XSLOT + (2 * BW_S + 4) * 8 + (3 * lc + 4) * 4 + ((P * 2 + 15) & ~15) +
         route_maxitems(R, lc, BW_NMAX) * 16 + (R > 32 * BW_WC ? 2 : 1) * BW_WC * 32 * 4 + 64;
}

// One tile (consumer warp m): K loop over nst stages (whole ring rounds), B from the activation slots, then the epilogue.
template <int N>
__device__ __forceinline__ void bw_tile(const uint8_t* smem, uint32_t xs0, uint64_t* full, uint64_t* empty,
                                        uint64_t* xfull, uint64_t* xempty, int m, int lane, bool m1, int tile, int e,
                                        int start, int cnt, const WgArgs& A, float (&acc)[BW_NMAX / 2], int nst,
                                        bool split, int& rdc, int& xsq) {
  constexpr int S = BW_S, STAGE = BW_ST;
  const int rd0 = rdc;
  rdc += nst / S;
  const int g = lane >> 2, t = lane & 3;
  const int lsh = bw_lsh(cnt), nss = 1 << lsh;
  const int rstride = (2 << (lsh + 7)) + 16;  // 2 L + 16 bytes, L = 128 nss
  uint32_t roff[N / 8];
#pragma unroll
  for (int jb = 0; jb < N / 8; ++jb) roff[jb] = (uint32_t)(min(jb * 8 + g, cnt - 1) * rstride + 32 * t);
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  const uint8_t* wp = smem + m * 512 + lane * 16;
  const uint8_t* sp = smem + 8 * 512 + lane * 16 + m * 2;
  const uint32_t k16 = 16u + (threadIdx.x >> 10);
  uint32_t xb = 0;
  if constexpr (N <= BW_MSN) {
    float acc2[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc2[i] = 0.f;
#pragma unroll 1
    for (int rd = 0; rd < nst / S; ++rd) {
      const uint32_t ph = (rd0 + rd) & 1;
      const int st0 = rd * S;
      if ((st0 & (nss - 1)) == 0) {  // a new activation segment
        if (st0 > 0) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);
        }
        mbar_wait(&xfull[xsq & 1], (xsq >> 1) & 1);
        xb = xs0 + (xsq & 1) * BW_XSLOT;
        ++xsq;
      }
      const uint32_t xr = xb + ((st0 & (nss - 1)) << 8);
#pragma unroll
      for (int s = 0; s < S; ++s) {
        mbar_wait(&full[s], ph);
        uint4 cw[WG_KCS];
        uint32_t cs[WG_KCS];
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * WG_CH);
          cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * WG_CH);
        }
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          uint32_t bf[N / 8][2][4];
#pragma unroll
          for (int jb = 0; jb < N / 8; ++jb)
#pragma unroll
            for (int q = 0; q < 2; ++q)
              asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                           : "=r"(bf[jb][q][0]), "=r"(bf[jb][q][1]), "=r"(bf[jb][q][2]), "=r"(bf[jb][q][3])
                           : "r"(xr + roff[jb] + s * 256 + c * 128 + q * 16));
          if (c == WG_KCS - 1) {
            uint32_t dep = 0;
#pragma unroll
            for (int c2 = 0; c2 < WG_KCS; ++c2) dep ^= cw[c2].x ^ cs[c2];
            __syncwarp();
            if (lane == 0) mbar_arrive_after(&empty[s], dep);
          }
          uint32_t a[4][4];
          wg_dequant(cw[c], cs[c], a, k16);
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int jb = 0; jb < N / 8; ++jb)
              mma_bf16(*reinterpret_cast<float(*)[4]>((j & 1 ? acc2 : acc) + 4 * jb), a[j][0], a[j][1], a[j][2], a[j][3],
                       bf[jb][j >> 1][(j & 1) * 2], bf[jb][j >> 1][(j & 1) * 2 + 1]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  } else if constexpr (N > BW_MSN) {  // widest: wgmma, B = core-matrix blocks (n8 x 2048 B per stage) in the slot
    uint32_t a[WG_KCS][4][4];
#pragma unroll 1
    for (int rd = 0; rd < nst / S; ++rd) {
      const uint32_t ph = (rd0 + rd) & 1;
      if (rd > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);
      }
      mbar_wait(&xfull[xsq & 1], (xsq >> 1) & 1);
      const uint32_t d0 = wgr::desc_lo(xs0 + (xsq & 1) * BW_XSLOT);
      ++xsq;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        mbar_wait(&full[s], ph);
        uint4 cw[WG_KCS];
        uint32_t cs[WG_KCS];
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * WG_CH);
          cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * WG_CH);
        }
        {
          uint32_t dep = 0;
#pragma unroll
          for (int c2 = 0; c2 < WG_KCS; ++c2) dep ^= cw[c2].x ^ cs[c2];
          __syncwarp();
          if (lane == 0) mbar_arrive_after(&empty[s], dep);
        }
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          wg_dequant(cw[c], cs[c], a[c], k16);
          wgr::fence();
#pragma unroll
          for (int j = 0; j < 4; ++j) wgr::mma<N, 2048>(acc, a[c][j], d0 + ((s * (N / 8) * 2048 + c * 1024 + j * 256) >> 4));
          wgr::commit();
          wgr::wait<1>();
        }
      }
      wgr::wait<0>();  // the slot is released at the next round / tile end: its wgmmas must be done
    }
  } else {  // wide: one accumulator chain per n8 block (N / 8 independent chains), B loaded per n8 block
#pragma unroll 1
    for (int rd = 0; rd < nst / S; ++rd) {
      const uint32_t ph = (rd0 + rd) & 1;
      const int st0 = rd * S;
      if ((st0 & (nss - 1)) == 0) {
        if (st0 > 0) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);
        }
        mbar_wait(&xfull[xsq & 1], (xsq >> 1) & 1);
        xb = xs0 + (xsq & 1) * BW_XSLOT;
        ++xsq;
      }
      const uint32_t xr = xb + ((st0 & (nss - 1)) << 8);
#pragma unroll
      for (int s = 0; s < S; ++s) {
        mbar_wait(&full[s], ph);
        uint4 cw[WG_KCS];
        uint32_t cs[WG_KCS];
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * WG_CH);
          cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * WG_CH);
        }
        {
          uint32_t dep = 0;
#pragma unroll
          for (int c2 = 0; c2 < WG_KCS; ++c2) dep ^= cw[c2].x ^ cs[c2];
          __syncwarp();
          if (lane == 0) mbar_arrive_after(&empty[s], dep);  // the weights are in registers (B is in the slot)
        }
#pragma unroll
        for (int c = 0; c < WG_KCS; ++c) {
          uint32_t a[4][4];
          wg_dequant(cw[c], cs[c], a, k16);
#pragma unroll
          for (int jb = 0; jb < N / 8; ++jb) {
            uint32_t bf[2][4];
#pragma unroll
            for (int q = 0; q < 2; ++q)
              asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                           : "=r"(bf[q][0]), "=r"(bf[q][1]), "=r"(bf[q][2]), "=r"(bf[q][3])
                           : "r"(xr + roff[jb] + s * 256 + c * 128 + q * 16));
#pragma unroll
            for (int j = 0; j < 4; ++j)
              mma_bf16(*reinterpret_cast<float(*)[4]>(acc + 4 * jb), a[j][0], a[j][1], a[j][2], a[j][3],
                       bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
          }
        }
      }
    }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);  // the tile's last segment

  if (m1) {
    const float sc = __ldg(A.gs13 + e) * 8192.f;
    const int f = tile * 64 + m * 8 + g;
#pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = jb * 8 + 2 * t + h;
        if (col < cnt) {
          const float gt = acc[4 * jb + h] * sc, up = acc[4 * jb + 2 + h] * sc;
          const __nv_bfloat16 v = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
          if constexpr (N > BW_MSN) A.inter2[cm_off(start + col, f, A.rp8)] = v;  // the wide items' inter
          else A.inter[(size_t)(start + col) * KD + f] = v;
          if (split) A.y[(size_t)(start + col) * KD + f] = 0.f;
        }
      }
    }
  } else {
    const float sc = __ldg(A.gs2 + e) * 8192.f;
    const int f = tile * 128 + m * 16 + g;
#pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = jb * 8 + 2 * t + h;
        if (col < cnt) {
          float* yp = A.y + (size_t)(start + col) * KD + f;
          if (split) {
            atomicAdd(yp, acc[4 * jb + h] * sc);
            atomicAdd(yp + 8, acc[4 * jb + 2 + h] * sc);
          } else {
            yp[0] = acc[4 * jb + h] * sc;
            yp[8] = acc[4 * jb + 2 + h] * sc;
          }
        }
      }
    }
  }
}

// RP routes per routing thread: 1 up to 32 tokens, 2 up to 64 (the items of an expert's > 32 routes split)
template <int RP>
__global__ void __launch_bounds__(320, 2) moe_bws(WgArgs A) {
  constexpr int S = BW_S, STAGE = BW_ST, NMAX = BW_NMAX;
  constexpr int CSZ = 8, NC = 8;
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_cit[NC + 1];
  __shared__ int s_q[2];
  __shared__ int4 s_first;
  __shared__ int s_wide;
  __shared__ int4 s_qd[2];
  __shared__ __align__(8) uint64_t s_qfull[2], s_qempty[2];
  uint8_t* xsm = smem + S * STAGE;
  uint64_t* full = reinterpret_cast<uint64_t*>(xsm + 2 * BW_XSLOT);
  uint64_t* empty = full + S;
  uint64_t* xfull = empty + S;
  uint64_t* xempty = xfull + 2;
  RouteSmem rs;
  rs.cnt = reinterpret_cast<int*>(xempty + 2);
  rs.seg = rs.cnt + A.lc;
  rs.ioff = rs.seg + A.lc;
  rs.misc = rs.ioff + A.lc;
  rs.ptok = nullptr;
  rs.pt16 = reinterpret_cast<uint16_t*>(rs.misc + 4);
  {
    const int off = (int)(reinterpret_cast<uint8_t*>(rs.pt16 + route_positions(A.R, A.lc)) - smem);
    rs.items = reinterpret_cast<int4*>(smem + ((off + 15) & ~15));
  }
  int* wc = reinterpret_cast<int*>(rs.items + route_maxitems(A.R, A.lc, NMAX));  // [RP * BW_WC][32]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) TL_REC(3, 0, 0);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *A.pflag = 0;
    __threadfence();
  }
  // the producer's first dynamic w13 claim and the PDL wait overlap the routing
  int nxt0 = 0;
  if (warp == WG_CWARPS && lane == 0) {
    pdl_wait();
    nxt0 = atomicAdd(A.ctr, 1);
  }
  // ---- routing: RP routes per thread of the first 8 warps (route q * 256 + thread: virtual warp q * 8 + warp)
  int ev[RP], rkv[RP];
  if (warp < BW_WC) {
#pragma unroll
    for (int q = 0; q < RP; ++q) {
      const int r = q * 32 * BW_WC + warp * 32 + lane;
      ev[q] = -1;
      rkv[q] = 0;
      if (r < A.R) {
        const int d = __ldg(A.ids + r) - A.ls;
        if (d >= 0 && d < A.lc) ev[q] = d;
      }
      wc[(q * BW_WC + warp) * 32 + lane] = 0;
    }
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], WG_CWARPS);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(&xfull[i], 1);
      mbar_init(&xempty[i], WG_CWARPS);
      mbar_init(&s_qfull[i], 1);
      mbar_init(&s_qempty[i], WG_CWARPS + 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp < BW_WC) {
    __syncwarp();
#pragma unroll
    for (int q = 0; q < RP; ++q) {
      const unsigned peers = __match_any_sync(0xffffffffu, ev[q]);
      rkv[q] = __popc(peers & ((1u << lane) - 1u));
      if (ev[q] >= 0 && rkv[q] == 0) wc[(q * BW_WC + warp) * 32 + ev[q]] = __popc(peers);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < route_positions(A.R, A.lc); i += blockDim.x) rs.pt16[i] = 0xFFFF;
  if (warp == 0) {  // lane = local expert: totals, per-warp prefixes, segments, the items, class ranks
    int c = 0;
#pragma unroll
    for (int w = 0; w < RP * BW_WC; ++w) {
      const int v = wc[w * 32 + lane];
      wc[w * 32 + lane] = c;
      c += v;
    }
    if (lane >= A.lc) c = 0;
    // items: one per expert unless it has more than 32 routes (only with duplicate experts in a token's top-k):
    // then split evenly in multiples of 8 positions, all in the class of the widest (moe_wg's rule)
    const int pad = (c + 7) & ~7, nk = (c + BW_NMAX - 1) / BW_NMAX, n8 = (c + 7) >> 3;
    const int wmax = c <= BW_NMAX ? max(c, 1) : 8 * ((n8 + nk - 1) / nk);
    int ps = pad, is = nk;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, ps, d), b = __shfl_up_sync(0xffffffffu, is, d);
      if (lane >= d) {
        ps += a;
        is += b;
      }
    }
    const int seg = ps - pad, io = is - nk;
    const int cl = NC - 1 - min((wmax - 1) / CSZ, NC - 1);
    int before, below;
    class_rank(cl, nk, NC, lane, before, below);
    if (lane < A.lc) {
      rs.cnt[lane] = wmax;  // the expert's item width (> BW_MSN: core-matrix activations)
      rs.seg[lane] = seg;
      rs.ioff[lane] = io;
    }
    if (nk == 1) {
      int* it = reinterpret_cast<int*>(rs.items + io);
      it[0] = lane;
      it[1] = seg;
      it[2] = c;
      reinterpret_cast<int*>(rs.items + before)[3] = io;
    } else {
      for (int k = 0; k < nk; ++k) {
        const int p0 = 8 * ((k * n8 + nk - 1) / nk), p1 = min(c, 8 * (((k + 1) * n8 + nk - 1) / nk));
        int* it = reinterpret_cast<int*>(rs.items + io + k);
        it[0] = lane;
        it[1] = seg + p0;
        it[2] = p1 - p0;
        reinterpret_cast<int*>(rs.items + before + k)[3] = io + k;
      }
    }
    if (lane <= NC) s_cit[lane] = below;
    {
      const unsigned wb = __ballot_sync(0xffffffffu, c > 0 && wmax > BW_MSN);
      if (lane == 0) s_wide = wb != 0u;
    }
    if (lane == 31) {
      rs.misc[0] = is;
      rs.misc[1] = ps;
    }
    // this CTA's static first w13 tile (as the producer derives it below), its first ring round and activation
    // segment issued from here: the producer's code is cold after the judge's flush (~3 us of instruction fetch)
    {
      const int G = gridDim.x, ni = __shfl_sync(0xffffffffu, is, 31), b7 = __shfl_sync(0xffffffffu, below, NC - 1);
      const int tot1 = WG_UPP1 * ni;
      const int nbk = tot1 >= 2 * G ? min(G / 2, WG_UPP1 * (ni - b7)) : 0;
      const int t0 = (int)blockIdx.x >= G - nbk ? tot1 - 1 - ((int)blockIdx.x - (G - nbk)) : (int)blockIdx.x;
      if (lane == 0) s_first.x = -1;
      __syncwarp();
      const unsigned own = __ballot_sync(0xffffffffu, t0 < tot1 && nk && before <= (t0 >> 6) && (t0 >> 6) < before + nk);
      if (own) {
        const int e0 = __ffs(own) - 1, c0 = __shfl_sync(0xffffffffu, c, e0), lsh0 = bw_lsh(c0);
        // (wider or split: the producer copies the activations itself)
        const bool xrow = c0 <= BW_MSN && __shfl_sync(0xffffffffu, nk, e0) == 1 && RP == 1;  // lane = token
        if (lane == e0 && xrow) mbar_expect_tx(&xfull[0], (uint32_t)c0 * (256u << lsh0));
        // its activation rows first (lane = token; topk 8, <= 32 tokens: rows in token order = route order), then the
        // first ring round: the SM's TMA engine serves the copies in issue order
        int hit = 0;  // this token's routes to e0 (more than one only with duplicate experts in its top-k)
        if (xrow && lane * 8 < A.R) {
          const int4 i0 = __ldg(reinterpret_cast<const int4*>(A.ids) + 2 * lane);
          const int4 i1 = __ldg(reinterpret_cast<const int4*>(A.ids) + 2 * lane + 1);
          const int g0 = e0 + A.ls;
          hit = (i0.x == g0) + (i0.y == g0) + (i0.z == g0) + (i0.w == g0) + (i1.x == g0) + (i1.y == g0) + (i1.z == g0) +
                (i1.w == g0);
        }
        const unsigned hm = __ballot_sync(0xffffffffu, hit > 0);
        int hx = __popc(hm & ((1u << lane) - 1u));  // rows before this token's (positions in route order)
        if (__any_sync(0xffffffffu, hit > 1)) {
          hx = hit;
#pragma unroll
          for (int d = 1; d < 32; d <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, hx, d);
            if (lane >= d) hx += a;
          }
          hx -= hit;
        }
        for (int j = 0; j < hit; ++j)
          bulk_g2s(xsm + (hx + j) * ((2 << (lsh0 + 7)) + 16), A.x + (size_t)lane * KD, 256u << lsh0, &xfull[0]);
        if (lane == e0) {
          const uint64_t pol = policy_evict_first();
          const uint8_t* wsrc = A.w13 + ((size_t)(lane + A.ls) * WG_UPP1 + (t0 & 63)) * NKC * WG_CH;
#pragma unroll
          for (int s = 0; s < S; ++s) {
            mbar_expect_tx(&full[s], STAGE);
            bulk_g2s_pol(smem + s * STAGE, wsrc + s * STAGE, STAGE, &full[s], pol);
          }
          s_first = make_int4(lane, t0, c, xrow ? 1 : 0);
#pragma unroll 1
          for (int s = S; s < S + BW_TPF; ++s)  // the next stages into L2, behind the first round in the TMA queue
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(wsrc + s * STAGE), "r"((uint32_t)STAGE) : "memory");
          s_q[0] = t0;
          s_qd[0] = make_int4(io + (t0 >> 6) - before, t0 & 63, -1, 0);
          mbar_arrive(&s_qfull[0]);
        }
      }
    }
  }
  __syncthreads();
  if (BW_PF > 0 && s_first.x >= 0 && warp < BW_WC) {  // the first tile's next stages into L2 by the load units
    const uint8_t* src = A.w13 + ((size_t)(s_first.x + A.ls) * WG_UPP1 + (s_first.y & 63)) * NKC * WG_CH + S * STAGE;
    for (int i = threadIdx.x; i < BW_PF * STAGE / 128; i += BW_WC * 32)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(src + i * 128));
  }
  if (warp < BW_WC) {
#pragma unroll
    for (int q = 0; q < RP; ++q) {
      const int r = q * 32 * BW_WC + warp * 32 + lane, e = ev[q];
      if (r < A.R) {
        const int p = e >= 0 ? rs.seg[e] + wc[(q * BW_WC + warp) * 32 + e] + rkv[q] : -1;
        if (e >= 0) rs.pt16[p] = (uint16_t)r;
        if (blockIdx.x == 0) A.pos_out[r] = p;
      }
    }
  }
  __syncthreads();
  if (blockIdx.x == 0 && threadIdx.x == 0) red_release_add(A.pflag, 1);
  if (threadIdx.x == 0) TL_REC(3, 1, rs.misc[0]);

  constexpr int FS = NC - 1;
  constexpr int PQ = WG_NST / 8 >= S ? 8 : WG_NST / S;
  const int nq = min(s_cit[NC] - s_cit[FS], ((int)gridDim.x + PQ * WG_UPP2 - 1) / (PQ * WG_UPP2));
  auto tst = [&](int ph, int c) {
    return ph ? WG_UPP2 * (s_cit[c] + (c > FS ? s_cit[c] - s_cit[FS] + (PQ - 2) * nq : 0)) : WG_UPP1 * s_cit[c];
  };
  const int total1 = tst(0, NC), total2 = tst(1, NC);
  const int nback = total1 >= 2 * (int)gridDim.x ? min((int)gridDim.x / 2, WG_UPP1 * (s_cit[NC] - s_cit[FS])) : 0;
  const int front_end = total1 - nback;
  const int gfront = (int)gridDim.x - nback;
  const bool back_first = (int)blockIdx.x >= gfront;
  auto decode = [&](int ph, int c, int t, int& ii, int& tile, int& half) {
    const int upp = ph ? WG_UPP2 : WG_UPP1;
    int idx = t - tst(ph, c);
    if (!(ph && c >= FS)) {
      const int k = idx / upp;
      ii = rs.items[s_cit[c] + k].w;
      tile = idx - k * upp;
      half = -1;
      return;
    }
    const int nh = (s_cit[NC] - s_cit[FS] - nq) * 2 * upp;
    if (idx < nh) {
      const int k = idx / (2 * upp), rr = idx - k * 2 * upp;
      ii = rs.items[s_cit[c] + k].w;
      tile = rr >> 1;
      half = ((rr & 1) * (WG_NST / 2) << 8) | (WG_NST / 2);
    } else {
      idx -= nh;
      const int k = idx / (PQ * upp), rr = idx - k * PQ * upp;
      ii = rs.items[s_cit[c] + (s_cit[NC] - s_cit[FS] - nq) + k].w;
      tile = rr / PQ;
      half = ((rr % PQ) * (WG_NST / PQ) << 8) | (WG_NST / PQ);
    }
  };
  auto cls_of = [&](int ph, int t) {
    int c = 0;
    while (c + 1 < NC && tst(ph, c + 1) <= t) ++c;
    return c;
  };

  if (warp >= WG_CWARPS) {
    if (warp == WG_CWARPS && lane == 0) {
      const uint64_t pol = policy_evict_first();
      uint64_t pol_x;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      const int b = blockIdx.x;
      int qk = 0;
      auto push = [&](int v, int ii = 0, int tile = 0, int half = 0) {
        const int sl = qk & 1;
        if (qk >= 2) mbar_wait(&s_qempty[sl], ((qk >> 1) & 1) ^ 1);
        s_q[sl] = v;
        s_qd[sl] = make_int4(ii, tile, half, 0);
        mbar_arrive(&s_qfull[sl]);
        ++qk;
      };
      int rdg = 0, xp = 0;
      bool first = s_first.x >= 0;
      const bool firstx = first && s_first.w != 0;  // its first activation segment issued by the routing warp too
      if (first) qk = 1;
      for (int ph = 0; ph < 2; ++ph) {
        const int tot = ph ? total2 : total1;
        int* ctr = A.ctr + ph;
        int t = ph == 0 ? (back_first ? total1 - 1 - (b - gfront) : b) : atomicAdd(ctr, 1);
        int ii = 0, tile = 0, half = -1;
        if (t < tot) {
          if (ph == 0) {  // w13 tiles: item rank t / 64 in class order (classes start at whole items)
            ii = rs.items[t >> 6].w;
            tile = t & 63;
          } else {
            decode(ph, cls_of(ph, t), t, ii, tile, half);
          }
        }
        bool firstw = ph == 0;
        while (t < tot) {
          if (!first) push(t, ii, tile, half);
          int nxt = ph == 0 ? gfront + (firstw ? nxt0 : atomicAdd(ctr, 1)) : 0;
          firstw = false;
          if (ph == 0 && nxt >= front_end) nxt = tot;
          const bool m1 = ph == 0;
          bool ndec = false;
          int nii = 0, ntile = 0, nhalf = 0;
          const int upp = m1 ? WG_UPP1 : WG_UPP2;
          const int4 item = rs.items[ii];
          const int cnt = item.z;
          const int wdt = rs.cnt[item.x];  // the expert's item width (class): > BW_MSN = wgmma, x per ring round
          const int lsh = wdt > BW_MSN ? 2 : bw_lsh(cnt), nss = 1 << lsh;
          const int rstride = (2 << (lsh + 7)) + 16;
          const int sl0 = half >= 0 ? half >> 8 : 0, sl1 = half >= 0 ? sl0 + (half & 255) : WG_NST;
          const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + ((size_t)(item.x + A.ls) * upp + tile) * NKC * WG_CH +
                                (size_t)sl0 * WG_KCS * WG_CH;
          bool wait_dep = !m1 || wdt > BW_MSN;
          const int nr = (sl1 - sl0) / S;
          for (int rr = 0; rr < nr; ++rr, ++rdg) {
            const uint32_t par = (rdg & 1) ^ 1;
            if (ph == 1 && rr == nr - 1) nxt = atomicAdd(ctr, 1);
            const int st0 = rr * S;
#pragma unroll
            for (int s = 0; s < S; ++s) {
              if (!first) {
                if (rdg > 0) mbar_wait(&empty[s], par);
                mbar_expect_tx(&full[s], STAGE);
                bulk_g2s_pol(smem + s * STAGE, wsrc, STAGE, &full[s], pol);
              }
              wsrc += STAGE;
              if (first && firstx && s == 0) {
                ++xp;
              } else if (s == 0 && (st0 & (nss - 1)) == 0) {  // a new activation segment of this piece
                if (wait_dep) {
                  if (m1) {  // (wide items only) the rows scattered into the core-matrix input
                    while (ld_acquire(A.ctr + 2 + ii) < cnt) __nanosleep(32);
                  } else {
                    while (ld_acquire(A.done + ii) < WG_UPP1 * WG_CWARPS) __nanosleep(64);
                  }
                  asm volatile("fence.proxy.async.global;" ::: "memory");
                  wait_dep = false;
                }
                const int sl = xp & 1;
                if (xp >= 2) mbar_wait(&xempty[sl], ((xp >> 1) & 1) ^ 1);
                if (wdt > BW_MSN) {  // one round of per-stage core-matrix blocks (v7q's layout, n8 x 2048 B)
                  const uint32_t xb = (uint32_t)((wdt + 7) >> 3) * 2048u;  // the class's n8 blocks
                  mbar_expect_tx(&xfull[sl], S * xb);
                  const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(m1 ? A.xs : A.inter2) +
                                        (size_t)(item.y >> 3) * 2048 + (size_t)(sl0 + st0) * A.rp8 * 2048;
#pragma unroll
                  for (int s2 = 0; s2 < S; ++s2)
                    bulk_g2s_pol(xsm + sl * BW_XSLOT + s2 * xb, xsrc + (size_t)s2 * A.rp8 * 2048, xb, &xfull[sl], pol_x);
                  ++xp;
                  continue;
                }
                const int nseg = min(nss, sl1 - sl0 - st0);
                const uint32_t rb = (uint32_t)nseg * 256;
                mbar_expect_tx(&xfull[sl], rb * cnt);
                uint8_t* dst = xsm + sl * BW_XSLOT;
                const int k0 = (sl0 + st0) * 128;
                for (int i = 0; i < cnt; ++i) {
                  const __nv_bfloat16* src = m1 ? A.x + (size_t)((rs.pt16[item.y + i] >> 3)) * KD + k0
                                                : A.inter + (size_t)(item.y + i) * KD + k0;
                  bulk_g2s_pol(dst + i * rstride, src, rb, &xfull[sl], pol_x);
                }
                ++xp;
              }
            }
            first = false;
            if (!ndec && (ph == 0 || rr == nr - 1)) {
              ndec = true;
              if (nxt < tot) {
                if (ph == 0) {
                  nii = rs.items[nxt >> 6].w;
                  ntile = nxt & 63;
                  nhalf = -1;
                } else {
                  decode(ph, cls_of(ph, nxt), nxt, nii, ntile, nhalf);
                }
              }
            }
          }
          t = nxt;
          ii = nii;
          tile = ntile;
          half = nhalf;
        }
        push(-1);
      }
    } else if (warp == WG_CWARPS + 1) {
      int qk = 0, n = 0;
      for (int ph = 0; ph < 2; ++ph) {
        while (true) {
          mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);
          const int t = s_q[qk & 1];
          const int qii = s_qd[qk & 1].x;
          __syncwarp();
          if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);
          ++qk;
          if (t < 0) break;
          if (ph == 0) {
            if (n & 1) asm volatile("bar.sync 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
            else asm volatile("bar.sync 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
            if (lane == 0) red_release_add(A.done + qii, WG_CWARPS);
            ++n;
          }
        }
      }
    }
    return;
  }
  pdl_wait();
  pdl_trigger();
  if (s_wide) {  // rows of the items wider than BW_MSN: position p by CTA p % G into xs (cm_off), counted per item
    const int ct = threadIdx.x, pend = rs.misc[1];
    for (int p = blockIdx.x; p < pend; p += gridDim.x) {
      const int rr = rs.pt16[p];
      if (rr == 0xFFFF) continue;
      const int ee = __ldg(A.ids + rr) - A.ls;
      if (rs.cnt[ee] <= BW_MSN) continue;
      const __nv_bfloat16* xr = A.x + (size_t)(rr >> 3) * KD;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int q = ct + h * WG_CWARPS * 32;
        const int c = q >> 3, r8 = q & 7, j = r8 >> 1, kh = r8 & 1;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(xr + c * 64 + 4 * j + 2 * kh);
        uint4 row;
        row.x = __ldg(src);
        row.y = __ldg(src + 8);
        row.z = __ldg(src + 16);
        row.w = __ldg(src + 24);
        const size_t off = ((size_t)((c >> 1) * A.rp8 + (p >> 3)) * 2048 + (c & 1) * 1024 + r8 * 128 + (p & 7) * 16) >> 1;
        *reinterpret_cast<uint4*>(A.xsw + off) = row;
      }
      bar_sync(1, WG_CWARPS * 32);
      if (threadIdx.x == 0) {  // the item holding position p (an expert's items are consecutive)
        int k = rs.ioff[ee];
        while (p >= rs.items[k].y + rs.items[k].z) ++k;
        red_release_add(A.ctr + 2 + k, 1);
      }
    }
  }
  const uint32_t xs0 = smem_u32(xsm);
  int w13n = 0, rdc = 0, xsq = 0, qk = 0;
  float acc[NMAX / 2];
  const int m = warp;
#define BW_LOOP(PH, C)                                                                                             \
  if constexpr (CSZ * (NC - 1 - (C)) < NMAX) {                                                                     \
    constexpr int NN = CSZ * (NC - (C)) < NMAX ? CSZ * (NC - (C)) : NMAX;                                         \
    const int tend = tst((PH), (C) + 1);                                                                           \
    while (true) {                                                                                                 \
      mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);                                                                  \
      const int t = s_q[qk & 1];                                                                                   \
      if (t < 0 || t >= tend) break;                                                                               \
      const int4 qd = s_qd[qk & 1];                                                                                \
      __syncwarp();                                                                                                \
      if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);                                                               \
      ++qk;                                                                                                        \
      const int4 item = rs.items[qd.x];                                                                            \
      bw_tile<NN>(smem, xs0, full, empty, xfull, xempty, m, lane, (PH) == 0, qd.y, item.x + A.ls, item.y, item.z, A, \
                  acc, qd.z >= 0 ? (qd.z & 255) : WG_NST, (C) >= FS, rdc, xsq);                                    \
      if ((PH) == 0) {                                                                                             \
        if (w13n & 1) asm volatile("bar.arrive 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");                    \
        else asm volatile("bar.arrive 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");                             \
        ++w13n;                                                                                                    \
      }                                                                                                            \
    }                                                                                                              \
  }
#define BW_PHASE(PH)                                                                                               \
  BW_LOOP(PH, 4) BW_LOOP(PH, 5) BW_LOOP(PH, 6) BW_LOOP(PH, 7)                                                      \
  {                                                                                                                \
    __syncwarp();                                                                                                  \
    if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);                                                                 \
    ++qk;                                                                                                          \
  }
  if (back_first) {
    mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);
    const int4 qd = s_qd[qk & 1];
    __syncwarp();
    if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);
    ++qk;
    const int4 item = rs.items[qd.x];
    bw_tile<8>(smem, xs0, full, empty, xfull, xempty, m, lane, true, qd.y, item.x + A.ls, item.y, item.z, A, acc,
               qd.z >= 0 ? (qd.z & 255) : WG_NST, true, rdc, xsq);
    if (w13n & 1) asm volatile("bar.arrive 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
    else asm volatile("bar.arrive 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
    ++w13n;
  }
  BW_PHASE(0)
  BW_PHASE(1)
  if (threadIdx.x == 0) TL_REC(3, 255, 0);
#undef BW_PHASE
#undef BW_LOOP
}

}  // namespace okc
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <map>

template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}

static int num_sms() {
  static int n = 0;
  if (!n) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

// Co-resident CTAs per SM of a kernel at a dynamic smem size (the persistent grids wait on each other's CTAs, so the
// grid is exactly the co-resident count). The kernel's dynamic smem limit is raised to the largest size ever requested
// (a later launch with a smaller size must not lower it).
template <typename K>
static int resident(K kern, int threads, int smem) {
  static std::map<std::pair<const void*, int>, int> cache;
  static std::map<const void*, int> limit;
  const void* kp = reinterpret_cast<const void*>(kern);
  auto lim = limit.find(kp);
  if (lim == limit.end() || lim->second < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                "smem ", smem, " too large");
    limit[kp] = smem;
  }
  auto key = std::make_pair(kp, smem);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  int r = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, kern, threads, smem);
  TORCH_CHECK(r >= 1, "kernel does not fit on an SM (smem ", smem, ")");
  cache[key] = r;
  return r;
}

template <bool GATHER, int MT, int NT, int S, int KPS, bool DY = false>
static void launch_gemm(const okc::GemmArgs& a, cudaStream_t st) {
  const int smem = GATHER ? okc::gemm_smem_bytes<MT, NT, S, KPS>(a.R, a.lc, a.chunk)
                          : okc::gemm_smem_bytes_ep<MT, NT, S, KPS>(a.R, a.lc, a.chunk);
  auto kern = okc::moe_gemm<GATHER, MT, NT, S, KPS, DY>;
  const int nth = GATHER ? 160 : 192;
  int r = resident(kern, nth, smem);
  // one token (<= 8 routes, ~3 experts): 2 CTAs per SM (fewer, longer CTAs: measured 1.8% faster over 7 routings at
  // 1 token, 1.6% slower at 2)
  if (!GATHER && a.R <= 16) r = std::min(r, 2);
  // direct rows at 2 CTAs/SM (<= 2 tokens): one SM per token runs one CTA fewer, so the token's finalize CTA (<= 96
  // registers: 4 warps per SM sub-partition beside one CTA's 6 warps x 64) is resident before the GEMM ends and its
  // pre-wait part (ids, positions, code fetch) is off the tail. (3 CTAs/SM: the finalize would need a whole SM.)
  const int grid = GATHER ? r * num_sms() : r * num_sms() - (a.R + a.topk - 1) / a.topk;
  if constexpr (!GATHER) {
    if (r == 3) {
      auto k3 = okc::moe_gemm_r3<MT, NT, S, KPS, DY>;
      if (resident(k3, nth, smem) >= 3) {
        launch_pdl(k3, dim3(grid), dim3(nth), smem, st, a);
        return;
      }
    }
  }
  launch_pdl(kern, dim3(grid), dim3(nth), smem, st, a);
}

// Both mma.sync expert GEMMs (moe_gemm). gather: copy the routed x rows into 8-row blocks first (xg); gcnt, done:
// zeroed step counters (moe_finalize re-zeroes them).
void moe_gemm(int64_t gather, int64_t mt, int64_t stages, torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2,
              torch::Tensor gs2, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor x, torch::Tensor xg,
              torch::Tensor inter, torch::Tensor y, torch::Tensor gcnt, torch::Tensor done, torch::Tensor pos) {
  okc::GemmArgs a = {};
  a.pos_out = pos.data_ptr<int>();
  a.w13 = w13.data_ptr<uint8_t>();
  a.w2 = w2.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>();
  a.gs2 = gs2.data_ptr<float>();
  a.ids = ids.data_ptr<int>();
  a.xh = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.xg = reinterpret_cast<__nv_bfloat16*>(xg.data_ptr());
  a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  a.y = y.data_ptr<float>();
  a.gcnt = gcnt.data_ptr<int>();
  a.done = done.data_ptr<int>();
  a.R = ids.numel();
  a.topk = ids.size(1);
  a.ls = ls;
  a.lc = lc;
  a.chunk = 8;
  TORCH_CHECK(done.numel() >= a.R / a.chunk + lc + 1, "done buffer too small");
  auto st = c10::cuda::getCurrentCUDAStream();
  // DY2 (dynamic unit claims) above 32 routes (5-8 tokens): at 2-4 tokens the static units are balanced and the
  // claim protocol costs ~1%
  if (!gather && mt == 2 && stages == 4) return a.R > 32 ? launch_gemm<false, 2, 1, 4, 2, true>(a, st) : launch_gemm<false, 2, 1, 4, 2>(a, st);
  if (!gather && mt == 2 && stages == 3) return launch_gemm<false, 2, 1, 3, 2>(a, st);
  if (gather && mt == 8 && stages == 2) return launch_gemm<true, 8, 1, 2, 1>(a, st);
  TORCH_CHECK(false, "bad moe_gemm config");
}

// dz: counters to re-zero for the next step (the GEMM launch's)
void moe_finalize(torch::Tensor y, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor pos, int64_t pos_mode,
                  torch::Tensor topk_w, torch::Tensor pw, double eps, torch::Tensor out, torch::Tensor gcnt,
                  torch::Tensor dz, int64_t res) {
  auto st = c10::cuda::getCurrentCUDAStream();
  const int T = out.size(0);
  TORCH_CHECK(pos_mode == 3 || ids.numel() <= 8 * 512, "token_positions handles at most 4096 routes");
  if (res >= 4 && res <= 6) {  // the moe_wg path up to #SMs tokens: clusters of 2 / 4 / 8 CTAs per token
    const int SPL = 1 << (res - 3);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(T * SPL);
    cfg.blockDim = dim3(512 / SPL);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = SPL;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    TORCH_CHECK(SPL == 8 || SPL == 2, "moe_finalize_cl: SPL 8 or 2");
    auto kern = SPL == 8 ? okc::moe_finalize_cl<8> : okc::moe_finalize_cl<2>;
    cudaLaunchKernelEx(&cfg, kern, (const float*)y.data_ptr<float>(), (int)ids.numel(),
                       (const int*)pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
                       (const __nv_bfloat16*)reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), (float)eps,
                       (int)topk_w.size(1), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                       gcnt.numel() ? gcnt.data_ptr<int>() : (int*)nullptr,
                       dz.numel() ? dz.data_ptr<int>() : (int*)nullptr, (int)dz.numel());
    return;
  }
  if (res == 2 || res == 7) {
    launch_pdl(res == 7 ? okc::moe_finalize_cyb : okc::moe_finalize_c, dim3(T), dim3(512), 0, st, (const float*)y.data_ptr<float>(),
               (const int*)ids.data_ptr<int>(), (int)ids.numel(), (int)ls, (int)lc,
               pos_mode == 3 ? (const int*)pos.data_ptr<int>() : (const int*)nullptr, (const float*)topk_w.data_ptr<float>(),
               (const __nv_bfloat16*)reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), (float)eps, (int)topk_w.size(1),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), gcnt.numel() ? gcnt.data_ptr<int>() : (int*)nullptr,
               dz.numel() ? dz.data_ptr<int>() : (int*)nullptr, (int)dz.numel());
    return;
  }
  TORCH_CHECK(false, "moe_finalize: unknown mode ", res);
}

template <int NMAX, int S, int CPS, int MSN = okc::WG_MSN, bool PTS = false>
static void launch_wg(const okc::WgArgs& a, cudaStream_t st) {
  const int smem = okc::wg_smem_bytes<NMAX, S>(a.R, a.lc, PTS ? a.gmin : 1);
  auto kern = okc::moe_wg<NMAX, S, CPS, MSN, PTS>;
  const int r = resident(kern, okc::wg_threads<CPS>(), smem);  // the w2 tiles wait on w13 tiles: all co-resident
  launch_pdl(kern, dim3(r * num_sms()), dim3(okc::wg_threads<CPS>()), smem, st, a);
}

// Both expert GEMMs with wgmma; w13 / w2: the MT=8 packing; items of at most 64 routes; x / inter in core-matrix layout
// (rp8 groups of 8 positions); done: zeroed int32 [>= items] (moe_finalize re-zeroes it).
void moe_wg(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids,
            int64_t ls, int64_t lc, int64_t rp8, torch::Tensor x, torch::Tensor xs, torch::Tensor inter, torch::Tensor y,
            torch::Tensor done, torch::Tensor gcnt, torch::Tensor pos) {
  okc::WgArgs a;
  a.pos_out = pos.data_ptr<int>();
  a.pflag = gcnt.data_ptr<int>() + 3;
  a.w13 = w13.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>();
  a.w2 = w2.data_ptr<uint8_t>();
  a.gs2 = gs2.data_ptr<float>();
  a.ids = ids.data_ptr<int>();
  a.xs = reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr());
  a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  a.y = y.data_ptr<float>();
  a.done = done.data_ptr<int>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.xsw = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
  a.gcnt = gcnt.data_ptr<int>();
  a.ctr = a.done + (ids.numel() / 32 + lc + 1);  // past the item counters; moe_finalize re-zeroes the done buffer
  a.R = ids.numel();
  a.topk = ids.size(1);
  a.ls = ls;
  a.lc = lc;
  a.rp8 = rp8;
  TORCH_CHECK(a.R <= 8192, "route_build_wg handles at most 8192 routes");
  TORCH_CHECK(done.numel() >= a.R / 32 + lc + 3, "done buffer too small");
  auto st = c10::cuda::getCurrentCUDAStream();
  // two CTAs per SM (4-stage rings, twice the resident consumer warps) whenever two fit, else one with an 8-stage ring
  a.gmin = num_sms();
  const int smem2 = okc::wg_smem_bytes<64, 4>(a.R, a.lc);
  if (smem2 <= 227 * 1024 && resident(okc::moe_wg<64, 4, 2>, okc::wg_threads<2>(), smem2) >= 2) {
    // few routes (<= 64 tokens): width-24 tiles on mma.sync too (their B re-reads by every warp are few)
    if (a.R <= 32 * a.topk &&  // <= 32 tokens: no expert has more than 32 routes, items never split
        resident(okc::moe_wg<32, 4, 2, 24>, okc::wg_threads<2>(), okc::wg_smem_bytes<32, 4>(a.R, a.lc)) >= 2)
      return launch_wg<32, 4, 2, 24>(a, st);
    if (a.R <= 64 * a.topk && resident(okc::moe_wg<64, 4, 2, 24>, okc::wg_threads<2>(), smem2) >= 2)
      return launch_wg<64, 4, 2, 24>(a, st);
    return launch_wg<64, 4, 2>(a, st);
  }
  // the whole position table does not fit beside the 2-CTA ring (> ~4300 routes): each CTA keeps its scatter slice
  const int smem2s = okc::wg_smem_bytes<64, 4>(a.R, a.lc, a.gmin);
  if (smem2s <= 227 * 1024 && resident(okc::moe_wg<64, 4, 2, okc::WG_MSN, true>, okc::wg_threads<2>(), smem2s) >= 2)
    return launch_wg<64, 4, 2, okc::WG_MSN, true>(a, st);
  return launch_wg<64, 8, 1>(a, st);
}
// The gather-free <= 32-token moe_wg (moe_bws): same arguments as moe_wg (xs unused).
void moe_bws(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids,
             int64_t ls, int64_t lc, int64_t rp8, torch::Tensor x, torch::Tensor xs, torch::Tensor inter,
             torch::Tensor inter2, torch::Tensor y, torch::Tensor done, torch::Tensor gcnt, torch::Tensor pos) {
  okc::WgArgs a;
  a.inter2 = reinterpret_cast<__nv_bfloat16*>(inter2.data_ptr());
  a.pos_out = pos.data_ptr<int>();
  a.pflag = gcnt.data_ptr<int>() + 3;
  a.w13 = w13.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>();
  a.w2 = w2.data_ptr<uint8_t>();
  a.gs2 = gs2.data_ptr<float>();
  a.ids = ids.data_ptr<int>();
  a.xs = reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr());
  a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  a.y = y.data_ptr<float>();
  a.done = done.data_ptr<int>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.xsw = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
  a.gcnt = gcnt.data_ptr<int>();
  a.ctr = a.done + (ids.numel() / 32 + lc + 1);
  a.R = ids.numel();
  a.topk = ids.size(1);
  a.ls = ls;
  a.lc = lc;
  a.rp8 = rp8;
  a.gmin = num_sms();
  TORCH_CHECK(a.R <= 64 * okc::BW_WC && lc <= 32 && a.topk == 8 && (reinterpret_cast<uintptr_t>(a.ids) & 15) == 0, "moe_bws: at most 32 tokens of top-8 routes, 32 local experts, 16-byte aligned ids");
  TORCH_CHECK(done.numel() >= 2 * (a.R / 32) + 2 * lc + 4, "done buffer too small");
  const int smem = okc::bw_smem_bytes(a.R, a.lc);
  auto kern = a.R <= 32 * okc::BW_WC ? okc::moe_bws<1> : okc::moe_bws<2>;  // routes per routing thread
  const int r = resident(kern, 320, smem);
  launch_pdl(kern, dim3(r * num_sms()), dim3(320), smem, c10::cuda::getCurrentCUDAStream(), a);
}
"""
_CPP_SRC = r"""
#include <torch/extension.h>
void moe_gemm(int64_t gather, int64_t mt, int64_t stages, torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2,
              torch::Tensor gs2, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor x, torch::Tensor xg,
              torch::Tensor inter, torch::Tensor y, torch::Tensor gcnt, torch::Tensor done, torch::Tensor pos);
void moe_finalize(torch::Tensor y, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor pos, int64_t pos_mode,
                  torch::Tensor topk_w, torch::Tensor pw, double eps, torch::Tensor out, torch::Tensor gcnt,
                  torch::Tensor dz, int64_t res);
void moe_wg(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids,
            int64_t ls, int64_t lc, int64_t rp8, torch::Tensor x, torch::Tensor xs, torch::Tensor inter, torch::Tensor y,
            torch::Tensor done, torch::Tensor gcnt, torch::Tensor pos);
void moe_bws(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids,
             int64_t ls, int64_t lc, int64_t rp8, torch::Tensor x, torch::Tensor xs, torch::Tensor inter,
             torch::Tensor inter2, torch::Tensor y, torch::Tensor done, torch::Tensor gcnt, torch::Tensor pos);
"""
_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline("okc_moe_v7u", _CPP_SRC, cuda_sources=_CUDA_SRC,
                           functions=["moe_gemm", "moe_finalize", "moe_wg", "moe_bws"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
                           verbose=False)
    return _EXT


# Bit positions (sign, e1, e0, m) of the 8 codes of one k16 step in a lane's 32-bit word, in the order
# R0lo R0hi R1lo R1hi R2lo R2hi R3lo R3hi (R0..R3 = the mma A registers); the kernel recovers each register with a
# mask, a rotate or a multiply.
_PLACE = [(15, 8, 7, 6), (31, 24, 23, 22), (18, 11, 10, 9), (2, 27, 26, 25),
          (21, 14, 13, 12), (5, 30, 29, 28), (3, 1, 0, 4), (19, 17, 16, 20)]


def _pack(w, sf, perm, mt):
    """w uint8 [N, 2048] (two E2M1 codes per byte, low nibble first), sf e4m3 [N, 256], perm [N] (packed row ->
    original row). Returns uint8 [N / (16 mt), 64, mt * 576]: per unit and k64 chunk, codes [m][lane][16 B] then
    scales [lane][m][2]. Lane (g, t) of tile m: rows g and g + 8, columns 16t .. 16t + 15 of the chunk."""
    n = w.shape[0]
    u = n // (16 * mt)
    w = w[perm]
    codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, D).to(torch.int32)
    # row = (u, m, rh, g); column = (c, t, j, kh, e): physical column c*64 + 16t + 4j + 2kh + e
    c = codes.view(u, mt, 2, 8, 64, 4, 4, 2, 2)
    q = torch.zeros((u, mt, 8, 64, 4, 4), dtype=torch.int32, device=w.device)  # [u][m][g][c][t][j]
    for rh in range(2):
        for kh in range(2):
            for e in range(2):
                code = c[:, :, rh, :, :, :, :, kh, e]
                sb, b2, b1, b0 = _PLACE[2 * (rh + 2 * kh) + e]
                q |= ((code >> 3) & 1) << sb
                q |= ((code >> 2) & 1) << b2
                q |= ((code >> 1) & 1) << b1
                q |= (code & 1) << b0
    cw = q.permute(0, 3, 1, 2, 4, 5).contiguous().view(torch.uint8).view(u, 64, mt * 512)  # [u][c][m][g][t][j]
    s8 = sf.view(torch.uint8)[perm].view(u, mt, 2, 8, 64, 4)  # [u][m][rh][g][c][t]
    cs = s8.permute(0, 4, 3, 5, 1, 2).contiguous().view(u, 64, mt * 64)  # [u][c][g][t][m][rh]
    return torch.cat((cw, cs), dim=-1).contiguous()


def _pack_bank(weights, mt):
    w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
    dev = w13.device
    e_all, n13 = w13.shape[0], w13.shape[1]
    inter = n13 // 2
    # w13 rows: unit u, tile m, row r: r < 8 gate feature u*8mt + m*8 + r, else the matching up row
    uu = torch.arange(n13 // (16 * mt), device=dev)[:, None, None]
    mm = torch.arange(mt, device=dev)[None, :, None]
    rr = torch.arange(16, device=dev)[None, None, :]
    feat = uu * 8 * mt + mm * 8 + (rr % 8)
    perm1 = torch.where(rr < 8, feat, inter + feat).reshape(-1)
    perm2 = torch.arange(w2.shape[1], device=dev)
    p13 = torch.empty((e_all, n13 // (16 * mt), 64, mt * 576), dtype=torch.uint8, device=dev)
    p2 = torch.empty((e_all, w2.shape[1] // (16 * mt), 64, mt * 576), dtype=torch.uint8, device=dev)
    for e in range(e_all):
        p13[e] = _pack(w13[e], w13_sf[e], perm1, mt)
        p2[e] = _pack(w2[e], w2_sf[e], perm2, mt)
    return p13, p2


def prepare(weights):
    for sf in (weights["w13_sf"], weights["w2_sf"]):
        b = sf.view(torch.uint8)
        # the kernels decode E4M3 block scales with a normal, non-negative fast path
        assert bool(((b & 0x78) != 0).all()) and bool(((b & 0x80) == 0).all()) and bool((b != 0x7F).all()), \
            "subnormal, negative or NaN block scales"
    dev = weights["w13"].device
    state = {
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        "post_norm_w": weights["post_norm_w"].to(torch.bfloat16).contiguous(),
        # step counters, zero between steps (each step's last kernel re-zeroes the ones its chain used)
        "gcnt": torch.zeros((4,), dtype=torch.int32, device=dev),
        "done": torch.zeros((MAX_TOKENS_WG * 8 // 8 + 256 + 1,), dtype=torch.int32, device=dev),
        "none": torch.zeros((0,), dtype=torch.int32, device=dev),
        "sms": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    for mt in (2, 8):
        state[f"w13_{mt}"], state[f"w2_{mt}"] = _pack_bank(weights, mt)
    _ext()
    torch.cuda.synchronize()
    return state


# Above this many tokens moe_wg (per-expert items: each weight dequantized once per item for all its tokens, but a
# ~6-10 us routing / scatter head); fewer tokens use moe_gemm, whose 8-route items spread the few touched experts over
# every SM with a shorter head. Re-measured with the current kernels (same-process A/B, moe_wg vs moe_gemm, 6-10
# routings per point, memset / read flush): 11-12 tokens 1.00 / 1.00, 13 -2.8% / -1.7%, 14 -1.2% / 0, 15 -2% / -0.5%,
# 16 -3.9% / -2.2%, 18 -4.9% / -3.9%, 20 -4.4% / -3.4%, 23 -6.6% / -6.5% (moe_wg's <= 32-token instance); from 24 on
# moe_wg as before. The moe_wg launch runs 2 CTAs per SM (4-stage rings, twice the resident consumer warps: 5-9%
# faster at 176-320 tokens) whenever two fit, else 1 with an 8-stage ring.
WG_MIN_TOKENS = 12
BWS_MAX_TOKENS = 64
# moe_bws's lower bound: its head is short enough that it beats moe_gemm's gathered 128-row path from 9 tokens
# (same-process A/B both orders, 5 routings: bs9-12 read -1.1/-0.8/-0.8/-0.1%, memset -4.0/-3.7/-2.8/-2.1%), but
# loses to the direct-row 32-row units at <= 8 (bs8 +4%, bs5-6 +6..11%)
BWS_MIN_TOKENS = 8


def _gemm_config(tokens):
    """(gather, m16 tiles per unit, stages) of moe_gemm. Up to 8 tokens: 32-row units, the routed x rows copied directly
    into every stage (no gather pass, no grid barrier), 4-stage rings of 2 k64 chunks per consumer warp per stage (KPS
    = 2: half the bulk copies per weight byte): measured (same-process, 5 routings) 1-6% faster than the gathered
    8-row blocks at 3-8 tokens, 2-4.5% at 1-2. The step touches ~8 experts or fewer there: 128-row units would give
    each CTA only ~2 and leave a tail of whole units. More tokens: gathered 8-row blocks (one copy per 8 rows per stage)
    and 128-row units (more independent mma chains per warp, fewer epilogues) with 2 stages (3 CTAs per SM): 2-6%
    faster at 10-12 tokens, 5-11% at 16-32 (direct rows lose from 12 tokens)."""
    if tokens <= 8:
        # one token (2 CTAs/SM, ~3 experts): a 3-stage ring (smaller in-flight footprint; measured 1.7% faster over
        # 7 routings, 2 stages 2.3% slower than 3; 2 tokens keep 4)
        return (0, 2, 3) if tokens <= 1 else (0, 2, 4)
    return 1, 8, 2


def _run(x, ids, tw, ls, lc, state):
    ext = _ext()
    tokens, topk = ids.shape
    r = tokens * topk
    p = r + 7 * lc + 8  # positions (each expert's segment padded to a multiple of 8)
    rp8 = (p + 7) // 8
    dev = x.device
    inter = torch.empty((rp8 * 8 * D,), dtype=torch.bfloat16, device=dev)
    y = torch.empty((p * D,), dtype=torch.float32, device=dev)
    out = torch.empty((tokens, D), dtype=torch.bfloat16, device=dev)
    done = state["done"][:r // 8 + lc + 1]
    pos = torch.empty((r,), dtype=torch.int32, device=dev)  # route -> position, for the finalize
    if BWS_MIN_TOKENS < tokens <= BWS_MAX_TOKENS and lc <= 32 and topk == 8 and ids.data_ptr() % 16 == 0:
        # gather-free moe_wg (moe_bws): row-major inter
        done = state["done"][:max(r // 8 + lc + 1, 2 * (r // 32) + 2 * lc + 4)]  # + the wide items' row counters
        xs, inter2 = torch.empty_like(inter), torch.empty_like(inter)
        ext.moe_bws(state["w13_8"], state["w13_gs"], state["w2_8"], state["w2_gs"],
                    ids, ls, lc, rp8, x, xs, inter, inter2, y, done, state["gcnt"], pos)
        ext.moe_finalize(y, ids, ls, lc, pos, 3, tw, state["post_norm_w"], POST_NORM_EPS, out, state["gcnt"], done,
                         2 if tokens > state["sms"] else 6 if tokens * 8 <= 4 * state["sms"] else 4)
        return out
    if tokens > WG_MIN_TOKENS:
        xs = torch.empty_like(inter)
        # moe_wg routes, scatters x into xs (grid counter gcnt) and runs both GEMMs; the finalize computes the
        # positions from the ids and re-zeroes gcnt and the per-item counters
        ext.moe_wg(state["w13_8"], state["w13_gs"], state["w2_8"], state["w2_gs"],
                   ids, ls, lc, rp8, x, xs, inter, y, done, state["gcnt"], pos)
        # more tokens than SMs: the compact 2-CTA/SM finalize runs them in one wave; else clusters of SPL CTAs per token
        # (SPL 8 while tokens * 8 <= 4 * SMs, else 2; res 6 / 4), the route sums of squares summed through DSMEM, so
        # each token's y rows are read by SPL SMs (measured d32 -1.5..-2%)
        ext.moe_finalize(y, ids, ls, lc, pos, 3, tw, state["post_norm_w"], POST_NORM_EPS, out, state["gcnt"], done,
                         2 if tokens > state["sms"] else 6 if tokens * 8 <= 4 * state["sms"] else 4)
        return out
    gather, mt, stages = _gemm_config(tokens)
    xg = torch.empty_like(inter) if gather else state["none"]
    ext.moe_gemm(gather, mt, stages, state[f"w13_{mt}"], state["w13_gs"], state[f"w2_{mt}"], state["w2_gs"], ids, ls, lc,
                 x, xg, inter, y, state["gcnt"], done, pos)
    # positions written by the previous kernel (moe_gemm): computed from the ids before the wait instead
    ext.moe_finalize(y, ids, ls, lc, pos, 0, tw, state["post_norm_w"], POST_NORM_EPS, out, state["gcnt"], done,
                     7 if gather else 2)
    return out


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].to(torch.bfloat16).contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    ls, lc = cfg["local_start"], cfg["local_count"]
    tokens = x.shape[0]
    cap = MAX_TOKENS_WG if lc <= 32 else MAX_TOKENS
    if tokens <= cap:
        return _run(x, ids, tw, ls, lc, state)
    return torch.cat([_run(x[i:i + cap], ids[i:i + cap], tw[i:i + cap], ls, lc, state)
                      for i in range(0, tokens, cap)])
