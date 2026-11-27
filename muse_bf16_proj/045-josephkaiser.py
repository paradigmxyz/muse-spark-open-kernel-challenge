# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open on one H200: out = x @ W[:n].T (router: FP32 weight as BF16 hi + lo).

m <= 32, qkv_gate / pooler / unpooler / o (cw): each BF16 weight is re-encoded once, losslessly, as a 12-bit stream
(low byte verbatim + sign + 3-bit offset of exponent >> 1 above a per-row base; the rare values below the window are
restored inside the decoder by per-warp records), so the MMA registers hold the original BF16 bits. Each CTA streams
its share with 1-D bulk copies, two consumer warpgroups decode 9 integer ops per 8 weights into wgmma A registers
(activations are the B operand, 128B-swizzled TMA boxes), and a cluster of CS CTAs splits K: each CTA pushes its
partials with st.async into the shared memory of the CTA that owns those tokens, whose mbarrier counts the bytes.
Pooler and unpooler streams are interleaved across CTAs. research/bf16_proj/agent_compress.md has the derivation,
the proofs and every measurement.

Router m <= 32 and the unpooler's 1024-row slice at m <= 8 (rs): one-shot swap-AB mma.sync stream over the BF16 weight
(router: hi and lo) in fragment order, K split over CS CTAs. The unpooler's partials are reduce-scattered inside a
cluster; the router's are added into its FP32 output with red.global.add after rt's epoch-ticket zeroing (one extra
warp per CTA takes the ticket, zeroes, publishes and waits; research/bf16_proj/rs2/build.py). Pooler 224-256, and
112-128 when the 12-bit encoding is refused (too many escapes): QuACK cluster tiles.

Router 33 <= m <= 256 (rt): one node. 4 row tiles x 28 K slices = 112 CTAs in 14 clusters of 8 = 2 row tiles x
4 K ranks: the two row tiles that read the same token boxes run together, so their duplicate reads cost almost
nothing. SS wgmma x.hi + x.lo into one FP32 accumulator per token half, a st.async reduce-scatter among the 4 K
ranks of a row tile, then the 7 K groups of a row tile add into the output with red.global.add.v4.f32. Per
output slice, a 64-bit ticket (the kernel's first memory request) names the first contributor, which zeroes the
slice and publishes an epoch flag before anyone adds. Token tiles up to 128 rows request both token halves of a
k block together (research/bf16_proj/agent_router2.md, agent_router4.md). A GPU that cannot hold 14 clusters
of 8 at once uses clusters of one row tile's 4 K ranks (28 of them); one that cannot hold those either falls
back to two cuBLAS GEMMs (hi, lo) into FP32 (checked in prepare).

qkv_gate 33 <= m <= 128 (sp): SS wgmma, 64 weight rows x all tokens per CTA, K split over a cluster of 3
whose FP32 partials are reduce-scattered with st.async into the owners' shared memory
(research/bf16_proj/agent_wide2.md).

router 193 <= m <= 256 (rk): alygg77/okc-muse-spark-kernels' rk_kernel (kernels/muse_bf16_proj.py, Apache-2.0). 64 W rows x
64 tokens per CTA, K split over S CTAs, hi and lo tiles SS wgmma into FP32, each CTA clears its slice of the output and adds
its partial with 16 B red.add.v4.f32, so the sum depends on arrival order (about 1e-7 relative). Changed: host wrapper
rewritten without torch, used only above m = 192, where it gained on the judge.

qkv_gate m = 128 exactly (rq): chenwainuo/okc's RS128, the variant keell0renz/okc pins for this shape, with the template
reduced to that one instantiation. Swap-AB register-A wgmma: 128 W rows x all tokens per CTA, 18 row blocks x K split 7
= 126 CTAs, two math warpgroups decode a lossless 12-bit pack into the A registers, x is the shared-memory B operand,
each CTA's BF16 partials go into the output with cp.reduce.async.bulk.tensor (one TMA reduce-add), and the kernel zeroes
its own slice of the output first. The pack has one base for the whole layer (_rq_encode), so cw's stream can't feed
it. prepare() falls back to sp when a (CTA, warp, lane) holds over 4 escapes, the pack isn't exact, the GPU can't hold
the grid, the build or a launch fails, or the checks in _rq_check fail.

pooler m = 1, 8, 16 (gv): chenwainuo/okc's gv_predxor at the configs its H200 run picked. One CTA per 32 rows, 128 CTAs; K split
over warps (16 warp pairs x 8 chunks at m 1 and 8, 8 x 16 at m 16), each warp's 16-row tile of a 12-bit pack straight into
registers with ld.global.nc, x from global too, no bulk copies and no TMA; mma.sync, partials added in shared memory.
The pack has one window for the whole layer and tiles in its own order (_gv_encode), so cw's stream can't feed it, and cw's
stream stays for pooler m 2-7, 9-15, 17-128. prepare() falls back to cw when a warp holds over 32 escapes, the pack isn't
exact, the build or a launch fails, or the checks in _gv_check fail.

qkv_gate 1 <= m <= 8 (sk8): one wave of 132 CTAs, stream-K over cw's 12-bit units (16 rows x k64, one warp's slice
of a cw chunk), stored stage-interleaved; CTA c streams the contiguous units [c U / G, (c + 1) U / G), equal bytes.
Every CTA holds at least one row-block's units, so a row-block meets at most two CTAs: the successor computes the
row-block's tail first and publishes its FP32 partial with relaxed stores into a slot; the owner adds it last,
polling with relaxed loads until no element is the sentinel 0xFFFFFFFF, and writes the sentinel back (no fence,
release or acquire at gpu scope). 16 consumer warps take units round-robin on cw's mma.sync path; activations are
CTA-resident, one {64, M, 16} box per 16 k64 blocks (research/bf16_proj/agent_sk8.md).

pooler / unpooler 33 <= m <= 128 (w12): cw's 12-bit stream again, now at 128 tokens. Each CTA streams one
contiguous bulk copy of coded weights plus one token box per k64 block; consumer warpgroups decode into the A
registers of RS wgmma m64n128k16 (tokens are the B operand). unpooler: 128 rows (two warpgroups, one 64-row
half each) x half of K; pooler: 64 rows x half of K, the two warpgroups on alternate k64 blocks, added in shared
memory. K pairs are clusters of 2: n8 token tile j belongs to rank j % 2, the other rank pushes its FP32
fragment with st.async (research/bf16_proj/agent_w12.md). Escapes: each lane holds its own records of its K part
(at most 6) and builds its hi-byte corrections in a warp-uniform loop, at the start of a k block (unpooler) or
right after the previous block's wgmmas were issued (pooler); the cross-warp record broadcast cost the mainloop
1.6 us at unpooler m128. Unpooler epilogue: rank-selected registers, stmatrix staging. Weights with more escapes
per lane use the per-warp records (research/bf16_proj/agent_w12b.md). Pooler code words: each warpgroup loads
its next k block's words before issuing this block's wgmmas (one block ahead), not after this block's own
release, where the LDS queued behind the other warpgroup's wgmma B reads and the decode waited ~120 cycles a
block (agent_w12b.md §11).

Unpooler 224-256 and o 112-128: QuACK too, with their own tile configs (_Q128X128, _Q64_SWAP).

Everything else: cuBLAS. Every fast path is keyed by an m range.

Based on Adrian's muse_bf16_proj solution in muse-spark-open-kernels (Apache-2.0). Changed here: the unpooler and o rows
of _QUACK_PLAN and their two configs.
Router and unpooler m = 1 CUDA core kernels: idea from alygg77/okc-muse-spark-kernels and from chenwainuo/okc (Apache-2.0),
written here. cuBLASLt pins at m = 256: values published by alygg77/okc-muse-spark-kernels and
NathenFernandes/muse-bf16-proj, wrapper written here against cublasLt.h. See the rq section for its own credit.

The rq kernel is from chenwainuo/okc (muse_bf16_proj/submission.py, Apache-2.0), as bundled by keell0renz/okc. Changed
here: its template and flags reduced to the instantiation rq<128, 5, 1, 0, 0, 0, 42999939, 1> without changing what it
does, a new encoder and decode check on our fragment helpers, a dispatch for qkv_gate m = 128 only.

The gv kernel is from chenwainuo/okc (muse_bf16_proj/submission.py, Apache-2.0), as bundled by keell0renz/okc. Changed here: its
template reduced to gv_predxor<1, 1, 1, 2, 16, 8, 1, 1, 0, 3> and <1, 2, 2, 2, 8, 16, 1, 1, 0, 1> with the same compiled
instructions, its own launch and build, the encoder rewritten around its _pack, _c12 and _gvesc, the decode check and fallback
new, a dispatch for pooler m = 1, 8, 16 only.
"""

from __future__ import annotations

import ctypes
import hashlib
import time
from typing import TypedDict

import torch
import torch.nn.functional as F
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm_tuned
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor  # bfloat16 [8192, 1024]
    pooler: torch.Tensor  # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor  # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int  # unpooler: 1024 for m <= 8 (this GPU's slice), else 8192
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


_EXT = None  # the compiled kernels (prepare builds it once)

_Q64 = GemmConfig(
    tile_m=64,
    tile_n=64,
    pingpong=False,
    cluster_m=2,
    cluster_n=1,
    swap_ab=False,
    device_capacity=9,
    is_dynamic_persistent=False,
)
_Q128 = GemmConfig(
    tile_m=128,
    tile_n=64,
    pingpong=True,
    cluster_m=2,
    cluster_n=1,
    swap_ab=False,
    device_capacity=9,
    is_dynamic_persistent=False,
)

# Same-process H200 A/B against cuBLAS (bf16_ab.py): unpooler m 256 +1.2% and +2.7% in two runs, m 224 +12%, m 240 +30%;
# o m 112 +5%, m 120 +20%, m 128 no gain (+3.3%, then -2.3%).
_Q128X128 = GemmConfig(
    tile_m=128,
    tile_n=128,
    pingpong=False,
    cluster_m=2,
    cluster_n=1,
    swap_ab=False,
    device_capacity=9,
    is_dynamic_persistent=False,
)
_Q64_SWAP = GemmConfig(
    tile_m=128,
    tile_n=64,
    pingpong=False,
    cluster_m=1,
    cluster_n=2,
    swap_ab=True,
    device_capacity=9,
    is_dynamic_persistent=False,
)

_QUACK_PLAN = {
    "pooler": [(112, 128, _Q64), (224, 256, _Q128)],
    "unpooler": [(224, 256, _Q128X128)],
    "o": [(112, 128, _Q64_SWAP)],
}
_SP_RANGE = {"qkv_gate": (33, 128)}  # m range of the SS kernel
_RQ_M, _RQ_KS, _RQ_CAP = 128, 7, 4  # rq: the one m, K split, escapes per (CTA, warp, lane) (the kernel's cursor)
_RQ_TOL = 8e-3  # rq's check limit at KS 7, the source's: partials are rounded to BF16 before they're added
_RQ_EXT = None  # rq's own extension (prepare builds it if the pack fits)
_GV_M, _GV_CAP = (1, 8, 16), 32  # gv: the pooler's m, escapes per warp (the kernel's list)
_GV_TOL = 4e-3  # gv's check limit, the source's
_GV_OS = (0, 8, 16, 24, 4, 12, 20, 28)  # code-word bit of each value's 3-bit offset
_GV_SS = (7, 15, 23, 31, 11, 19, 27, 3)  # and of its sign
_GV_FLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
_GV_EXT = None  # gv's own extension (prepare builds it if the pack fits)
_ROUTER_RT = (33, 256)  # m range of the one-node router (rt)
_RT_NT = (64, 128, 192, 256)  # its token tiles: 64-row buckets of m
_SK8_PLAN = {"qkv_gate": [(1, 8, (16, 16, 3))]}  # m range -> (NW, UPS, ST)
# w12: layer -> (m lo, m hi, 64-row chunks per stage, K parts per tile, config index in _W12_CU (per-lane escape
# records), config index with cw's per-warp records)
_W12_PLAN = {"unpooler": (33, 128, 2, 2, 0, 2), "pooler": (33, 128, 1, 2, 1, 3)}


_RS_PLAN = {
    "router": [
        (1, 1, (1, 2, 1024, 16, 8, 1, 1), 0),
        (2, 8, (1, 2, 1024, 8, 8, 1, 1), 0),
        (9, 16, (2, 2, 1024, 8, 8, 1, 1), 0),
        (17, 24, (3, 2, 1024, 16, 8, 1, 1), 122880),
        (25, 32, (4, 2, 1024, 16, 8, 1, 1), 122880),
    ],
    "unpooler": [(1, 8, (1, 1, 2048, 16, 2, 0, 0), 0)],
}

_CW_PLAN = {
    "o": [
        (1, 8, (8, 1, 16, 1, 4, 4, 0, 0, 1)),
        (9, 16, (16, 1, 16, 1, 4, 4, 0, 0, 1)),
        (17, 32, (32, 2, 8, 1, 2, 4, 1, 0, 0)),
    ],
    "pooler": [
        (1, 8, (8, 2, 8, 2, 4, 4, 0, 1, 1)),
        (9, 16, (16, 2, 8, 2, 2, 4, 1, 1, 0)),
        (17, 32, (32, 2, 8, 2, 2, 4, 1, 1, 0)),
    ],
    "qkv_gate": [
        (1, 8, (8, 2, 8, 3, 2, 4, 1, 0, 0)),
        (9, 16, (16, 2, 8, 3, 2, 4, 1, 0, 0)),
        (17, 32, (32, 2, 8, 3, 2, 4, 1, 0, 0)),
    ],
    "unpooler": [
        (9, 16, (16, 2, 8, 1, 2, 4, 1, 1, 0)),
        (17, 32, (32, 2, 8, 1, 2, 4, 1, 1, 0)),
    ],
}

_RS_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace rs_v35_f4c6fe17 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async4(uint32_t addr, float4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ unsigned long long atom_add_u64(unsigned long long* p, unsigned long long v) {
  unsigned long long r;
  asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(r) : "l"(p), "l"(v) : "memory");
  return r;
}
__device__ __forceinline__ unsigned long long ld_acquire_u64(const unsigned long long* p) {
  unsigned long long r;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void st_relaxed_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

// K is split over CS CTAs per 16-row group. RED 0: a cluster of CS reduce-scatters the partials with 16-B st.async pushes
// counted on the owner's mbarrier, and the owners store (any output type). RED 1 (FP32 output): each CTA adds its partial into the output with
// red.global.add, after the group's slice was zeroed by the first contributor of this launch (epoch tickets).
template <int NT, int NMAT, int KC, int NW, int CS, int F32, int RED>
__global__ void __launch_bounds__(NW * 32 + (RED == 1 ? 32 : 0), 1)
rs_gemm(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ wp, void* __restrict__ out, int M, int N, int K,
        unsigned long long* __restrict__ tick) {
  constexpr int KW = KC / NW, KB = KW / 32;
  static_assert(KW % 32 == 0 && KB >= 1, "k per warp must be a multiple of 32");
  constexpr int E = 16 * NT * 8;
  constexpr int SL = E / CS;
  static_assert(RED != 0 || E % CS == 0, "reduction slice");
  static_assert(RED != 1 || (F32 && CS == 8), "RED 1 adds FP32 into the output; CS 8 keeps every instance's epochs aligned");
  constexpr int BLK = NMAT * 1024;
  constexpr int NTH = NW * 32;
  constexpr int NTB = NTH + (RED == 1 ? 32 : 0);   // RED 1: one ticket warp after the NW compute warps

  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // RED 0: the barrier counting the peers' pushed bytes, initialized before this CTA's entry arrive
  const uint32_t rx = smem_u32(smem) + (uint32_t)(NW * E + E) * 4u;
  if constexpr (RED == 0 && CS > 1) {
    if (tid == 0) {
      mbar_init(rx, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int grp = blockIdx.x / CS, kr = (int)(blockIdx.x % CS);
  if constexpr (RED == 1) {
    if (warp == NW) {   // the first of this launch's CS contributors zeroes the group's output slice, then publishes
      unsigned long long tk = 0;   // its epoch; every contributor waits for the epoch before adding (rt's tickets)
      if (lane == 0) tk = atom_add_u64(tick + grp, 1ull);
      tk = __shfl_sync(0xFFFFFFFFu, tk, 0);
      if (tk % CS == 0) {
        float* const o = reinterpret_cast<float*>(out) + grp * 16;
        for (int e = lane; e < M * 4; e += 32)
          *reinterpret_cast<float4*>(o + (size_t)(e >> 2) * N + 4 * (e & 3)) = make_float4(0.f, 0.f, 0.f, 0.f);
        __syncwarp();
        if (lane == 0) {
          __threadfence();   // this warp has no loads in flight: the fence waits for the zeroing stores only
          st_relaxed_u64(tick + 16 + grp, tk / CS + 1);
        }
      }
      if (lane == 0)
        while ((long long)(ld_acquire_u64(tick + 16 + grp) - (tk / CS + 1)) < 0) {
        }
    }
  }
  const int kbase = kr * KC + warp * KW;
  const uint8_t* wsrc = wp + ((size_t)grp * (size_t)(K / 32) + (size_t)(kbase / 32)) * BLK;
  float* red = reinterpret_cast<float*>(smem);   // [NW][E], element e = token * 16 + row
  if (RED != 1 || warp < NW) {
  uint4 wv[KB][NMAT][2];
#pragma unroll
  for (int kb = 0; kb < KB; ++kb)
#pragma unroll
    for (int mt = 0; mt < NMAT; ++mt)
#pragma unroll
      for (int j = 0; j < 2; ++j) wv[kb][mt][j] = ldg16(wsrc + (size_t)(((kb * NMAT + mt) * 2 + j) * 512) + lane * 16);
  const int g8 = lane >> 2, t4 = lane & 3;
  uint4 xv[KB][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int tok = nt * 8 + g8;
    const __nv_bfloat16* xp = x + (size_t)tok * K + kbase + 8 * t4;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) xv[kb][nt] = tok < M ? ldg16(xp + kb * 32) : make_uint4(0u, 0u, 0u, 0u);
  }
  float acc[NMAT][NT][4];   // one accumulator per matrix (router: x.hi and x.lo apart, added once at the end)
#pragma unroll
  for (int mt = 0; mt < NMAT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;
#pragma unroll
  for (int kb = 0; kb < KB; ++kb)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int mt = 0; mt < NMAT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          mma_bf16(acc[mt][nt], wv[kb][mt][j], j ? xv[kb][nt].z : xv[kb][nt].x, j ? xv[kb][nt].w : xv[kb][nt].y);

#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    float s[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      s[q] = acc[0][nt][q];
#pragma unroll
      for (int mt = 1; mt < NMAT; ++mt) s[q] += acc[mt][nt][q];
    }
    const int tk = nt * 8 + 2 * t4;
    float* mine = red + warp * E;
    mine[tk * 16 + g8] = s[0];
    mine[(tk + 1) * 16 + g8] = s[1];
    mine[tk * 16 + g8 + 8] = s[2];
    mine[(tk + 1) * 16 + g8 + 8] = s[3];
  }
  }
  __syncthreads();   // RED 1: also the ticket warp's hand-over (the slice is zeroed and visible)
  const int col0 = grp * 16;
  auto store = [&](int e, float s) {
    const int tok = e >> 4;
    if (tok >= M) return;
    const size_t o = (size_t)tok * N + col0 + (e & 15);
    if constexpr (F32) reinterpret_cast<float*>(out)[o] = s;
    else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(s);
  };
  auto cta_sum = [&](int e) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += red[w * E + e];
    return s;
  };
  if constexpr (CS == 1) {
    for (int e = tid; e < E; e += NTH) store(e, cta_sum(e));
  } else if constexpr (RED == 0) {
    static_assert(SL % 4 == 0, "16-B pushes");
    float* pbuf = red + NW * E;   // [CS][SL]: rank c's partial of my slice at c * SL
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer has started: its rx is live
    const uint32_t pb = smem_u32(pbuf);
    for (int q = tid; q < E / 4; q += NTH) {
      const int e = 4 * q, owner = e / SL, slot = kr * SL + (e - owner * SL);
      const float4 v = make_float4(cta_sum(e), cta_sum(e + 1), cta_sum(e + 2), cta_sum(e + 3));
      if (owner == kr) *reinterpret_cast<float4*>(pbuf + slot) = v;
      else st_async4(mapa(pb + 4u * (uint32_t)slot, (uint32_t)owner), v, mapa(rx, (uint32_t)owner));
    }
    if (tid == 0) mbar_expect(rx, (uint32_t)((CS - 1) * SL * 4));
    mbar_wait_cluster(rx, 0);   // the CS - 1 peers' bytes are in my pbuf
    __syncthreads();            // and my own partial, stored by every thread
    for (int el = tid; el < SL; el += NTH) {
      float s = 0.f;
#pragma unroll
      for (int c = 0; c < CS; ++c) s += pbuf[c * SL + el];
      store(kr * SL + el, s);
    }
  } else {
    static_assert(RED == 1, "combine");
    float* const o = reinterpret_cast<float*>(out);
    for (int q = tid; q < E / 4; q += NTB) {   // 4 consecutive rows of one token per 16-B add
      const int e = 4 * q, tok = e >> 4;
      if (tok < M) red4(o + (size_t)tok * N + col0 + (e & 15), make_float4(cta_sum(e), cta_sum(e + 1), cta_sum(e + 2),
                                                                         cta_sum(e + 3)));
    }
  }
}

template <int NT, int NMAT, int KC, int NW, int CS, int F32, int RED>
int launch(const void* x, const void* wp, void* out, int M, int N, int K, int smem_min, unsigned long long* tick,
           cudaStream_t st) {
  constexpr int E = 16 * NT * 8;
  constexpr int SMEM = NW * E * 4 + (RED == 0 && CS > 1 ? E * 4 + 8 : 0);   // + the push buffer and its barrier
  const int smem = SMEM > smem_min ? SMEM : smem_min;
  auto kern = rs_gemm<NT, NMAT, KC, NW, CS, F32, RED>;
  static int configured = 0;
  if (smem > configured) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 10;
    configured = smem;
  }
  if (M < 1 || M > NT * 8 || N % 16 || K != KC * CS) return 11;
  constexpr int NTB = NW * 32 + (RED == 1 ? 32 : 0);
  if constexpr (RED == 1) {   // one wave: a CTA that waits for its slice's zeroing never waits on an unplaced CTA
    static int fits = -1;
    if (fits < 0) {
      int per_sm = 0, sms = 0, dev = 0;
      fits = cudaGetDevice(&dev) == cudaSuccess &&
             cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
             cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NTB, smem) == cudaSuccess &&
             per_sm * sms >= (N / 16) * CS;
    }
    if (!fits || tick == nullptr || (reinterpret_cast<uintptr_t>(out) % 16)) return 16;
  }
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wp)) % 16) return 14;
  (void)cudaGetLastError();
  const dim3 grid((N / 16) * CS), block(NTB);
  const __nv_bfloat16* xb = static_cast<const __nv_bfloat16*>(x);
  const uint8_t* wb = static_cast<const uint8_t*>(wp);
  if constexpr (CS == 1 || RED != 0) {
    kern<<<grid, block, smem, st>>>(xb, wb, out, M, N, K, tick);
  } else {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, kern, xb, wb, out, M, N, K, tick) != cudaSuccess) return 12;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}
}  // namespace rs_v35_f4c6fe17

extern "C" int rs_run_v35_f4c6fe17(int nt, int nmat, int kc, int nw, int cs, int f32, int red, const void* x, const void* wp,
                      void* out, int M, int N, int K, int smem_min, void* tick, void* stream) {
  cudaStream_t st = static_cast<cudaStream_t>(stream);
#define RS(NT_, NMAT_, KC_, NW_, CS_, F32_, RED_)                                                         \
  if (nt == NT_ && nmat == NMAT_ && kc == KC_ && nw == NW_ && cs == CS_ && f32 == F32_ && red == RED_)    \
    return rs_v35_f4c6fe17::launch<NT_, NMAT_, KC_, NW_, CS_, F32_, RED_>(x, wp, out, M, N, K, smem_min,            \
                                                          static_cast<unsigned long long*>(tick), st);
  RS(1, 1, 2048, 16, 2, 0, 0)
  RS(1, 2, 1024, 8, 8, 1, 1)
  RS(1, 2, 1024, 16, 8, 1, 1)
  RS(2, 2, 1024, 8, 8, 1, 1)
  RS(3, 2, 1024, 16, 8, 1, 1)
  RS(4, 2, 1024, 16, 8, 1, 1)
#undef RS
  return 99;
}
#include <type_traits>
namespace rgk {
// Small-m GEMM on CUDA cores: R rows per CTA, M tokens, thread i owns k = 8 i + 2048 j (j < NJ), and every load is issued
// before the first FMA. Router: FP32 weights read directly. Idea from alygg77/okc-muse-spark-kernels and from chenwainuo/okc
// (Apache-2.0).
template <class WT, class OT, int R, int M, int NJ>
__global__ void __launch_bounds__(256) rg_kernel(const WT* __restrict__ W, const __nv_bfloat16* __restrict__ x, OT* __restrict__ out, int N) {
  constexpr int K = NJ * 2048;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.x * R;
  constexpr bool FP = std::is_same_v<WT, float>;
  float4 wf[R][NJ][2];
  uint4 wb[R][NJ];
  uint4 xv[M][NJ];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const WT* p = W + (size_t)(r0 + r) * K + j * 2048 + tid * 8;
      if constexpr (FP) {
        wf[r][j][0] = __ldg(reinterpret_cast<const float4*>(p));
        wf[r][j][1] = __ldg(reinterpret_cast<const float4*>(p) + 1);
      } else {
        wb[r][j] = __ldg(reinterpret_cast<const uint4*>(p));
      }
    }
#pragma unroll
  for (int t = 0; t < M; ++t)
#pragma unroll
    for (int j = 0; j < NJ; ++j) xv[t][j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < M; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    float w8[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if constexpr (FP) {
        w8[r][0] = wf[r][j][0].x; w8[r][1] = wf[r][j][0].y; w8[r][2] = wf[r][j][0].z; w8[r][3] = wf[r][j][0].w;
        w8[r][4] = wf[r][j][1].x; w8[r][5] = wf[r][j][1].y; w8[r][6] = wf[r][j][1].z; w8[r][7] = wf[r][j][1].w;
      } else {
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&wb[r][j]);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); w8[r][2 * e] = f.x; w8[r][2 * e + 1] = f.y; }
      }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[t][j]);
      float xf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float v = acc[r][t];
#pragma unroll
        for (int e = 0; e < 8; ++e) v = fmaf(w8[r][e], xf[e], v);
        acc[r][t] = v;
      }
    }
  }
  __shared__ float red[R][M][8];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < M; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][t][warp] = v;
    }
  __syncthreads();
  if (tid < R * M) {
    const int r = tid / M, t = tid % M;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += red[r][t][i];
    if constexpr (std::is_same_v<OT, float>) out[(size_t)t * N + r0 + r] = s;
    else out[(size_t)t * N + r0 + r] = __float2bfloat16_rn(s);
  }
}
}  // namespace rgk
extern "C" int rg_run(int f32, int r, int m, const void* W, const void* x, void* out, int N, void* stream) {
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (N % r) return 11;
  (void)cudaGetLastError();
#define RGF(R_, M_) if (f32 && r == R_ && m == M_) { rgk::rg_kernel<float, float, R_, M_, 4><<<N / R_, 256, 0, st>>>(static_cast<const float*>(W), static_cast<const __nv_bfloat16*>(x), static_cast<float*>(out), N); return cudaGetLastError() == cudaSuccess ? 0 : 13; }
#define RGB(R_, M_) if (!f32 && r == R_ && m == M_) { rgk::rg_kernel<__nv_bfloat16, __nv_bfloat16, R_, M_, 2><<<N / R_, 256, 0, st>>>(static_cast<const __nv_bfloat16*>(W), static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), N); return cudaGetLastError() == cudaSuccess ? 0 : 13; }
  RGF(1, 1) RGF(1, 8) RGF(1, 16) RGF(1, 32) RGF(2, 1) RGF(2, 8)
  RGB(4, 1) RGB(8, 1) RGB(4, 8) RGB(8, 8)
#undef RGF
#undef RGB
  return 99;
}
"""

_RS_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int rs_run_v35_f4c6fe17(int, int, int, int, int, int, int, const void*, const void*, void*, int, int, int, int, void*,
                      void*);
extern "C" int rg_run(int f32, int r, int m, const void* W, const void* x, void* out, int N, void* stream);
void rg_launch(int64_t f32, int64_t r, torch::Tensor W, torch::Tensor x, torch::Tensor out) {
  const int rc = rg_run((int)f32, (int)r, (int)x.size(0), W.data_ptr(), x.data_ptr(), out.data_ptr(), (int)out.size(1), (void*)at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "rg_run rc ", rc);
}

void rs_launch(int64_t nt, int64_t nmat, int64_t kc, int64_t nw, int64_t cs, int64_t f32, int64_t red, torch::Tensor x,
               torch::Tensor wp, torch::Tensor out, int64_t smem_min, torch::Tensor tick) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && wp.is_contiguous() && out.is_contiguous(), "rs layout");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "rs x dtype");
  TORCH_CHECK(out.scalar_type() == (f32 ? torch::kFloat32 : torch::kBFloat16), "rs out dtype");
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(out.size(0) == M && wp.numel() * wp.element_size() >= (int64_t)N * K * 2 * nmat, "rs shapes");
  if (red == 1) TORCH_CHECK(tick.scalar_type() == torch::kInt64 && tick.numel() >= 32 && N <= 256, "rs tickets");
  const int rc = rs_run_v35_f4c6fe17((int)nt, (int)nmat, (int)kc, (int)nw, (int)cs, (int)f32, (int)red, x.data_ptr(), wp.data_ptr(),
                        out.data_ptr(), M, N, K, (int)smem_min, tick.data_ptr(),
                        at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "rs_run rc ", rc);
}
"""

_CW_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace cw_v35c_3c1fce7d {

constexpr int kChunk = 6144;   // 12-bit bytes per (64-row tile, k64 block)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_release(uint32_t bar) {   // a weight stage: this thread's LDS reads of it
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // ordered before the bulk copy that refills it
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&v)[4], uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
__device__ __forceinline__ uint32_t rotr4(uint32_t x) { return __funnelshift_r(x, x, 4); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory");
}
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0, laneid = 0;
  asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %2;\n @px mov.s32 %1, 1;\n mov.s32 %0, rx;\n}\n"
               : "+r"(laneid), "+r"(pred) : "r"(0xFFFFFFFFu));
  return pred != 0;
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void add4(float4& s, const float* p) {
  const float4 v = *reinterpret_cast<const float4*>(p);
  s.x += v.x;
  s.y += v.y;
  s.z += v.z;
  s.w += v.w;
}
__device__ __forceinline__ void st_async4(uint32_t addr, float4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(bar), "r"(parity) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int MT> struct Mma;
__device__ __forceinline__ void wg_rs8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
template <> struct Mma<8> { static __device__ __forceinline__ void run(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { wg_rs8(d, a0, a1, a2, a3, db); } };

__device__ __forceinline__ void wg_rs16(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
template <> struct Mma<16> { static __device__ __forceinline__ void run(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { wg_rs16(d, a0, a1, a2, a3, db); } };

__device__ __forceinline__ void wg_rs32(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
template <> struct Mma<32> { static __device__ __forceinline__ void run(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { wg_rs32(d, a0, a1, a2, a3, db); } };


template <int MT, int KPS, int ST, int CS, int G, int NA, int LR, int ILV, int MS>
__global__ void __launch_bounds__(128 * G + 32, 1)
cw_gemm(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wq, const uint8_t* __restrict__ rbase,
        const uint32_t* __restrict__ recs, __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int NACC = MT / 2;
  constexpr int X_SLAB = MT * 128;
  constexpr int X_ST = KPS * X_SLAB;
  constexpr int W_ST = KPS * kChunk;
  constexpr int NTHR = 128 * G + 32;
  constexpr int PITCH = 68;
  constexpr int TPO = (MT + CS - 1) / CS;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = (raw + 1023u) & ~1023u;
  uint8_t* gbase = smem_raw + (sbase - raw);
  const uint32_t bars = sbase;                 // full[s] at 8 s, empty[s] at 8 (ST + s)
  const uint32_t xring = sbase + 1024;
  const uint32_t wring = xring + ST * X_ST;
  float* pbuf = reinterpret_cast<float*>(gbase + 1024 + ST * (X_ST + W_ST));   // [CS][TPO][64]

  const int wi = __shfl_sync(0xFFFFFFFFu, (int)(threadIdx.x >> 5), 0);
  const int tid = threadIdx.x, lane = tid & 31;
  const int tile = blockIdx.x / CS;
  const int rank = CS > 1 ? (int)(blockIdx.x % CS) : 0;
  const int KB = K >> 6;
  const int U = KB / KPS;
  const int u_lo = (rank * U) / CS, u_hi = ((rank + 1) * U) / CS;
  const int nst = u_hi - u_lo;
  const int kb_lo = u_lo * KPS;
  const uint8_t* wsrc = wq + ((size_t)tile * KB + kb_lo) * kChunk;
  const CUtensorMap* xm = &xmap;
  auto issue = [&](int step, int s) {
    mbar_expect(bars + 8 * s, W_ST + KPS * M * 128);
    if constexpr (ILV) {
#pragma unroll
      for (int c = 0; c < KPS; ++c)
        bulk_g2s(wring + s * W_ST + c * kChunk, wq + ((size_t)(step * KPS + c) * gridDim.x + blockIdx.x) * kChunk,
                 kChunk, bars + 8 * s);
    } else {
      bulk_g2s(wring + s * W_ST, wsrc + (size_t)step * W_ST, W_ST, bars + 8 * s);
    }
#pragma unroll
    for (int c = 0; c < KPS; ++c)
      tma_3d(xring + s * X_ST + c * X_SLAB, xm, 0, 0, kb_lo + step * KPS + c, bars + 8 * s);
  };

  if (wi == 4 * G) {
    if (elect_one()) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(xm)) : "memory");
      if constexpr (CS > 1) mbar_init(bars + 8 * (2 * ST), 1);   // incoming pushes (published by the first fence)
#pragma unroll 1
      for (int s = 0; s < ST && s < nst; ++s) {   // init + fence per stage: the first copy leaves sooner (run 14)
        mbar_init(bars + 8 * s, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        issue(s, s);
      }
#pragma unroll 1
      for (int s = 0; s < ST; ++s) mbar_init(bars + 8 * (ST + s), 128);
    }
    __syncwarp();
  }
  __syncwarp();
  if constexpr (CS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[NA][NACC];
#pragma unroll
  for (int c = 0; c < NA; ++c)
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[c][i] = 0.f;
  const int w4 = wi & 3;
  uint32_t BB = 0, rec0 = 0xFF000000u, rec1 = 0xFF000000u;
  if (wi < 4 * G) {
    const int row = tile * 64 + w4 * 16 + (lane >> 2);
    const uint32_t bg = rbase[row], bg8 = rbase[row + 8];
    BB = bg | (bg << 8) | (bg8 << 16) | (bg8 << 24);
    const uint32_t* rp = recs + (size_t)(tile * 4 + w4) * 64;
    rec0 = rp[lane];
    rec1 = rp[32 + lane];
  }
  __syncthreads();

  if (wi == 4 * G) {
    if (elect_one()) {
#pragma unroll 1
      for (int step = ST; step < nst; ++step) {
        const int s = step % ST;
        mbar_wait(bars + 8 * (ST + s), ((step / ST) - 1) & 1);
        issue(step, s);
      }
    }
    __syncwarp();
  } else {
    const int wg = wi >> 2;
    const int rk0 = (int)(rec0 >> 24), rk1 = (int)(rec1 >> 24);
    bool dirty = false;
    uint32_t adj[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) adj[q] = 0u;
    const uint32_t wlane = (uint32_t)(w4 * 3 * 512 + lane * 16);
    int prev = -1;
#pragma unroll 1
    for (int step = wg; step < nst; step += G) {
      const int s = step % ST;
      mbar_wait(bars + 8 * s, (step / ST) & 1);
      const uint32_t wb = wring + s * W_ST + wlane;
      const uint64_t dx = desc_sw128(xring + s * X_ST);
      uint32_t A[2][16];
#pragma unroll
      for (int kbi = 0; kbi < KPS; ++kbi) {
        const int kb = kb_lo + step * KPS + kbi;
        uint32_t la[4], lb[4], nb[4];
        lds128(la, wb + kbi * kChunk);
        lds128(lb, wb + kbi * kChunk + 512);
        lds128(nb, wb + kbi * kChunk + 1024);
        uint32_t BX[MT / 8][2][4];   // n-tile j, k16 steps 2 h and 2 h + 1: b0, b1, b0, b1
        if constexpr (MS) {
          const uint32_t xr = xring + s * X_ST + kbi * X_SLAB + (lane & 7) * 128;
#pragma unroll
          for (int j = 0; j < MT / 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
              ldsm4(BX[j][h], xr + j * 1024 + (((4 * h + (lane >> 3)) ^ (lane & 7)) << 4));
        }
        const bool hit = __any_sync(0xFFFFFFFFu, (rk0 == kb) | (rk1 == kb));
        if (hit | dirty) {   // escapes of this chunk (rare): records -> additive hi-byte corrections
#pragma unroll
          for (int q = 0; q < 8; ++q) adj[q] = 0u;
          uint32_t m0 = __ballot_sync(0xFFFFFFFFu, rk0 == kb), m1 = __ballot_sync(0xFFFFFFFFu, rk1 == kb);
          while (m0 | m1) {
            const bool first = m0 != 0u;
            const int src = __ffs(first ? m0 : m1) - 1;
            const uint32_t r = __shfl_sync(0xFFFFFFFFu, first ? rec0 : rec1, src);
            if (first) m0 &= m0 - 1u; else m1 &= m1 - 1u;
            const uint32_t sh = 8u * ((r >> 14) & 3u), q = (r >> 16) & 7u;
            const uint32_t add = (lane == (int)((r >> 19) & 31u)) ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << sh) : 0u;
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) adj[qq] += (q == (uint32_t)qq) ? add : 0u;
          }
        }
        dirty = hit;
        uint32_t (&a)[16] = A[kbi & 1];
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
          const uint32_t n = nb[s4];
          const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
          const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
          const uint32_t l0 = s4 < 2 ? la[2 * (s4 & 1)] : lb[2 * (s4 & 1)];
          const uint32_t l1 = s4 < 2 ? la[2 * (s4 & 1) + 1] : lb[2 * (s4 & 1) + 1];
          a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
          a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
          a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
          a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
        }
        if constexpr (MS) {
#pragma unroll
          for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
            for (int j = 0; j < MT / 8; ++j)
              mma16816(acc[s4 % NA] + 4 * j, a + 4 * s4, BX[j][s4 >> 1][2 * (s4 & 1)], BX[j][s4 >> 1][2 * (s4 & 1) + 1]);
        } else {
        wg_fence();
#pragma unroll
        for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4)
          Mma<MT>::run(acc[s4 % NA], a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3],
                       dx + (uint64_t)((kbi * X_SLAB + s4 * 32) >> 4));
        wg_commit();
#pragma unroll
        for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
        if (LR || kbi + 1 < KPS) wg_wait<1>(); else wg_wait<0>();
        }
#pragma unroll
        for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
        if constexpr (LR) {
          if (kbi == 0 && prev >= 0 && step - G + ST < nst) mbar_release(bars + 8 * (ST + prev));
        }
      }
      if constexpr (LR) prev = s;
      else if (step + ST < nst) mbar_release(bars + 8 * (ST + s));
    }
    wg_wait<0>();
#pragma unroll
    for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
  }
  __syncthreads();   // every stage consumed and drained: the ring is free

  float* red = reinterpret_cast<float*>(gbase + 1024);   // [G][MT][PITCH]
#pragma unroll
  for (int c = 1; c < NA; ++c)
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[0][i] += acc[c][i];
  if (wi < 4 * G) {
    float* mine = red + (wi >> 2) * MT * PITCH;
#pragma unroll
    for (int j = 0; j < MT / 8; ++j) {
      const int tok = j * 8 + 2 * (lane & 3), r = w4 * 16 + (lane >> 2);
      mine[tok * PITCH + r] = acc[0][4 * j + 0];
      mine[(tok + 1) * PITCH + r] = acc[0][4 * j + 1];
      mine[tok * PITCH + r + 8] = acc[0][4 * j + 2];
      mine[(tok + 1) * PITCH + r + 8] = acc[0][4 * j + 3];
    }
  }
  __syncthreads();
  const int col0 = tile * 64;
  if constexpr (CS == 1) {
    for (int e = tid; e < M * 32; e += NTHR) {
      const int tok = e >> 5, r2 = (e & 31) * 2;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int c = 0; c < G; ++c) {
        s0 += red[(c * MT + tok) * PITCH + r2];
        s1 += red[(c * MT + tok) * PITCH + r2 + 1];
      }
      *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + col0 + r2) = __floats2bfloat162_rn(s0, s1);
    }
  } else {
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer has started
    const uint32_t pb = smem_u32(pbuf);
    const uint32_t rx = bars + 8 * (2 * ST);
    for (int e = tid; e < M * 16; e += NTHR) {
      const int tok = e >> 4, r = (e & 15) * 4, j = tok / CS, owner = tok % CS;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < G; ++c) add4(sum, red + (c * MT + tok) * PITCH + r);
      const int slot = (rank * TPO + j) * 64 + r;
      if (owner == rank) *reinterpret_cast<float4*>(pbuf + slot) = sum;
      else st_async4(mapa(pb + 4u * (uint32_t)slot, (uint32_t)owner), sum, mapa(rx, (uint32_t)owner));
    }
    // my tokens' partials from the CS - 1 peers, counted in bytes on my barrier (my own were stored locally)
    if (tid == 0) mbar_expect(rx, (uint32_t)((CS - 1) * ((M - rank + CS - 1) / CS) * 256));
    mbar_wait_cluster(rx, 0);
    __syncthreads();
    for (int e = tid; e < TPO * 16; e += NTHR) {
      const int j = e >> 4, r = (e & 15) * 4, tok = j * CS + rank;
      if (tok >= M) continue;
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < CS; ++c) add4(s, pbuf + (c * TPO + j) * 64 + r);
      const __nv_bfloat162 a = __floats2bfloat162_rn(s.x, s.y), b = __floats2bfloat162_rn(s.z, s.w);
      *reinterpret_cast<uint2*>(out + (size_t)tok * N + col0 + r) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int encode_x(CUtensorMap* map, const void* x, int M, int K) {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess || !f) return 20;
    fn = reinterpret_cast<EncodeTiledFn>(f);
  }
  const cuuint64_t dims[3] = {64u, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  const cuuint32_t box[3] = {64u, (cuuint32_t)M, 1u};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  if (fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 21;
  return 0;
}

template <int MT, int KPS, int ST, int CS, int G, int NA, int LR, int ILV, int MS>
int launch(const void* x, const void* wq, const void* rbase, const void* recs, void* out, int M, int N, int K,
           cudaStream_t st) {
  constexpr int NEED = 2048 + ST * (KPS * MT * 128 + KPS * kChunk) + (CS > 1 ? CS * ((MT + CS - 1) / CS) * 64 * 4 : 0);
  constexpr int SMEM = NEED < 118784 ? 118784 : NEED;   // one CTA per SM
  auto kern = cw_gemm<MT, KPS, ST, CS, G, NA, LR, ILV, MS>;
  static bool configured = false;
  if (!configured) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 10;
    configured = true;
  }
  const int KB = K / 64;
  if (M < 1 || M > MT || N % 64 || K % 64 || KB % KPS || KB / KPS < CS || KB > 254) return 11;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wq) | reinterpret_cast<uintptr_t>(out)) % 16)
    return 14;
  CUtensorMap map;
  if (int rc = encode_x(&map, x, M, K)) return rc;
  (void)cudaGetLastError();
  const dim3 grid((N / 64) * CS), block(128 * G + 32);
  const uint8_t* w8 = static_cast<const uint8_t*>(wq);
  const uint8_t* b8 = static_cast<const uint8_t*>(rbase);
  const uint32_t* r32 = static_cast<const uint32_t*>(recs);
  __nv_bfloat16* o16 = static_cast<__nv_bfloat16*>(out);
  if constexpr (CS == 1) {
    kern<<<grid, block, SMEM, st>>>(map, w8, b8, r32, o16, M, N, K);
  } else {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, kern, map, w8, b8, r32, o16, M, N, K) != cudaSuccess) return 12;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}
}  // namespace cw

extern "C" int cw_run_v35c_3c1fce7d(int mt, int kps, int st, int cs, int g, int na, int lr, int ilv, int ms, const void* x, const void* wq,
                      const void* rbase, const void* recs, void* out, int M, int N, int K, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
#define CW(MT_, KPS_, ST_, CS_, G_, NA_, LR_, ILV_, MS_)                                                    \
  if (mt == MT_ && kps == KPS_ && st == ST_ && cs == CS_ && g == G_ && na == NA_ && lr == LR_ && ilv == ILV_ && ms == MS_) \
    return cw_v35c_3c1fce7d::launch<MT_, KPS_, ST_, CS_, G_, NA_, LR_, ILV_, MS_>(x, wq, rbase, recs, out, M, N, K, s);
  CW(8, 1, 16, 1, 4, 4, 0, 0, 1)
  CW(8, 2, 8, 2, 4, 4, 0, 1, 1)
  CW(8, 2, 8, 3, 2, 4, 1, 0, 0)
  CW(16, 1, 16, 1, 4, 4, 0, 0, 1)
  CW(16, 2, 8, 1, 2, 4, 1, 1, 0)
  CW(16, 2, 8, 2, 2, 4, 1, 1, 0)
  CW(16, 2, 8, 3, 2, 4, 1, 0, 0)
  CW(32, 2, 8, 1, 2, 4, 1, 0, 0)
  CW(32, 2, 8, 1, 2, 4, 1, 1, 0)
  CW(32, 2, 8, 2, 2, 4, 1, 1, 0)
  CW(32, 2, 8, 3, 2, 4, 1, 0, 0)
#undef CW
  return 99;
}
"""

_CW_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int cw_run_v35c_3c1fce7d(int, int, int, int, int, int, int, int, int, const void*, const void*, const void*, const void*, void*,
                      int, int, int, void*);
void cw_launch(int64_t mt, int64_t kps, int64_t st, int64_t cs, int64_t g, int64_t na, int64_t lr, int64_t ilv, int64_t ms,
               torch::Tensor x, torch::Tensor wq, torch::Tensor rbase, torch::Tensor recs, torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && out.is_contiguous() && wq.is_contiguous(), "cw layout");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16, "cw dtype");
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(out.size(0) == M && wq.numel() >= (int64_t)(N / 64) * (K / 64) * 6144 && rbase.numel() >= N &&
              recs.numel() >= (int64_t)(N / 16) * 64, "cw encoded weights");
  const int rc = cw_run_v35c_3c1fce7d((int)mt, (int)kps, (int)st, (int)cs, (int)g, (int)na, (int)lr, (int)ilv, (int)ms, x.data_ptr(),
                        wq.data_ptr(), rbase.data_ptr(), recs.data_ptr(), out.data_ptr(), M, N, K,
                        at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "cw_run rc ", rc);
}
"""

_SP_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace sp_w2_d405e1bc {

constexpr int MT = 128, NJ = MT / 8, CS = 3, ST = 8;
constexpr int A_ST = 64 * 128, B_ST = MT * 128, STG = A_ST + B_ST;
constexpr int JO = ((NJ / 2 + CS - 1) / CS) * 2;   // column blocks one rank owns, at most
constexpr int SMEM = 2048 + ST * STG + (CS - 1) * JO * 128 * 16;
constexpr int OPITCH = 72;                          // output staging [MT][64 + 8] bf16, after the exchange buffer
static_assert(SMEM <= 232448 && MT * 256 + MT * OPITCH * 2 <= ST * STG, "shared memory");

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async4(uint32_t addr, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0;
  asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %1;\n @px mov.s32 %0, 1;\n}\n"
               : "+r"(pred) : "r"(0xFFFFFFFFu));
  return pred != 0;
}
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
// K-major, 128B swizzle, 1024-B row groups: low word = start >> 4 | LBO 1, high word = SBO 64 | swizzle mode
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (static_cast<uint64_t>(0x40000040u) << 32) | lo; }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFFu) >> 4) | 0x10000u; }
__device__ __forceinline__ void mma128(float (&d)[64], uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "l"(da), "l"(db));
  }


__global__ void __launch_bounds__(384, 1)
sp_gemm(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap,
        __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  uint8_t* gbase = smem_raw + (sbase - smem_u32(smem_raw));
  const uint32_t bars = sbase, ring = sbase + 1024, inbox = ring + ST * STG, inbar = bars + 16 * ST;
  auto full = [&](int s) { return bars + 8 * s; };
  auto empty = [&](int s) { return bars + 8 * (ST + s); };

  const int wi = __shfl_sync(0xFFFFFFFFu, (int)(threadIdx.x >> 5), 0);
  const int tid = threadIdx.x, lane = tid & 31;
  const int rank = (int)(blockIdx.x % CS), row0 = (int)(blockIdx.x / CS) * 64;
  const int KB = K >> 6, kb_lo = rank * KB / CS, nst = (rank + 1) * KB / CS - kb_lo;
  auto own = [&](int j) { return (j >> 1) % CS; };   // rank owning token block j (8 tokens)
  auto live = [&](int j) { return 8 * j < M; };
  auto issue = [&](int step, int s) {   // x box of exactly M rows: TMA zero fill costs as much as a load
    const uint32_t st = ring + s * STG;
    mbar_expect(full(s), A_ST + M * 128);
    tma_2d(st, &wmap, (kb_lo + step) * 64, row0, full(s));
    tma_2d(st + A_ST, &xmap, (kb_lo + step) * 64, 0, full(s));
  };

  if (wi == 0) {   // first instructions: barriers and the first copies
    if (elect_one()) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&wmap)) : "memory");
      int mine = 0;   // the inbox counts the bytes the two peers push for my live token blocks
      for (int j = 0; j < NJ; ++j) mine += own(j) == rank && live(j);
      mbar_init(inbar, 1);
      mbar_expect(inbar, (uint32_t)((CS - 1) * mine * 128 * 16));
#pragma unroll 1
      for (int s = 0; s < ST && s < nst; ++s) {
        mbar_init(full(s), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        issue(s, s);
      }
#pragma unroll 1
      for (int s = 0; s < ST; ++s) mbar_init(empty(s), 4);
    }
    __syncwarp();
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  __syncthreads();

  if (wi < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (wi == 0 && elect_one()) {
#pragma unroll 1
      for (int step = ST; step < nst; ++step) {
        const int s = step % ST;
        mbar_wait(empty(s), ((step / ST) - 1) & 1);
        issue(step, s);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int wg = (wi >> 2) - 1, w4 = wi & 3, t = tid & 127;
  float acc[2][MT / 2];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int i = 0; i < MT / 2; ++i) acc[c][i] = 0.f;
  const uint32_t a_lo = desc_lo(ring), b_lo = desc_lo(ring + A_ST);
#pragma unroll 1
  for (int step = wg; step < nst; step += 2) {   // warpgroup g takes the stages of parity g
    const int s = step % ST;
    mbar_wait(full(s), (step / ST) & 1);
    const uint32_t so = (uint32_t)(s * (STG >> 4));
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    fence_acc(acc[0]);
    fence_acc(acc[1]);
#pragma unroll
    for (int k = 0; k < 4; ++k) mma128(acc[k & 1], desc(a_lo + so + 2 * k), desc(b_lo + so + 2 * k));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    fence_acc(acc[0]);
    fence_acc(acc[1]);
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    fence_acc(acc[0]);
    fence_acc(acc[1]);
    if (step >= 2 && lane == 0) mbar_arrive(empty((step - 2) % ST));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_acc(acc[0]);
  fence_acc(acc[1]);
  float (&f)[MT / 2] = acc[0];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) f[i] += acc[1][i];

  // the two warpgroups' partials: warpgroup g keeps token blocks j & 1 == g
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the ring's async-proxy writes before generic ones
  bar_named(1, 256);
  float4* xb = reinterpret_cast<float4*>(gbase + 1024);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
    if ((j & 1) != wg && live(j)) xb[j * 128 + t] = make_float4(f[4 * j], f[4 * j + 1], f[4 * j + 2], f[4 * j + 3]);
  bar_named(1, 256);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
    if ((j & 1) == wg && live(j)) {
      const float4 v = xb[j * 128 + t];
      f[4 * j] += v.x;
      f[4 * j + 1] += v.y;
      f[4 * j + 2] += v.z;
      f[4 * j + 3] += v.w;
    }
  // the cluster's partials: inbox [2 source slots][JO][128 threads] float4, source rank sr at owner o in slot
  // (sr - o - 1) mod CS; each thread pushes its fragment of the blocks it holds but does not own
  auto slot = [&](int sl, int j) { return inbox + (uint32_t)(((sl * JO + (j >> 1) / CS * 2 + (j & 1)) * 128 + t) * 16); };
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every inbox is armed
#pragma unroll
  for (int j = 0; j < NJ; ++j)
    if ((j & 1) == wg && live(j) && own(j) != rank) {
      const int o = own(j);
      st_async4(mapa(slot((rank - o - 1 + CS) % CS, j), (uint32_t)o), f[4 * j], f[4 * j + 1], f[4 * j + 2],
                f[4 * j + 3], mapa(inbar, (uint32_t)o));
    }
  mbar_wait_cluster(inbar, 0);
  __nv_bfloat16* ot = reinterpret_cast<__nv_bfloat16*>(gbase + 1024 + MT * 256);
  const int rl = w4 * 16 + (lane >> 2), tl = 2 * (lane & 3);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
    if ((j & 1) == wg && live(j) && own(j) == rank) {
#pragma unroll
      for (int sl = 0; sl < CS - 1; ++sl) {   // rank order: bitwise repeatable
        const float4 v = *reinterpret_cast<const float4*>(gbase + (slot(sl, j) - sbase));
        f[4 * j] += v.x;
        f[4 * j + 1] += v.y;
        f[4 * j + 2] += v.z;
        f[4 * j + 3] += v.w;
      }
      ot[(8 * j + tl) * OPITCH + rl] = __float2bfloat16_rn(f[4 * j]);
      ot[(8 * j + tl + 1) * OPITCH + rl] = __float2bfloat16_rn(f[4 * j + 1]);
      ot[(8 * j + tl) * OPITCH + rl + 8] = __float2bfloat16_rn(f[4 * j + 2]);
      ot[(8 * j + tl + 1) * OPITCH + rl + 8] = __float2bfloat16_rn(f[4 * j + 3]);
    }
  bar_named(1, 256);
#pragma unroll 1
  for (int e = tid - 128; e < MT * 8; e += 256) {   // 16-B row pieces of my tokens
    const int tk = e >> 3, c = e & 7;
    if (tk < M && own(tk >> 3) == rank)
      *reinterpret_cast<uint4*>(out + (size_t)tk * N + row0 + 8 * c) = *reinterpret_cast<const uint4*>(ot + tk * OPITCH + 8 * c);
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int map_2d(CUtensorMap* map, const void* p, int rows, int K, int box_rows) {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess || !f) return 20;
    fn = reinterpret_cast<EncodeTiledFn>(f);
  }
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1u, 1u};
  if (fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 21;
  return 0;
}
}  // namespace sp_w2_d405e1bc

extern "C" int sp_run_w2_d405e1bc(const void* x, const void* w, void* out, int M, int N, int K, void* stream) {
  using namespace sp_w2_d405e1bc;
  static bool configured = false;
  if (!configured) {
    if (cudaFuncSetAttribute(sp_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 10;
    configured = true;
  }
  if (M < 1 || M > MT || N % 64 || K % 64 || K / 64 < CS || K / 64 > 255) return 11;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out)) % 16) return 14;
  CUtensorMap xm, wm;
  if (int rc = map_2d(&xm, x, M, K, M)) return rc;
  if (int rc = map_2d(&wm, w, N, K, 64)) return rc;
  (void)cudaGetLastError();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N / 64) * CS);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = static_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (cudaLaunchKernelEx(&cfg, sp_gemm, xm, wm, static_cast<__nv_bfloat16*>(out), M, N, K) != cudaSuccess) return 12;
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}
"""

_SP_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int sp_run_w2_d405e1bc(const void*, const void*, void*, int, int, int, void*);
void sp_launch(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "sp layout");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 &&
              out.scalar_type() == torch::kBFloat16, "sp dtype");
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(out.size(0) == M && w.size(0) == N && w.size(1) == K, "sp shapes");
  const int rc = sp_run_w2_d405e1bc(x.data_ptr(), w.data_ptr(), out.data_ptr(), M, N, K, at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "sp_run rc ", rc);
}
"""


_RT_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace rt4_6127f1d0 {

constexpr int KBT = 128;        // 64-k blocks in K = 8192
constexpr int SL = 28;          // K slices per row tile
constexpr int RT = 4;           // row tiles of 64 router rows
constexpr int CS = 4;           // K ranks of one row tile in a cluster
constexpr int KG = SL / CS;     // clusters per row tile: the contributors to each output slice
constexpr int NTH = 384;        // producer warpgroup + two consumer warpgroups
constexpr int NKB_MAX = 5;      // ceil(KBT / SL)
constexpr int SMEM_CAP = 232448;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async4(uint32_t addr, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
// K-major, 128B swizzle, 1024-B row groups: low word = start >> 4 | LBO 1, high word = SBO 64 | swizzle mode
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (static_cast<uint64_t>(0x40000040u) << 32) | lo; }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFFu) >> 4) | 0x10000u; }
__device__ __forceinline__ void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ unsigned long long atom_add_u64(unsigned long long* p, unsigned long long v) {
  unsigned long long r;
  asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(r) : "l"(p), "l"(v) : "memory");
  return r;
}
__device__ __forceinline__ unsigned long long ld_acquire_u64(const unsigned long long* p) {
  unsigned long long r;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void st_relaxed_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

template <int N> __device__ __forceinline__ void mma(float (&d)[N / 2], uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void mma<32>(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void mma<64>(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void mma<96>(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void mma<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db));
}


template <int NT> struct Cfg {
  static constexpr int HALF = NT / 2;                 // tokens per consumer warpgroup: wgmma N
  static constexpr int NJ = NT / 8;                   // token blocks of 8
  static constexpr int JW = HALF / 8;                 // token blocks per warpgroup
  // NT <= 128: one slot per k block holds W hi, W lo and both token halves, all requested at entry.
  // NT >= 192 (REUSE): the weights stay; one token-half region per k block serves the first half, then is refilled
  // with the second half as warpgroup 0 frees it (both halves at once do not fit beside the inboxes).
  static constexpr bool REUSE = NT >= 192;
  static constexpr int STG = 16384 + NT * 128;
  static constexpr int WREG = REUSE ? NKB_MAX * 16384 : NKB_MAX * STG;
  static constexpr int XREG = REUSE ? NKB_MAX * HALF * 128 : 0;
  static constexpr int AS = REUSE ? 16384 : STG;      // weights stride per k block
  static constexpr int XB = REUSE ? WREG : 16384;     // first token box of k block 0, from the operand region's start
  static constexpr int BS = REUSE ? HALF * 128 : STG; // token stride per k block
};
// shared memory: barriers (1 KB) | operands | inbox 0 | inbox 1
template <int NT> struct Lay {
  using C = Cfg<NT>;
  static constexpr int QW = C::JW / CS;               // token blocks a rank owns in each warpgroup's half
  static constexpr int INB = (CS - 1) * QW * 2048;    // one half's inbox: [CS - 1 sources][QW][128 threads] float4
  static constexpr int OPS = C::WREG + C::XREG;
  static constexpr int SMEM0 = 2048 + OPS + 2 * INB;
  static constexpr int SMEM = SMEM0 < 120 * 1024 ? 120 * 1024 : SMEM0;   // one CTA per SM
  static constexpr int CP = 68;                       // staging pitch (floats): conflict-free transposed writes
  static_assert(C::JW % CS == 0, "every rank owns the same number of blocks in each half");
  static_assert(SMEM0 <= SMEM_CAP, "shared memory");
  static_assert(QW * 8 * CP * 4 <= INB, "a half's transposed staging fits over its spent inbox");
};

// CL 8: a cluster holds 2 row tiles x 4 K ranks, so the two row tiles that read the same token boxes run together in
// one GPC and their duplicate reads cost almost nothing; CL 4: one row tile's 4 K ranks (the fallback placement).
template <int NT, int CL>
__global__ void __launch_bounds__(NTH, 1)
rt_gemm(const __grid_constant__ CUtensorMap x0map, const __grid_constant__ CUtensorMap x1map,
        const __grid_constant__ CUtensorMap hmap, const __grid_constant__ CUtensorMap lmap, float* __restrict__ out,
        unsigned long long* __restrict__ tick, int M) {
  using C = Cfg<NT>;
  using L = Lay<NT>;
  constexpr int QW = L::QW;                           // token blocks one rank owns in each half
  extern __shared__ uint8_t smem_raw[];
  __shared__ unsigned long long ticket_s;
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  uint8_t* gbase = smem_raw + (sbase - smem_u32(smem_raw));
  const uint32_t bars = sbase, ops = sbase + 1024;
  const uint32_t inbox0 = ops + (uint32_t)L::OPS, inbox1 = inbox0 + (uint32_t)L::INB;
  const uint32_t inbar0 = bars + 192, inbar1 = bars + 200, tbar = bars + 208, zbar = bars + 216;
  auto full0 = [&](int i) { return bars + 8u * (uint32_t)i; };          // W hi, W lo, tokens [0, HALF)
  auto full1 = [&](int i) { return bars + 64u + 8u * (uint32_t)i; };    // tokens [HALF, M)
  auto xfree = [&](int i) { return bars + 128u + 8u * (uint32_t)i; };   // REUSE: the first half is done with k block i

  const int wi = __shfl_sync(0xFFFFFFFFu, (int)(threadIdx.x >> 5), 0);
  const int tid = threadIdx.x, lane = tid & 31;
  const int cl = (int)(blockIdx.x / CL), csub = (int)(blockIdx.x % CL) / CS;   // cluster, its row tile
  const int rank = (int)(blockIdx.x % CS);             // K rank in the cluster's row tile
  const int rt = (CL / CS) * (cl / KG) + csub, kg = cl % KG, sidx = kg * CS + rank;
  const int kb_lo = sidx * KBT / SL, nkb = (sidx + 1) * KBT / SL - kb_lo;
  const int row0 = rt * 64, slice = rt * CS + rank;   // output slice: (row tile, K rank)
  const int m1 = M - C::HALF;                         // rows of the second token box: 1 .. HALF
  unsigned long long tk0 = 0;   // the ticket: the first request, ahead of the operand stream in the memory queues
  if (wi == 1 && lane == 0) tk0 = atom_add_u64(tick + slice, 1ull);
  int nq = 0;                                         // my live owned token blocks (J = rank + CS q, q < nq)
#pragma unroll 1
  for (int J = rank; J < C::NJ; J += CS) nq += 8 * J < M;
  auto issue0 = [&](int i) {   // token boxes of exactly HALF and M - HALF rows: TMA zero fill costs a load
    const int k0 = (kb_lo + i) * 64;
    const uint32_t w = ops + (uint32_t)(i * C::AS);
    mbar_expect(full0(i), 16384u + (uint32_t)C::HALF * 128u);
    tma_2d(w, &hmap, k0, row0, full0(i));
    tma_2d(w + 8192u, &lmap, k0, row0, full0(i));
    tma_2d(ops + (uint32_t)(C::XB + i * C::BS), &x0map, k0, 0, full0(i));
  };
  auto issue1 = [&](int i) {
    mbar_expect(full1(i), (uint32_t)m1 * 128u);
    tma_2d(ops + (uint32_t)(C::XB + i * C::BS + (C::REUSE ? 0 : C::HALF * 128)), &x1map, (kb_lo + i) * 64, 0, full1(i));
  };

  if (wi == 0) {   // first instructions: k block 0's copies, then the other barriers, one fence, the other copies
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&hmap)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&lmap)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&x0map)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&x1map)) : "memory");
      mbar_init(full0(0), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      issue0(0);
#pragma unroll 1
      for (int i = 1; i < nkb; ++i) mbar_init(full0(i), 1);
#pragma unroll 1
      for (int i = 0; i < nkb; ++i) mbar_init(full1(i), 1);
      if constexpr (C::REUSE) {
#pragma unroll 1
        for (int i = 0; i < nkb; ++i) mbar_init(xfree(i), 4);
      }
      mbar_init(inbar0, 1);
      mbar_init(inbar1, 1);
      mbar_init(tbar, 1);
      mbar_init(zbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if constexpr (C::REUSE) {
#pragma unroll 1
        for (int i = 1; i < nkb; ++i) issue0(i);   // the first half's data first: warpgroup 0 finishes early
      } else {   // both halves resident: both halves of a k block together
        issue1(0);
#pragma unroll 1
        for (int i = 1; i < nkb; ++i) {
          issue0(i);
          issue1(i);
        }
      }
      int mine1 = 0;   // my live blocks in the second half (every block of the first half is live: M > HALF)
#pragma unroll 1
      for (int j = rank; j < C::JW; j += CS) mine1 += 8 * (C::JW + j) < M;
      mbar_expect(inbar0, (uint32_t)((CS - 1) * QW * 2048));
      mbar_expect(inbar1, (uint32_t)((CS - 1) * mine1 * 2048));
    }
    __syncwarp();
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // every inbox barrier is armed

  if (wi < 4) {   // producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (wi == 0) {
      if constexpr (C::REUSE) {   // the second half's tokens into each region the first half frees
        if (lane == 0) {
#pragma unroll 1
          for (int i = 0; i < nkb; ++i) {
            mbar_wait(xfree(i), 0);
            issue1(i);
          }
        }
      }
    } else if (wi == 1) {   // the ticket; the first contributor of this launch zeroes this slice of the output
      unsigned long long tk = 0;
      if (lane == 0) {
        tk = tk0;
        ticket_s = tk;
        mbar_arrive(tbar);
      }
      tk = __shfl_sync(0xFFFFFFFFu, tk, 0);
      if (tk % KG == 0) {
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
        for (int e = lane; e < nq * 128; e += 32) {
          const int tl = e >> 4, tok = 8 * (rank + CS * (tl >> 3)) + (tl & 7);
          if (tok < M) *reinterpret_cast<float4*>(out + (size_t)tok * 256 + row0 + 4 * (e & 15)) = z;
        }
        __syncwarp();
        if (lane == 0) {
          __threadfence();   // stalls this warp only; the slice is added to microseconds later
          st_relaxed_u64(tick + 16 + slice, tk / KG + 1);   // epoch flag: monotonic, never reset
        }
      }
    } else if (wi == 2) {   // watches the flag off the consumers' path: one local barrier hands it over
      if (lane == 0) {
        mbar_wait(tbar, 0);
        const unsigned long long target = ticket_s / KG + 1;
        while ((long long)(ld_acquire_u64(tick + 16 + slice) - target) < 0) {
        }
        mbar_arrive(zbar);   // release: the zeroed slice is visible to every consumer that waits on zbar
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");

  const int wg = (wi >> 2) - 1, t = tid & 127;
  float acc[C::HALF / 2];
#pragma unroll
  for (int i = 0; i < C::HALF / 2; ++i) acc[i] = 0.f;
  const uint32_t a_lo = desc_lo(ops), b_lo = desc_lo(ops + (uint32_t)(C::XB + (C::REUSE ? 0 : wg * C::HALF * 128)));
#pragma unroll 1
  for (int i = 0; i < nkb; ++i) {
    mbar_wait(full0(i), 0);
    if (wg) mbar_wait(full1(i), 0);
    const uint32_t ao = (uint32_t)(i * (C::AS >> 4)), bo = (uint32_t)(i * (C::BS >> 4));
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    fence_acc(acc);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      mma<C::HALF>(acc, desc(a_lo + ao + 2 * k), desc(b_lo + bo + 2 * k));          // x . hi
      mma<C::HALF>(acc, desc(a_lo + ao + 512 + 2 * k), desc(b_lo + bo + 2 * k));    // x . lo (8 KB further)
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    fence_acc(acc);
    if (C::REUSE && wg == 0 && i >= 1) {   // the previous k block's token region goes to the second half
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      fence_acc(acc);
      if (lane == 0) mbar_arrive(xfree(i - 1));
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_acc(acc);
  if (C::REUSE && wg == 0 && lane == 0) mbar_arrive(xfree(nkb - 1));

  // reduce-scatter of my half: inbox [CS - 1 source slots][QW][128 threads] float4; source sr at owner o in slot
  // (sr - o - 1) mod CS. Each half has its own inbox, so it pushes as soon as its MMAs are done.
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peers' inbox barriers are armed
  const uint32_t inbox = wg ? inbox1 : inbox0, inbar = wg ? inbar1 : inbar0;
#pragma unroll
  for (int j = 0; j < C::JW; ++j) {
    const int o = j % CS;   // == J % CS: JW is a multiple of CS
    if (8 * (wg * C::JW + j) < M && o != rank) {
      const int sl = (rank - o - 1 + CS) % CS;
      const uint32_t peer = (uint32_t)(csub * CS + o);   // cluster rank of K rank o of my row tile
      st_async4(mapa(inbox + (uint32_t)(((sl * QW + j / CS) * 128 + t) * 16), peer), acc[4 * j], acc[4 * j + 1],
                acc[4 * j + 2], acc[4 * j + 3], mapa(inbar, peer));
    }
  }
  mbar_wait_cluster(inbar, 0);
#pragma unroll
  for (int j = 0; j < C::JW; ++j) {
    if (8 * (wg * C::JW + j) < M && j % CS == rank) {
#pragma unroll
      for (int sl = 0; sl < CS - 1; ++sl) {   // fixed source order
        const float4 v = *reinterpret_cast<const float4*>(gbase + (inbox - sbase) + ((sl * QW + j / CS) * 128 + t) * 16);
        acc[4 * j] += v.x;
        acc[4 * j + 1] += v.y;
        acc[4 * j + 2] += v.z;
        acc[4 * j + 3] += v.w;
      }
    }
  }
  // each half on its own from here: its owned sums, transposed [token][row] over its own spent inbox, then 16-B
  // reductions into the output once the slice is zeroed
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_named(2 + wg, 128);   // every thread of this half has read the inbox
  float* const stage = reinterpret_cast<float*>(gbase + (inbox - sbase));
  {
    const int r = 16 * (t >> 5) + ((t & 31) >> 2), b = 2 * (t & 3);
#pragma unroll
    for (int j = 0; j < C::JW; ++j)
      if (8 * (wg * C::JW + j) < M && j % CS == rank) {
        float* s0 = stage + (8 * (j / CS) + b) * L::CP + r;
        s0[0] = acc[4 * j];
        s0[L::CP] = acc[4 * j + 1];
        s0[8] = acc[4 * j + 2];
        s0[L::CP + 8] = acc[4 * j + 3];
      }
  }
  bar_named(2 + wg, 128);
  mbar_wait(zbar, 0);
#pragma unroll
  for (int k = 0; k < QW; ++k) {   // QW blocks x 8 tokens x 16 pieces of 16 B = QW * 128 per half
    const int e = t + 128 * k, tl = e >> 4, c = e & 15;
    const int tok = 8 * (rank + CS * (wg * QW + (tl >> 3))) + (tl & 7);
    if (tok < M) red4(out + (size_t)tok * 256 + row0 + 4 * c, *reinterpret_cast<const float4*>(stage + tl * L::CP + 4 * c));
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the staging's last reads, before the CTA ends
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int map_2d(CUtensorMap* map, const void* p, int rows, int K, int box_rows) {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess || !f) return 20;
    fn = reinterpret_cast<EncodeTiledFn>(f);
  }
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1u, 1u};
  if (fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 21;
  return 0;
}

template <int NT, int CL>
static int configure() {
  static bool done = false;
  if (!done) {
    if (cudaFuncSetAttribute(rt_gemm<NT, CL>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<NT>::SMEM) != cudaSuccess)
      return 10;
    done = true;
  }
  return 0;
}

template <int NT, int CL>
static void fill_cfg(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, cudaStream_t st) {
  cfg = {};
  cfg.gridDim = dim3(RT * SL);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = Lay<NT>::SMEM;
  cfg.stream = st;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
}

template <int NT, int CL>
static int launch(const void* x, const void* hi, const void* lo, float* out, unsigned long long* tick, int M,
                  cudaStream_t st) {
  if (int rc = configure<NT, CL>()) return rc;
  constexpr int HALF = NT / 2;
  if (M <= HALF || M > NT) return 11;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(hi) | reinterpret_cast<uintptr_t>(lo) |
       reinterpret_cast<uintptr_t>(out)) % 16 || reinterpret_cast<uintptr_t>(tick) % 8) return 14;
  CUtensorMap x0m, x1m, hm, lm;
  if (int rc = map_2d(&x0m, x, HALF, 8192, HALF)) return rc;
  if (int rc = map_2d(&x1m, static_cast<const uint16_t*>(x) + (size_t)HALF * 8192, M - HALF, 8192, M - HALF)) return rc;
  if (int rc = map_2d(&hm, hi, 256, 8192, 64)) return rc;
  if (int rc = map_2d(&lm, lo, 256, 8192, 64)) return rc;
  (void)cudaGetLastError();
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  fill_cfg<NT, CL>(cfg, attr, st);
  if (cudaLaunchKernelEx(&cfg, rt_gemm<NT, CL>, x0m, x1m, hm, lm, out, tick, M) != cudaSuccess) return 12;
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}

template <int NT, int CL>
static int occupancy() {   // max co-resident clusters of this configuration (one wave needs RT * SL / CL)
  if (configure<NT, CL>()) return -10;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  fill_cfg<NT, CL>(cfg, attr, 0);
  int n = -1;
  if (cudaOccupancyMaxActiveClusters(&n, rt_gemm<NT, CL>, &cfg) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  return n;
}
}  // namespace rt4_6127f1d0

extern "C" int rt4_run_6127f1d0(int op, int nt, int cl, const void* x, const void* hi, const void* lo, void* out,
                       void* tick, int M, void* stream) {
  using namespace rt4_6127f1d0;
#define RT2(NT_, CL_)                                                                                                \
  if (nt == NT_ && cl == CL_)                                                                                        \
    return op == 0 ? launch<NT_, CL_>(x, hi, lo, static_cast<float*>(out), static_cast<unsigned long long*>(tick), M,\
                                      static_cast<cudaStream_t>(stream))                                             \
                   : occupancy<NT_, CL_>();
  RT2(64, 8)
  RT2(128, 8)
  RT2(192, 8)
  RT2(256, 8)
  RT2(64, 4)
  RT2(128, 4)
  RT2(192, 4)
  RT2(256, 4)
#undef RT2
  return 99;
}
"""

_RT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int rt4_run_6127f1d0(int, int, int, const void*, const void*, const void*, void*, void*, int, void*);
void rt_launch(torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, torch::Tensor tick, int64_t cl) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && hi.is_contiguous() && lo.is_contiguous() && out.is_contiguous(), "rt layout");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && hi.scalar_type() == torch::kBFloat16 &&
              lo.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kFloat32, "rt dtype");
  TORCH_CHECK(x.size(1) == 8192 && hi.size(0) == 256 && hi.size(1) == 8192 && lo.sizes() == hi.sizes() &&
              out.size(0) == x.size(0) && out.size(1) == 256, "rt shapes");
  TORCH_CHECK(tick.scalar_type() == torch::kInt64 && tick.numel() >= 32, "rt tickets");
  const int M = (int)x.size(0), nt = 64 * ((M + 63) / 64);
  const int rc = rt4_run_6127f1d0(0, nt, (int)cl, x.data_ptr(), hi.data_ptr(), lo.data_ptr(), out.data_ptr(), tick.data_ptr(), M,
                         at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "rt_run rc ", rc);
}
int64_t rt_occupancy(int64_t nt, int64_t cl) {
  return rt4_run_6127f1d0(1, (int)nt, (int)cl, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr);
}
"""


_SK8_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace sk8_760cc672 {

constexpr int kUnit = 1536;   // 12-bit bytes of one unit: 16 rows x k64 (one warp's slice of cw's 6144-B chunk)
constexpr int kMaxRb = 6;     // row-blocks one CTA may touch (checked on the host)
constexpr int kMaxXc = 16;    // activation chunks: K / 64 / 16 <= 16
constexpr int kHead = 4096;   // barriers, escape records and bases, the successor's partial
constexpr int XC = 16;        // k64 blocks per activation box
constexpr uint32_t kSent = 0xFFFFFFFFu;   // a NaN payload no arithmetic produces (computed NaN is 0x7FFFFFFF)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_release(uint32_t bar) {   // this thread's LDS / LDSM reads of a ring slot
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // ordered before the bulk copy that refills it
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&v)[4], uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint32_t lds8(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
__device__ __forceinline__ uint32_t rotr4(uint32_t x) { return __funnelshift_r(x, x, 4); }
__device__ __forceinline__ float4 ld_relaxed4(const float* p) {   // gpu scope, no acquire: data is the flag
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ bool sent4(float4 v) {
  return (__float_as_uint(v.x) == kSent) | (__float_as_uint(v.y) == kSent) | (__float_as_uint(v.z) == kSent) |
         (__float_as_uint(v.w) == kSent);
}

// Work unit = (16-row block, k64 block): one warp's 1536-B slice of cw's 12-bit chunk, stored stage-interleaved
// (prepare: CTA c's stage k = its UPS units [u0 + k UPS, ...) at slot k G + c). CTA c of G owns units
// [c U / G, (c + 1) U / G): equal coded bytes. Every CTA holds >= K / 64 units, so a row-block meets at most two CTAs:
// the successor computes the row-block's tail FIRST and publishes its FP32 partial into slots[successor] with relaxed
// stores; the owner (the head's CTA) finishes it last with that partial, polled with relaxed loads until no element is
// the sentinel, then writes the sentinel back. No fence, release or acquire at gpu scope.
// smem: [0, 1024) barriers | [1024, 2560) escape records [kMaxRb][64] | [2560, 2656) exponent bases [kMaxRb][16] |
// [3072, 3584) the successor's partial | [3712, 3840) pad row (never written) | [kHead, xoff) per-warp partials
// [nrb][NW][128] (e = token * 16 + row) | [xoff, woff) x resident [K / 64][M][128 B], 128B swizzle |
// [woff, ...) weight ring [ST][UPS][1536]
template <int NW, int UPS, int ST>
__global__ void __launch_bounds__(32 * (NW + 2), 1)
sk8_gemm(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wq, const uint8_t* __restrict__ rbase,
         const uint32_t* __restrict__ recs, float* __restrict__ slots, __nv_bfloat16* __restrict__ out, int M, int N,
         int KB, int kbs, int U, uint32_t xoff, uint32_t woff) {
  static_assert(((UPS <= NW && NW % UPS == 0) || UPS % NW == 0) && (UPS & (UPS - 1)) == 0,
                "a stage's units go to min(UPS, NW) distinct warps, UPS / NW each if UPS > NW");
  // parity waits cannot alias only if every warp that reads a slot observes every phase of it
  static_assert(UPS >= NW || ST % (NW / UPS) == 0, "each ring slot is always read by the same warps");
  static_assert(UPS <= XC, "activation chunk: a stage spans at most two");
  static_assert(16 * ST + 16 + 8 * kMaxRb + 8 * kMaxXc <= 1024, "barriers");
  constexpr int W_ST = UPS * kUnit;
  constexpr int NTHR = 32 * (NW + 2);

  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = (raw + 1023u) & ~1023u;
  const uint32_t FULL = sbase, EMPTY = sbase + 8 * ST, METAB = sbase + 16 * ST, SLOTB = METAB + 8, FLUSHB = METAB + 16;
  const uint32_t XB = FLUSHB + 8 * kMaxRb;
  const uint32_t wring = sbase + woff;
  const int wi = __shfl_sync(0xFFFFFFFFu, (int)(threadIdx.x >> 5), 0);
  const int lane = threadIdx.x & 31;
  const int c = blockIdx.x, G = gridDim.x;
  const int u0 = (int)(((uint32_t)c * (uint32_t)U) / (uint32_t)G);   // c U < 2^32 (host check)
  // The stream's first request before anything else: after the L2 flush the code and the parameters are cold, and
  // index math ahead of it delayed it 0.4-0.6 us (agent_sk8.md, runs 5 / 7). Stage 0 always holds UPS units.
  if (wi == NW && lane == 0) {
    mbar_init(FULL, 1);
    mbar_init(METAB, 1);
    mbar_fence_init();
    mbar_expect(FULL, (uint32_t)W_ST);
    bulk_g2s(wring, wq + (size_t)c * W_ST, (uint32_t)W_ST, FULL);
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }

  uint8_t* gbase = smem_raw + (sbase - raw);
  const uint32_t meta = sbase + 1024, mrb = meta + kMaxRb * 256;
  float* scopy = reinterpret_cast<float*>(gbase + 3072);
  float* red = reinterpret_cast<float*>(gbase + kHead);
  const int u1 = (int)(((uint32_t)(c + 1) * (uint32_t)U) / (uint32_t)G);
  const int L = u1 - u0;
  const int rbf = u0 >> kbs, nrb = ((u1 - 1) >> kbs) - rbf + 1;
  const bool pub = (u0 & (KB - 1)) != 0, own = (u1 & (KB - 1)) != 0;   // tail of rbf published / last head owned
  const int nstg = (L + UPS - 1) / UPS;
  const uint32_t xbase = sbase + xoff;
  const CUtensorMap* xm = &xmap;

  auto need_of = [&](int stage) -> uint32_t {   // the activation chunks of a stage's first and last k64 blocks
    const int n = min(UPS, L - stage * UPS), kb0 = (u0 + stage * UPS) & (KB - 1);
    return (1u << (kb0 / XC)) | (1u << (((kb0 + n - 1) & (KB - 1)) / XC));
  };
  auto stage_copy = [&](int stage, int s) {   // lane 0: stage `stage`'s weights into ring slot s
    const int n = min(UPS, L - stage * UPS);
    mbar_expect(FULL + 8 * s, (uint32_t)(n * kUnit));
    bulk_g2s(wring + s * W_ST, wq + ((size_t)stage * G + c) * W_ST, (uint32_t)(n * kUnit), FULL + 8 * s);
  };
  auto chunk_copy = [&](int j) {   // lane 0: x[:, 16 j k64 blocks] as one {64, M, 16} box
    mbar_expect(XB + 8 * j, (uint32_t)(XC * M * 128));
    tma_3d(xbase + j * XC * M * 128, xm, 0, 0, j * XC, XB + 8 * j);
  };
  uint32_t xdone = 0;   // producer: activation chunks issued

  // Consumers start once the barriers exist, not once the first ring is issued. Then the metadata, stage 0's
  // activation chunk(s) and the rest of the first ring, each chunk with the first stage that needs it.
  if (wi == NW) {
    const int nfirst = min(ST, nstg);
    const uint32_t need0 = need_of(0);
    uint32_t first_need = 0;
#pragma unroll 1
    for (int s = 0; s < nfirst; ++s) first_need |= need_of(s);
    if (lane == 0) {
      mbar_expect(METAB, (uint32_t)(nrb * (256 + 16)));   // this CTA's escape records and exponent bases
      bulk_g2s(meta, recs + (size_t)rbf * 64, (uint32_t)(nrb * 256), METAB);
      bulk_g2s(mrb, rbase + (size_t)rbf * 16, (uint32_t)(nrb * 16), METAB);
#pragma unroll 1
      for (int s = 1; s < nfirst; ++s) mbar_init(FULL + 8 * s, 1);
#pragma unroll 1
      for (uint32_t f = first_need; f; f &= f - 1) mbar_init(XB + 8 * (__ffs(f) - 1), 1);
      mbar_fence_init();
#pragma unroll 1
      for (uint32_t f = need0; f; f &= f - 1) chunk_copy(__ffs(f) - 1);
    }
    xdone = need0;
    __syncwarp();
    asm volatile("bar.arrive 1, %0;" :: "r"(NTHR) : "memory");   // the consumers may wait on every first-ring barrier
    if (lane == 0) {
#pragma unroll 1
      for (int s = 1; s < nfirst; ++s) {
        stage_copy(s, s);
#pragma unroll 1
        for (uint32_t f = need_of(s) & ~xdone; f; f &= f - 1) {
          chunk_copy(__ffs(f) - 1);
          xdone |= f & -f;
        }
      }
    }
    xdone = first_need;
    __syncwarp();
    asm volatile("bar.sync 2, 64;" ::: "memory");   // the combiner's barriers (empty slots, slot) exist
  } else if (wi == NW + 1) {   // combiner: the barriers only threads complete
    if (lane == 0) {
#pragma unroll 1
      for (int s = 0; s < ST; ++s) mbar_init(EMPTY + 8 * s, 32 * (UPS < NW ? UPS : NW));
#pragma unroll 1
      for (int r = 0; r < nrb; ++r) {
        const int n = min((rbf + r + 1) * KB, u1) - max((rbf + r) * KB, u0);
        mbar_init(FLUSHB + 8 * r, 32 * min(n, NW));
      }
      mbar_init(SLOTB, 32);
    }
    __syncwarp();
    asm volatile("bar.arrive 1, %0;" :: "r"(NTHR) : "memory");
    asm volatile("bar.arrive 2, 64;" ::: "memory");
  } else {
    asm volatile("bar.sync 1, %0;" :: "r"(NTHR) : "memory");
  }

  if (wi < NW) {   // consumer warp: units wi, wi + NW, ... of this CTA's range (cw's mma.sync path per unit)
    float acc[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;
    mbar_wait(METAB, 0);
    int i = wi;
    int rbl = ((u0 + i) >> kbs) - rbf;
    int kb = u0 + i - (rbf + rbl) * KB;
    uint32_t rec0, rec1, BB;
    int rk0, rk1;
    auto load_meta = [&](int r) {
      rec0 = lds32(meta + r * 256 + lane * 4);
      rec1 = lds32(meta + r * 256 + 128 + lane * 4);
      const uint32_t bg = lds8(mrb + r * 16 + (lane >> 2)), bg8 = lds8(mrb + r * 16 + (lane >> 2) + 8);
      BB = bg | (bg << 8) | (bg8 << 16) | (bg8 << 24);
      rk0 = (int)(rec0 >> 24);
      rk1 = (int)(rec1 >> 24);
    };
    auto flush = [&](int r) {   // this warp's 16 x 8 partial of row-block r, chains summed in cw's order
      float* dst = red + (r * NW + wi) * 128;
      const int g = lane >> 2, t2 = 2 * (lane & 3);
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[q] = acc[0][q];
#pragma unroll
        for (int cc = 1; cc < 4; ++cc) v[q] += acc[cc][q];
      }
      dst[t2 * 16 + g] = v[0];
      dst[(t2 + 1) * 16 + g] = v[1];
      dst[t2 * 16 + g + 8] = v[2];
      dst[(t2 + 1) * 16 + g + 8] = v[3];
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) acc[q][cc] = 0.f;
      mbar_release(FLUSHB + 8 * r);   // the fence is not needed here (no async write follows); it keeps the proxy audit exact
    };
    load_meta(rbl);
    bool dirty = false;
    uint32_t adj[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) adj[q] = 0u;
    const uint32_t wlane = (uint32_t)(lane * 16);
    const uint32_t q0 = (uint32_t)(lane >> 3), r7 = (uint32_t)(lane & 7);
    // Token rows r7 >= M feed only output columns that are never stored or published. Their ldmatrix rows read a
    // 128-B pad row nothing writes: past the slab they would read the next chunk or the weight ring while a copy fills
    // it (racecheck, run 10: UBLKCP vs these LDSM). The pad's values stay garbage in discarded columns.
    const bool live = r7 < (uint32_t)M;
    const uint32_t pad = sbase + 3712;
    int jl = -1;
#pragma unroll 1
    while (true) {
      const int stage = i / UPS, s = stage % ST, p = i % UPS;
      mbar_wait(FULL + 8 * s, (uint32_t)((stage / ST) & 1));
      const int j = kb / XC;
      if (j != jl) {
        mbar_wait(XB + 8 * j, 0);
        jl = j;
      }
      const uint32_t R = (uint32_t)(kb * M) + r7;   // packed rows; 128B swizzle by address bits [7:9]
      const uint32_t xr = live ? xbase + R * 128 : pad, sw = R & 7;
      const uint32_t wb = wring + s * W_ST + p * kUnit + wlane;
      uint32_t la[4], lb[4], nb[4], B0[4], B1[4];
      lds128(la, wb);
      lds128(lb, wb + 512);
      lds128(nb, wb + 1024);
      ldsm4(B0, xr + ((q0 ^ sw) << 4));
      ldsm4(B1, xr + (((4 + q0) ^ sw) << 4));
      const bool hit = __any_sync(0xFFFFFFFFu, (rk0 == kb) | (rk1 == kb));
      if (hit | dirty) {   // escapes of this unit (rare): records -> additive hi-byte corrections (cw's code)
#pragma unroll
        for (int q = 0; q < 8; ++q) adj[q] = 0u;
        uint32_t m0 = __ballot_sync(0xFFFFFFFFu, rk0 == kb), m1 = __ballot_sync(0xFFFFFFFFu, rk1 == kb);
        while (m0 | m1) {
          const bool first = m0 != 0u;
          const int src = __ffs(first ? m0 : m1) - 1;
          const uint32_t r = __shfl_sync(0xFFFFFFFFu, first ? rec0 : rec1, src);
          if (first) m0 &= m0 - 1u; else m1 &= m1 - 1u;
          const uint32_t sh = 8u * ((r >> 14) & 3u), q = (r >> 16) & 7u;
          const uint32_t add = (lane == (int)((r >> 19) & 31u)) ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << sh) : 0u;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) adj[qq] += (q == (uint32_t)qq) ? add : 0u;
        }
      }
      dirty = hit;
      uint32_t a[16];
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const uint32_t n = nb[s4];
        const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
        const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
        const uint32_t l0 = s4 < 2 ? la[2 * (s4 & 1)] : lb[2 * (s4 & 1)];
        const uint32_t l1 = s4 < 2 ? la[2 * (s4 & 1) + 1] : lb[2 * (s4 & 1) + 1];
        a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
        a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
        a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
        a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
      }
      mma16816(acc[0], a + 0, B0[0], B0[1]);
      mma16816(acc[1], a + 4, B0[2], B0[3]);
      mma16816(acc[2], a + 8, B1[0], B1[1]);
      mma16816(acc[3], a + 12, B1[2], B1[3]);
      // a warp releases a slot after its last unit in it, and only slots the producer refills
      if (stage + ST < nstg && (i + NW) / UPS != stage) mbar_release(EMPTY + 8 * s);
      i += NW;
      kb += NW;
      if (i >= L) break;
      if (kb >= KB) {   // the next unit is in the next row-block (NW <= KB: one step at most)
        flush(rbl);
        kb -= KB;
        ++rbl;
        load_meta(rbl);
      }
    }
    flush(rbl);
  } else if (wi == NW) {   // producer: refills, then the successor's partial
    if (lane == 0) {
#pragma unroll 1
      for (int stage = ST; stage < nstg; ++stage) {
        const int s = stage % ST;
        mbar_wait(EMPTY + 8 * s, (uint32_t)(((stage / ST) - 1) & 1));
        // chunks this stage needs first: their barriers are initialized before the full-barrier arrive, whose
        // release a consumer acquires before it waits on them
        const uint32_t fresh = need_of(stage) & ~xdone;
        if (fresh) {
#pragma unroll 1
          for (uint32_t f = fresh; f; f &= f - 1) mbar_init(XB + 8 * (__ffs(f) - 1), 1);
          mbar_fence_init();
        }
        stage_copy(stage, s);
#pragma unroll 1
        for (uint32_t f = fresh; f; f &= f - 1) chunk_copy(__ffs(f) - 1);
        xdone |= fresh;
      }
    }
    __syncwarp();
    if (own) {   // the successor's partial: poll, keep it in shared memory, put the sentinel back for the next call
      uint32_t polls = 0;
      if ((lane >> 2) < M) {
        float* sp = slots + (size_t)(c + 1) * 128 + 4 * lane;
        float4 v = ld_relaxed4(sp);
        while (sent4(v)) {
          if (++polls > (1u << 26)) __trap();   // never in a correct launch: a hang becomes an error
          __nanosleep(64);
          v = ld_relaxed4(sp);
        }
        *reinterpret_cast<float4*>(scopy + 4 * lane) = v;
        const float sf = __uint_as_float(kSent);
        st_relaxed4(sp, make_float4(sf, sf, sf, sf));
      }
      mbar_arrive(SLOTB);
    }
  } else {   // combiner: each row-block in order, summed over the warps that touched it
    const int tok = lane >> 2;
#pragma unroll 1
    for (int r = 0; r < nrb; ++r) {
      const int lo = max((rbf + r) * KB, u0) - u0, hi = min((rbf + r + 1) * KB, u1) - u0;
      const int nw = min(hi - lo, NW);
      mbar_wait(FLUSHB + 8 * r, 0);
      float4 pv[NW];   // every warp's slot loaded at once (independent LDS), summed in warp order lo, lo + 1, ...
#pragma unroll
      for (int t = 0; t < NW; ++t)
        pv[t] = *reinterpret_cast<const float4*>(red + (r * NW + ((lo + t) & (NW - 1))) * 128 + 4 * lane);
      float4 v = pv[0];
#pragma unroll
      for (int t = 1; t < NW; ++t)
        if (t < nw) {
          v.x += pv[t].x;
          v.y += pv[t].y;
          v.z += pv[t].z;
          v.w += pv[t].w;
        }
      if (r == 0 && pub) {   // the tail of a row-block the predecessor owns: publish now, early
        if (tok < M) st_relaxed4(slots + (size_t)c * 128 + 4 * lane, v);
        continue;
      }
      if (r == nrb - 1 && own) {   // the head of a row-block whose tail the successor published
        mbar_wait(SLOTB, 0);
        const float4 o = *reinterpret_cast<const float4*>(scopy + 4 * lane);
        v.x += o.x;
        v.y += o.y;
        v.z += o.z;
        v.w += o.w;
      }
      if (tok < M) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(out + (size_t)tok * N + (rbf + r) * 16 + 4 * (lane & 3)) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
      }
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int encode_x(CUtensorMap* map, const void* x, int M, int K) {   // {64, M, K / 64}: rows exactly M (no zero
  static EncodeTiledFn fn = nullptr;                                    // fill), boxes of 16 k64 blocks
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess || !f) return 20;
    fn = reinterpret_cast<EncodeTiledFn>(f);
  }
  const cuuint64_t dims[3] = {64u, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  const cuuint32_t box[3] = {64u, (cuuint32_t)M, (cuuint32_t)XC};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  if (fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 21;
  return 0;
}

template <int NW, int UPS, int ST>
int launch(const void* x, const void* wq, const void* rbase, const void* recs, void* slots, void* out, int M, int N,
           int K, int G, cudaStream_t st) {
  auto kern = sk8_gemm<NW, UPS, ST>;
  static bool configured = false;
  if (!configured) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448) != cudaSuccess) return 10;
    configured = true;
  }
  const int KB = K / 64;
  if (M < 1 || M > 8 || N % 16 || K % 64 || KB > 254 || KB < NW || KB % XC || KB / XC > kMaxXc || (KB & (KB - 1)))
    return 11;
  const long long U = (long long)(N / 16) * KB;
  if (G < 1 || U / G < KB) return 15;   // every CTA holds >= KB units: a row-block meets at most two CTAs
  if (U * (G + 1) >= (1ll << 32)) return 19;   // the kernel's 32-bit c * U
  int nrbmax = 0;   // row-blocks per CTA, exactly: the per-warp partials are sized by it
  for (int c = 0; c < G; ++c) {
    const long long a = c * U / G, b = (c + 1) * U / G;
    nrbmax = max(nrbmax, (int)((b - 1) / KB - a / KB + 1));
  }
  if (nrbmax > kMaxRb) return 16;
  int kbs = 0;
  while ((1 << kbs) < KB) ++kbs;
  const uint32_t xoff = (uint32_t)(kHead + nrbmax * NW * 512), woff = xoff + (uint32_t)(KB * M * 128);
  long long smem = 1024 + (long long)woff + (long long)ST * UPS * kUnit;
  if (smem > 232448) return 18;
  if (smem < 118784) smem = 118784;   // one CTA per SM: the grid is one wave on distinct SMs
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wq) | reinterpret_cast<uintptr_t>(out) |
       reinterpret_cast<uintptr_t>(rbase) | reinterpret_cast<uintptr_t>(recs) | reinterpret_cast<uintptr_t>(slots)) % 16)
    return 14;
  CUtensorMap map;
  if (int rc = encode_x(&map, x, M, K)) return rc;
  (void)cudaGetLastError();
  kern<<<G, 32 * (NW + 2), (size_t)smem, st>>>(map, static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(rbase),
                                               static_cast<const uint32_t*>(recs), static_cast<float*>(slots),
                                               static_cast<__nv_bfloat16*>(out), M, N, KB, kbs, (int)U, xoff, woff);
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}
}  // namespace NS

extern "C" int sk8_run_760cc672(int nw, int ups, int st, const void* x, const void* wq, const void* rbase, const void* recs,
                             void* slots, void* out, int M, int N, int K, int G, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
#define SK(NW_, UPS_, ST_)                       \
  if (nw == NW_ && ups == UPS_ && st == ST_)     \
    return sk8_760cc672::launch<NW_, UPS_, ST_>(x, wq, rbase, recs, slots, out, M, N, K, G, s);
  SK(16, 16, 3)
#undef SK
  return 99;
}
"""

_SK8_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int sk8_run_760cc672(int, int, int, const void*, const void*, const void*, const void*, void*, void*, int, int,
                             int, int, void*);
void sk8_launch(int64_t nw, int64_t ups, int64_t st, torch::Tensor x, torch::Tensor wq, torch::Tensor rbase,
                torch::Tensor recs, torch::Tensor slots, torch::Tensor out, int64_t grid) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && out.is_contiguous() && wq.is_contiguous(), "sk8 layout");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16, "sk8 dtype");
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(out.size(0) == M && wq.numel() >= (int64_t)(N / 16) * (K / 64) * 1536 && rbase.numel() >= N &&
              recs.numel() >= (int64_t)(N / 16) * 64, "sk8 encoded weights");
  TORCH_CHECK(slots.scalar_type() == torch::kFloat32 && slots.numel() >= grid * 128, "sk8 slots");
  const int rc = sk8_run_760cc672((int)nw, (int)ups, (int)st, x.data_ptr(), wq.data_ptr(), rbase.data_ptr(),
                               recs.data_ptr(), slots.data_ptr(), out.data_ptr(), M, N, K, (int)grid,
                               at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "sk8_run rc ", rc);
}
"""


_W12_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace w12l_acf43603 {

constexpr int kChunk = 6144;   // cw: 12-bit bytes per (64-row tile, k64 block)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_release(uint32_t bar) {   // this thread's LDS reads of the slot
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // ordered before the bulk copy that refills it
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {   // non-blocking (acquire), this thread's view
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&v)[4], uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
__device__ __forceinline__ uint32_t rotr4(uint32_t x) { return __funnelshift_r(x, x, 4); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory");
}
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0, laneid = 0;
  asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %2;\n @px mov.s32 %1, 1;\n mov.s32 %0, rx;\n}\n"
               : "+r"(laneid), "+r"(pred) : "r"(0xFFFFFFFFu));
  return pred != 0;
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async4(uint32_t addr, float a, float b, float c, float d, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ long long clk_dep(uint32_t v) {   // %clock64 once v has arrived (predicated on a test of v)
  long long t = 0;
  asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0x9E3779B9;\n @p mov.u64 %0, %%clock64;\n}" : "+l"(t) : "r"(v));
  return t;
}
__device__ __forceinline__ long long gtimer() {
  long long g;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
  return g;
}

template <int MT> struct Rs;   // RS wgmma m64 n MT k16, A (16 rows of this warp) from registers, B = tokens
template <int MT> struct Ss;   // SS wgmma (MODE 6 diagnostic only)
template <> struct Rs<128> {
  static __device__ __forceinline__ void run(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
  }
};

template <int MT, int NWG, int CS, int ST, int MODE, int TR, int KGR, int SPLIT, int OPT>
__global__ void __launch_bounds__(128 * NWG + ((OPT & 768) ? 64 : 32), 1)
w12_gemm(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wq, const uint8_t* __restrict__ rbase,
         const uint32_t* __restrict__ recs, __nv_bfloat16* __restrict__ out, int M, int N, int K,
         long long* __restrict__ trace, float* __restrict__ scratch, unsigned long long* __restrict__ tick) {
  // SPLIT = 0: warpgroup g owns rows 64 g .. of a 64 NWG-row tile and consumes every stage.
  // SPLIT = 1: a 64-row tile; the NWG = 2 warpgroups consume alternate stages (each a full 64-row accumulator) and
  //            add their partials in shared memory at the end (warpgroup g keeps token tiles j with (j / CS) % 2 == g).
  // KGR = KG + 10 ROLE. ROLE (KG > 1, research): 0 = ticket taken after the entry barrier, 1 = ticket taken before the
  // first copy, 2 = fixed roles (the odd cluster group publishes; assumes co-residency).
  // EF (KGR / 100): the weight copies carry an L2::evict_first policy, so the re-read token slabs (and KG's scratch,
  // prefetched into L2 at entry) stay in L2 behind the 50 MB stream.
  constexpr int KG = KGR % 10, ROLE = (KGR / 10) % 10, EF = KGR / 100;
  // OPT (w12b): 1 = A3 (three A register sets, decode two groups ahead, wait_group 2); 2 = NOESC (diagnostic: escapes
  // ignored, wrong values where they occur); 4 = NOFENCE (diagnostic: slot release without the proxy fence);
  // 8 = EPF (no proxy fence before the staging writes into the drained ring: its last async-proxy accesses completed
  // before them, by the full-barrier waits and wgmma.wait_group 0); 16 = EPI (no proxy fence after the inbox reads: the
  // inbox is never rewritten within a launch; the proxy audit cannot tell it from a ring and flags it).
  constexpr bool A3 = (OPT & 1) != 0, NOESC = (OPT & 2) != 0, NOFENCE = (OPT & 4) != 0, EPF = (OPT & 8) != 0;
  constexpr bool EPI = (OPT & 16) != 0;
  // 32 = CMP (compact epilogue, CS 2 only): the rank's peer-owned and owned token tiles are picked by selects from
  // compile-time accumulator indices, one mapa base with constant offsets, one staging copy: about half the
  // post-mainloop code of the per-tile branches (tests whether instruction fetch behind the stream costs the tail).
  constexpr bool CMP = (OPT & 32) != 0;
  // 64 = PLE (per-lane escapes): `recs` holds each lane's own escape records of this CTA's K part, LMAX per lane, sorted
  // by k block ([part][N / 16 warps][LMAX][32 lanes], 0xFF000000 = none; prepare() refuses weights with more). A lane
  // whose next record names this k block builds its hi-byte corrections alone (divergent, rare: no vote, ballot or
  // shuffle), before the full-barrier wait, so the work overlaps the landing and the LDS latency.
  constexpr bool PLE = (OPT & 64) != 0;
  // 2048 = PLB (with PLE): the lane's first pending record is applied branch-free by selects every block; only a second
  // record of the same block takes the divergent loop
  constexpr bool PLB = (OPT & 2048) != 0;
  // 4096 = PLL (with PLE): block step + 1's corrections (step + 2 under SPLIT: the warpgroup's next block) are built
  // right after block step's wgmmas are issued, in the shadow of the wgmma wait, not between the full-barrier wait and
  // the next issue (run 6: each instruction there costs the mainloop ~4 cycles a stage)
  constexpr bool PLL = (OPT & 4096) != 0;
  // 8192 = BST: the staged BF16 rows of each owned token leave by one bulk copy (TMA, shared -> global) per token,
  // issued by one thread each, instead of 16-B thread stores (the staging writes are fenced to the async proxy first)
  constexpr bool BST = (OPT & 8192) != 0;
  static_assert(!PLL || PLE, "PLL: per-lane records");
  // w12l (paradigm-98's narrow-loop mechanism: a block's code-word LDS issued while a wgmma group reads its B operand
  // from shared memory queues behind those reads, and the decode waits for it):
  // 32768 = LB2: the code words of two consecutive blocks of this warpgroup are loaded in one burst after both full
  //         barriers, so the second block's decode does not wait for an LDS;
  // 65536 = LA: one block ahead: block i + 1's code words are loaded before block i's group is issued (behind the
  //         group in flight before it, which has finished by the time block i + 1 decodes);
  // 131072 = LW (TR builds): per-block clocks of warpgroup thread 0 into tr[20..29]: full-barrier wait, code-word wait
  //         (from ready-to-load / dec entry to the words' arrival), decode + issue, group wait + release, blocks.
  constexpr bool LB2 = (OPT & 32768) != 0, LA = (OPT & 65536) != 0, LWB = (OPT & 131072) != 0;
  static_assert(!(LB2 && LA), "one code-word schedule");
  static_assert(!LWB || TR, "LW: stamped builds");
  // 262144, 524288: copy tags, no effect (separate instances of one config, to average code placement in A/B timing)
  // 1048576 = LS (SPLIT): the warpgroup's next block's code words are loaded right after this block's group is issued,
  //   behind this group's own B reads (wait_group 0 waits for them anyway), but only if that block has already landed
  //   (a non-blocking test agreed by the whole warp); otherwise after this block's slot is released, as production
  //   does. Unlike LA, a slot is never held waiting for a later landing.
  constexpr bool LS = (OPT & 1048576) != 0;
  static_assert(!LS || (SPLIT && !LB2 && !LA), "LS: SPLIT, one code-word schedule");
  constexpr int LMAX = 6;
  // 128 = STSM (with CMP): the BF16 staging by 4 stmatrix.x4.trans per thread instead of 32 2-byte stores.
  constexpr bool STSM = (OPT & 128) != 0;
  static_assert(!STSM || CMP, "STSM: compact epilogue only");
  // 256 = SR (split rings): weights in their own ring of NWR = (OPT >> 12) & 15 slots, released right after each
  // thread's LDS (+ proxy fence), so a consumer's decode / escape / MMA time no longer holds a weight slot; tokens in
  // an ST-slot ring released when the wgmma group that read it has completed (wgmma reads only: no proxy fence). Two
  // producer warps, one per ring.
  constexpr bool SR = (OPT & 256) != 0;
  constexpr int NWR = SR ? ((OPT >> 12) & 15) : ST;
  static_assert(!SR || (MODE == 0 && KG == 1 && NWR >= 2), "SR: the GEMM, no global combine");
  // 512 = EFX (escape fix-up off the mainloop): the decoder ignores escapes (an escaped weight decodes as w_c, its row
  // base with the stored low byte); a helper warp copies, while each token slab is resident, the x columns this CTA's
  // escapes need into `bcorr` (one 256-B row per distinct k, NEMAX of them), and after the mainloop each quad of lanes
  // adds delta x (delta = w - w_c in FP32, exact whenever w_c + delta represents w) into the accumulators of the escape's
  // row, before the K-split exchange. `recs` is then the per-CTA table (efx_tables): NEMAX helper entries
  // (kb << 8 | k % 64) and per (warp, quad) QMAX (info, delta) pairs. 1024: NEMAX 96 instead of 64.
  constexpr bool EFX = (OPT & 512) != 0;
  constexpr int NEMAX = (OPT & 1024) ? 96 : 64, QMAX = 8, NWV = SPLIT ? 4 : 4 * NWG;
  constexpr int TABW = NEMAX + NWV * 8 * QMAX * 2;   // int32 per CTA
  static_assert(!EFX || (!PLE && !SR && MODE == 0 && KG == 1 && !NOESC), "EFX: the GEMM with the in-loop escapes off");
  static_assert(!(LB2 || LA || LS) || (MODE == 0 && !SR && !EFX && !(OPT & 1) && PLE), "LB2 / LA / LS: the production paths");
  static_assert(!CMP || (CS == 2 && !SPLIT && KG == 1), "CMP: cluster pairs, one warpgroup per 64 rows, no KG");
  static_assert(!A3 || !SPLIT, "A3: every warpgroup consumes every stage");
  static_assert(!SPLIT || (NWG == 2 && KG == 1), "SPLIT: two warpgroups, no global combine");
  constexpr int NACC = MT / 2;
  constexpr int X_ST = MT * 128;
  constexpr int NCH = SPLIT ? 1 : NWG;        // 64-row chunks per stage
  constexpr int W_ST = NCH * kChunk;
  constexpr int R = 64 * NCH;                 // rows per CTA
  constexpr int NG = SPLIT ? 1 : NWG;         // warpgroup index space of the exchange slots
  constexpr int NJ = MT / 8;                  // n8 token tiles
  constexpr int JJ = (NJ + CS - 1) / CS;      // token tiles a rank owns (at most)
  constexpr int NCT = 128 * NWG;              // consumer threads
  constexpr int ECNT = SPLIT ? 128 : NCT;     // threads that release one slot
  constexpr int PR = R + 8;                   // staging pitch (bf16)
  constexpr int XOFF = SPLIT ? NJ * 2048 : 0; // SPLIT's exchange buffer precedes the staging
  static_assert(XOFF + MT * PR * 2 <= ST * X_ST + NWR * W_ST, "the exchange and the staging fit the drained ring");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = (raw + 1023u) & ~1023u;
  uint8_t* gbase = smem_raw + (sbase - raw);
  const uint32_t bars = sbase;                // full[s] at 8 s, empty[s] at 8 (ST + s), inbox at 8 (2 ST)
  // SR: token full / empty at 8 s / 8 (ST + s) as above; weight full / empty at 8 (2 ST + s) / 8 (2 ST + NWR + s)
  constexpr int NB = SR ? 2 * ST + 2 * NWR : 2 * ST;
  const uint32_t wfull = bars + 8 * (2 * ST), wempty = bars + 8 * (2 * ST + NWR);
  const uint32_t xring = sbase + 1024;
  const uint32_t wring = xring + ST * X_ST;
  const uint32_t inbox = wring + NWR * W_ST;
  constexpr int INB = CS > 1 ? (CS - 1) * NG * JJ * 128 * 16 : 0;
  const uint32_t bcorr = inbox + INB;               // EFX: NEMAX x 256 B of x columns
  const uint32_t apply = bcorr + NEMAX * 256;       // EFX: NWV x 8 quads x QMAX x 8 B
  const uint32_t inbar = bars + 8 * NB;
  const uint32_t tkbar = bars + 8 * (NB + 1);   // KG > 1: the ticket is in smem
  const uint32_t zero = bars + 8 * (NB + 2);    // a shared 0 (the accumulator laundering below)
  const uint32_t tkval = bars + 8 * (NB + 3);
  static_assert(8 * (NB + 4) <= 1024, "barriers");

  const int wi = __shfl_sync(0xFFFFFFFFu, (int)(threadIdx.x >> 5), 0);
  const int tid = threadIdx.x, lane = tid & 31;
  constexpr int P = KG * CS;   // K parts per tile: KG cluster groups (combined through global memory) x CS ranks
  const int tile = blockIdx.x / P;
  const int rank = CS > 1 ? (int)(blockIdx.x % CS) : 0;
  const int part = (int)(blockIdx.x % P);
  const int KU = K >> 7;   // K is split in units of two k64 blocks: every part's block count is even (no loop tail)
  const int kb_lo = 2 * ((part * KU) / P), nst = 2 * (((part + 1) * KU) / P) - kb_lo;
  // MODE 7: weights only; MODE 8: tokens only (stream diagnostics, consumers as in MODE 1)
  const uint32_t sbytes = (uint32_t)((MODE == 8 ? 0 : W_ST) + (MODE == 7 ? 0 : M * 128));
  long long* tr = TR ? trace + 32 * blockIdx.x : nullptr;   // 32 stamps per CTA
  uint64_t pol = 0;
  if constexpr (EF != 0) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  auto issue = [&](int step, int s) {
    mbar_expect(bars + 8 * s, sbytes);
    if constexpr (MODE == 8) {
    } else if constexpr (EF != 0)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(wring + s * W_ST), "l"(wq + ((size_t)step * gridDim.x + blockIdx.x) * W_ST), "r"((uint32_t)W_ST),
                      "r"(bars + 8 * s), "l"(pol) : "memory");
    else
      bulk_g2s(wring + s * W_ST, wq + ((size_t)step * gridDim.x + blockIdx.x) * W_ST, W_ST, bars + 8 * s);
    if constexpr (MODE != 7) tma_3d(xring + s * X_ST, &xmap, 0, 0, kb_lo + step, bars + 8 * s);
  };

  auto issue_w = [&](int step, int s) {
    mbar_expect(wfull + 8 * s, (uint32_t)W_ST);
    bulk_g2s(wring + s * W_ST, wq + ((size_t)step * gridDim.x + blockIdx.x) * W_ST, W_ST, wfull + 8 * s);
  };
  auto issue_x = [&](int step, int s) {
    mbar_expect(bars + 8 * s, (uint32_t)(M * 128));
    tma_3d(xring + s * X_ST, &xmap, 0, 0, kb_lo + step, bars + 8 * s);
  };

  // EFX helper: its column list and the apply table are requested now (loads do not block the CTA barrier below);
  // the column list is first used at stage 0, the apply table is stored to shared memory after the last stage
  constexpr int NAV = EFX ? NWV * 8 * QMAX * 2 / 4 / 32 : 1;   // uint4 per lane
  uint32_t he[EFX ? NEMAX / 32 : 1];
  uint4 av[NAV];
  if (EFX && wi == 4 * NWG + 1) {
    const uint32_t* tb = recs + (size_t)blockIdx.x * TABW;
#pragma unroll
    for (int i = 0; i < (EFX ? NEMAX / 32 : 1); ++i) he[i] = tb[32 * i + lane];
#pragma unroll
    for (int i = 0; i < NAV; ++i) av[i] = reinterpret_cast<const uint4*>(tb + NEMAX)[32 * i + lane];
  }
  unsigned long long tk_first = 0;
  if (SR && wi == 4 * NWG + 1) {   // SR: the token producer's prologue
    if (elect_one()) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
#pragma unroll 1
      for (int s = 0; s < ST && s < nst; ++s) {
        mbar_init(bars + 8 * s, 1);
        fence_init();
        issue_x(s, s);
      }
#pragma unroll 1
      for (int s = 0; s < ST; ++s) mbar_init(bars + 8 * (ST + s), ECNT);
    }
    __syncwarp();
  }
  if (wi == 4 * NWG) {
    if constexpr (KG > 1 && ROLE == 1) {   // the ticket is this CTA's first memory request
      if (lane == 1) tk_first = atomicAdd(tick + tile * CS + rank, 1ull);
      __syncwarp();
    }
    if (elect_one()) {
      if constexpr (TR != 0) {
        tr[0] = gtimer();
        tr[1] = clock64();
      }
      if constexpr (!SR) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
      if constexpr (CS > 1) mbar_init(inbar, 1);   // published by the first fence below
      if constexpr (KG > 1 && ROLE != 2) mbar_init(tkbar, 1);
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(zero), "r"(0u) : "memory");
      if constexpr (SR) {
#pragma unroll 1
        for (int s = 0; s < NWR && s < nst; ++s) {
          mbar_init(wfull + 8 * s, 1);
          fence_init();
          issue_w(s, s);
        }
#pragma unroll 1
        for (int s = 0; s < NWR; ++s) mbar_init(wempty + 8 * s, ECNT);
      } else {
#pragma unroll 1
        for (int s = 0; s < ST && s < nst; ++s) {   // init + fence per stage: the first copy leaves sooner (cw)
          mbar_init(bars + 8 * s, 1);
          fence_init();
          issue(s, s);
        }
#pragma unroll 1
        for (int s = 0; s < ST; ++s) mbar_init(bars + 8 * (ST + s), ECNT + (EFX ? 1 : 0));
      }
      if constexpr (CS > 1) {   // my owned live token tiles, from each of the CS - 1 peers (NG fragments each)
        int own = 0;
#pragma unroll
        for (int j = 0; j < NJ; ++j) own += (j % CS == rank) && (8 * j < M);
        mbar_expect(inbar, (uint32_t)((CS - 1) * NG * own * 128 * 16));
      }
    }
    __syncwarp();
  }
  if constexpr (CS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const int w4 = wi & 3, g = wi >> 2;
  uint32_t BB = 0, rec0 = 0xFF000000u, rec1 = 0xFF000000u;
  uint32_t lr[PLE ? LMAX : 1];
#pragma unroll
  for (int i = 0; i < (PLE ? LMAX : 1); ++i) lr[i] = 0xFF000000u;
  if (wi < 4 * NWG) {
    const int t64 = SPLIT ? tile : tile * NWG + g;
    const int row = t64 * 64 + w4 * 16 + (lane >> 2);
    const uint32_t bg = rbase[row], bg8 = rbase[row + 8];
    BB = bg | (bg << 8) | (bg8 << 16) | (bg8 << 24);
    if constexpr (PLE) {
      const uint32_t* rp = recs + ((size_t)part * (N / 16) + t64 * 4 + w4) * (LMAX * 32) + lane;
#pragma unroll
      for (int i = 0; i < LMAX; ++i) lr[i] = rp[i * 32];
    } else {
      const uint32_t* rp = recs + (size_t)(t64 * 4 + w4) * 64;
      rec0 = rp[lane];
      rec1 = rp[32 + lane];
    }
  }
  __syncthreads();

  if (EFX && wi == 4 * NWG + 1) {   // EFX helper: copy the escape columns of each landed token slab
#pragma unroll 1
    for (int step = 0; step < nst; ++step) {
      const int s = step % ST;
      mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));
      const uint32_t kbu = (uint32_t)(kb_lo + step);
      bool copied = false;
#pragma unroll
      for (int i = 0; i < NEMAX / 32; ++i) {
        uint32_t m = __ballot_sync(0xFFFFFFFFu, (he[i] >> 8) == kbu);
        while (m) {
          const int b = __ffs(m) - 1;
          m &= m - 1u;
          const uint32_t kk2 = (__shfl_sync(0xFFFFFFFFu, he[i], b) & 0xFFu) * 2u;   // byte of k within the 128-B row
          const uint32_t dst = bcorr + (uint32_t)(32 * i + b) * 256u;
#pragma unroll
          for (int tt = 0; tt < 4; ++tt) {
            const uint32_t tok = (uint32_t)(lane + 32 * tt);
            if ((int)tok < M) {
              const uint32_t off = tok * 128u + ((((kk2 >> 4) ^ (tok & 7u)) << 4) | (kk2 & 15u));
              uint16_t v;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xring + s * X_ST + off) : "memory");
              asm volatile("st.shared.u16 [%0], %1;" :: "r"(dst + tok * 2u), "h"(v) : "memory");
            }
          }
          copied = true;
        }
      }
      if (copied) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // my reads of the slot, before its refill
      __syncwarp();
      if (step + ST < nst && lane == 0) mbar_arrive(bars + 8 * (ST + s));
    }
#pragma unroll
    for (int i = 0; i < NAV; ++i)
      asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                   :: "r"(apply + 16 * (32 * i + lane)), "r"(av[i].x), "r"(av[i].y), "r"(av[i].z), "r"(av[i].w) : "memory");
    asm volatile("bar.arrive 5, %0;" :: "r"(NCT + 32) : "memory");   // the columns and the apply table are in place
    return;
  }
  if (SR && wi == 4 * NWG + 1) {   // SR: token producer
    if (elect_one()) {
#pragma unroll 1
      for (int step = ST; step < nst; ++step) {
        const int s = step % ST;
        mbar_wait(bars + 8 * (ST + s), ((step / ST) - 1) & 1);
        issue_x(step, s);
      }
    }
    return;
  }
  if (wi == 4 * NWG) {   // producer: refill each slot once every consumer thread released it
    const bool leader = elect_one();
    if constexpr (KG > 1 && ROLE == 0) {   // another lane takes the ticket: an even ticket publishes, an odd one combines
      const uint32_t lm = __ballot_sync(0xFFFFFFFFu, leader);
      if (lane == ((__ffs(lm)) & 31)) {
        const unsigned long long tk = atomicAdd(tick + tile * CS + rank, 1ull);
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(tkval), "l"(tk) : "memory");
        mbar_arrive(tkbar);
      }
    }
    if constexpr (KG > 1 && ROLE == 1) {   // the whole warp waits for it (before the first refill is due)
      if (lane == 1) {
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(tkval), "l"(tk_first) : "memory");
        mbar_arrive(tkbar);
      }
      __syncwarp();
    }
    if (MODE == 5 || MODE == 6) return;   // MMA-only diagnostics: no refills
    // KG with EF: stage the pair's scratch into L2 with real reads (prefetch instructions barely stage: stagemech.py),
    // one 4-B read per 32-B sector, issued now and consumed after the refill loop, so the end-of-kernel publish and
    // poll hit L2 instead of queueing behind the weight stream in DRAM (run 7: +4.4 us). The evict_first weights keep
    // the lines resident.
    constexpr int NSEC = (KG > 1 && EF != 0) ? JJ * NWG * 128 * 16 / 32 / 32 : 1;   // sectors per lane
    uint32_t stv[NSEC];
    if constexpr (KG > 1 && EF != 0) {
      const char* sb = reinterpret_cast<const char*>(scratch + (size_t)(tile * CS + rank) * (JJ * NWG * 128 * 4));
#pragma unroll
      for (int i = 0; i < NSEC; ++i)
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(stv[i]) : "l"(sb + (size_t)(i * 32 + lane) * 32) : "memory");
    }
    if (leader) {
      if constexpr (SR) {
#pragma unroll 1
        for (int step = NWR; step < nst; ++step) {
          const int s = step % NWR;
          mbar_wait(wempty + 8 * s, ((step / NWR) - 1) & 1);
          issue_w(step, s);
        }
      } else {
#pragma unroll 1
        for (int step = ST; step < nst; ++step) {
          const int s = step % ST;
          mbar_wait(bars + 8 * (ST + s), ((step / ST) - 1) & 1);
          issue(step, s);
        }
      }
    }
    if constexpr (KG > 1 && EF != 0) {   // keep the staging reads (a never-true store consumes them)
      uint32_t o = 0;
#pragma unroll
      for (int i = 0; i < NSEC; ++i) o |= stv[i] ^ 0xFFFFFFFFu;
      if (o == 0x5A5AA5A5u && M < 0) tick[0] = o;
    }
    return;
  }

  const int t = tid & 127;
  const int rk0 = (int)(rec0 >> 24), rk1 = (int)(rec1 >> 24);
  bool dirty = false;
  uint32_t adj[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) adj[q] = 0u;
  const uint32_t wlane = (uint32_t)((SPLIT ? 0 : g * kChunk) + w4 * 3 * 512 + lane * 16);
  auto held = [&](int j) { return SPLIT ? ((j / CS) % 2 == g) : true; };   // token tiles this warpgroup finishes
  const int gi = SPLIT ? 0 : g;
  if constexpr (TR != 0) {
    mbar_wait(bars, 0);
    if constexpr (SR) mbar_wait(wfull, 0);
    if (g == 0 && t == 0) tr[2] = clock64();
  }

  auto rel = [&](uint32_t bar) {
    if constexpr (NOFENCE) mbar_arrive(bar);
    else mbar_release(bar);
  };
  // this lane's hi-byte corrections of k block kbu (PLE); records of earlier blocks are dropped (under SPLIT they are
  // the other warpgroup's blocks; every warpgroup holds its own copy of the lane's records)
  auto esc_adj = [&](uint32_t kbu) {
#pragma unroll
    for (int q = 0; q < 8; ++q) adj[q] = 0u;
    if constexpr (PLB) {
      const uint32_t r = lr[0];
      const bool h = (r >> 24) == kbu;
      const uint32_t q = (r >> 16) & 7u;
      const uint32_t add = h ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << (8u * ((r >> 14) & 3u))) : 0u;
#pragma unroll
      for (int qq = 0; qq < 8; ++qq) adj[qq] = (q == (uint32_t)qq) ? add : 0u;
#pragma unroll
      for (int i = 0; i + 1 < LMAX; ++i) lr[i] = h ? lr[i + 1] : lr[i];
      lr[LMAX - 1] = h ? 0xFF000000u : lr[LMAX - 1];
    }
    // warp-uniform loop (ballot), each pass pops at most one record per lane with selects: no divergence, so no
    // convergence region (PLL places this call between the wgmma issue and the wait; the SASS gate refuses regions
    // spanning the issue)
    while (__any_sync(0xFFFFFFFFu, (lr[0] >> 24) <= kbu)) {   // rare
      const uint32_t r = lr[0];
      const bool pop = (r >> 24) <= kbu, app = (r >> 24) == kbu;
      const uint32_t q = (r >> 16) & 7u;
      const uint32_t add = app ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << (8u * ((r >> 14) & 3u))) : 0u;
#pragma unroll
      for (int qq = 0; qq < 8; ++qq) adj[qq] += (q == (uint32_t)qq) ? add : 0u;
#pragma unroll
      for (int i = 0; i + 1 < LMAX; ++i) lr[i] = pop ? lr[i + 1] : lr[i];
      lr[LMAX - 1] = pop ? 0xFF000000u : lr[LMAX - 1];
    }
  };
  if constexpr (PLL && MODE == 0 && !NOESC) esc_adj((uint32_t)(kb_lo + (SPLIT ? g : 0)));
  long long lwF = 0, lwL = 0, lwD = 0, lwW = 0, lwN = 0;   // LW
  // one k64 block: wait, decode this warpgroup's chunk into a, 4 RS wgmmas, retire the previous block and free its slot
  auto body = [&](uint32_t (&a)[16], const int step) {
    const int s = step % ST;
    if constexpr (PLE && !PLL && MODE != 1 && MODE != 7 && MODE != 8 && !NOESC) esc_adj((uint32_t)(kb_lo + step));
    const int sw = SR ? step % NWR : s;
    long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if constexpr (LWB) c0 = clock64();
    if constexpr (SR) mbar_wait(wfull + 8 * sw, (uint32_t)((step / NWR) & 1));
    else mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));
    if constexpr (LWB) c1 = clock64();
    if constexpr (MODE == 1 || MODE == 7 || MODE == 8) {
      if (step + ST < nst) mbar_arrive(bars + 8 * (ST + s));   // nothing read
      return;
    }
    const int kb = kb_lo + step;
    const uint32_t wb = wring + sw * W_ST + wlane;
    uint32_t la[4], lb[4], nb[4];
    lds128(la, wb);
    lds128(lb, wb + 512);
    lds128(nb, wb + 1024);
    if constexpr (LWB) c2 = clk_dep(la[0] ^ lb[0] ^ nb[0]);
    if constexpr (SR) {   // the weight slot is free once every consumer thread's reads are done (fence: async refill)
      if (step + NWR < nst) rel(wempty + 8 * sw);
    }
    if constexpr (MODE == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = la[i];
        a[4 + i] = lb[i];
        a[8 + i] = nb[i];
        a[12 + i] = la[i] ^ nb[i];
      }
    } else {
      const bool hit = (NOESC || PLE || EFX) ? false : __any_sync(0xFFFFFFFFu, (rk0 == kb) | (rk1 == kb));
      if (hit | dirty) {   // escapes of this chunk (rare): records -> additive hi-byte corrections
#pragma unroll
        for (int q = 0; q < 8; ++q) adj[q] = 0u;
        uint32_t m0 = __ballot_sync(0xFFFFFFFFu, rk0 == kb), m1 = __ballot_sync(0xFFFFFFFFu, rk1 == kb);
        while (m0 | m1) {
          const bool first = m0 != 0u;
          const int src = __ffs(first ? m0 : m1) - 1;
          const uint32_t r = __shfl_sync(0xFFFFFFFFu, first ? rec0 : rec1, src);
          if (first) m0 &= m0 - 1u; else m1 &= m1 - 1u;
          const uint32_t sh = 8u * ((r >> 14) & 3u), q = (r >> 16) & 7u;
          const uint32_t add = (lane == (int)((r >> 19) & 31u)) ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << sh) : 0u;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) adj[qq] += (q == (uint32_t)qq) ? add : 0u;
        }
      }
      dirty = hit;
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const uint32_t n = nb[s4];
        const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
        const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
        const uint32_t l0 = s4 < 2 ? la[2 * (s4 & 1)] : lb[2 * (s4 & 1)];
        const uint32_t l1 = s4 < 2 ? la[2 * (s4 & 1) + 1] : lb[2 * (s4 & 1) + 1];
        a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
        a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
        a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
        a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
      }
    }
    if constexpr (MODE == 3) {
#pragma unroll
      for (int i = 0; i < 16; ++i) asm volatile("" :: "r"(a[i]));
      if (step + ST < nst) mbar_release(bars + 8 * (ST + s));
      return;
    }
    if constexpr (SR) mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));   // tokens: after the decode
    wg_fence();
    fence_acc(acc);
    const uint64_t dx = desc_sw128(xring + s * X_ST);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) Rs<MT>::run(acc, a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3], dx + (uint64_t)(2 * s4));
    wg_commit();
    fence_acc(acc);
    if constexpr (LWB) c3 = clock64();
    if constexpr (PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step + (SPLIT ? 2 : 1)));   // the next block's escapes
    // SR: the token slot was read only by wgmma (async proxy): a bare arrive frees it
    auto relx = [&](uint32_t bar) {
      if constexpr (SR) mbar_arrive(bar);
      else rel(bar);
    };
    if constexpr (SPLIT) {   // the other warpgroup's group keeps the tensor core busy while this one decodes
      wg_wait<0>();
      fence_acc(acc);
      if (step + ST < nst) relx(bars + 8 * (ST + s));
    } else if constexpr (A3) {
      wg_wait<2>();   // the group two blocks back is done: its A registers and its slot are free
      fence_acc(acc);
      if (step >= 2 && step - 2 + ST < nst) relx(bars + 8 * (ST + (step - 2) % ST));
    } else {
      wg_wait<1>();   // the previous block's group is done: its A registers and its slot are free
      fence_acc(acc);
      if (step >= 1 && step - 1 + ST < nst) relx(bars + 8 * (ST + (step - 1) % ST));
    }
    if constexpr (LWB) {
      const long long c4 = clock64();
      if (t == 0 && c2) {
        lwF += c1 - c0;
        lwL += c2 - c1;
        lwD += c3 - c2;
        lwW += c4 - c3;
        ++lwN;
      }
    }
  };
  // LB2 / LA: wait for a block's full barrier and load its code words (la | lb | nb) into cw
  auto ldcw = [&](uint32_t (&cw)[12], const int step, long long& cf) {
    const int s = step % ST;
    long long c0 = 0;
    if constexpr (LWB) c0 = clock64();
    mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));
    if constexpr (LWB) cf = clock64() - c0;
    const uint32_t wb = wring + s * W_ST + wlane;
    uint32_t q0[4], q1[4], q2[4];
    lds128(q0, wb);
    lds128(q1, wb + 512);
    lds128(q2, wb + 1024);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      cw[i] = q0[i];
      cw[4 + i] = q1[i];
      cw[8 + i] = q2[i];
    }
  };
  // LB2 / LA: decode block step from its loaded code words, issue its group, retire the previous one, free its slot
  auto dec = [&](uint32_t (&a)[16], const int step, const uint32_t (&cw)[12], const long long cf) {
    const int s = step % ST;
    if constexpr (!PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step));
    long long c1 = 0, c2 = 0, c3 = 0;
    if constexpr (LWB) {
      c1 = clock64();
      c2 = clk_dep(cw[0] ^ cw[4] ^ cw[8]);
    }
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      const uint32_t n = cw[8 + s4];
      const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
      const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
      const uint32_t l0 = s4 < 2 ? cw[2 * (s4 & 1)] : cw[4 + 2 * (s4 & 1)];
      const uint32_t l1 = s4 < 2 ? cw[2 * (s4 & 1) + 1] : cw[4 + 2 * (s4 & 1) + 1];
      a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
      a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
      a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
      a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
    }
    wg_fence();
    fence_acc(acc);
    const uint64_t dx = desc_sw128(xring + s * X_ST);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) Rs<MT>::run(acc, a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3], dx + (uint64_t)(2 * s4));
    wg_commit();
    fence_acc(acc);
    if constexpr (LWB) c3 = clock64();
    if constexpr (PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step + (SPLIT ? 2 : 1)));   // the next block's escapes
    if constexpr (SPLIT) {
      wg_wait<0>();
      fence_acc(acc);
      if (step + ST < nst) rel(bars + 8 * (ST + s));
    } else {
      wg_wait<1>();
      fence_acc(acc);
      if (step >= 1 && step - 1 + ST < nst) rel(bars + 8 * (ST + (step - 1) % ST));
    }
    if constexpr (LWB) {
      const long long c4 = clock64();
      if (t == 0 && c2) {
        lwF += cf;
        lwL += c2 - c1;
        lwD += c3 - c2;
        lwW += c4 - c3;
        ++lwN;
      }
    }
  };

  // LS: one block: decode + issue from cur, then the next block's words into nxt (now if landed, else after the release)
  auto lsblk = [&](uint32_t (&a)[16], uint32_t (&cur)[12], uint32_t (&nxt)[12], const int step) {
    const int s = step % ST;
    if constexpr (!PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step));
    long long c1 = 0, c2 = 0, c3 = 0;
    if constexpr (LWB) {
      c1 = clock64();
      c2 = clk_dep(cur[0] ^ cur[4] ^ cur[8]);
    }
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      const uint32_t n = cur[8 + s4];
      const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
      const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
      const uint32_t l0 = s4 < 2 ? cur[2 * (s4 & 1)] : cur[4 + 2 * (s4 & 1)];
      const uint32_t l1 = s4 < 2 ? cur[2 * (s4 & 1) + 1] : cur[4 + 2 * (s4 & 1) + 1];
      a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
      a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
      a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
      a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
    }
    wg_fence();
    fence_acc(acc);
    const uint64_t dx = desc_sw128(xring + s * X_ST);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) Rs<MT>::run(acc, a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3], dx + (uint64_t)(2 * s4));
    wg_commit();
    fence_acc(acc);
    if constexpr (LWB) c3 = clock64();
    if constexpr (PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step + 2));   // the next block's escapes
    const int sn = step + 2, s2 = sn % ST;
    const uint32_t ph2 = (uint32_t)((sn / ST) & 1);
    const uint32_t wb2 = wring + s2 * W_ST + wlane;
    auto lds3 = [&]() {
      uint32_t q0[4], q1[4], q2[4];
      lds128(q0, wb2);
      lds128(q1, wb2 + 512);
      lds128(q2, wb2 + 1024);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        nxt[i] = q0[i];
        nxt[4 + i] = q1[i];
        nxt[8 + i] = q2[i];
      }
    };
    const bool pre = sn < nst && __all_sync(0xFFFFFFFFu, mbar_test(bars + 8 * s2, ph2));
    if (pre) lds3();
    wg_wait<0>();
    fence_acc(acc);
    if (step + ST < nst) rel(bars + 8 * (ST + s));
    if (sn < nst && !pre) {
      mbar_wait(bars + 8 * s2, ph2);
      lds3();
    }
    if constexpr (LWB) {
      const long long c4 = clock64();
      if (t == 0 && c2) {
        lwL += c2 - c1;
        lwD += c3 - c2;
        lwW += c4 - c3;
        lwF += pre ? 1 : 0;   // LS: lwF counts the blocks whose next words were loaded early
        ++lwN;
      }
    }
  };

  uint32_t A0[16], A1[16], A2[A3 ? 16 : 1];
  if constexpr (MODE == 5 || MODE == 6) {   // MMA-only throughput on slot 0 (5: RS, A = registers; 6: SS, A = the token slab)
#pragma unroll 1
    for (int s = 0; s < ST && s < nst; ++s) mbar_wait(bars + 8 * s, 0);   // every issued copy has landed
#pragma unroll
    for (int i = 0; i < 16; ++i) A0[i] = 0x3F803F80u ^ (uint32_t)(i * 0x00010001u);
    const uint64_t dx = desc_sw128(xring);
#pragma unroll 1
    for (int step = 0; step < nst; ++step) {
      wg_fence();
      fence_acc(acc);
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        if constexpr (MODE == 5) Rs<MT>::run(acc, A0[4 * s4], A0[4 * s4 + 1], A0[4 * s4 + 2], A0[4 * s4 + 3], dx + (uint64_t)(2 * s4));
        else Ss<MT>::run(acc, dx + (uint64_t)(2 * s4), dx + (uint64_t)(2 * s4));
      }
      wg_commit();
      fence_acc(acc);
      wg_wait<1>();
      fence_acc(acc);
    }
  } else if constexpr (LS) {
    uint32_t CA[12], CB[12];
    long long fa = 0;
    ldcw(CA, g, fa);
#pragma unroll 1
    for (int step = g; step < nst; step += 4) {
      lsblk(A0, CA, CB, step);
      if (step + 2 < nst) lsblk(A0, CB, CA, step + 2);
    }
    // Every slot this thread read is released (fenced) by the block that consumes it, or is one of the last ST, never
    // refilled. This fence (once per kernel, nothing in flight) closes the address-order window that the proxy audit
    // draws from the loop's late-path LDS to the epilogue barrier.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  } else if constexpr (LB2 || LA) {
    constexpr int INC = SPLIT ? 2 : 1;   // this warpgroup's consecutive blocks
    uint32_t CA[12], CB[12];
    long long fa = 0, fb = 0;
    int step = SPLIT ? g : 0;
    if constexpr (LA) ldcw(CA, step, fa);
#pragma unroll 1
    for (; step + INC < nst; step += 2 * INC) {
      if constexpr (LB2) ldcw(CA, step, fa);
      ldcw(CB, step + INC, fb);
      dec(A0, step, CA, fa);
      if constexpr (LA) {
        if (step + 2 * INC < nst) ldcw(CA, step + 2 * INC, fa);
      }
      if constexpr (SPLIT) dec(A0, step + INC, CB, fb);
      else dec(A1, step + INC, CB, fb);
    }
    if (step < nst) {   // SPLIT, an odd block count per warpgroup (non-SPLIT block counts are even)
      if constexpr (LB2) ldcw(CA, step, fa);
      dec(A0, step, CA, fa);
    }
  } else if constexpr (SPLIT) {
#pragma unroll 1
    for (int step = g; step < nst; step += 2) body(A0, step);
  } else if constexpr (A3) {
    int step = 0;
#pragma unroll 1
    for (; step + 3 <= nst; step += 3) {
      body(A0, step);
      body(A1, step + 1);
      body(A2, step + 2);
    }
    if (step < nst) body(A0, step);
    if (step + 1 < nst) body(A1, step + 1);
  } else {
#pragma unroll 1
    for (int step = 0; step < nst; step += 2) {
      body(A0, step);
      body(A1, step + 1);
    }
  }
  wg_wait<0>();
  fence_acc(acc);
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[3] = clock64();
    if (g == 1 && t == 0) tr[12] = clock64();
  }
  if constexpr (LWB) {
    if (t == 0) {
      tr[20 + 5 * g] = lwF;
      tr[21 + 5 * g] = lwL;
      tr[22 + 5 * g] = lwD;
      tr[23 + 5 * g] = lwW;
      tr[24 + 5 * g] = lwN;
    }
  }
  // Every epilogue read of the accumulators depends on a shared load placed after a barrier that follows the wait.
  // Without it ptxas scheduled the BF16 conversions above WARPGROUP.DEPBAR.LE gsb0, 0x0 (CS = 1 build of run 1:
  // the last group's contribution was read before it landed).
  // CS > 1: the cluster wait is that barrier (its acquire keeps the load below it); otherwise a per-warpgroup one.
  if constexpr (CS > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer's inbox is armed
  else bar_named(2 + g, 128);
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[13] = clock64();
  }
  {
    uint32_t z;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(z) : "r"(zero) : "memory");
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = __uint_as_float(__float_as_uint(acc[i]) ^ z);
  }
  if constexpr (EFX) {   // escape corrections (SPLIT: warpgroup 0's partial carries them for every token)
    asm volatile("bar.sync 5, %0;" :: "r"(NCT + 32) : "memory");
    if (!SPLIT || g == 0) {
      const int wv = SPLIT ? w4 : g * 4 + w4;
      const uint32_t ap = apply + (uint32_t)((wv * 8 + (lane >> 2)) * QMAX * 8);
      const uint32_t t4b = (uint32_t)(lane & 3) * 4u;
#pragma unroll 1
      for (int e = 0; e < QMAX; ++e) {
        uint32_t info, dbits;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(info), "=r"(dbits) : "r"(ap + 8 * e) : "memory");
        if (!(info >> 31)) break;
        const float d = __uint_as_float(dbits);
        const float d0 = (info & 0x100u) ? 0.f : d, d1 = (info & 0x100u) ? d : 0.f;
        const uint32_t cb = bcorr + (info & 0xFFu) * 256u + t4b;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          uint32_t xv;
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(xv) : "r"(cb + 16u * j) : "memory");
          const float x0 = __uint_as_float(xv << 16), x1 = __uint_as_float(xv & 0xFFFF0000u);
          acc[4 * j] = fmaf(d0, x0, acc[4 * j]);
          acc[4 * j + 1] = fmaf(d0, x1, acc[4 * j + 1]);
          acc[4 * j + 2] = fmaf(d1, x0, acc[4 * j + 2]);
          acc[4 * j + 3] = fmaf(d1, x1, acc[4 * j + 3]);
        }
      }
    }
  }
  if constexpr (SPLIT) {   // add the two warpgroups' partials: each keeps the tiles it holds, in a fixed order
    bar_named(1, NCT);   // both warpgroups are past their last stage: the ring is drained
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    float4* xb = reinterpret_cast<float4*>(gbase + 1024);
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      if (!held(j) && 8 * j < M) xb[j * 128 + t] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    bar_named(1, NCT);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (held(j) && 8 * j < M) {
        const float4 v = xb[j * 128 + t];
        acc[4 * j] += v.x;
        acc[4 * j + 1] += v.y;
        acc[4 * j + 2] += v.z;
        acc[4 * j + 3] += v.w;
      }
    }
  }

  float own[CMP ? 4 * JJ : 1];
  if constexpr (CMP) {
    const int pr = rank ^ 1;
    const bool r1 = rank != 0;
    const uint32_t rb = mapa(inbox + (uint32_t)((gi * JJ * 128 + t) * 16), (uint32_t)pr);
    const uint32_t rbar = mapa(inbar, (uint32_t)pr);
#pragma unroll
    for (int i = 0; i < JJ; ++i) {   // the peer's tile j = 2 i + pr
      const float v0 = r1 ? acc[8 * i] : acc[8 * i + 4], v1 = r1 ? acc[8 * i + 1] : acc[8 * i + 5];
      const float v2 = r1 ? acc[8 * i + 2] : acc[8 * i + 6], v3 = r1 ? acc[8 * i + 3] : acc[8 * i + 7];
      if (8 * (2 * i + pr) < M) st_async4(rb + (uint32_t)(i * 2048), v0, v1, v2, v3, rbar);
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[4] = clock64();
      if (g == 1 && t == 0) tr[18] = clock64();
    }
    mbar_wait_cluster(inbar, 0);
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[5] = clock64();
      if (g == 1 && t == 0) tr[19] = clock64();
    }
    const float4* ib = reinterpret_cast<const float4*>(gbase + (inbox - sbase)) + gi * JJ * 128 + t;
#pragma unroll
    for (int i = 0; i < JJ; ++i) {   // my tile j = 2 i + rank
      own[4 * i] = r1 ? acc[8 * i + 4] : acc[8 * i];
      own[4 * i + 1] = r1 ? acc[8 * i + 5] : acc[8 * i + 1];
      own[4 * i + 2] = r1 ? acc[8 * i + 6] : acc[8 * i + 2];
      own[4 * i + 3] = r1 ? acc[8 * i + 7] : acc[8 * i + 3];
      if (8 * (2 * i + rank) < M) {
        const float4 v = ib[i * 128];
        own[4 * i] += v.x;
        own[4 * i + 1] += v.y;
        own[4 * i + 2] += v.z;
        own[4 * i + 3] += v.w;
      }
    }
    if constexpr (!EPI) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[14] = clock64();
    }
  } else if constexpr (CS > 1) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {   // my fragments of the live token tiles other ranks own
      const int q = j % CS;
      if (held(j) && q != rank && 8 * j < M) {
        const int sidx = rank < q ? rank : rank - 1;
        const uint32_t slot = (uint32_t)((((sidx * NG + gi) * JJ + j / CS) * 128 + t) * 16);
        st_async4(mapa(inbox + slot, (uint32_t)q), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3],
                  mapa(inbar, (uint32_t)q));
      }
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[4] = clock64();
      if (g == 1 && t == 0) tr[18] = clock64();
    }
    mbar_wait_cluster(inbar, 0);
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[5] = clock64();
      if (g == 1 && t == 0) tr[19] = clock64();
    }
    const float4* ib = reinterpret_cast<const float4*>(gbase + (inbox - sbase));
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (held(j) && j % CS == rank && 8 * j < M) {
#pragma unroll
        for (int sidx = 0; sidx < CS - 1; ++sidx) {
          const float4 v = ib[((sidx * NG + gi) * JJ + j / CS) * 128 + t];
          acc[4 * j] += v.x;
          acc[4 * j + 1] += v.y;
          acc[4 * j + 2] += v.z;
          acc[4 * j + 3] += v.w;
        }
      }
    }
    if constexpr (!EPI) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the inbox's last reads
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[14] = clock64();
    }
  }

  if constexpr (KG > 1) {   // the other cluster group of this (tile, rank): the even ticket publishes, the odd one adds
    unsigned long long tkv;
    if constexpr (ROLE == 2) {
      tkv = (unsigned long long)(((int)(blockIdx.x / CS) % KG) == 1 ? 0 : 1);   // the odd group publishes
    } else {
      mbar_wait(tkbar, 0);
      asm volatile("ld.shared.u64 %0, [%1];" : "=l"(tkv) : "r"(tkval) : "memory");
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) {
        tr[8] = clock64();
        tr[10] = (long long)(tkv & 1ull);
      }
    }
    float* sp = scratch + (size_t)(tile * CS + rank) * (JJ * NWG * 128 * 4);
    if ((tkv & 1ull) == 0ull) {
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        if (j % CS == rank && 8 * j < M) {
          float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
          asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
                       :: "l"(q), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
        }
      }
      if constexpr (TR != 0) {
        if (g == 0 && t == 0) {
          tr[9] = clock64();
          tr[6] = clock64();
          tr[7] = gtimer();
        }
      }
      return;
    }
    // all owned tiles' loads in flight at once, then re-poll only the ones still holding the sentinel (compile-time j:
    // a runtime index into acc would put it in local memory)
    uint32_t v[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (j % CS == rank && 8 * j < M) {
        const float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
        asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3]) : "l"(q) : "memory");
      }
    }
    bool pend = true;
    while (pend) {   // back off between rounds: 64 CTAs x 256 threads spinning flood L2 (run 3: +3.8 us p50)
      pend = false;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        if (j % CS == rank && 8 * j < M &&
            ((v[j][0] == 0xFFFFFFFFu) | (v[j][1] == 0xFFFFFFFFu) | (v[j][2] == 0xFFFFFFFFu) | (v[j][3] == 0xFFFFFFFFu))) {
          const float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
          asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3]) : "l"(q) : "memory");
          pend = true;
        }
      }
      if (pend) __nanosleep(256);
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (j % CS == rank && 8 * j < M) {
        acc[4 * j] += __uint_as_float(v[j][0]);
        acc[4 * j + 1] += __uint_as_float(v[j][1]);
        acc[4 * j + 2] += __uint_as_float(v[j][2]);
        acc[4 * j + 3] += __uint_as_float(v[j][3]);
        float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
        asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(q), "r"(0xFFFFFFFFu) : "memory");
      }
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[9] = clock64();
    }
  }

  // every consumer warpgroup is past its last stage: the ring is drained (each full barrier was waited on)
  bar_named(1, NCT);
  if constexpr (!EPF) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the ring's async-proxy accesses
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[15] = clock64();
  }
  __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase + 1024 + XOFF);
  const int rr = (SPLIT ? 0 : 64 * g) + 16 * w4 + (lane >> 2);
  if constexpr (STSM) {   // matrix k of instruction u: owned tile i = 2 u + k / 2, row half h = k % 2; thread 8 k + c names
                          // token row c of matrix k (transposed: 8 weight rows of one token per 16-B row)
    const int mk = lane >> 3, c = lane & 7;
#pragma unroll
    for (int u = 0; u < JJ / 2; ++u) {
      const int tok = 8 * (2 * (2 * u + (mk >> 1)) + rank) + c;
      const uint32_t addr = smem_u32(stg + tok * PR + 64 * g + 16 * w4 + 8 * (mk & 1));
      uint32_t rg[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(own[4 * (2 * u + (k >> 1)) + 2 * (k & 1)],
                                                       own[4 * (2 * u + (k >> 1)) + 2 * (k & 1) + 1]);
        rg[k] = *reinterpret_cast<const uint32_t*>(&v);
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
    }
  } else if constexpr (CMP) {
#pragma unroll
    for (int i = 0; i < JJ; ++i) {
      const int tok = 8 * (2 * i + rank) + 2 * (lane & 3);
      stg[tok * PR + rr] = __float2bfloat16_rn(own[4 * i]);
      stg[(tok + 1) * PR + rr] = __float2bfloat16_rn(own[4 * i + 1]);
      stg[tok * PR + rr + 8] = __float2bfloat16_rn(own[4 * i + 2]);
      stg[(tok + 1) * PR + rr + 8] = __float2bfloat16_rn(own[4 * i + 3]);
    }
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    if (!CMP && held(j) && j % CS == rank) {
      const int tok = 8 * j + 2 * (lane & 3);
      stg[tok * PR + rr] = __float2bfloat16_rn(acc[4 * j]);
      stg[(tok + 1) * PR + rr] = __float2bfloat16_rn(acc[4 * j + 1]);
      stg[tok * PR + rr + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
      stg[(tok + 1) * PR + rr + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
    }
  }
  if constexpr (BST) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // staging -> bulk-copy reads
  bar_named(1, NCT);
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[16] = clock64();
  }
  const int row0 = tile * R;
  if constexpr (BST) {
    if (tid < JJ * 8) {   // token c of my owned tile i: one R * 2-byte row
      const int j = rank + CS * (tid >> 3), tok = 8 * j + (tid & 7);
      if (j < NJ && tok < M) {
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                     :: "l"(out + (size_t)tok * N + row0), "r"(smem_u32(stg + tok * PR)), "r"((uint32_t)(R * 2))
                     : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the staging stays until it is read
      }
    }
  } else {
#pragma unroll 1
    for (int e = tid; e < JJ * R; e += NCT) {   // 16-B row pieces of my owned tokens
      const int i = e / R, rem = e % R, c = rem / (R / 8), p = rem % (R / 8);
      const int j = rank + CS * i, tok = 8 * j + c;
      if (j < NJ && tok < M)
        *reinterpret_cast<uint4*>(out + (size_t)tok * N + row0 + 8 * p) =
            *reinterpret_cast<const uint4*>(stg + tok * PR + 8 * p);
    }
  }
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[17] = clock64();
    bar_named(1, NCT);
    if (g == 0 && t == 0) {
      tr[6] = clock64();
      tr[7] = gtimer();
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int encode_x(CUtensorMap* map, const void* x, int M, int K) {   // {64, M, K / 64}: one k64 block of M rows
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess || !f) return 20;
    fn = reinterpret_cast<EncodeTiledFn>(f);
  }
  const cuuint64_t dims[3] = {64u, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  const cuuint32_t box[3] = {64u, (cuuint32_t)M, 1u};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  if (fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 21;
  return 0;
}

template <int MT, int NWG, int CS, int ST, int MODE, int TR, int KGR, int SPLIT, int OPT>
static int launch(const void* x, const void* wq, const void* rbase, const void* recs, void* out, int M, int N, int K,
                  cudaStream_t st, void* trace, void* scratch, void* tick) {
  constexpr int JJ = (MT / 8 + CS - 1) / CS;
  constexpr int NCH = SPLIT ? 1 : NWG, R = 64 * NCH;
  constexpr int INBOX = CS > 1 ? (CS - 1) * NCH * JJ * 128 * 16 : 0;
  constexpr int NWR = (OPT & 256) ? ((OPT >> 12) & 15) : ST;
  constexpr int EFXB = (OPT & 512) ? ((OPT & 1024) ? 96 : 64) * 256 + (SPLIT ? 4 : 4 * NWG) * 8 * 8 * 8 : 0;
  constexpr int SMEM = 2048 + ST * MT * 128 + NWR * NCH * kChunk + INBOX + EFXB;
  static_assert(SMEM <= 232448, "shared memory");
  constexpr int KG = KGR % 10;
  auto kern = w12_gemm<MT, NWG, CS, ST, MODE, TR, KGR, SPLIT, OPT>;
  static bool configured = false;
  if (!configured) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 10;
    configured = true;
  }
  const int KB = K / 64;
  if (M < 1 || M > MT || M > 256 || N % R || K % 128 || KB / 2 < KG * CS || KB > 254 || (TR && !trace) ||
      (KG > 1 && (!scratch || !tick)))
    return 11;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wq) | reinterpret_cast<uintptr_t>(out)) % 16)
    return 14;
  CUtensorMap map;
  if (int rc = encode_x(&map, x, M, K)) return rc;
  (void)cudaGetLastError();
  const dim3 grid((N / R) * KG * CS), block(128 * NWG + ((OPT & 768) ? 64 : 32));
  const uint8_t* w8 = static_cast<const uint8_t*>(wq);
  const uint8_t* b8 = static_cast<const uint8_t*>(rbase);
  const uint32_t* r32 = static_cast<const uint32_t*>(recs);
  __nv_bfloat16* o16 = static_cast<__nv_bfloat16*>(out);
  long long* t64 = static_cast<long long*>(trace);
  float* sc = static_cast<float*>(scratch);
  unsigned long long* tk = static_cast<unsigned long long*>(tick);
  if constexpr (CS == 1) {
    kern<<<grid, block, SMEM, st>>>(map, w8, b8, r32, o16, M, N, K, t64, sc, tk);
  } else {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, kern, map, w8, b8, r32, o16, M, N, K, t64, sc, tk) != cudaSuccess) return 12;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}

template <int MT, int NWG, int CS, int ST, int MODE, int TR, int KGR, int SPLIT, int OPT>
static int occupancy() {   // co-resident clusters of CS for this footprint (one CTA per SM)
  constexpr int JJ = (MT / 8 + CS - 1) / CS;
  constexpr int NCH = SPLIT ? 1 : NWG;
  constexpr int INBOX = CS > 1 ? (CS - 1) * NCH * JJ * 128 * 16 : 0;
  constexpr int NWR = (OPT & 256) ? ((OPT >> 12) & 15) : ST;
  constexpr int EFXB = (OPT & 512) ? ((OPT & 1024) ? 96 : 64) * 256 + (SPLIT ? 4 : 4 * NWG) * 8 * 8 * 8 : 0;
  constexpr int SMEM = 2048 + ST * MT * 128 + NWR * NCH * kChunk + INBOX + EFXB;
  auto kern = w12_gemm<MT, NWG, CS, ST, MODE, TR, KGR, SPLIT, OPT>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return -1;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(CS * 64);
  c.blockDim = dim3(128 * NWG + ((OPT & 768) ? 64 : 32));
  c.dynamicSmemBytes = SMEM;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = CS;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  c.attrs = a;
  c.numAttrs = 1;
  int n = -1;
  if (cudaOccupancyMaxActiveClusters(&n, kern, &c) != cudaSuccess) return -2;
  return n;
}
}  // namespace w12l_acf43603

extern "C" int w12_run_w12l_acf43603(int cfg, const void* x, const void* wq, const void* rbase, const void* recs, void* out, int M, int N, int K, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (cfg == 0) return w12l_acf43603::launch<128, 2, 2, 6, 0, 0, 1, 0, 232>(x, wq, rbase, recs, out, M, N, K, s, nullptr, nullptr, nullptr);
  if (cfg == 1) return w12l_acf43603::launch<128, 2, 2, 9, 0, 0, 1, 1, 69704>(x, wq, rbase, recs, out, M, N, K, s, nullptr, nullptr, nullptr);
  if (cfg == 2) return w12l_acf43603::launch<128, 2, 2, 6, 0, 0, 1, 0, 0>(x, wq, rbase, recs, out, M, N, K, s, nullptr, nullptr, nullptr);
  if (cfg == 3) return w12l_acf43603::launch<128, 2, 2, 9, 0, 0, 1, 1, 0>(x, wq, rbase, recs, out, M, N, K, s, nullptr, nullptr, nullptr);
  return 99;
}
"""

_W12_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int w12_run_w12l_acf43603(int, const void*, const void*, const void*, const void*, void*, int, int, int, void*);
void w12_launch(int64_t cfg, torch::Tensor x, torch::Tensor wq, torch::Tensor rbase, torch::Tensor recs, torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && out.is_contiguous() && wq.is_contiguous(), "w12 layout");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16, "w12 dtype");
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(out.size(0) == M && rbase.numel() >= N && recs.numel() >= (int64_t)(N / 16) * 64, "w12 encoded weights");
  const int rc = w12_run_w12l_acf43603((int)cfg, x.data_ptr(), wq.data_ptr(), rbase.data_ptr(), recs.data_ptr(), out.data_ptr(), M,
                              N, K, at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "w12 rc ", rc);
}
"""


_RQ_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rq_qkv128 {

// chenwainuo/okc's rq<128, 5, 1, 0, 0, 0, 42999939, 1> ("d2s5hzwP"), its unused template branches removed.
constexpr int NT = 128, ST = 5, ND = NT / 2, XB = NT * 128, WB = 12288, NW = 8, PW = 8;
constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16;

struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;       // packed [NB][KC][8 tiles][1536]
  const uint32_t* esc2;   // escapes, [KS][NB][8][32][4] sorted by stage, 0xFFFFFFFF past the end
  __nv_bfloat16* out;     // [m][N] (in-kernel zeroing only; the reduce-adds go through the out tensor map)
  int* cnt;               // [2][NB] zero / poll counters, all zero between launches
  int m, N, K, KC, NB;
  uint32_t Tb;
};

__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
// relaxed (non-release) arrive: the x slots are only read by the consumer (wgmma, retired by wait_group), so the
// release ordering of the default arrive isn't needed
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// the 8 hi-byte words: a value's byte is its sign and 3-bit offset plus the table byte
__device__ __forceinline__ void rq_hi8(const uint4& q2, uint32_t Tb, uint32_t* H) {
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
// wgmma m64n128k16, f32 += bf16 (A: 4 registers) x bf16 (B: smem descriptor), scale-d from a register (0 on the CTA's
// first k16: no accumulator zero-fill)
__device__ __forceinline__ void rq_wgmma128(float (&D)[ND], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}

// Ring: ST k64 slots, slot i = x tile in the x ring + 12 KB W chunk in the W ring. One full barrier per slot (count 2:
// the W lane and the x lane each arrive their own bytes), a W empty barrier (released by every math warp right after
// its LDS) and an x empty barrier (released after the wait_group that retires the slot's wgmmas).
__global__ void __launch_bounds__(384, 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XB, bars = wring + ST * WB;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = (int)blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128;  // first out column of this CTA
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < NW)  // 16 B per thread, 512 B per warp, coalesced; latency hidden behind the first TMA wait
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (tid == 0) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(2));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid == (PW + 2) * 32) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  if (warp >= PW) {  // ---------------- producer warpgroup: W lane (warp PW), x lane (warp PW + 1), zeroing (PW + 2, + 3)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0) {
      const uint8_t* src = p.W + ((size_t)nb * p.KC + s0) * 12288;
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      int slot = 0, r = 0;
      for (int s = 0; s < KCS; s++) {
        if (s >= ST) rq_wait(wempty + 8 * slot, (r & 1) ^ 1);
        rq_expect(full + 8 * slot, WB);
        rq_bulkh(wring + slot * WB, src + (size_t)s * 12288, WB, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
    } else if (warp == PW + 1 && lane == 0) {
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      int slot = 0, r = 0;
      for (int s = 0; s < KCS; s++) {
        if (s >= ST) rq_wait(xempty + 8 * slot, (r & 1) ^ 1);
        rq_expect(full + 8 * slot, XB);
        rq_tileh(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
    } else if (warp >= PW + 2) {  // in-kernel zeroing: this CTA's 1/KS token slice of its row block's 128 out columns,
      // then a release increment of the block's counter; every reduce-add into the block first acquires counter == KS
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * 16; e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / 16) * p.N + cb + (e % 16) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        // wait (off the critical path, while the mainloop runs) until every CTA of the block zeroed its slice; publish it
        // to the epilogue through a shared flag. Bounded: a non-co-resident grid traps instead of hanging.
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the last of the block's KS pollers resets both counters for the next launch (the kernel boundary orders it)
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
    }
    return;
  }
  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe)
  uint32_t A0[16], A1[16], A2[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Q[3];
  Q[0] = Q[1] = Q[2] = make_uint4(0, 0, 0, 0);
  auto ldr = [&](int s) {  // full wait, LDS of this warp's 48 B per lane, W slot released
    const int slot = s % ST;
    if (s < KCS) {
      rq_wait(full + 8 * slot, (s / ST) & 1);
      const uint32_t a = wl + slot * WB;
      Q[0] = rq_lds(a); Q[1] = rq_lds(a + 512); Q[2] = rq_lds(a + 1024);
    }
    __syncwarp();
    if (lane == 0 && s < KCS) rq_arrive(wempty + 8 * slot);
  };
  auto xrel = [&](int s) {
    __syncwarp();
    if (lane == 0 && s < KCS) rq_arrive_r(xempty + 8 * (s % ST));
  };
  auto dec = [&](int s, uint32_t (&A)[16]) {
    uint32_t H[8];
    rq_hi8(Q[2], Tb, H);
    rq_fixp8(H, s, E4, hs);
    rq_prmtA(Q[0], Q[1], H, A);
  };
  auto mma = [&](int s, uint32_t (&A)[16]) {
    rq_facc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)(((s % ST) * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++) rq_wgmma128(D, A + 4 * q, d + 2 * q, (s | q) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc(D);
  };
  // decode(s) -> issue(s) -> LDS(s + 1) -> wait_group 1 -> release x(s - 1)
  auto round = [&](int s, uint32_t (&A)[16], uint32_t (&Ap)[16]) {
    dec(s, A);
    mma(s, A);
    if (s + 1 < KCS) ldr(s + 1);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    rq_fa(Ap);
    if (s > 0) xrel(s - 1);
  };
#pragma unroll
  for (int i = 0; i < 16; i++) A2[i] = 0u;
  ldr(0);
  round(0, A0, A1);
  int s = 1;
#pragma unroll 1
  for (; s + 1 < KCS; s += 2) { round(s, A1, A0); round(s + 1, A0, A1); }
  if (s < KCS) { round(s, A1, A0); s++; }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rq_facc(D);
  rq_fa(A0); rq_fa(A1); rq_fa(A2);
  xrel(KCS - 1);
  // ---------------- epilogue: stmatrix.trans -> SW128 slab [NT tok][64 n] -> TMA reduce-add
  asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
  const uint32_t slab = xring + g * XB;
  const int j = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int pp = 0; pp < NT / 16; pp++) {
    const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
    const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
    const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
    const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  if (w == 0 && lane == 0) {
    // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
    uint32_t f = 0;
    for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
    if (!f) asm volatile("trap;");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
}  // namespace rq_qkv128

extern "C" int rq_run_qkv128(const void* x, const void* w, const void* esc2, int* cnt, void* out, int m, int N, int K, int KC,
                             int NB, int KS, uint32_t Tb, void* stream) {
  using namespace rq_qkv128;
  if (m < 1 || m > NT || KS < 1 || KC / KS < 1 || KS > 64) return -4;
  RqP p = {};
  p.W = (const uint8_t*)w; p.esc2 = (const uint32_t*)esc2; p.out = (__nv_bfloat16*)out; p.cnt = cnt;
  p.m = m; p.N = N; p.K = K; p.KC = KC; p.NB = NB; p.Tb = Tb;
  RqTmap tx, to;
  int r = rq_map(&tx, x, K, m, NT);
  if (r) return r;
  r = rq_map(&to, out, N, m, NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(rq, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  rq<<<dim3(NB, KS), dim3(384), SMEM, static_cast<cudaStream_t>(stream)>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
"""

_RQ_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int rq_run_qkv128(const void*, const void*, const void*, int*, void*, int, int, int, int, int, int, uint32_t, void*);
int64_t rq_launch(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor cnt, int64_t tb, int64_t ks, torch::Tensor out) {
  if (w.dim() != 4 || w.size(2) != 8 || w.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
  if (x.size(1) != w.size(1) * 64 || out.size(1) != w.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
  if (!x.is_contiguous() || !out.is_contiguous() || esc.numel() != ks * w.size(0) * 8 * 32 * 4 || cnt.numel() < 2 * w.size(0) || cnt.scalar_type() != torch::kInt32) return -12;
  return rq_run_qkv128(x.data_ptr(), w.data_ptr(), esc.data_ptr(), cnt.data_ptr<int>(), out.data_ptr(), (int)x.size(0), (int)out.size(1), (int)x.size(1),
                       (int)w.size(1), (int)w.size(0), (int)ks, (uint32_t)tb, at::cuda::getCurrentCUDAStream().stream());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) { mod.def("rq_launch", &rq_launch); }
"""


def _rq_build() -> object:
    """Its own extension with the source's flags: the other kernels' build, and so their layout, doesn't change."""
    digest = hashlib.sha256((_RQ_CU + _RQ_CPP).encode()).hexdigest()[:10]
    return load_inline(
        name=f"muse_bf16_rq_{digest}_nih",
        cpp_sources=[_RQ_CPP],
        cuda_sources=[_RQ_CU],
        extra_cuda_cflags=[
            "-gencode=arch=compute_90a,code=sm_90a",
            "-O3",
            "-DNDEBUG",
            "--expt-relaxed-constexpr",
        ],
        with_cuda=True,
        verbose=False,
        no_implicit_headers=True,
    )


def _rq_encode(w: torch.Tensor, ks: int = _RQ_KS):
    """Lossless 12-bit pack of a BF16 [N, K] weight for rq: low byte, sign, 3-bit offset of exponent >> 1 above ONE base
    for the whole layer (the kernel adds a single table word; cw's per-row bases can't feed it). Same fragment order and
    code word as _cw_encode. Returns (stream uint8 [N / 128, K / 64, 8, 1536], escapes int32 [ks, N / 128, 8, 32, cap],
    table word, escape count, deepest list), or None if some (CTA, warp, lane) holds more than _RQ_CAP escapes."""
    assert w.dtype == torch.bfloat16 and w.dim() == 2
    n, k = w.shape
    if n % 128 or k % 64:
        return None
    nb, t, kb = n // 128, n // 64, k // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7, sign, lo = (bits >> 8) & 0x7F, bits >> 15, bits & 0xFF
    base = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    off = hi7 - base
    inw = (off >= 0) & (off < 8)
    off = torch.where(inw, off, 0)
    lo_f, s_f, o_f = _cw_frag(lo, t, kb), _cw_frag(sign, t, kb), _cw_frag(off, t, kb)
    lo_pl = lo_f.reshape(t, kb, 4, 32, 2, 16).permute(0, 1, 2, 4, 3, 5)
    j = torch.arange(4, device=w.device)
    code = (
        (s_f[..., j] << 7)
        | o_f[..., j]
        | (o_f[..., 4 + j] << 4)
        | (s_f[..., 4 + (j + 3) % 4] << 3)
    ).reshape(t, kb, 4, 1, 32, 16)
    stream = (
        torch.cat([lo_pl, code], dim=3)
        .to(torch.uint8)
        .view(nb, 2, kb, 4, 1536)
        .permute(0, 2, 1, 3, 4)
        .reshape(nb, kb, 8, 1536)
        .contiguous()
    )
    del lo_f, s_f, o_f, lo_pl, code
    r, c = (~inw).nonzero().unbind(1)
    s0 = torch.arange(ks + 1, device=w.device) * kb // ks
    kbi = c // 64
    cta_k = torch.searchsorted(s0, kbi, right=True) - 1
    u = kbi - s0[cta_k]
    lane = (r % 8) * 4 + (c % 8) // 2
    q = (c % 64) // 16
    v = 4 * ((c % 16) // 8) + 2 * ((r % 16) // 8) + c % 2
    ent = (u << 17) | (lane << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | (hi7[r, c] ^ base)
    slot = ((cta_k * nb + r // 128) * 8 + (r % 128) // 16) * 32 + lane
    order = torch.argsort(slot * 256 + u, stable=True)
    slot, ent = slot[order], ent[order]
    rank = torch.arange(slot.numel(), device=w.device) - torch.searchsorted(slot, slot)
    deepest = int(rank.max()) + 1 if rank.numel() else 0
    if deepest > _RQ_CAP:
        return None
    esc = torch.full((ks * nb * 8 * 32 * _RQ_CAP,), 0xFFFFFFFF, dtype=torch.int64, device=w.device)
    esc[slot * _RQ_CAP + rank] = ent.to(torch.int64)
    esc = torch.where(esc >= 2**31, esc - 2**32, esc).to(torch.int32).contiguous()
    return stream, esc, base * 0x01010101, slot.numel(), deepest


def _rq_decode_row_block(stream, esc, tb: int, b: int, n: int, k: int, ks: int) -> torch.Tensor:
    """BF16 bits of row block b, rebuilt the way the kernel does: the table word, the escape XORs, the byte permutes."""
    nb, kc = n // 128, k // 64
    p = stream[b].view(kc, 8, 3, 32, 16).to(torch.int64)
    words = p[..., 0::4] | (p[..., 1::4] << 8) | (p[..., 2::4] << 16) | (p[..., 3::4] << 24)
    low, c = words[:, :, :2].permute(0, 1, 3, 2, 4).flatten(3), words[:, :, 2]  # low: [kc, 8, 32, 8]
    ror = ((c >> 4) | (c << 28)) & 0xFFFFFFFF
    h = torch.stack(((c & 0x87878787) + tb, (ror & 0x87878787) + tb), dim=-1).flatten(3)
    s0 = torch.arange(ks + 1, device=stream.device) * kc // ks
    e = esc.view(ks, nb, 8, 32, _RQ_CAP)[:, b].to(torch.int64) & 0xFFFFFFFF
    ek, ew, el, _ = (e != 0xFFFFFFFF).nonzero().unbind(1)
    ev = e[e != 0xFFFFFFFF]
    reg = (ev >> 8) & 15
    fix = torch.zeros_like(h)
    idx = (s0[ek] + (ev >> 17), ew, el, reg >> 1)
    fix.index_put_(idx, (ev & 0x7F) << (16 * (reg & 1) + 8 * ((ev >> 7) & 1)), accumulate=True)
    h = h ^ fix
    # the PRMTs: word i of `low` and of `h` give values 4 i .. 4 i + 3, low byte then hi byte
    vals = torch.stack([((low >> (8 * i)) & 0xFF) | (((h >> (8 * i)) & 0xFF) << 8) for i in range(4)], dim=-1).flatten(3)
    rows = torch.arange(128, device=stream.device)[:, None]
    cols = torch.arange(k, device=stream.device)[None, :]
    q, v = (cols % 64) // 16, 4 * ((cols % 16) // 8) + 2 * ((rows % 16) // 8) + cols % 2
    return vals[cols // 64, rows // 16, (rows % 8) * 4 + (cols % 8) // 2, q * 8 + v]


def _rq_exact(w: torch.Tensor, stream, esc, tb: int, ks: int = _RQ_KS) -> bool:
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    n, k = w.shape
    return all(
        torch.equal(_rq_decode_row_block(stream, esc, tb, b, n, k, ks), bits[b * 128 : (b + 1) * 128])
        for b in range(n // 128)
    )


def _rq_check(w: torch.Tensor, rq) -> str | None:
    """Reason not to use rq, or None: one-hot rows exact over every column (partials added in BF16 must keep them
    exact), random and outlier rows within the source's limit for KS 7, counters back at zero."""
    n, k = w.shape
    dev = w.device
    rows = torch.arange(_RQ_M, device=dev)
    for start in range(0, k, _RQ_M):
        x = torch.zeros(_RQ_M, k, dtype=torch.bfloat16, device=dev)
        x[rows, start + rows] = 8.0
        out = torch.empty(_RQ_M, n, dtype=torch.bfloat16, device=dev)
        rc = _RQ_EXT.rq_launch(x, *rq, out)
        if rc != 0:
            return f"launch rc {rc}"
        if not torch.equal(out.float(), w[:, start : start + _RQ_M].t().float() * 8):
            return f"one-hot mismatch at column {start}"
    gen = torch.Generator(device=dev).manual_seed(12828)
    for scale in (1.0, 30.0):
        x = torch.randn(_RQ_M, k, generator=gen, device=dev)
        if scale != 1.0:
            x[:, torch.randperm(k, generator=gen, device=dev)[: k // 100]] *= scale
        x = x.to(torch.bfloat16)
        out = torch.empty(_RQ_M, n, dtype=torch.bfloat16, device=dev)
        rc = _RQ_EXT.rq_launch(x, *rq, out)
        if rc != 0:
            return f"launch rc {rc}"
        ref = x.double() @ w.double().t()
        diff = out.double() - ref
        err = float(diff.norm() / ref.norm())
        row = float((diff.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (err <= _RQ_TOL and row <= 5 * _RQ_TOL and torch.isfinite(out).all()):
            return f"rel L2 {err:.2e}, row {row:.2e}"
    torch.cuda.synchronize()
    if int(rq[2].abs().sum()):
        return "zeroing counters not reset"
    return None


def _rq_setup(w: torch.Tensor, grid: int):
    """(stream, escapes, counters, table word, KS) for rq_launch, or None: then qkv_gate m 128 stays on sp."""
    global _RQ_EXT
    n = w.shape[0]
    if grid < (n // 128) * _RQ_KS:  # the zeroing handshake needs every CTA of a row block co-resident
        print(f"rq qkv_gate m {_RQ_M}: off, {grid} SMs")
        return None
    enc = _rq_encode(w)
    if enc is None:
        print(f"rq qkv_gate m {_RQ_M}: off, too many escapes")
        return None
    stream, esc, tb, count, deepest = enc
    if not _rq_exact(w, stream, esc, tb):
        print(f"rq qkv_gate m {_RQ_M}: off, pack not exact")
        return None
    rq = (stream, esc, torch.zeros(2 * (n // 128), dtype=torch.int32, device=w.device), tb, _RQ_KS)
    try:
        if _RQ_EXT is None:
            _RQ_EXT = _rq_build()
        why = _rq_check(w, rq)
    except Exception as error:
        why = str(error).splitlines()[-1][:200] if str(error) else type(error).__name__
    if why is not None:
        print(f"rq qkv_gate m {_RQ_M}: off, {why}")
        return None
    print(f"rq qkv_gate m {_RQ_M}: on, table {tb:#x}, {count} escapes, deepest list {deepest}")
    return rq


_GV_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace gv_pooler {

// chenwainuo/okc's gv_predxor at FMT.MT.ST.WR.WK.KU.S.RT.XS.V = 1.1.1.2.16.8.1.1.0.3 and 1.2.2.2.8.16.1.1.0.1, its unused
// template branches removed. G keeps the source's layout; W2, ws, cnt and T1, U0, U1 aren't read on these paths.
struct G { const uint4* W; const uint4* W2; const __nv_bfloat16* x; void* out; const uint32_t* esc; float4* ws; int* cnt; int m, N, K, KC; uint32_t T0, T1, U0, U1; };

__device__ __forceinline__ uint4 gnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 gx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void hmma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// C byte i: bits 0-2 offset of value i, bit 7 its sign, bits 4-6 offset of value 4 + i, bit 3 the sign of value 4 + (i + 3) % 4,
// so (C & 0x87878787) + base and the same on C rotated by 4 are the high bytes of values 0-3 and 4-7 (window base <= 120)
__device__ __forceinline__ void dec1(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
__device__ __forceinline__ bool live(int idx, int MT, int m) { return ((idx >> 5) % MT) * 8 + 2 * (idx & 3) < m; }
__device__ __forceinline__ void emit(const G& p, int idx, int row0, float4 v, int MT) {
  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);
  __nv_bfloat16* o = (__nv_bfloat16*)p.out + (size_t)tok * p.N + row;
  *o = __float2bfloat16(v.x); *(o + 8) = __float2bfloat16(v.z);
  if (tok + 1 < p.m) { *(o + p.N) = __float2bfloat16(v.y); *(o + p.N + 8) = __float2bfloat16(v.w); }
}
// Predicated format1 repair; source inputs are copied before any output write.
__device__ __forceinline__ void gv_fix_pred(uint32_t (&a)[16],uint32_t r,uint32_t xr,int lane,uint32_t target,uint32_t hm){
  asm volatile("{ .reg .b32 ri, mask; .reg .pred pl, pa, pr; mov.b32 ri, %16; mov.b32 mask, %17; setp.eq.u32 pl, %18, %19; setp.eq.and.u32 pa, %20, 0, pl; setp.eq.and.u32 pr, ri, 0, pa; @pr xor.b32 %0, %0, mask; setp.eq.and.u32 pr, ri, 1, pa; @pr xor.b32 %1, %1, mask; setp.eq.and.u32 pr, ri, 2, pa; @pr xor.b32 %2, %2, mask; setp.eq.and.u32 pr, ri, 3, pa; @pr xor.b32 %3, %3, mask; setp.eq.and.u32 pr, ri, 4, pa; @pr xor.b32 %4, %4, mask; setp.eq.and.u32 pr, ri, 5, pa; @pr xor.b32 %5, %5, mask; setp.eq.and.u32 pr, ri, 6, pa; @pr xor.b32 %6, %6, mask; setp.eq.and.u32 pr, ri, 7, pa; @pr xor.b32 %7, %7, mask; setp.eq.and.u32 pr, ri, 8, pa; @pr xor.b32 %8, %8, mask; setp.eq.and.u32 pr, ri, 9, pa; @pr xor.b32 %9, %9, mask; setp.eq.and.u32 pr, ri, 10, pa; @pr xor.b32 %10, %10, mask; setp.eq.and.u32 pr, ri, 11, pa; @pr xor.b32 %11, %11, mask; setp.eq.and.u32 pr, ri, 12, pa; @pr xor.b32 %12, %12, mask; setp.eq.and.u32 pr, ri, 13, pa; @pr xor.b32 %13, %13, mask; setp.eq.and.u32 pr, ri, 14, pa; @pr xor.b32 %14, %14, mask; setp.eq.and.u32 pr, ri, 15, pa; @pr xor.b32 %15, %15, mask; }" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]), "+r"(a[6]), "+r"(a[7]), "+r"(a[8]), "+r"(a[9]), "+r"(a[10]), "+r"(a[11]), "+r"(a[12]), "+r"(a[13]), "+r"(a[14]), "+r"(a[15]) : "r"(r),"r"(xr),"r"(lane),"r"(target),"r"(hm));
}

// Two warps per 16-row tile (WR 2), K split over WK warpgroups-of-two; ROLLED is the source's V bit 1.
template <int MT, int ST, int WK, int KU, bool ROLLED>
__global__ void __launch_bounds__(2 * WK * 32, 1) gv_predxor(G p) {
  constexpr int NL = 3, NW = 2 * WK, NT = NW * 32, NI = 2 * MT * 32, CH = WK * KU, TK = MT * 8;
  constexpr int NC = MT >= 2 ? 1 : 2;
  extern __shared__ __align__(16) uint8_t smem[];
  float4* red = (float4*)smem;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % 2, wk = w / 2, g = lane >> 2, t = lane & 3;
  const int bz = blockIdx.x, bx = blockIdx.y, by = (int)blockIdx.z, GX = gridDim.y;
  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(__nv_bfloat16); p.m = min(TK, p.m - bz * TK);
  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * 2 * 16;
  const size_t wo = ((size_t)(bx * 2 + wr) * p.KC + c0) * (NL * 32) + lane;
  const __nv_bfloat16* xp[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;
  uint4 wb[ST][NL], xb[ST][MT][2];
  auto ld = [&](int s, int u) {
#pragma unroll
    for (int i = 0; i < NL; i++) wb[s][i] = gnc(p.W + wo + (u * NL + i) * 32);
#pragma unroll
    for (int n = 0; n < MT; n++) { xb[s][n][0] = gx(xp[n] + u * 64); xb[s][n][1] = gx(xp[n] + u * 64 + 8); }
  };
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);
  uint32_t e = p.esc[((size_t)(by * GX + bx) * NW + w) * 32 + lane], nx = __shfl_sync(~0u, e, 0);
  int ep = 0;
  float acc[MT][NC][4];
#pragma unroll
  for (int n = 0; n < MT; n++)
#pragma unroll
    for (int c = 0; c < NC; c++) acc[n][c][0] = acc[n][c][1] = acc[n][c][2] = acc[n][c][3] = 0.f;
  auto step = [&](const int u, const int s) {
    uint32_t A[16], B[MT][8];
    const uint4* q = wb[s];
    uint4 qv[NL];
#pragma unroll
    for (int i = 0; i < NL; i++) qv[i] = q[i];
    dec1(qv[0].x, qv[0].y, qv[2].x, p.T0, A); dec1(qv[0].z, qv[0].w, qv[2].y, p.T0, A + 4);
    dec1(qv[1].x, qv[1].y, qv[2].z, p.T0, A + 8); dec1(qv[1].z, qv[1].w, qv[2].w, p.T0, A + 12);
#pragma unroll
    for (int n = 0; n < MT; n++) {
      const uint4 b0 = xb[s][n][0], b1 = xb[s][n][1];
      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
    }
    if (u + ST < KU) ld(s, u + ST);
    while ((nx >> 20) == (uint32_t)u) {
      const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
      gv_fix_pred(A, r, xr, lane, (nx >> 15) & 31, hm);
      nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
    }
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
      for (int n = 0; n < MT; n++) hmma(acc[n][a % NC], A + 4 * a, B[n][2 * a], B[n][2 * a + 1]);
  };
  if constexpr (ROLLED) {  // small code (cold instruction fetch)
#pragma unroll 1
    for (int u0 = 0; u0 < KU; u0 += ST)
#pragma unroll
      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);
  } else {
#pragma unroll
    for (int u = 0; u < KU; u++) step(u, u % ST);
  }
  float4 f[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) {
    f[n] = make_float4(acc[n][0][0], acc[n][0][1], acc[n][0][2], acc[n][0][3]);
#pragma unroll
    for (int c = 1; c < NC; c++) add4(f[n], make_float4(acc[n][c][0], acc[n][c][1], acc[n][c][2], acc[n][c][3]));
  }
#pragma unroll
  for (int n = 0; n < MT; n++) red[wk * NI + (wr * MT + n) * 32 + lane] = f[n];
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = red[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);
    emit(p, idx, row0, v, MT);
  }
}

template <int MT, int ST, int WK, int KU, bool ROLLED>
static int gv_launch_one(const G& p, cudaStream_t st) {
  auto k = gv_predxor<MT, ST, WK, KU, ROLLED>;
  constexpr int NI = 2 * MT * 32;
  const size_t sm = (size_t)(WK + 1) * NI * 16;
  if (p.N % 32 || p.K != WK * KU * 64) return -1;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((p.m + 8 * MT - 1) / (8 * MT), p.N / 32, 1); cfg.blockDim = dim3(2 * WK * 32); cfg.dynamicSmemBytes = sm; cfg.stream = st;
  const cudaError_t r = cudaLaunchKernelEx(&cfg, k, p);
  if (r != cudaSuccess) cudaGetLastError();
  return (int)r;
}
}  // namespace gv_pooler

extern "C" int gv_run_pooler(const void* w, const void* x, void* out, const void* esc, int m, int N, int K, uint32_t Tb, void* stream) {
  using namespace gv_pooler;
  if (m < 1 || m > 16) return -4;
  G p = {};
  p.W = (const uint4*)w; p.x = (const __nv_bfloat16*)x; p.out = out; p.esc = (const uint32_t*)esc;
  p.m = m; p.N = N; p.K = K; p.KC = K / 64; p.T0 = Tb;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  return m <= 8 ? gv_launch_one<1, 1, 16, 8, true>(p, st) : gv_launch_one<2, 2, 8, 16, false>(p, st);
}
"""

_GV_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int gv_run_pooler(const void*, const void*, void*, const void*, int, int, int, uint32_t, void*);
int64_t gv_launch(torch::Tensor x, torch::Tensor w, torch::Tensor esc, int64_t tb, torch::Tensor out) {
  if (w.dim() != 5 || w.size(2) != 3 || w.size(3) != 32 || w.size(4) != 16 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
  if (x.size(1) != w.size(1) * 64 || out.size(1) != w.size(0) * 16 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
  if (!x.is_contiguous() || !out.is_contiguous() || esc.scalar_type() != torch::kInt32 || esc.numel() != (w.size(0) / 2) * (x.size(0) <= 8 ? 32 : 16) * 32) return -12;
  return gv_run_pooler(w.data_ptr(), x.data_ptr(), out.data_ptr(), esc.data_ptr(), (int)x.size(0), (int)out.size(1), (int)x.size(1), (uint32_t)tb, at::cuda::getCurrentCUDAStream().stream());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) { mod.def("gv_launch", &gv_launch); }
"""


def _gv_build() -> object:
    """Its own extension: the other kernels' build, and so their layout, doesn't change."""
    digest = hashlib.sha256((_GV_CU + _GV_CPP).encode()).hexdigest()[:10]
    return load_inline(
        name=f"muse_bf16_gv_{digest}_nih",
        cpp_sources=[_GV_CPP],
        cuda_sources=[_GV_CU],
        extra_cuda_cflags=_GV_FLAGS,
        with_cuda=True,
        verbose=False,
        no_implicit_headers=True,
    )


def _gv_frag(w: torch.Tensor) -> torch.Tensor:
    """BF16 bits, [N, K] -> [T, KC, step, lane, 8]: lane = 4 g + t, row = 16 T + g (+ 8 for values 2, 3, 6, 7), k = 64 c + 16 t
    + 4 step + (0, 1, 0, 1, 2, 3, 2, 3)[value], the m16n8k16 A registers' order."""
    n, k = w.shape
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = b.view(n // 16, 16, k // 64, 4, 4, 4)  # T, row, c, t, step, e
    lo, hi = v[:, :8], v[:, 8:]
    f = torch.stack(
        (lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1], lo[..., 2], lo[..., 3], hi[..., 2], hi[..., 3]), -1
    )
    return f.permute(0, 2, 4, 1, 3, 5).reshape(n // 16, k // 64, 4, 32, 8)  # T, c, step, g, t, value


def _gv_lists(ei: torch.Tensor, x: torch.Tensor, t: int, nw: int, ku: int):
    """Per-warp escape lists, _GV_CAP entries a warp sorted by chunk, or None if one overflows. ei: (tile, chunk, step, lane,
    value) rows; x: high byte's xor. An entry is chunk << 20 | lane << 15 | (4 step + value // 2) << 11 | (value % 2) << 10 | x."""
    out = torch.full((t // 2 * nw * _GV_CAP,), -1, dtype=torch.int64, device=x.device)
    if len(ei):
        tile, c, j, lane, v = ei.t()
        gw = (tile // 2) * nw + (c // ku) * 2 + tile % 2
        seq = c % ku
        o = torch.argsort(gw * 4096 + seq)
        gw = gw[o]
        ent = ((seq << 20) | (lane << 15) | ((j * 4 + v // 2) << 11) | ((v % 2) << 10) | x)[o]
        rank = torch.arange(len(gw), device=gw.device) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= _GV_CAP:
            return None
        out[gw * _GV_CAP + rank] = ent
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


def _gv_encode(w: torch.Tensor):
    """12-bit pack with one window for the whole layer: (stream uint8 [T, KC, 3, 32, 16], lists at m <= 8, lists at m <= 16, table
    word, escape count), or None if a warp's list overflows. Stream: two planes of low bytes, then a plane of code words."""
    dev = w.device
    b = _gv_frag(w)
    t, kc = b.shape[:2]
    h7, sg = (b >> 8) & 127, b >> 15
    base = int(torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = h7 - base
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).to(torch.int64)
    os_, ss = torch.tensor(_GV_OS, device=dev), torch.tensor(_GV_SS, device=dev)
    c = ((d << os_) | (sg.to(torch.int64) << ss)).sum(-1)
    c = torch.where(c >= 2**31, c - 2**32, c).to(torch.int32)
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(t, kc, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(t, kc, 32, 16)
    p2 = c.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(t, kc, 32, 16)
    stream = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero().to(torch.int64)
    x = (h7[tuple(ei.t())] ^ base).to(torch.int64)
    lists = [_gv_lists(ei, x, t, nw, ku) for nw, ku in ((32, 8), (16, 16))]
    if lists[0] is None or lists[1] is None:
        return None
    return stream, lists[0], lists[1], base * 0x01010101, len(ei)


def _gv_decode(stream: torch.Tensor, esc: torch.Tensor, tb: int, nw: int, ku: int) -> torch.Tensor:
    """What the kernel holds after dec1 and its repairs, as [T, KC, step, lane, 8] BF16 bits: independent of _gv_encode."""
    t, kc = stream.shape[:2]
    w = stream.view(torch.int32).view(t, kc, 3, 32, 4).to(torch.int64) & 0xFFFFFFFF
    regs = []
    for plane, lw, cw in ((0, 0, 0), (0, 2, 1), (1, 0, 2), (1, 2, 3)):
        l0, l1, c = w[:, :, plane, :, lw], w[:, :, plane, :, lw + 1], w[:, :, 2, :, cw]
        hl = (c & 0x87878787) + tb
        hh = ((((c >> 4) | (c << 28)) & 0xFFFFFFFF) & 0x87878787) + tb
        for s, h in ((l0, hl), (l1, hh)):
            regs.append((s & 255) | ((h & 255) << 8) | (((s >> 8) & 255) << 16) | (((h >> 8) & 255) << 24))
            regs.append(((s >> 16) & 255) | (((h >> 16) & 255) << 8) | (((s >> 24) & 255) << 16) | (((h >> 24) & 255) << 24))
    a = torch.stack(regs, -1)  # T, KC, lane, r
    e = esc.to(torch.int64) & 0xFFFFFFFF
    hit = (e != 0xFFFFFFFF).nonzero()[:, 0]
    if len(hit):
        gw, ent = hit // _GV_CAP, e[hit]
        tile, c = (gw // nw) * 2 + gw % 2, (gw % nw) // 2 * ku + (ent >> 20)
        lane, r, half = (ent >> 15) & 31, (ent >> 11) & 15, (ent >> 10) & 1
        for h in (0, 1):  # a register can hold two: one index at a time per half
            s = half == h
            a[tile[s], c[s], lane[s], r[s]] ^= (ent[s] & 0x7F) << (8 + h * 16)
    v = torch.stack((a & 0xFFFF, a >> 16), -1).view(t, kc, 32, 4, 8).permute(0, 1, 3, 2, 4)
    return v.to(torch.int32)


def _gv_check(w: torch.Tensor, gv, tol: float = _GV_TOL) -> str | None:
    """Reason not to use gv, or None: one-hot rows exact over every column on both kernels, random and outlier rows within
    the source's limit at each m."""
    n, k = w.shape
    dev = w.device
    stream, esc8, esc16, tb = gv
    for mm, esc in ((8, esc8), (16, esc16)):
        eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
        got = torch.empty((k // mm, mm, n), dtype=torch.bfloat16, device=dev)
        for i in range(k // mm):
            rc = _GV_EXT.gv_launch(eye[i], stream, esc, tb, got[i])
            if rc != 0:
                return f"launch rc {rc}"
        if not torch.equal(got.view(k, n), w.t()):
            return f"one-hot mismatch at m {mm}"
        del eye, got
    gen = torch.Generator(device=dev).manual_seed(12828)
    for m in _GV_M:
        for scale in (1.0, 30.0):
            x = torch.randn(m, k, generator=gen, device=dev)
            if scale != 1.0:
                x[:, torch.randperm(k, generator=gen, device=dev)[: k // 100]] *= scale
            x = x.to(torch.bfloat16)
            out = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
            rc = _GV_EXT.gv_launch(x, stream, esc8 if m <= 8 else esc16, tb, out)
            if rc != 0:
                return f"launch rc {rc}"
            ref = x.double() @ w.double().t()
            diff = out.double() - ref
            err = float(diff.norm() / ref.norm())
            row = float((diff.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
            if not (err <= tol and row <= 5 * tol and torch.isfinite(out).all()):
                return f"m {m}: rel L2 {err:.2e}, row {row:.2e}"
    return None


def _gv_setup(w: torch.Tensor):
    """(stream, lists at m <= 8, lists at m <= 16, table word) for gv_launch, or None: then pooler m 1, 8, 16 stay on cw."""
    global _GV_EXT
    if tuple(w.shape) != (4096, 8192):
        print(f"gv pooler: off, shape {tuple(w.shape)}")
        return None
    enc = _gv_encode(w)
    if enc is None:
        print("gv pooler: off, too many escapes")
        return None
    stream, esc8, esc16, tb, count = enc
    bits = _gv_frag(w)
    for esc, nw, ku in ((esc8, 32, 8), (esc16, 16, 16)):
        if not torch.equal(_gv_decode(stream, esc, tb, nw, ku), bits):
            print("gv pooler: off, pack not exact")
            return None
    del bits
    gv = (stream, esc8, esc16, tb)
    try:
        if _GV_EXT is None:
            _GV_EXT = _gv_build()
        why = _gv_check(w, gv)
    except Exception as error:
        why = str(error).splitlines()[-1][:200] if str(error) else type(error).__name__
    if why is not None:
        print(f"gv pooler: off, {why}")
        return None
    print(f"gv pooler: on, table {tb:#x}, {count} escapes")
    return gv


_BIND_CPP = r"""
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("rs_launch", &rs_launch);
  mod.def("rg_launch", &rg_launch);
  mod.def("rk_launch", &rk_launch);
  mod.def("cw_launch", &cw_launch);
  mod.def("sp_launch", &sp_launch);
  mod.def("rt_launch", &rt_launch);
  mod.def("rt_occupancy", &rt_occupancy);
  mod.def("sk8_launch", &sk8_launch);
  mod.def("w12_launch", &w12_launch);
}
"""


# Router m 193..256: alygg77/okc-muse-spark-kernels' rk_kernel (kernels/muse_bf16_proj.py, Apache-2.0), split-K with
# 16 B FP32 adds into an output each CTA clears itself. Its host wrapper is rewritten without torch.
_RK_CU = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}

typedef CUresult (*RkEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static RkEncodeFn rk_encode() {
  static RkEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr) != cudaSuccess) return nullptr;
    fn = reinterpret_cast<RkEncodeFn>(p);
  }
  return fn;
}
static int rk_map(CUtensorMap* m, const void* ptr, uint64_t rows, uint64_t cols) {
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  auto fn = rk_encode();
  if (!fn) return 21;
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : 22;
}
extern "C" int rk_run(const void* Wc, const void* x, void* out, int M, int S, int* zc, void* stream) {
  const int ntt = (M + 63) / 64, grid = 4 * ntt * S;
  CUtensorMap mw, mx;
  int rc = rk_map(&mw, Wc, 256, 16384);
  if (!rc) rc = rk_map(&mx, x, M, 8192);
  if (rc) return rc;
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { if (cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 23; attr = true; }
  rk_kernel<<<grid, 192, smem, (cudaStream_t)stream>>>(mw, mx, static_cast<float*>(out), M, S, ntt, zc + ntt);
  return cudaGetLastError() == cudaSuccess ? 0 : 24;
}
"""

_RK_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
extern "C" int rk_run(const void* Wc, const void* x, void* out, int M, int S, int* zc, void* stream);
void rk_launch(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc) {
  const int rc = rk_run(Wc.data_ptr(), x.data_ptr(), out.data_ptr(), (int)x.size(0), (int)S, zc.data_ptr<int>(), (void*)at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "rk_run rc ", rc);
}
"""


def _build() -> object:
    """One extension for every kernel. The host wrappers parse the torch headers once (one main.cpp); the .cu sources
    are torch-free and include their own CUDA headers, so load_inline adds nothing to them (no_implicit_headers)."""
    cus = (_RS_CU, _CW_CU, _SP_CU, _RT_CU, _SK8_CU, _W12_CU, _RK_CU)
    cpps = (_RS_CPP, _CW_CPP, _SP_CPP, _RT_CPP, _SK8_CPP, _W12_CPP, _RK_CPP, _BIND_CPP)
    digest = hashlib.sha256("".join(cus + cpps).encode()).hexdigest()[:10]
    return load_inline(
        name=f"muse_bf16_{digest}_nih",
        cpp_sources=list(cpps),
        cuda_sources=list(cus),
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        with_cuda=True,
        verbose=False,
        no_implicit_headers=True,
    )


def _rs_pack(mats: list[torch.Tensor]) -> torch.Tensor:
    """[group of 16 rows][k32][mat][j][lane][a0..a3]: the same BF16 values in mma fragment order (rs_kernel.pack_rs with
    16-row groups)."""
    n, k = mats[0].shape
    parts = [
        w.contiguous()
        .view(n // 16, 1, 2, 8, k // 32, 4, 2, 2, 2)
        .permute(0, 4, 1, 6, 3, 5, 7, 2, 8)
        for w in mats
    ]
    return torch.stack(parts, dim=2).contiguous().view(-1)


_CW_CHUNK = 6144


def _cw_frag(a: torch.Tensor, t: int, kb: int) -> torch.Tensor:
    """[N, K] -> [T, KB, W, lane, s, i]: lane = 4 g + t4, i = 4 kh + 2 rh + p (wgmma / m16n8k16 A fragment order)."""
    # row = 64 T + 16 W + 8 rh + g ; k = 64 kb + 16 s + 8 kh + 2 t4 + p
    v = a.reshape(t, 4, 2, 8, kb, 4, 2, 4, 2)  # T, W, rh, g, kb, s, kh, t4, p
    v = v.permute(0, 4, 1, 3, 7, 5, 6, 2, 8)  # T, kb, W, g, t4, s, kh, rh, p
    return v.reshape(t, kb, 4, 32, 4, 8)


def _cw_encode(w: torch.Tensor, cap: int = 64):
    """Lossless 12-bit stream of a BF16 [N, K] weight: (stream uint8, rbase uint8 [N], recs int32 [N / 16, 64]),
    or None if some (64-row tile, 16-row warp) holds more than `cap` escapes."""
    assert w.dtype == torch.bfloat16 and w.dim() == 2
    n, k = w.shape
    assert n % 64 == 0 and k % 64 == 0 and k // 64 <= 254
    t, kb = n // 64, k // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    lo = bits & 0xFF
    sign = hi >> 7
    hi7 = hi & 0x7F
    base = (hi7.amax(dim=1) - 7).clamp(min=0)
    off = hi7 - base[:, None]
    exc = off < 0
    o = off.clamp(min=0)
    lo_f = _cw_frag(lo, t, kb)
    s_f = _cw_frag(sign, t, kb)
    o_f = _cw_frag(o, t, kb)
    lo_pl = lo_f.reshape(t, kb, 4, 32, 2, 16).permute(
        0, 1, 2, 4, 3, 5
    )  # T, kb, W, plane(A/B), lane, 16
    j = torch.arange(4, device=w.device)
    nbytes = (
        (s_f[..., j] << 7)
        | o_f[..., j]
        | (o_f[..., 4 + j] << 4)
        | (s_f[..., 4 + (j + 3) % 4] << 3)
    )
    nib = nbytes.reshape(t, kb, 4, 1, 32, 16)  # T, kb, W, 1, lane, 16
    stream = torch.cat([lo_pl, nib], dim=3).to(torch.uint8).contiguous().view(-1)
    del lo_f, s_f, o_f, lo_pl, nbytes, nib
    idx = exc.nonzero()
    r, kk = idx[:, 0], idx[:, 1]
    tw = (r // 64) * 4 + (r % 64) // 16
    rh, g = (r % 16) // 8, r % 8
    kbi, s, kh, t4, p = kk // 64, (kk % 64) // 16, (kk % 16) // 8, (kk % 8) // 2, kk % 2
    lane = g * 4 + t4
    q = 2 * s + kh
    jj = 2 * rh + p
    dv = (hi7[r, kk] - base[r]) & 0xFF
    rec = (kbi.to(torch.int64) << 24) | (lane << 19) | (q << 16) | (jj << 14) | dv
    counts = torch.bincount(tw, minlength=t * 4)
    if counts.numel() and int(counts.max()) > cap:
        return None
    order = torch.argsort(tw * 256 + kbi, stable=True)
    tw_s, rec_s = tw[order], rec[order]
    start = counts.cumsum(0) - counts
    pos = torch.arange(tw_s.numel(), device=w.device) - start[tw_s]
    recs = torch.full((t * 4, cap), 0xFF000000, dtype=torch.int64, device=w.device)
    recs[tw_s, pos] = rec_s
    recs = (recs & 0xFFFFFFFF).to(torch.int64)
    recs = torch.where(recs >= 2**31, recs - 2**32, recs).to(torch.int32).contiguous()
    return stream, base.to(torch.uint8).contiguous(), recs


def _cw_rank_chunks(kb: int, kps: int, cs: int, rank: int) -> tuple[int, int]:
    """[kb_lo, kb_hi) of cluster rank `rank`, exactly as cw_gemm computes it."""
    u = kb // kps
    return kps * ((rank * u) // cs), kps * (((rank + 1) * u) // cs)


def _cw_encode_ilv(enc, n: int, k: int, cs: int, kps: int):
    """The stream of `_cw_encode` re-laid for an ILV launch with clusters of cs and kps k64 blocks per stage: chunk c of CTA
    b = tile * cs + rank (6144 B: its k64 block kb_lo + c) at chunk index c * (tiles * cs) + b. Same bytes, permuted;
    unused slots (ranks with fewer chunks) are zero. rbase and recs are unchanged."""
    stream, rbase, recs = enc
    t, kb = n // 64, k // 64
    nct = t * cs
    rng = [_cw_rank_chunks(kb, kps, cs, r) for r in range(cs)]
    maxc = max(hi - lo for lo, hi in rng)
    src = stream.view(t, kb, _CW_CHUNK)
    out = torch.zeros(maxc * nct, _CW_CHUNK, dtype=torch.uint8, device=stream.device)
    for r, (lo, hi) in enumerate(rng):
        c = torch.arange(hi - lo, device=stream.device)
        tiles = torch.arange(t, device=stream.device)
        dst = (c[None, :] * nct + tiles[:, None] * cs + r).reshape(-1)
        out[dst] = src[:, lo:hi].reshape(-1, _CW_CHUNK)
    return out.view(-1), rbase, recs


def _sk8_encode(enc, n: int, k: int, grid: int, ups: int):
    """cw's plain 12-bit stream [T, KB, 4 warps, 1536] -> sk8's: units rb-major (unit u = (16-row block, k64 block)),
    then stage-interleaved: CTA c's stage s (its units [u0 + s ups, ...), u0 = c U / grid) at slot s * grid + c of
    ups * 1536 B, unused slot tails zero. Same bytes, permuted; rbase and recs unchanged."""
    stream, rbase, recs = enc
    t, kb = n // 64, k // 64
    u = (n // 16) * kb
    units = (
        stream.view(t, kb, 4, _CW_CHUNK // 4)
        .permute(0, 2, 1, 3)
        .reshape(u, _CW_CHUNK // 4)
    )
    cta = torch.arange(grid + 1, device=stream.device) * u // grid
    uu = torch.arange(u, device=stream.device)
    c = torch.searchsorted(cta, uu, right=True) - 1
    i = uu - cta[c]
    dst = ((i // ups) * grid + c) * ups + i % ups
    nst = int(((cta[1:] - cta[:-1] + ups - 1) // ups).max())
    out = torch.zeros(
        nst * grid * ups, _CW_CHUNK // 4, dtype=torch.uint8, device=stream.device
    )
    out[dst] = units
    return out.view(-1), rbase, recs


def _w12_layout(enc, n: int, k: int, nch: int, parts: int):
    """cw's plain stream [T64][KB][6144] -> w12's: stage `step` of CTA b = tile * parts + part (its nch 64-row chunks at
    k64 block kb_lo(part) + step; K split in units of two k64 blocks, as the kernel splits it) at index
    step * (tiles * parts) + b. Same bytes, permuted; the padding of shorter parts is zero. rbase and recs unchanged."""
    stream, rbase, recs = enc
    kb = k // 64
    tiles = n // (64 * nch)
    src = stream.view(tiles, nch, kb, _CW_CHUNK)
    ku = kb // 2
    rng = [
        (2 * ((p * ku) // parts), 2 * (((p + 1) * ku) // parts)) for p in range(parts)
    ]
    out = torch.zeros(
        max(hi - lo for lo, hi in rng),
        tiles,
        parts,
        nch,
        _CW_CHUNK,
        dtype=torch.uint8,
        device=stream.device,
    )
    for p, (lo, hi) in enumerate(rng):
        out[: hi - lo, :, p] = src[:, :, lo:hi].permute(2, 0, 1, 3)
    return out.view(-1), rbase, recs


_W12_LMAX = 6  # per-lane escape records per K part held in registers (w12b PLE)


def _w12_lane_recs(recs: torch.Tensor, n: int, k: int, parts: int):
    """cw's per-warp escape records [N / 16, cap] (kb << 24 | lane << 19 | q << 16 | jj << 14 | dv, 0xFF000000 empty)
    -> per-lane lists [parts][N / 16][LMAX][32] int32: each lane's records of K part p (the kernel's split in units of
    two k64 blocks), sorted by k block, padded with 0xFF000000. None if a lane holds more than LMAX in one part."""
    r = recs.reshape(n // 16, -1).to(torch.int64) & 0xFFFFFFFF
    kb = r >> 24
    valid = kb != 0xFF
    tw = torch.arange(n // 16, device=recs.device)[:, None].expand_as(r)[valid]
    rv, kb = r[valid], kb[valid]
    lane = (rv >> 19) & 31
    ku = (k // 64) // 2
    bounds = torch.tensor(
        [2 * (((p + 1) * ku) // parts) for p in range(parts)], device=recs.device
    )
    part = torch.searchsorted(bounds, kb, right=True)
    key = (part * (n // 16) + tw) * 32 + lane
    order = torch.argsort(key * 256 + kb)
    key, rv = key[order], rv[order]
    pos = torch.arange(key.numel(), device=recs.device) - torch.searchsorted(
        key, key, right=False
    )
    if pos.numel() and int(pos.max()) >= _W12_LMAX:
        return None
    out = torch.full(
        (parts * (n // 16) * 32, _W12_LMAX),
        0xFF000000,
        dtype=torch.int64,
        device=recs.device,
    )
    out[key, pos] = rv
    out = out.view(parts, n // 16, 32, _W12_LMAX).permute(0, 1, 3, 2).contiguous()
    return (
        torch.where(out >= 2**31, out - 2**32, out)
        .to(torch.int32)
        .contiguous()
        .view(-1)
    )


def _w12_state(enc, n: int, k: int, nch: int, parts: int, fast: int, slow: int):
    """(config index, w12 stream, rbase, escape records): the per-lane records with the fast config, or cw's per-warp
    records with production's config when a lane holds too many escapes."""
    stream, rbase, recs = _w12_layout(enc, n, k, nch, parts)
    lrec = _w12_lane_recs(recs, n, k, parts)
    return (
        (fast, stream, rbase, lrec) if lrec is not None else (slow, stream, rbase, recs)
    )


def _pick(plan, layer: str, m: int):
    for lo, hi, *cfg in plan.get(layer, ()):
        if lo <= m <= hi:
            return cfg
    return None


def _rs_run(cfg, smem_min, x, wp, n, state):
    nt, nmat, kc, nw, cs, f32, red = cfg
    out = torch.empty(
        x.shape[0], n, device=x.device, dtype=torch.float32 if f32 else torch.bfloat16
    )
    _EXT.rs_launch(
        nt, nmat, kc, nw, cs, f32, red, x, wp, out, smem_min, state["rs_tick"]
    )
    return out


def _cw_run(cfg, x, enc, n):
    out = torch.empty(x.shape[0], n, device=x.device, dtype=torch.bfloat16)
    _EXT.cw_launch(*cfg, x, *enc, out)
    return out


# Pinned cuBLASLt plans for verify 32's dense shapes, written against cublasLt.h. Pins (layout, tile, custom option,
# cluster shape) as published by alygg77/okc-muse-spark-kernels and NathenFernandes/muse-bf16-proj.
_LT_PINS = {
    ("qkv_gate", 256): ("tn", 124, 0, 2),
    ("pooler", 256): ("row", 18, 0, 2),
    ("o", 256): ("tn", 20, 6, 2),
    ("unpooler", 256): ("row", 20, 4, 2),
}
_LT = {}  # library, handle, descriptors, plans: process-local pointers, so kept out of state


class _LtAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _LtHeur(ctypes.Structure):
    _fields_ = [
        ("algo", _LtAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _lt_lib():
    if "lib" in _LT:
        return _LT["lib"]
    vp, i32, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            lib = None
    if lib is None:
        raise RuntimeError("no libcublasLt")
    for name, args in (
        ("cublasLtCreate", [ctypes.POINTER(vp)]),
        ("cublasLtMatmulDescCreate", [ctypes.POINTER(vp), i32, i32]),
        ("cublasLtMatmulDescSetAttribute", [vp, i32, vp, sz]),
        ("cublasLtMatrixLayoutCreate", [ctypes.POINTER(vp), i32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64]),
        ("cublasLtMatrixLayoutSetAttribute", [vp, i32, vp, sz]),
        ("cublasLtMatmulAlgoInit", [vp, i32, i32, i32, i32, i32, i32, i32, ctypes.POINTER(_LtAlgo)]),
        ("cublasLtMatmulAlgoConfigSetAttribute", [ctypes.POINTER(_LtAlgo), i32, vp, sz]),
        ("cublasLtMatmulAlgoCheck", [vp, vp, vp, vp, vp, vp, ctypes.POINTER(_LtAlgo), ctypes.POINTER(_LtHeur)]),
        ("cublasLtMatmul", [vp] * 12 + [ctypes.POINTER(_LtAlgo), vp, sz, vp]),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, i32
    _LT["lib"] = lib
    _LT["alpha"], _LT["beta"] = ctypes.c_float(1), ctypes.c_float(0)
    return lib


def _lt_call(name, *args):
    rc = getattr(_lt_lib(), name)(*args)
    if rc:
        raise RuntimeError(f"{name} status {rc}")


def _lt_handle():
    _lt_lib()
    if "handle" not in _LT:
        h = ctypes.c_void_p()
        _lt_call("cublasLtCreate", ctypes.byref(h))
        _LT["handle"] = h
        for mode, transa in (("tn", 1), ("row", 0)):
            d, op = ctypes.c_void_p(), ctypes.c_int(transa)
            _lt_call("cublasLtMatmulDescCreate", ctypes.byref(d), 68, 0)  # FP32 compute and scale, BF16 operands
            _lt_call("cublasLtMatmulDescSetAttribute", d, 3, ctypes.byref(op), ctypes.sizeof(op))
            _LT[mode] = d
    return _LT["handle"]


def _lt_layout(rows, cols, ld, row_major, stride=0):
    d, count, off = ctypes.c_void_p(), ctypes.c_int(1), ctypes.c_int64(stride)
    _lt_call("cublasLtMatrixLayoutCreate", ctypes.byref(d), 14, rows, cols, ld)
    if row_major:
        o = ctypes.c_int(1)
        _lt_call("cublasLtMatrixLayoutSetAttribute", d, 1, ctypes.byref(o), ctypes.sizeof(o))
    _lt_call("cublasLtMatrixLayoutSetAttribute", d, 5, ctypes.byref(count), ctypes.sizeof(count))
    _lt_call("cublasLtMatrixLayoutSetAttribute", d, 6, ctypes.byref(off), ctypes.sizeof(off))
    return d


def _lt_plan(key, n, k):
    """Layouts and algorithm for one pin, and the workspace it needs; raises if the library refuses it."""
    m = key[1]
    mode, tile, custom, cluster = _LT_PINS[key]
    h = _lt_handle()
    if mode == "tn":  # W [n, k] row-major is a column-major k x n; W^T x gives out [m, n] row-major
        lay = (_lt_layout(k, n, k, False, k * n), _lt_layout(k, m, k, False), _lt_layout(n, m, n, False))
    else:  # row-major x [m, k] @ W^T [k, n]
        lay = (_lt_layout(m, k, k, True), _lt_layout(k, n, n, True), _lt_layout(m, n, n, True))
    algo = _LtAlgo()
    _lt_call("cublasLtMatmulAlgoInit", h, 68, 0, 14, 14, 14, 14, 66, ctypes.byref(algo))
    for attr, v in (
        (1, ctypes.c_uint32(tile)),
        (2, ctypes.c_int32(1)),
        (3, ctypes.c_uint32(0)),
        (4, ctypes.c_uint32(0)),
        (5, ctypes.c_uint32(custom)),
        (6, ctypes.c_uint32(35)),
        (8, ctypes.c_uint16(cluster)),
    ):
        _lt_call("cublasLtMatmulAlgoConfigSetAttribute", ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v))
    res = _LtHeur()
    _lt_call("cublasLtMatmulAlgoCheck", h, _LT[mode], *lay, lay[2], ctypes.byref(algo), ctypes.byref(res))
    _LT[key] = (mode, lay, algo)
    return int(res.workspaceSize)


def _lt_bind(x):
    """cuBLASLt needs a current context on this thread."""
    if "cu" not in _LT:
        _LT["cu"] = ctypes.CDLL("libcuda.so.1")
    cu, ctx = _LT["cu"], ctypes.c_void_p()
    cu.cuCtxGetCurrent(ctypes.byref(ctx))
    if not ctx.value:
        dev, primary = ctypes.c_int(), ctypes.c_void_p()
        if cu.cuDeviceGet(ctypes.byref(dev), x.device.index or 0) == 0 and cu.cuDevicePrimaryCtxRetain(ctypes.byref(primary), dev) == 0:
            cu.cuCtxSetCurrent(primary)


def _lt_bind(x):
    """cuBLASLt needs a current context on this thread."""
    if "cu" not in _LT:
        _LT["cu"] = ctypes.CDLL("libcuda.so.1")
    cu, ctx = _LT["cu"], ctypes.c_void_p()
    cu.cuCtxGetCurrent(ctypes.byref(ctx))
    if not ctx.value:
        dev, primary = ctypes.c_int(), ctypes.c_void_p()
        if cu.cuDeviceGet(ctypes.byref(dev), x.device.index or 0) == 0 and cu.cuDevicePrimaryCtxRetain(ctypes.byref(primary), dev) == 0:
            cu.cuCtxSetCurrent(primary)


def _lt_run(key, x, w, ws, n):
    _lt_bind(x)
    _lt_bind(x)
    mode, (a, b, c), algo = _LT[key]
    out = torch.empty(x.shape[0], n, device=x.device, dtype=torch.bfloat16)
    pa, pb = (w, x) if mode == "tn" else (x, w)
    po = ctypes.c_void_p(out.data_ptr())
    _lt_call(
        "cublasLtMatmul", _LT["handle"], _LT[mode], ctypes.byref(_LT["alpha"]),
        ctypes.c_void_p(pa.data_ptr()), a, ctypes.c_void_p(pb.data_ptr()), b, ctypes.byref(_LT["beta"]),
        po, c, po, c, ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ws.numel(),
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
    )
    return out


def _lt_prepare(raw):
    """Builds every pin that passes a self-test; a refused pin leaves that shape on its own route."""
    wt, pins, need = {}, {}, 0
    for key, (mode, *_) in _LT_PINS.items():
        layer, m = key
        w = raw[layer]
        n, k = w.shape
        try:
            need = max(need, _lt_plan(key, n, k))
            ws = torch.empty(need, device=w.device, dtype=torch.uint8)
            if mode == "row" and layer not in wt:
                wt[layer] = w.t().contiguous()
            weight = wt[layer] if mode == "row" else w
            g = torch.Generator(device=w.device).manual_seed(7 + m)
            x = torch.randn(m, k, generator=g, device=w.device).to(torch.bfloat16)
            got = _lt_run(key, x, weight, ws, n)
            torch.cuda.synchronize()
            ref = x.float() @ w.float().T
            err = float((got.float() - ref).norm() / ref.norm())
            if err < 5e-3:
                pins[key] = weight
            print(f"lt pin {key} self-test error {err:.2e}")
        except Exception as e:
            print(f"lt pin {key} off: {str(e)[:100]}")
    return pins, torch.empty(need, device=next(iter(raw.values())).device, dtype=torch.uint8)


def prepare(weights: Weights):
    global _EXT
    t0 = time.perf_counter()
    if _EXT is None:
        _EXT = _build()
    print(f"extensions ready in {time.perf_counter() - t0:.1f} s")
    raw = {name: w.contiguous() for name, w in weights.items() if name != "router"}
    router = weights["router"]
    hi = router.to(torch.bfloat16).contiguous()
    lo = (router - hi.float()).to(torch.bfloat16).contiguous()
    plain = {
        layer: _cw_encode(raw[layer]) for layer in _CW_PLAN.keys() | _SK8_PLAN.keys()
    }  # None: too many escapes
    cw_enc = {}
    for layer, rows in _CW_PLAN.items():
        cfg = rows[
            0
        ][
            2
        ]  # one stream per layer: every row shares cs, the interleave and (if cs > 1) kps
        enc = plain[layer]
        if enc is not None and cfg[7]:
            enc = _cw_encode_ilv(
                enc, *raw[layer].shape, cfg[3], cfg[1] if cfg[3] > 1 else 1
            )
        cw_enc[layer] = enc
    w12 = {
        layer: _w12_state(plain[layer], *raw[layer].shape, nch, parts, fast, slow)
        for layer, (_, _, nch, parts, fast, slow) in _W12_PLAN.items()
        if plain.get(layer) is not None
    }
    lt_pins, lt_ws = _lt_prepare(raw)
    # sk8 (qkv_gate m 1-8): the 12-bit units rb-major, stage-interleaved for this GPU's grid; one slot buffer of
    # sentinels shared by every sk8 call (each call leaves it as it found it)
    grid = torch.cuda.get_device_properties(router.device).multi_processor_count
    sk8 = {}
    for layer, rows in _SK8_PLAN.items():
        if plain[layer] is not None:
            sk8[layer] = _sk8_encode(
                plain[layer], *raw[layer].shape, grid, rows[0][2][1]
            )
    del plain
    sk8_slots = torch.full(
        (grid * 128,), -1, dtype=torch.int32, device=router.device
    ).view(torch.float32)
    for layer in list(
        sk8
    ):  # a GPU whose grid the kernel cannot partition keeps cw (the launch checks, nothing runs)
        try:
            _EXT.sk8_launch(
                *_SK8_PLAN[layer][0][2],
                torch.zeros(
                    1, raw[layer].shape[1], device=router.device, dtype=torch.bfloat16
                ),
                *sk8[layer],
                sk8_slots,
                torch.empty(
                    1, raw[layer].shape[0], device=router.device, dtype=torch.bfloat16
                ),
                grid,
            )
        except RuntimeError:
            del sk8[layer]
    state = {
        "raw": raw,
        "hi": hi,
        "lt": lt_pins,
        "lt_ws": lt_ws,
        "lo": lo,
        "router_f32": router.contiguous(),
        "rk_w": torch.cat((hi, lo), dim=1).contiguous(),  # rk reads [hi | lo]
        "rk_zc": torch.zeros(8, dtype=torch.int32, device=router.device),  # one monotonic counter per token-tile count
        "rs": {
            "router": _rs_pack([hi, lo]),
            "unpooler": _rs_pack([raw["unpooler"][:1024]]),
        },
        # rs RED 1's tickets: 16 monotonic 64-bit counters, then 16 epoch flags; zeros once, never reset
        "rs_tick": torch.zeros(32, dtype=torch.int64, device=router.device),
        # rt's tickets: 16 monotonic 64-bit counters, then 16 epoch flags; zeros once, never reset
        "rt_tick": torch.zeros(32, dtype=torch.int64, device=router.device),
        # rt's cluster size: one wave needs 14 co-resident clusters of 8, else 28 of 4 (one CTA per SM); 0: cuBLAS
        "rt_cl": next(
            (
                cl
                for cl, need in ((8, 14), (4, 28))
                if all(_EXT.rt_occupancy(nt, cl) >= need for nt in _RT_NT)
            ),
            0,
        ),
        "cw": cw_enc,
        "sk8": sk8,
        "sk8_slots": sk8_slots,
        "sk8_grid": grid,
        "w12": w12,
        "kn": {layer: raw[layer].t().contiguous() for layer in _QUACK_PLAN},
    }
    state["rq"] = _rq_setup(raw["qkv_gate"], grid)
    state["gv"] = _gv_setup(raw["pooler"])
    # First launches here: shared-memory opt-ins and QuACK's compiles stay outside the timed calls.
    k_of = {
        "qkv_gate": 8192,
        "o": 1024,
        "pooler": 8192,
        "unpooler": 4096,
        "router": 8192,
    }
    shapes = [
        (layer, m)
        for plan in (_CW_PLAN, _RS_PLAN, _SK8_PLAN)
        for layer, rows in plan.items()
        for lo_m, hi_m, *_ in rows
        for m in (lo_m, hi_m)
    ]
    shapes += [
        (layer, m)
        for layer, rows in _QUACK_PLAN.items()
        for lo_m, hi_m, _ in rows
        for m in (lo_m, hi_m)
    ]
    shapes += [
        (layer, m) for layer, (lo_m, hi_m) in _SP_RANGE.items() for m in (lo_m, hi_m)
    ]
    shapes += [
        (layer, m)
        for layer, (lo_m, hi_m, *_) in _W12_PLAN.items()
        for m in (lo_m, hi_m)
    ]
    shapes += [
        ("router", m)
        for nt in _RT_NT
        for m in (max(nt - 63, _ROUTER_RT[0]), min(nt, _ROUTER_RT[1]))
    ]
    for layer, m in sorted(set(shapes)):
        n = (
            256
            if layer == "router"
            else 1024
            if layer == "unpooler" and m <= 8
            else raw[layer].shape[0]
        )
        x = torch.zeros(m, k_of[layer], device=router.device, dtype=torch.bfloat16)
        kernel_fn(
            {"x": x, "config": {"m": m, "n": n, "k": k_of[layer], "layer": layer}},
            state,
        )
    torch.cuda.synchronize()
    tensors = [
        t
        for t in (
            *raw.values(),
            hi,
            lo,
            *state["rs"].values(),
            state["rs_tick"],
            *state["kn"].values(),
            state["rt_tick"],
        )
    ]
    tensors += [t for enc in cw_enc.values() if enc is not None for t in enc]
    tensors += [t for enc in sk8.values() for t in enc] + [sk8_slots]
    tensors += [t for enc in w12.values() for t in enc[1:]]
    tensors += list(state["rq"][:3]) if state["rq"] is not None else []
    tensors += list(state["gv"][:3]) if state["gv"] is not None else []
    retained = sum(
        t.untyped_storage().nbytes()
        for t in {t.untyped_storage().data_ptr(): t for t in tensors}.values()
    )
    print(
        f"prepare done in {time.perf_counter() - t0:.1f} s; retained {retained / 2**20:.1f} MiB"
    )
    return state


def kernel_fn(data: Inputs, state: dict):
    x = data["x"]
    m, n, k, layer = (
        data["config"]["m"],
        data["config"]["n"],
        data["config"]["k"],
        data["config"]["layer"],
    )
    if m == 0 or n == 0:
        return torch.empty(
            m,
            n,
            device=x.device,
            dtype=torch.float32 if layer == "router" else torch.bfloat16,
        )
    if layer == "router":
        if m in {1: 1} and (n, k) == (256, 8192):
            out = torch.empty(m, n, device=x.device, dtype=torch.float32)
            _EXT.rg_launch(1, {1: 1}[m], state["router_f32"], x, out)
            return out
        rs = _pick(_RS_PLAN, "router", m)
        if rs is None and 193 <= m <= 256 and (n, k) == (256, 8192):
            ntt = (m + 63) // 64
            splits = min({1: 16, 2: 12, 3: 10, 4: 8}[ntt], torch.cuda.get_device_properties(0).multi_processor_count // (4 * ntt))
            if splits >= 1:
                out = torch.empty(m, n, device=x.device, dtype=torch.float32)
                _EXT.rk_launch(state["rk_w"], x, out, splits, state["rk_zc"])
                return out
        if rs is not None and (n, k) == (256, 8192):
            return _rs_run(*rs, x, state["rs"]["router"], n, state)
        if (
            state["rt_cl"]
            and _ROUTER_RT[0] <= m <= _ROUTER_RT[1]
            and (n, k) == (256, 8192)
        ):
            out = torch.empty(m, n, device=x.device, dtype=torch.float32)
            _EXT.rt_launch(
                x, state["hi"], state["lo"], out, state["rt_tick"], state["rt_cl"]
            )
            return out
        out = torch.mm(x, state["hi"].t(), out_dtype=torch.float32)
        out += torch.mm(x, state["lo"].t(), out_dtype=torch.float32)
        return out
    w = state["raw"][layer]
    lt = state["lt"].get((layer, m))
    if lt is not None and (n, k) == tuple(w.shape):
        return _lt_run((layer, m), x, lt, state["lt_ws"], n)
    if layer == "unpooler" and m in {1: 4} and (n, k) == (1024, 4096):
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        _EXT.rg_launch(0, {1: 4}[m], w, x, out)
        return out
    if layer == "unpooler" and (n, k) == (1024, 4096):
        rs = _pick(_RS_PLAN, "unpooler", m)
        if rs is not None:
            return _rs_run(*rs, x, state["rs"]["unpooler"], n, state)
    wp = _W12_PLAN.get(layer)
    if (
        wp is not None
        and wp[0] <= m <= wp[1]
        and layer in state["w12"]
        and (n, k) == tuple(w.shape)
    ):
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        cfg, *enc = state["w12"][layer]
        _EXT.w12_launch(cfg, x, *enc, out)
        return out
    sk = _pick(_SK8_PLAN, layer, m)
    if sk is not None and layer in state["sk8"] and (n, k) == tuple(w.shape):
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        _EXT.sk8_launch(
            *sk[0], x, *state["sk8"][layer], state["sk8_slots"], out, state["sk8_grid"]
        )
        return out
    gv = state["gv"]
    if gv is not None and layer == "pooler" and m in _GV_M and (n, k) == tuple(w.shape):
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        if _GV_EXT.gv_launch(x, gv[0], gv[1 if m <= 8 else 2], gv[3], out) == 0:
            return out
    cw = _pick(_CW_PLAN, layer, m)
    enc = state["cw"].get(layer)
    if cw is not None and enc is not None and (n, k) == tuple(w.shape):
        return _cw_run(cw[0], x, enc, n)
    rq = state["rq"]
    if rq is not None and layer == "qkv_gate" and m == _RQ_M and (n, k) == tuple(w.shape):
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        if _RQ_EXT.rq_launch(x, *rq, out) == 0:
            return out
    sp = _SP_RANGE.get(layer)
    if sp is not None and sp[0] <= m <= sp[1] and (n, k) == tuple(w.shape):
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        _EXT.sp_launch(x, w, out)
        return out
    q = _pick(_QUACK_PLAN, layer, m)
    if q is not None and (n, k) == tuple(w.shape):
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        gemm_tuned.fn(
            x, state["kn"][layer], out, config=q[0], split_k=1, split_k_mode=0
        )
        return out
    return F.linear(x, w[:n])
