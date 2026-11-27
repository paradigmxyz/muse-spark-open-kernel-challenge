# okc: problem=muse_bf16_proj
"""Candidate dense2_c13 (Direction 8, job 2): C9 (3263a919) with the pooler at exactly 128 and 256 tokens through the explicit cuBLASLt configuration lt_probe_v3 selected (r35/make_c13.py). C9's own docstring:
Candidate dense2_c9 (C4b, C9 dense2_c9: the corrected C4b's selection plus r27-2's selected RS router entry at 128 tokens (router_w1m1s16t8_rs, 1.240 [1.211, 1.259] against R2 in receipt 9c39f82e; r29/rs2.py's kernel text)): C3b (results/dense2_r15b.py 1763c408, C3's selection-only rebuild) with its D8 module from D19 (r20/d19.py e9f16ddb) and R's per-NT forms; D8 entries with a launch setting: {'router_w1m1s16t8_rs': {'IL': 0, 'CAP': 0, 'GRED': 1}}; R per NT (GRED, PIPE): {1: (0, 0), 2: (0, 1), 3: (0, 0), 4: (0, 1)}. Outputs are C3b's bit for bit. C3b's description follows.
Candidate dense2_r15: r04 (results/dense2_r04_select.py, scored 6e4da48609094138, 1.192377x) plus D8 on: qkv_gate_w1m1s8t4@8 1-8; qkv_gate_w1m1s8t4@16 9-16; qkv_gate_w1m1s8t4@32 17-32; o_w1m1s1t8@8 1-8; o_w1m1s1t8@16 9-16; o_w1m1s1t16@32 17-32; pooler_w1m1s4t4@8 1-8; pooler_w1m1s4t4@16 9-16; pooler_w1m1s4t4@32 17-32; unpooler_w2m1s2t6@16 9-16; unpooler_w1m1s2t4@32 17-32. C3b: C3's selection-only rebuild without slice_w2m1s8t8@8 (refuted at decode1 by C3's screen), so the unpooler's slice at m <= 8 keeps r04's D3. Plus r06's R2 at 65 to 128 tokens (RT 2), E1 (the router at 129 to 256 tokens) and E2 (an output row stride in D3's store), below: the C3 composition screen.

  D8  out[m, n] = x[m, k] @ W[n, k]^T on Hopper (_D8_CUDA, sm_90a), for the BF16 projections and for the router (as
      baseline's own hi + lo BF16 split of its FP32 weight, which TASK.md allows at any m), at the token counts
      D8_USE gives:
      - prepare() repacks each weight it uses once (a permutation, BF16 kept) into [64, 64] tiles already in the
        128B-swizzle image; the router's hi and lo first interleave per 32 output rows. Each pipeline stage's weight
        rows are one bulk copy per 64 rows (cp.async.bulk, L2 evict-first); x's tile comes in by 16-byte cp.async,
        tokens beyond m zero-filled, on the same mbarrier.
      - Swap-AB WGMMA: the weight rows are the 64-row M side, x the N side (m rounded up to the config's NT), both
        K-major 128B-swizzled shared-memory tiles; one producer and one to three consumer warpgroups.
      - K is split over a cluster; each rank sums its rows of all ranks' FP32 partials in rank order over distributed
        shared memory and rounds once (BF16; the router adds its hi and lo sums and stores FP32). Deterministic.
      - Token-split configs pair two CTAs on 128 tokens each, sharing every weight tile by multicast.
      - prepare() asks, per (config, NT), whether its whole grid is resident on this GPU
        (cudaOccupancyMaxActiveClusters); only resident ones run. Every other call, and any failure to build or run
        D8, keeps r04's path.

  R2  router, 65 <= M <= 128: r06's _ROUTER2_CUDA kernel (results/dense2_r06_router2.py; its description below), RT 2
      only (ROUTER2_MAX_M = 128), as r06's paired run selected and r09 kept: 1.055-1.086x against r04 at 65, 100
      and 128 tokens (r06), 1.079x at 128 (r09). Not resident, or any other M, layout, dtype or device: D2.
  E1  router, 129 <= M <= 256: D2's GEMM against [hi^T | lo^T] as ROUTER_SPLITS = 4 K chunks of 2048 in one batched
      cuBLAS GEMM (torch.bmm, BF16 in, FP32 accumulation and output; x and the packed weight as strided views, no
      copy) into [4, M, 512] FP32 partials, then one kernel (_ROUTER_CUDA's router_reduce) that sums each output's
      four hi partials in K order, its four lo partials likewise, then hi + lo, every add in FP32. Two kernels in
      place of D2's three (cuBLAS's split-K GEMM, its reduce, the FP32 add). prepare() runs E1 once on zeros at 129
      and 256 tokens; a failure there prints "E1 disabled" and keeps D2.
  E2  D3's store takes an output row stride (decoder-fusion's frozen seam contract 04aa562d): ext.proj_ld(id, wp, x,
      out, m, stream, ldo) writes row t of the [m, N] result at out + t * ldo elements and nothing else of the buffer;
      it rejects ldo < N, ldo % 8 != 0, ldo > 2^24, an out address not 16-byte aligned and an out span overlapping
      x's or the weights'. ext.proj is ldo = N, unchecked as before. For callers writing into a wider buffer (the
      decoder's unpooler slice at row stride 8192, M <= 8). kernel_fn's own calls are contiguous, as before.

r06's R2, as r06 describes it (here at most ROUTER2_MAX_M = 128 tokens, RT 2):

  R2  router, 65 <= M <= 256 (_ROUTER2_CUDA): R's packed hi and lo and operand scheme on larger tiles, in place of
      D2's cuBLAS split-K GEMM, its reduction kernel and the FP32 half-sum (three launches). A cluster of 8 CTAs
      owns 2 row tiles (4 above 128 tokens) and 64 tokens, its CTAs splitting K; each warp streams its own weight
      bytes into registers, the token tile's x passes through a ring of shared-memory stages, and the partials are
      summed in a fixed order (a row tile's warps, then the cluster's CTAs over distributed shared memory). At most
      16 clusters; two CTAs fit on an SM. A grid that cannot be resident at once on this GPU, or any other M,
      layout, dtype or device, keeps D2.

r04's description, unchanged for every other call:

Candidate dense2_r04: r01 (results/dense2_r01_router.py) plus r02's D3 kernel where r02's check measured a gain.

  R   router, 1 <= M <= 32 (_ROUTER_CUDA): out = x @ (hi + lo)^T in one launch, with hi and lo baseline's own BF16
      halves of the FP32 weight (TASK.md allows the split at any m), BF16 MMA with FP32 accumulation, hi then lo
      into the same accumulator. prepare() stores hi and lo once more in the kernel's fragment order (a bit
      permutation, no rounding). The 16 row tiles of 16 outputs each run on a cluster of 8 CTAs splitting K;
      warps reduce through shared memory and the cluster through distributed shared memory, both in a fixed order:
      no atomics, workspace or zeroing launch. M = 1 thus leaves FP32 F.linear for the split, as M >= 2 did in s02.
      Any other M, layout, dtype or device, or a GPU other than Hopper, keeps s02's router path below.
  D3  qkv_gate up to 16 tokens and the unpooler's 1024-row slice (up to 8 tokens), the shapes where r02's check
      (cd3a7c0cd3874966) ran faster than r01's (fb8f278a9e4f467c); o, the pooler, the whole unpooler and qkv_gate
      above 16 tokens keep s02's path (_PROJ_CUDA, byte-identical to r02's, still builds all of them):
      out = x @ W^T in one launch per call, R's
      operand scheme with one BF16 plane, FP32 accumulation and one BF16 rounding. prepare() stores each weight once
      more in fragment order (a permutation). A CTA owns 8 row tiles (the unpooler's 1024-row slice: 2) and a K
      slice, its warps stream their weight rows two 4 KiB chunks ahead; the CTAs splitting K form a cluster that
      sums the partials over distributed shared memory in a fixed order. This replaces cuBLAS's split-K GEMM plus
      its separate reduction kernel (and, at M = 1, D1's GEMV). A kernel whose grid cannot be resident at once on
      this GPU (cudaOccupancyMaxActiveClusters), or any other M, layout, dtype or device, keeps s02's path.

s02's description, unchanged for every other shape:

Candidate: baseline.py (SGLang's dense projections at a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f) with two
changes on disjoint shapes, each dispatched on shapes and layout only:

  D1  M = 1, for qkv_gate, o, pooler and the unpooler's 1024-row slice: SGLang's Hopper single-token BF16 GEMV
      (sglang.kernels.ops.gemm.hopper_bf16_gemv, the kernel behind --bf16-gemm-backend gemv, which is not the
      default), called directly. BF16 weights and activations, FP32 accumulation, one BF16 rounding. Any other
      shape, layout, dtype or device, or a GPU other than Hopper, takes baseline's _bf16_gemm_dispatch_impl.
  D2  router above 1 token: one BF16 GEMM with FP32 output against [hi^T | lo^T] ([8192, 512], baseline's own
      two halves packed side by side in prepare), then the FP32 sum of its two 256-column halves, in place of two
      GEMMs and an FP32 add. Baseline (and SGLang) split only above ROUTER_FP32_MAX_TOKENS = 8 tokens; the
      problem allows the hi + lo split at any m (TASK.md). At 1 token the router stays baseline's FP32 F.linear.

Nothing is patched: the dispatcher's backend globals are untouched.

baseline.py's description:

SGLang's dense projections for Muse Spark Open on H200, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f:

  qkv_gate, o, pooler    bf16_gemm_dispatch (cuBLAS on H200)
  unpooler               bf16_gemm_dispatch: up to 8 tokens on this GPU's 1/8 slice of the
                         weight, above that on the whole weight
  router                 FP32 weight: F.linear in FP32 up to 8 tokens, above that two BF16
                         GEMMs on a hi/lo split of the weight with FP32 accumulation
                         (MuseSpark1xRouter.forward_split2)

Differs from SGLang: the sliced unpooler's all-gather is not run.
"""

from typing import TypedDict

import hashlib

import torch
import torch.nn.functional as F
from sglang.kernels.ops.gemm.hopper_bf16_gemv import hopper_bf16_gemv, use_hopper_bf16_gemv
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl



class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]; up to 8 tokens, only rows 0-1023 (this GPU's slice)
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [M, K]
    config: Config


# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# D1: (N, K) of each BF16 layer at M = 1, where the unpooler is its first 1024 rows.
GEMV_SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (1024, 4096)}
# R: the router's (N, K) and the token counts its kernel takes.
ROUTER_N, ROUTER_K, ROUTER_MAX_M = 256, 8192, 32
# R2: the token counts its kernel takes; RT = 2 up to ROUTER2_RT2_M tokens (fits bit 28), RT = 4 above (bit 29).
# C3: RT 2 only, as r09 (r06's paired run: RT 2 faster than r04, RT 4 slower at 200-256 tokens).
ROUTER2_MIN_M, ROUTER2_RT2_M, ROUTER2_MAX_M = 65, 128, 128
# E1: the token counts it takes (above R2's), and its K chunks (router_reduce's SPLITS).
ROUTER_E1_MIN_M, ROUTER_E1_MAX_M, ROUTER_SPLITS = 129, 256, 4
# D3: kernel id in _PROJ_CUDA and (N, K) per BF16 weight; the unpooler's slice (up to 8 tokens) has its own kernel.
PROJ_SHAPES = {"qkv_gate": (0, 2304, 8192), "o": (1, 8192, 1024), "pooler": (2, 4096, 8192),
               "unpooler_slice": (3, 1024, 4096), "unpooler": (4, 8192, 4096)}
PROJ_MAX_M = 32
# The D3 kernels kernel_fn launches, with the most tokens each takes (r02's check: faster than r01 there).
PROJ_USE = {"qkv_gate": 16, "unpooler_slice": 8}
# D8: per config (layer, rows (the router's: interleaved hi/lo), k, consumer warpgroups, 64-row tiles per warpgroup,
# CTAs splitting K, pipeline stages, token buckets NT, CTAs splitting the tokens), and the token counts (first,
# last) each config takes; the unpooler's 1024-row slice serves up to 8 tokens.
D8_CONFIGS = {'qkv_gate_w1m1s8t4@8': ('qkv_gate', 2304, 8192, 1, 1, 8, 4, (8,), 1, 0, 0, 0), 'qkv_gate_w1m1s8t4@16': ('qkv_gate', 2304, 8192, 1, 1, 8, 4, (16,), 1, 0, 0, 0), 'qkv_gate_w1m1s8t4@32': ('qkv_gate', 2304, 8192, 1, 1, 8, 4, (32,), 1, 0, 0, 0), 'o_w1m1s1t8@8': ('o', 8192, 1024, 1, 1, 1, 8, (8,), 1, 0, 0, 0), 'o_w1m1s1t8@16': ('o', 8192, 1024, 1, 1, 1, 8, (16,), 1, 0, 0, 0), 'o_w1m1s1t16@32': ('o', 8192, 1024, 1, 1, 1, 16, (32,), 1, 0, 0, 0), 'pooler_w1m1s4t4@8': ('pooler', 4096, 8192, 1, 1, 4, 4, (8,), 1, 0, 0, 0), 'pooler_w1m1s4t4@16': ('pooler', 4096, 8192, 1, 1, 4, 4, (16,), 1, 0, 0, 0), 'pooler_w1m1s4t4@32': ('pooler', 4096, 8192, 1, 1, 4, 4, (32,), 1, 0, 0, 0), 'unpooler_w2m1s2t6@16': ('unpooler', 8192, 4096, 2, 1, 2, 6, (16,), 1, 0, 0, 0), 'unpooler_w1m1s2t4@32': ('unpooler', 8192, 4096, 1, 1, 2, 4, (32,), 1, 0, 0, 0), 'router_w1m1s16t8_rs': ('router', 512, 8192, 1, 1, 16, 8, (128,), 1, 0, 0, 1)}
D8_USE = {'qkv_gate_w1m1s8t4@8': (1, 8), 'qkv_gate_w1m1s8t4@16': (9, 16), 'qkv_gate_w1m1s8t4@32': (17, 32), 'o_w1m1s1t8@8': (1, 8), 'o_w1m1s1t8@16': (9, 16), 'o_w1m1s1t16@32': (17, 32), 'pooler_w1m1s4t4@8': (1, 8), 'pooler_w1m1s4t4@16': (9, 16), 'pooler_w1m1s4t4@32': (17, 32), 'unpooler_w2m1s2t6@16': (9, 16), 'unpooler_w1m1s2t4@32': (17, 32), 'router_w1m1s16t8_rs': (128, 128)}

_ROUTER_CUDA = r"""
// dense2 router: out[m, 256] FP32 = x[m, 8192] BF16 @ (hi + lo)^T, hi and lo BF16 [256, 8192], 1 <= m <= 32.
// mma.sync m16n8k16 with the weight rows as the M side (16 per row tile) and the tokens as the N side (8 per n-tile).
// Within each 32-wide k block, lane (g, t) = (lane / 4, lane % 4) feeds logical k {2t, 2t+1, 2t+8, 2t+9} of step s
// from physical k 8t + 4s + {0, 1, 2, 3}, for A and B alike, so each lane's operands are 16 contiguous bytes of a
// weight row and of a token row. Grid: 16 row tiles x a cluster of 8 CTAs (K 1024 each); 8 warps per CTA (K 128).
#include <cstdint>
#include <stdexcept>
#include <cuda_runtime.h>

namespace dense2_router {
constexpr int N = 256, K = 8192, ROW_TILES = N / 16, CLUSTER = 8, WARPS = 8, THREADS = WARPS * 32, MAX_M = 32;
constexpr int K_CTA = K / CLUSTER, K_WARP = K_CTA / WARPS, KB = K_WARP / 32;
// A staged token row: K_CTA BF16 plus 64 bytes, so a fragment read (8 rows x 4 lanes x 16 bytes) hits 32 banks.
constexpr int XS_STRIDE = K_CTA * 2 + 64;
// Packed weight, in 16-byte units: [ROW_TILES][CLUSTER][WARPS][KB][plane 2][half 2][lane 32]; 8 KiB per warp.
constexpr int WARP_UINT4 = KB * 2 * 2 * 32;
static_assert(K_WARP % 32 == 0 && XS_STRIDE % 16 == 0, "tiling");

constexpr int smem_bytes(int m, int nt) { return m * XS_STRIDE + (WARPS + 1) * nt * 32 * 16; }

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Wait until at most n of this thread's cp.async groups are still in flight (n 0..3, a constant once unrolled).
__device__ __forceinline__ void cp_async_wait_pending(int n) {
  if (n >= 3) asm volatile("cp.async.wait_group 3;\n" ::: "memory");
  else if (n == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
  else if (n == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
  else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t cluster_id() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(r));
  return r;
}

// The cluster's CTAs see each other's shared-memory writes made before the barrier.
__device__ __forceinline__ void cluster_sync_release_acquire() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

// Execution only: no memory ordering, so the output stores need not drain first.
__device__ __forceinline__ void cluster_sync_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

// The float at the same shared-memory offset as `local`, in the cluster CTA of the given rank.
__device__ __forceinline__ float ld_dsmem(const float* local, uint32_t rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
               : "=r"(remote)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(local))), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(remote) : "memory");
  return v;
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int NT, bool PIPE>
__global__ void __cluster_dims__(CLUSTER, 1, 1) __launch_bounds__(THREADS, 2)
router_kernel(const uint4* __restrict__ wp, const char* __restrict__ x, float* __restrict__ out, int m) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int rank = static_cast<int>(cluster_rank()), rt = static_cast<int>(cluster_id());
  // The warp's 8 KiB of hi and lo, every load issued before any is used.
  const uint4* wsrc = wp + (static_cast<size_t>(rt * CLUSTER + rank) * WARPS + warp) * WARP_UINT4 + lane;
  uint4 wf[KB][2][2];
#pragma unroll
  for (int j = 0; j < KB; ++j)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int h = 0; h < 2; ++h) wf[j][p][h] = __ldg(wsrc + ((j * 2 + p) * 2 + h) * 32);
  // This CTA's K slice of the m token rows.
  const uint32_t xs = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const char* xsrc = x + static_cast<size_t>(rank) * K_CTA * 2;
  if constexpr (PIPE) {
    // C4b: the warp's own K_WARP columns of the m rows, one cp.async group per 32-column k block (R's layout).
    constexpr int BCH = 32 * 2 / 16;  // 16-byte chunks per row per k block
#pragma unroll
    for (int j = 0; j < KB; ++j) {
      for (int i = lane; i < m * BCH; i += 32) {
        const int row = i / BCH, c = (warp * K_WARP + j * 32) * 2 / 16 + i % BCH;
        cp_async16(xs + row * XS_STRIDE + c * 16, xsrc + static_cast<size_t>(row) * K * 2 + c * 16);
      }
      cp_async_commit();
    }
  } else {
    constexpr int CHUNKS = K_CTA * 2 / 16;
    for (int i = threadIdx.x; i < m * CHUNKS; i += THREADS)
      cp_async16(xs + (i / CHUNKS) * XS_STRIDE + (i % CHUNKS) * 16, xsrc + static_cast<size_t>(i / CHUNKS) * K * 2 +
                 (i % CHUNKS) * 16);
    cp_async_wait_all();
    __syncthreads();
  }
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KB; ++j) {
    if constexpr (PIPE) {
      cp_async_wait_pending(KB - 1 - j);  // this lane's copies of k blocks 0 .. j have landed
      __syncwarp();                       // and every lane's: the warp's block j of x is in shared memory
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = nt * 8 + g;
      uint4 q = make_uint4(0u, 0u, 0u, 0u);
      if (n < m) q = *reinterpret_cast<const uint4*>(smem + n * XS_STRIDE + (warp * K_WARP + j * 32 + t * 8) * 2);
#pragma unroll
      for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint4 r0 = wf[j][p][0], r1 = wf[j][p][1];  // rows g and g + 8
          mma_bf16(acc[nt], s ? r0.z : r0.x, s ? r1.z : r1.x, s ? r0.w : r0.y, s ? r1.w : r1.y, s ? q.z : q.x,
                   s ? q.w : q.y);
        }
    }
  }
  // Warps, then the cluster's CTAs, each summed in a fixed order.
  float4* red = reinterpret_cast<float4*>(smem + m * XS_STRIDE);  // [WARPS][NT][32]
  float4* part = red + WARPS * NT * 32;                            // [NT][32]
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
    red[(warp * NT + nt) * 32 + lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
  __syncthreads();
  if (threadIdx.x < NT * 32) {
    float4 s = red[threadIdx.x];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const float4 v = red[w * NT * 32 + threadIdx.x];
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    part[threadIdx.x] = s;
  }
  cluster_sync_release_acquire();
  // Each CTA finishes 16 * NT of the row tile's 128 * NT sums. Float f is c[f % 4] of lane (f / 4) % 32 of n-tile
  // f / 128: output row g + 8 (f % 4 / 2), token 2t + f % 2 of the n-tile.
  if (threadIdx.x < 16 * NT) {
    const int f = rank * 16 * NT + threadIdx.x;
    const float* pf = reinterpret_cast<const float*>(part) + f;
    float s = ld_dsmem(pf, 0);
#pragma unroll
    for (int r = 1; r < CLUSTER; ++r) s += ld_dsmem(pf, r);
    const int l = (f >> 2) & 31, row = rt * 16 + (l >> 2) + 8 * ((f >> 1) & 1), tok = (f >> 7) * 8 + 2 * (l & 3) + (f & 1);
    if (tok < m) out[tok * N + row] = s;
  }
  cluster_sync_relaxed();  // no CTA leaves while another still reads its shared memory
}

// C4b: R without a cluster. The row tile's 8 K ranks are consecutive CTAs; each publishes its warp-reduced partials
// (part: NT x 32 float4) to its slab [rt][rank], and the last arriver sums the 8 slabs in R's order (rank 0's value,
// then 1..7), stores every one of the tile's 128 * NT sums and resets the tile's counter.
template <int NT, bool PIPE>
__global__ void __launch_bounds__(THREADS, 2)
router_gred_kernel(const uint4* __restrict__ wp, const char* __restrict__ x, float* __restrict__ out, int m,
                   float* __restrict__ ws, unsigned int* __restrict__ ctr) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int rank = static_cast<int>(blockIdx.x % CLUSTER), rt = static_cast<int>(blockIdx.x / CLUSTER);
  // The warp's 8 KiB of hi and lo, every load issued before any is used.
  const uint4* wsrc = wp + (static_cast<size_t>(rt * CLUSTER + rank) * WARPS + warp) * WARP_UINT4 + lane;
  uint4 wf[KB][2][2];
#pragma unroll
  for (int j = 0; j < KB; ++j)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int h = 0; h < 2; ++h) wf[j][p][h] = __ldg(wsrc + ((j * 2 + p) * 2 + h) * 32);
  // This CTA's K slice of the m token rows.
  const uint32_t xs = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const char* xsrc = x + static_cast<size_t>(rank) * K_CTA * 2;
  if constexpr (PIPE) {
    // C4b: the warp's own K_WARP columns of the m rows, one cp.async group per 32-column k block (R's layout).
    constexpr int BCH = 32 * 2 / 16;  // 16-byte chunks per row per k block
#pragma unroll
    for (int j = 0; j < KB; ++j) {
      for (int i = lane; i < m * BCH; i += 32) {
        const int row = i / BCH, c = (warp * K_WARP + j * 32) * 2 / 16 + i % BCH;
        cp_async16(xs + row * XS_STRIDE + c * 16, xsrc + static_cast<size_t>(row) * K * 2 + c * 16);
      }
      cp_async_commit();
    }
  } else {
    constexpr int CHUNKS = K_CTA * 2 / 16;
    for (int i = threadIdx.x; i < m * CHUNKS; i += THREADS)
      cp_async16(xs + (i / CHUNKS) * XS_STRIDE + (i % CHUNKS) * 16, xsrc + static_cast<size_t>(i / CHUNKS) * K * 2 +
                 (i % CHUNKS) * 16);
    cp_async_wait_all();
    __syncthreads();
  }
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KB; ++j) {
    if constexpr (PIPE) {
      cp_async_wait_pending(KB - 1 - j);  // this lane's copies of k blocks 0 .. j have landed
      __syncwarp();                       // and every lane's: the warp's block j of x is in shared memory
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = nt * 8 + g;
      uint4 q = make_uint4(0u, 0u, 0u, 0u);
      if (n < m) q = *reinterpret_cast<const uint4*>(smem + n * XS_STRIDE + (warp * K_WARP + j * 32 + t * 8) * 2);
#pragma unroll
      for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint4 r0 = wf[j][p][0], r1 = wf[j][p][1];  // rows g and g + 8
          mma_bf16(acc[nt], s ? r0.z : r0.x, s ? r1.z : r1.x, s ? r0.w : r0.y, s ? r1.w : r1.y, s ? q.z : q.x,
                   s ? q.w : q.y);
        }
    }
  }
  // Warps, then the cluster's CTAs, each summed in a fixed order.
  float4* red = reinterpret_cast<float4*>(smem + m * XS_STRIDE);  // [WARPS][NT][32]
  float4* part = red + WARPS * NT * 32;                            // [NT][32]
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
    red[(warp * NT + nt) * 32 + lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
  __syncthreads();
  if (threadIdx.x < NT * 32) {
    float4 s = red[threadIdx.x];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const float4 v = red[w * NT * 32 + threadIdx.x];
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    part[threadIdx.x] = s;
  }
  __syncthreads();  // part[] complete
  float* const slabs = ws + static_cast<size_t>(rt) * CLUSTER * NT * 128;
  if (threadIdx.x < NT * 32)
    reinterpret_cast<float4*>(slabs + static_cast<size_t>(rank) * NT * 128)[threadIdx.x] = part[threadIdx.x];
  __threadfence();  // this thread's slab store, visible GPU-wide before the CTA arrives
  __syncthreads();
  int last = 0;
  if (threadIdx.x == 0) last = atomicAdd(ctr + rt, 1u) == static_cast<unsigned int>(CLUSTER - 1);
  if (!__syncthreads_or(last)) return;
  __threadfence();  // every rank's slab, published before its arrival, is read after this CTA's arrival
#pragma unroll 1
  for (int f = threadIdx.x; f < 128 * NT; f += THREADS) {
    float s = __ldcg(slabs + f);
#pragma unroll
    for (int r = 1; r < CLUSTER; ++r) s += __ldcg(slabs + static_cast<size_t>(r) * NT * 128 + f);
    const int l = (f >> 2) & 31, row = rt * 16 + (l >> 2) + 8 * ((f >> 1) & 1), tok = (f >> 7) * 8 + 2 * (l & 3) + (f & 1);
    if (tok < m) out[tok * N + row] = s;
  }
  if (threadIdx.x == 0) ctr[rt] = 0u;  // every rank has arrived: the counter is 0 again for the next launch
}

template <typename Kernel>
void set_smem(Kernel kernel, int nt) {
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes(8 * nt, nt)) != cudaSuccess)
    throw std::runtime_error("dense2_router: cudaFuncSetAttribute failed");
}

// C4b: a GRED form's workspace (16 row tiles x 8 ranks x NT x 128 floats) and its 16 counters, zeroed, per NT, allocated at
// the first call (prepare's warm-up).
struct RouterWs {
  float* f = nullptr;
  unsigned int* c = nullptr;
};
inline void router_ws(RouterWs& w, int nt) {
  if (w.f) return;
  if (cudaMalloc(&w.f, sizeof(float) * ROW_TILES * CLUSTER * nt * 128) != cudaSuccess ||
      cudaMalloc(&w.c, sizeof(unsigned int) * ROW_TILES) != cudaSuccess ||
      cudaMemset(w.c, 0, sizeof(unsigned int) * ROW_TILES) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
    throw std::runtime_error("dense2_router: GRED workspace");
}
}  // namespace dense2_router

void dense2_router_init() {
  using namespace dense2_router;
  set_smem(router_kernel<1, false>, 1);
  set_smem(router_kernel<2, true>, 2);
  set_smem(router_kernel<3, false>, 3);
  set_smem(router_kernel<4, true>, 4);
}

void dense2_router_launch(int64_t wp, int64_t x, int64_t out, int64_t m, int64_t stream) {
  using namespace dense2_router;
  if (m < 1 || m > MAX_M) throw std::runtime_error("dense2_router: m out of range");
  const int nt = static_cast<int>((m + 7) / 8), smem = smem_bytes(static_cast<int>(m), nt);
  auto w = reinterpret_cast<const uint4*>(wp);
  auto xp = reinterpret_cast<const char*>(x);
  auto o = reinterpret_cast<float*>(out);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  const int mi = static_cast<int>(m);
  if (nt == 1) router_kernel<1, false><<<ROW_TILES * CLUSTER, THREADS, smem, s>>>(w, xp, o, mi);
  if (nt == 2) router_kernel<2, true><<<ROW_TILES * CLUSTER, THREADS, smem, s>>>(w, xp, o, mi);
  if (nt == 3) router_kernel<3, false><<<ROW_TILES * CLUSTER, THREADS, smem, s>>>(w, xp, o, mi);
  if (nt == 4) router_kernel<4, true><<<ROW_TILES * CLUSTER, THREADS, smem, s>>>(w, xp, o, mi);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

// E1 (dense2_r15): the router at 129 to 256 tokens from SPLITS batched partial GEMMs (cuBLAS, BF16 in, FP32 out),
// p [SPLITS][m][2N] FP32, token row t of batch s holding x[t, K chunk s] @ [hi | lo]^T. One thread per 4 adjacent
// outputs: the hi partials in K order, the lo partials likewise, then hi + lo, every add in FP32 (nothing multiplies,
// so nothing contracts into an FMA).
namespace dense2_router {
constexpr int SPLITS = 4, REDUCE_THREADS = 128, E1_MAX_M = 256;

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void __launch_bounds__(REDUCE_THREADS) reduce_kernel(const float4* __restrict__ p, float4* __restrict__ out,
                                                                int m) {
  // out's float4 i: token i / (N / 4), columns 4 (i % (N / 4)) + [0, 4).
  const int i = blockIdx.x * REDUCE_THREADS + threadIdx.x;
  if (i >= m * (N / 4)) return;
  const float4* row = p + static_cast<size_t>(i / (N / 4)) * (N / 2) + i % (N / 4);
  const size_t batch = static_cast<size_t>(m) * (N / 2);  // one batch's float4s
  float4 h[SPLITS], l[SPLITS];
#pragma unroll
  for (int s = 0; s < SPLITS; ++s) {
    h[s] = row[s * batch];
    l[s] = row[s * batch + N / 4];
  }
  float4 hi = h[0], lo = l[0];
#pragma unroll
  for (int s = 1; s < SPLITS; ++s) {
    hi = add4(hi, h[s]);
    lo = add4(lo, l[s]);
  }
  out[i] = add4(hi, lo);
}
}  // namespace dense2_router

void dense2_router_reduce(int64_t p, int64_t out, int64_t m, int64_t splits, int64_t stream) {
  using namespace dense2_router;
  if (m < 1 || m > E1_MAX_M || splits != SPLITS)
    throw std::runtime_error("dense2_router_reduce: m or splits out of range");
  if (p % 16 != 0 || out % 16 != 0) throw std::runtime_error("dense2_router_reduce: pointers not 16-byte aligned");
  const int n4 = static_cast<int>(m) * (N / 4);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  reduce_kernel<<<(n4 + REDUCE_THREADS - 1) / REDUCE_THREADS, REDUCE_THREADS, 0, s>>>(
      reinterpret_cast<const float4*>(p), reinterpret_cast<float4*>(out), static_cast<int>(m));
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
"""

_PROJ_CUDA = r"""
// dense2 D3: out[m, N] BF16 = x[m, K] BF16 @ W[N, K]^T for 1 <= m <= 32, FP32 accumulation, one BF16 rounding.
// The router kernel's operand scheme with one plane: W packed as [N/16 row tiles][K/32 k blocks][half 2][lane 32] x
// 16 bytes, lane (g, t) of half h holding row 16 rt + 8 h + g, columns 32 kb + 8 t + [0, 8). A CTA owns RT row tiles
// and a K_CTA slice of K, each of its RT * WK warps one row tile and K_CTA / WK of the slice, streamed in chunks of
// 128 k (8 x 16-byte loads per lane) two chunks ahead. The CLUSTER CTAs of a row group split K and reduce over DSMEM
// in a fixed order: (rank, warp) ascending, then one BF16 rounding. Uses dense2_router's device helpers.
#include <cuda_bf16.h>

namespace dense2_proj {
using dense2_router::cluster_id;
using dense2_router::cluster_rank;
using dense2_router::cluster_sync_relaxed;
using dense2_router::cluster_sync_release_acquire;
using dense2_router::cp_async16;
using dense2_router::cp_async_wait_all;
using dense2_router::ld_dsmem;
using dense2_router::mma_bf16;

template <int N_, int K_, int RT_, int WK_, int K_CTA_, int CLUSTER_>
struct Shape {
  static constexpr int N = N_, K = K_, RT = RT_, WK = WK_, K_CTA = K_CTA_, CLUSTER = CLUSTER_;
  static constexpr int WARPS = RT * WK, THREADS = WARPS * 32, K_WARP = K_CTA / WK, CHUNKS = K_WARP / 128;
  static constexpr int ROW_GROUPS = N / (16 * RT), CTAS = ROW_GROUPS * CLUSTER, XS_STRIDE = K_CTA * 2 + 64;
  static_assert(K == K_CTA * CLUSTER && K_WARP % 128 == 0 && N % (16 * RT) == 0 && CLUSTER <= 8, "tiling");
};
using Qkv = Shape<2304, 8192, 8, 1, 1024, 8>;
using O = Shape<8192, 1024, 8, 1, 512, 2>;
using Pooler = Shape<4096, 8192, 8, 1, 1024, 8>;
using UnpoolSlice = Shape<1024, 4096, 2, 4, 1024, 4>;
using Unpool = Shape<8192, 4096, 8, 1, 1024, 4>;

// Partials, [WARPS][NT * 8 tokens][PS_STRIDE] floats with row r of the warp's tile at r: the fragment writes (rows
// g, g + 8; tokens 2t, 2t + 1) of a warp land in 32 distinct banks.
constexpr int PS_STRIDE = 20;

template <class S, int NT>
constexpr int smem_bytes(int m) {
  return m * S::XS_STRIDE > S::WARPS * NT * 8 * PS_STRIDE * 4 ? m * S::XS_STRIDE : S::WARPS * NT * 8 * PS_STRIDE * 4;
}

__device__ __forceinline__ void load_chunk(uint4 (&w)[8], const uint4* src, int c) {
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i] = __ldg(src + (c * 8 + i) * 32);  // k block 4c + i / 2, half i % 2
}

template <class S, int NT>
__global__ void __cluster_dims__(S::CLUSTER, 1, 1) __launch_bounds__(S::THREADS, 2)
proj_kernel(const uint4* __restrict__ wp, const char* __restrict__ x, unsigned short* __restrict__ out, int m,
            int ldo) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int rank = static_cast<int>(cluster_rank()), rg = static_cast<int>(cluster_id());
  const int rt = rg * S::RT + warp / S::WK, ks = warp % S::WK;
  const uint4* wsrc =
      wp + (static_cast<size_t>(rt) * (S::K / 32) + rank * (S::K_CTA / 32) + ks * (S::K_WARP / 32)) * 64 + lane;
  uint4 wa[8], wb[8];
  load_chunk(wa, wsrc, 0);
  if (S::CHUNKS > 1) load_chunk(wb, wsrc, 1);
  // This CTA's K slice of the m token rows.
  const uint32_t xs = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const char* xsrc = x + static_cast<size_t>(rank) * S::K_CTA * 2;
  constexpr int CHUNKS16 = S::K_CTA * 2 / 16;
  for (int i = threadIdx.x; i < m * CHUNKS16; i += S::THREADS)
    cp_async16(xs + (i / CHUNKS16) * S::XS_STRIDE + (i % CHUNKS16) * 16,
               xsrc + static_cast<size_t>(i / CHUNKS16) * S::K * 2 + (i % CHUNKS16) * 16);
  cp_async_wait_all();
  __syncthreads();
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int c = 0; c < S::CHUNKS; ++c) {
    uint4(&w)[8] = (c & 1) ? wb : wa;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 r0 = w[2 * j], r1 = w[2 * j + 1];  // rows g and g + 8
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int n = nt * 8 + g;
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (n < m)
          q = *reinterpret_cast<const uint4*>(smem + n * S::XS_STRIDE + (ks * S::K_WARP + c * 128 + j * 32 + t * 8) * 2);
        mma_bf16(acc[nt], r0.x, r1.x, r0.y, r1.y, q.x, q.y);
        mma_bf16(acc[nt], r0.z, r1.z, r0.w, r1.w, q.z, q.w);
      }
    }
    if (c + 2 < S::CHUNKS) load_chunk(w, wsrc, c + 2);
  }
  __syncthreads();  // every warp is done with the staged x: its space now holds the partials
  float* ps = reinterpret_cast<float*>(smem);
  float* mine = ps + warp * NT * 8 * PS_STRIDE;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mine[(nt * 8 + 2 * t) * PS_STRIDE + g] = acc[nt][0];
    mine[(nt * 8 + 2 * t + 1) * PS_STRIDE + g] = acc[nt][1];
    mine[(nt * 8 + 2 * t) * PS_STRIDE + g + 8] = acc[nt][2];
    mine[(nt * 8 + 2 * t + 1) * PS_STRIDE + g + 8] = acc[nt][3];
  }
  if constexpr (S::CLUSTER > 1) cluster_sync_release_acquire(); else __syncthreads();
  // This CTA's share of the row group's outputs: e = (token * RT + row tile) * 16 + row, rows contiguous per token;
  // token t's row starts at out + t * ldo.
  constexpr int E_CTA = NT * 8 * S::RT * 16 / S::CLUSTER;
  for (int e = rank * E_CTA + static_cast<int>(threadIdx.x); e < (rank + 1) * E_CTA; e += S::THREADS) {
    const int tok = e / (S::RT * 16), rr = e % (S::RT * 16), r = rr & 15;
    if (tok < m) {
      const int base = (rr >> 4) * S::WK * NT * 8 * PS_STRIDE + tok * PS_STRIDE + r;
      float s = 0.f;
#pragma unroll
      for (int rk = 0; rk < S::CLUSTER; ++rk)
#pragma unroll
        for (int kw = 0; kw < S::WK; ++kw) {
          const float* p = ps + base + kw * NT * 8 * PS_STRIDE;
          s += S::CLUSTER > 1 ? ld_dsmem(p, rk) : *p;
        }
      out[static_cast<size_t>(tok) * ldo + rg * S::RT * 16 + rr] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
    }
  }
  if constexpr (S::CLUSTER > 1) cluster_sync_relaxed();  // no CTA leaves while another still reads its partials
}

template <class S, int NT>
int fits(int m_max) {
  if (cudaFuncSetAttribute(proj_kernel<S, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_bytes<S, NT>(m_max)) != cudaSuccess)
    throw std::runtime_error("dense2_proj: cudaFuncSetAttribute failed");
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(S::CTAS);
  config.blockDim = dim3(S::THREADS);
  config.dynamicSmemBytes = smem_bytes<S, NT>(m_max);
  int clusters = 0;
  if (cudaOccupancyMaxActiveClusters(&clusters, proj_kernel<S, NT>, &config) != cudaSuccess)
    throw std::runtime_error("dense2_proj: cudaOccupancyMaxActiveClusters failed");
  return clusters >= S::ROW_GROUPS ? 1 : 0;  // the whole grid resident at once
}

// ldo: out's row stride in elements; 0 is N (proj: a contiguous [m, N], unchecked as before). A strided call (proj_ld)
// needs ldo >= N, ldo % 8 == 0, ldo <= 2^24, out 16-byte aligned, and out's span apart from x's and the weights'
// (CTAs store while others may still be reading x). Only row t's N elements at out + t * ldo are written.
template <class S, int NT>
void launch(int64_t wp, int64_t x, int64_t out, int m, int64_t ldo, cudaStream_t stream) {
  if (ldo == 0) {
    ldo = S::N;
  } else {
    const int64_t out_end = out + ((m - 1) * ldo + S::N) * 2;
    if (ldo < S::N || ldo % 8 != 0 || ldo > (1 << 24) || out % 16 != 0)
      throw std::runtime_error("dense2_proj: output row stride or out alignment invalid");
    if ((out < x + static_cast<int64_t>(m) * S::K * 2 && x < out_end) ||
        (out < wp + static_cast<int64_t>(S::N) * S::K * 2 && wp < out_end))
      throw std::runtime_error("dense2_proj: out overlaps x or the weights");
  }
  proj_kernel<S, NT><<<S::CTAS, S::THREADS, smem_bytes<S, NT>(m), stream>>>(
      reinterpret_cast<const uint4*>(wp), reinterpret_cast<const char*>(x), reinterpret_cast<unsigned short*>(out), m,
      static_cast<int>(ldo));
}
}  // namespace dense2_proj

// Bit 4 * id + (n-tiles - 1) set when that kernel's whole grid fits on the GPU at once; ids: 0 qkv_gate, 1 o,
// 2 pooler, 3 unpooler's first 1024 rows (m <= 8), 4 whole unpooler (m 9 to 32).
int64_t dense2_proj_init() {
  using namespace dense2_proj;
  int64_t ok = 0;
  ok |= static_cast<int64_t>(fits<Qkv, 1>(8)) << 0 | static_cast<int64_t>(fits<Qkv, 2>(16)) << 1 |
        static_cast<int64_t>(fits<Qkv, 4>(32)) << 3;
  ok |= static_cast<int64_t>(fits<O, 1>(8)) << 4 | static_cast<int64_t>(fits<O, 2>(16)) << 5 |
        static_cast<int64_t>(fits<O, 4>(32)) << 7;
  ok |= static_cast<int64_t>(fits<Pooler, 1>(8)) << 8 | static_cast<int64_t>(fits<Pooler, 2>(16)) << 9 |
        static_cast<int64_t>(fits<Pooler, 4>(32)) << 11;
  ok |= static_cast<int64_t>(fits<UnpoolSlice, 1>(8)) << 12;
  ok |= static_cast<int64_t>(fits<Unpool, 2>(16)) << 17 | static_cast<int64_t>(fits<Unpool, 4>(32)) << 19;
  return ok;
}

// Bit NT - 1 set when the router kernel's 16 clusters all fit on the GPU at once.
int64_t dense2_router_fits() {
  using namespace dense2_router;
  int64_t ok = 0;
  const auto one = [](auto kernel, int nt) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(ROW_TILES * CLUSTER);
    config.blockDim = dim3(THREADS);
    config.dynamicSmemBytes = smem_bytes(8 * nt, nt);
    int clusters = 0;
    if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &config) != cudaSuccess)
      throw std::runtime_error("dense2_router: cudaOccupancyMaxActiveClusters failed");
    return static_cast<int64_t>(clusters >= ROW_TILES ? 1 : 0);
  };
  ok |= one(router_kernel<1, false>, 1) | one(router_kernel<2, true>, 2) << 1 | one(router_kernel<3, false>, 3) << 2 |
        one(router_kernel<4, true>, 4) << 3;
  return ok;
}

static void proj_dispatch(int64_t id, int64_t wp, int64_t x, int64_t out, int64_t m, int64_t ldo, int64_t stream) {
  using namespace dense2_proj;
  if (m < 1 || m > 32) throw std::runtime_error("dense2_proj: m out of range");
  const int mi = static_cast<int>(m), nt = mi <= 8 ? 1 : mi <= 16 ? 2 : 4;
  auto s = reinterpret_cast<cudaStream_t>(stream);
  const int key = static_cast<int>(id) * 4 + nt - 1;
  switch (key) {
    case 0: launch<Qkv, 1>(wp, x, out, mi, ldo, s); break;
    case 1: launch<Qkv, 2>(wp, x, out, mi, ldo, s); break;
    case 3: launch<Qkv, 4>(wp, x, out, mi, ldo, s); break;
    case 4: launch<O, 1>(wp, x, out, mi, ldo, s); break;
    case 5: launch<O, 2>(wp, x, out, mi, ldo, s); break;
    case 7: launch<O, 4>(wp, x, out, mi, ldo, s); break;
    case 8: launch<Pooler, 1>(wp, x, out, mi, ldo, s); break;
    case 9: launch<Pooler, 2>(wp, x, out, mi, ldo, s); break;
    case 11: launch<Pooler, 4>(wp, x, out, mi, ldo, s); break;
    case 12: launch<UnpoolSlice, 1>(wp, x, out, mi, ldo, s); break;
    case 17: launch<Unpool, 2>(wp, x, out, mi, ldo, s); break;
    case 19: launch<Unpool, 4>(wp, x, out, mi, ldo, s); break;
    default: throw std::runtime_error("dense2_proj: no kernel for this layer and m");
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

// proj: a contiguous [m, N] result, as before. proj_ld: row t at out + t * ldo elements (the seam contract's entry).
void dense2_proj_launch(int64_t id, int64_t wp, int64_t x, int64_t out, int64_t m, int64_t stream) {
  proj_dispatch(id, wp, x, out, m, 0, stream);
}

void dense2_proj_launch_ld(int64_t id, int64_t wp, int64_t x, int64_t out, int64_t m, int64_t stream, int64_t ldo) {
  if (ldo < 1) throw std::runtime_error("dense2_proj: output row stride out of range");
  proj_dispatch(id, wp, x, out, m, ldo, stream);
}
"""

_ROUTER2_CUDA = r"""
// dense2 R2: out[m, 256] FP32 = x[m, 8192] BF16 @ (hi + lo)^T for 65 <= m <= 256, with R's operand scheme (the same
// k permutation within each 32-k block; hi then lo into one FP32 accumulator) on larger tiles. Its own packed copy of
// hi and lo holds whole mma A fragments: [row tile 16][k block 256][plane 2][k16 step h 2][lane 32] x 16 bytes, lane
// (g, t) holding rows g and g + 8 at columns 32 kb + 8 t + 4 h + {0, 1}, then both at + {2, 3}, so a 16-byte load is
// the A operand as is. A cluster of 8 CTAs owns RT row tiles (16 RT outputs) and a tile of MT = 64 tokens, its CTAs
// splitting K (K_CTA each); warp w holds row tile w / WK and K_CTA / WK of the CTA's slice, so no two warps read the
// same weight bytes. Each step is one 32-k block of every warp's range: STAGES - 1 steps ahead, cp.async brings the
// tile's x for it (zero-filled past m; read by the RT warps of a K range) and each lane's own 4 weight fragments (read
// back by that lane only) into a shared-memory ring. Sums in a fixed order: a row tile's WK warps in shared memory,
// then the cluster's ranks in order over DSMEM; no atomics, workspace or zeroing launch. RT = 2 up to 128 tokens and
// 4 above: at most 16 clusters, and 96 KiB of shared memory and at most 128 registers per thread let two CTAs share
// an SM, as R's and D3's resident grids do. Uses dense2_router's helpers.
namespace dense2_router2 {
using dense2_router::cluster_id;
using dense2_router::cluster_rank;
using dense2_router::cluster_sync_relaxed;
using dense2_router::cluster_sync_release_acquire;
using dense2_router::ld_dsmem;
using dense2_router::mma_bf16;

constexpr int N = 256, K = 8192, CLUSTER = 8, K_CTA = K / CLUSTER, MT = 64, NT = MT / 8, WARPS = 8,
              THREADS = WARPS * 32, PS_STRIDE = 20, RING = 98304, W_STAGE = WARPS * 4 * 512, MIN_M = 65, RT2_M = 128,
              MAX_M = 256;

template <int RT>
struct Cfg {
  static constexpr int WK = WARPS / RT, K_WARP = K_CTA / WK, STEPS = K_WARP / 32, ROW_GROUPS = N / (16 * RT);
  // A stage: x, [K warp][token][4 x 16 bytes], then the weights, [warp][plane * 2 + step][lane] x 16 bytes.
  static constexpr int X_STAGE = WK * MT * 64, STAGE = X_STAGE + W_STAGE, STAGES = RING / STAGE;
  static constexpr int E = MT * RT * 16;  // a CTA's partial outputs, [token][row tile][row]
  static constexpr int EPILOGUE = (WARPS * MT * PS_STRIDE + E) * 4, SMEM = RING > EPILOGUE ? RING : EPILOGUE;
  static_assert(WK * RT == WARPS && STEPS >= STAGES && STAGES >= 3, "tiling");
  static_assert(THREADS == MT * 4 && E % (CLUSTER * THREADS) == 0, "even work per thread");
  static_assert(ROW_GROUPS * ((RT == 2 ? RT2_M : MAX_M) / MT) <= 16 && SMEM <= 113 * 1024,
                "16 clusters at most, two CTAs per SM");
};

// 16 bytes from global to shared memory; bytes = 0 writes zeros instead (src stays a valid address).
__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int PENDING>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(PENDING) : "memory");
}

template <int RT>
__global__ void __cluster_dims__(CLUSTER, 1, 1) __launch_bounds__(THREADS, 2)
router2_kernel(const uint4* __restrict__ wp, const char* __restrict__ x, float* __restrict__ out, int m) {
  using C = Cfg<RT>;
  extern __shared__ __align__(16) unsigned char smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ks = warp % C::WK;
  const int rank = static_cast<int>(cluster_rank()), cid = static_cast<int>(cluster_id());
  const int tiles = (m + MT - 1) / MT, rg = cid / tiles, tok0 = cid % tiles * MT;
  // The warp's weight: row tile rg * RT + warp / WK, k blocks (rank * K_CTA + ks * K_WARP) / 32 on, 128 uint4 each.
  const uint4* wsrc =
      wp + (static_cast<size_t>(rg * RT + warp / C::WK) * (K / 32) + (rank * K_CTA + ks * C::K_WARP) / 32) * 128 + lane;
  // Thread i copies 16 bytes (piece i % 4) of the tile's token i / 4 for each K warp, and its own weight fragments.
  const int ctok = static_cast<int>(threadIdx.x) >> 2;
  const bool live = tok0 + ctok < m;
  const char* xsrc = x + (static_cast<size_t>(live ? tok0 + ctok : 0) * K + rank * K_CTA + (threadIdx.x & 3) * 8) * 2;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t xdst = ring + threadIdx.x * 16, wdst = ring + C::X_STAGE + (warp * 4 * 32 + lane) * 16;
  const auto issue = [&](int s) {  // step s into stage s % STAGES, as one commit group
#pragma unroll
    for (int kw = 0; kw < C::WK; ++kw)
      cp_async16_zfill(xdst + (s % C::STAGES) * C::STAGE + kw * MT * 64, xsrc + (kw * C::K_WARP + s * 32) * 2,
                       live ? 16u : 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      cp_async16_zfill(wdst + (s % C::STAGES) * C::STAGE + i * 512, wsrc + s * 128 + i * 32, 16u);
    cp_async_commit();
  };
#pragma unroll
  for (int s = 0; s < C::STAGES - 1; ++s) issue(s);
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int s = 0; s < C::STEPS; ++s) {
    cp_async_wait<C::STAGES - 2>();
    __syncthreads();  // step s's stage is in for every thread, and every warp is done with step s - 1's
    if (s + C::STAGES - 1 < C::STEPS) {
      issue(s + C::STAGES - 1);
    } else {
      cp_async_commit();  // an empty group keeps the count of pending groups per step
    }
    const unsigned char* stage = smem + (s % C::STAGES) * C::STAGE;
    uint4 a[4];  // this lane's A fragments of the block, [plane * 2 + k16 step]
#pragma unroll
    for (int i = 0; i < 4; ++i)
      a[i] = *reinterpret_cast<const uint4*>(stage + C::X_STAGE + (warp * 4 * 32 + i * 32 + lane) * 16);
    const unsigned char* xq = stage + ks * MT * 64 + lane * 16;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint4 q = *reinterpret_cast<const uint4*>(xq + nt * 512);  // token 8 nt + g, k 8 t + [0, 8) of the block
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int p = 0; p < 2; ++p)
          mma_bf16(acc[nt], a[2 * p + h].x, a[2 * p + h].y, a[2 * p + h].z, a[2 * p + h].w, h ? q.z : q.x,
                   h ? q.w : q.y);
    }
  }
  cp_async_wait<0>();
  __syncthreads();  // every warp is done with the ring: it now holds the partials
  const int g = lane >> 2, t = lane & 3;
  float* ps = reinterpret_cast<float*>(smem);  // [warp][token][PS_STRIDE], row r of the warp's row tile at r
  float* mine = ps + warp * MT * PS_STRIDE;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mine[(nt * 8 + 2 * t) * PS_STRIDE + g] = acc[nt][0];
    mine[(nt * 8 + 2 * t + 1) * PS_STRIDE + g] = acc[nt][1];
    mine[(nt * 8 + 2 * t) * PS_STRIDE + g + 8] = acc[nt][2];
    mine[(nt * 8 + 2 * t + 1) * PS_STRIDE + g + 8] = acc[nt][3];
  }
  __syncthreads();
  // The CTA's partial of output e = (token * RT + row tile) * 16 + row: its row tile's WK warps in order.
  float* cp = ps + WARPS * MT * PS_STRIDE;
#pragma unroll
  for (int c = 0; c < C::E / THREADS; ++c) {
    const int e = c * THREADS + static_cast<int>(threadIdx.x), tok = e / (RT * 16), rr = e % (RT * 16);
    const float* p = ps + ((rr >> 4) * C::WK * MT + tok) * PS_STRIDE + (rr & 15);
    float sum = p[0];
#pragma unroll
    for (int kw = 1; kw < C::WK; ++kw) sum += p[kw * MT * PS_STRIDE];
    cp[e] = sum;
  }
  cluster_sync_release_acquire();
  // This CTA's eighth of the tile, tokens 8 rank to 8 rank + 7: the cluster's partials, rank ascending.
#pragma unroll
  for (int c = 0; c < C::E / CLUSTER / THREADS; ++c) {
    const int e = rank * (C::E / CLUSTER) + c * THREADS + static_cast<int>(threadIdx.x), tok = e / (RT * 16);
    if (tok0 + tok < m) {
      float sum = ld_dsmem(cp + e, 0);
#pragma unroll
      for (int r = 1; r < CLUSTER; ++r) sum += ld_dsmem(cp + e, r);
      out[static_cast<size_t>(tok0 + tok) * N + rg * RT * 16 + e % (RT * 16)] = sum;
    }
  }
  cluster_sync_relaxed();  // no CTA leaves while another still reads its partials
}

// 1 when the kernel's largest grid (16 clusters) is resident at once on this GPU.
template <int RT>
int64_t init_one() {
  if (cudaFuncSetAttribute(router2_kernel<RT>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<RT>::SMEM) !=
      cudaSuccess)
    throw std::runtime_error("dense2_router2: cudaFuncSetAttribute failed");
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(16 * CLUSTER);
  config.blockDim = dim3(THREADS);
  config.dynamicSmemBytes = Cfg<RT>::SMEM;
  int clusters = 0;
  if (cudaOccupancyMaxActiveClusters(&clusters, router2_kernel<RT>, &config) != cudaSuccess)
    throw std::runtime_error("dense2_router2: cudaOccupancyMaxActiveClusters failed");
  return clusters >= 16 ? 1 : 0;
}
}  // namespace dense2_router2

// Bit 0 (RT 2: 65 to 128 tokens) and bit 1 (RT 4: 129 to 256 tokens): that kernel's largest grid is resident at once.
int64_t dense2_router2_init() {
  using namespace dense2_router2;
  return init_one<2>() | init_one<4>() << 1;
}

void dense2_router2_launch(int64_t wp, int64_t x, int64_t out, int64_t m, int64_t stream) {
  using namespace dense2_router2;
  if (m < MIN_M || m > MAX_M) throw std::runtime_error("dense2_router2: m out of range");
  const int mi = static_cast<int>(m), tiles = (mi + MT - 1) / MT;
  auto w = reinterpret_cast<const uint4*>(wp);
  auto xp = reinterpret_cast<const char*>(x);
  auto o = reinterpret_cast<float*>(out);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  if (mi <= RT2_M)
    router2_kernel<2><<<Cfg<2>::ROW_GROUPS * tiles * CLUSTER, THREADS, Cfg<2>::SMEM, s>>>(w, xp, o, mi);
  else
    router2_kernel<4><<<Cfg<4>::ROW_GROUPS * tiles * CLUSTER, THREADS, Cfg<4>::SMEM, s>>>(w, xp, o, mi);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
"""

_EXT_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
void dense2_router_init();
void dense2_router_launch(int64_t, int64_t, int64_t, int64_t, int64_t);
int64_t dense2_router_fits();
int64_t dense2_proj_init();
void dense2_proj_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int64_t dense2_router2_init();
void dense2_router2_launch(int64_t, int64_t, int64_t, int64_t, int64_t);
void dense2_proj_launch_ld(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void dense2_router_reduce(int64_t, int64_t, int64_t, int64_t, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &dense2_router_init);
  m.def("launch", &dense2_router_launch);
  m.def("router_fits", &dense2_router_fits);
  m.def("proj_init", &dense2_proj_init);
  m.def("proj", &dense2_proj_launch);
  m.def("router2_init", &dense2_router2_init);
  m.def("router2", &dense2_router2_launch);
  m.def("proj_ld", &dense2_proj_launch_ld);
  m.def("router_reduce", &dense2_router_reduce);
}
"""

_D8_CUDA = r"""// dense2 D19: D17 (D9's kernel with a per-SM cap, stamps and an interleaved weight order) plus a cluster-free K-split
// reduction (GRED); R18: C3b's R router with the cap, stamps and the same reduction (r19/d18.py).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace dense2_d19 {

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned long long sm_id() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%smid;\n" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Shared-memory matrix descriptor: 128B swizzle, SBO 1024 bytes (8-row groups), LBO 16 bytes (unused by this layout).
__device__ __forceinline__ uint64_t sw128_desc(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nD9_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra D9_WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
// Arrive on the barrier at this CTA-relative address in cluster rank `rank` (this CTA included), as CUTLASS's
// ClusterBarrier::arrive(cta_id) does.
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar, uint32_t rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" ::"r"(remote) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
// The bulk copy, written at this CTA-relative offset into every cluster rank in mask, completing on each one's barrier
// at the same offset.
__device__ __forceinline__ void bulk_load_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask,
                                             uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
      " [%0], [%1], %2, [%3], %4, %5;\n"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
// Holds the barrier's phase until this thread's earlier cp.async copies land (not itself one of its arrivals).
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// Exit guard only: every remote read of this CTA's partials has returned its value (each fed a store) before it.
__device__ __forceinline__ void cluster_sync_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}
__device__ __forceinline__ float4 lds4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ float4 dsmem_load4(uint32_t addr, uint32_t rank) {
  uint32_t remote;
  float4 v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(addr), "r"(rank));
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(remote) : "memory");
  return v;
}
__device__ __forceinline__ void wg_stage(float (&d)[1][4], uint64_t a0, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %8, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %5, %9, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %6, %10, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %7, %11, p, 1, 1, 0, 0;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
      : "l"(a0 + 0), "l"(a0 + 2), "l"(a0 + 4), "l"(a0 + 6), "l"(b + 0), "l"(b + 2), "l"(b + 4), "l"(b + 6)
      : "memory");
}
__device__ __forceinline__ void wg_stage(float (&d)[1][8], uint64_t a0, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %12, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %9, %13, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %10, %14, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %11, %15, p, 1, 1, 0, 0;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7])
      : "l"(a0 + 0), "l"(a0 + 2), "l"(a0 + 4), "l"(a0 + 6), "l"(b + 0), "l"(b + 2), "l"(b + 4), "l"(b + 6)
      : "memory");
}
__device__ __forceinline__ void wg_stage(float (&d)[1][16], uint64_t a0, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %20, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %17, %21, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %18, %22, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %19, %23, p, 1, 1, 0, 0;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[0][8]), "+f"(d[0][9]), "+f"(d[0][10]), "+f"(d[0][11]), "+f"(d[0][12]), "+f"(d[0][13]), "+f"(d[0][14]), "+f"(d[0][15])
      : "l"(a0 + 0), "l"(a0 + 2), "l"(a0 + 4), "l"(a0 + 6), "l"(b + 0), "l"(b + 2), "l"(b + 4), "l"(b + 6)
      : "memory");
}
__device__ __forceinline__ void wg_stage(float (&d)[1][64], uint64_t a0, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %68, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %65, %69, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %66, %70, p, 1, 1, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %67, %71, p, 1, 1, 0, 0;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[0][8]), "+f"(d[0][9]), "+f"(d[0][10]), "+f"(d[0][11]), "+f"(d[0][12]), "+f"(d[0][13]), "+f"(d[0][14]), "+f"(d[0][15]), "+f"(d[0][16]), "+f"(d[0][17]), "+f"(d[0][18]), "+f"(d[0][19]), "+f"(d[0][20]), "+f"(d[0][21]), "+f"(d[0][22]), "+f"(d[0][23]), "+f"(d[0][24]), "+f"(d[0][25]), "+f"(d[0][26]), "+f"(d[0][27]), "+f"(d[0][28]), "+f"(d[0][29]), "+f"(d[0][30]), "+f"(d[0][31]), "+f"(d[0][32]), "+f"(d[0][33]), "+f"(d[0][34]), "+f"(d[0][35]), "+f"(d[0][36]), "+f"(d[0][37]), "+f"(d[0][38]), "+f"(d[0][39]), "+f"(d[0][40]), "+f"(d[0][41]), "+f"(d[0][42]), "+f"(d[0][43]), "+f"(d[0][44]), "+f"(d[0][45]), "+f"(d[0][46]), "+f"(d[0][47]), "+f"(d[0][48]), "+f"(d[0][49]), "+f"(d[0][50]), "+f"(d[0][51]), "+f"(d[0][52]), "+f"(d[0][53]), "+f"(d[0][54]), "+f"(d[0][55]), "+f"(d[0][56]), "+f"(d[0][57]), "+f"(d[0][58]), "+f"(d[0][59]), "+f"(d[0][60]), "+f"(d[0][61]), "+f"(d[0][62]), "+f"(d[0][63])
      : "l"(a0 + 0), "l"(a0 + 2), "l"(a0 + 4), "l"(a0 + 6), "l"(b + 0), "l"(b + 2), "l"(b + 4), "l"(b + 6)
      : "memory");
}

template <int NT, int WG, int MT, int SPLIT, int STAGES, int KTOT, bool ROUTER, int TS, bool IL, bool GRED,
          bool STAMP>
struct Cfg {
  static constexpr int ROWS = 64 * MT * WG;                     // weight rows per CTA
  static constexpr int W_BYTES = ROWS * 128;                    // ROWS / 64 packed [64, 64] weight tiles
  static constexpr int X_BYTES = (NT * 128 + 1023) / 1024 * 1024;  // one [NT, 64] x tile, 1024-aligned
  static constexpr int STAGE = W_BYTES + X_BYTES;
  static constexpr int THREADS = 128 * (WG + 1);
  static constexpr int PROW = ROWS + 4;                         // partials' row stride in floats
  static constexpr int OROWS = ROUTER ? ROWS / 2 : ROWS;        // output rows per CTA
  static constexpr int SMEM = 1024 + STAGES * STAGE + 16 * STAGES;
  static constexpr int GROUP = SPLIT * TS;           // CTAs per row block
  static constexpr int CLUSTER = GRED ? 1 : GROUP;   // GRED: no cluster; the row block's ranks meet in a workspace
  static_assert(NT % 8 == 0 && NT <= 256 && MT * NT / 2 <= 128 && OROWS % 4 == 0 && KTOT >= SPLIT &&
                NT * PROW * 4 <= STAGES * STAGE && (GRED || GROUP <= 16) && !(ROUTER && TS > 1) &&
                !(GRED && (TS > 1 || SPLIT == 1)) && !(GRED && STAMP) &&
                !(IL && (TS > 1 || KTOT % SPLIT != 0)), "D19 tile");
  // CTAs per SM at D9's own shared memory (228 KB per SM, 1 KB reserved per CTA on sm_90) and threads: the stamped
  // twin's register budget, so a stamped launch is placed as the plain one is.
  static constexpr int OCC_SMEM = 233472 / (SMEM + 1024), OCC_THREADS = 2048 / THREADS;
  static constexpr int OCC = OCC_SMEM < OCC_THREADS ? OCC_SMEM : OCC_THREADS;
};

// The FP32 partials at a, summed over the K ranks rank0 .. rank0 + SPLIT - 1 in rank order (SPLIT 1: this CTA's own).
template <int SPLIT>
__device__ __forceinline__ float4 rank_sum(uint32_t a, uint32_t rank0) {
  if constexpr (SPLIT == 1) {
    return lds4(a);
  } else {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < SPLIT; ++q) {
      const float4 v = dsmem_load4(a, rank0 + q);
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    return s;
  }
}

template <int NT, int WG, int MT, int SPLIT, int STAGES, int KTOT, bool ROUTER, int TS, bool IL, bool GRED,
          bool STAMP>
__global__ void __launch_bounds__(128 * (WG + 1),
                                  STAMP ? Cfg<NT, WG, MT, SPLIT, STAGES, KTOT, ROUTER, TS, IL, GRED, STAMP>::OCC : 1)
d19_kernel(const __nv_bfloat16* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
           int m, int n, int k, unsigned long long* __restrict__ stamps, float* __restrict__ ws,
           unsigned int* __restrict__ ctr) {
  using C = Cfg<NT, WG, MT, SPLIT, STAGES, KTOT, ROUTER, TS, IL, GRED, STAMP>;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t full0 = base + STAGES * C::STAGE, empty0 = full0 + 8 * STAGES;
  const int tid = threadIdx.x, wg = tid >> 7;
  uint32_t rank;
  if constexpr (GRED) {
    rank = blockIdx.x % C::GROUP;  // GRED: the row block's K ranks are consecutive CTAs of a plain launch
  } else {
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
  }
  const int ts = static_cast<int>(rank) / SPLIT, q = static_cast<int>(rank) % SPLIT;  // token half, K range
  const int blk = blockIdx.x / C::GROUP;
  const int kstep0 = q * KTOT / SPLIT, ksteps = (q + 1) * KTOT / SPLIT - kstep0;  // this rank's K steps
  unsigned long long* const stamp = STAMP ? stamps + 8 * static_cast<size_t>(blockIdx.x) : nullptr;
  if constexpr (STAMP) {
    if (tid == 0) {
      stamp[0] = sm_id();
      stamp[1] = gtimer();
      stamp[7] = rank | (static_cast<unsigned long long>(ksteps) << 8);
    }
  }
  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(full0 + 8 * i, 129);        // the producer warpgroup's 128 arrivals and thread 0's expect_tx
      mbar_init(empty0 + 8 * i, WG * TS);   // one per consumer warpgroup of each CTA sharing the stage's tiles
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (TS > 1) cluster_sync_relaxed();  // every partner's barriers initialized (fence above) before any multicast
  float acc[MT][NT / 2];
  if (wg == 0) {
    // Producer: stage j's weight tiles (ROWS / 64 bulk copies) and x tile (16-byte copies, tokens >= m zero-filled).
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    const __nv_bfloat16* wsrc = wp + (static_cast<size_t>(blk) * (C::ROWS / 64) * (k / 64) + kstep0) * 4096;
    uint16_t mask = 0;  // the cluster ranks sharing this K range's tiles: (t, q) for every token half t
#pragma unroll
    for (int t = 0; t < TS; ++t) mask |= static_cast<uint16_t>(1u << (t * SPLIT + q));
#pragma unroll 1
    for (int j = 0; j < ksteps; ++j) {
      const int st = j % STAGES;
      const uint32_t sb = base + st * C::STAGE, full = full0 + 8 * st;
      if (j >= STAGES) mbar_wait(empty0 + 8 * st, ((j / STAGES) - 1) & 1);
      if (tid == 0) {
        mbar_arrive_tx(full, C::W_BYTES);
#pragma unroll
        for (int i = 0; i < C::ROWS / 64; ++i) {
          // IL: K step j of CTA c is tile j * grid + c of the interleaved image (pack_il); else D9's own order.
          const __nv_bfloat16* src =
              IL ? wp + ((static_cast<size_t>(j) * gridDim.x + blockIdx.x) * (C::ROWS / 64) + i) * 4096
                 : wsrc + (static_cast<size_t>(i) * (k / 64) + j) * 4096;
          if constexpr (TS == 1) bulk_load(sb + i * 8192, src, 8192, full, pol);
          else if (i % TS == ts) bulk_load_mc(sb + i * 8192, src, 8192, full, mask, pol);
        }
      }
#pragma unroll
      for (int c8 = tid; c8 < NT * 8; c8 += 128) {
        const int t = c8 >> 3, c = c8 & 7, tg = ts * NT + t;  // tg: the token's row of x
        const __nv_bfloat16* src = x + static_cast<size_t>(tg < m ? tg : m - 1) * k + (kstep0 + j) * 64 + c * 8;
        cp_async16(sb + C::W_BYTES + t * 128 + ((c ^ (t & 7)) << 4), src, tg < m ? 16u : 0u);
      }
      cp_async_arrive(full);
      mbar_arrive(full);
    }
  } else {
    // Consumers: warpgroup g owns weight rows (g * MT + mt) * 64 .. + 63 of each tile.
    const int g = wg - 1;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int i = 0; i < NT / 2; ++i) acc[mt][i] = 0.f;
#pragma unroll 1
    for (int j = 0; j < ksteps; ++j) {
      const int st = j % STAGES;
      const uint32_t sb = base + st * C::STAGE;
      mbar_wait(full0 + 8 * st, (j / STAGES) & 1);
      if constexpr (STAMP) {
        if (tid == 128 && j == 0) stamp[2] = gtimer();
        if (tid == 128 && j == ksteps - 1) stamp[3] = gtimer();
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      const uint64_t db = sw128_desc(sb + C::W_BYTES);
      if constexpr (MT == 1) {
        wg_stage(acc, sw128_desc(sb + g * 8192), db);
      } else {
        wg_stage(acc, sw128_desc(sb + (2 * g) * 8192), sw128_desc(sb + (2 * g + 1) * 8192), db);
      }
      if ((tid & 127) == 0) {
        if constexpr (TS == 1) {
          mbar_arrive(empty0 + 8 * st);
        } else {
#pragma unroll
          for (int t = 0; t < TS; ++t) mbar_arrive_cluster(empty0 + 8 * st, t * SPLIT + q);  // every sharer's stage
        }
      }
    }
    if constexpr (STAMP) {
      if (tid == 128) stamp[4] = gtimer();
    }
  }
  __syncthreads();  // every WGMMA has read the ring, which now holds the partials
  if (wg > 0) {
    // WGMMA D fragment: warp w, lane l, register 4 j8 + 2 h + e is row 16 w + l / 4 + 8 h, column 8 j8 + 2 (l % 4) + e.
    const int g = wg - 1, w = (tid >> 5) & 3, l = tid & 31;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int r0 = (g * MT + mt) * 64 + 16 * w + (l >> 2);
#pragma unroll
      for (int j8 = 0; j8 < NT / 8; ++j8)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int t = 8 * j8 + 2 * (l & 3) + e, r = r0 + 8 * h;
            asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(base + 4 * (t * C::PROW + r)), "f"(acc[mt][4 * j8 + 2 * h + e])
                         : "memory");
          }
    }
  }
  if constexpr (GRED) {
    // RS (r29: r27's reduce-scatter K split for every layer). Publish this rank's partials per output row ([NT][OROWS],
    // FP32: the router's hi + lo, a BF16 layer's own) to its slab [blk][q][NT][OROWS]; the row block's ranks meet at its
    // counter (arrivals count to SPLIT; the grid is resident, or prepare never launches it); rank q sums its share of the
    // row block's NT * OROWS / 4 float4 outputs over the SPLIT slabs (all loads, then the adds in rank order from rank
    // 0's value), stores FP32 (the router) or rounds once to BF16, and departs; the last departure (the counter's
    // 2 * SPLIT-th increment) resets it to 0.
    __syncthreads();  // every partial is in shared memory
    constexpr int G4 = C::OROWS / 4, E4 = NT * G4;
    float* const slabs = ws + static_cast<size_t>(blk) * SPLIT * NT * C::OROWS;
#pragma unroll 1
    for (int e = tid; e < E4; e += C::THREADS) {
      const int t = e / G4, r = 4 * (e % G4);
      float4 s;
      if constexpr (ROUTER) {
        const uint32_t a = base + 4 * (t * C::PROW + (r / 32) * 64 + r % 32);  // output rows r .. r + 3: hi; lo 32 below
        s = lds4(a);
        const float4 s2 = lds4(a + 4 * 32);
        s.x += s2.x;
        s.y += s2.y;
        s.z += s2.z;
        s.w += s2.w;
      } else {
        s = lds4(base + 4 * (t * C::PROW + r));
      }
      *reinterpret_cast<float4*>(slabs + (static_cast<size_t>(q) * NT + t) * C::OROWS + r) = s;
    }
    __threadfence();  // this thread's slab stores, visible GPU-wide before the CTA arrives
    __syncthreads();
    if (tid == 0) {
      atomicAdd(ctr + blk, 1u);
      unsigned int seen;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(seen) : "l"(ctr + blk) : "memory");
      } while (seen < static_cast<unsigned int>(SPLIT));
    }
    __syncthreads();  // every rank of the row block has published (thread 0's acquire, then the CTA barrier)
    const int row0 = blk * C::OROWS, e0 = q * E4 / SPLIT, e1 = (q + 1) * E4 / SPLIT;
#pragma unroll 1
    for (int e = e0 + tid; e < e1; e += C::THREADS) {
      const int t = e / G4, r = 4 * (e % G4);
      if (t < m) {
        float4 v[SPLIT];
#pragma unroll
        for (int qq = 0; qq < SPLIT; ++qq)
          v[qq] = __ldcg(reinterpret_cast<const float4*>(slabs + (static_cast<size_t>(qq) * NT + t) * C::OROWS + r));
        float4 s = v[0];
#pragma unroll
        for (int qq = 1; qq < SPLIT; ++qq) {
          s.x += v[qq].x;
          s.y += v[qq].y;
          s.z += v[qq].z;
          s.w += v[qq].w;
        }
        if constexpr (ROUTER) {
          *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(t) * (n / 2) + row0 + r) = s;
        } else {
          const __nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
          uint2 w;
          w.x = *reinterpret_cast<const uint32_t*>(&lo);
          w.y = *reinterpret_cast<const uint32_t*>(&hi);
          *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + static_cast<size_t>(t) * n + row0 + r) = w;
        }
      }
    }
    __syncthreads();  // every slab read of this CTA has returned before it departs
    if (tid == 0 && atomicAdd(ctr + blk, 1u) == static_cast<unsigned int>(2 * SPLIT - 1)) ctr[blk] = 0u;
  } else {
    if constexpr (C::CLUSTER == 1) __syncthreads(); else cluster_sync();  // every rank's partials complete and visible
    if constexpr (STAMP) {
      if (tid == 0) stamp[5] = gtimer();
    }
    constexpr int G4 = C::OROWS / 4;
    const int g0 = q * G4 / SPLIT, q4 = (q + 1) * G4 / SPLIT - g0;  // this rank's float4 row groups
    const int row0 = blk * C::OROWS;
    const uint32_t rank0 = ts * SPLIT;  // this token half's K ranks
  #pragma unroll 1
    for (int e = tid; e < NT * q4; e += C::THREADS) {
      const int t = e / q4, r = 4 * (g0 + e % q4), tg = ts * NT + t;
      if (tg < m) {
        if constexpr (ROUTER) {
          // Output rows r .. r + 3: their hi partials at row (r / 32) * 64 + r % 32 .., their lo partials 32 rows below.
          const uint32_t a = base + 4 * (t * C::PROW + (r / 32) * 64 + r % 32);
          float4 s = rank_sum<SPLIT>(a, rank0);
          const float4 s2 = rank_sum<SPLIT>(a + 4 * 32, rank0);
          s.x += s2.x;
          s.y += s2.y;
          s.z += s2.z;
          s.w += s2.w;
          *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(tg) * (n / 2) + row0 + r) = s;
        } else {
          const uint32_t a = base + 4 * (t * C::PROW + r);
          const float4 s = rank_sum<SPLIT>(a, rank0);
          const __nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
          uint2 v;
          v.x = *reinterpret_cast<const uint32_t*>(&lo);
          v.y = *reinterpret_cast<const uint32_t*>(&hi);
          *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + static_cast<size_t>(tg) * n + row0 + r) = v;
        }
      }
    }
    if constexpr (C::CLUSTER > 1) cluster_sync_relaxed();  // no rank leaves while another still reads its partials
    if constexpr (STAMP) {
      if (tid == 0) stamp[6] = gtimer();
    }
  }
}

inline void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("dense2 D19 ") + what + ": " + cudaGetErrorString(e));
}

// The device's shared-memory limits, read once (the first call comes from prepare or a warm-up, never a capture):
// per SM, the driver's reservation per CTA, and the opt-in maximum per CTA.
struct SmemLimits {
  int per_sm = 0, reserved = 0, optin = 0;
};
inline const SmemLimits& smem_limits() {
  static const SmemLimits lim = [] {
    SmemLimits l;
    int dev = 0;
    check(cudaGetDevice(&dev), "device");
    check(cudaDeviceGetAttribute(&l.per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev), "SM shared memory");
    check(cudaDeviceGetAttribute(&l.reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev), "reserved shared memory");
    check(cudaDeviceGetAttribute(&l.optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev), "opt-in shared memory");
    return l;
  }();
  return lim;
}

// The dynamic shared memory a launch of `smem` bytes takes under the per-SM cap: cap 0 keeps smem; cap c >= 1 pads it to
// the least size at which c + 1 CTAs (each with the driver's reservation) exceed the SM's shared memory while c fit.
inline int cap_smem(int64_t cap, int smem) {
  if (cap == 0) return smem;
  const SmemLimits& l = smem_limits();
  const int need = l.per_sm / static_cast<int>(cap + 1) - l.reserved + 1;
  const int s = smem > need ? smem : need;
  if (cap < 1 || s > l.optin || cap * (s + l.reserved) > l.per_sm)
    throw std::runtime_error("dense2 D19: no shared-memory size gives this cap");
  return s;
}

// Every launch and occupancy query of an instantiation allows the opt-in maximum, so one instantiation takes any cap.
template <typename Kernel>
void allow_smem(Kernel kernel, int cluster) {
  check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_limits().optin),
        "smem attribute");
  if (cluster > 8) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1),
                         "cluster attribute");
}

template <int NT, int WG, int MT, int SPLIT, int STAGES, int KTOT, bool ROUTER, int TS, bool IL, bool GRED,
          bool STAMP>
void launch(int64_t wp, int64_t x, int64_t out, int m, int n, int k, int64_t stream, int64_t cap, int64_t stamps,
            int64_t ws, int64_t ctr) {
  using C = Cfg<NT, WG, MT, SPLIT, STAGES, KTOT, ROUTER, TS, IL, GRED, STAMP>;
  auto kernel = d19_kernel<NT, WG, MT, SPLIT, STAGES, KTOT, ROUTER, TS, IL, GRED, STAMP>;
  static bool ready = false;  // set by a residency query or warm-up call, never during capture
  if (!ready) {
    allow_smem(kernel, C::CLUSTER);
    ready = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n / C::ROWS) * C::GROUP);
  cfg.blockDim = dim3(C::THREADS);
  cfg.dynamicSmemBytes = cap_smem(cap, C::SMEM);
  cfg.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C::CLUSTER;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  check(cudaLaunchKernelEx(&cfg, kernel, reinterpret_cast<const __nv_bfloat16*>(wp),
                           reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<void*>(out), m, n, k,
                           reinterpret_cast<unsigned long long*>(stamps), reinterpret_cast<float*>(ws),
                           reinterpret_cast<unsigned int*>(ctr)),
        "launch");
}

// This instantiation's launch under the cap, for n rows: [dynamic shared memory, CTAs per SM
// (cudaOccupancyMaxActiveBlocksPerMultiprocessor), clusters at once (cudaOccupancyMaxActiveClusters), the grid's
// clusters]. Its whole grid fits at once when the third is at least the fourth.
template <int NT, int WG, int MT, int SPLIT, int STAGES, int KTOT, bool ROUTER, int TS, bool IL, bool GRED,
          bool STAMP>
std::vector<int64_t> occupancy_one(int n, int64_t cap) {
  using C = Cfg<NT, WG, MT, SPLIT, STAGES, KTOT, ROUTER, TS, IL, GRED, STAMP>;
  auto kernel = d19_kernel<NT, WG, MT, SPLIT, STAGES, KTOT, ROUTER, TS, IL, GRED, STAMP>;
  allow_smem(kernel, C::CLUSTER);
  const int smem = cap_smem(cap, C::SMEM);
  int blocks = 0;
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, C::THREADS, smem), "occupancy");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n / C::ROWS) * C::GROUP);
  cfg.blockDim = dim3(C::THREADS);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C::CLUSTER;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int clusters = 0;
  check(cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg), "cudaOccupancyMaxActiveClusters");
  return {smem, blocks, clusters, n / C::ROWS * C::GROUP / C::CLUSTER};  // the grid's clusters (GRED: its CTAs)
}

// C4b: a GRED entry's workspace and counters, allocated (counters zeroed) at its first call, which is prepare's warm-up.
struct GredWs {
  float* f = nullptr;
  unsigned int* c = nullptr;
};
inline void gred_ws(GredWs& w, size_t floats, size_t counters) {
  if (w.f) return;
  check(cudaMalloc(&w.f, floats * sizeof(float)), "GRED workspace");
  check(cudaMalloc(&w.c, counters * sizeof(unsigned int)), "GRED counters");
  check(cudaMemset(w.c, 0, counters * sizeof(unsigned int)), "GRED counters");
  check(cudaDeviceSynchronize(), "GRED counters");
}

void run(int64_t cfg, int64_t nt, int64_t wp, int64_t x, int64_t out, int64_t m, int64_t stream) {
  switch (cfg * 512 + nt) {
    case 8: launch<8, 1, 1, 8, 4, 128, false, 1, false, false, false>(wp, x, out, m, 2304, 8192, stream, 0, 0, 0, 0); return;  // qkv_gate_w1m1s8t4@8
    case 528: launch<16, 1, 1, 8, 4, 128, false, 1, false, false, false>(wp, x, out, m, 2304, 8192, stream, 0, 0, 0, 0); return;  // qkv_gate_w1m1s8t4@16
    case 1056: launch<32, 1, 1, 8, 4, 128, false, 1, false, false, false>(wp, x, out, m, 2304, 8192, stream, 0, 0, 0, 0); return;  // qkv_gate_w1m1s8t4@32
    case 1544: launch<8, 1, 1, 1, 8, 16, false, 1, false, false, false>(wp, x, out, m, 8192, 1024, stream, 0, 0, 0, 0); return;  // o_w1m1s1t8@8
    case 2064: launch<16, 1, 1, 1, 8, 16, false, 1, false, false, false>(wp, x, out, m, 8192, 1024, stream, 0, 0, 0, 0); return;  // o_w1m1s1t8@16
    case 2592: launch<32, 1, 1, 1, 16, 16, false, 1, false, false, false>(wp, x, out, m, 8192, 1024, stream, 0, 0, 0, 0); return;  // o_w1m1s1t16@32
    case 3080: launch<8, 1, 1, 4, 4, 128, false, 1, false, false, false>(wp, x, out, m, 4096, 8192, stream, 0, 0, 0, 0); return;  // pooler_w1m1s4t4@8
    case 3600: launch<16, 1, 1, 4, 4, 128, false, 1, false, false, false>(wp, x, out, m, 4096, 8192, stream, 0, 0, 0, 0); return;  // pooler_w1m1s4t4@16
    case 4128: launch<32, 1, 1, 4, 4, 128, false, 1, false, false, false>(wp, x, out, m, 4096, 8192, stream, 0, 0, 0, 0); return;  // pooler_w1m1s4t4@32
    case 4624: launch<16, 2, 1, 2, 6, 64, false, 1, false, false, false>(wp, x, out, m, 8192, 4096, stream, 0, 0, 0, 0); return;  // unpooler_w2m1s2t6@16
    case 5152: launch<32, 1, 1, 2, 4, 64, false, 1, false, false, false>(wp, x, out, m, 8192, 4096, stream, 0, 0, 0, 0); return;  // unpooler_w1m1s2t4@32
    case 5760: {  // router_w1m1s16t8_rs
      static GredWs w;
      gred_ws(w, 1048576, 8);
      launch<128, 1, 1, 16, 8, 128, true, 1, false, true, false>(wp, x, out, m, 512, 8192, stream, 0, 0, reinterpret_cast<int64_t>(w.f), reinterpret_cast<int64_t>(w.c));
      return;
    }
    default: throw std::runtime_error("dense2 D19: no such config");
  }
}

int64_t resident(int64_t cfg, int64_t nt) {
  switch (cfg * 512 + nt) {
    case 8: { const auto o = occupancy_one<8, 1, 1, 8, 4, 128, false, 1, false, false, false>(2304, 0); return o[2] >= o[3] ? 1 : 0; }  // qkv_gate_w1m1s8t4@8
    case 528: { const auto o = occupancy_one<16, 1, 1, 8, 4, 128, false, 1, false, false, false>(2304, 0); return o[2] >= o[3] ? 1 : 0; }  // qkv_gate_w1m1s8t4@16
    case 1056: { const auto o = occupancy_one<32, 1, 1, 8, 4, 128, false, 1, false, false, false>(2304, 0); return o[2] >= o[3] ? 1 : 0; }  // qkv_gate_w1m1s8t4@32
    case 1544: { const auto o = occupancy_one<8, 1, 1, 1, 8, 16, false, 1, false, false, false>(8192, 0); return o[2] >= o[3] ? 1 : 0; }  // o_w1m1s1t8@8
    case 2064: { const auto o = occupancy_one<16, 1, 1, 1, 8, 16, false, 1, false, false, false>(8192, 0); return o[2] >= o[3] ? 1 : 0; }  // o_w1m1s1t8@16
    case 2592: { const auto o = occupancy_one<32, 1, 1, 1, 16, 16, false, 1, false, false, false>(8192, 0); return o[2] >= o[3] ? 1 : 0; }  // o_w1m1s1t16@32
    case 3080: { const auto o = occupancy_one<8, 1, 1, 4, 4, 128, false, 1, false, false, false>(4096, 0); return o[2] >= o[3] ? 1 : 0; }  // pooler_w1m1s4t4@8
    case 3600: { const auto o = occupancy_one<16, 1, 1, 4, 4, 128, false, 1, false, false, false>(4096, 0); return o[2] >= o[3] ? 1 : 0; }  // pooler_w1m1s4t4@16
    case 4128: { const auto o = occupancy_one<32, 1, 1, 4, 4, 128, false, 1, false, false, false>(4096, 0); return o[2] >= o[3] ? 1 : 0; }  // pooler_w1m1s4t4@32
    case 4624: { const auto o = occupancy_one<16, 2, 1, 2, 6, 64, false, 1, false, false, false>(8192, 0); return o[2] >= o[3] ? 1 : 0; }  // unpooler_w2m1s2t6@16
    case 5152: { const auto o = occupancy_one<32, 1, 1, 2, 4, 64, false, 1, false, false, false>(8192, 0); return o[2] >= o[3] ? 1 : 0; }  // unpooler_w1m1s2t4@32
    case 5760: { const auto o = occupancy_one<128, 1, 1, 16, 8, 128, true, 1, false, true, false>(512, 0); return o[2] >= o[3] ? 1 : 0; }  // router_w1m1s16t8_rs
    default: throw std::runtime_error("dense2 D19: no such config");
  }
}
}  // namespace dense2_d19
"""

_D8_CPP = r"""
#include <torch/extension.h>
namespace dense2_d19 {
void run(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int64_t resident(int64_t, int64_t);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &dense2_d19::run);
  m.def("resident", &dense2_d19::resident);
}
"""


def _build_ext():
    from torch.utils.cpp_extension import load_inline

    tag = hashlib.sha256((_ROUTER_CUDA + _PROJ_CUDA + _ROUTER2_CUDA + _EXT_CPP).encode()).hexdigest()[:16]
    return load_inline(name=f"dense2_{tag}", cpp_sources=_EXT_CPP,
                       cuda_sources=[_ROUTER_CUDA, _PROJ_CUDA, _ROUTER2_CUDA], no_implicit_headers=True,
                       extra_cuda_cflags=["-O3"], extra_cflags=["-O2"])


def _build_d8():
    from torch.utils.cpp_extension import load_inline

    # wgmma needs the arch-specific sm_90a target. An arch flag in extra_cuda_cflags replaces torch's default gencode.
    tag = hashlib.sha256((_D8_CUDA + _D8_CPP).encode()).hexdigest()[:16]
    return load_inline(name=f"dense2_d8_{tag}", cpp_sources=_D8_CPP, cuda_sources=_D8_CUDA, no_implicit_headers=True,
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O2"])


def _d8_pack(w):
    """W [n, k] BF16 as D8 streams it: per 64-row block and K step of 64, one [64, 64] tile in the 128B-swizzle image
    (16-byte chunk c of row r stored at chunk c ^ (r % 8)), tiles contiguous, K steps in order. A permutation."""
    n, k = w.shape
    t = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # [block, kstep, row, chunk, element]
    r = torch.arange(64, device=w.device).view(64, 1)
    c = torch.arange(8, device=w.device).view(1, 8)
    src = (c ^ (r % 8)).view(1, 1, 64, 8, 1).expand(t.shape)  # stored chunk c holds chunk c ^ (r % 8)
    return t.gather(3, src).contiguous()


def _d8_interleave(hi, lo):
    """The router's hi and lo [256, 8192] as one [512, 8192] BF16 matrix: per 32 output rows, their 32 hi rows, then
    their 32 lo rows. A permutation of the two halves' rows."""
    n, k = hi.shape
    return torch.stack((hi.reshape(n // 32, 32, k), lo.reshape(n // 32, 32, k)), dim=1).reshape(2 * n, k).contiguous()


def _d8_nt(cfg, m):
    """The NT a config runs m tokens at: its smallest listed NT with TS * NT >= m."""
    return next(b for b in cfg[7] if cfg[8] * b >= m)


def _d8_key(conf):
    """The packed image a D8 entry streams: the weight's D9 image, or (C4) for an IL entry its interleaved image."""
    return conf[0] if not conf[9] else (conf[0], 64 * conf[3] * conf[4], conf[5])


def _d8_pack_il(packed, conf):
    """C4: the D9 image `packed` ([n / 64, k / 64, 64, 8, 8]) in an IL entry's interleaved order (r17/d17.py's pack_il):
    tile i of K step j of CTA c = blk * SPLIT + q at (j * grid + c) * ROWS / 64 + i. A permutation of whole tiles."""
    n, k, rows, split = conf[1], conf[2], 64 * conf[3] * conf[4], conf[5]
    t = packed.view(n // rows, rows // 64, split, k // 64 // split, 64, 8, 8)  # [blk, i, q, j, row, chunk, element]
    return t.permute(3, 0, 2, 1, 4, 5, 6).contiguous()


def _d8(state):
    """D8's module, its packed weights {layer: tensor} and the resident (config index, NT) pairs, if D8_USE takes any
    shape and the weights sit on a Hopper (SM90) GPU; else, or on any failure, (None, {}, frozenset()) and r04's paths.
    Every resident (config, NT) kernel_fn can launch runs once here, on zeros at every token, so nothing builds or loads
    during capture; a pair whose grid is not resident on this GPU is never launched."""
    device = state["qkv_gate"].device
    if not D8_USE or device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return None, {}, frozenset()
    try:
        ext, packs, resident, refused = _build_d8(), {}, set(), []
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device).cuda_stream
            for cfg, (name, conf) in enumerate(D8_CONFIGS.items()):
                weight, n, k, ts = conf[0], conf[1], conf[2], conf[8]
                if weight not in packs:
                    if weight == "router":
                        packs[weight] = _d8_pack(_d8_interleave(state["router_hi_t"].t(), state["router_lo_t"].t()))
                    else:
                        packs[weight] = _d8_pack(state[weight])
                if _d8_key(conf) not in packs:  # C4: an IL entry's interleaved image
                    packs[_d8_key(conf)] = _d8_pack_il(packs[weight], conf)
                first, last = D8_USE[name]
                for nt in sorted({_d8_nt(conf, m) for m in range(first, last + 1)}):
                    if not ext.resident(cfg, nt):
                        refused.append((name, nt))
                        continue
                    rows = n // 2 if weight == "router" else n
                    x = torch.zeros((ts * nt, k), dtype=torch.bfloat16, device=device)
                    out = torch.empty((ts * nt, rows), dtype=torch.float32 if weight == "router" else torch.bfloat16,
                                      device=device)
                    ext.run(cfg, nt, packs[_d8_key(conf)].data_ptr(), x.data_ptr(), out.data_ptr(), ts * nt, stream)
                    resident.add((cfg, nt))
            torch.cuda.synchronize(device)
    except Exception as exc:  # a build, load or launch this machine refuses: keep r04's paths, and say so
        print(f"dense2_c9: D8 disabled, r04 paths kept: {exc!r}")
        return None, {}, frozenset()
    print(f"dense2_c9: D8 on {sorted(D8_USE)}; not resident here (r04's paths): {refused}")
    return ext, packs, frozenset(resident)


def _d8_use(x, layer, n, state):
    """D8's (config index, NT, packed weight) for this call, or None, by shape and layout only: 1 to 256 contiguous,
    16-byte aligned BF16 rows of the layer's K, at the config's N, on the device prepare built for, at a token count
    D8_USE gives a config of this layer, whose grid is resident here."""
    if state["d8"] is None or x.dtype != torch.bfloat16 or x.dim() != 2 or not 1 <= x.shape[0] <= 256:
        return None
    m = x.shape[0]
    for i, (name, conf) in enumerate(D8_CONFIGS.items()):
        use = D8_USE[name]
        if conf[0] == layer and use[0] <= m <= use[1]:
            pack, nt = state["d8_pack"].get(_d8_key(conf)), _d8_nt(conf, m)
            rows = conf[1] // 2 if layer == "router" else conf[1]
            ok = (pack is not None and (i, nt) in state["d8_resident"] and x.device == pack.device
                  and x.shape[1] == conf[2] and n == rows and x.is_contiguous() and x.data_ptr() % 16 == 0)
            return (i, nt, pack) if ok else None
    return None


def _router_fragments(hi, lo):
    """hi and lo [256, 8192] in _ROUTER_CUDA's packed order [row tile 16][rank 8][warp 8][k block 4][plane 2]
    [half 2][lane 32][8]: weight row 16 rt + 8 half + lane / 4, column 32 (32 rank + 4 warp + block) + 8 (lane % 4)
    + i. The same BF16 values, permuted."""
    def frag(w):  # [rt][half][g][rank][warp][block][t][i] -> [rt][rank][warp][block][half][g][t][i]
        return w.reshape(16, 2, 8, 8, 8, 4, 4, 8).permute(0, 3, 4, 5, 1, 2, 6, 7)
    return torch.stack((frag(hi), frag(lo)), dim=4).contiguous()


def _proj_fragments(w):
    """A BF16 weight [N, K] in _PROJ_CUDA's packed order [row tile N/16][k block K/32][half 2][lane 32][8]: row
    16 rt + 8 half + lane / 4, column 32 kb + 8 (lane % 4) + i. The same values, permuted; row tiles first, so the
    unpooler's 1024-row slice is the first 64 row tiles."""
    n, k = w.shape
    return w.reshape(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).contiguous()


def _router2_fragments(hi, lo):
    """hi and lo [256, 8192] in _ROUTER2_CUDA's packed order [row tile 16][k block 256][plane 2][k16 step 2][lane 32]
    [8]: lane (g, t) of step h holds, as BF16 pairs, rows 16 rt + g and 16 rt + 8 + g at columns 32 kb + 8 t + 4 h +
    {0, 1}, then both rows at + {2, 3}: an mma A fragment as loaded. The same BF16 values, permuted."""
    def frag(w):  # [rt][half][g][kb][t][h][pair][2] -> [rt][kb][h][g][t][pair][half][2]
        return w.reshape(16, 2, 8, 256, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7)
    return torch.stack((frag(hi), frag(lo)), dim=2).contiguous()


def _proj_fragments(w):
    """A BF16 weight [N, K] in _PROJ_CUDA's packed order [row tile N/16][k block K/32][half 2][lane 32][8]: row
    16 rt + 8 half + lane / 4, column 32 kb + 8 (lane % 4) + i. The same values, permuted; row tiles first, so the
    unpooler's 1024-row slice is the first 64 row tiles."""
    n, k = w.shape
    return w.reshape(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).contiguous()


def prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    # D2: [hi^T | lo^T], [8192, 512] BF16: both halves of the split, side by side.
    state["router_hilo_t"] = torch.cat((state["router_hi_t"], state["router_lo_t"]), dim=1)
    state["gemv_device"] = _gemv_device(state)
    # R, R2 and D3: hi and lo (twice), and each BF16 weight, once more in their kernels' fragment orders.
    layers = ("qkv_gate", "o", "pooler", "unpooler")
    contract = tuple(router.shape) == (ROUTER_N, ROUTER_K) and all(
        tuple(state[layer].shape) == PROJ_SHAPES[layer][1:] for layer in layers)
    state["router_frag"] = _router_fragments(hi, lo) if contract else None
    state["router2_frag"] = _router2_fragments(hi, lo) if contract else None
    state["proj_frag"] = {layer: _proj_fragments(state[layer]) for layer in layers} if contract else None
    state["ext"], state["fits"] = _ext(state) if contract else (None, 0)
    state["router_e1"] = _router_e1_ready(state)
    state["d8"], state["d8_pack"], state["d8_resident"] = _d8(state) if contract else (None, {}, frozenset())
    state["lt"], state["lt_plans"], state["lt_ws"] = _lt(state) if contract else (None, {}, None)
    return state


def _ext(state):
    """R's, D3's and R2's kernel module, and the mask of kernels whose whole grid this GPU holds at once (D3 kernel
    id k with nt n-tiles at bit 4 k + nt - 1, R with nt at bit 24 + nt - 1, R2 with RT 2 at bit 28 and RT 4 at bit
    29), if the weights sit on a Hopper (SM90) GPU; else (None, 0). Every kernel kernel_fn can launch runs once here,
    on zeros, so nothing builds or loads during capture."""
    device = state["router_frag"].device
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        return None, 0
    try:
        ext = _build_ext()
        with torch.cuda.device(device):
            ext.init()
            fits = ext.proj_init() | ext.router_fits() << 24 | ext.router2_init() << 28
            stream = torch.cuda.current_stream(device).cuda_stream
            for m in (8, 16, 24, 32):
                x = torch.zeros((m, ROUTER_K), dtype=torch.bfloat16, device=device)
                out = torch.empty((m, ROUTER_N), dtype=torch.float32, device=device)
                ext.launch(state["router_frag"].data_ptr(), x.data_ptr(), out.data_ptr(), m, stream)
            for m in (ROUTER2_RT2_M, ROUTER2_MAX_M)[: 1 if ROUTER2_MAX_M == ROUTER2_RT2_M else 2]:
                x = torch.zeros((m, ROUTER_K), dtype=torch.bfloat16, device=device)
                out = torch.empty((m, ROUTER_N), dtype=torch.float32, device=device)
                ext.router2(state["router2_frag"].data_ptr(), x.data_ptr(), out.data_ptr(), m, stream)
            for key, top in PROJ_USE.items():
                kid, n, k = PROJ_SHAPES[key]
                for m in (8, 16, 32)[: (8, 16, 32).index(top) + 1]:
                    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                    ext.proj(kid, state["proj_frag"][key.removesuffix("_slice")].data_ptr(), x.data_ptr(),
                             out.data_ptr(), m, stream)
            torch.cuda.synchronize(device)
    except Exception as exc:  # a build or launch this machine refuses: keep s02's paths, and say so
        print(f"dense2_r15: kernels disabled, s02 paths kept: {exc!r}")
        return None, 0
    print(f"dense2_r15: kernels with their whole grid resident at once: {fits:#x}")
    return ext, fits


def _use_router(x, n, state):
    """R, by shape and layout only: 1 to 32 contiguous, 16-byte aligned BF16 rows of the router's K, on the device
    whose kernel prepare built, with that kernel's grid resident at once."""
    return (state["ext"] is not None and x.device == state["router_frag"].device and x.dtype == torch.bfloat16
            and x.dim() == 2 and 1 <= x.shape[0] <= ROUTER_MAX_M and x.shape[1] == ROUTER_K and n == ROUTER_N
            and x.is_contiguous() and x.data_ptr() % 16 == 0
            and (state["fits"] >> (24 + (x.shape[0] + 7) // 8 - 1)) & 1 == 1)


def _use_router2(x, n, state):
    """R2, by shape and layout only: 65 to 256 contiguous, 16-byte aligned BF16 rows of the router's K, on the device
    whose kernel prepare built, with that kernel's grid resident at once."""
    return (state["ext"] is not None and x.device == state["router2_frag"].device and x.dtype == torch.bfloat16
            and x.dim() == 2 and ROUTER2_MIN_M <= x.shape[0] <= ROUTER2_MAX_M and x.shape[1] == ROUTER_K
            and n == ROUTER_N and x.is_contiguous() and x.data_ptr() % 16 == 0
            and (state["fits"] >> (28 + (x.shape[0] > ROUTER2_RT2_M))) & 1 == 1)


def _use_router_e1(x, n, state):
    """E1, by shape and layout only: 129 to 256 contiguous BF16 rows of the router's K, on the device whose E1 prepare
    ran."""
    return (state["router_e1"] and x.device == state["router_frag"].device and x.dtype == torch.bfloat16
            and x.dim() == 2 and ROUTER_E1_MIN_M <= x.shape[0] <= ROUTER_E1_MAX_M and x.shape[1] == ROUTER_K
            and n == ROUTER_N and x.is_contiguous())


def _router_e1(x, state):
    """E1: [hi^T | lo^T]'s GEMM as ROUTER_SPLITS batched K chunks (cuBLAS; x and the weight as strided views), then
    router_reduce's fixed-order FP32 sums into a fresh [m, 256] FP32 output."""
    m, kc = x.shape[0], ROUTER_K // ROUTER_SPLITS
    part = torch.bmm(x.view(m, ROUTER_SPLITS, kc).transpose(0, 1),
                     state["router_hilo_t"].view(ROUTER_SPLITS, kc, 2 * ROUTER_N), out_dtype=torch.float32)
    out = torch.empty((m, ROUTER_N), dtype=torch.float32, device=x.device)
    state["ext"].router_reduce(part.data_ptr(), out.data_ptr(), m, ROUTER_SPLITS,
                               torch.cuda.current_stream(x.device).cuda_stream)
    return out


def _router_e1_ready(state):
    """E1's switch: True once one E1 call ran here, on zeros, at 129 and 256 tokens (cuBLAS's batched GEMM and the
    reduce kernel load now, not during capture), with R's extension loaded; else False, and D2 keeps those counts."""
    if state["ext"] is None:
        return False
    device = state["router_frag"].device
    try:
        with torch.cuda.device(device):
            for m in (ROUTER_E1_MIN_M, ROUTER_E1_MAX_M):
                _router_e1(torch.zeros((m, ROUTER_K), dtype=torch.bfloat16, device=device), state)
            torch.cuda.synchronize(device)
    except Exception as exc:  # a library or launch this machine refuses: keep D2, and say so
        print(f"dense2_r15: E1 disabled, D2 kept at {ROUTER_E1_MIN_M} to {ROUTER_E1_MAX_M} tokens: {exc!r}")
        return False
    return True


def _proj_id(x, layer, n, state):
    """D3's kernel id and packed weight for this call, or None, by shape and layout only: 1 to 32 contiguous,
    16-byte aligned BF16 rows of the layer's K, at its N for this m, on the device prepare built for, with that
    kernel's grid resident at once."""
    if state["ext"] is None or x.dtype != torch.bfloat16 or x.dim() != 2 or not 1 <= x.shape[0] <= PROJ_MAX_M:
        return None
    m = x.shape[0]
    key = "unpooler_slice" if layer == "unpooler" and m <= 8 else layer
    if m > PROJ_USE.get(key, 0):
        return None
    kid, pn, pk = PROJ_SHAPES[key]
    nt = 1 if m <= 8 else 2 if m <= 16 else 4
    frag = state["proj_frag"][layer]
    ok = (x.device == frag.device and x.shape[1] == pk and n == pn and x.is_contiguous() and x.data_ptr() % 16 == 0
          and (state["fits"] >> (4 * kid + nt - 1)) & 1 == 1)
    return (kid, frag) if ok else None


def _gemv_device(state):
    """D1's device: the weights' CUDA device if it is a Hopper (SM90) GPU, as the gemv backend requires; else
    None. Each specialization kernel_fn's guard admits is JIT-built and run once here, on zeros, so none builds
    later; a weight the guard rejects (say, a contiguous view whose pointer is not 16-byte aligned) is never
    launched and takes baseline's dispatch."""
    device = state["qkv_gate"].device
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        return None
    for layer, (n, k) in GEMV_SHAPES.items():
        x, w = torch.zeros((1, k), dtype=torch.bfloat16, device=device), state[layer][:n]
        if _use_gemv(x, w, layer, device):
            hopper_bf16_gemv(x, w)
    torch.cuda.synchronize(device)
    return device


def _use_gemv(x, w, layer, device):
    """D1, by shape and layout only: one BF16 row and the layer's BF16 weight at its M = 1 shape, both
    contiguous and 16-byte aligned (the kernel loads 16 bytes at a time; its own checks cover contiguity, not
    alignment), on the Hopper device prepare found, at a shape the GEMV's own guard admits."""
    return (device is not None and x.device == device and w.device == device
            and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == 1
            and tuple(w.shape) == GEMV_SHAPES.get(layer) and x.shape[1] == w.shape[1]
            and x.is_contiguous() and w.is_contiguous() and x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0
            and use_hopper_bf16_gemv(1, w.shape[0], w.shape[1]))


# r35 (Direction 8): (layer, tokens, n) -> the cuBLASLt configuration lt_probe_v3 selected,
# [id, tile, splitk, reduction, swizzle, custom, stages, inner, cluster].
LT_SELECT = {('pooler', 128, 4096): (66, 124, 1, 0, 0, 0, 35, 0, 4), ('pooler', 256, 4096): (66, 18, 1, 0, 0, 1, 35, 0, 2)}
LT_WORKSPACE = 64 << 20  # the probe's
_LT_CPP = r"""
// dense2 C13 LT: BF16 out[m, n] = x[m, k] @ W[n, k]^T through cuBLASLt with an explicit configuration, built as
// lt_probe_v3 built its finalists (cublasLtMatmulAlgoInit, the eight config attributes, cublasLtMatmulAlgoCheck); FP32
// compute and scale; column-major C[n, m] = W^T (A = W as [k, n], op T) x B (x as [k, m]), the probe's descriptors.
// libcublasLt is the process's own (torch loaded it), reached through dlopen: nothing of it is linked.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace dense2_lt {
#define DENSE2_LT_FNS(X)                                                                                            \
  X(cublasLtCreate) X(cublasLtMatmulDescCreate) X(cublasLtMatmulDescSetAttribute) X(cublasLtMatrixLayoutCreate)     \
  X(cublasLtMatmulAlgoInit) X(cublasLtMatmulAlgoConfigGetAttribute) X(cublasLtMatmulAlgoConfigSetAttribute)          \
  X(cublasLtMatmulAlgoCheck) X(cublasLtMatmul)
#define DENSE2_LT_PTR(f) static decltype(&::f) f = nullptr;
DENSE2_LT_FNS(DENSE2_LT_PTR)
static cublasLtHandle_t handle = nullptr;

static void ck(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cublasLt ") + what + ": " + std::to_string(s));
}

// The entry points, once: no handle and no GPU needed.
static void load() {
  if (cublasLtMatmul) return;
  void* lib = dlopen("libcublasLt.so.13", RTLD_NOW | RTLD_NOLOAD);  // torch's copy, already loaded
  if (!lib) lib = dlopen("libcublasLt.so.13", RTLD_NOW);
  if (!lib) throw std::runtime_error(std::string("dlopen: ") + dlerror());
#define DENSE2_LT_SYM(f) \
  if (!(f = reinterpret_cast<decltype(f)>(dlsym(lib, #f)))) throw std::runtime_error("dlsym " #f);
  DENSE2_LT_FNS(DENSE2_LT_SYM)
}

void init() {
  load();
  if (!handle) ck(cublasLtCreate(&handle), "create");
}

// The probe's descriptors. Plans live for the process (captured graphs replay their calls), so nothing is destroyed.
struct Gemm {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  Gemm(int64_t m, int64_t n, int64_t k) {
    ck(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    const cublasOperation_t t = CUBLAS_OP_T, nt = CUBLAS_OP_N;
    ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)), "transa");
    ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nt, sizeof(nt)), "transb");
    ck(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k), "layout a");
    ck(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k), "layout b");
    ck(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n), "layout c");
  }
};

// Config attributes are 4 or 2 bytes: read and write each at its own size (little endian, the low bytes of a word).
static int64_t config(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
  size_t size = 0, written = 0;
  ck(cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, nullptr, 0, &size), "config size");
  uint64_t v = 0;
  if (size == 0 || size > sizeof(v)) throw std::runtime_error("cublasLt config: attribute size " + std::to_string(size));
  ck(cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &v, size, &written), "config");
  return static_cast<int64_t>(v);
}

static void set_config(cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr, int64_t value) {
  size_t size = 0;
  ck(cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, nullptr, 0, &size), "config size");
  if (size == 0 || size > sizeof(uint64_t)) throw std::runtime_error("cublasLt config: size " + std::to_string(size));
  const uint64_t v = static_cast<uint64_t>(value);
  ck(cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &v, size), "set config");
}

static const cublasLtMatmulAlgoConfigAttributes_t FIELDS[] = {
    CUBLASLT_ALGO_CONFIG_TILE_ID,     CUBLASLT_ALGO_CONFIG_SPLITK_NUM,    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
    CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_STAGES_ID,
    CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

struct Plan {
  Gemm g;
  cublasLtMatmulAlgo_t algo = {};
  Plan(int64_t m, int64_t n, int64_t k) : g(m, n, k) {}
};
static std::vector<Plan*> plans;

// cfg = [id, tile, splitk, reduction, swizzle, custom, stages, inner, cluster] (the probe's record): the plan's index,
// or an exception if cuBLASLt refuses or stores any field differently, or it needs more than `workspace` bytes.
int64_t plan(int64_t m, int64_t n, int64_t k, std::vector<int64_t> cfg, int64_t workspace) {
  if (!handle) throw std::runtime_error("cublasLt: init() first");
  if (cfg.size() != 9) throw std::runtime_error("cublasLt cfg: 9 fields");
  Plan* p = new Plan(m, n, k);
  ck(cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                            static_cast<int>(cfg[0]), &p->algo),
     "algo init");
  std::vector<int64_t> got{config(p->algo, CUBLASLT_ALGO_CONFIG_ID)};
  for (int i = 0; i < 8; ++i) set_config(p->algo, FIELDS[i], cfg[i + 1]);
  for (auto f : FIELDS) got.push_back(config(p->algo, f));
  if (got != cfg) throw std::runtime_error("cublasLt cfg: stored differently");
  cublasLtMatmulHeuristicResult_t res = {};
  ck(cublasLtMatmulAlgoCheck(handle, p->g.op, p->g.a, p->g.b, p->g.c, p->g.c, &p->algo, &res), "algo check");
  if (res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > static_cast<size_t>(workspace))
    throw std::runtime_error("cublasLt cfg: refused, state " + std::to_string(res.state) + ", workspace " +
                             std::to_string(res.workspaceSize));
  plans.push_back(p);
  return static_cast<int64_t>(plans.size()) - 1;
}

void run(int64_t i, int64_t w, int64_t x, int64_t out, int64_t workspace, int64_t workspace_size, int64_t stream) {
  const Plan& p = *plans.at(static_cast<size_t>(i));
  const float alpha = 1.f, beta = 0.f;
  ck(cublasLtMatmul(handle, p.g.op, &alpha, reinterpret_cast<const void*>(w), p.g.a, reinterpret_cast<const void*>(x),
                    p.g.b, &beta, reinterpret_cast<const void*>(out), p.g.c, reinterpret_cast<void*>(out), p.g.c,
                    &p.algo, reinterpret_cast<void*>(workspace), static_cast<size_t>(workspace_size),
                    reinterpret_cast<cudaStream_t>(stream)),
     "matmul");
}

// The eight writable fields set on a zeroed algorithm and read back: no handle or GPU (the CPU proof's hook).
std::vector<int64_t> roundtrip(std::vector<int64_t> fields) {
  load();
  if (fields.size() != 8) throw std::runtime_error("roundtrip: 8 fields");
  cublasLtMatmulAlgo_t algo = {};
  for (int i = 0; i < 8; ++i) set_config(algo, FIELDS[i], fields[i]);
  std::vector<int64_t> out;
  for (auto f : FIELDS) out.push_back(config(algo, f));
  return out;
}
}  // namespace dense2_lt

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &dense2_lt::init);
  m.def("plan", &dense2_lt::plan);
  m.def("run", &dense2_lt::run);
  m.def("roundtrip", &dense2_lt::roundtrip);
}
"""


def _build_lt():
    from torch.utils.cpp_extension import load_inline

    tag = hashlib.sha256(_LT_CPP.encode()).hexdigest()[:16]
    return load_inline(name=f"dense2_c13_lt_{tag}", cpp_sources=_LT_CPP, with_cuda=True, no_implicit_headers=True,
                       extra_cflags=["-O2"], extra_ldflags=["-ldl"])


def _lt(state):
    """The cuBLASLt module and a plan per LT_SELECT entry, each run once here on zeros: (module, {key: plan}, workspace),
    on a Hopper (SM90) GPU; else, or if any step is refused (printed), (None, {}, None), and C9's paths serve."""
    device = state["pooler"].device
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        return None, {}, None
    try:
        ext = _build_lt()
        with torch.cuda.device(device):
            ext.init()
            ws = torch.empty(LT_WORKSPACE, dtype=torch.uint8, device=device)
            stream = torch.cuda.current_stream(device).cuda_stream
            plans = {}
            for (layer, m, n), cfg in LT_SELECT.items():
                k = state[layer].shape[1]
                plans[(layer, m, n)] = ext.plan(m, n, k, list(cfg), LT_WORKSPACE)
                x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                ext.run(plans[(layer, m, n)], state[layer].data_ptr(), x.data_ptr(), out.data_ptr(), ws.data_ptr(),
                        LT_WORKSPACE, stream)
            torch.cuda.synchronize(device)
    except Exception as exc:  # a build, configuration or launch this machine refuses: C9's paths, and say so
        print(f"dense2_c13: LT disabled, C9's paths kept: {exc!r}")
        return None, {}, None
    print(f"dense2_c13: LT on {sorted(plans)}")
    return ext, plans, ws


def kernel_fn(data, state):
    x, layer = data["x"], data["config"]["layer"]
    if layer != "router":
        # D8: where D8_USE gives a resident config of the weight for the token count.
        d8 = _d8_use(x, layer, data["config"]["n"], state)
        if d8 is not None:
            out = torch.empty((x.shape[0], data["config"]["n"]), dtype=torch.bfloat16, device=x.device)
            state["d8"].run(d8[0], d8[1], d8[2].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                            torch.cuda.current_stream(x.device).cuda_stream)
            return out
        # D3: 1 to 32 tokens in one launch.
        proj = _proj_id(x, layer, data["config"]["n"], state)
        if proj is not None:
            out = torch.empty((x.shape[0], data["config"]["n"]), dtype=torch.bfloat16, device=x.device)
            state["ext"].proj(proj[0], proj[1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                              torch.cuda.current_stream(x.device).cuda_stream)
            return out
        # r35: LT_SELECT's (layer, tokens, n), the whole weight, through its cuBLASLt plan.
        lt = state["lt_plans"].get((layer, x.shape[0], data["config"]["n"]))
        if lt is not None and x.is_contiguous() and x.dtype == torch.bfloat16 and x.device == state["lt_ws"].device:
            out = torch.empty((x.shape[0], data["config"]["n"]), dtype=torch.bfloat16, device=x.device)
            state["lt"].run(lt, state[layer].data_ptr(), x.data_ptr(), out.data_ptr(), state["lt_ws"].data_ptr(),
                            LT_WORKSPACE, torch.cuda.current_stream(x.device).cuda_stream)
            return out
        # The unpooler's slice is its first N rows (all of them above 8 tokens).
        w = state[layer][: data["config"]["n"]]
        if _use_gemv(x, w, layer, state["gemv_device"]):
            return hopper_bf16_gemv(x, w)
        return _bf16_gemm_dispatch_impl(x, w, None)
    # D8: the router, where D8_USE gives a resident config for the token count.
    d8 = _d8_use(x, "router", data["config"]["n"], state)
    if d8 is not None:
        out = torch.empty((x.shape[0], ROUTER_N), dtype=torch.float32, device=x.device)
        state["d8"].run(d8[0], d8[1], d8[2].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                        torch.cuda.current_stream(x.device).cuda_stream)
        return out
    # R: 1 to 32 tokens in one launch.
    if _use_router(x, data["config"]["n"], state):
        out = torch.empty((x.shape[0], ROUTER_N), dtype=torch.float32, device=x.device)
        state["ext"].launch(state["router_frag"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                            torch.cuda.current_stream(x.device).cuda_stream)
        return out
    # R2: 65 to 256 tokens in one launch.
    if _use_router2(x, data["config"]["n"], state):
        out = torch.empty((x.shape[0], ROUTER_N), dtype=torch.float32, device=x.device)
        state["ext"].router2(state["router2_frag"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                             torch.cuda.current_stream(x.device).cuda_stream)
        return out
    # E1: 129 to 256 tokens, batched partial GEMMs and one reduce kernel.
    if _use_router_e1(x, data["config"]["n"], state):
        return _router_e1(x, state)
    # D2 from 2 tokens: at 8 the FP32 F.linear took 26 us against the packed GEMM's 9 us at 16 (s01 job a6f2eb3d).
    if x.shape[0] == 1:
        return F.linear(x.float(), state["router"])
    # D2: x @ [hi^T | lo^T] in one GEMM with FP32 output, then the hi part plus the lo part, in FP32.
    acc = torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)
    n = data["config"]["n"]
    return acc[:, :n] + acc[:, n:]
