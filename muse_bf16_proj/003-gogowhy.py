# okc: problem=muse_bf16_proj
"""muse_bf16_proj: out = x @ W[:n].T for the Muse projection layers qkv_gate, o, pooler, unpooler (BF16 weights,
BF16 out) and router (FP32 weight used as the allowed BF16 hi + lo pair, at m 1 as FP32 with FP32 FMAs; FP32
accumulation, FP32 out), on hand-written TMA / wgmma / mma.sync kernels compiled with
torch.utils.cpp_extension.load_inline in prepare().

What runs where. kernel_fn tries the blocks below in order; each block returns None outside the (layer, m) cells it
routes, and the next one runs:
  bq8                   pooler at 1..8, qkv_gate at 8: TMA ring of packed W stage blocks, mma.sync on block quad16's
                        11.25-bit quad code (pooler: one CTA per 32-row tile over the whole K, each CTA's last
                        stage on W's exact BF16 values, partials summed in shared memory; qkv_gate: K split over
                        clusters of 3, FP32 partials pushed to the owner over DSMEM)
  qkvpair               qkv_gate at 129..256: BF16 K pairs on 2-CTA clusters over 128-token x tiles (two consumer
                        warpgroups share every W stage; W packed in prepare into contiguous 72 x 64 boxes; the
                        FP32 pair partials exchanged over DSMEM); fallback qkv256
  tk16                  pooler at 16, unpooler and qkv_gate at 9..16: block quad32's TMA-ring kernel with a
                        16-token tile on quad32's packed quad code; elsewhere, or if quad32 refused the weights,
                        the blocks below
  qkv128c               qkv_gate at 65..128: BF16 cluster-4 K split on 80-row W tiles (SS-wgmma, the
                        partials exchanged inside the cluster over DSMEM as BF16 pairs, added in FP32;
                        fallback qkv128t)
  qkv256                qkv_gate at 129..256: BF16 TMA + SS-wgmma 72 x 64 tiles over the whole K (one
                        rolled consumer warpgroup), in place of the cuBLASLt configuration (its fallback)
  quad16                pooler, unpooler at 9..16: register-ring mma.sync weight stream on an 11.25-bit quad code
                        (low byte + sign per weight, a 9-bit index per 4 weights into a per-warp table of exponents)
  quad32                qkv_gate, o, pooler, unpooler at 17..64 (pooler / unpooler also at 9..16 when quad16 refused
                        the weights): TMA-ring RS-wgmma weight stream (K split on clusters, 32- or 64-token tiles;
                        qkv_gate at 17..32: the helper CTAs' partials reach the owner over DSMEM as BF16 pairs,
                        added in FP32)
                        on a 9-bit quad code (11.3-11.5 bits per weight; each stage carries its own escaped quads;
                        pooler / unpooler at m <= 32 read each stage's escape words trimmed to that stage's count;
                        the pooler / unpooler stage blocks stored grouped by 32 consecutive CTAs); at m <= 32 (here
                        and in tk16) qkv_gate runs each CTA's last ring stage, and the pooler the last ring stage
                        of each K-split cluster's owner CTA, on W's exact BF16 values (SS-wgmma, no decode)
  o256                  o at 241..256: BF16 TMA + wgmma 128 x 128 tiles, W's blocks stored grouped by 32 tiles,
                        time-paced first ring, per-warpgroup epilogue (warpgroup 1 issues its last k-blocks after
                        warpgroup 0's, so one warpgroup's epilogue overlaps the other's last MMAs; w256's unpooler
                        instance does the same)
  qkv128t               qkv_gate at 65..128: BF16, K split over clusters of 3, token-split warpgroups, 7-stage ring
  small32               pooler at 17..32 (12-bit weight stream, K halves on 2-CTA clusters; fallback of quad32) and
                        the unpooler slice (n 1024) at 1..4 (BF16 weight stream)
  wide128               unpooler at 72..128: 12-bit weight stream on 128-row tiles, both consumer warpgroups on
                        every stage, K halves on 2-CTA clusters (the partner's token half travels as BF16 pairs,
                        added in FP32); fallback stream128
  stream128             pooler, unpooler at 65..128: 12-bit weight stream, two 64-k blocks per ring stage (pooler: K
                        halves on 2-CTA clusters; the half partial each CTA sends its partner over DSMEM travels
                        as BF16 pairs, added in FP32)
  router-b / router-a   router at 2 <= m <= 256 (router-a: fallback at 9..256): split-K wgmma / register-ring
                        kernels on the hi + lo planes
  o128                  o at 65..128: BF16 64 x 128 tiles, W's 16 KB blocks stored grouped by 32 tiles
  w256                  pooler at 129..256, unpooler at 241..256 and o (fallback of o256): BF16 TMA + wgmma tiles
                        (the pooler instance: W's blocks stored grouped by 16 tiles, a tile's last k-block run as
                        two 64-column halves on their own FP32 partials, added once, and the first half stored
                        while the second half's wgmmas run)
  m16, m32b, bigm, m32, m8
                        m <= 32: weight-streaming split-K kernels (12-bit weight code where it pays); m > 32: the router
                        kernel and pinned cuBLASLt configurations
  base                  anything left: the zeolite / serpentine kernels, cuBLAS, SGLang's _bf16_gemm_dispatch_impl

Partial sums. Every MMA accumulates in FP32, and every split-K combine in this file's kernels and pinned cuBLASLt
configurations adds in FP32. Where an entry above names BF16 pairs, the partial that one CTA sends to another is first
rounded to BF16 (to nearest even); the receiver widens it exactly before the FP32 add (the rules allow split-K partial
sums held in BF16).

Weights. prepare() repacks every weight once and losslessly: permutations into the kernels' tile / swizzle orders, zero
padding, and a 12-bit code (sign, an exponent offset inside a per-matrix window, the low byte) whose out-of-window
elements get exact records that the kernels add as w x - dec x (row, k and the element's BF16 bits; in blocks m16 and
m32 row, k and the FP32 value w - dec, or two records holding -dec and w where that difference is not exact in FP32);
and two quad codes (block quad16's, which block bq8 packs too, and block quad32's: per weight its low byte and sign, per
4 weights a 9-bit index into a table built from the weights in prepare) that need no records; quad32's qkv_gate / pooler
packs also hold each CTA's last ring stage as W's exact BF16 values. Block wide128 also keeps the unpooler's 12-bit
units in a second, stage-major order (checked byte for byte), with per-CTA record tables re-coded from block
stream128's checked records (counts and ranges checked, not decoded). Every packer checks its output exactly (decoding +
records reproduce W bit for bit) and refuses on any failure, except that blocks m8 and bigm assert, so a failed check
stops prepare; the 12-bit packers also refuse at once a matrix with more out-of-window elements than their record cap. A
refused matrix keeps that block's default path. Every routed (layer, m) is run once in prepare and checked against an
FP64 reference (dense rows and one-nonzero probe rows compared with W's column); a failing cell is not routed.
Exceptions, only warmed up in prepare: block m32 at 8 < m <= 32 (behind checked blocks at every m), and block bigm's
owner-gather kernel (behind checked blocks) and router kernel (behind blocks router-b and router-a up to 256 tokens,
first in line at 257..1024); bigm's pinned cuBLASLt windows are checked at their two ends.

State across calls: weight-derived data and split-K workspaces / counters only (zeroed in prepare and left zeroed by
every call, or monotonic per-call ticket values; block bigm's owner-gather partial buffer and cuBLASLt workspace are
scratch, not zeroed, that a call writes before it reads), and block qkvpair's work-order table (which cluster runs which
tile; built in prepare from a probe of the hardware's CTA placement, never from any input, and read-only in calls); no
call reads anything derived from an earlier call's x. prepare() builds the extensions in threads that it joins before
returning. The routed paths allocate only their output; the fallbacks also allocate shape-only scratch tensors.
kernel_fn never synchronizes and is CUDA-graph capturable.

L2. Nothing is read or written with an evict_last policy, so no line keeps that priority past the call. The TMA units
read x's boxes without an L2 cache hint (an unhinted line is cached for the other CTAs' re-reads within the call,
like any line). Most of them stream the weights with evict_first; blocks w256, o256, qkv256 and qkvpair read W
without a hint, as do a few small code and record tables (block bq8's shared quad tables, block quad32's escape-trim
tables at m <= 32, block wide128's per-CTA record tables). No unit sets an evict_normal policy. No unit keeps counters
or flags across calls for L2 purposes.

Revision f.17: the same code as revision f.1; only this line differs (a text-only revision label).
"""

import time
from typing import TypedDict

import torch
import torch.nn.functional as F
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


# ============================================================================================================
# CUDA: the zeolite kernel family (proj.cu + wgmma_gen.h) and the serpentine kernel family (proj.cu +
# wgmma_swapab.cuh), each in its own namespace, launch switches pruned to the reachable instantiations, then the
# glue the pybind11 module calls.
_CUDA_SRC = r'''// ==== zeolite ====
// zeolite: swap-AB split-K weight-streaming GEMM for muse_bf16_proj on sm_90a.
// out[M, N] = x[M, K] @ W[N, K]^T computed as D[n, m] = W[n, :] . x[m, :] with wgmma m64nBMXk16
// (A = W tile from smem, B = x tile from smem, both K-major, 128B swizzle, loaded by TMA).
// Split-K partials are reduced with red.global.add.v4.f32 into a self-cleaning fp32 workspace;
// the last CTA of each tile (atomic counter) converts the tile to the output and re-zeroes it.
// Descriptor / TMA conventions follow DeepGEMM's sm90 helpers and CuTe's GmmaDescriptor (credit).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cudaTypedefs.h>

namespace zeolite {  // zeolite's sources in a namespace of their own (serpentine reuses its names)
// ---- wgmma_gen.h
// wgmma m64nNk16 f32 += bf16*bf16, A and B K-major smem descriptors (one generated specialization per N)
template <int N> struct Wgmma;
template <> struct Wgmma<8> {
  __device__ __forceinline__ static void mma(float (&d)[4], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<16> {
  __device__ __forceinline__ static void mma(float (&d)[8], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<24> {
  __device__ __forceinline__ static void mma(float (&d)[12], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<32> {
  __device__ __forceinline__ static void mma(float (&d)[16], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<48> {
  __device__ __forceinline__ static void mma(float (&d)[24], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<64> {
  __device__ __forceinline__ static void mma(float (&d)[32], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<96> {
  __device__ __forceinline__ static void mma(float (&d)[48], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<128> {
  __device__ __forceinline__ static void mma(float (&d)[64], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<192> {
  __device__ __forceinline__ static void mma(float (&d)[96], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(a), "l"(b));
  }
};
template <> struct Wgmma<256> {
  __device__ __forceinline__ static void mma(float (&d)[128], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(a), "l"(b));
  }
};
// ---- proj.cu (the launch switch at the end selects the instances used here)

#define DEVI __device__ __forceinline__

static constexpr int BK = 64;          // K elements per stage (128 bytes: one swizzle row)
static constexpr int NWG = 2;          // consumer warpgroups, 64 W rows each
static constexpr int BN = 64 * NWG;    // W rows per CTA tile

struct Params {
  const uint8_t* wptr;  // packed (cp.async mode: pre-swizzled) W
  float* ws;            // fp32 workspace, n_tiles*m_tiles tiles of [BMX][BN]
  unsigned* counters;   // per tile arrival counters
  void* out;            // [M, N] bf16 or fp32
  int M, N;
  int kb_total;         // K_w / BK
  int kx_blocks;        // K_x / BK (x's K, the router reuses x for the hi and lo halves)
  int kb_per_split;     // k blocks per split (splits >= 1 when kb_lead > 0)
  int kb_lead;          // cluster mode: k blocks of split 0 (the reducing leader), 0 = even split
  int S;                // splits
  int n_tiles;
  int nt_w;             // W row tiles in the packed weight (Nw / BN); W is packed [kb][nt_w][BN][BK]
};

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE_%=;\nbra WAIT_%=;\nDONE_%=:\n}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%3, %4}], [%2], %5;"
      :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(hint) : "memory");
}
DEVI void tma_load_2d_nh(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];"
      :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
DEVI uint64_t make_desc(const void* p) {
  uint64_t a = smem_u32(p);
  return ((a & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEVI void red_v4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int BMX, bool CL = false>
struct Cfg {
  static constexpr int W_BYTES = BN * BK * 2;          // 16 KB
  static constexpr int X_BYTES = BMX * BK * 2;         // BMX * 128 B
  static constexpr int STAGE = W_BYTES + ((X_BYTES + 1023) / 1024) * 1024;
  static constexpr int SMAX = BMX <= 16 ? 8 : (BMX == 32 ? 4 : (BMX == 64 ? 2 : 1));   // largest DSMEM cluster
  static constexpr int PART = CL ? (SMAX - 1) * BMX * 512 : 0;   // (S-1) partial tiles, fp32, fragment order
  static constexpr int STAGES_RAW = (200 * 1024 - PART) / STAGE;
  static constexpr int STAGES = STAGES_RAW > 8 ? 8 : STAGES_RAW;
  static constexpr int SC_LD = BN + 4;                 // staging row stride (floats)
  static constexpr int SMEM = STAGES * STAGE + PART + 1024 + 256;
  static_assert(BMX * SC_LD * 4 <= STAGES * STAGE, "staging must fit in the stage buffers");
};

template <int BMX, bool OUT_F32, bool CL, bool CPA>
__global__ void __launch_bounds__(128 * (NWG + 1), 1)
proj_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmX, const Params p) {
  using C = Cfg<BMX, CL>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  float* part = reinterpret_cast<float*>(smem + C::STAGES * C::STAGE);       // CL: [S-1][BMX/8][256 thr][4]
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::STAGES * C::STAGE + C::PART);
  uint64_t* empty = full + C::STAGES;
  uint64_t* redbar = empty + C::STAGES;
  __shared__ int s_last;

  const int split = blockIdx.x;
  const int tile_n = blockIdx.y;
  const int tile_m = blockIdx.z;
  const int n0 = tile_n * BN;
  const int m0 = tile_m * BMX;
  const int kb0 = p.kb_lead > 0 ? (split == 0 ? 0 : p.kb_lead + (split - 1) * p.kb_per_split) : split * p.kb_per_split;
  int kb1 = (p.kb_lead > 0 && split == 0) ? p.kb_lead : kb0 + p.kb_per_split;
  if (kb1 > p.kb_total) kb1 = p.kb_total;
  const int nkb = kb1 - kb0;

  const int wg = threadIdx.x / 128;
  const int tid = threadIdx.x;

  uint32_t crank = 0;
  if (CL) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  if (tid == 0) {
    for (int s = 0; s < C::STAGES; ++s) { mbar_init(&full[s], CPA ? 129 : 1); mbar_init(&empty[s], NWG); }
    if (CL) {
      mbar_init(redbar, 1);
      if (crank == 0) mbar_expect_tx(redbar, uint32_t(p.S - 1) * BMX * 512);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");

  if (wg == NWG) {
    // producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (CPA) {
      // all 128 producer threads stream W with cp.async.cg (16 B each, 8 per stage); W is prepacked as the
      // exact 128B-swizzled smem image, so global and shared offsets are equal. x still comes by TMA.
      const int pt = tid - NWG * 128;
      for (int it = 0; it < nkb; ++it) {
        const int s = it % C::STAGES;
        const uint32_t ph = (it / C::STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        uint8_t* st = smem + s * C::STAGE;
        const int kb = kb0 + it;
        if (pt == 0) {
          mbar_expect_tx(&full[s], C::X_BYTES);
          tma_load_2d_nh(st + C::W_BYTES, &tmX, &full[s], (kb % p.kx_blocks) * BK, m0);
        }
        const uint8_t* src = p.wptr + (size_t(kb) * p.nt_w + tile_n) * C::W_BYTES;
        const uint32_t dst = smem_u32(st);
#pragma unroll
        for (int j = 0; j < C::W_BYTES / (16 * 128); ++j) {
          const int off = (j * 128 + pt) * 16;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + off), "l"(src + off) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(&full[s])) : "memory");
      }
      return;
    }
    if (tid == NWG * 128) {
      const uint64_t hint_w = 0x12F0000000000000ull;   // EVICT_FIRST: W is streamed once
      for (int it = 0; it < nkb; ++it) {
        const int s = it % C::STAGES;
        const uint32_t ph = (it / C::STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        uint8_t* st = smem + s * C::STAGE;
        mbar_expect_tx(&full[s], C::W_BYTES + C::X_BYTES);
        const int kb = kb0 + it;
        tma_load_2d(st, &tmW, &full[s], 0, (kb * p.nt_w + tile_n) * BN, hint_w);
        const int kx = (kb % p.kx_blocks) * BK;
        tma_load_2d_nh(st + C::W_BYTES, &tmX, &full[s], kx, m0);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  // consumers
  constexpr int NACC = BMX / 2;
  float d[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) d[i] = 0.f;

  for (int it = 0; it < nkb; ++it) {
    const int s = it % C::STAGES;
    const uint32_t ph = (it / C::STAGES) & 1;
    mbar_wait(&full[s], ph);
    uint8_t* st = smem + s * C::STAGE;
    const uint64_t da = make_desc(st + wg * (64 * 128));
    const uint64_t db = make_desc(st + C::W_BYTES);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) Wgmma<BMX>::mma(d, da + 2 * kk, db + 2 * kk);
    wg_commit();
    wg_wait<1>();
    if (it > 0 && (tid % 128) == 0) mbar_arrive(&empty[(it - 1) % C::STAGES]);
  }
  wg_wait<0>();

  if (CL) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    constexpr int NT4 = NWG * 128;
    if (crank != 0) {
      // push this CTA's fp32 partial (fragment order) into the leader's smem; complete_tx on its barrier
      uint32_t rpart, rbar;
      const uint32_t lpart = smem_u32(part + (size_t(crank - 1) * (BMX / 8) * NT4 + tid) * 4);
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rpart) : "r"(lpart));
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rbar) : "r"(smem_u32(redbar)));
#pragma unroll
      for (int j = 0; j < BMX / 8; ++j)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(rpart + j * NT4 * 16), "f"(d[4 * j]), "f"(d[4 * j + 1]), "f"(d[4 * j + 2]),
                        "f"(d[4 * j + 3]), "r"(rbar) : "memory");
      return;
    }
    mbar_wait(redbar, 0);
    for (int r = 0; r < p.S - 1; ++r) {
#pragma unroll
      for (int j = 0; j < BMX / 8; ++j) {
        const float4 v = *reinterpret_cast<const float4*>(part + ((size_t(r) * (BMX / 8) + j) * NT4 + tid) * 4);
        d[4 * j] += v.x; d[4 * j + 1] += v.y; d[4 * j + 2] += v.z; d[4 * j + 3] += v.w;
      }
    }
  }

  // stage the accumulator tile to smem as sC[col = token][row = W row], fp32
  named_bar(1, NWG * 128);   // every consumer finished reading the stage buffers
  float* sC = reinterpret_cast<float*>(smem);
  {
    const int w = (tid % 128) / 32, l = tid % 32;
    const int row = wg * 64 + w * 16 + (l / 4);
#pragma unroll
    for (int j = 0; j < BMX / 8; ++j) {
      const int col = j * 8 + (l % 4) * 2;
      sC[col * C::SC_LD + row] = d[j * 4 + 0];
      sC[(col + 1) * C::SC_LD + row] = d[j * 4 + 1];
      sC[col * C::SC_LD + row + 8] = d[j * 4 + 2];
      sC[(col + 1) * C::SC_LD + row + 8] = d[j * 4 + 3];
    }
  }
  named_bar(1, NWG * 128);

  const int NT = NWG * 128;
  const int mvalid = min(BMX, p.M - m0);
  constexpr int R4 = BN / 4;
  if (CL || p.S == 1) {
    for (int idx = tid; idx < mvalid * R4; idx += NT) {
      const int col = idx / R4, r = (idx % R4) * 4;
      const int n = n0 + r;
      if (n >= p.N) continue;
      float4 v = *reinterpret_cast<const float4*>(&sC[col * C::SC_LD + r]);
      const size_t o = size_t(m0 + col) * p.N + n;
      if (OUT_F32) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(p.out) + o) = v;
      } else {
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.out) + o) = u;
      }
    }
    return;
  }

  const int tile_id = tile_m * p.n_tiles + tile_n;
  float* ws = p.ws + size_t(tile_id) * (BMX * BN);
  const int total4 = mvalid * R4;
  for (int idx = tid; idx < total4; idx += NT) {
    const int col = idx / R4, r = (idx % R4) * 4;
    float4 v = *reinterpret_cast<const float4*>(&sC[col * C::SC_LD + r]);
    red_v4(ws + col * BN + r, v);
  }
  named_bar(1, NWG * 128);
  if (tid == 0) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(&p.counters[tile_id]) : "memory");
    s_last = (old == unsigned(p.S - 1));
  }
  named_bar(1, NWG * 128);
  if (!s_last) return;
  constexpr int UNR = 8;
  for (int base = tid; base < total4; base += NT * UNR) {
    float4 v[UNR];
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
      const int idx = base + u * NT;
      if (idx < total4) {
        const int col = idx / R4, r = (idx % R4) * 4;
        v[u] = __ldcg(reinterpret_cast<const float4*>(ws + col * BN + r));
      }
    }
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
      const int idx = base + u * NT;
      if (idx < total4) {
        const int col = idx / R4, r = (idx % R4) * 4;
        __stcg(reinterpret_cast<float4*>(ws + col * BN + r), make_float4(0.f, 0.f, 0.f, 0.f));
        const int n = n0 + r;
        if (n < p.N) {
          const size_t o = size_t(m0 + col) * p.N + n;
          if (OUT_F32) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(p.out) + o) = v[u];
          } else {
            __nv_bfloat162 a = __floats2bfloat162_rn(v[u].x, v[u].y), b = __floats2bfloat162_rn(v[u].z, v[u].w);
            uint2 q; q.x = *reinterpret_cast<uint32_t*>(&a); q.y = *reinterpret_cast<uint32_t*>(&b);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.out) + o) = q;
          }
        }
      }
    }
  }
  if (tid == 0) p.counters[tile_id] = 0u;
}

// ------------------------------------------------------------------------------------------ host
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

static int encode_2d(CUtensorMap* map, const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_inner,
                     uint32_t box_outer) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
    if (!fn) return -100;
    g_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {inner * 2};
  cuuint32_t box[2] = {box_inner, box_outer};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : -200 - int(r);
}

template <int BMX, bool F32, bool CL, bool CPA>
static int launch_t(const CUtensorMap& tw, const CUtensorMap& tx, const Params& p, int m_tiles, cudaStream_t st) {
  using C = Cfg<BMX, CL>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(proj_kernel<BMX, F32, CL, CPA>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (e != cudaSuccess) return -300 - int(e);
    attr = true;
  }
  if (CL && p.S > C::SMAX) return -2;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.S, p.n_tiles, m_tiles);
  cfg.blockDim = dim3(128 * (NWG + 1));
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL ? p.S : 1;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = CL ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, proj_kernel<BMX, F32, CL, CPA>, tw, tx, p);
  return e == cudaSuccess ? 0 : -400 - int(e);
}

// x [M, Kx] bf16; w: W [Nw, Kw] bf16 packed as [Nw/BN][Kw/BK][BN][BK] (each TMA box one contiguous 16 KB
// block; Kw = Kx, or 2*Kx for the router's hi|lo); out [M, N] bf16 or f32
extern "C" int proj_launch(const void* x, const void* w, void* out, float* ws, unsigned* counters, int M, int Kx,
                           int Kw, int Nw, int N, int bmx, int S, int out_f32, int mode, int lead_extra, void* stream) {
  CUtensorMap tw, tx;
  int r = encode_2d(&tw, w, BK, uint64_t(Nw / BN) * (Kw / BK) * BN, BK, BN);
  if (r) return r;
  r = encode_2d(&tx, x, Kx, M, BK, bmx);
  if (r) return r;
  Params p;
  p.wptr = reinterpret_cast<const uint8_t*>(w);
  p.ws = ws;
  p.counters = counters;
  p.out = out;
  p.M = M; p.N = N;
  p.kb_total = Kw / BK;
  p.kx_blocks = Kx / BK;
  p.S = S;
  p.kb_per_split = (p.kb_total + S - 1) / S;
  p.kb_lead = 0;
  if ((mode & 1) && S > 1 && lead_extra > 0) {
    p.kb_lead = p.kb_per_split + lead_extra;
    p.kb_per_split = (p.kb_total - p.kb_lead + S - 2) / (S - 1);
  }
  p.n_tiles = (N + BN - 1) / BN;
  p.nt_w = Nw / BN;
  const int m_tiles = (M + bmx - 1) / bmx;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const bool cl = (mode & 1) && S > 1;
  const bool cpa = (mode & 2) != 0;
  // Only the instantiations this file reaches are built (compile time counts toward
  // the run's time limit): BF16 out (the router never routes here), no cp.async (no _TUNED mode has bit 2),
  // cluster DSMEM reduce at BMX 8/16/32 (the tuned mode-1 cells), plain red.v4 + last-CTA at BMX 8/16/32/64
  // (M <= 48). Any other combination returns -1, as an unknown bmx did.
  if (cpa || out_f32) return -1;
  switch (bmx) {
    case 8:
      return cl ? launch_t<8, false, true, false>(tw, tx, p, m_tiles, st)
                : launch_t<8, false, false, false>(tw, tx, p, m_tiles, st);
    case 16:
      return cl ? launch_t<16, false, true, false>(tw, tx, p, m_tiles, st)
                : launch_t<16, false, false, false>(tw, tx, p, m_tiles, st);
    case 32:
      return cl ? launch_t<32, false, true, false>(tw, tx, p, m_tiles, st)
                : launch_t<32, false, false, false>(tw, tx, p, m_tiles, st);
    case 64:
      if (cl) return -1;
      return launch_t<64, false, false, false>(tw, tx, p, m_tiles, st);
    default: return -1;
  }
}
}  // namespace zeolite
#undef DEVI

// ==== serpentine ====
// serpentine: single-launch stream-K swap-AB wgmma projection for muse_bf16_proj (Hopper, sm_90a).
//   out[M, N] = x[M, K] @ W[N, K]^T  (bf16 in, fp32 accumulate; router: W = hi + lo bf16 planes, fp32 out)
// Every CTA (1 per SM) streams a contiguous range of (n-tile, k-block) units of W through a TMA ring;
// two consumer warpgroups run wgmma with W as the A operand (64 rows each) and x^T as B (MPAD tokens).
// Split-K partials are reduced with red.global.add.f32 into a self-cleaning fp32 workspace; the CTA that
// completes a tile (per-tile arrival counter) converts it to the output and re-zeroes workspace + counter.
// wgmma descriptor / swizzle helpers (wgmma_swapab.cuh).
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
// ---- wgmma_swapab.cuh (without the unused WgmmaBf16SS specializations)
// wgmma_swapab.cuh -- self-contained (no CUTLASS / CuTe) Hopper sm_90a swap-AB WGMMA building block.
//
// Use case:  out[M, N] = x[M, K] @ W[N, K]^T   (bf16 in, fp32 accumulate), M = tokens small (8..256), W huge.
// Swap-AB:   out^T[N, M] = W[N, K] @ x[M, K]^T, issued as
//              wgmma.mma_async.sync.aligned.m64n{NTOK}k16.f32.bf16.bf16  D, descA, descB, ...
//            wgmma A operand (64 x 16, "M x K")  = 64 rows of W (N dim) x 16 K  -> K-major (W is [N,K] row-major)
//            wgmma B operand (16 x NTOK, "K x N") = x^T, i.e. NTOK rows of x x 16 K -> K-major (x is [M,K] row-major)
//            wgmma D (64 x NTOK)                 = out^T tile: D[n_local][m_local] = out[m0+m_local][n0+n_local]
//            Both operands are read from shared memory through 64-bit matrix descriptors (".SS" form),
//            imm-trans-a = imm-trans-b = 0 (both K-major), imm-scale-a = imm-scale-b = 1.
//
// Build: nvcc -arch=sm_90a (wgmma needs the arch-specific 'a' target; see SWAPAB_WGMMA_ENABLED).
//
// ===================================================================================================
// 1. Shared-memory tile layout: K-major, 128-byte swizzle ("SW128"), bf16
// ===================================================================================================
//   A "tile" is [ROWS x 64] bf16 for one 64-wide K-block (ROWS = 64 for W, ROWS = NTOK for x;
//   ROWS must be a multiple of 8). Each tile row = 64 bf16 = 128 bytes = eight 16-byte chunks.
//   Row r occupies bytes [r*128, r*128+128) of the tile. Logical 16-byte chunk c (holding K elements
//   8c .. 8c+7 of that row) is stored at physical chunk  (c ^ (r % 8)):
//
//       byte_offset(r, k) = r*128 + (((k/8) ^ (r%8)) * 16) + (k%8)*2
//
//       physical chunk ->  0 1 2 3 4 5 6 7
//       row 0 (r%8==0)  :  0 1 2 3 4 5 6 7     (entries = logical chunk stored there)
//       row 1           :  1 0 3 2 5 4 7 6
//       row 2           :  2 3 0 1 6 7 4 5
//       row 3           :  3 2 1 0 7 6 5 4
//       row 4           :  4 5 6 7 0 1 2 3
//       row 5           :  5 4 7 6 1 0 3 2
//       row 6           :  6 7 4 5 2 3 0 1
//       row 7           :  7 6 5 4 3 2 1 0
//
//   Equivalently, on the absolute shared-memory byte address: bits[4:7) ^= bits[7:10)
//   (CuTe Swizzle<3,4,3>). The XOR is taken on the *absolute* address, so every tile
//   base MUST be 1024-byte aligned (one 8-row x 128-B swizzle atom = 1024 B); then the descriptor's
//   "base offset" field is 0. A tile of R rows is R*128 bytes (a multiple of 1024 when R%8 == 0),
//   so tiles packed back to back stay 1024-aligned.
//
//   This is exactly what a TMA load (cp.async.bulk.tensor.2d) produces for a 2D bf16 tensor map
//   with box = {64 (K, innermost), ROWS} and CU_TENSOR_MAP_SWIZZLE_128B into a 1024-aligned
//   destination. Without TMA, 16-byte global loads + 16-byte st.shared into the same layout do the same.
//
// ===================================================================================================
// 2. Matrix descriptor (PTX ISA 9.7.17.5.1.2.2 "Matrix Descriptor Format"), 64-bit
// ===================================================================================================
//     bits  0..13 (14b): encode(matrix start address)          encode(x) = (x & 0x3FFFF) >> 4
//     bits 14..15       : reserved (0)
//     bits 16..29 (14b): encode(leading dimension byte offset, LBO)
//     bits 30..31       : reserved (0)
//     bits 32..45 (14b): encode(stride dimension byte offset, SBO)
//     bits 46..48       : reserved (0)
//     bits 49..51 ( 3b): matrix base offset (0 when the swizzle pattern starts on a 1024-B boundary
//                        for SW128; else (pattern_start_addr >> 7) & 7)
//     bits 52..61       : reserved (0)
//     bits 62..63 ( 2b): swizzle mode: 0 = none/interleave, 1 = 128B, 2 = 64B, 3 = 32B
//
//   For our K-major SW128 bf16 tiles:
//     start address = smem byte address of the tile (+ 32 B per k16 step, see below)
//     LBO           = "not used for K-major swizzled layouts, assumed 1" -> we encode 1 (16 B), as CUTLASS does
//     SBO           = 1024 B: offset between consecutive 8-row groups (8 rows x 128 B)  -> encoded 64
//     base offset   = 0  (tile 1024-B aligned)
//     layout        = 1  (128B swizzle)
//   => desc = 0x4000'0040'0001'0000 | (smem_addr >> 4)
//   (e.g. tile at smem address 0x400 -> 0x4000004000010040)
//
//   K advance inside the 64-wide swizzled K-block: each wgmma k16 consumes 16 bf16 = 32 bytes of K,
//   so step kk (0..3) uses start address = tile_base + 32*kk, i.e. descriptor + 2*kk (the address
//   field is in 16-byte units). This is valid because the swizzle XOR bits[4:7) ^= bits[7:10) is a
//   function of the whole address start + r*128 + c*16; with a 1024-aligned tile
//   bits[7:10) are still the row index r and the +32*kk only shifts the logical chunk index.
//   The next K-block is simply a different tile (different start address).
//
// ===================================================================================================
// 3. Accumulator fragment (m64nNk16, .f32 D): N/2 fp32 registers per thread (PTX Figure 152)
// ===================================================================================================
//   thread t in [0,128) of the warpgroup, warp w = t/32, lane l = t%32, register i in [0, N/2):
//       row (wgmma M = W row, n_local) = 16*w + l/4 + 8*((i/2) % 2)
//       col (wgmma N = token, m_local) = 8*(i/4) + 2*(l%4) + (i%2)
//   i.e. for each 8-column chunk j = i/4:  d[4j+0], d[4j+1] -> row r0   , cols 8j+2(l%4)+{0,1}
//                                          d[4j+2], d[4j+3] -> row r0+8 , cols 8j+2(l%4)+{0,1}
//   With swap-AB: acc[i] == out[m0 + m_local][n0 + n_local].
//
// ===================================================================================================
// 4. Synchronization rules (PTX "Async Proxy", wgmma.fence)
// ===================================================================================================
//   * wgmma reads smem through the async proxy. After writing a tile with ordinary st.shared, the
//     writing threads must execute fence.proxy.async.shared::cta, then a
//     CTA barrier, before any wgmma reads it. (Not needed for TMA-written tiles: TMA is async proxy;
//     wait on the mbarrier instead.)
//   * wgmma_fence() before the first wgmma of a batch and whenever accumulator registers were touched
//     by non-wgmma instructions. wgmma_commit_group() closes a batch; wgmma_wait_group<N>() waits until
//     at most N batches are pending. Do not read/write acc or overwrite the smem tiles until waited.
//   * wgmma is .sync.aligned: all 128 threads of the warpgroup must execute it uniformly; the
//     warpgroup must be 4 contiguous warps with warp index % 4 == 0 for the first one.

#include <cstdint>
#include <cuda_bf16.h>

// wgmma / setmaxnreg exist only in the arch-specific sm_90a target. nvcc 13 with `-arch=sm_90a` also
// emits a generic compute_90 PTX image, in which these instructions are illegal.
// So the instructions are emitted only when __CUDA_ARCH_FEAT_SM90_ALL is defined (the sm_90a pass,
// same guard CUTLASS uses); in any other device pass the wrappers compile to a trap. On a Hopper GPU the
// runtime always picks the sm_90a cubin, so the trap path is never executed there.
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SWAPAB_WGMMA_ENABLED 1
#else
#define SWAPAB_WGMMA_ENABLED 0
#endif

namespace swapab {

__device__ __forceinline__ void swapab_unsupported_arch() {
#if defined(__CUDA_ARCH__)
  asm volatile("trap;");
#endif
}

// ---------------------------------------------------------------------------------------------------
// Descriptor construction
// ---------------------------------------------------------------------------------------------------
enum SwizzleMode : uint32_t {
  kSwizzleNone = 0,  // no swizzle / interleave
  kSwizzle128B = 1,
  kSwizzle64B  = 2,
  kSwizzle32B  = 3,
};

constexpr uint32_t kSw128SBO       = 1024;  // K-major SW128: stride between 8-row groups
constexpr uint32_t kSw128LBO       = 16;    // unused for K-major swizzled ("assumed 1"); encoded as 1

__host__ __device__ constexpr uint64_t desc_encode(uint32_t x) { return (uint64_t)((x & 0x3FFFFu) >> 4); }

// Build a descriptor from a raw 32-bit shared-memory (shared window) byte address.
__host__ __device__ constexpr uint64_t make_smem_desc_addr(uint32_t smem_addr, uint32_t swizzle,
                                                           uint32_t lbo_bytes, uint32_t sbo_bytes,
                                                           uint32_t base_offset = 0) {
  return desc_encode(smem_addr)                       // bits  0..13 start address >> 4
       | (desc_encode(lbo_bytes) << 16)               // bits 16..29 LBO >> 4
       | (desc_encode(sbo_bytes) << 32)               // bits 32..45 SBO >> 4
       | ((uint64_t)(base_offset & 0x7u) << 49)       // bits 49..51 base offset
       | ((uint64_t)(swizzle & 0x3u) << 62);          // bits 62..63 swizzle mode
}

// Compile-time check of the bit layout (tile at 0x400, SW128, LBO 16, SBO 1024).
static_assert(make_smem_desc_addr(0x400, kSwizzle128B, 16, 1024) == 0x4000004000010040ull,
              "descriptor bit layout");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// make_smem_desc(ptr, layout/swizzle, LBO, SBO): ptr is a generic pointer into shared memory.
__device__ __forceinline__ uint64_t make_smem_desc(const void* smem_ptr, uint32_t swizzle,
                                                   uint32_t lbo_bytes, uint32_t sbo_bytes) {
  return make_smem_desc_addr(smem_u32(smem_ptr), swizzle, lbo_bytes, sbo_bytes, 0);
}

// Convenience: descriptor for a K-major SW128 bf16 [ROWS x 64] tile (1024-B aligned).
__device__ __forceinline__ uint64_t make_desc_kmajor_sw128(const void* tile) {
  return make_smem_desc(tile, kSwizzle128B, kSw128LBO, kSw128SBO);
}

// ---------------------------------------------------------------------------------------------------
// Fences / wgmma group control
// ---------------------------------------------------------------------------------------------------
__device__ __forceinline__ void wgmma_fence() {
#if SWAPAB_WGMMA_ENABLED
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#else
  swapab_unsupported_arch();
#endif
}
__device__ __forceinline__ void wgmma_commit_group() {
#if SWAPAB_WGMMA_ENABLED
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#else
  swapab_unsupported_arch();
#endif
}
template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
  static_assert(N >= 0 && N <= 7, "wgmma.wait_group N in [0,7]");
#if SWAPAB_WGMMA_ENABLED
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#else
  swapab_unsupported_arch();
#endif
}
// Compiler-level fence on accumulator registers (keeps the compiler from moving acc accesses
// across the async wgmma region). Use on every acc register before wgmma_fence() and after wait.
__device__ __forceinline__ void wgmma_fence_operand(float& r) { asm volatile("" : "+f"(r)::"memory"); }
template <int NACC>
__device__ __forceinline__ void wgmma_fence_acc(float (&acc)[NACC]) {
#pragma unroll
  for (int i = 0; i < NACC; ++i) wgmma_fence_operand(acc[i]);
}

// ---------------------------------------------------------------------------------------------------
// wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16, A and B from smem descriptors, both K-major.
//   d[N/2] (+)= A(64x16) * B(16xN);  scale_d = 0 -> D = A*B (ignore old d), 1 -> D += A*B.
//   Operand list: d..., descA, descB, p(scale-d), imm-scale-a=1, imm-scale-b=1, imm-trans-a=0, imm-trans-b=0
// Explicit specializations below (inline asm operand lists cannot be pack-expanded).
// ---------------------------------------------------------------------------------------------------
template <int N> struct WgmmaBf16SS;  // N in {8, 16, 24, ..., 256}
// Only the specializations the kernel instantiates (N = MPAD in 8, 16, 32, 64, 128, 256) are kept;
// the other 26 (N = 24, 40, ..., 248) are never used by proj.cu.

template <> struct WgmmaBf16SS<8> {
  static constexpr int kNumAcc = 4;
  __device__ __forceinline__ static void mma(uint64_t desc_a, uint64_t desc_b, float* d, int scale_d) {
#if SWAPAB_WGMMA_ENABLED
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
    (void)desc_a; (void)desc_b; (void)d; (void)scale_d; swapab_unsupported_arch();
#endif
  }
};

template <> struct WgmmaBf16SS<16> {
  static constexpr int kNumAcc = 8;
  __device__ __forceinline__ static void mma(uint64_t desc_a, uint64_t desc_b, float* d, int scale_d) {
#if SWAPAB_WGMMA_ENABLED
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
    (void)desc_a; (void)desc_b; (void)d; (void)scale_d; swapab_unsupported_arch();
#endif
  }
};

template <> struct WgmmaBf16SS<32> {
  static constexpr int kNumAcc = 16;
  __device__ __forceinline__ static void mma(uint64_t desc_a, uint64_t desc_b, float* d, int scale_d) {
#if SWAPAB_WGMMA_ENABLED
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7,"
      "%8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
    (void)desc_a; (void)desc_b; (void)d; (void)scale_d; swapab_unsupported_arch();
#endif
  }
};

template <> struct WgmmaBf16SS<64> {
  static constexpr int kNumAcc = 32;
  __device__ __forceinline__ static void mma(uint64_t desc_a, uint64_t desc_b, float* d, int scale_d) {
#if SWAPAB_WGMMA_ENABLED
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7,"
      "%8, %9, %10, %11, %12, %13, %14, %15,"
      "%16, %17, %18, %19, %20, %21, %22, %23,"
      "%24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
    (void)desc_a; (void)desc_b; (void)d; (void)scale_d; swapab_unsupported_arch();
#endif
  }
};

template <> struct WgmmaBf16SS<128> {
  static constexpr int kNumAcc = 64;
  __device__ __forceinline__ static void mma(uint64_t desc_a, uint64_t desc_b, float* d, int scale_d) {
#if SWAPAB_WGMMA_ENABLED
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7,"
      "%8, %9, %10, %11, %12, %13, %14, %15,"
      "%16, %17, %18, %19, %20, %21, %22, %23,"
      "%24, %25, %26, %27, %28, %29, %30, %31,"
      "%32, %33, %34, %35, %36, %37, %38, %39,"
      "%40, %41, %42, %43, %44, %45, %46, %47,"
      "%48, %49, %50, %51, %52, %53, %54, %55,"
      "%56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
    (void)desc_a; (void)desc_b; (void)d; (void)scale_d; swapab_unsupported_arch();
#endif
  }
};

template <> struct WgmmaBf16SS<256> {
  static constexpr int kNumAcc = 128;
  __device__ __forceinline__ static void mma(uint64_t desc_a, uint64_t desc_b, float* d, int scale_d) {
#if SWAPAB_WGMMA_ENABLED
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7,"
      "%8, %9, %10, %11, %12, %13, %14, %15,"
      "%16, %17, %18, %19, %20, %21, %22, %23,"
      "%24, %25, %26, %27, %28, %29, %30, %31,"
      "%32, %33, %34, %35, %36, %37, %38, %39,"
      "%40, %41, %42, %43, %44, %45, %46, %47,"
      "%48, %49, %50, %51, %52, %53, %54, %55,"
      "%56, %57, %58, %59, %60, %61, %62, %63,"
      "%64, %65, %66, %67, %68, %69, %70, %71,"
      "%72, %73, %74, %75, %76, %77, %78, %79,"
      "%80, %81, %82, %83, %84, %85, %86, %87,"
      "%88, %89, %90, %91, %92, %93, %94, %95,"
      "%96, %97, %98, %99, %100, %101, %102, %103,"
      "%104, %105, %106, %107, %108, %109, %110, %111,"
      "%112, %113, %114, %115, %116, %117, %118, %119,"
      "%120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
        "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
        "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
        "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
        "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
    (void)desc_a; (void)desc_b; (void)d; (void)scale_d; swapab_unsupported_arch();
#endif
  }
};

// Number of fp32 accumulator registers per thread for m64nNk16 (= 64*N/128 = N/2).
template <int N> constexpr int kNumAcc = N / 2;

template <int N>
__device__ __forceinline__ void wgmma_m64nNk16_bf16(uint64_t desc_a, uint64_t desc_b, float* acc, int scale_d) {
  static_assert(N % 8 == 0 && N >= 8 && N <= 256, "N must be a multiple of 8 in [8,256]");
  WgmmaBf16SS<N>::mma(desc_a, desc_b, acc, scale_d);
}

// ---------------------------------------------------------------------------------------------------
// Accumulator fragment -> (n_local, m_local) for m64nNk16 f32 D (thread t in [0,128), register i)
// ---------------------------------------------------------------------------------------------------
__host__ __device__ __forceinline__ constexpr int acc_row(int t, int i) {  // wgmma M index = W row (n)
  return 16 * (t >> 5) + ((t & 31) >> 2) + 8 * ((i >> 1) & 1);
}
__host__ __device__ __forceinline__ constexpr int acc_col(int t, int i) {  // wgmma N index = token (m)
  return 8 * (i >> 2) + 2 * (t & 3) + (i & 1);
}

}  // namespace swapab

namespace serpentine {  // serpentine's proj.cu in a namespace of its own
using namespace swapab;
// ---- proj.cu (the instantiation list at the end names the instances used here)

#define DEVI __device__ __forceinline__
constexpr int SEGMAX = 8;
#ifndef DIRECT_ROUTER
#define DIRECT_ROUTER 1
#endif
#ifndef SMAX
#define SMAX 16
#endif

DEVI uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_addr(bar)), "r"(count));
}
DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_addr(bar)), "r"(bytes)
               : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_addr(bar)) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t a = smem_addr(bar);
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(a),
      "r"(parity)
      : "memory");
}
DEVI void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%3, %4}], [%2], %5;\n" ::"r"(smem_addr(dst)),
      "l"((uint64_t)map), "r"(smem_addr(bar)), "r"(c0), "r"(c1), "l"(policy)
      : "memory");
}
DEVI void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(
          smem_addr(dst)),
      "l"((uint64_t)src), "r"(bytes), "r"(smem_addr(bar)), "l"(policy)
      : "memory");
}
DEVI void prefetch_map(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];\n" ::"l"((uint64_t)map) : "memory");
}
DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
DEVI void tma_load_2d_nh(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];\n" ::"r"(smem_addr(dst)),
      "l"((uint64_t)map), "r"(smem_addr(bar)), "r"(c0), "r"(c1)
      : "memory");
}
DEVI void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p), "f"(v) : "memory");
}
DEVI void bar_consumers(int nthreads) { asm volatile("bar.sync 1, %0;\n" ::"r"(nthreads) : "memory"); }

struct Params {
  const uint8_t* w0;       // packed W plane: [n_tiles][KB][BN rows][128 B swizzled] (one unit contiguous)
  const uint8_t* w1;       // second plane (router lo), same layout
  void* out;               // [M, N] bf16 or fp32
  float* ws;               // [M, N] fp32 workspace, zero at every call's start and end
  int* cnt;                // [n_tiles] arrival counters, zero at every call's start and end
  int M, N, KB;            // tokens (<= MPAD), output columns, k-blocks of 64
  int direct;              // fp32 out only: out was zeroed by the PDL predecessor; red straight into out
};

template <int MPAD, int R, int P, bool OUT_F32, int STAGES, int WG>
__global__ void __launch_bounds__(128 * (WG + 1), 1)
proj_kernel(const __grid_constant__ CUtensorMap tmX, Params prm) {
  constexpr int BN = 64 * WG * R;             // W rows per tile
  constexpr int W_BYTES = BN * 128;           // one plane of a unit
  constexpr int X_BYTES = MPAD * 128;
  constexpr int STAGE_BYTES = P * W_BYTES + X_BYTES;
  constexpr int NACC = MPAD / 2;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE_BYTES);
  uint64_t* empty = full + STAGES;
  int* s_tile = (int*)(empty + STAGES);   // [SEGMAX] tiles this CTA touched
  int* s_n = s_tile + SEGMAX;             // [SEGMAX] k-blocks it did of each
  volatile int* s_last = s_n + SEGMAX;    // [SEGMAX] 1 if this CTA completed that tile

  const int tid = threadIdx.x;
  const int wgid = tid / 128;  // 0 = producer, 1..WG = consumers
  const int KB = prm.KB;
  const int n_tiles = (prm.N + BN - 1) / BN;
  const int U = n_tiles * KB;
  const int G = gridDim.x;
  const int u0 = (int)(((long long)blockIdx.x * U) / G);
  const int u1 = (int)(((long long)(blockIdx.x + 1) * U) / G);

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], WG * 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wgid == 0) {
    if (tid == 0) {
      prefetch_map(&tmX);
      const uint64_t pw = policy_evict_first();
      int it = 0;
      for (int u = u0; u < u1; ++u, ++it) {
        const int s = it % STAGES;
        const uint32_t ph = (it / STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        mbar_expect_tx(&full[s], STAGE_BYTES);
        const int tile = u / KB, kb = u - tile * KB;
        uint8_t* st = smem + s * STAGE_BYTES;
        bulk_load(st, prm.w0 + (size_t)u * W_BYTES, W_BYTES, &full[s], pw);
        if (P > 1) bulk_load(st + W_BYTES, prm.w1 + (size_t)u * W_BYTES, W_BYTES, &full[s], pw);
        tma_load_2d_nh(st + P * W_BYTES, &tmX, kb * 64, 0, &full[s]);
      }
    }
    return;
  }

  // ---------------- consumers ----------------
  const int ct = tid - 128;        // 0 .. WG*128-1
  const int cw = wgid - 1;         // consumer warpgroup index
  const int t = ct & 127;          // thread within warpgroup
  const int lane = tid & 31;
  float acc[R][NACC];
  int it = 0;
  int nseg = 0;
  bool waited = false;
  int u = u0;
  while (u < u1) {
    const int tile = u / KB;
    const int seg_end = min(u1, (tile + 1) * KB);
    const int nkb = seg_end - u;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int i = 0; i < NACC; ++i) acc[r][i] = 0.f;
    for (; u < seg_end; ++u, ++it) {
      const int s = it % STAGES;
      const uint32_t ph = (it / STAGES) & 1;
      mbar_wait(&full[s], ph);
      uint8_t* st = smem + s * STAGE_BYTES;
      const uint64_t dx = make_desc_kmajor_sw128(st + P * W_BYTES);
#pragma unroll
      for (int r = 0; r < R; ++r) wgmma_fence_acc(acc[r]);
      wgmma_fence();
#pragma unroll
      for (int p = 0; p < P; ++p) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const uint64_t dw = make_desc_kmajor_sw128(st + p * W_BYTES + (cw * R + r) * 64 * 128);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) wgmma_m64nNk16_bf16<MPAD>(dw + 2 * kk, dx + 2 * kk, acc[r], 1);
        }
      }
      wgmma_commit_group();
      wgmma_wait_group<0>();
#pragma unroll
      for (int r = 0; r < R; ++r) wgmma_fence_acc(acc[r]);
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    // ---- this segment's partial sums of `tile` go to the fp32 workspace (fire-and-forget reds); the
    // completion protocol (one fence, one counter round trip) runs once per CTA after its last segment.
    const int M = prm.M, N = prm.N;
    if (OUT_F32 && prm.direct) {
      if (!waited) {   // the zeroing predecessor grid has completed and its stores are visible
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        waited = true;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int nb = tile * BN + (cw * R + r) * 64;
#pragma unroll
        for (int i = 0; i < NACC; ++i) {
          const int n = nb + acc_row(t, i);
          const int m = acc_col(t, i);
          if (m < M && n < N) red_add((float*)prm.out + (size_t)m * N + n, acc[r][i]);
        }
      }
      continue;
    }
    if (nkb == KB) {  // this CTA owns the whole K range of the tile: store the output directly
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int nb = tile * BN + (cw * R + r) * 64;
#pragma unroll
        for (int i = 0; i < NACC; ++i) {
          const int n = nb + acc_row(t, i);
          const int m = acc_col(t, i);
          if (m < M && n < N) {
            if (OUT_F32) ((float*)prm.out)[(size_t)m * N + n] = acc[r][i];
            else ((__nv_bfloat16*)prm.out)[(size_t)m * N + n] = __float2bfloat16_rn(acc[r][i]);
          }
        }
      }
      continue;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int nb = tile * BN + (cw * R + r) * 64;
#pragma unroll
      for (int i = 0; i < NACC; ++i) {
        const int n = nb + acc_row(t, i);
        const int m = acc_col(t, i);
        if (m < M && n < N) red_add(prm.ws + (size_t)m * N + n, acc[r][i]);
      }
    }
    if (ct == 0) { s_tile[nseg] = tile; s_n[nseg] = nkb; }
    ++nseg;
  }
  if (OUT_F32 && prm.direct) return;
  bar_consumers(WG * 128);   // every consumer's reds precede the release below (cumulativity through bar.sync)
  if (ct < nseg) {
    const int tl = s_tile[ct], nk = s_n[ct];
    int old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(prm.cnt + tl), "r"(nk) : "memory");
    s_last[ct] = (old + nk == KB);
  }
  bar_consumers(WG * 128);
  for (int sg = 0; sg < nseg; ++sg) {
    if (!s_last[sg]) continue;
    const int tile = s_tile[sg];
    const int M = prm.M, N = prm.N;
    const int n0 = tile * BN;
    const int nvalid = min(BN, N - n0);
    const int npairs = nvalid / 2;  // N, BN even
    // batched: up to 8 independent L2 loads in flight per thread before any store (a dependent
    // load -> store chain per element cost ~0.6 us of L2 latency per iteration)
    const int total = M * npairs;
    for (int base = 0; base < total; base += 8 * WG * 128) {
      float2 v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int idx = base + j * WG * 128 + ct;
        if (idx < total) {
          const int m = idx / npairs;
          const int c = (idx - m * npairs) * 2;
          v[j] = __ldcg((const float2*)(prm.ws + (size_t)m * N + n0 + c));
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int idx = base + j * WG * 128 + ct;
        if (idx < total) {
          const int m = idx / npairs;
          const int c = (idx - m * npairs) * 2;
          __stcg((float2*)(prm.ws + (size_t)m * N + n0 + c), make_float2(0.f, 0.f));
          if (OUT_F32) {
            *(float2*)((float*)prm.out + (size_t)m * N + n0 + c) = v[j];
          } else {
            *(__nv_bfloat162*)((__nv_bfloat16*)prm.out + (size_t)m * N + n0 + c) =
                __floats2bfloat162_rn(v[j].x, v[j].y);
          }
        }
      }
    }
    if (ct == 0) prm.cnt[tile] = 0;
  }
}

__global__ void zero_f32(float4* p, int n4) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
    p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// ------------------------------------------------------------------------------------------ host side
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

// 2D bf16 tensor map over a row-major [rows, cols] matrix with row stride ld (elements), box {64, box_rows},
// 128B swizzle; out-of-bounds elements are zero-filled.
extern "C" int make_map(void* out_map, const void* ptr, long long rows, long long cols, long long ld,
                        int box_rows) {
  if (get_encode()) return -1;
  CUtensorMap* m = (CUtensorMap*)out_map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(ld * 2)};
  cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : (int)r + 1000;
}

template <int MPAD, int R, int P, bool OUT_F32, int WG>
static int launch_t(const void* mx, Params prm, int grid, cudaStream_t st) {
  constexpr int BN = 64 * WG * R;
  constexpr int STAGE_BYTES = (P * BN + MPAD) * 128;
  constexpr int BUDGET = 200 * 1024;
  constexpr int STAGES = (BUDGET / STAGE_BYTES) > SMAX ? SMAX : (BUDGET / STAGE_BYTES);
  static_assert(STAGES >= 2, "stages");
  const int smem = STAGES * STAGE_BYTES + 1024 + 2 * STAGES * 8 + 3 * SEGMAX * 4;
  auto k = proj_kernel<MPAD, R, P, OUT_F32, STAGES, WG>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  const int n_tiles = (prm.N + BN - 1) / BN;
  const int U = n_tiles * prm.KB;
  if (grid > U) grid = U;
  if ((U + grid - 1) / grid / prm.KB + 2 > SEGMAX) return -3;
  if (OUT_F32 && prm.direct) {
    const int n4 = prm.M * prm.N / 4;   // N % 4 == 0
    zero_f32<<<(n4 + 255) / 256 < 32 ? (n4 + 255) / 256 : 32, 256, 0, st>>>((float4*)prm.out, n4);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(128 * (WG + 1));
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    CUtensorMap m = *(const CUtensorMap*)mx;
    cudaLaunchKernelEx(&cfg, k, m, prm);
  } else {
    k<<<grid, 128 * (WG + 1), smem, st>>>(*(const CUtensorMap*)mx, prm);
  }
  return (int)cudaGetLastError();
}

// kind: 0 = bf16 weight, bf16 out; 1 = router (hi + lo planes), fp32 out
// kind: 0 = bf16 weight, bf16 out; 1 = router (hi + lo planes), fp32 out. Tile = 64 * wg * r W rows.
extern "C" int launch(int kind, int mpad, int r, int wg, const void* w0, const void* w1, const void* mx, void* out,
                      float* ws, int* cnt, int M, int N, int KB, int grid, void* stream) {
  Params prm{(const uint8_t*)w0, (const uint8_t*)w1, out, ws, cnt, M, N, KB, kind == 1 ? DIRECT_ROUTER : 0};
  cudaStream_t st = (cudaStream_t)stream;
#define L(MP, RR, PP, F, WW) \
  if (mpad == MP && r == RR && wg == WW && (kind == 1) == (PP == 2)) return launch_t<MP, RR, PP, F, WW>(mx, prm, grid, st);
#define LM(RR, PP, F, WW) L(8, RR, PP, F, WW) L(16, RR, PP, F, WW) L(32, RR, PP, F, WW) L(64, RR, PP, F, WW) L(128, RR, PP, F, WW) L(256, RR, PP, F, WW)
  // Only kind 1 (router hi + lo planes: R 1, P 2, fp32 out, WG 1) is built: this file
  // routes only the router here and its PLAN is empty. Anything else returns -2 (no match), as before.
  LM(1, 2, true, 1)
#undef LM
#undef L
  return -2;
}
}  // namespace serpentine

// ------------------------------------------------------------------------------------------------------------
// Glue: the two host entry points of the two kernel families, as C++ functions the pybind11
// module exposes. Pointers and the stream arrive as integers.
int okc_zeolite_launch(int64_t x, int64_t w, int64_t out, int64_t ws, int64_t counters, int M, int Kx, int Kw,
                       int Nw, int N, int bmx, int S, int out_f32, int mode, int lead_extra, int64_t stream) {
  return zeolite::proj_launch(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(w),
                              reinterpret_cast<void*>(out), reinterpret_cast<float*>(ws),
                              reinterpret_cast<unsigned*>(counters), M, Kx, Kw, Nw, N, bmx, S, out_f32, mode,
                              lead_extra, reinterpret_cast<void*>(stream));
}

// serpentine's _Map + make_map + launch in one call: the x tensor map is encoded into a 64-byte-aligned host
// buffer, then launch() copies it into the kernel's __grid_constant__
// parameter. Returns launch()'s code (0 = ok), or 10000000 + make_map()'s code if the encode failed.
int okc_serpentine_launch(int kind, int mpad, int r, int wg, int64_t w0, int64_t w1, int64_t x, int64_t rows,
                          int64_t cols, int64_t ld, int box_rows, int64_t out, int64_t ws, int64_t cnt, int M,
                          int N, int KB, int grid, int64_t stream) {
  alignas(64) CUtensorMap map;
  const int rc = serpentine::make_map(&map, reinterpret_cast<const void*>(x), rows, cols, ld, box_rows);
  if (rc != 0) return 10000000 + rc;
  return serpentine::launch(kind, mpad, r, wg, reinterpret_cast<const void*>(w0), reinterpret_cast<const void*>(w1),
                            &map, reinterpret_cast<void*>(out), reinterpret_cast<float*>(ws),
                            reinterpret_cast<int*>(cnt), M, N, KB, grid, reinterpret_cast<void*>(stream));
}
'''

_CPP_SRC = r'''
#include <pybind11/pybind11.h>
#include <cstdint>

int okc_zeolite_launch(int64_t x, int64_t w, int64_t out, int64_t ws, int64_t counters, int M, int Kx, int Kw,
                       int Nw, int N, int bmx, int S, int out_f32, int mode, int lead_extra, int64_t stream);
int okc_serpentine_launch(int kind, int mpad, int r, int wg, int64_t w0, int64_t w1, int64_t x, int64_t rows,
                          int64_t cols, int64_t ld, int box_rows, int64_t out, int64_t ws, int64_t cnt, int M,
                          int N, int KB, int grid, int64_t stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("zeolite_launch", &okc_zeolite_launch, "zeolite proj_launch");
  m.def("serpentine_launch", &okc_serpentine_launch, "serpentine make_map + launch");
}
'''

_EXT = None


def _build():
    """Compile both kernel families' CUDA once (prepare() calls this; untimed, counts toward the run's time limit)."""
    global _EXT
    if _EXT is None:
        t0 = time.perf_counter()
        _EXT = load_inline(
            name="proj_base_ext",
            cpp_sources=[_CPP_SRC],
            cuda_sources=[_CUDA_SRC],
            extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
            no_implicit_headers=True,
            verbose=False,
        )
        print(f"[proj base] load_inline build: {time.perf_counter() - t0:.1f} s", flush=True)
    return _EXT


_LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")   # LAYER index -> layer name
_UNPOOL_SLICE = 1024
_SLICED_MAX_TOKENS = 8

# ============================================================================================================
# zeolite: qkv_gate, pooler, unpooler
_Z_NUM_SMS = 132
_Z_STREAM_MAX_M = 48        # BF16 layers: this kernel up to here, cuBLAS above (crossover at m 32..128)
_Z_BN = 128
_Z_BK = 64


def _z_bmx(m):
    for b in (8, 16, 32, 64, 128, 256):
        if m <= b:
            return b
    return 256


# (bmx, splits): the fastest per timed cell (graph replay, cold L2; zeolite)
_Z_TUNED = {   # (n, kw, m) -> (bmx, splits, mode: 0 = red.v4 + last-CTA tail, 1 = cluster DSMEM reduce)
    (2304, 8192, 1): (8, 4, 1), (2304, 8192, 8): (8, 4, 1), (2304, 8192, 16): (16, 4, 1), (2304, 8192, 32): (32, 4, 1),
    (2304, 8192, 128): (128, 5, 0), (2304, 8192, 256): (128, 3, 0),
    (8192, 1024, 1): (8, 1, 0), (8192, 1024, 8): (8, 1, 0), (8192, 1024, 16): (16, 1, 0), (8192, 1024, 32): (32, 1, 0),
    (8192, 1024, 128): (128, 1, 0), (8192, 1024, 256): (128, 1, 0),
    (4096, 8192, 1): (8, 2, 1), (4096, 8192, 8): (8, 2, 1), (4096, 8192, 16): (16, 2, 1), (4096, 8192, 32): (32, 2, 1),
    (4096, 8192, 128): (128, 4, 0), (4096, 8192, 256): (256, 4, 0),
    (1024, 4096, 1): (8, 6, 1), (1024, 4096, 8): (8, 6, 1),
    (8192, 4096, 16): (16, 1, 0), (8192, 4096, 32): (32, 1, 0), (8192, 4096, 128): (128, 1, 0), (8192, 4096, 256): (128, 1, 0),
    (256, 16384, 1): (8, 64, 0), (256, 16384, 8): (8, 48, 0), (256, 16384, 16): (16, 48, 0), (256, 16384, 32): (32, 48, 0),
    (256, 16384, 128): (64, 16, 0), (256, 16384, 256): (64, 16, 0),
}


def _z_config(m, n, kw):
    """(bmx, splits) for an [m, n] output over kw (the router's hi|lo doubles it)."""
    t = _Z_TUNED.get((n, kw, m))
    if t is not None:
        return tuple(t) + (0,) * (4 - len(t))
    bmx = _z_bmx(m) if m <= 64 else 128
    tiles = ((n + _Z_BN - 1) // _Z_BN) * ((m + bmx - 1) // bmx)
    kb = kw // _Z_BK
    s = max(1, min(kb // 4, _Z_NUM_SMS // tiles))
    per = -(-kb // s)
    return bmx, -(-kb // per), 0, 0


def _z_pack(w):
    """[N, K] -> [K/BK][N/BN][BN][BK]: every TMA box is one contiguous 16 KB block, and the CTAs of one split
    (consecutive row tiles at the same k step) read adjacent blocks, so the DRAM read front stays contiguous."""
    n, k = w.shape
    return w.view(n // _Z_BN, _Z_BN, k // _Z_BK, _Z_BK).permute(2, 0, 1, 3).contiguous()


def _zeolite_run(x, layer, st):
    """zeolite's run() for LAYER 0, 2, 3 (kernel_fn routes only these here)."""
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    m, kx = x.shape
    w0 = st[_LAYERS[layer]]
    nw, kw = w0.shape
    n = _UNPOOL_SLICE if layer == 3 and m <= _SLICED_MAX_TOKENS else nw
    if m > _Z_STREAM_MAX_M:
        # compute-bound regime (M >= ~64): cuBLAS's wgmma tiles beat this weight-streaming kernel here
        return F.linear(x, w0[:n])
    w = st["z_packed"][layer]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    f32 = 0
    bmx, s, mode, lead = _z_config(m, n, kw)
    if mode & 2:   # never: no tuned cell sets bit 2 and the heuristic returns mode 0 (the swizzled packs are not built)
        raise RuntimeError("zeolite cp.async mode is not part of the port")
    if s > 1:
        tiles = ((n + _Z_BN - 1) // _Z_BN) * ((m + bmx - 1) // bmx)
        assert tiles * bmx * _Z_BN <= st["z_ws"].numel() and tiles <= st["z_cnt"].numel()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    r = _EXT.zeolite_launch(x.data_ptr(), w.data_ptr(), out.data_ptr(), st["z_ws"].data_ptr(),
                            st["z_cnt"].data_ptr(), m, kx, kw, nw, n, bmx, s, f32, mode, lead, stream)
    if r != 0:
        raise RuntimeError(f"proj_launch failed: {r}")
    return out


# ============================================================================================================
# serpentine: the router
_S_MPADS = (8, 16, 32, 64, 128, 256)
_S_ROUTER_GEMM_MIN_M = 160
_S_GRID = {}   # (LAYER, mpad) -> CTAs (default: one per SM)
_S_PLAN = {}   # (LAYER, mpad) -> (R, WG) override
_S_NSM = 132   # set from the device in prepare()
_S_MAP_FAIL = 10000000   # the glue's offset for a make_map (cuTensorMapEncodeTiled) failure


def _s_pack(w, bn):
    """[N, K] bf16 -> bytes laid out unit by unit: [n_tiles][K/64][bn rows][64 bf16], each 128-byte row
    16-byte-chunk swizzled (chunk c of row r stored at c ^ (r % 8)) -- the exact smem image a 128B-swizzle
    TMA box would produce, so one 1D bulk copy per unit lands it ready for wgmma. Rows past N are zero."""
    N, K = w.shape
    nt = (N + bn - 1) // bn
    kb = (K + 63) // 64
    src = torch.zeros((nt * bn, kb * 64), dtype=torch.bfloat16, device=w.device)
    src[:N, :K] = w
    v = src.view(nt, bn, kb, 8, 8).permute(0, 2, 1, 3, 4)          # tile, kb, row, chunk, elem
    r = torch.arange(bn, device=w.device).view(bn, 1)
    p = torch.arange(8, device=w.device).view(1, 8)
    idx = (p ^ (r % 8)).view(1, 1, bn, 8, 1).expand(nt, kb, bn, 8, 8)
    return torch.gather(v, 3, idx).contiguous()


def _s_packed(st, i, bn):
    """st["w"][i] packed at bn (i 4 = router hi, 5 = router lo): built in prepare(), looked up per call."""
    k = (i, bn)
    t = st["s_packed"].get(k)
    if t is None:
        t = st["s_packed"][k] = _s_pack(st["s_hi"] if i == 4 else st["s_lo"], bn)
    return t


def _s_plan(L, mpad):
    """(kind, R, WG) for a layer and padded token count: tile = 64 * WG * R rows of W."""
    kind = 1 if L == 4 else 0
    p = _S_PLAN.get((L, mpad))
    if p is not None:
        return (kind,) + tuple(p)
    return kind, 1, 1


def _s_grid(n_tiles, KB):
    """Tile-aligned stream-K split: every CTA gets 1/s of one tile's K range (s | KB), n_tiles * s <= SMs."""
    if n_tiles >= _S_NSM:
        return _S_NSM
    s = max(1, _S_NSM // n_tiles)
    while KB % s:
        s -= 1
    return n_tiles * s


def _serpentine_run(x, st):
    """serpentine's run() for LAYER 4 (kernel_fn routes only the router here)."""
    L = 4
    x = x.contiguous()
    M, K = x.shape
    N = st["s_hi"].shape[0]   # st["w"][4] (the hi plane): 256 rows
    if M > _S_ROUTER_GEMM_MIN_M:
        # one cuBLAS GEMM over the stacked [hi; lo] planes (fp32 out) + one add (17-18 us at M 128-256
        # vs 24-37 us for this kernel, whose x re-streaming per unit grows with M)
        r = torch.mm(x, st["s_router_stacked"].t(), out_dtype=torch.float32)
        return torch.add(r[:, :256], r[:, 256:])
    out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    KB = (K + 63) // 64
    for m0 in range(0, M, 256):
        mc = min(256, M - m0)
        mpad = next(p for p in _S_MPADS if p >= mc)
        kind, R, WG = _s_plan(L, mpad)
        bn = 64 * WG * R
        w0 = _s_packed(st, L, bn)
        w1 = _s_packed(st, 5, bn) if kind == 1 else w0
        optr = out.data_ptr() + m0 * N * out.element_size()
        rc = _EXT.serpentine_launch(kind, mpad, R, WG, w0.data_ptr(), w1.data_ptr(), x.data_ptr() + m0 * K * 2,
                                    mc, K, K, mpad, optr, st["s_ws"].data_ptr(), st["s_cnt"].data_ptr(), mc, N, KB,
                                    _S_GRID.get((L, mpad)) or _s_grid((N + bn - 1) // bn, KB), stream)
        if rc >= _S_MAP_FAIL - 1000:
            raise RuntimeError(f"cuTensorMapEncodeTiled failed ({rc - _S_MAP_FAIL})")
        if rc != 0:
            raise RuntimeError(f"proj launch failed: {rc}")
    return out


# ============================================================================================================
# ============================================================================================================
# block m8 (1 <= m <= 8, every layer): one kernel per call, written once (no memset, no atomics on the output)
#  * wr_kernel: swap-AB mma.sync m16n8k16 weight stream (our decode-layer sk register ring) where each CTA owns
#    16*RT whole W rows (CL = 1) or 1/CL of their K inside a CL-CTA cluster (DSMEM reduction into rank 0);
#    NW streaming warps reduce through smem; the BF16 sums are stored directly.
#    Z = 1: the weights stream as a lossless 12-bit code (z12: low byte + (sign, 3-bit exponent-pair offset) nibble,
#    window base per matrix); elements outside the window are exceptions handled by one extra warp of the CTA that
#    owns them, which adds w*x - dec*x (both exact BF16 x BF16 products) into the CTA's FP32 sums, so every
#    product uses the exact BF16 weight. prepare() decodes the packed planes back in torch and asserts that every
#    in-window element decodes to its own bits and that every exception record carries the element's own bits.
#    PR = 2 (template option, no instance built): CTA = 18 rows (one 16-row tile + a 2-row partial tile on its own
#    plane); the partial tile's fragments of 4 consecutive steps come with one full-width warp load (lane 8 i + l =
#    step i, fragment lane l) and are fetched by shuffles.
#    LAY = 2: the packed blocks are stored grid step-major (step j of every warp of every CTA contiguous).
#    EF = 1 (template option, no instance built): the streaming warps wait on a named barrier until the exception warp has issued its record loads, so
#    those are issued ahead of the CTA's weight burst (o is short enough for the exception chain to be
#    its critical path otherwise).
#  * f32r_kernel: the router's FP32 rows, exact FP32 FMA on the CUDA cores (no hi/lo split), x staged in smem by
#    cp.async.bulk in chunks (NCH >= 1) or loaded by each thread into registers ahead of the W burst (NCH = 0),
#    CTA = RPC whole rows (CL = 1) or 1/CL of their K (DSMEM reduction); FP32 out.
_M8_CU_HEAD = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace m8w {
__device__ __forceinline__ uint4 ldw4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldw2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
// predicated u16 x gather (no branch, so the gathers of one record are issued back to back): v = pr ? *ptr : 0
__device__ __forceinline__ unsigned short ldx16p(const unsigned short* ptr, bool pr) {
  unsigned short v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.global.cg.u16 %0, [%1];\n}"
               : "+h"(v) : "l"(ptr), "r"((int)pr));
  return v;
}
__device__ __forceinline__ uint4 ldx4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <int XV>
__device__ __forceinline__ uint4 xload(const uint4* p) {
  if constexpr (XV == 2) return __ldg(p);
  else if constexpr (XV == 1) return ldx4(p);
  else return __ldcg(p);
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// 8 elements: lo0 / lo1 = low bytes of elements 0-3 / 4-7, n byte i = nib(e_i) | nib(e_{i+4}) << 4 -> A fragment
__device__ __forceinline__ void dec8(uint32_t lo0, uint32_t lo1, uint32_t n, uint32_t base4, uint32_t (&a)[4]) {
  const uint32_t h0 = ((n & 0x07070707u) + base4) | ((n << 4) & 0x80808080u);
  const uint32_t h1 = (((n >> 4) & 0x07070707u) + base4) | (n & 0x80808080u);
  a[0] = prmt(lo0, h0, 0x5140u);
  a[1] = prmt(lo0, h0, 0x7362u);
  a[2] = prmt(lo1, h1, 0x5140u);
  a[3] = prmt(lo1, h1, 0x7362u);
}
template <int Z> struct Slot { uint4 a; uint2 b; };
// PR mode: the CTA's 16 + PR rows = one full 16-row tile (Z 2 plane) + PR = 2 rows as a partial tile: per 32-k block
// lanes 0-7 (g = lane >> 2 = row) hold 8 low bytes + 4 nibble bytes (96 B per block, its own plane)
struct PSlot { uint2 a; uint32_t b; };
__device__ __forceinline__ uint32_t ldw1(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
// one group = the partial tile's data of 4 consecutive steps of one warp (384 B): lane 8 i + l holds fragment lane l
// of step i (8 low bytes at 8 lane, 4 nibble bytes at 256 + 4 lane); lanes l < 8 of a step are rows l >> 2
__device__ __forceinline__ void pload4(PSlot& s, const uint2* __restrict__ wp, size_t grp, int lane) {
  s.a = ldw2(wp + grp * 48 + lane);
  s.b = ldw1(reinterpret_cast<const uint32_t*>(wp) + grp * 96 + 64 + lane);
}
template <> struct Slot<0> { uint4 a, b; };
// one (row tile, 32-k block) of the packed weights for this block: Z 0 = BF16 [tile][kb][j][lane] uint4 (1 KB per
// block); Z 1 = 12-bit low bytes [tile][kb][lane] uint4 (512 B) + nibbles [tile][kb][lane] uint2 (256 B), two planes;
// Z 2 = the same 768 B per block interleaved in one plane ([tile][kb]{512 B low bytes, 256 B nibbles})
template <int Z>
__device__ __forceinline__ void wload(Slot<Z>& s, const uint4* __restrict__ wa, const uint2* __restrict__ wn,
                                      size_t blk, int lane) {
  if constexpr (Z == 1) {
    s.a = ldw4(wa + blk * 32 + lane);
    s.b = ldw2(wn + blk * 32 + lane);
  } else if constexpr (Z == 2) {
    s.a = ldw4(wa + blk * 48 + lane);
    s.b = ldw2(reinterpret_cast<const uint2*>(wa) + blk * 96 + 64 + lane);
  } else {
    s.a = ldw4(wa + blk * 64 + lane);
    s.b = ldw4(wa + blk * 64 + 32 + lane);
  }
}
template <int Z>
__device__ __forceinline__ void frags(const Slot<Z>& s, uint32_t base4, uint32_t (&A0)[4], uint32_t (&A1)[4]) {
  if constexpr (Z != 0) {
    dec8(s.a.x, s.a.y, s.b.x, base4, A0);
    dec8(s.a.z, s.a.w, s.b.y, base4, A1);
  } else {
    A0[0] = s.a.x; A0[1] = s.a.y; A0[2] = s.a.z; A0[3] = s.a.w;
    A1[0] = s.b.x; A1[1] = s.b.y; A1[2] = s.b.z; A1[3] = s.b.w;
  }
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t cl_map(const void* p, int rank) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
__device__ __forceinline__ void cl_st(uint32_t addr, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(c));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(bytes));
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int ph) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}"
               ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* s, const void* g, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g), "r"(bytes), "r"((uint32_t)__cvta_generic_to_shared(b)) : "memory");
}
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
// sum of the NW warps' partials (+ the exception warp's) for output (tok, row) of the CTA
template <int RT, int NW, int Z, int HL = 0>
__device__ __forceinline__ float esum(const float* red, const float* exs, int tok, int row) {
  const int r = HL ? 0 : row >> 4, rr = row & 15;
  const int ln = ((rr & 7) << 2) | (tok >> 1), q = ((rr >> 3) << 1) | (tok & 1);
  const int e = (r * 4 + q) * 32 + ln;
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    s += red[w * RT * 128 + e];
    if constexpr (HL != 0) s += red[w * RT * 128 + 128 + e];   // the lo tile of the same 16 rows
  }
  if constexpr (Z != 0) s += exs[row * 8 + tok];
  return s;
}

// out[M, ldo] (BF16) rows n0 .. n0 + 16 RT of x[M, K] @ W^T. grid = N / (16 RT) * CL CTAs (clusters of CL along x),
// block (NW + Z) * 32. Warp w < NW streams k blocks [(rank * NW + w) * KBW, + KBW) through a D-deep register ring.
// HL 1 (router): RT = 2 tiles = the BF16 hi and lo planes of the same 16 output rows; their sums are added and
// stored as FP32 (FP32 accumulation of the allowed hi + lo pair).
// XV 2: x fragments through L1 (ld.global.nc; co-resident CTAs share x lines at m > 1). These kernels are never
// launched with PDL (one kernel per call), so the non-coherent path cannot see a stale predecessor output.
template <int RT, int NW, int KBW, int D, int MINB, int CL, int Z, int HL, int XV, int PR, int LAY, int EF>
__global__ void __launch_bounds__((NW + (Z ? 1 : 0)) * 32, MINB)
wr_kernel(const uint4* __restrict__ Wa, const uint2* __restrict__ Wn, const __nv_bfloat16* __restrict__ x,
          void* __restrict__ outv, int M, int ldx, int ldo, int KB, uint32_t base4,
          int emax, const int2* __restrict__ ex_rec) {
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int EPW = RT * 128;
  constexpr int NT = (NW + (Z ? 1 : 0)) * 32;
  constexpr int ROWS = HL ? 16 : (PR ? 16 + PR : RT * 16);
  constexpr int RTL = PR ? 1 : RT;   // full tiles streamed from Wa
  static_assert(HL == 0 || (RT == 2 && Z == 0), "HL needs RT 2 BF16 tiles");
  static_assert(PR == 0 || (PR == 2 && RT == 2 && Z == 2 && CL == 1 && HL == 0), "PR needs RT 2, Z 2, CL 1");
  static_assert(LAY == 0 || (LAY == 2 && CL == 1), "LAY 2 (grid step-major blocks) needs CL 1");
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outv);
  float* outf = reinterpret_cast<float*>(outv);
  __shared__ float red[NW * EPW];
  __shared__ float exs[Z ? ROWS * 8 : 1];
  __shared__ float part[CL > 1 ? (CL - 1) * ROWS * 8 : 1];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = (int)blockIdx.x / CL, rank = (int)blockIdx.x % CL;
  if constexpr (CL > 1) cl_arrive_relaxed();
  static_assert(EF == 0 || Z != 0, "EF needs the exception warp");
  if (warp < NW) {
    if constexpr (EF != 0) asm volatile("bar.sync 1, %0;" ::"n"(NT) : "memory");   // records first (see EF)
    const int g = lane >> 2, t = lane & 3;
    const int blk0 = (rank * NW + warp) * KBW;   // warp w streams k blocks [blk0, blk0 + KBW)
    constexpr int BS = 1;
    const bool xok = g < M;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)(xok ? g : 0) * ldx + (size_t)blk0 * 32 + t * 8);
    const size_t wb0 = (size_t)tile * RTL * KB + blk0;
    // block index of (tile r, step j): LAY 0 tile-major [tile][kb]; LAY 2 grid step-major [j][cta][warp][r]
    const size_t gstep = (size_t)gridDim.x * NW * RTL, gb0 = ((size_t)tile * NW + warp) * RTL;
#define M8_BI(r, j) (LAY == 2 ? (size_t)(j) * gstep + gb0 + (r) : wb0 + (size_t)(r) * KB + (size_t)(j) * BS)
    Slot<Z> wr[DD][RTL];
    constexpr int PD = PR ? DD / 4 : 1;   // partial-tile groups in flight (4 steps each)
    static_assert(PR == 0 || (DD % 4 == 0 && KBW % 4 == 0), "PR needs D and KBW multiples of 4");
    PSlot wg[PD];
#define M8_GI(q) (LAY == 2 ? ((size_t)(q) * gridDim.x + tile) * NW + warp : ((size_t)tile * NW + warp) * (KBW / 4) + (q))
    uint4 xq[DD];
#pragma unroll
    for (int j = 0; j < DD; ++j) xq[j] = xok ? xload<XV>(xr + j * BS * 4) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int j = 0; j < DD; ++j)
#pragma unroll
      for (int r = 0; r < RTL; ++r) wload<Z>(wr[j][r], Wa, Wn, M8_BI(r, j), lane);
    if constexpr (PR != 0) {
#pragma unroll
      for (int q = 0; q < PD; ++q) pload4(wg[q], Wn, M8_GI(q), lane);
    }
    float acc[RT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
#pragma unroll
    for (int j = 0; j < KBW; ++j) {
      const int s = j % DD;
#pragma unroll
      for (int r = 0; r < RTL; ++r) {
        uint32_t A0[4], A1[4];
        frags<Z>(wr[s][r], base4, A0, A1);
        mma16816(acc[r], A0[0], A0[1], A0[2], A0[3], xq[s].x, xq[s].y);
        mma16816(acc[r], A1[0], A1[1], A1[2], A1[3], xq[s].z, xq[s].w);
      }
      if constexpr (PR != 0) {   // partial tile: rows 0-1 real (lanes 0-7); rows 2-15 are never stored
        const int src = ((j & 3) << 3) | (lane & 7);
        const PSlot& gq = wg[(j >> 2) % PD];
        const uint32_t p0 = __shfl_sync(0xffffffffu, gq.a.x, src), p1 = __shfl_sync(0xffffffffu, gq.a.y, src);
        const uint32_t p2 = __shfl_sync(0xffffffffu, gq.b, src);
        uint32_t a[4];
        dec8(p0, p1, p2, base4, a);
        mma16816(acc[1], a[0], a[0], a[1], a[1], xq[s].x, xq[s].y);
        mma16816(acc[1], a[2], a[2], a[3], a[3], xq[s].z, xq[s].w);
        if ((j & 3) == 3 && ((j >> 2) + PD) * 4 < KBW) pload4(wg[(j >> 2) % PD], Wn, M8_GI((j >> 2) + PD), lane);
      }
      if (j + DD < KBW) {
#pragma unroll
        for (int r = 0; r < RTL; ++r) wload<Z>(wr[s][r], Wa, Wn, M8_BI(r, j + DD), lane);
        xq[s] = xok ? xload<XV>(xr + (j + DD) * BS * 4) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    float* rp = red + warp * EPW + lane;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int q = 0; q < 4; ++q) rp[(r * 4 + q) * 32] = acc[r][q];
  } else if constexpr (Z != 0) {
    // exception warp: this CTA's records {k | row << 16, w_bits << 16 | dec_bits}, sorted by (row, k), at a fixed
    // stride emax (a multiple of 32; padding k = 0xffff), 32 per round, two rounds' loads in flight at once. Each
    // record's w*x - dec*x (exact products, FP32) is summed per row by a segmented warp scan; the last lane of
    // each row's run adds the sum into exs (plain read-add-write: one writer per row per round, rounds in order).
    // (No shared-memory atomic is needed: each row has one writer per round.)
    for (int i = lane; i < ROWS * 8; i += 32) exs[i] = 0.f;
    __syncwarp();
    const int2* rp = ex_rec + (size_t)blockIdx.x * emax;
    const unsigned short* xs16 = reinterpret_cast<const unsigned short*>(x);
    int2 pre0 = make_int2(0xffff, 0), pre1 = make_int2(0xffff, 0);   // the first round's records, issued first
    if (emax > 0) pre0 = rp[lane];
    if (emax > 32) pre1 = rp[32 + lane];
    if constexpr (EF != 0) asm volatile("bar.arrive 1, %0;" ::"n"(NT) : "memory");
    for (int i0 = 0; i0 < emax; i0 += 64) {
      int2 rr[2];
      rr[0] = i0 == 0 ? pre0 : rp[i0 + lane];
      rr[1] = i0 == 0 ? pre1 : (i0 + 32 < emax ? rp[i0 + 32 + lane] : make_int2(0xffff, 0));
      unsigned short h[2][8];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = rr[u].x & 0xffff, kc = k != 0xffff ? k : 0;
#pragma unroll   // only the M real tokens are gathered (predicated, issued back to back)
        for (int tok = 0; tok < 8; ++tok) h[u][tok] = ldx16p(xs16 + (size_t)(tok < M ? tok : 0) * ldx + kc, tok < M);
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const bool valid = (rr[u].x & 0xffff) != 0xffff;
        const int key = valid ? (rr[u].x >> 16) : -1 - lane;     // padding never joins a run
        const float wv = __uint_as_float((uint32_t)rr[u].y & 0xffff0000u);
        const float dv = __uint_as_float((uint32_t)rr[u].y << 16);
        float v[8];
#pragma unroll
        for (int tok = 0; tok < 8; ++tok) {
          const float xv = __uint_as_float((uint32_t)h[u][tok] << 16);
          v[tok] = valid ? wv * xv - dv * xv : 0.f;
        }
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int ku = __shfl_up_sync(0xffffffffu, key, d);
#pragma unroll
          for (int tok = 0; tok < 8; ++tok) {
            const float vu = __shfl_up_sync(0xffffffffu, v[tok], d);
            if (lane >= d && ku == key) v[tok] += vu;
          }
        }
        const int kn = __shfl_down_sync(0xffffffffu, key, 1);
        if (valid && (lane == 31 || kn != key)) {
#pragma unroll
          for (int tok = 0; tok < 8; ++tok)
            if (tok < M) exs[key * 8 + tok] += v[tok];
        }
        __syncwarp();
      }
    }
  }
  __syncthreads();
  const int n0 = tile * ROWS;
  const int P = M * ROWS;
  if constexpr (CL == 1) {
    for (int idx = tid; idx < P; idx += NT) {
      const int tok = idx / ROWS, row = idx - tok * ROWS;
      const float v = esum<RT, NW, Z, HL>(red, exs, tok, row);
      if constexpr (HL != 0) outf[(size_t)tok * ldo + n0 + row] = v;
      else out[(size_t)tok * ldo + n0 + row] = __float2bfloat16_rn(v);
    }
  } else {
    cl_wait();   // phase 0: every CTA of the cluster has started, so its shared memory is valid
    if (rank != 0) {
      const uint32_t dst = cl_map(part, 0) + (uint32_t)((rank - 1) * ROWS * 8) * 4u;
      for (int idx = tid; idx < P; idx += NT) {
        const int tok = idx / ROWS, row = idx - tok * ROWS;
        cl_st(dst + (uint32_t)idx * 4u, esum<RT, NW, Z, HL>(red, exs, tok, row));
      }
      cl_arrive();
    } else {
      constexpr int PER = (ROWS * 8 + NT - 1) / NT;
      float sv[PER];
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const int idx = tid + i * NT;
        const int tok = idx / ROWS, row = idx - tok * ROWS;
        sv[i] = idx < P ? esum<RT, NW, Z, HL>(red, exs, tok, row) : 0.f;
      }
      cl_arrive();
      cl_wait();   // phase 1: the other ranks' partials are in part[]
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const int idx = tid + i * NT;
        if (idx < P) {
          const int tok = idx / ROWS, row = idx - tok * ROWS;
          float s = sv[i];
#pragma unroll
          for (int c = 0; c < CL - 1; ++c) s += part[c * ROWS * 8 + idx];
          if constexpr (HL != 0) outf[(size_t)tok * ldo + n0 + row] = s;
          else out[(size_t)tok * ldo + n0 + row] = __float2bfloat16_rn(s);
        }
      }
    }
  }
}


// router: out[M, 256] (FP32) = x[M, 8192] @ W^T with W FP32 [256, 8192], exact FP32 FMA. CTA = RPC rows x 8192 / CL k
// (clusters of CL along x); x[M, k range] staged in smem by cp.async.bulk in NCH chunks (one mbarrier each), or with
// NCH = 0 loaded by each thread straight into registers (its own 4 k of every step, issued before the W burst); M <= MT.
template <int RPC, int MT, int THREADS, int CL, int NCH, int MINB>
__global__ void __launch_bounds__(THREADS, MINB)
f32r_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int M) {
  constexpr int K = 8192, KC = K / CL, QPT = KC / 4 / THREADS, NCHB = NCH ? NCH : 1, QCH = QPT / NCHB, CHK = QCH * THREADS * 4;
  static_assert(QPT % NCHB == 0 && QPT >= 1, "chunking");
  extern __shared__ __align__(128) uint8_t smem[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);   // [MT][KC]
  __shared__ __align__(8) uint64_t bar[NCHB];
  __shared__ float red[THREADS / 32][RPC * MT];
  __shared__ float part[CL > 1 ? (CL - 1) * RPC * MT : 1];
  const int t = threadIdx.x;
  const int tile = (int)blockIdx.x / CL, rank = (int)blockIdx.x % CL;
  const int r0 = tile * RPC, k0 = rank * KC;
  if constexpr (CL > 1) cl_arrive_relaxed();
  float acc[RPC][MT];
#pragma unroll
  for (int r = 0; r < RPC; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.f;
  if constexpr (NCH == 0) {
    uint2 xr[MT][QPT];
#pragma unroll
    for (int q = 0; q < QPT; q++)
#pragma unroll
      for (int m = 0; m < MT; m++)
        xr[m][q] = m < M ? __ldg(reinterpret_cast<const uint2*>(x + (size_t)m * K + k0) + q * THREADS + t)
                         : make_uint2(0u, 0u);
    uint4 w[RPC][QPT];
#pragma unroll
    for (int q = 0; q < QPT; q++)
#pragma unroll
      for (int r = 0; r < RPC; r++) w[r][q] = ldw4(W + ((size_t)(r0 + r) * K + k0) / 4 + q * THREADS + t);
#pragma unroll
    for (int q = 0; q < QPT; q++) {
#pragma unroll
      for (int m = 0; m < MT; m++) {
        const uint2 xv = xr[m][q];
        const float x0 = bf_lo(xv.x), x1 = bf_hi(xv.x), x2 = bf_lo(xv.y), x3 = bf_hi(xv.y);
#pragma unroll
        for (int r = 0; r < RPC; r++) {
          float a = acc[r][m];
          a = fmaf(__uint_as_float(w[r][q].x), x0, a); a = fmaf(__uint_as_float(w[r][q].y), x1, a);
          a = fmaf(__uint_as_float(w[r][q].z), x2, a); a = fmaf(__uint_as_float(w[r][q].w), x3, a);
          acc[r][m] = a;
        }
      }
    }
  } else {
  if (t == 0) {
#pragma unroll
    for (int c = 0; c < NCH; ++c) mbar_init(&bar[c], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      mbar_expect(&bar[c], (uint32_t)(M * CHK * 2));
      for (int m = 0; m < M; ++m) bulk_g2s(xs + m * KC + c * CHK, x + (size_t)m * K + k0 + c * CHK, CHK * 2, &bar[c]);
    }
  }
  uint4 w[RPC][QPT];
#pragma unroll
  for (int q = 0; q < QPT; q++)
#pragma unroll
    for (int r = 0; r < RPC; r++) w[r][q] = ldw4(W + ((size_t)(r0 + r) * K + k0) / 4 + q * THREADS + t);
  __syncthreads();
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    mbar_wait(&bar[c], 0);
#pragma unroll
    for (int qq = 0; qq < QCH; qq++) {
      const int q = c * QCH + qq, kq = q * THREADS + t;
#pragma unroll
      for (int m = 0; m < MT; m++) {
        const uint2 xv = *reinterpret_cast<const uint2*>(xs + m * KC + kq * 4);
        const float x0 = bf_lo(xv.x), x1 = bf_hi(xv.x), x2 = bf_lo(xv.y), x3 = bf_hi(xv.y);
#pragma unroll
        for (int r = 0; r < RPC; r++) {
          float a = acc[r][m];
          a = fmaf(__uint_as_float(w[r][q].x), x0, a); a = fmaf(__uint_as_float(w[r][q].y), x1, a);
          a = fmaf(__uint_as_float(w[r][q].z), x2, a); a = fmaf(__uint_as_float(w[r][q].w), x3, a);
          acc[r][m] = a;
        }
      }
    }
  }
  }
#pragma unroll
  for (int r = 0; r < RPC; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = acc[r][m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      acc[r][m] = v;
    }
  const int warp = t >> 5, lane = t & 31;
  if (lane == 0)
#pragma unroll
    for (int r = 0; r < RPC; r++)
#pragma unroll
      for (int m = 0; m < MT; m++) red[warp][r * MT + m] = acc[r][m];
  __syncthreads();
  float s = 0.f;
  if (t < RPC * MT) {
#pragma unroll
    for (int i = 0; i < THREADS / 32; i++) s += red[i][t];
  }
  const int r = t / MT, m = t % MT;
  if constexpr (CL == 1) {
    if (t < RPC * MT && m < M) out[(size_t)m * 256 + r0 + r] = s;
  } else {
    cl_wait();
    if (rank != 0) {
      if (t < RPC * MT) cl_st(cl_map(part, 0) + (uint32_t)((rank - 1) * RPC * MT + t) * 4u, s);
      cl_arrive();
    } else {
      cl_arrive();
      cl_wait();
      if (t < RPC * MT && m < M) {
#pragma unroll
        for (int c = 0; c < CL - 1; ++c) s += part[c * RPC * MT + t];
        out[(size_t)m * 256 + r0 + r] = s;
      }
    }
  }
}
}  // namespace m8w
'''

_M8_CU_LAUNCH = r'''
static int m8_launch_cfg(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* at, int grid, int block, int smem, int cl) {
  cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  int na = 0;
  if (cl > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    na = 1;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  return 0;
}

int64_t m8_wr(int64_t id, int64_t wa, int64_t wn, int64_t x, int64_t out, int64_t M, int64_t ldx, int64_t ldo,
              int64_t N, int64_t K, int64_t base, int64_t exo, int64_t exr, int64_t pad) {
  const int KB = (int)(K / 32);
  const uint32_t b = (uint32_t)base, base4 = b | (b << 8) | (b << 16) | (b << 24);
  switch (id) {
#define X(ID, RT, NW, KBW, D, MINB, CL, Z, HL, XV, PR, LAY, EF) case ID: { \
      if ((PR ? N % (16 + PR) : N % (16 * RT)) || KB != NW * KBW * CL || M < 1 || M > 8) return -1; \
      auto k = m8w::wr_kernel<RT, NW, KBW, D, MINB, CL, Z, HL, XV, PR, LAY, EF>; \
      const int dsm = (int)pad; \
      static int padset = 0; \
      if (dsm > padset) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dsm); padset = dsm; } \
      cudaLaunchConfig_t cfg; cudaLaunchAttribute at[1]; \
      m8_launch_cfg(cfg, at, PR ? (int)(N / (16 + PR)) : (int)(N / (16 * RT)) * CL, (NW + (Z ? 1 : 0)) * 32, dsm, CL); \
      cudaError_t e = cudaLaunchKernelEx(&cfg, k, \
          reinterpret_cast<const uint4*>(wa), reinterpret_cast<const uint2*>(wn), \
          reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<void*>(out), (int)M, (int)ldx, \
          (int)ldo, KB, base4, (int)exo, reinterpret_cast<const int2*>(exr)); \
      return e == cudaSuccess ? 0 : 1000 + (int)e; }
    M8_WR_CASES(X)
#undef X
    default: return -2;
  }
}

int64_t m8_f32r(int64_t id, int64_t w, int64_t x, int64_t out, int64_t M, int64_t pad) {
  switch (id) {
#define R(ID, RPC, MT, THREADS, CL, NCH, MINB) case ID: { \
      if (M < 1 || M > MT) return -1; \
      auto k = m8w::f32r_kernel<RPC, MT, THREADS, CL, NCH, MINB>; \
      const int smem = (int)(MT * (8192 / CL) * 2 > pad ? MT * (8192 / CL) * 2 : pad); \
      static int sset = 0; \
      if (smem > sset) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); sset = smem; } \
      cudaLaunchConfig_t cfg; cudaLaunchAttribute at[1]; \
      m8_launch_cfg(cfg, at, (256 / RPC) * CL, THREADS, smem, CL); \
      cudaError_t e = cudaLaunchKernelEx(&cfg, k, reinterpret_cast<const uint4*>(w), \
          reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<float*>(out), (int)M); \
      return e == cudaSuccess ? 0 : 1000 + (int)e; }
    M8_F32R_CASES(R)
#undef R
    default: return -2;
  }
}

'''

_M8_CPP = r'''
#include <cstdint>
int64_t m8_wr(int64_t id, int64_t wa, int64_t wn, int64_t x, int64_t out, int64_t M, int64_t ldx, int64_t ldo,
              int64_t N, int64_t K, int64_t base, int64_t exo, int64_t exr, int64_t pad);
int64_t m8_f32r(int64_t id, int64_t w, int64_t x, int64_t out, int64_t M, int64_t pad);
'''

# wr_kernel instances: id -> (RT, NW, KBW, D, MINB, CL, Z[, IL, XS, HL, XV, PR, PL, LAY]); f32r_kernel instances: id -> (RPC, MT, THREADS, CL, NCH, MINB)
_M8_WR_IDS = {
    2: (1, 8, 32, 8, 2, 1, 0),
    9: (2, 8, 32, 4, 1, 1, 0),
    114: (2, 8, 4, 4, 2, 8, 0, 0, 0, 1, 2),
    210: (1, 8, 32, 8, 2, 1, 2, 0, 0, 0, 2, 0, 0, 2),
    212: (2, 8, 32, 6, 1, 1, 2, 0, 0, 0, 2, 0, 0, 2),
}
_M8_F32R_IDS = {
    1: (1, 1, 256, 1, 0, 2),
    9: (1, 2, 256, 1, 0, 2),
}
_M8_EXT = None
_M8_Z12_MAX_EXC = 1 << 16      # a matrix with more 12-bit exceptions than this streams BF16 (wr Z = 0) instead
_M8_Z12_MAX_EXC_CTA = 256      # ... or with more than this many in one CTA


def _m8_wr_args(v):
    """(RT, NW, KBW, D, MINB, CL, Z[, IL, XS, HL, XV, PR, PL, LAY, EF]) -> (RT, NW, KBW, D, MINB, CL, Z, HL, XV, PR,
    LAY, EF); the selection tables keep a wider tuple layout (IL and XS are not used by this block and must be 0)."""
    t = tuple(v) + (0,) * (15 - len(v))
    assert t[7] == 0 and t[8] == 0, "IL / XS are not part of this block"
    assert t[12] == (3 if t[11] else 0), "PL: the partial tile (PR) always uses the grouped plane (PL 3)"
    assert t[14] in (0, 1) and (t[14] == 0 or t[6] != 0), "EF needs a 12-bit instance"
    return t[:7] + t[9:12] + t[13:15]


def _m8_source(wr_ids, f32r_ids):
    xs = " ".join("X(%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d)" % ((i,) + _m8_wr_args(v))
                  for i, v in sorted(wr_ids.items()))
    rs = " ".join("R(%d, %d, %d, %d, %d, %d, %d)" % ((i,) + tuple(v)) for i, v in sorted(f32r_ids.items()))
    return (_M8_CU_HEAD + "#define M8_WR_CASES(X) " + xs + "\n#define M8_F32R_CASES(R) " + rs + "\n"
            + _M8_CU_LAUNCH)


def _m8_build(wr_ids=None, f32r_ids=None, name="proj_m8_ext", extra=(), verbose=False):
    """Compile the block's kernels once (prepare; untimed). Only the instances in the selection tables are built."""
    global _M8_EXT
    if _M8_EXT is None:
        import time as _time
        t0 = _time.perf_counter()
        _M8_EXT = load_inline(name=name, cpp_sources=[_M8_CPP],
                              cuda_sources=[_m8_source(wr_ids or _M8_WR_IDS, f32r_ids or _M8_F32R_IDS)],
                              functions=["m8_wr", "m8_f32r"],
                              extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
                              + list(extra), verbose=verbose)
        print(f"[proj m8] load_inline build: {_time.perf_counter() - t0:.1f} s", flush=True)
    return _M8_EXT


def _m8_pack_bf16(w):
    """W [N, K] bf16 -> [N/16][K/32][j 2][g 8][t 4][r2 2][h 2][e 2] (row = 16 tile + 8 h + g,
    k = 32 b + 8 t + 4 j + 2 r2 + e): the mma A fragments in lane order; a permutation of the same BF16 values."""
    N, K = w.shape
    v = w.contiguous().view(N // 16, 2, 8, K // 32, 4, 2, 2, 2)    # tile h g b t j r2 e
    p = v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
    back = p.permute(0, 6, 3, 1, 4, 2, 5, 7).reshape(N, K)         # inverse permutation: must give W back
    assert torch.equal(back.view(torch.int16), w.contiguous().view(torch.int16)), "m8 bf16 pack is not lossless"
    return p.view(-1)


def _m8_pack_hilo(w32):
    """Router FP32 W [256, K] -> the allowed BF16 hi + lo pair (hi = bf16(w), lo = bf16(w - hi)), interleaved per
    16-row tile (tile 2i = hi rows 16i.., tile 2i + 1 = lo rows 16i..) and packed like _m8_pack_bf16, for wr_kernel's
    HL mode (RT 2: the two tiles of one CTA are added, FP32 out)."""
    N, K = w32.shape
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    w2 = torch.stack([hi.view(N // 16, 16, K), lo.view(N // 16, 16, K)], dim=1).reshape(2 * N, K).contiguous()
    return _m8_pack_bf16(w2)


def _m8_pack_z12(w):
    """W [N, K] bf16 -> the lossless 12-bit code: L (low bytes, fragment order, 16 B per lane per 32-k block),
    Nb (nibbles (sign << 3) | (e[7:1] - base), 8 B per lane per block), base, and the exceptions (elements whose
    e[7:1] is outside [base, base + 7]) with their own bits and the bits the decoder produces for them.
    Asserts, by decoding the packed planes back in torch, that every in-window element decodes to exactly its own
    BF16 bits and that every exception record holds the element's own bits and the decoder's output."""
    N, K = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.argmax(hist.unfold(0, 8, 1).sum(1)).item())
    off = (hi7 - base).clamp(0, 7)
    exc = (hi7 - base) != off
    sgn = (bits >> 15) & 1
    nib = (sgn << 3) | off
    lo = bits & 0xFF
    perm = (0, 3, 2, 4, 5, 6, 1, 7)                                 # -> [tile][b][g][t][j][r2][h][e]
    L = lo.to(torch.uint8).view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(*perm).contiguous()
    nb = nib.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(*perm).contiguous().view(N // 16, K // 32, 32, 2, 8)
    Nb = (nb[..., 0:4] | (nb[..., 4:8] << 4)).to(torch.uint8).contiguous()
    # independent decode of the packed planes (what the kernel computes), back in [N, K] order
    inv = (0, 6, 2, 1, 3, 4, 5, 7)
    nb2 = Nb.to(torch.int32)
    nib_p = torch.cat([nb2 & 15, nb2 >> 4], dim=-1).view(N // 16, K // 32, 8, 4, 2, 2, 2, 2)
    nib_b = nib_p.permute(*inv).reshape(N, K)
    lo_b = L.to(torch.int32).permute(*inv).reshape(N, K)
    dec = ((nib_b >> 3) << 15) | ((base + (nib_b & 7)) << 8) | lo_b
    ok = dec == bits
    assert torch.equal(ok, ~exc), "m8 z12: an in-window element does not decode to its own bits"
    idx = torch.nonzero(exc, as_tuple=False)
    rows, ks = idx[:, 0].contiguous(), idx[:, 1].contiguous()
    wbits, dbits = bits[rows, ks], dec[rows, ks]
    assert torch.equal(wbits, w.contiguous().view(torch.int16).to(torch.int32)[rows, ks] & 0xFFFF)
    LN = torch.cat([L.view(N // 16, K // 32, 512), Nb.view(N // 16, K // 32, 256)], dim=2).contiguous()
    return dict(L=L.view(-1), Nb=Nb.view(-1), LN=LN.view(-1), base=base, rows=rows, ks=ks, wbits=wbits, dbits=dbits,
                n_exc=int(rows.numel()), N=N, K=K)


def _m8_exlist(z, RT, CL):
    """Exception records of a 12-bit pack for one CTA geometry (16 RT rows x K / CL per CTA, CTA = tile * CL +
    rank), padded per CTA to a fixed stride emax (the largest count rounded up to 32; padding k = 0xffff):
    -> (emax, records int32 [CTAs * emax, 2] = {k | row_local << 16, w_bits << 16 | dec_bits}, largest count)."""
    N, K = z["N"], z["K"]
    RR = z.get("R", 16 * RT)          # rows per CTA (16 RT, or 16 + PR for a z12r pack)
    ncta = N // RR * CL
    rows, ks = z["rows"].long(), z["ks"].long()
    dev = z["LN"].device
    if rows.numel() == 0:
        return 0, torch.zeros((1, 2), dtype=torch.int32, device=dev), 0
    cta = (rows // RR) * CL + ks // (K // CL)
    order = torch.argsort(cta * (1 << 20) + (rows % RR) * K + ks)
    cnt = torch.bincount(cta, minlength=ncta)
    cmax = int(cnt.max().item())
    emax = (cmax + 31) // 32 * 32
    start = torch.zeros(ncta, dtype=torch.int64, device=dev)
    start[1:] = torch.cumsum(cnt, 0)[:-1]
    cs = cta[order]
    slot = cs * emax + (torch.arange(order.numel(), device=dev) - start[cs])
    rx = ks | ((rows % RR) << 16)
    ry = (z["wbits"].long() << 16) | z["dbits"].long()
    ry = torch.where(ry >= (1 << 31), ry - (1 << 32), ry)
    rec = torch.zeros((ncta * emax, 2), dtype=torch.int64, device=dev)
    rec[:, 0] = 0xffff
    rec[slot, 0] = rx[order]
    rec[slot, 1] = ry[order]
    return emax, rec.to(torch.int32).contiguous(), cmax


# Selection: layer -> ((m_max, kind, id, bf16 fallback id, smem pad), ...), the first entry with m <= m_max wins.
# "wr": BF16-out weight stream (instance id in _M8_WR_IDS; its Z flag picks the 12-bit or the BF16 pack); the fallback
# id (a BF16 instance) runs when the 12-bit pack is refused (exception caps). "f32r": router FP32 rows.
# pad: dynamic shared memory requested per CTA only to cap CTAs per SM (0 = none). qkv_gate at m 4..8, o and the
# unpooler slice are not listed: blocks m16 / m32 / small32 serve them ahead of this block without a refusal mode.
_M8_SEL = {
    'qkv_gate': ((3, 'wr', 210, 2, 0),),
    'pooler': ((8, 'wr', 212, 9, 0),),
    'router': ((1, 'f32r', 1, None, 0), (2, 'f32r', 9, None, 0), (8, 'hl', 114, None, 0)),
}


def _m8_launch(m8, spec, x, m):
    # a spec names its tensors by index into the m8["keep"] of the state it is given (-1 = none), never by address:
    # a launch on a copy of the state reads the copy's own tensors
    kp = m8["keep"]
    if spec[0] == "wr":
        _, i, wa, wn, base, eo, er, N, K, pad = spec
        wa, wn, er = (kp[j].data_ptr() if j >= 0 else 0 for j in (wa, wn, er))
        out = torch.empty((m, N), dtype=torch.bfloat16, device=x.device)
        rc = m8["ext"].m8_wr(i, wa, wn, x.data_ptr(), out.data_ptr(), m, x.stride(0), N, N, K, base, eo, er, pad)
    elif spec[0] == "hl":
        _, i, wa, K, pad = spec
        wa = kp[wa].data_ptr()
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        rc = m8["ext"].m8_wr(i, wa, 0, x.data_ptr(), out.data_ptr(), m, x.stride(0), 256, 512, K, 0, 0, 0, pad)
    else:
        _, i, w, pad = spec
        w = kp[w].data_ptr()
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        rc = m8["ext"].m8_f32r(i, w, x.data_ptr(), out.data_ptr(), m, pad)
    if rc != 0:
        raise RuntimeError(f"block m8: kernel launch failed ({rc})")
    return out


def _m8_lay(t, B, N, wid):
    """A tile-major block array [CTA][RTL][NW][KBW][B bytes] (kb = warp KBW + j) of instance wid, reordered for its
    LAY: 0 = as is; 2 = grid step-major [j][CTA][warp][RTL] (the kernel's M8_BI). A permutation of whole blocks."""
    a = _m8_wr_args(_M8_WR_IDS[wid])
    RT, NW, KBW, CL, PR, LAY = a[0], a[1], a[2], a[5], a[9], a[10]
    if LAY != 2:
        return t
    RTL = 1 if PR else RT
    G = N // (16 + PR) if PR else N // (16 * RT)
    tb = t.contiguous().view(torch.uint8)
    assert CL == 1 and tb.numel() == G * RTL * NW * KBW * B, (tb.numel(), G, RTL, NW, KBW, B)
    return tb.view(G, RTL, NW, KBW, B).permute(3, 0, 2, 1, 4).contiguous().view(-1).view(t.dtype)


def _m8_prepare(st):
    """The m8 block's part of prepare (untimed): build the kernels, pack the weights (BF16 fragment order, or the lossless
    12-bit code with its assertion), build the per-CTA exception lists, resolve (layer, m) -> launch for m = 1..8,
    and run every reachable launch once, checked against an FP64 reference (a failing one is dropped, so the base
    path runs there). Everything lives in st["m8"]; no other key of st is touched."""
    import time as _time
    t0 = _time.perf_counter()
    ext = _m8_build()
    src = {"qkv_gate": st["qkv_gate"], "o": st["o"], "pooler": st["pooler"],
           "unpooler": st["unpooler"][:1024].contiguous()}
    m8 = {"ext": ext, "keep": [], "sel": {}, "notes": []}

    def own(t):   # index of tensor t in m8["keep"] (appended once): what the launch specs hold
        for j, u in enumerate(m8["keep"]):
            if u is t:
                return j
        m8["keep"].append(t)
        return len(m8["keep"]) - 1
    pb, pz, ex = {}, {}, {}
    resolved = {}
    for layer, specs in _M8_SEL.items():
        for si, (mmax, kind, wid, fid, pad) in enumerate(specs):
            if kind == "f32r":
                resolved[(layer, si)] = ("f32r", wid, own(st["router"].contiguous()), pad)
                continue
            if kind == "hl":   # router as the allowed BF16 hi + lo pair on tensor cores, FP32 accumulation and out
                if "hl" not in pb:
                    pb["hl"] = _m8_pack_hilo(st["router"].float().contiguous())
                resolved[(layer, si)] = ("hl", wid, own(pb["hl"]), st["router"].shape[1], pad)
                continue
            w = src[layer]
            N, K = w.shape
            RT, NW, KBW, D, MINB, CL, Z = _M8_WR_IDS[wid][:7]
            PR = _m8_wr_args(_M8_WR_IDS[wid])[9]
            assert PR == 0, "block m8: no partial-tile instance is built"
            use = wid
            if Z:
                zkey = (layer, PR)
                if zkey not in pz:
                    pz[zkey] = _m8_pack_z12(w)
                z = pz[zkey]
                ok = z["n_exc"] <= _M8_Z12_MAX_EXC
                if ok:
                    if (layer, RT, CL, PR) not in ex:
                        ex[(layer, RT, CL, PR)] = _m8_exlist(z, RT, CL)
                    emax, er, cmax = ex[(layer, RT, CL, PR)]
                    ok = cmax <= _M8_Z12_MAX_EXC_CTA
                if ok:
                    if Z == 2:
                        pa, pn = _m8_lay(z["LN"], 768, N, wid), None
                    else:
                        pa, pn = _m8_lay(z["L"], 512, N, wid), _m8_lay(z["Nb"], 256, N, wid)
                    resolved[(layer, si)] = ("wr", wid, own(pa), own(pn) if pn is not None else -1,
                                             z["base"], emax, own(er), N, K, pad)
                    continue
                m8["notes"].append(f"{layer}: 12-bit refused ({z['n_exc']} exceptions), BF16 instance {fid}")
                use = fid
            if layer not in pb:
                pb[layer] = _m8_pack_bf16(w)
            pa = _m8_lay(pb[layer], 1024, N, use)
            resolved[(layer, si)] = ("wr", use, own(pa), -1, 0, 0, -1, N, K, pad)
    for layer, specs in _M8_SEL.items():
        for m in range(1, 9):
            for si, sp in enumerate(specs):
                if m <= sp[0]:
                    m8["sel"][(layer, m)] = resolved[(layer, si)]
                    break
    # warm-up + check every reachable (layer, m); probe rows (one nonzero x) must reproduce W's column bit for bit
    g = torch.Generator(device=st["qkv_gate"].device).manual_seed(8)
    for (layer, m), spec in list(m8["sel"].items()):
        w = src.get(layer, st["router"])
        N, K = w.shape
        x = torch.randn((m, K), generator=g, device=w.device).to(torch.bfloat16)
        cols = torch.randint(0, K, (m,), generator=g, device=w.device)
        zs = [z for (zl, _), z in pz.items() if zl == layer]
        if spec[0] == "wr" and spec[4] and zs and zs[0]["n_exc"]:
            ks = zs[0]["ks"]
            cols[0] = ks[int(torch.randint(0, ks.numel(), (1,), generator=g, device=w.device).item())]
        x[0].zero_()
        x[0, cols[0]] = 1.0
        out = _m8_launch(m8, spec, x, m)
        refv = (x.double() @ w.double().t())
        err = float((out.double() - refv).norm() / refv.norm().clamp(min=1e-30))
        # probe row: W's column itself (bit for bit for FP32; within 2^-30 absolute for BF16 out, where an
        # exception's w*x - dec*x may round in FP32 only when |w| is below ~2^-35)
        wc = w[:, cols[0]].to(out.dtype)
        if spec[0] == "hl":    # hi + lo: ~16 mantissa bits per weight (the reference allows it at any m)
            exact = bool(((out[0].double() - wc.double()).norm() / wc.double().norm()).item() <= 2e-5)
        elif layer == "router":
            exact = torch.equal(out[0], wc)
        else:
            exact = bool((out[0].double() - wc.double()).abs().max().item() <= 2.0 ** -30)
        tol = 2e-5 if spec[0] == "hl" else 1e-6 if layer == "router" else 4e-3
        if err > tol or not exact:
            m8["notes"].append(f"{layer} m {m}: check failed (rel err {err:.2e}, probe exact {exact}): base path")
            del m8["sel"][(layer, m)]
    torch.cuda.synchronize()
    st["m8"] = m8
    for n in m8["notes"]:
        print(f"[proj m8] {n}", flush=True)
    print(f"[proj m8] prepare {_time.perf_counter() - t0:.1f} s, {len(m8['sel'])} (layer, m) cells", flush=True)


def _m8_run(data, state):
    """The block's kernel for this (layer, m), or None (the base path runs)."""
    m8 = state.get("m8") if isinstance(state, dict) else None
    if not m8:
        return None
    x = data["x"]
    m = x.shape[0]
    spec = m8["sel"].get((data["config"]["layer"], m))
    if spec is None or x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    if data["config"]["n"] != (spec[7] if spec[0] == "wr" else 256):
        return None
    if spec[0] != "wr" and x.stride(0) != 8192:
        return None
    return _m8_launch(m8, spec, x, m)



# ============================================================================================================
# block m32 (8 < m <= 32): whole-row register-ring weight streams with a BF16 epilogue, a lossless 12-bit
# weight code (z12), and a one-kernel split-K router. Kernels adapted from our decode-layer sk / zx kernels
# (our own decode-layer kernels).
#  * every CTA owns whole W rows: its warps (WR row groups x WK K groups) split K and sum their FP32 partials in
#    shared memory; the BF16 output is written once (no atomics on it, no zeroed buffer);
#  * W streams through a per-lane register ring in mma.sync A-fragment order (repacked once in prepare: a permutation
#    of the same BF16 values; LAY picks where each (16-row tile, 32-k block) sits in memory: per-tile rows (0), per-CTA
#    steps (1) or grid-wide steps (2)), x through a per-lane register ring (read-only input); the ring loops are fully
#    unrolled with no runtime branch inside (a runtime branch there serializes the ring);
#  * z12: each BF16 weight is stored as its low byte + a 4-bit (sign, exponent offset) code against a per-matrix window
#    of 8 exponents; the elements outside it (~1.4e-4 of these weights) are listed with their exact FP32 delta
#    (w - decode(code)); the CTA owning the row adds delta * x in FP32 before the BF16 rounding (records read at entry,
#    x values loaded mid-loop). prepare asserts decode + delta == w for EVERY element (and re-decodes the packed planes)
#    and keeps the BF16 kernel for a matrix with more than _m32_Z12_MAX_EXC exceptions. Every product uses the exact
#    BF16 weight; FP32 accumulation. skx variants handle a CTA's exceptions in one extra warp instead (lane = token,
#    records read in batches, x gathered, delta * x summed into a lane-private smem row; the epilogue adds it while it
#    sums the streaming warps' partials; no atomics);
#  * router: the FP32 weight as the allowed BF16 hi + lo pair, both accumulated in FP32 in one MMA chain, split-K
#    over CS CTAs per 16-row tile, ONE kernel per call (no PDL anywhere in this block): the tile's split-0 CTA zeroes
#    the tile of the fresh FP32 output (a helper warp; fence, then bumps ready[tile] once per call); the helper warp of
#    every other split takes a ticket on ctr[tile] (call c draws [c(CS-1), (c+1)(CS-1)): target = ticket / (CS-1) + 1)
#    and polls ready[tile] with ld.acquire.gpu until it reaches the target; the consumers sync with the helper (named
#    barrier) only before their red.adds. The zeroing CTA has the lowest index of its tile and never waits (no
#    deadlock; prepare also checks with the occupancy API that every CTA of the grid is resident at once, else that
#    cell takes the base path); the counters are monotonic (never reset), one block per (kind, tile rows, split
#    count), and hold no data of any call. One stream at a time (graph replay order);
#  * sky: skx / skl streams with a shorter epilogue: each warp stores its partials as float4s, ONE barrier, each
#    thread sums one float4 slot over the K-group warps, adds its exception sums, pairs adjacent rows with one
#    shuffle and stores two bf162 straight to global (no FP32 staging tile); Z = false: BF16 W, no exception warp.
_m32_CU = r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace m32_ns {
__device__ __forceinline__ uint4 ldg_nc4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg_nc2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// z12: 8 elements: lo0 / lo1 = low bytes of elements 0-3 / 4-7, n byte i = nib(e_i) | nib(e_{i+4}) << 4 -> A fragment
__device__ __forceinline__ void dec8(uint32_t lo0, uint32_t lo1, uint32_t n, uint32_t base4, uint32_t (&a)[4]) {
  const uint32_t h0 = ((n & 0x07070707u) + base4) | ((n << 4) & 0x80808080u);
  const uint32_t h1 = (((n >> 4) & 0x07070707u) + base4) | (n & 0x80808080u);
  a[0] = prmt(lo0, h0, 0x5140u);
  a[1] = prmt(lo0, h0, 0x7362u);
  a[2] = prmt(lo1, h1, 0x5140u);
  a[3] = prmt(lo1, h1, 0x7362u);
}

template <int RT, int MT, int WR, int WK, int KBW, int D, int DX, int MINB, int EXP, int LAY, bool Z12>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
skl_kernel(const uint4* __restrict__ Wa, const uint2* __restrict__ Wn, const __nv_bfloat16* __restrict__ x,
           __nv_bfloat16* __restrict__ out, int M, int ldx, int ldo, uint32_t base4,
           const int* __restrict__ ex_cnt, const uint2* __restrict__ ex_pad, int cap) {
  constexpr int NW = WR * WK;
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16 * WR;
  constexpr int LDC = ROWS + 1;
  constexpr int BSA = Z12 ? 32 : 64;    // uint4 per block (A plane)
  extern __shared__ float red[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  const int wrg = warp % WR, wk = warp / WR;
  const int KB = WK * KBW;
  const int blk0 = wk * KBW;
  // block index of (row tile r of this warp, step j) = bb + r * sr + j * sj
  long long bb, sr, sj;
  if (LAY == 0) {
    bb = (long long)((rg * WR + wrg) * RT) * KB + blk0; sr = KB; sj = 1;
  } else if (LAY == 1) {
    bb = (long long)rg * (WR * RT * KB) + wk * WR + wrg; sr = WK * WR; sj = (long long)RT * WK * WR;
  } else {
    bb = (long long)rg * (RT * WK * WR) + wk * WR + wrg; sr = WK * WR; sj = (long long)gridDim.x * RT * WK * WR;
  }
  const uint4* wa = Wa + bb * BSA + lane;
  const uint2* wn = Wn + bb * 32 + lane;
  const uint4* xr[MT];
  bool xok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tok = m * 8 + g;
    xok[m] = tok < M;
    xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tok : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  }
  int ncnt = 0;
  uint2 pr[EXP > 0 ? EXP : 1];
  int ptok[EXP > 0 ? EXP : 1];
  float pxv[EXP > 0 ? EXP : 1];
  if (Z12) {
    ncnt = ex_cnt[rg];
#pragma unroll
    for (int i = 0; i < EXP; ++i) {
      const int pp = tid + i * NW * 32;
      const int c = pp / M;
      ptok[i] = pp - c * M;
      pr[i] = ex_pad[(size_t)rg * cap + (c < cap ? c : 0)];
      pxv[i] = 0.f;
    }
  }
  uint4 wr[DD][RT][2];
  uint2 wq[DD][RT];
  uint4 xq[DXX][MT];
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const long long o = r * sr + j * sj;
      if (Z12) {
        wr[j][r][0] = ldg_nc4(wa + o * BSA);
        wq[j][r] = ldg_nc2(wn + o * 32);
      } else {
        wr[j][r][0] = ldg_nc4(wa + o * BSA);
        wr[j][r][1] = ldg_nc4(wa + o * BSA + 32);
      }
    }
#pragma unroll
  for (int j = 0; j < DXX; ++j)
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD, sx = j % DXX;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint32_t A0[4], A1[4];
      if (Z12) {
        dec8(wr[s][r][0].x, wr[s][r][0].y, wq[s][r].x, base4, A0);
        dec8(wr[s][r][0].z, wr[s][r][0].w, wq[s][r].y, base4, A1);
      } else {
        A0[0] = wr[s][r][0].x; A0[1] = wr[s][r][0].y; A0[2] = wr[s][r][0].z; A0[3] = wr[s][r][0].w;
        A1[0] = wr[s][r][1].x; A1[1] = wr[s][r][1].y; A1[2] = wr[s][r][1].z; A1[3] = wr[s][r][1].w;
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        mma16816(acc[r][m], A0[0], A0[1], A0[2], A0[3], xq[sx][m].x, xq[sx][m].y);
        mma16816(acc[r][m], A1[0], A1[1], A1[2], A1[3], xq[sx][m].z, xq[sx][m].w);
      }
    }
    if (j + DXX < KBW) {
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[sx][m] = xok[m] ? __ldg(xr[m] + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (Z12 && j == KBW / 2) {
#pragma unroll
      for (int i = 0; i < EXP; ++i) pxv[i] = __bfloat162float(x[(size_t)ptok[i] * ldx + (pr[i].x & 0xffffu)]);
    }
    if (j + DD < KBW) {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const long long o = r * sr + (j + DD) * sj;
        if (Z12) {
          wr[s][r][0] = ldg_nc4(wa + o * BSA);
          wq[s][r] = ldg_nc2(wn + o * 32);
        } else {
          wr[s][r][0] = ldg_nc4(wa + o * BSA);
          wr[s][r][1] = ldg_nc4(wa + o * BSA + 32);
        }
      }
    }
  }
  float* rp = red + (size_t)warp * EPW + lane;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int q = 0; q < 4; ++q) rp[((r * MT + m) * 4 + q) * 32] = acc[r][m][q];
  __syncthreads();
  float* sC = red + (size_t)NW * EPW;
  for (int e2 = tid; e2 < WR * EPW; e2 += NW * 32) {
    const int g2 = e2 / EPW, e = e2 - g2 * EPW;
    float sacc = 0.f;
#pragma unroll
    for (int w = 0; w < WK; ++w) sacc += red[(w * WR + g2) * EPW + e];
    const int ln = e & 31, q = (e >> 5) & 3, rm = e >> 7;
    const int r = rm / MT, m = rm % MT;
    const int row = (g2 * RT + r) * 16 + (ln >> 2) + ((q >> 1) << 3);
    const int tok = m * 8 + 2 * (ln & 3) + (q & 1);
    sC[tok * LDC + row] = sacc;
  }
  __syncthreads();
  if (Z12) {
    const int npair = ncnt * M;
#pragma unroll
    for (int i = 0; i < EXP; ++i)
      if (tid + i * NW * 32 < npair) atomicAdd(&sC[ptok[i] * LDC + (int)(pr[i].x >> 16)], __uint_as_float(pr[i].y) * pxv[i]);
    for (int pp = tid + EXP * NW * 32; pp < npair; pp += NW * 32) {
      const int c = pp / M, tok = pp - c * M;
      const uint2 rec = ex_pad[(size_t)rg * cap + c];
      const float xv = __bfloat162float(x[(size_t)tok * ldx + (rec.x & 0xffffu)]);
      atomicAdd(&sC[tok * LDC + (int)(rec.x >> 16)], __uint_as_float(rec.y) * xv);
    }
    __syncthreads();
  }
  const int n0 = rg * ROWS;
  for (int i = tid; i < M * (ROWS / 2); i += NW * 32) {
    const int tok = i / (ROWS / 2), c = (i - tok * (ROWS / 2)) * 2;
    const __nv_bfloat162 v = __floats2bfloat162_rn(sC[tok * LDC + c], sC[tok * LDC + c + 1]);
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * ldo + n0 + c) = v;
  }
}
// skx2: skl (z12, layout LAY) with the exceptions handled by ONE extra warp (warp NW) instead of prefetched register
// pairs in every streaming warp: lane = token (MT 2: two lanes per token, each half of the records), records read
// from the padded per-CTA table in batches of EB, x gathered from global (EB loads in flight), delta * x accumulated
// into a lane-private smem row corr[lane][row] (no atomics, no conflicts); the epilogue adds corr while it sums the
// streaming warps' partials. Streaming warps carry no exception state.
template <int RT, int MT, int WR, int WK, int KBW, int D, int DX, int MINB, int LAY, int EB>
__global__ void __launch_bounds__((WR * WK + 1) * 32, MINB)
skx2_kernel(const uint4* __restrict__ Wa, const uint2* __restrict__ Wn, const __nv_bfloat16* __restrict__ x,
            __nv_bfloat16* __restrict__ out, int M, int ldx, int ldo, uint32_t base4,
            const int* __restrict__ ex_cnt, const uint2* __restrict__ ex_pad, int cap) {
  constexpr int NW = WR * WK;
  constexpr int NTA = (NW + 1) * 32;
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16 * WR;
  constexpr int LDC = ROWS + 1;
  constexpr int MTOK = MT * 8;
  constexpr int NH = 32 / MTOK;
  extern __shared__ float red[];
  float* sC = red + (size_t)NW * EPW;
  float* corr = sC + MTOK * LDC;        // [32 lanes][ROWS + 1]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  if (warp == NW) {   // exception warp
    float* cr = corr + lane * LDC;
#pragma unroll 4
    for (int r = 0; r < ROWS; ++r) cr[r] = 0.f;
    const int tok = lane % MTOK, half = lane / MTOK;
    const int ncnt = ex_cnt[rg];
    const bool act = tok < M;
    const uint2* ep = ex_pad + (size_t)rg * cap;
    for (int c0 = half; c0 < ncnt; c0 += NH * EB) {
      uint2 rec[EB];
      float xv[EB];
#pragma unroll
      for (int i = 0; i < EB; ++i) {
        const int c = c0 + i * NH;
        rec[i] = c < ncnt ? ep[c] : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int i = 0; i < EB; ++i)
        xv[i] = act ? __bfloat162float(x[(size_t)tok * ldx + (rec[i].x & 0xffffu)]) : 0.f;
#pragma unroll
      for (int i = 0; i < EB; ++i)
        if (c0 + i * NH < ncnt) cr[rec[i].x >> 16] += __uint_as_float(rec[i].y) * xv[i];
    }
  } else {
    const int wrg = warp % WR, wk = warp / WR;
    const int KB = WK * KBW;
    const int blk0 = wk * KBW;
    long long bb, sr, sj;
    if (LAY == 0) {
      bb = (long long)((rg * WR + wrg) * RT) * KB + blk0; sr = KB; sj = 1;
    } else if (LAY == 1) {
      bb = (long long)rg * (WR * RT * KB) + wk * WR + wrg; sr = WK * WR; sj = (long long)RT * WK * WR;
    } else {
      bb = (long long)rg * (RT * WK * WR) + wk * WR + wrg; sr = WK * WR; sj = (long long)gridDim.x * RT * WK * WR;
    }
    const uint4* wa = Wa + bb * 32 + lane;
    const uint2* wn = Wn + bb * 32 + lane;
    const uint4* xr[MT];
    bool xok[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int tk = m * 8 + g;
      xok[m] = tk < M;
      xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tk : 0) * ldx + (size_t)blk0 * 32 + t * 8);
    }
    uint4 wr[DD][RT];
    uint2 wq[DD][RT];
    uint4 xq[DXX][MT];
#pragma unroll
    for (int j = 0; j < DD; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const long long o = r * sr + j * sj;
        wr[j][r] = ldg_nc4(wa + o * 32);
        wq[j][r] = ldg_nc2(wn + o * 32);
      }
#pragma unroll
    for (int j = 0; j < DXX; ++j)
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
    float acc[RT][MT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
    for (int j = 0; j < KBW; ++j) {
      const int s = j % DD, sx = j % DXX;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint32_t A0[4], A1[4];
        dec8(wr[s][r].x, wr[s][r].y, wq[s][r].x, base4, A0);
        dec8(wr[s][r].z, wr[s][r].w, wq[s][r].y, base4, A1);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma16816(acc[r][m], A0[0], A0[1], A0[2], A0[3], xq[sx][m].x, xq[sx][m].y);
          mma16816(acc[r][m], A1[0], A1[1], A1[2], A1[3], xq[sx][m].z, xq[sx][m].w);
        }
      }
      if (j + DXX < KBW) {
#pragma unroll
        for (int m = 0; m < MT; ++m) xq[sx][m] = xok[m] ? __ldg(xr[m] + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (j + DD < KBW) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const long long o = r * sr + (j + DD) * sj;
          wr[s][r] = ldg_nc4(wa + o * 32);
          wq[s][r] = ldg_nc2(wn + o * 32);
        }
      }
    }
    float* rp = red + (size_t)warp * EPW + lane;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int q = 0; q < 4; ++q) rp[((r * MT + m) * 4 + q) * 32] = acc[r][m][q];
  }
  __syncthreads();
  for (int e2 = tid; e2 < WR * EPW; e2 += NTA) {
    const int g2 = e2 / EPW, e = e2 - g2 * EPW;
    float sacc = 0.f;
#pragma unroll
    for (int w = 0; w < WK; ++w) sacc += red[(w * WR + g2) * EPW + e];
    const int ln = e & 31, q = (e >> 5) & 3, rm = e >> 7;
    const int r = rm / MT, m = rm % MT;
    const int row = (g2 * RT + r) * 16 + (ln >> 2) + ((q >> 1) << 3);
    const int tok = m * 8 + 2 * (ln & 3) + (q & 1);
#pragma unroll
    for (int h = 0; h < NH; ++h) sacc += corr[(h * MTOK + tok) * LDC + row];
    sC[tok * LDC + row] = sacc;
  }
  __syncthreads();
  const int n0 = rg * ROWS;
  for (int i = tid; i < M * (ROWS / 2); i += NTA) {
    const int tok = i / (ROWS / 2), c = (i - tok * (ROWS / 2)) * 2;
    const __nv_bfloat162 v = __floats2bfloat162_rn(sC[tok * LDC + c], sC[tok * LDC + c + 1]);
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * ldo + n0 + c) = v;
  }
}
template <int NWK, int NT>
__device__ __forceinline__ void wsync(int wkr) {
  if (NWK == 1) __syncthreads();
  else asm volatile("bar.sync %0, %1;" :: "r"(1 + wkr), "r"(NT) : "memory");
}

template <int RT, int MT, int WR, int WK, int KBW, int D, int DX, int MINB, int LAY, int EB, int NWK, bool Z>
__global__ void __launch_bounds__(NWK * (WR * WK + (Z ? 1 : 0)) * 32, MINB)
sky_kernel(const uint4* __restrict__ Wa, const uint2* __restrict__ Wn, const __nv_bfloat16* __restrict__ x,
           __nv_bfloat16* __restrict__ out, int M, int ldx, int ldo, uint32_t base4,
           const int* __restrict__ ex_cnt, const uint2* __restrict__ ex_pad, int cap) {
  constexpr int NW = WR * WK;
  constexpr int NTW = (NW + (Z ? 1 : 0)) * 32;
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16 * WR;
  constexpr int LDC = ROWS + 1;
  constexpr int MTOK = MT * 8;
  constexpr int NH = 32 / MTOK;
  constexpr int WSM = NW * EPW + (Z ? 32 * LDC : 0);
  constexpr int BSA = Z ? 32 : 64;
  extern __shared__ float smem[];
  const int wkr = NWK == 1 ? 0 : (int)(threadIdx.x / NTW);
  const int ltid = (int)threadIdx.x - wkr * NTW;
  float* red = smem + wkr * WSM;
  float* corr = red + NW * EPW;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x * NWK + wkr;
  if (Z && warp == NW) {   // exception warp: lane = token (MT 2: two lanes per token, each half of the records)
    float* cr = corr + lane * LDC;
#pragma unroll 4
    for (int r = 0; r < ROWS; ++r) cr[r] = 0.f;
    const int tok = lane % MTOK, half = lane / MTOK;
    const int ncnt = ex_cnt[rg];
    const bool act = tok < M;
    const uint2* ep = ex_pad + (size_t)rg * cap;
    for (int c0 = half; c0 < ncnt; c0 += NH * EB) {
      uint2 rec[EB];
      float xv[EB];
#pragma unroll
      for (int i = 0; i < EB; ++i) {
        const int c = c0 + i * NH;
        rec[i] = c < ncnt ? ep[c] : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int i = 0; i < EB; ++i)
        xv[i] = act ? __bfloat162float(x[(size_t)tok * ldx + (rec[i].x & 0xffffu)]) : 0.f;
#pragma unroll
      for (int i = 0; i < EB; ++i)
        if (c0 + i * NH < ncnt) cr[rec[i].x >> 16] += __uint_as_float(rec[i].y) * xv[i];
    }
  } else {
    const int wrg = warp % WR, wk = warp / WR;
    const int KB = WK * KBW;
    const int blk0 = wk * KBW;
    long long bb, sr, sj;
    if (LAY == 0) {
      bb = (long long)((rg * WR + wrg) * RT) * KB + blk0; sr = KB; sj = 1;
    } else if (LAY == 1) {
      bb = (long long)rg * (WR * RT * KB) + wk * WR + wrg; sr = WK * WR; sj = (long long)RT * WK * WR;
    } else {
      bb = (long long)rg * (RT * WK * WR) + wk * WR + wrg; sr = WK * WR; sj = (long long)gridDim.x * NWK * RT * WK * WR;
    }
    const uint4* wa = Wa + bb * BSA + lane;
    const uint2* wn = Wn + bb * 32 + lane;
    const uint4* xr[MT];
    bool xok[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int tk = m * 8 + g;
      xok[m] = tk < M;
      xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tk : 0) * ldx + (size_t)blk0 * 32 + t * 8);
    }
    uint4 wr[DD][RT][Z ? 1 : 2];
    uint2 wq[DD][RT];
    uint4 xq[DXX][MT];
#pragma unroll
    for (int j = 0; j < DD; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const long long o = r * sr + j * sj;
        if (Z) {
          wr[j][r][0] = ldg_nc4(wa + o * BSA);
          wq[j][r] = ldg_nc2(wn + o * 32);
        } else {
          wr[j][r][0] = ldg_nc4(wa + o * BSA);
          wr[j][r][Z ? 0 : 1] = ldg_nc4(wa + o * BSA + 32);
        }
      }
#pragma unroll
    for (int j = 0; j < DXX; ++j)
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
    float acc[RT][MT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
    for (int j = 0; j < KBW; ++j) {
      const int s = j % DD, sx = j % DXX;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint32_t A0[4], A1[4];
        if (Z) {
          dec8(wr[s][r][0].x, wr[s][r][0].y, wq[s][r].x, base4, A0);
          dec8(wr[s][r][0].z, wr[s][r][0].w, wq[s][r].y, base4, A1);
        } else {
          A0[0] = wr[s][r][0].x; A0[1] = wr[s][r][0].y; A0[2] = wr[s][r][0].z; A0[3] = wr[s][r][0].w;
          A1[0] = wr[s][r][Z ? 0 : 1].x; A1[1] = wr[s][r][Z ? 0 : 1].y; A1[2] = wr[s][r][Z ? 0 : 1].z;
          A1[3] = wr[s][r][Z ? 0 : 1].w;
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma16816(acc[r][m], A0[0], A0[1], A0[2], A0[3], xq[sx][m].x, xq[sx][m].y);
          mma16816(acc[r][m], A1[0], A1[1], A1[2], A1[3], xq[sx][m].z, xq[sx][m].w);
        }
      }
      if (j + DXX < KBW) {
#pragma unroll
        for (int m = 0; m < MT; ++m) xq[sx][m] = xok[m] ? __ldg(xr[m] + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (j + DD < KBW) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const long long o = r * sr + (j + DD) * sj;
          if (Z) {
            wr[s][r][0] = ldg_nc4(wa + o * BSA);
            wq[s][r] = ldg_nc2(wn + o * 32);
          } else {
            wr[s][r][0] = ldg_nc4(wa + o * BSA);
            wr[s][r][Z ? 0 : 1] = ldg_nc4(wa + o * BSA + 32);
          }
        }
      }
    }
    float4* rp4 = reinterpret_cast<float4*>(red + (size_t)warp * EPW) + lane;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) rp4[(r * MT + m) * 32] = make_float4(acc[r][m][0], acc[r][m][1], acc[r][m][2], acc[r][m][3]);
  }
  wsync<NWK, NTW>(wkr);
  constexpr int SLOTS = WR * RT * MT * 32;
  const int n0 = rg * ROWS;
  for (int sl = ltid; sl < SLOTS; sl += NTW) {   // whole warps take a slot group: the shuffle below is warp-uniform
    const int g2 = sl / (RT * MT * 32), rem = sl - g2 * (RT * MT * 32), rm = rem >> 5, ln = rem & 31;
    float4 sacc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WK; ++w) {
      const float4 v = reinterpret_cast<const float4*>(red + (size_t)(w * WR + g2) * EPW)[rm * 32 + ln];
      sacc.x += v.x; sacc.y += v.y; sacc.z += v.z; sacc.w += v.w;
    }
    const int r = rm / MT, m = rm - (rm / MT) * MT;
    const int rowb = (g2 * RT + r) * 16;
    const int gg = ln >> 2, tok0 = m * 8 + 2 * (ln & 3);
    if (Z) {
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const float* c0p = corr + (h * MTOK + tok0) * LDC + rowb + gg;
        sacc.x += c0p[0]; sacc.y += c0p[LDC]; sacc.z += c0p[8]; sacc.w += c0p[LDC + 8];
      }
    }
    const bool ev = (gg & 1) == 0;
    const float sa = ev ? sacc.z : sacc.x, sb = ev ? sacc.w : sacc.y;
    const float ra = __shfl_xor_sync(0xffffffffu, sa, 4), rb = __shfl_xor_sync(0xffffffffu, sb, 4);
    const int row = n0 + rowb + (ev ? gg : gg + 7);
    const float v00 = ev ? sacc.x : ra, v01 = ev ? ra : sacc.z;
    const float v10 = ev ? sacc.y : rb, v11 = ev ? rb : sacc.w;
    if (tok0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok0 * ldo + row) = __floats2bfloat162_rn(v00, v01);
    if (tok0 + 1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok0 + 1) * ldo + row) = __floats2bfloat162_rn(v10, v11);
  }
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int RT, int MT, int NW, int KBW, int D, int MINB>
__global__ void __launch_bounds__((NW + 1) * 32, MINB)
skt_kernel(const uint4* __restrict__ Wh, const uint4* __restrict__ Wl, const __nv_bfloat16* __restrict__ x,
           float* __restrict__ out, int M, int ldx, int KB, unsigned* __restrict__ ctr) {
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16;
  constexpr int LDC = ROWS + 4;
  constexpr int NC = NW * 32;
  extern __shared__ float red[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int q = blockIdx.x, rg = blockIdx.y;
  const int CS = gridDim.x;
  const int n0 = rg * ROWS;
  if (warp == NW) {   // helper warp
    if (q == 0) {
      float4* oz = reinterpret_cast<float4*>(out);
      for (int i = lane; i < M * (ROWS / 4); i += 32) {
        const int tok = i / (ROWS / 4), c = i - tok * (ROWS / 4);
        oz[((size_t)tok * 256 + n0) / 4 + c] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        atomicAdd(ctr + 64 + rg, 1u);
      }
    } else if (lane == 0) {
      const unsigned ticket = atomicAdd(ctr + rg, 1u);
      const unsigned target = ticket / (unsigned)(CS - 1) + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + rg) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(32);
      }
    }
    __syncwarp();
    bar_arrive(1, NC + 32);
    return;
  }
  const int blk0 = (q * NW + warp) * KBW;
  const size_t wo = ((size_t)(rg * RT) * KB + blk0) * 64 + lane;
  const uint4* wh = Wh + wo;
  const uint4* wl = Wl + wo;
  const uint4* xr[MT];
  bool xok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tok = m * 8 + g;
    xok[m] = tok < M;
    xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tok : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  }
  uint4 wr[DD][RT][4];
  uint4 xq[DD][MT];
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      wr[j][r][0] = ldg_nc4(wh + ((size_t)r * KB + j) * 64);
      wr[j][r][1] = ldg_nc4(wh + ((size_t)r * KB + j) * 64 + 32);
      wr[j][r][2] = ldg_nc4(wl + ((size_t)r * KB + j) * 64);
      wr[j][r][3] = ldg_nc4(wl + ((size_t)r * KB + j) * 64 + 32);
    }
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 4; ++h)
          mma16816(acc[r][m], wr[s][r][h].x, wr[s][r][h].y, wr[s][r][h].z, wr[s][r][h].w,
                   (h & 1) ? xq[s][m].z : xq[s][m].x, (h & 1) ? xq[s][m].w : xq[s][m].y);
      }
    if (j + DD < KBW) {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        wr[s][r][0] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][1] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64 + 32);
        wr[s][r][2] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][3] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64 + 32);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[s][m] = xok[m] ? __ldg(xr[m] + (j + DD) * 4) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  float* rp = red + (size_t)warp * EPW + lane;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) rp[((r * MT + m) * 4 + c) * 32] = acc[r][m][c];
  bar_sync(2, NC);
  float* sC = red + (size_t)NW * EPW;
  for (int e = tid; e < EPW; e += NC) {
    float sacc = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) sacc += red[w * EPW + e];
    const int ln = e & 31, c = (e >> 5) & 3, rm = e >> 7;
    const int r = rm / MT, m = rm % MT;
    const int row = r * 16 + (ln >> 2) + ((c >> 1) << 3);
    const int tok = m * 8 + 2 * (ln & 3) + (c & 1);
    sC[tok * LDC + row] = sacc;
  }
  bar_sync(1, NC + 32);   // also orders the sC writes above before the reads below (all consumers take part)
  for (int i = tid; i < M * (ROWS / 4); i += NC) {
    const int tok = i / (ROWS / 4), c = (i - tok * (ROWS / 4)) * 4;
    const float4 v = *reinterpret_cast<const float4*>(sC + tok * LDC + c);
    float* p = out + (size_t)tok * 256 + n0 + c;
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
  }
}
}  // namespace m32_ns

#define M32_SKL(XL) XL(0, 2, 2, 1, 8, 32, 4, 4, 1, 0, 0, false) XL(1, 1, 2, 1, 8, 4, 2, 2, 4, 0, 0, false) XL(2, 1, 2, 1, 8, 32, 6, 6, 2, 0, 0, false) XL(3, 2, 2, 1, 8, 16, 4, 4, 2, 0, 0, false) XL(4, 2, 4, 1, 16, 16, 4, 2, 1, 0, 0, false) XL(5, 4, 4, 1, 8, 16, 4, 2, 1, 6, 2, true)
#define M32_RT(XT) XT(0, 1, 2, 8, 2, 2, 2) XT(1, 2, 4, 8, 1, 1, 2)
#define M32_SKX(XX) XX(0, 1, 2, 1, 8, 32, 8, 3, 2, 2, 8)
#define M32_SKY(XY) XY(0, 2, 2, 1, 16, 16, 4, 2, 1, 2, 8, 1, true) XY(1, 1, 2, 1, 8, 4, 4, 2, 4, 0, 4, 1, true) XY(2, 2, 2, 1, 8, 16, 4, 3, 2, 2, 8, 1, true) XY(3, 2, 4, 1, 16, 16, 4, 2, 1, 1, 8, 1, false) XY(4, 2, 4, 1, 16, 16, 3, 3, 1, 2, 8, 1, true) XY(5, 2, 4, 1, 4, 8, 4, 2, 2, 0, 4, 1, true)

// kind 0 = skl (whole-row stream; BF16: wn / ex_* unused), 2 = skx, 3 = sky
int64_t m32_gemm(int64_t kind, torch::Tensor wa, torch::Tensor wn, torch::Tensor x, torch::Tensor out, int64_t id,
                        int64_t M, int64_t N, int64_t K, int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad,
                        int64_t cap) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const uint32_t b = (uint32_t)base;
  const uint32_t base4 = b | (b << 8) | (b << 16) | (b << 24);
  const uint4* WA = reinterpret_cast<const uint4*>(wa.data_ptr());
  const uint2* WN = reinterpret_cast<const uint2*>(wn.data_ptr());
  const __nv_bfloat16* XP = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  __nv_bfloat16* OP = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int ldx = (int)x.stride(0), ldo = (int)out.stride(0);
  const int* EC = ex_cnt.data_ptr<int>();
  const uint2* EP = reinterpret_cast<const uint2*>(ex_pad.data_ptr());
  if (kind == 0) {
    switch (id) {
#define XL(ID, RT, MT, WR, WK, KBW, D, DX, MINB, EXP, LAY, Z12) case ID: { \
        if (N % (16 * RT * WR) || K != 32LL * WK * KBW || M > 8 * MT || M < 1 || cap < 1) return -1; \
        const int smem = (WR * WK * RT * MT * 128 + MT * 8 * (RT * 16 * WR + 1)) * 4; \
        auto k = m32_ns::skl_kernel<RT, MT, WR, WK, KBW, D, DX, MINB, EXP, LAY, Z12>; \
        static bool init = false; \
        if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                     init = true; } \
        k<<<(unsigned)(N / (16 * RT * WR)), WR * WK * 32, smem, s>>>(WA, WN, XP, OP, (int)M, ldx, ldo, base4, EC, EP, (int)cap); \
        return cudaGetLastError() == cudaSuccess ? 0 : -2; }
      M32_SKL(XL)
#undef XL
      default: return -4;
    }
  }
  if (kind == 2) {
    switch (id) {
#define XX(ID, RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB) case ID: { \
        if (N % (16 * RT * WR) || K != 32LL * WK * KBW || M > 8 * MT || M < 1 || cap < 1) return -1; \
        const int smem = (WR * WK * RT * MT * 128 + MT * 8 * (RT * 16 * WR + 1) + 32 * (RT * 16 * WR + 1)) * 4; \
        auto k = m32_ns::skx2_kernel<RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB>; \
        static bool init = false; \
        if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                     init = true; } \
        k<<<(unsigned)(N / (16 * RT * WR)), (WR * WK + 1) * 32, smem, s>>>(WA, WN, XP, OP, (int)M, ldx, ldo, base4, EC, EP, (int)cap); \
        return cudaGetLastError() == cudaSuccess ? 0 : -2; }
      M32_SKX(XX)
#undef XX
      default: return -4;
    }
  }
  if (kind == 3) {
    switch (id) {
#define XY(ID, RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, NWK, Z) case ID: { \
        constexpr int ROWS = 16 * RT * WR; \
        if (N % (ROWS * NWK) || K != 32LL * WK * KBW || M > 8 * MT || M < 1 || cap < 1) return -1; \
        const int smem = NWK * (WR * WK * RT * MT * 128 + (Z ? 32 * (ROWS + 1) : 0)) * 4; \
        auto k = m32_ns::sky_kernel<RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, NWK, Z>; \
        static bool init = false; \
        if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                     init = true; } \
        k<<<(unsigned)(N / (ROWS * NWK)), NWK * (WR * WK + (Z ? 1 : 0)) * 32, smem, s>>>(WA, WN, XP, OP, (int)M, ldx, ldo, base4, EC, EP, (int)cap); \
        return cudaGetLastError() == cudaSuccess ? 0 : -2; }
      M32_SKY(XY)
#undef XY
      default: return -4;
    }
  }
  return -5;
}

int64_t m32_router(torch::Tensor wh, torch::Tensor wl, torch::Tensor x, torch::Tensor out, torch::Tensor ctr,
                          int64_t id, int64_t M) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int K = 8192, KB = K / 32;
  switch (id) {
#define XT(ID, RT, MT, NW, KBW, D, MINB) case ID: { \
      if (KB % (NW * KBW) || M > 8 * MT || M < 1) return -1; \
      const int CS = KB / (NW * KBW); \
      if (CS < 2) return -1; \
      const int smem = (NW * RT * MT * 128 + MT * 8 * (RT * 16 + 4)) * 4; \
      auto k = m32_ns::skt_kernel<RT, MT, NW, KBW, D, MINB>; \
      static bool init = false; \
      if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                   init = true; } \
      k<<<dim3(CS, 256 / (16 * RT)), (NW + 1) * 32, smem, s>>>( \
          reinterpret_cast<const uint4*>(wh.data_ptr()), reinterpret_cast<const uint4*>(wl.data_ptr()), \
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M, (int)x.stride(0), KB, \
          reinterpret_cast<unsigned*>(ctr.data_ptr())); \
      return cudaGetLastError() == cudaSuccess ? 0 : -2; }
    M32_RT(XT)
#undef XT
    default: return -4;
  }
}

// 1 if every CTA of router instance id fits on the GPU at once (the in-kernel zeroing protocol relies on it), else 0
int64_t m32_router_resident(int64_t id) {
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
  const int KB = 8192 / 32;
  switch (id) {
#define XT(ID, RT, MT, NW, KBW, D, MINB) case ID: { \
      const int CS = KB / (NW * KBW); \
      const int smem = (NW * RT * MT * 128 + MT * 8 * (RT * 16 + 4)) * 4; \
      auto k = m32_ns::skt_kernel<RT, MT, NW, KBW, D, MINB>; \
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 0; \
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, (NW + 1) * 32, smem) != cudaSuccess) return 0; \
      return (long long)per_sm * sms >= (long long)CS * (256 / (16 * RT)) ? 1 : 0; }
    M32_RT(XT)
#undef XT
    default: return 0;
  }
}
"""

_m32_DECL = r"""
int64_t m32_gemm(int64_t kind, torch::Tensor wa, torch::Tensor wn, torch::Tensor x, torch::Tensor out, int64_t id,
                        int64_t M, int64_t N, int64_t K, int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad,
                        int64_t cap);
int64_t m32_router(torch::Tensor wh, torch::Tensor wl, torch::Tensor x, torch::Tensor out, torch::Tensor ctr,
                          int64_t id, int64_t M);
int64_t m32_router_resident(int64_t id);
"""

_m32_EXT = None
_m32_Z12_MAX_EXC = 1 << 16   # a matrix with more out-of-window elements keeps its fallback (BF16 / default) kernel
# (layer, MT) -> (primary, fallback without z12); MT 2 serves 8 < m <= 16, MT 4 serves 16 < m <= 32. Measured on
# H200 (graph replay, cold L2).
_m32_PLAN = {('qkv_gate', 2): (('sky', 0), ('skl', 0)), ('o', 2): (('sky', 1), ('skl', 1)), ('pooler', 2): (('skx', 0), ('skl', 2)), ('unpooler', 2): (('sky', 2), ('skl', 3)), ('router', 2): (('rt', 0), None), ('qkv_gate', 4): (('sky', 3), None), ('pooler', 4): (('sky', 4), ('skl', 4)), ('unpooler', 4): (('skl', 5), ('zeo', 32)), ('router', 4): (('rt', 1), None), ('o', 4): (('sky', 5), None)}
_m32_SKL = {0: (2, 2, 1, 8, 32, 4, 4, 1, 0, 0, False), 1: (1, 2, 1, 8, 4, 2, 2, 4, 0, 0, False), 2: (1, 2, 1, 8, 32, 6, 6, 2, 0, 0, False), 3: (2, 2, 1, 8, 16, 4, 4, 2, 0, 0, False), 4: (2, 4, 1, 16, 16, 4, 2, 1, 0, 0, False), 5: (4, 4, 1, 8, 16, 4, 2, 1, 6, 2, True)}   # id -> (RT, MT, WR, WK, KBW, D, DX, MINB, EXP, LAY, Z12)
_m32_RT = {0: (1, 2, 8, 2, 2, 2), 1: (2, 4, 8, 1, 1, 2)}     # id -> (RT, MT, NW, KBW, D, MINB)
_m32_SKX = {0: (1, 2, 1, 8, 32, 8, 3, 2, 2, 8)}   # id -> (RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB): z12 stream + one exception warp
_m32_SKY = {0: (2, 2, 1, 16, 16, 4, 2, 1, 2, 8, 1, True), 1: (1, 2, 1, 8, 4, 4, 2, 4, 0, 4, 1, True), 2: (2, 2, 1, 8, 16, 4, 3, 2, 2, 8, 1, True), 3: (2, 4, 1, 16, 16, 4, 2, 1, 1, 8, 1, False), 4: (2, 4, 1, 16, 16, 3, 3, 1, 2, 8, 1, True), 5: (2, 4, 1, 4, 8, 4, 2, 2, 0, 4, 1, True)}   # id -> (RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, NWK, Z): short-epilogue stream


def _m32_build():
    global _m32_EXT
    if _m32_EXT is None:
        t0 = time.perf_counter()
        _m32_EXT = load_inline(name="proj_m32", cpp_sources=[_m32_DECL], cuda_sources=[_m32_CU],
                               functions=["m32_gemm", "m32_router", "m32_router_resident"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                               verbose=False)
        print(f"[proj m32] load_inline build: {time.perf_counter() - t0:.1f} s", flush=True)
    return _m32_EXT


def _m32_pack_sk(w):
    """W [N, K] bf16 -> [N/16][K/32][j 2][g 8][t 4][r2 2][h 2][e 2] (row = 16 tile + 8 h + g,
    k = 32 b + 8 t + 4 j + 2 r2 + e): mma A fragments; a permutation of the same BF16 values."""
    N, K = w.shape
    v = w.contiguous().view(N // 16, 2, 8, K // 32, 4, 2, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(-1)


def _m32_relayout(flat, n_tiles, bs, RT, WR, WK, KBW, LAY):
    """Blocks [tile][kb][bs] (tile = (cta * WR + wrg) * RT + r, kb = wk * KBW + j) -> LAY 1 [cta][j][r][wk][wrg] or
    LAY 2 [j][cta][r][wk][wrg] (a permutation of whole blocks)."""
    if LAY == 0:
        return flat
    v = flat.view(n_tiles // (WR * RT), WR, RT, WK, KBW, bs)
    v = v.permute(0, 4, 2, 3, 1, 5) if LAY == 1 else v.permute(4, 0, 2, 3, 1, 5)
    return v.contiguous().view(-1)


def _packcap_refusal(n_out, base, dev):
    """What a 12-bit packer returns when it refuses a matrix before its per-element record check: n_out out-of-window
    elements need at least n_out exception records, more than the caller's cap, so the caller keeps its fallback path
    for this matrix exactly as after the full check (n_exc = n_out over the cap; no planes, no records)."""
    e = torch.zeros(0, dtype=torch.long, device=dev)
    return dict(L=None, N=None, Nb=None, base=base, rows=e, ks=e, d=e.float(), n_exc=n_out)


def _m32_pack_z12(w):
    """W [N, K] bf16 -> lossless 12-bit code: low-byte plane L, nibble plane Nn (both in the sk fragment order), the
    window base, and the exception records (rows, ks, FP32 values d; the kernels add d * x[t, k] to out[t, row], each
    record on its own). An out-of-window element w (decoded as dec: window-clamped exponent, same low byte) gets ONE
    record d = w - dec when that FP32 value is exactly the difference, else TWO records, -dec and w (both BF16 values,
    exact in FP32): (fl32(w - dec) is inexact for 0 < |w| < 2^-35). Checked exactly,
    never asserted: the packed planes must decode every in-window element to itself, and each exception's FP32
    records must sum to w - dec in rational arithmetic; on any failure (or a NaN / Inf weight) it returns None and
    _m32_prepare keeps the BF16 kernels for that matrix."""
    from fractions import Fraction
    N, K = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128).cpu()
    cov = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(torch.argmax(cov).item())
    off = (hi7 - base).clamp(0, 7)
    exc = (hi7 - base) != off
    n_out = int(exc.sum().item())   # over the cap: refused now (at least one record per element), not after the check
    if n_out > _m32_Z12_MAX_EXC:
        return _packcap_refusal(n_out, base, w.device)
    sgn = (bits >> 15) & 1
    nib = (sgn << 3) | off
    lo = (bits & 0xFF).to(torch.uint8)
    L = lo.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).contiguous().view(-1)
    nb = nib.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).contiguous()
    nb = nb.view(N // 16, K // 32, 32, 2, 8)
    Nn = (nb[..., 0:4] | (nb[..., 4:8] << 4)).to(torch.uint8).contiguous().view(-1)
    # decode the packed planes back to [N, K] (what the kernels compute for every element)
    lo_b = L.view(N // 16, K // 32, 8, 4, 2, 2, 2, 2).permute(0, 6, 2, 1, 3, 4, 5, 7).reshape(N, K).to(torch.int32)
    nb2 = Nn.view(N // 16, K // 32, 32, 2, 4).to(torch.int32)
    nb2 = torch.cat([nb2 & 0xF, nb2 >> 4], dim=-1)
    nb2 = nb2.view(N // 16, K // 32, 8, 4, 2, 2, 2, 2).permute(0, 6, 2, 1, 3, 4, 5, 7).reshape(N, K)
    hi_b = (((nb2 >> 3) & 1) << 7) | (base + (nb2 & 7))
    full = ((hi_b << 8) | lo_b).to(torch.int16).view(torch.bfloat16).float()
    wf = w.float()
    if not torch.equal(full[~exc], wf[~exc]):   # every in-window element decodes to itself
        return None
    idx = torch.nonzero(exc, as_tuple=False)
    rl, kl = idx[:, 0].tolist(), idx[:, 1].tolist()
    wl, dl = wf[idx[:, 0], idx[:, 1]].tolist(), full[idx[:, 0], idx[:, 1]].tolist()
    el = (wf[idx[:, 0], idx[:, 1]] - full[idx[:, 0], idx[:, 1]]).tolist()   # fl32(w - dec)
    R, KS, D = [], [], []
    try:
        need = [Fraction(wl[i]) - Fraction(dl[i]) for i in range(len(rl))]   # w - dec, exact
        for i in range(len(rl)):
            if Fraction(el[i]) == need[i]:
                R.append(rl[i]); KS.append(kl[i]); D.append(el[i])
            else:
                R += [rl[i], rl[i]]; KS += [kl[i], kl[i]]; D += [-dl[i], wl[i]]
        rows = torch.tensor(R, dtype=torch.long, device=w.device)
        ks = torch.tensor(KS, dtype=torch.long, device=w.device)
        d = torch.tensor(D, dtype=torch.float32, device=w.device)
        acc = {}   # re-check the FP32 records the kernels will read: decode + sum of records == w, exactly
        for r, k, v in zip(rows.tolist(), ks.tolist(), d.tolist()):
            acc[(r, k)] = acc.get((r, k), Fraction(0)) + Fraction(v)
        if len(acc) != len(rl) or any(acc.get((rl[i], kl[i])) != need[i] for i in range(len(rl))):
            return None
    except (ValueError, OverflowError):   # NaN / Inf weights: no exact record exists
        return None
    return dict(L=L, N=Nn, base=base, rows=rows, ks=ks, d=d.contiguous(), n_exc=int(rows.numel()))


def _m32_pad(z, n_rows, rows_per_tile):
    """Exceptions as a padded per-tile table: cnt [tiles] int32, pad [tiles][cap][2] int32 = ((row_local << 16) | k,
    FP32 bits of delta), cap = the largest tile count (unused slots are zero and skipped by count)."""
    rows, ks, d = z["rows"], z["ks"], z["d"]
    tiles = n_rows // rows_per_tile
    t = rows // rows_per_tile
    order = torch.argsort(t * 65536 + ks)
    rows, ks, d, t = rows[order], ks[order], d[order], t[order]
    cnt = torch.bincount(t, minlength=tiles).to(torch.int32)
    cap = max(1, int(cnt.max().item()) if cnt.numel() else 1)
    first = torch.zeros(tiles, dtype=torch.long, device=rows.device)
    first[1:] = torch.cumsum(cnt, 0)[:-1].long()
    slot = torch.arange(rows.numel(), device=rows.device) - first[t]
    pad = torch.zeros((tiles, cap, 2), dtype=torch.int32, device=rows.device)
    pad[t, slot, 0] = (((rows % rows_per_tile) << 16) | ks).to(torch.int32)
    pad[t, slot, 1] = d.contiguous().view(torch.int32)
    return cnt.contiguous(), pad.contiguous(), cap


def _m32_geo(kind, kid):
    """(z12?, final rows per CTA (exception tile), layout key) of a plan entry."""
    if kind == "sky":
        RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, NWK, Z = _m32_SKY[kid]
        return Z, 16 * RT * WR, (RT, WR, WK, KBW, LAY) if LAY else 0
    if kind == "skl":
        RT, MT, WR, WK, KBW, D, DX, MINB, EXP, LAY, Z = _m32_SKL[kid]
        return Z, 16 * RT * WR, (RT, WR, WK, KBW, LAY) if LAY else 0
    if kind == "skx":
        RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB = _m32_SKX[kid]
        return True, 16 * RT * WR, (RT, WR, WK, KBW, LAY) if LAY else 0
    raise ValueError(f"block m32: unknown kernel kind {kind}")


def _m32_prepare(st):
    """Build the block's extension, repack the weights its kernels read (lossless), verify z12, warm every kernel
    variant 8 < m <= 32 can reach (so nothing compiles or initialises during capture). State in st["m32"]."""
    t0 = time.perf_counter()
    ext = _m32_build()
    dev = st["router"].device
    m = {"ext": ext, "plan": {}, "w": {}, "z12": {}}
    z12_layers = {k[0] for k, (p, _) in _m32_PLAN.items() if p[0] in ("skl", "skc", "skx", "sky") and _m32_geo(*p)[0]}
    for layer in sorted(z12_layers):
        z = _m32_pack_z12(st[layer])
        if z is None:   # the exact check failed -> this matrix keeps the BF16 kernels
            print(f"[proj m32] {layer}: 12-bit exact check failed: BF16 kernels", flush=True)
        elif z["n_exc"] <= _m32_Z12_MAX_EXC:
            m["z12"][layer] = z
    for key, (prim, fb) in _m32_PLAN.items():
        use = prim
        if use is not None and use[0] == "rt" and not ext.m32_router_resident(use[1]):
            print(f"[proj m32] router instance {use[1]} cannot keep its whole grid resident: {key} -> base path",
                  flush=True)
            continue
        if use is not None and use[0] in ("skl", "skc", "skx", "sky") and _m32_geo(*use)[0] and key[0] not in m["z12"]:
            use = fb
        if use is None:
            continue
        m["plan"][key] = use
        if use[0] not in ("skl", "skc", "skx", "sky"):
            continue
        layer = key[0]
        Z, frows, lk = _m32_geo(*use)
        n_tiles = st[layer].shape[0] // 16
        if Z:
            z = m["z12"][layer]
            z.setdefault("lay", {})
            if lk not in z["lay"]:
                z["lay"][lk] = ((z["L"], z["N"]) if lk == 0 else
                                (_m32_relayout(z["L"], n_tiles, 512, *lk), _m32_relayout(z["N"], n_tiles, 256, *lk)))
            z.setdefault("pad", {})
            if frows not in z["pad"]:
                z["pad"][frows] = _m32_pad(z, st[layer].shape[0], frows)
        else:
            m["w"].setdefault(layer, {})
            if 0 not in m["w"][layer]:
                m["w"][layer][0] = _m32_pack_sk(st[layer])
            if lk not in m["w"][layer]:
                m["w"][layer][lk] = _m32_relayout(m["w"][layer][0], n_tiles, 512, *lk)
    for layer, z in m["z12"].items():
        del z["rows"], z["ks"], z["d"], z["L"], z["N"]
    for layer, ws in m["w"].items():
        used = {_m32_geo(*u)[2] for k, u in m["plan"].items() if k[0] == layer and u[0] in ("skl", "skc", "skx", "sky") and not _m32_geo(*u)[0]}
        for lk in [lk for lk in ws if lk not in used]:
            del ws[lk]
    w_router = st["router"]
    hi = w_router.to(torch.bfloat16)
    lo = (w_router - hi.float()).to(torch.bfloat16)
    m["router"] = (_m32_pack_sk(hi), _m32_pack_sk(lo)) if any(u[0] == "rt" for u in m["plan"].values()) else None
    m["rctr"] = {}   # (kind, RT, CS) -> int32[128]: router tickets [0, 64) / ready values [64, 128)
    for u in m["plan"].values():
        if u[0] == "rt":
            t = _m32_RT[u[1]]
            m["rctr"].setdefault((u[0], t[0], 256 // (t[2] * t[3])), torch.zeros(128, dtype=torch.int32, device=dev))
    m["dummy"] = torch.zeros(4, dtype=torch.int32, device=dev)
    st["m32"] = m
    for mm in (9, 16, 17, 32):
        for layer in ("qkv_gate", "o", "pooler", "unpooler", "router"):
            k = st[layer].shape[1]
            x = torch.zeros((mm, k), dtype=torch.bfloat16, device=dev)
            _m32_run({"x": x, "config": {"m": mm, "n": st[layer].shape[0], "k": k, "layer": layer}}, st)
    torch.cuda.synchronize()
    print(f"[proj m32] prepare: {time.perf_counter() - t0:.1f} s; z12 exceptions: "
          f"{ {k: v['n_exc'] for k, v in m['z12'].items()} }; plan {m['plan']}", flush=True)


def _m32_run(data, state):
    """8 < m <= 32: the block's kernel for this (layer, m), or None (the base path runs)."""
    m = state.get("m32") if isinstance(state, dict) else None
    if m is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    M, K = x.shape
    if M < 1 or M > 32 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16 or K % 8:
        return None
    plan = m["plan"].get((layer, 2 if M <= 16 else 4))
    if plan is None:
        return None
    kind, kid = plan
    if kind == "zeo":
        # the base block's zeolite at an explicit config (bmx kid, one split): its heuristic picks 2 splits + red / last-CTA at
        # 16 < m < 32, below SGLang. Uses the base block's extension and packed weight; None (default path) if they are not there.
        ext0, zp = globals().get("_EXT"), state.get("z_packed")
        if ext0 is None or not isinstance(zp, dict) or 3 not in zp or "z_ws" not in state:
            return None
        nw, kw = state[layer].shape
        out = torch.empty((M, nw), dtype=torch.bfloat16, device=x.device)
        r = ext0.zeolite_launch(x.data_ptr(), zp[3].data_ptr(), out.data_ptr(), state["z_ws"].data_ptr(),
                                state["z_cnt"].data_ptr(), M, K, kw, nw, nw, kid, 1, 0, 0, 0,
                                torch.cuda.current_stream(x.device).cuda_stream)
        if r != 0:
            raise RuntimeError(f"block m32: zeolite_launch failed: {r}")
        return out
    if kind == "rt":
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
        RT, MT, NW, KBW, D, MINB = _m32_RT[kid]
        r = m["ext"].m32_router(m["router"][0], m["router"][1], x, out, m["rctr"][("rt", RT, 256 // (NW * KBW))],
                                       kid, M)
    else:
        N = state[layer].shape[0]
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        Z, frows, lk = _m32_geo(kind, kid)
        kn = {"skl": 0, "skc": 1, "skx": 2, "sky": 3}[kind]
        if Z:
            z = m["z12"][layer]
            wa, wn = z["lay"][lk]
            cnt, pad, cap = z["pad"][frows]
            r = m["ext"].m32_gemm(kn, wa, wn, x, out, kid, M, N, K, z["base"], cnt, pad, cap)
        else:
            w = m["w"][layer][lk]
            d = m["dummy"]
            r = m["ext"].m32_gemm(kn, w, d, x, out, kid, M, N, K, 0, d, d, 1)
    if r != 0:
        raise RuntimeError(f"block m32 kernel {kind} {kid} failed: {r}")
    return out


# ============================================================================================================
# block bigm (m >= 33): the router on a split-K hi|lo wgmma kernel (FP32 accumulation, BF16 hi + lo
# planes of the FP32 weights), the BF16 layers on pinned cuBLASLt (nvjet) configs inside their m windows.
# Every global name starts with _bigm_; the extension is proj_bigm_*; C++ in namespaces bigm_rt / bigm_lt.
_BIGM_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace bigm_rt256 {
#define BIGM_DEVI __device__ __forceinline__

BIGM_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
BIGM_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
BIGM_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
BIGM_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
BIGM_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
BIGM_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
BIGM_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  (void)pol;   // x boxes carry no L2 cache hint (no evict_last line, nothing to release)
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
BIGM_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
BIGM_DEVI uint64_t desc_sw128(const void* p) {
  const uint64_t a = smem_u32(p);
  return ((a & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
BIGM_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
BIGM_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> BIGM_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NA> BIGM_DEVI void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <int N> struct Mma;
template <> struct Mma<64> {
  static BIGM_DEVI void run(float (&d)[32], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b));
  }
};
template <> struct Mma<128> {
  static BIGM_DEVI void run(float (&d)[64], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b));
  }
};

constexpr int WPL = 64 * 128;   // one plane of one unit: 64 W rows x 64 k, 128B-swizzled (8 KB)

template <int TM, int STAGES>
__global__ void __launch_bounds__(384, 1)
rt_main(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, float* __restrict__ out,
        int M, int m_tiles, int S, int KB, unsigned* __restrict__ ctr, unsigned long long* __restrict__ ts) {
  // Zeroing protocol (no PDL zero kernel). ctr[0..63] = per-tile tickets, ctr[64..127] = per-tile "ready" values; one
  // block of 128 counters per m (calls of one m run one after another and always use the same S, so the S CTAs of a
  // tile in call c draw the tickets c*S .. c*S+S-1). The first split's CTA zeroes the tile and publishes ready = c + 1
  // (fence + st.release.gpu); a helper thread of every CTA polls ready (ld.acquire.gpu) while the main loop runs and
  // arrives on an smem mbarrier that the consumers wait on before their red.adds. All CTAs are co-resident (grid <= 132,
  // one CTA per SM) and the first split never waits for the others, so the protocol cannot deadlock.
  // Named barriers: 1 = consumers' epilogue (256), 2 = zeroing warps 9 + 11 (64), 3 = mbarrier inits visible to the
  // consumers and the x warp (producer warp arrives; 320), 4 = ready-barrier init visible to the consumers (warp 9
  // arrives; 288).
  constexpr int XB = TM * 128;
  constexpr int STAGE = 2 * WPL + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  uint64_t* rdy = empty + STAGES;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  int b = blockIdx.x;
  const int nt = b & 3;
  b >>= 2;
  const int mt = b % m_tiles;
  const int split = b / m_tiles;
  const int tile = mt * 4 + nt;
  const int kb0 = (split * KB) / S;
  const int kb1 = ((split + 1) * KB) / S;
  const int nkb = kb1 - kb0;
  const int nfirst = nkb < STAGES ? nkb : STAGES;
  if (warp_id == 8) {   // producer warp: thread 256 inits the stage barriers, releases the consumers, streams W
    if (tid == 256) {
#pragma unroll
      for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }   // one WG per stage
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 3, 320;" ::: "memory");
    if (tid == 256) {
      const uint64_t pw = pol_first();
      for (int it = 0; it < nfirst; ++it) {
        mbar_expect_tx(&full[it], STAGE);   // W + x bytes; the x box of the first ring comes from warp 10
        bulk_g2s(smem + it * STAGE, wpk + ((size_t)nt * KB + kb0 + it) * (2 * WPL), 2 * WPL, &full[it], pw);
      }
      uint64_t px;
      px = 0;   // unused (the x boxes carry no L2 cache hint)
      for (int it = nfirst; it < nkb; ++it) {
        const int s = it % STAGES;
        mbar_wait(&empty[s], ((it / STAGES) - 1) & 1);
        mbar_expect_tx(&full[s], STAGE);
        uint8_t* st = smem + s * STAGE;
        const int kb = kb0 + it;
        bulk_g2s(st, wpk + ((size_t)nt * KB + kb) * (2 * WPL), 2 * WPL, &full[s], pw);
        tma_2d(st + 2 * WPL, &tmx, kb * 64, mt * TM, &full[s], px);
      }
    }
    return;
  }
  if (warp_id == 10) {   // x warp: tensor-map prefetch at entry, x boxes of the first ring once the barriers exist
    if (tid == 320) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    asm volatile("bar.sync 3, 320;" ::: "memory");
    if (tid == 320) {
      uint64_t px;
      px = 0;   // unused (the x boxes carry no L2 cache hint)
      for (int it = 0; it < nfirst; ++it)
        tma_2d(smem + it * STAGE + 2 * WPL, &tmx, (kb0 + it) * 64, mt * TM, &full[it], px);
    }
    return;
  }
  if (warp_id >= 9) {   // warps 9 / 11: ticket + ready barrier at entry, first split zeroes, everyone waits for it
    unsigned ticket = 0;
    if (tid == 288) {
      ticket = atomicAdd(ctr + tile, 1u);   // tickets of one call: [c*S, (c+1)*S)
      mbar_init(rdy, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp_id == 9) {
      __syncwarp();
      asm volatile("bar.arrive 4, 288;" ::: "memory");
    }
    if (split == 0) {
      float4* oz = reinterpret_cast<float4*>(out + (size_t)(mt * TM) * 256 + nt * 64);
      const int mlim = M - mt * TM;
      const int zt = tid < 320 ? tid - 288 : tid - 320;   // 0..63 over warps 9 and 11
      for (int i = zt; i < TM * 16; i += 64) {
        const int r = i >> 4;
        if (r < mlim) oz[(size_t)r * 64 + (i & 15)] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      asm volatile("bar.sync 2, 64;" ::: "memory");
      if (tid == 288) {
        __threadfence();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctr + 64 + tile), "r"(ticket / (unsigned)S + 1u) : "memory");
      }
    }
    if (tid == 288) {
      const unsigned target = ticket / (unsigned)S + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + tile) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(rdy);
    }
    return;
  }
  asm volatile("bar.sync 3, 320;" ::: "memory");
  const int mlim = M - mt * TM;
  // consumer warpgroups 0 / 1: D[64 W rows][TM tokens] += Whi . x + Wlo . x over k-blocks it = wg, wg + 2, ...
  const int wg = tid >> 7, t = tid & 127;
  const int warp = t >> 5, lane = tid & 31;
  float acc[TM / 2];
#pragma unroll
  for (int i = 0; i < TM / 2; ++i) acc[i] = 0.f;
  // pass 0 = the epilogue with every memory access predicated off (`real` is opaque to the compiler so the
  // same instructions run in both passes), pass 1 = main loop + the real epilogue
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  int real;
  asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
  if (real) {
  for (int it = wg; it < nkb; it += 2) {
    const int s = it % STAGES;
    mbar_wait(&full[s], (it / STAGES) & 1);
    uint8_t* st = smem + s * STAGE;
    const uint64_t dh = desc_sw128(st), dl = desc_sw128(st + WPL), dx = desc_sw128(st + 2 * WPL);
    fence_acc(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      Mma<TM>::run(acc, dh + 2 * kk, dx + 2 * kk);
      Mma<TM>::run(acc, dl + 2 * kk, dx + 2 * kk);
    }
    wg_commit();
    wg_wait<1>();
    fence_acc(acc);
    if (it >= 2 && lane == 0) mbar_arrive(&empty[(it - 2) % STAGES]);
  }
  wg_wait<0>();
  fence_acc(acc);
  asm volatile("bar.sync 4, 288;" ::: "memory");   // warp 9 initialized rdy
  mbar_wait(rdy, 0);
  }
  // stage both warpgroups' tiles as [TM tokens][64 W rows] (row stride 68 floats: conflict-free) in the drained stage
  // memory (every stage consumed: both warpgroups are past their last full-barrier wait and wgmma wait)
  asm volatile("bar.sync 1, 256;" ::: "memory");
  constexpr int LD = 68;
  float* sm = reinterpret_cast<float*>(smem) + wg * (TM * LD);
#pragma unroll
  for (int i = 0; i < TM / 2; ++i) {
    const int n = 16 * warp + (lane >> 2) + 8 * ((i >> 1) & 1);
    const int m = 8 * (i >> 2) + 2 * (lane & 3) + (i & 1);
    if (real) sm[m * LD + n] = acc[i];
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const float* s0 = reinterpret_cast<const float*>(smem);
  const int c = (tid & 15) * 4;
  float* obase = out + (size_t)(mt * TM) * 256 + nt * 64 + c;
#pragma unroll 4
  for (int r = tid >> 4; r < TM; r += 16) {
    if (real && r < mlim) {
      const float4 a = *reinterpret_cast<const float4*>(s0 + r * LD + c);
      const float4 b2 = *reinterpret_cast<const float4*>(s0 + TM * LD + r * LD + c);
      const float4 v = make_float4(a.x + b2.x, a.y + b2.y, a.z + b2.z, a.w + b2.w);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(obase + (size_t)r * 256), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

template <int TM>
static int launch_t(const void* x, const void* wpk, float* out, int M, int S, unsigned* ctr, cudaStream_t st, unsigned long long* ts) {
  constexpr int STAGE = 2 * WPL + TM * 128;
  constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
  const int smem = STAGES * STAGE + 1024 + (2 * STAGES + 1) * 8;
  static_assert(STAGES * STAGE >= 2 * TM * 68 * 4, "epilogue staging must fit in the stage memory");
  static_assert(STAGES % 2 == 0, "each stage must belong to one consumer warpgroup (alternate k-blocks)");
  if (get_encode()) return -1;
  CUtensorMap map;
  cuuint64_t dims[2] = {8192u, (cuuint64_t)M};
  cuuint64_t strides[1] = {8192u * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)TM};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  auto k = rt_main<TM, STAGES>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  const int m_tiles = (M + TM - 1) / TM;
  if (4 * m_tiles * S > 132 || m_tiles * 4 > 64) return -3;   // co-residency (one CTA per SM) and counter block size
  k<<<4 * m_tiles * S, 384, smem, st>>>(map, reinterpret_cast<const uint8_t*>(wpk), out, M, m_tiles, S, 128, ctr, ts);
  return (int)cudaGetLastError();
}
}  // ns bigm_rt256

namespace bigm_rt256 {
int launch7(int64_t x, int64_t wpk, int64_t out, int M, int TM, int S, int64_t ctr, int64_t stream, int64_t tsp) {
  unsigned long long* ts = reinterpret_cast<unsigned long long*>(tsp);
  unsigned* c = reinterpret_cast<unsigned*>(ctr) + (size_t)M * 256;   // this m's counter block
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (TM == 64) return launch_t<64>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk),
                                             reinterpret_cast<float*>(out), M, S, c, st, ts);
  if (TM == 128) return launch_t<128>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk),
                                               reinterpret_cast<float*>(out), M, S, c, st, ts);
  return -2;
}
}  // ns bigm_rt256


#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace bigm_rt {
#define BIGM_DEVI __device__ __forceinline__

BIGM_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
BIGM_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
BIGM_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
BIGM_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
BIGM_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
BIGM_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
BIGM_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  (void)pol;   // x boxes carry no L2 cache hint (no evict_last line, nothing to release)
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
BIGM_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
BIGM_DEVI uint64_t desc_sw128(const void* p) {
  const uint64_t a = smem_u32(p);
  return ((a & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
BIGM_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
BIGM_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> BIGM_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NA> BIGM_DEVI void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <int N> struct Mma;
template <> struct Mma<64> {
  static BIGM_DEVI void run(float (&d)[32], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b));
  }
};
template <> struct Mma<128> {
  static BIGM_DEVI void run(float (&d)[64], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b));
  }
};

constexpr int WPL = 64 * 128;   // one plane of one unit: 64 W rows x 64 k, 128B-swizzled (8 KB)

template <int TM, int STAGES>
__global__ void __launch_bounds__(384, 1)
rt_main(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, float* __restrict__ out,
        int M, int m_tiles, int S, int KB, unsigned* __restrict__ ctr, int Z, unsigned long long* __restrict__ ts) {
  // Zeroing protocol (no PDL zero kernel). ctr[0..63] = per-tile tickets, ctr[64..127] = per-tile "ready" values; one
  // block of 128 counters per m (calls of one m run one after another and always use the same S, so the S CTAs of a
  // tile in call c draw the tickets c*S .. c*S+S-1). The first split's CTA zeroes the tile and publishes ready = c + 1
  // (fence + st.release.gpu); a helper thread of every CTA polls ready (ld.acquire.gpu) while the main loop runs and
  // arrives on an smem mbarrier that the consumers wait on before their red.adds. All CTAs are co-resident (grid <= 132,
  // one CTA per SM) and the first split never waits for the others, so the protocol cannot deadlock.
  constexpr int XB = TM * 128;
  constexpr int STAGE = 2 * WPL + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  uint64_t* rdy = empty + STAGES;
  const int tid = threadIdx.x;
  if ((int)blockIdx.x < Z) {   // zero CTA z: zeroes tiles z, z + Z, ... and publishes them
    const int z = blockIdx.x;
    const int ntiles = 4 * m_tiles;
    const int ntz = (ntiles - z + Z - 1) / Z;   // <= 16 < 384
    unsigned zc = 0;
    if (tid < ntz) zc = atomicAdd(ctr + 128 + z + tid * Z, 1u);
    for (int q = 0; q < ntz; ++q) {
      const int t2 = z + q * Z;
      const int mt2 = t2 >> 2, nt2 = t2 & 3;
      const int mlim2 = M - mt2 * TM;
      float4* oz = reinterpret_cast<float4*>(out + (size_t)(mt2 * TM) * 256 + nt2 * 64);
      for (int i = tid; i < TM * 16; i += 384) {
        const int r = i >> 4;
        if (r < mlim2) oz[(size_t)r * 64 + (i & 15)] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();
    if (tid < ntz) {
      __threadfence();
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctr + 64 + z + tid * Z), "r"(zc + 1u) : "memory");
    }
    return;
  }
  if (tid == 288) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
  int b = (int)blockIdx.x - Z;
  const int nt = b & 3;
  b >>= 2;
  // no integer division before the first copy: __fdividef with +0.5 margins (exact for b < 128, m_tiles <= 8, S <= 32)
  const int split = (int)__fdividef((float)b + 0.5f, (float)m_tiles);
  const int mt = b - split * m_tiles;
  const float fS = (float)S;
  const int kb0 = (int)__fdividef((float)(split * KB) + 0.5f, fS);
  const int kb1 = (int)__fdividef((float)((split + 1) * KB) + 0.5f, fS);
  const int nkb = kb1 - kb0;
  const int nfirst = nkb < STAGES ? nkb : STAGES;
  if (tid == 256) {   // the producer thread: stage 0's barrier and its copies first, the other barriers, the first ring
    const uint64_t pw = pol_first();
    uint64_t px;
    px = 0;   // unused (the x boxes carry no L2 cache hint)
    mbar_init(&full[0], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(&full[0], STAGE);
    bulk_g2s(smem, wpk + ((size_t)nt * KB + kb0) * (2 * WPL), 2 * WPL, &full[0], pw);
    tma_2d(smem + 2 * WPL, &tmx, kb0 * 64, mt * TM, &full[0], px);
#pragma unroll
    for (int s = 1; s < STAGES; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbar_init(&empty[s], 4);   // one WG per stage
    mbar_init(rdy, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int it = 1; it < nfirst; ++it) {
      mbar_expect_tx(&full[it], STAGE);
      uint8_t* st = smem + it * STAGE;
      bulk_g2s(st, wpk + ((size_t)nt * KB + kb0 + it) * (2 * WPL), 2 * WPL, &full[it], pw);
      tma_2d(st + 2 * WPL, &tmx, (kb0 + it) * 64, mt * TM, &full[it], px);
    }
  }
  __syncthreads();
  const int tile = mt * 4 + nt;
  const int mlim = M - mt * TM;
  if (tid >= 288) {   // warps 9-11: this call's ticket, then wait for the zero CTA's ready value
    unsigned ticket = 0;
    if (tid == 288) ticket = atomicAdd(ctr + tile, 1u);   // tickets of one call: [c*S, (c+1)*S)
    if (tid == 288) {
      const unsigned target = ticket / (unsigned)S + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + tile) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(rdy);
    }
    return;
  }
  if (tid >= 256) {   // producer warp: one thread issues every copy
    if (tid == 256) {
      const uint64_t pw = pol_first();
      uint64_t px;
      px = 0;   // unused (the x boxes carry no L2 cache hint)
      for (int it = nfirst; it < nkb; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(&empty[s], ((it / STAGES) - 1) & 1);
        mbar_expect_tx(&full[s], STAGE);
        uint8_t* st = smem + s * STAGE;
        const int kb = kb0 + it;
        bulk_g2s(st, wpk + ((size_t)nt * KB + kb) * (2 * WPL), 2 * WPL, &full[s], pw);
        tma_2d(st + 2 * WPL, &tmx, kb * 64, mt * TM, &full[s], px);
      }
    }
    return;
  }
  // consumer warpgroups 0 / 1: D[64 W rows][TM tokens] += Whi . x + Wlo . x over k-blocks it = wg, wg + 2, ...
  const int wg = tid >> 7, t = tid & 127;
  const int warp = t >> 5, lane = tid & 31;
  float acc[TM / 2];
#pragma unroll
  for (int i = 0; i < TM / 2; ++i) acc[i] = 0.f;
  // pass 0 = the epilogue with every memory access predicated off (`real` is opaque to the compiler so the
  // same instructions run in both passes), pass 1 = main loop + the real epilogue
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  int real;
  asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
  if (real) {
  for (int it = wg; it < nkb; it += 2) {
    const int s = it % STAGES;
    mbar_wait(&full[s], (it / STAGES) & 1);
    uint8_t* st = smem + s * STAGE;
    const uint64_t dh = desc_sw128(st), dl = desc_sw128(st + WPL), dx = desc_sw128(st + 2 * WPL);
    fence_acc(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      Mma<TM>::run(acc, dh + 2 * kk, dx + 2 * kk);
      Mma<TM>::run(acc, dl + 2 * kk, dx + 2 * kk);
    }
    wg_commit();
    wg_wait<1>();
    fence_acc(acc);
    if (it >= 2 && lane == 0) mbar_arrive(&empty[(it - 2) % STAGES]);
  }
  wg_wait<0>();
  fence_acc(acc);
  mbar_wait(rdy, 0);
  }
  // stage both warpgroups' tiles as [TM tokens][64 W rows] (row stride 68 floats: conflict-free) in the drained stage
  // memory (every stage consumed: both warpgroups are past their last full-barrier wait and wgmma wait)
  asm volatile("bar.sync 1, 256;" ::: "memory");
  constexpr int LD = 68;
  float* sm = reinterpret_cast<float*>(smem) + wg * (TM * LD);
#pragma unroll
  for (int i = 0; i < TM / 2; ++i) {
    const int n = 16 * warp + (lane >> 2) + 8 * ((i >> 1) & 1);
    const int m = 8 * (i >> 2) + 2 * (lane & 3) + (i & 1);
    if (real) sm[m * LD + n] = acc[i];
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const float* s0 = reinterpret_cast<const float*>(smem);
  const int c = (tid & 15) * 4;
  float* obase = out + (size_t)(mt * TM) * 256 + nt * 64 + c;
#pragma unroll 4
  for (int r = tid >> 4; r < TM; r += 16) {
    if (real && r < mlim) {
      const float4 a = *reinterpret_cast<const float4*>(s0 + r * LD + c);
      const float4 b2 = *reinterpret_cast<const float4*>(s0 + TM * LD + r * LD + c);
      const float4 v = make_float4(a.x + b2.x, a.y + b2.y, a.z + b2.z, a.w + b2.w);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(obase + (size_t)r * 256), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

template <int TM>
static int launch_t(const void* x, const void* wpk, float* out, int M, int S, int Zreq, unsigned* ctr, cudaStream_t st, unsigned long long* ts) {
  constexpr int STAGE = 2 * WPL + TM * 128;
  constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
  const int smem = STAGES * STAGE + 1024 + (2 * STAGES + 1) * 8;
  static_assert(STAGES * STAGE >= 2 * TM * 68 * 4, "epilogue staging must fit in the stage memory");
  static_assert(STAGES % 2 == 0, "each stage must belong to one consumer warpgroup (alternate k-blocks)");
  if (get_encode()) return -1;
  CUtensorMap map;
  cuuint64_t dims[2] = {8192u, (cuuint64_t)M};
  cuuint64_t strides[1] = {8192u * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)TM};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  auto k = rt_main<TM, STAGES>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  const int m_tiles = (M + TM - 1) / TM;
  const int compute = 4 * m_tiles * S;
  const int Z = Zreq < 132 - compute ? Zreq : 132 - compute;
  if (Z < 1 || m_tiles * 4 > 64) return -3;   // co-residency (one CTA per SM, >= 1 zero CTA) and counter block size
  k<<<Z + compute, 384, smem, st>>>(map, reinterpret_cast<const uint8_t*>(wpk), out, M, m_tiles, S, 128, ctr, Z, ts);
  return (int)cudaGetLastError();
}
int launch5z(int64_t x, int64_t wpk, int64_t out, int M, int TMQ, int S, int64_t ctr, int64_t stream, int64_t tsp) {
  unsigned long long* ts = reinterpret_cast<unsigned long long*>(tsp);
  unsigned* c = reinterpret_cast<unsigned*>(ctr) + (size_t)M * 256;   // this m's counter block
  const int TM = TMQ % 1000, Z = TMQ / 1000 ? TMQ / 1000 : 4;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (TM == 64) return launch_t<64>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk),
                                             reinterpret_cast<float*>(out), M, S, Z, c, st, ts);
  if (TM == 128) return launch_t<128>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk),
                                               reinterpret_cast<float*>(out), M, S, Z, c, st, ts);
  return -2;
}
int launch(int64_t x, int64_t wpk, int64_t out, int M, int TM, int S, int64_t ctr, int64_t stream) {
  if (M <= 192 || M > 256) return launch5z(x, wpk, out, M, TM, S, ctr, stream, 0);
  return bigm_rt256::launch7(x, wpk, out, M, TM, S, ctr, stream, 0);
}
}  // namespace bigm_rt

// ---- bigm_lt: cuBLASLt matmul with a pinned algorithm config (nvjet, algo 66) per (layer, m window) ----
#include <cublasLt.h>
#include <map>
#include <vector>
namespace bigm_lt {
struct Plan {
  cublasLtMatmulDesc_t desc;
  cublasLtMatrixLayout_t A, B, D;
  cublasLtMatmulAlgo_t algo;
  size_t ws;
};
static cublasLtHandle_t g_h = nullptr;
static std::map<std::vector<long long>, Plan> g_plans;
static const cublasLtMatmulAlgoConfigAttributes_t kCfg[8] = {
    CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
static const int kCfgSize[8] = {4, 4, 4, 4, 4, 4, 2, 2};

// out[m, n] (bf16, row-major) = x[m, k] @ w[n, k]^T, FP32 accumulation, as column-major D^T = W^T(op T) x^T
static int build(long long m, long long n, long long k, const long long* cfg, Plan* p) {
  if (!g_h && cublasLtCreate(&g_h) != CUBLAS_STATUS_SUCCESS) return 1;
  if (cublasLtMatmulDescCreate(&p->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 2;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&p->A, CUDA_R_16BF, k, n, k);
  cublasLtMatrixLayoutCreate(&p->B, CUDA_R_16BF, k, m, k);
  cublasLtMatrixLayoutCreate(&p->D, CUDA_R_16BF, n, m, n);
  if (cublasLtMatmulAlgoInit(g_h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)cfg[0], &p->algo) != CUBLAS_STATUS_SUCCESS) return 3;
  for (int i = 0; i < 8; ++i) {
    cublasStatus_t s;
    if (kCfgSize[i] == 4) { uint32_t v = (uint32_t)cfg[1 + i]; s = cublasLtMatmulAlgoConfigSetAttribute(&p->algo, kCfg[i], &v, 4); }
    else { uint16_t v = (uint16_t)cfg[1 + i]; s = cublasLtMatmulAlgoConfigSetAttribute(&p->algo, kCfg[i], &v, 2); }
    if (s != CUBLAS_STATUS_SUCCESS) return 10 + i;
  }
  cublasLtMatmulHeuristicResult_t r;
  if (cublasLtMatmulAlgoCheck(g_h, p->desc, p->A, p->B, p->D, p->D, &p->algo, &r) != CUBLAS_STATUS_SUCCESS) return 20;
  p->ws = r.workspaceSize;
  return 0;
}

// plan (host only) for (m, n, k, cfg): 0 = ok (workspace bytes in *wsb), else an error code
int plan(long long m, long long n, long long k, const std::vector<long long>& cfg, long long* wsb) {
  if (cfg.size() != 9) return 30;
  std::vector<long long> key(cfg);
  key.push_back(m); key.push_back(n); key.push_back(k);
  auto it = g_plans.find(key);
  if (it == g_plans.end()) {
    Plan p;
    const int rc = build(m, n, k, cfg.data(), &p);
    if (rc) return rc;
    it = g_plans.emplace(key, p).first;
  }
  *wsb = (long long)it->second.ws;
  return 0;
}

int mm(long long x, long long w, long long out, long long m, long long n, long long k, const std::vector<long long>& cfg,
       long long ws, long long ws_bytes, long long stream) {
  long long need = 0;
  const int rc = plan(m, n, k, cfg, &need);
  if (rc) return rc;
  if (need > ws_bytes) return 40;
  std::vector<long long> key(cfg);
  key.push_back(m); key.push_back(n); key.push_back(k);
  Plan& p = g_plans.find(key)->second;
  const float alpha = 1.f, beta = 0.f;
  const cublasStatus_t s = cublasLtMatmul(g_h, p.desc, &alpha, reinterpret_cast<const void*>(w), p.A,
                                          reinterpret_cast<const void*>(x), p.B, &beta, reinterpret_cast<void*>(out), p.D,
                                          reinterpret_cast<void*>(out), p.D, &p.algo, reinterpret_cast<void*>(ws),
                                          p.ws, reinterpret_cast<cudaStream_t>(stream));
  return s == CUBLAS_STATUS_SUCCESS ? 0 : 100 + (int)s;
}
}  // namespace bigm_lt

// ---- bigm_og: owner-gather split-K BF16 GEMM for qkv_gate at m <= 128 ----

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace bigm_og {
#undef BIGM_DEVI
#define BIGM_DEVI __device__ __forceinline__

BIGM_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
BIGM_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
BIGM_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
BIGM_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
BIGM_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
BIGM_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
BIGM_DEVI void bulk_g2s_nh(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
BIGM_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  (void)pol;   // x boxes carry no L2 cache hint (no evict_last line, nothing to release)
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
BIGM_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
BIGM_DEVI uint64_t pol_xn() { return 0; }   // unused (the x boxes carry no L2 cache hint)
BIGM_DEVI uint64_t desc_sw128(const void* p) {
  const uint64_t a = smem_u32(p);
  return ((a & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
BIGM_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
BIGM_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> BIGM_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NA> BIGM_DEVI void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
BIGM_DEVI void mma128(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(a), "l"(b));
}
BIGM_DEVI uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}


constexpr int WU = 64 * 128;   // packed W unit: 64 rows x 64 k BF16, 128B-swizzled (8 KB)
constexpr int TM = 128;        // tokens per m-tile (the whole m <= 128)
constexpr int XB = TM * 128;   // x box: 128 tokens x 64 k (16 KB)
constexpr int STAGE = WU + XB; // 24 KB
constexpr int STAGES = 8;
constexpr int HALF = 8 * 128 * 16;   // one warpgroup's half tile in fragment order: [8 q][128 thr] float4 (16 KB)
constexpr int OROW = 144;            // BF16 output staging row stride (bytes): 128 B of data + 16 B pad

// WG-local tile = tokens 64 wg + [0, 64) x W rows 64 nt + [0, 64); v[32] = the WG's FP32 fragment (q = n8 block 0..7)
template <int S>
__global__ void __launch_bounds__(384, 1)
og_main(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, __nv_bfloat16* __restrict__ out,
        int M, int N, int NT, int KB, int KBH, int BM, float4* __restrict__ ws, unsigned* __restrict__ cnt,
        unsigned long long* __restrict__ ts) {
  const uint32_t STB = (uint32_t)(WU + BM * 128);   // bytes landing per stage
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  uint64_t* pbar = empty + STAGES;
  const int tid = threadIdx.x;
  const int split = (int)blockIdx.x / NT;   // S-1 = owner (highest block indices)
  const int nt = (int)blockIdx.x % NT;
  const bool owner = split == S - 1;
  const int kb0 = split * KBH;
  const int nkb = owner ? KB - kb0 : KBH;
  const int nfirst = nkb < STAGES ? nkb : STAGES;
  if (tid == 256) {   // producer thread: barriers, then the first ring of copies, then the block barrier
#pragma unroll
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }   // one WG per stage
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    const uint64_t pw = pol_first(), px = pol_xn();
    for (int it = 0; it < nfirst; ++it) {
      mbar_expect_tx(&full[it], STB);
      uint8_t* st = smem + it * STAGE;
      bulk_g2s(st, wpk + ((size_t)nt * KB + kb0 + it) * WU, WU, &full[it], pw);
      tma_2d(st + WU, &tmx, (kb0 + it) * 64, 0, &full[it], px);
    }
  }
  __syncthreads();
  if (tid >= 256) {   // producer warp (thread 256 issues the rest; idle threads return)
    if (tid == 256) {
      const uint64_t pw = pol_first(), px = pol_xn();
      for (int it = nfirst; it < nkb; ++it) {
        const int s = it % STAGES;
        mbar_wait(&empty[s], ((it / STAGES) - 1) & 1);
        mbar_expect_tx(&full[s], STB);
        uint8_t* st = smem + s * STAGE;
        const int kb = kb0 + it;
        bulk_g2s(st, wpk + ((size_t)nt * KB + kb) * WU, WU, &full[s], pw);
        tma_2d(st + WU, &tmx, kb * 64, 0, &full[s], px);
      }
      if (owner) {   // gather the helpers' halves into released stages (nkb + c) % STAGES, c < 2 (S-1)
        const unsigned target = 2u * (unsigned)(S - 1);
        unsigned v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + nt) : "memory");
          if (v >= target) break;
          __nanosleep(32);
        }
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(cnt + nt), "r"(0u) : "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mbar_expect_tx(pbar, (uint32_t)(2 * (S - 1) * HALF));
        const uint8_t* src = reinterpret_cast<const uint8_t*>(ws) + (size_t)nt * (2 * (S - 1)) * HALF;
#pragma unroll
        for (int c = 0; c < 2 * (S - 1); ++c) {
          const int it = nkb + c;
          const int s = it % STAGES;
          mbar_wait(&empty[s], ((it / STAGES) - 1) & 1);
          bulk_g2s_nh(smem + s * STAGE, src + (size_t)c * HALF, HALF, pbar);
        }
      }
    }
    return;
  }
  const int wg = tid >> 7, t = tid & 127;
  const int warp = t >> 5, lane = tid & 31;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  do {
  const int real = 1;
  if (real) {
  for (int it = wg; it < nkb; it += 2) {
    const int s = it % STAGES;
    mbar_wait(&full[s], (it / STAGES) & 1);
    uint8_t* st = smem + s * STAGE;
    const uint64_t dw = desc_sw128(st), dx = desc_sw128(st + WU);
    fence_acc(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma128(acc, dw + 2 * kk, dx + 2 * kk);
    wg_commit();
    wg_wait<1>();
    fence_acc(acc);
    if (it >= 2 && lane == 0) mbar_arrive(&empty[(it - 2) % STAGES]);
  }
  wg_wait<0>();
  fence_acc(acc);
  }
  // every stage is drained once both warpgroups pass here (all wgmma reads of smem are complete)
  asm volatile("bar.sync 1, 256;" ::: "memory");
  float4* X0 = reinterpret_cast<float4*>(smem + ((nkb + 4) % STAGES) * STAGE);   // WG0's tokens 64..127
  float4* X1 = reinterpret_cast<float4*>(smem + ((nkb + 5) % STAGES) * STAGE);   // WG1's tokens 0..63
  if (wg == 0) {
#pragma unroll
    for (int q = 0; q < 8; ++q)
      if (real) X0[q * 128 + t] = make_float4(acc[32 + 4 * q], acc[32 + 4 * q + 1], acc[32 + 4 * q + 2], acc[32 + 4 * q + 3]);
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) if (real) X1[q * 128 + t] = make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  float v[32];
  if (wg == 0) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 p = X1[q * 128 + t];
      v[4 * q] = acc[4 * q] + p.x; v[4 * q + 1] = acc[4 * q + 1] + p.y;
      v[4 * q + 2] = acc[4 * q + 2] + p.z; v[4 * q + 3] = acc[4 * q + 3] + p.w;
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 p = X0[q * 128 + t];
      v[4 * q] = acc[32 + 4 * q] + p.x; v[4 * q + 1] = acc[32 + 4 * q + 1] + p.y;
      v[4 * q + 2] = acc[32 + 4 * q + 2] + p.z; v[4 * q + 3] = acc[32 + 4 * q + 3] + p.w;
    }
  }
  if (!owner) {
    float4* dst = ws + ((size_t)(nt * (S - 1) + split) * 2 + wg) * (HALF / 16);
#pragma unroll
    for (int q = 0; q < 8; ++q) if (real) dst[q * 128 + t] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if (real && t == 0) {
      asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(cnt + nt), "r"(1u) : "memory");
    }
    continue;
  }
  // owner: add the helpers' halves (landed in stages (nkb + 2h + wg) % STAGES), convert, transpose, store
  if (real) mbar_wait(pbar, 0);
#pragma unroll
  for (int h = 0; h < S - 1; ++h) {
    const float4* P = reinterpret_cast<const float4*>(smem + ((nkb + 2 * h + wg) % STAGES) * STAGE);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 p = P[q * 128 + t];
      v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
    }
  }
  uint8_t* OT = smem + ((nkb + 6) % STAGES) * STAGE + wg * (64 * OROW);   // [64 tokens][OROW bytes]
#pragma unroll
  for (int j4 = 0; j4 < 8; j4 += 2) {   // 4 matrices per instruction: (j4, h0) (j4, h1) (j4+1, h0) (j4+1, h1)
    const int mi = lane >> 3, rr = lane & 7;
    const int jj = j4 + (mi >> 1), hh = mi & 1;
    const uint32_t addr = smem_u32(OT + (8 * jj + rr) * OROW + (16 * warp + 8 * hh) * 2);
    const uint32_t r0 = pack_bf2(v[4 * j4 + 0], v[4 * j4 + 1]);
    const uint32_t r1 = pack_bf2(v[4 * j4 + 2], v[4 * j4 + 3]);
    const uint32_t r2 = pack_bf2(v[4 * j4 + 4], v[4 * j4 + 5]);
    const uint32_t r3 = pack_bf2(v[4 * j4 + 6], v[4 * j4 + 7]);
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %5, 0;\n@p stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n}\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(real) : "memory");
  }
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  const int mlim = M - 64 * wg;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 128 + t;   // 512 16-byte pieces: token r = idx >> 3, piece c = idx & 7
    const int r = idx >> 3, c = idx & 7;
    if (real && r < mlim) {
      const uint4 val = *reinterpret_cast<const uint4*>(OT + r * OROW + c * 16);
      *reinterpret_cast<uint4*>(out + (size_t)(64 * wg + r) * N + nt * 64 + c * 8) = val;
    }
  }
  } while (0);
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

template <int S>
static int launch_s(const CUtensorMap& map, const void* wpk, void* out, void* ws, void* cnt, int M, int N, int K,
                    int KBH, cudaStream_t st, unsigned long long* ts) {
  const int smem = STAGES * STAGE + 1024 + (2 * STAGES + 1) * 8;
  const int NT = N / 64, KB = K / 64;
  const int grid = NT * S;
  if (grid > 132) return -3;
  const int nown = KB - (S - 1) * KBH;
  if (KBH < 1 || nown < STAGES + 2 * (S - 1) || nown < KBH) return -5;
  auto k = og_main<S>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  const int BM = M;
  k<<<grid, 384, smem, st>>>(map, reinterpret_cast<const uint8_t*>(wpk), reinterpret_cast<__nv_bfloat16*>(out),
                             M, N, NT, KB, KBH, BM, reinterpret_cast<float4*>(ws), reinterpret_cast<unsigned*>(cnt), ts);
  return (int)cudaGetLastError();
}

int launch(const void* x, const void* wpk, void* out, void* ws, void* cnt, int M, int N, int K, int S, int KBH,
           cudaStream_t st, unsigned long long* ts) {
  if (get_encode()) return -1;
  if (N % 64 || K % 64 || M < 1 || M > TM) return -4;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)M};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  switch (S) {
    case 2: return launch_s<2>(map, wpk, out, ws, cnt, M, N, K, KBH, st, ts);
    case 3: return launch_s<3>(map, wpk, out, ws, cnt, M, N, K, KBH, st, ts);
    default: return -2;
  }
}
int entry(int64_t x, int64_t wpk, int64_t out, int64_t ws, int64_t cnt, int M, int N, int K, int S, int KBH,
          int64_t stream) {
  return launch(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk), reinterpret_cast<void*>(out),
                reinterpret_cast<void*>(ws), reinterpret_cast<void*>(cnt), M, N, K, S, KBH,
                reinterpret_cast<cudaStream_t>(stream), nullptr);
}
}  // namespace bigm_og
'''

_BIGM_CPP = r'''
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <vector>
namespace bigm_rt { int launch(int64_t x, int64_t wpk, int64_t out, int M, int TM, int S, int64_t ctr, int64_t stream); }
namespace bigm_og { int entry(int64_t x, int64_t wpk, int64_t out, int64_t ws, int64_t cnt, int M, int N, int K, int S,
                              int KBH, int64_t stream); }
namespace bigm_lt {
int plan(long long m, long long n, long long k, const std::vector<long long>& cfg, long long* wsb);
int mm(long long x, long long w, long long out, long long m, long long n, long long k, const std::vector<long long>& cfg,
       long long ws, long long ws_bytes, long long stream);
}
static int bigm_lt_plan(long long m, long long n, long long k, std::vector<long long> cfg) {
  long long wsb = 0;
  const int rc = bigm_lt::plan(m, n, k, cfg, &wsb);
  return rc ? -rc : (int)wsb;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rt_launch", &bigm_rt::launch, "bigm router (m >= 33): split-K hi|lo wgmma, FP32 out, in-kernel zeroing");
  m.def("lt_plan", &bigm_lt_plan, "bigm: cuBLASLt plan for a pinned config (host only); >= 0 workspace bytes, < 0 error");
  m.def("lt_mm", &bigm_lt::mm, "bigm: cuBLASLt matmul with a pinned config");
  m.def("og_launch", &bigm_og::entry, "bigm: owner-gather split-K BF16 GEMM (m <= 128)");
}
'''

_bigm_EXT = None


def _bigm_build():
    """Compile the block's CUDA (router kernels + cuBLASLt glue) once; prepare() calls it."""
    global _bigm_EXT
    if _bigm_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        _bigm_EXT = load_inline(
            name="proj_bigm",
            cpp_sources=[_BIGM_CPP],
            cuda_sources=[_BIGM_CU],
            extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_include_paths=[inc],
            extra_ldflags=["-lcublasLt"],
            no_implicit_headers=True,
            verbose=False,
        )
        print(f"[proj bigm] load_inline build: {time.perf_counter() - t0:.1f} s", flush=True)
    return _bigm_EXT


# (layer) -> ((m_lo, m_hi, cuBLASLt config), ...): config = (algo, tile, stages, splitK, reduction, swizzle, custom,
# inner shape, cluster shape), cuBLASLt enum values; chosen on H200 (dense sweeps, graph replay + cold
# L2): every m of a window at least as fast as the default heuristic (F.linear / SGLang's dispatch), most much faster.
# "linear": plain F.linear (cuBLAS default heuristic, SGLang's kernel) where the base path is slower than SGLang.
_BIGM_PINS = {
    'pooler': (
        (33, 64, (66, 124, 35, 1, 0, 0, 0, 0, 4)),
        (65, 72, (66, 134, 35, 1, 0, 0, 0, 0, 7)),
        (80, 109, (66, 134, 35, 1, 0, 0, 0, 0, 7)),
        (110, 128, (66, 124, 35, 1, 0, 0, 0, 0, 4)),
        (161, 192, (66, 18, 35, 1, 0, 0, 0, 0, 2)),
        (207, 256, (66, 18, 35, 1, 0, 0, 0, 0, 2)),
        (257, 264, (66, 401, 35, 1, 0, 0, 1, 0, 4)),
        (265, 271, (66, 405, 35, 2, 2, 0, 3, 0, 5)),
        (272, 279, (66, 399, 35, 1, 0, 0, 3, 0, 5)),
        (281, 288, (66, 399, 35, 1, 0, 0, 3, 0, 5)),
        (322, 325, (66, 165, 35, 1, 0, 0, 0, 0, 4)),
        (333, 333, (66, 165, 35, 1, 0, 0, 0, 0, 4)),
        (335, 336, (66, 165, 35, 1, 0, 0, 0, 0, 4)),
        (352, 352, (66, 165, 35, 1, 0, 0, 0, 0, 4)),
        (353, 353, (66, 28, 35, 1, 0, 0, 0, 0, 2)),
        (354, 359, (66, 165, 35, 1, 0, 0, 0, 0, 4)),
        (360, 367, (66, 28, 35, 1, 0, 0, 0, 0, 2)),
        (369, 375, (66, 28, 35, 1, 0, 0, 0, 0, 2)),
        (377, 384, (66, 28, 35, 1, 0, 0, 0, 0, 2)),
        (416, 420, (66, 21, 35, 1, 0, 0, 0, 0, 3)),
        (421, 423, (66, 20, 35, 1, 0, 0, 0, 0, 3)),
        (425, 431, (66, 20, 35, 1, 0, 0, 0, 0, 3)),
    ),
    'qkv_gate': (
        (304, 304, (66, 18, 35, 1, 0, 0, 0, 0, 3)),
        (313, 320, (66, 18, 35, 1, 0, 0, 0, 0, 3)),
        (352, 352, (66, 17, 35, 1, 0, 0, 0, 0, 4)),
        (368, 368, (66, 18, 35, 1, 0, 0, 0, 0, 3)),
        (384, 384, (66, 18, 35, 1, 0, 0, 0, 0, 3)),
        (385, 395, (66, 28, 35, 1, 0, 0, 0, 0, 4)),
        (396, 401, (66, 135, 35, 1, 0, 0, 2, 0, 9)),
        (402, 403, (66, 28, 35, 1, 0, 0, 0, 0, 4)),
        (404, 407, (66, 135, 35, 1, 0, 0, 2, 0, 9)),
        (409, 409, (66, 135, 35, 1, 0, 0, 2, 0, 9)),
        (410, 413, (66, 28, 35, 1, 0, 0, 0, 0, 4)),
        (414, 416, (66, 18, 35, 1, 0, 0, 0, 0, 2)),
        (417, 419, (66, 28, 35, 1, 0, 0, 0, 0, 4)),
        (420, 448, (66, 18, 35, 1, 0, 0, 0, 0, 2)),
        (481, 495, (66, 135, 35, 1, 0, 0, 2, 0, 9)),
        (497, 504, (66, 135, 35, 1, 0, 0, 2, 0, 9)),
        (513, 560, (66, 28, 35, 1, 0, 0, 0, 0, 4)),
        (676, 704, (66, 17, 35, 1, 0, 0, 0, 0, 4)),
        (720, 720, (66, 17, 35, 1, 0, 0, 0, 0, 4)),
        (736, 736, (66, 17, 35, 1, 0, 0, 0, 0, 4)),
        (816, 816, (66, 18, 35, 1, 0, 0, 0, 0, 2)),
    ),
    'unpooler': (
        (33, 48, 'linear'),
        (129, 130, (66, 399, 35, 1, 0, 0, 3, 0, 5)),
        (144, 147, (66, 400, 35, 1, 0, 0, 3, 0, 5)),
        (149, 151, (66, 400, 35, 1, 0, 0, 3, 0, 5)),
        (176, 176, (66, 33, 35, 1, 0, 0, 3, 0, 5)),
        (192, 192, (66, 33, 35, 1, 0, 0, 3, 0, 5)),
        (208, 208, (66, 403, 35, 1, 0, 0, 3, 0, 5)),
        (224, 224, (66, 403, 35, 1, 0, 0, 3, 0, 5)),
        (800, 800, (66, 405, 35, 1, 0, 0, 1, 0, 3)),
        (832, 832, (66, 406, 35, 1, 0, 0, 1, 0, 3)),
        (896, 896, (66, 407, 35, 1, 0, 0, 1, 0, 3)),
    ),
    'o': (
        (112, 128, (66, 18, 35, 1, 0, 0, 0, 0, 2)),
        (145, 149, (66, 400, 35, 1, 0, 0, 3, 0, 5)),
        (177, 180, (66, 33, 35, 1, 0, 0, 3, 0, 5)),
        (498, 501, (66, 20, 35, 1, 0, 0, 0, 0, 2)),
        (536, 544, (66, 405, 35, 1, 0, 0, 3, 0, 5)),
        (548, 566, (66, 406, 35, 1, 0, 0, 1, 0, 3)),
        (568, 576, (66, 406, 35, 1, 0, 0, 1, 0, 3)),
        (582, 595, (66, 407, 35, 1, 0, 0, 1, 0, 3)),
        (597, 604, (66, 407, 35, 1, 0, 0, 1, 0, 3)),
        (608, 608, (66, 407, 35, 1, 0, 0, 1, 0, 3)),
        (610, 611, (66, 29, 35, 1, 0, 0, 1, 0, 3)),
        (617, 619, (66, 29, 35, 1, 0, 0, 1, 0, 3)),
        (633, 640, (66, 29, 35, 1, 0, 0, 1, 0, 3)),
        (800, 800, (66, 405, 35, 1, 0, 0, 1, 0, 3)),
        (832, 832, (66, 406, 35, 1, 0, 0, 1, 0, 3)),
        (896, 896, (66, 407, 35, 1, 0, 0, 1, 0, 3)),
    ),
}
_BIGM_LAYER_NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
_BIGM_WS_BYTES = 32 << 20


def _bigm_pin(layer, m):
    for lo, hi, cfg in _BIGM_PINS.get(layer, ()):
        if lo <= m <= hi:
            return cfg
    return None


def _bigm_rt_cfg(m):
    """(TM, S) of the router kernel at m tokens: TM-token tiles (64 up to 256 tokens, then 128), 4 n-tiles of 64
    outputs, S K-splits so that 4 * m_tiles * S <= 128 CTAs (one wave, co-resident). None above 1024 tokens."""
    if m < 33 or m > 1024:
        return None
    tm = 64 if m <= 256 else 128
    mt = (m + tm - 1) // tm
    return tm, max(1, 128 // (4 * mt))


# qkv_gate on the owner-gather split-K kernel (bigm_og) inside this m window: (m_lo, m_hi, S, helper k-blocks)
_BIGM_OG = {"qkv_gate": (33, 128, 3, 40)}


def _bigm_pack_og(w):
    """w [N, K] bf16 -> [N/64][K/64][64 rows][64]: every 128-byte row 16-byte-chunk swizzled (chunk c of row r stored at
    c ^ (r % 8)), the smem image of a 128B-swizzle TMA box, one contiguous 8 KB unit per (row tile, k-block). A
    permutation of the values (lossless; checked by unpacking in _bigm_prepare)."""
    n, k = w.shape
    nt, kb = n // 64, k // 64
    v = w.view(nt, 64, kb, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device).view(64, 1)
    p = torch.arange(8, device=w.device).view(1, 8)
    idx = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(nt, kb, 64, 8, 8)
    return torch.gather(v, 3, idx).contiguous()


def _bigm_pack_rt(hi, lo):
    """hi, lo [256, 8192] bf16 -> [4 n-tiles][128 k-blocks][2 planes][64 rows][64]: every 128-byte row 16-byte-chunk
    swizzled (chunk c of row r stored at c ^ (r % 8)), the exact smem image of a 128B-swizzle TMA box, one contiguous
    16 KB unit per (n-tile, k-block). A permutation of the values (lossless)."""
    def one(w):
        n, k = w.shape
        nt, kb = n // 64, k // 64
        v = w.view(nt, 64, kb, 8, 8).permute(0, 2, 1, 3, 4)
        r = torch.arange(64, device=w.device).view(64, 1)
        p = torch.arange(8, device=w.device).view(1, 8)
        idx = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(nt, kb, 64, 8, 8)
        return torch.gather(v, 3, idx)
    return torch.stack([one(hi), one(lo)], dim=2).contiguous()


def _bigm_prepare(st):
    """The bigm block's part of prepare(): build, pack the router's BF16 hi | lo planes (the allowed pair; the pack is a
    permutation, checked by unpacking), allocate the cuBLASLt workspace, plan every pinned config and warm up every
    kernel variant this block can reach. State in st["bigm"]."""
    ext = _bigm_build()
    dev = st["router"].device
    w_router = st["router"]
    hi = w_router.to(torch.bfloat16)
    lo = (w_router - hi.float()).to(torch.bfloat16)
    if not float(((hi.float() + lo.float()) - w_router).abs().max()) <= float(w_router.abs().max()) * 2.0 ** -15:
        print("[proj bigm] router hi + lo pair above 2^-15 of max |w| (subnormal-range weights)", flush=True)
    wpk = _bigm_pack_rt(hi, lo)
    # unpack check (lossless permutation)
    r = torch.arange(64, device=dev).view(64, 1)
    p = torch.arange(8, device=dev).view(1, 8)
    inv = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(4, 128, 64, 8, 8)
    for i, w in enumerate((hi, lo)):
        u = torch.empty_like(wpk[:, :, i].reshape(4, 128, 64, 8, 8))
        u.scatter_(3, inv, wpk[:, :, i].reshape(4, 128, 64, 8, 8))
        assert torch.equal(u.permute(0, 2, 1, 3, 4).reshape(256, 8192), w), "bigm router pack is not a permutation"
    # router zeroing protocol counters: one block of 256 per m (m <= 1024), zero at the start, never reset
    b = {"wpk": wpk, "ws": torch.empty(_BIGM_WS_BYTES, dtype=torch.uint8, device=dev),
         "ctr": torch.zeros(1025 * 256, dtype=torch.int32, device=dev)}
    st["bigm"] = b
    # qkv_gate for the owner-gather kernel: packed copy (a permutation, checked by unpacking), FP32 partial workspace
    # (36 row tiles x 2 (S-1) halves of 16 KB, rewritten before it is read in every call) and the per-tile counters
    # (zero at the start; every call's owner resets its counter to 0 after reading the helpers' partials)
    for layer, (lo_m, hi_m, s_og, kbh) in _BIGM_OG.items():
        w = st[layer]
        n, k = w.shape
        wog = _bigm_pack_og(w)
        r = torch.arange(64, device=dev).view(64, 1)
        p = torch.arange(8, device=dev).view(1, 8)
        inv = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(n // 64, k // 64, 64, 8, 8)
        u = torch.empty_like(wog)
        u.scatter_(3, inv, wog)
        assert torch.equal(u.permute(0, 2, 1, 3, 4).reshape(n, k), w), "bigm og pack is not a permutation"
        del u
        b["og_w_" + layer] = wog
        b["og_ws_" + layer] = torch.empty((n // 64) * 2 * (s_og - 1) * 4096, dtype=torch.float32, device=dev)
        b["og_cnt_" + layer] = torch.zeros(max(64, n // 64), dtype=torch.int32, device=dev)
    b["pin_bad"] = set()   # (layer, cfg) of pinned windows whose config failed to plan: the base path serves them
    for layer, wins in _BIGM_PINS.items():
        n, k = _BIGM_LAYER_NK[layer]
        for lo_m, hi_m, cfg in wins:
            if cfg == "linear":
                continue
            for m in range(lo_m, hi_m + 1):   # host-only plans for every m of the window
                rc = ext.lt_plan(m, n, k, list(cfg))
                if not 0 <= rc <= _BIGM_WS_BYTES:
                    print(f"[proj bigm] cuBLASLt pin dropped: {layer} m {lo_m}..{hi_m} (plan rc {rc})", flush=True)
                    b["pin_bad"].add((layer, cfg))
                    break
    # warm-up (module loads, smem attributes, cuBLAS kernel images): one eager call per reachable variant; inputs from
    # a local generator (prepare does not consume the global RNG)
    gw = torch.Generator(device=dev).manual_seed(4321)
    for m in sorted({33, 64, 65, 128, 129, 192, 256, 257, 384, 512, 1000}):
        x = torch.randn(m, 8192, device=dev, generator=gw).to(torch.bfloat16)
        _bigm_run({"x": x, "config": {"m": m, "n": 256, "k": 8192, "layer": "router"}}, st)
    # every pinned window at its two ends: warm-up, then a check against FP64 (256 random W rows) and one-hot probe
    # rows that must reproduce W's column exactly; a failing window's config is dropped (the base path serves it)
    for layer, wins in _BIGM_PINS.items():
        n, k = _BIGM_LAYER_NK[layer]
        w = st[layer]
        rows = torch.randperm(n, generator=gw, device=dev)[:256]
        w_sub = w[rows].double()
        for lo_m, hi_m, cfg in wins:
            if cfg == "linear" or (layer, cfg) in b["pin_bad"]:
                continue
            for m in sorted({lo_m, hi_m}):
                x = torch.randn(m, k, device=dev, generator=gw).to(torch.bfloat16)
                npr = min(8, m)
                cols = torch.randint(0, k, (npr,), generator=gw, device=dev)
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = ext.lt_mm(x.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k, list(cfg), b["ws"].data_ptr(),
                               _BIGM_WS_BYTES, torch.cuda.current_stream(dev).cuda_stream)
                ok = rc == 0
                if ok:
                    ref = x.double() @ w_sub.t()
                    e_ref = float((out[:, rows].double() - ref).norm() / ref.norm().clamp(min=1e-30))
                    pe = float((out[:npr].float() - w[:, cols].t().float()).abs().max())
                    ok = e_ref <= 4e-3 and pe == 0.0 and bool(torch.isfinite(out).all().item())
                if not ok:
                    print(f"[proj bigm] cuBLASLt pin dropped: {layer} m {lo_m}..{hi_m} (check at m {m}, rc {rc})",
                          flush=True)
                    b["pin_bad"].add((layer, cfg))
                    break
        del w_sub, rows
    for layer, (lo_m, hi_m, s_og, kbh) in _BIGM_OG.items():
        n, k = _BIGM_LAYER_NK[layer]
        for m in sorted({lo_m, hi_m}):
            x = torch.randn(m, k, device=dev, generator=gw).to(torch.bfloat16)
            _bigm_run({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, st)
    torch.cuda.synchronize()


def _bigm_run(data, state):
    """m >= 33: the router on the split-K hi|lo wgmma kernel; qkv_gate in _BIGM_OG's window on the owner-gather
    kernel; BF16 layers on a pinned cuBLASLt config inside its m window. None where this block has nothing
    better (the base path runs)."""
    x = data["x"]
    layer = data["config"]["layer"]
    m = x.shape[0]
    b = state.get("bigm")
    if b is None or m <= 32:
        return None
    if layer == "router":
        cfg = _bigm_rt_cfg(m)
        if cfg is None:
            return None
        x = x.contiguous()
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        rc = _bigm_EXT.rt_launch(x.data_ptr(), b["wpk"].data_ptr(), out.data_ptr(), m, cfg[0], cfg[1],
                                 b["ctr"].data_ptr(), torch.cuda.current_stream(x.device).cuda_stream)
        if rc != 0:
            raise RuntimeError(f"bigm router launch failed: {rc}")
        return out
    if m <= 64:   # m 33..64: block quad32's 64-token instances where its finish checked the cell
        _r = _quad32_run(data, state)
        if _r is not None:
            return _r
    og = _BIGM_OG.get(layer)
    if og is not None and og[0] <= m <= og[1]:
        n, k = _BIGM_LAYER_NK[layer]
        x = x.contiguous()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        rc = _bigm_EXT.og_launch(x.data_ptr(), b["og_w_" + layer].data_ptr(), out.data_ptr(),
                                 b["og_ws_" + layer].data_ptr(), b["og_cnt_" + layer].data_ptr(), m, n, k, og[2], og[3],
                                 torch.cuda.current_stream(x.device).cuda_stream)
        if rc != 0:
            raise RuntimeError(f"bigm og launch failed: {rc} ({layer}, m {m})")
        return out
    cfg = _bigm_pin(layer, m)
    if cfg is None or (layer, cfg) in b.get("pin_bad", ()):
        return None
    n, k = _BIGM_LAYER_NK[layer]
    x = x.contiguous()
    w = state[layer]
    if cfg == "linear":
        return F.linear(x, w)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = _bigm_EXT.lt_mm(x.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k, list(cfg), b["ws"].data_ptr(),
                         _BIGM_WS_BYTES, torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"bigm cuBLASLt matmul failed: {rc} ({layer}, m {m}, {cfg})")
    return out


# ============================================================================================================
# block m32b (16 < m <= 32): swap-AB wgmma m64n32k16 weight streams on the lossless 12-bit weight code.
# A CTA owns one 64-row tile of W and a K range. Per 64-k block it receives the W unit (6 KB: sign | 3-bit exponent
# offset nibbles + low bytes, in the RS-wgmma A-fragment order) and the x tile [m tokens x 64 k] by a 2-D TMA box
# (128B swizzle); a ring stage holds 2 consecutive k-blocks (one bulk copy of the 2 adjacent W units + 2 x boxes).
# Two consumer warpgroups take alternate stages: read the code from smem, decode to BF16 A fragments in registers, 8 x RS-wgmma
# (B = the x tiles from smem), FP32 accumulators. One producer thread. Out-of-window weights (~1.4e-4 of them) are
# exact records (row, k, w bits) in a per-unit table fetched once per CTA; an exception warp applies w x - dec x for
# them from each stage's smem x tiles (FP32) and releases every stage after it has read it. K split over S CTAs per row tile (S > 1) as one thread-block
# cluster: the helpers push their FP32 partials into the owner's smem by st.async; the owner adds, converts to BF16
# and stores. Every global name starts with _m32b_; the extension is proj_m32b*; C++ in namespace m32b; state in
# st["m32b"].
import threading as _m32b_threading

_m32b_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace m32b {
#define M32B_DEVI __device__ __forceinline__

M32B_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
M32B_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
M32B_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
M32B_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
M32B_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
M32B_DEVI void mbar_poll(uint64_t* bar, uint32_t parity) {
  const uint32_t a = smem_u32(bar);
  while (true) {
    uint32_t done;
    asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
    if (done) break;
    __nanosleep(20);
  }
}
M32B_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
M32B_DEVI void bulk_g2s_nh(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
M32B_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  (void)pol;   // x boxes carry no L2 cache hint
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
M32B_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
M32B_DEVI uint64_t pol_xn() { return 0; }   // unused: the x boxes carry no L2 cache hint
M32B_DEVI uint64_t desc_sw128(uint32_t a) {
  return ((uint64_t)((a & 0x3FFFF) >> 4)) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
M32B_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
M32B_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> M32B_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
M32B_DEVI void fence_f(float (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
M32B_DEVI uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
M32B_DEVI void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
M32B_DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
M32B_DEVI void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
M32B_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
M32B_DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
M32B_DEVI uint32_t lds16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
  return (uint32_t)v;
}
M32B_DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// 12-bit code -> A fragment (8 BF16): lo0 / lo1 = low bytes of elements 0-3 / 4-7, n byte i = nib(e_i) | nib(e_{i+4}) << 4,
// nib = sign << 3 | (hi7 - base); element e = (hk, h, e1): row g + 8 h, k 2 t + 8 hk + e1 -> a[0..3] = (e0 e1)(e2 e3)(e4 e5)(e6 e7)
M32B_DEVI void dec8(uint32_t lo0, uint32_t lo1, uint32_t n, uint32_t base4, uint32_t (&a)[4]) {
  const uint32_t h0 = ((n & 0x07070707u) + base4) | ((n << 4) & 0x80808080u);
  const uint32_t h1 = (((n >> 4) & 0x07070707u) + base4) | (n & 0x80808080u);
  a[0] = prmt(lo0, h0, 0x5140u);
  a[1] = prmt(lo0, h0, 0x7362u);
  a[2] = prmt(lo1, h1, 0x5140u);
  a[3] = prmt(lo1, h1, 0x7362u);
}
M32B_DEVI void mma_rs(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
M32B_DEVI uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

constexpr int UB = 6144;              // 12-bit W unit: 64 rows x 64 k (low bytes 4096 B, nibbles 2048 B)
constexpr int XB = 32 * 128;          // x tile in smem: 32 token rows x 64 k (the box writes m rows), 1024-aligned
constexpr int KS = 2;                 // k-blocks per ring stage
constexpr int SW = KS * UB;           // W part of a stage (KS adjacent units, one bulk copy), 1024-aligned
constexpr int SSTAGE = KS * (UB + XB);  // stage s at s * SSTAGE: [KS W units][KS x tiles]
constexpr int HALFB = 2 * 128 * 16;   // one warpgroup's 16-token half in fragment order: [2 q][128 thr] float4
constexpr int OROW = 144;             // BF16 output staging row stride (bytes)
constexpr int TBLMAX = 128;           // k-blocks per CTA covered by the record table (32 B each)
constexpr int CROW = 65;              // exception corrections [32 tokens][CROW] floats

template <int S, int ST>
struct Lay {
  static constexpr int XCH = ST * SSTAGE;                      // 2 x HALFB: warpgroup half exchange
  static constexpr int OT = XCH + 2 * HALFB;                   // 2 x 16 tokens x OROW
  static constexpr int GB = OT + 2 * 16 * OROW;                // 2 (S - 1) helper halves (owner)
  static constexpr int TBL = GB + 2 * (S - 1) * HALFB;         // record table [k-block][count, 7 records]
  static constexpr int CORR = TBL + TBLMAX * 32;               // exception corrections
  static constexpr int BAR = CORR + 32 * CROW * 4;
  static constexpr int TOTAL = BAR + (2 * ST + 2) * 8;
};

// one stage (KS k-blocks) of a consumer warpgroup; the warpgroup's previous stage (is - 2) is released at the end.
template <int ST>
M32B_DEVI void step(int is, uint32_t sbase, uint64_t* full, uint64_t* empty, float (&acc)[16], uint32_t (&a)[KS * 4][4],
              uint32_t (&ao)[KS * 4][4], int w4, int lane, uint32_t base4) {
  const int s = is % ST;
  mbar_wait(&full[s], (uint32_t)((is / ST) & 1));
  const uint32_t sa = sbase + s * SSTAGE;
#pragma unroll
  for (int u = 0; u < KS; ++u) {
    const uint32_t wa = sa + u * UB;
    const uint4 l0 = lds128(wa + ((w4 * 2 + 0) * 32 + lane) * 16);
    const uint4 l1 = lds128(wa + ((w4 * 2 + 1) * 32 + lane) * 16);
    const uint4 nn = lds128(wa + 4096 + (w4 * 32 + lane) * 16);
    dec8(l0.x, l0.y, nn.x, base4, a[4 * u + 0]);
    dec8(l0.z, l0.w, nn.y, base4, a[4 * u + 1]);
    dec8(l1.x, l1.y, nn.z, base4, a[4 * u + 2]);
    dec8(l1.z, l1.w, nn.w, base4, a[4 * u + 3]);
  }
#pragma unroll
  for (int i = 0; i < KS * 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  fence_f(acc);
  wg_fence();
#pragma unroll
  for (int u = 0; u < KS; ++u) {
    const uint64_t dx = desc_sw128(sa + SW + u * XB);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma_rs(acc, a[4 * u + kk], dx + 2 * kk);
  }
  wg_commit();
  wg_wait<1>();
  fence_f(acc);
#pragma unroll
  for (int i = 0; i < KS * 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(ao[i][j]) :: "memory");   // the group that read ao is complete
  if (is >= 2 && lane == 0) mbar_arrive(&empty[(is - 2) % ST]);
}

// grid = NT * S CTAs; S > 1: clusters of the S K-splits of a row tile (rank S-1 = owner). 320 threads: warpgroups 0-1
// consume alternate stages, warp 8 lane 0 produces, warp 9 applies the out-of-window records and then releases each
// stage (empty count 4 consumer warps + 1). PRO 0: stage 0 is issued before the other barriers are initialised;
// PRO 1: all barriers first, the first ring after the block barrier.
// SM 1: the W stages are stored grid stage-major (all CTAs' stage is adjacent: [KBH / KS][NT * S][KS units], then the
// owner's extra stages [..][NT][KS units]; S = 1: [KB / KS][NT][KS units]); SM 0: per CTA ([NT][KB] units).
template <int S, int ST, int PRO, int SM>
__global__ void __launch_bounds__(320, 1)
wgk(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, const uint8_t* __restrict__ tbl,
    __nv_bfloat16* __restrict__ out, int M, int N, int NT, int KB, int KBH, uint32_t base4) {
  static_assert(ST % 2 == 0 && ST >= 4, "alternating warpgroups need an even ring of >= 4 stages");
  using L = Lay<S, ST>;
  constexpr bool CLU = S > 1;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* pbar = empty + ST;
  uint64_t* tbar = pbar + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = CLU ? (int)blockIdx.x % S : 0;
  const int nt = CLU ? (int)blockIdx.x / S : (int)blockIdx.x;
  const bool owner = split == S - 1;
  const int kb0 = split * KBH;
  const int nkb = owner ? KB - kb0 : KBH;   // a multiple of KS (checked on the host)
  const int nst = nkb / KS;
  const int nfirst = nst < ST ? nst : ST;
  const uint32_t STB = (uint32_t)(KS * (UB + M * 128));
  const int ncom = (S > 1 ? KBH : KB) / KS;
  auto wsrc = [&](int is) -> const uint8_t* {
    if constexpr (SM != 0) {
      if (is < ncom) return wpk + ((size_t)is * (NT * S) + blockIdx.x) * SW;
      return wpk + (size_t)ncom * (NT * S) * SW + ((size_t)(is - ncom) * NT + nt) * SW;
    } else {
      return wpk + ((size_t)nt * KB + kb0) * UB + (size_t)is * SW;
    }
  };
  if (tid == 256) {   // producer: barriers (init loops unrolled), stage 0, the record table
    if constexpr (PRO == 0) {
      mbar_init(&full[0], 1);
      mbar_init(tbar, 1);
      mbar_init(pbar, 1);
    } else {
#pragma unroll
      for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 5); }
      mbar_init(pbar, 1);
      mbar_init(tbar, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (CLU) {
      if (owner) mbar_expect_tx(pbar, (uint32_t)(2 * (S - 1) * HALFB));   // armed before the cluster barrier
    }
    const uint64_t pw = pol_first(), px = pol_xn();
    if constexpr (PRO == 0) {
      mbar_expect_tx(&full[0], STB);
      bulk_g2s(smem, wsrc(0), SW, &full[0], pw);
#pragma unroll
      for (int u = 0; u < KS; ++u) tma_2d(smem + SW + u * XB, &tmx, (kb0 + u) * 64, 0, &full[0], px);
    }
    {
      const uint32_t tb = (uint32_t)(nkb < TBLMAX ? nkb : TBLMAX) * 32u;
      mbar_expect_tx(tbar, tb);
      bulk_g2s_nh(smem + L::TBL, tbl + ((size_t)nt * KB + kb0) * 32, tb, tbar);
    }
    if constexpr (PRO == 0) {
#pragma unroll
      for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 5);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  __syncthreads();
  if constexpr (CLU) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pw = pol_first(), px = pol_xn();
#pragma unroll 1
      for (int is = (PRO == 0 ? 1 : 0); is < nfirst; ++is) {
        mbar_expect_tx(&full[is], STB);
        bulk_g2s(smem + is * SSTAGE, wsrc(is), SW, &full[is], pw);
#pragma unroll
        for (int u = 0; u < KS; ++u)
          tma_2d(smem + is * SSTAGE + SW + u * XB, &tmx, (kb0 + is * KS + u) * 64, 0, &full[is], px);
      }
#pragma unroll 1
      for (int is = nfirst; is < nst; ++is) {
        const int s = is % ST;
        mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
        mbar_expect_tx(&full[s], STB);
        bulk_g2s(smem + s * SSTAGE, wsrc(is), SW, &full[s], pw);
#pragma unroll
        for (int u = 0; u < KS; ++u)
          tma_2d(smem + s * SSTAGE + SW + u * XB, &tmx, (kb0 + is * KS + u) * 64, 0, &full[s], px);
      }
    }
    return;
  }
  if (warp == 9) {   // exception warp: lane = token; corr[tok][row] += w x - dec x from each stage's swizzled x tiles,
                     // waits for every stage in order (a parity wait must never run a phase ahead), releases each
    float* corr = reinterpret_cast<float*>(smem + L::CORR);
#pragma unroll 4
    for (int r = 0; r < 64; ++r) corr[lane * CROW + r] = 0.f;
    const float decf = __uint_as_float((base4 & 0xFFu) << 24);
    const uint32_t tbl_s = sbase + L::TBL;
    const uint32_t sw = (uint32_t)lane & 7u;
    mbar_wait(tbar, 0);
#pragma unroll 1
    for (int is = 0; is < nst; ++is) {
      const int s = is % ST;
      uint32_t ne[KS];
#pragma unroll
      for (int u = 0; u < KS; ++u) ne[u] = lds32(tbl_s + (is * KS + u) * 32);
      mbar_poll(&full[s], (uint32_t)((is / ST) & 1));
#pragma unroll
      for (int u = 0; u < KS; ++u) {
        if (ne[u] == 0u) continue;
        const uint32_t trec = tbl_s + (is * KS + u) * 32;
        const uint32_t xa = sbase + s * SSTAGE + SW + u * XB + (uint32_t)lane * 128u;
#pragma unroll 1
        for (uint32_t i = 0; i < ne[u]; ++i) {
          const uint32_t r = lds32(trec + 4 + 4 * i);
          const uint32_t row = r >> 22, kk = (r >> 16) & 63u;
          const float xv = __uint_as_float(lds16(xa + ((((kk >> 3) ^ sw) << 4) | ((kk & 7u) << 1))) << 16);
          const float wv = __uint_as_float(r << 16);
          corr[lane * CROW + row] += fmaf(-decf, xv, wv * xv);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    __syncwarp();
    bar_arrive(4, 288);
    return;
  }
  // consumers: warpgroup wg takes stages wg, wg + 2, ...
  const int wg = tid >> 7, t = tid & 127, w4 = t >> 5;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  uint32_t A0[KS * 4][4], A1[KS * 4][4];
#pragma unroll
  for (int i = 0; i < KS * 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) { A0[i][j] = 0u; A1[i][j] = 0u; }
  int is = wg;
#pragma unroll 1
  for (; is + 2 < nst; is += 4) {
    step<ST>(is, sbase, full, empty, acc, A0, A1, w4, lane, base4);
    step<ST>(is + 2, sbase, full, empty, acc, A1, A0, w4, lane, base4);
  }
  if (is < nst) step<ST>(is, sbase, full, empty, acc, A0, A1, w4, lane, base4);
  wg_wait<0>();
  fence_f(acc);
  // warpgroup halves: WG0 finalizes tokens 0..15 (acc[0..7]), WG1 tokens 16..31 (acc[8..15])
  // (compile-time accumulator indices only: a runtime offset into acc[] would put it in local memory)
  float4* XC = reinterpret_cast<float4*>(smem + L::XCH);
  float v[8];
  if (wg == 0) {
#pragma unroll
    for (int q = 0; q < 2; ++q) XC[(0 * 2 + q) * 128 + t] = make_float4(acc[8 + 4 * q], acc[9 + 4 * q], acc[10 + 4 * q], acc[11 + 4 * q]);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = acc[i];
  } else {
#pragma unroll
    for (int q = 0; q < 2; ++q) XC[(1 * 2 + q) * 128 + t] = make_float4(acc[4 * q], acc[1 + 4 * q], acc[2 + 4 * q], acc[3 + 4 * q]);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = acc[8 + i];
  }
  bar_sync(1, 256);
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const float4 p = XC[((1 - wg) * 2 + q) * 128 + t];
    v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
  }
  {   // the exception warp's corrections (it arrives on named barrier 4 when done)
    bar_sync(4, 288);
    const int g = lane >> 2, tq = lane & 3;
    const float* C = reinterpret_cast<const float*>(smem + L::CORR);
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = 16 * w4 + g + 8 * (i >> 1);
        const int tok = 16 * wg + 8 * q + 2 * tq + (i & 1);
        v[4 * q + i] += C[tok * CROW + row];
      }
  }
  if constexpr (CLU) {
    if (!owner) {   // helper: push the FP32 half into the owner's GB slot 2 split + wg (DSMEM), completing its pbar
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      const uint32_t la = smem_u32(smem + L::GB + (2 * split + wg) * HALFB) + (uint32_t)t * 16u;
      const uint32_t ra = mapa(la, (uint32_t)(S - 1));
      const uint32_t rb = mapa(smem_u32(pbar), (uint32_t)(S - 1));
      st_async4(ra, v[0], v[1], v[2], v[3], rb);
      st_async4(ra + 2048u, v[4], v[5], v[6], v[7], rb);
      return;
    }
    mbar_wait(pbar, 0);
#pragma unroll
    for (int h = 0; h < S - 1; ++h) {
      const float4* P = reinterpret_cast<const float4*>(smem + L::GB + (2 * h + wg) * HALFB);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float4 p = P[q * 128 + t];
        v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
      }
    }
  }
  uint8_t* OT = smem + L::OT + wg * (16 * OROW);
  {
    const int mi = lane >> 3, rr = lane & 7;
    const int jj = mi >> 1, hh = mi & 1;
    const uint32_t addr = smem_u32(OT + (8 * jj + rr) * OROW + (16 * w4 + 8 * hh) * 2);
    const uint32_t r0 = pack_bf2(v[0], v[1]);
    const uint32_t r1 = pack_bf2(v[2], v[3]);
    const uint32_t r2 = pack_bf2(v[4], v[5]);
    const uint32_t r3 = pack_bf2(v[6], v[7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
  bar_sync(2 + wg, 128);
  {
    const int r = t >> 3, c = t & 7;
    const int tok = 16 * wg + r;
    if (tok < M) {
      const uint4 val = *reinterpret_cast<const uint4*>(OT + r * OROW + c * 16);
      *reinterpret_cast<uint4*>(out + (size_t)tok * N + nt * 64 + c * 8) = val;
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

template <int S, int ST>
static int smem_bytes() { return Lay<S, ST>::TOTAL + 1024; }

template <int S, int ST, int PRO, int SM>
static int launch_t(const CUtensorMap& map, const void* wpk, const void* tbl, void* out, int M, int N, int K, int KBH,
                    uint32_t base4, cudaStream_t st) {
  const int smem = smem_bytes<S, ST>();
  const int NT = N / 64, KB = K / 64;
  if (S == 1) KBH = KB;
  const int nown = KB - (S - 1) * KBH;
  if (KBH < 1 || nown < 1 || KBH > TBLMAX || nown > TBLMAX || NT * S > 132) return -5;
  if ((S > 1 && KBH % KS) || nown % KS) return -8;
  auto k = wgk<S, ST, PRO, SM>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  const uint8_t* W = reinterpret_cast<const uint8_t*>(wpk);
  const uint8_t* T = reinterpret_cast<const uint8_t*>(tbl);
  __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(NT * S));
    cfg.blockDim = dim3(320);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, map, W, T, O, M, N, NT, KB, KBH, base4);
    return e == cudaSuccess ? 0 : (int)e;
  } else {
    k<<<NT, 320, smem, st>>>(map, W, T, O, M, N, NT, KB, KBH, base4);
    return (int)cudaGetLastError();
  }
}

template <int S, int ST, int PRO, int SM>
static int resident_t() {   // S = 1: CTAs per SM; S > 1: 1000 + co-resident clusters of S CTAs
  const int smem = smem_bytes<S, ST>();
  auto k = wgk<S, ST, PRO, SM>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(132u / S * S);
    cfg.blockDim = dim3(320);
    cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int nc = 0;
    if (cudaOccupancyMaxActiveClusters(&nc, k, &cfg) != cudaSuccess) return -4;
    return 1000 + nc;
  } else {
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 320, smem) != cudaSuccess) return -4;
    return nb;
  }
}

#define M32B_IDS(X) @IDS@

int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int KBH, int64_t base4,
           int64_t stream) {
  if (get_encode()) return -1;
  if (N % 64 || K % 64 || M < 1 || M > 32) return -4;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)M};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const void* W = reinterpret_cast<const void*>(wpk);
  const void* T = reinterpret_cast<const void*>(tbl);
  void* O = reinterpret_cast<void*>(out);
  switch (id) {
#define M32B_CASE(ID, S, ST, PRO, SM) case ID: return launch_t<S, ST, PRO, SM>(map, W, T, O, M, N, K, KBH, (uint32_t)base4, st);
    M32B_IDS(M32B_CASE)
#undef M32B_CASE
    default: return -2;
  }
}

int resident(int id) {
  switch (id) {
#define M32B_RES(ID, S, ST, PRO, SM) case ID: return resident_t<S, ST, PRO, SM>();
    M32B_IDS(M32B_RES)
#undef M32B_RES
    default: return -2;
  }
}
}  // namespace m32b
'''

_m32b_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace m32b {
int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int KBH, int64_t base4,
           int64_t stream);
int resident(int id);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &m32b::launch, "block m32b: swap-AB wgmma m64n32k16 12-bit weight stream");
  m.def("resident", &m32b::resident, "block m32b: CTAs per SM (S = 1) or 1000 + co-resident clusters (S > 1)");
}
'''

# instance id -> (S K-splits per row tile, ring stages of 2 k-blocks, prologue order, grid stage-major W layout);
# compiled into M32B_IDS by _m32b_build
_m32b_INST = {1: (3, 8, 0, 0), 2: (2, 8, 1, 1), 3: (1, 8, 0, 1), 4: (1, 8, 0, 1)}
# layer -> (instance id, k-blocks per helper split, even) at 16 < m <= 32 (unused for S = 1); the router keeps
# the default path.
_m32b_PLAN = {"qkv_gate": (1, 42), "pooler": (2, 62), "unpooler": (3, 0), "o": (4, 0)}
_m32b_NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
_m32b_MAX_EXC = 1 << 16       # a matrix with more 12-bit exceptions than this keeps the default path
_m32b_EXT = None
_m32b_BUILD = {}


def _m32b_build(verbose=False, name="proj_m32b"):
    global _m32b_EXT
    if _m32b_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"]
        if verbose:
            flags.append("-Xptxas=-v")
        ids = " ".join(f"X({i}, {s}, {t}, {p}, {sm})" for i, (s, t, p, sm) in sorted(_m32b_INST.items()))
        _m32b_EXT = load_inline(name=name, cpp_sources=[_m32b_CPP], cuda_sources=[_m32b_CU.replace("@IDS@", ids)],
                                 extra_cuda_cflags=flags, extra_include_paths=[inc], no_implicit_headers=True,
                                 verbose=verbose)
        _m32b_BUILD["s"] = time.perf_counter() - t0
    return _m32b_EXT


def _m32b_z12_planes(nib, lo, nt, kb):
    """(nib, lo) [N, K] (int32, values < 16 / < 256) -> 6 KB units [NT][KB][L 4096 | N 2048] bytes in the RS-wgmma
    A-fragment order: L [w 4][half 2][g 8][t 4][kk2 2][hk 2][h 2][e 2], N [w 4][g 8][t 4][kk 4][h 2][e 2] (byte =
    nib(hk 0) | nib(hk 1) << 4); row = 64 nt + 16 w + 8 h + g, k = 64 kb + 16 (2 half + kk2) + 8 hk + 2 t + e."""
    L = lo.view(nt, 4, 2, 8, kb, 2, 2, 2, 4, 2).permute(0, 4, 1, 5, 3, 8, 6, 7, 2, 9).reshape(nt, kb, 4096)
    q = nib.view(nt, 4, 2, 8, kb, 2, 2, 2, 4, 2).permute(0, 4, 1, 3, 8, 5, 6, 2, 9, 7)
    Nn = (q[..., 0] | (q[..., 1] << 4)).reshape(nt, kb, 2048)
    return torch.cat([L, Nn], dim=2).to(torch.uint8).contiguous()


def _m32b_pack_z12(w):
    """w [N, K] bf16 -> lossless 12-bit code in 6144-byte units per (64-row tile, 64-k block): sign, hi7 - base
    (3 bits, a window of 16 exponents) and the low byte of each in-window element in the RS-wgmma A-fragment order,
    plus a 32-byte record entry per unit [count, 7 records]: every out-of-window element gets code 0 (decodes to
    dec = 2^(2 base - 127)) and an exact record (row << 22 | k << 16 | w bits); the kernel adds w x - dec x. Checked
    exactly from the packed bytes: the decoded code with the records' w bits written over it reproduces every element
    of w, every record sits on an out-of-window element and the code decodes to dec there. None on any failure or more
    than 7 records in a unit (the default path then)."""
    N, K = w.shape
    nt, kb = N // 64, K // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128).cpu()
    cov = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(torch.argmax(cov).item())
    off = hi7 - base
    exc = (off < 0) | (off > 7)
    sgn = (bits >> 15) & 1
    nib = torch.where(exc, torch.zeros_like(off), (sgn << 3) | off)
    lo = torch.where(exc, torch.zeros_like(bits), bits & 0xFF)
    code = _m32b_z12_planes(nib, lo, nt, kb)
    del nib, lo, off, hi7, sgn
    idx = torch.nonzero(exc, as_tuple=False)
    rows, ks = idx[:, 0], idx[:, 1]
    n_exc = int(rows.numel())
    unit = (rows // 64) * kb + ks // 64
    cntu = torch.bincount(unit, minlength=nt * kb)
    if n_exc > _m32b_MAX_EXC or (n_exc and int(cntu.max().item()) > 7):
        print(f"[proj m32b] 12-bit code not used ({n_exc} out-of-window weights)", flush=True)
        return None
    order = torch.argsort(unit * 4096 + (rows % 64) * 64 + ks % 64)
    rows, ks, unit = rows[order], ks[order], unit[order]
    first = torch.zeros(nt * kb, dtype=torch.long, device=w.device)
    first[1:] = torch.cumsum(cntu, 0)[:-1]
    slot = torch.arange(n_exc, device=w.device) - first[unit]
    tail = torch.zeros((nt * kb, 8), dtype=torch.int32, device=w.device)
    tail[:, 0] = cntu.to(torch.int32)
    tail[unit, 1 + slot] = (((rows % 64) << 22) | ((ks % 64) << 16) | bits[rows, ks]).to(torch.int32)
    units = code.view(nt * kb, 6144).contiguous()
    tbl = tail.view(torch.uint8).view(nt * kb, 32).contiguous()
    # independent check from the packed bytes
    U = units.view(nt, kb, 6144).to(torch.int32)
    Lb = U[..., :4096].reshape(nt, kb, 4, 2, 8, 4, 2, 2, 2, 2).permute(0, 2, 8, 4, 1, 3, 6, 7, 5, 9).reshape(N, K)
    Nb = U[..., 4096:].reshape(nt, kb, 4, 8, 4, 2, 2, 2, 2)
    Nb = torch.stack([Nb & 0xF, Nb >> 4], dim=-1)
    Nb = Nb.permute(0, 2, 7, 3, 1, 5, 6, 9, 4, 8).reshape(N, K)
    dbits = (((Nb >> 3) & 1) << 15) | ((base + (Nb & 7)) << 8) | Lb
    del U, Lb, Nb
    dec_c = base << 8
    T = tbl.view(torch.int32).view(nt * kb, 8)
    tc = T[:, 0].long()
    sl = torch.arange(7, device=w.device).view(1, 7)
    valid = sl < tc.view(-1, 1)
    uu = torch.arange(nt * kb, device=w.device).view(-1, 1).expand(-1, 7)[valid]
    rec = T[:, 1:][valid].long()
    rr = (uu // kb) * 64 + (rec >> 22)
    rk = (uu % kb) * 64 + ((rec >> 16) & 63)
    ok = int(tc.sum().item()) == n_exc and bool(exc[rr, rk].all().item()) if n_exc else int(tc.sum().item()) == 0
    if ok and n_exc:
        ok = bool((dbits[rr, rk] == dec_c).all().item())
        dbits[rr, rk] = (rec & 0xFFFF).to(torch.int32)
    ok = ok and torch.equal(dbits, bits)
    if not ok:
        print("[proj m32b] 12-bit pack check failed: the default path", flush=True)
        return None
    ecols = torch.unique(ks)[:256] if n_exc else None
    return {"u": units.view(-1), "tbl": tbl.view(-1), "base": base, "n_exc": n_exc, "ecols": ecols}


def _m32b_relayout_sm(u, N, K, S, KBH, KS=2):
    """6 KB units [NT][KB] -> grid stage-major for a (NT x S)-CTA grid with KS units per stage (the kernel's SM 1 order):
    common stages [KBH / KS][NT * S][KS units], then the owner's extra stages [(KB - S KBH) / KS][NT][KS units]
    (S = 1: [KB / KS][NT][KS units]). A permutation of whole units, checked to be one."""
    NT, KB = N // 64, K // 64
    idx = torch.arange(NT * KB, device=u.device).view(NT, KB)
    if S == 1:
        order = idx.view(NT, KB // KS, KS).permute(1, 0, 2).reshape(-1)
    else:
        nc = KBH // KS
        com = torch.stack([idx[:, sp * KBH:(sp + 1) * KBH].reshape(NT, nc, KS) for sp in range(S)], dim=1)
        parts = [com.permute(2, 0, 1, 3).reshape(-1)]
        ext = idx[:, S * KBH:]
        if ext.shape[1]:
            parts.append(ext.reshape(NT, ext.shape[1] // KS, KS).permute(1, 0, 2).reshape(-1))
        order = torch.cat(parts)
    if order.numel() != NT * KB or not torch.equal(torch.sort(order).values, torch.arange(NT * KB, device=u.device)):
        return None
    return u.view(NT * KB, 6144)[order].contiguous().view(-1)


def _m32b_launch(st, layer, kid, kbh, x, out):
    b = st["m32b"]
    n, k = _m32b_NK[layer]
    pk = b["z12"][layer]
    base = pk["base"]
    return b["ext"].launch(kid, x.data_ptr(), pk["u"].data_ptr(), pk["tbl"].data_ptr(), out.data_ptr(), x.shape[0], n,
                           k, kbh, base | (base << 8) | (base << 16) | (base << 24),
                           torch.cuda.current_stream(x.device).cuda_stream)


def _m32b_prepare(st):
    """Start the block's build in a thread (overlaps the earlier builds) and pack the weights it needs."""
    b = {"plan": {}, "z12": {}, "t0": time.perf_counter()}
    st["m32b"] = b
    err = []

    def _bld():
        try:
            _m32b_build()
        except Exception as e:   # noqa: BLE001
            err.append(e)
    th = _m32b_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"], b["err"] = th, err
    for layer, (kid, kbh) in _m32b_PLAN.items():
        pk = _m32b_pack_z12(st[layer])
        if pk is not None and _m32b_INST[kid][3]:
            n, k = _m32b_NK[layer]
            S = _m32b_INST[kid][0]
            u2 = _m32b_relayout_sm(pk["u"], n, k, S, kbh if S > 1 else k // 64)
            pk = None if u2 is None else dict(pk, u=u2)
        if pk is not None:
            b["z12"][layer] = pk
    b["t_prep"] = time.perf_counter() - b["t0"]


def _m32b_finish(st):
    """Join the build, check co-residency, warm up and check every routed (layer, m) once against FP64 (random rows and
    one-nonzero probe rows on columns that hold out-of-window weights); route only the cells that pass."""
    b = st.get("m32b")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    if b["err"] or _m32b_EXT is None:
        print(f"[proj m32b] build failed ({b['err'][:1]}): the default path everywhere", flush=True)
        b["plan"] = {}
        return
    b["ext"] = _m32b_EXT
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(32)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    plan = {}
    for layer, (kid, kbh) in _m32b_PLAN.items():
        S, ST, PRO, SM = _m32b_INST[kid]
        if layer not in b["z12"]:
            continue
        n, k = _m32b_NK[layer]
        res = b["ext"].resident(kid)
        if (S > 1 and res - 1000 < n // 64) or (S == 1 and (res < 1 or n // 64 > nsm)):
            print(f"[proj m32b] {layer}: grid cannot be co-resident ({res}): the default path", flush=True)
            continue
        w = st[layer]
        ks = b["z12"][layer]["ecols"]
        cols = (ks[torch.randint(0, ks.numel(), (16,), generator=g, device=dev)] if ks is not None
                else torch.randint(0, k, (16,), generator=g, device=dev))
        good = True
        for m in range(17, 33):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            npr = max(1, m // 2)
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols[:npr]] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _m32b_launch(st, layer, kid, kbh, x, out)
            if rc != 0:
                good = False
                print(f"[proj m32b] {layer} m {m}: launch failed ({rc}): the default path", flush=True)
                break
            ref = x.double() @ w.double().t()
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            wc = w.t()[cols[:npr]].double()
            pe = float((out[:npr].double() - wc).abs().max())
            if not (err <= 4e-3 and pe <= 2.0 ** -30):
                good = False
                print(f"[proj m32b] {layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the default path",
                      flush=True)
                break
        if good:
            plan[layer] = (kid, kbh)
    torch.cuda.synchronize()
    b["plan"] = plan
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj m32b] routed {sorted(plan)}; build {_m32b_BUILD.get('s', 0.0):.1f} s, prepare "
          f"{b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _m32b_run(data, state):
    """16 < m <= 32: the block's kernel for this layer, or None (the default path runs)."""
    b = state.get("m32b") if isinstance(state, dict) else None
    if b is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    p = b["plan"].get(layer)
    if p is None:
        return None
    M, K = x.shape
    n, k = _m32b_NK[layer]
    if M < 17 or M > 32 or K != k or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _m32b_launch(state, layer, p[0], p[1], x, out)
    if rc != 0:
        raise RuntimeError(f"block m32b kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block m16 (1 <= m <= 16; today it routes qkv_gate / o at m <= 16, the pooler at m <= 8, the unpooler slice at m 5..8 and
# the router at m 2..8, every other cell returns None so the default path runs): 12-bit whole-row weight streams ("sk3";
# qkv_gate / pooler as "sk6": the same stream in a 16-warp CTA whose streaming lanes also carry the exception records). Each CTA owns 32 W rows (two 16-row tiles) x all
# of K; each streaming warp owns a K range and reads, per k32 step, ONE contiguous 1536-B chunk with three 16-B loads
# per lane (the low bytes of both tiles + both tiles' nibbles), so a step costs 3 x 16-B loads instead of 2 x 16-B +
# 2 x 8-B loads; decode to BF16 in registers, mma.sync m16n8k16 with W as the A operand and an 8-token x tile as B (x via
# L1), FP32 accumulation, one exception warp folds in the exact 12-bit exception records (an element whose single
# FP32 record would be inexact gets two exact records, -dec and w), and a short float4 epilogue writes BF16 once.
# Lossless: the 12-bit code reproduces every weight exactly (checked in prepare, no assert: any failure keeps that
# layer on the default path). The unpooler slice (rows 0..1023, m 5..8) streams its BF16 weights ("bf1": 64 CTAs x 16
# warps, the whole K range of a warp in flight at once, grid step-major blocks). qkv_gate and o at m 9..16 ("sky2"):
# the earlier m 9..16 sky streams (two-plane 12-bit ring, 16-token tile) whose exception warp loads all of its CTA's
# records into shared memory at entry, then gathers x for them.
# The router at m 2..8 ("rz", x prologue issued before the weight prologue): the
# FP32 weights as the allowed BF16 hi + lo pair on tensor cores with FP32 accumulation, K split 16 ways (8-token MMA
# tile), partials red.add'ed into the fresh FP32 output, which ONE EXTRA CTA per 16-row tile zeroes in-kernel and
# publishes with a monotonic ready counter (it issues no loads: only its zero stores precede its fence; the compute CTAs take
# a ticket and poll it with ld.acquire before their red.add; counters never reset and carry no data; the whole grid
# must be co-resident, checked in prepare). One kernel per call, no PDL, fresh output every call.
# Global names _m16_*, load_inline module proj_m16_*, C++ namespace m16, state st["m16"].
import threading as _m16_threading

_M16_CU = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace m16 {
__device__ __forceinline__ uint4 ldg_nc4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// 12-bit decode of 8 elements: lo0 / lo1 = low bytes of elements 0-3 / 4-7, n byte i = nib(e_i) | nib(e_{i+4}) << 4
// (nib = sign << 3 | (e[7:1] - base)) -> the 4 BF16x2 registers of an mma A fragment
__device__ __forceinline__ void dec8(uint32_t lo0, uint32_t lo1, uint32_t n, uint32_t base4, uint32_t (&a)[4]) {
  const uint32_t h0 = ((n & 0x07070707u) + base4) | ((n << 4) & 0x80808080u);
  const uint32_t h1 = (((n >> 4) & 0x07070707u) + base4) | (n & 0x80808080u);
  a[0] = prmt(lo0, h0, 0x5140u);
  a[1] = prmt(lo0, h0, 0x7362u);
  a[2] = prmt(lo1, h1, 0x5140u);
  a[3] = prmt(lo1, h1, 0x7362u);
}

// sk3: grid N / 32 CTAs, WK streaming warps (warp w owns k blocks [w KBW, (w + 1) KBW)) + 1 exception warp.
// W3: chunk (step j, cta c, warp w) of 96 uint4 at ((j * gridDim.x + c) * WK + w) (LAY 2) or ((c * WK + w) * KBW + j)
// (LAY 0); lane l reads uint4 l (low bytes, tile 0), 32 + l (tile 1), 64 + l (nibbles: tile 0 in .x .y, tile 1 in
// .z .w). ex_cnt [N / 32], ex_pad [N / 32][cap] = ((row_local << 16) | k, FP32 bits of the record).
template <int MT, int WK, int KBW, int D, int DX, int MINB, int LAY, int EB>
__global__ void __launch_bounds__((WK + 1) * 32, MINB)
sk3_kernel(const uint4* __restrict__ W3, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
           int M, int ldx, int ldo, uint32_t base4, const int* __restrict__ ex_cnt, const uint2* __restrict__ ex_pad,
           int cap) {
  constexpr int RT = 2, NW = WK, NT = (NW + 1) * 32;
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = 32, LDC = ROWS + 1;
  constexpr int MTOK = MT * 8, NH = 32 / MTOK;
  extern __shared__ __align__(16) float smem_m16[];
  float* red = smem_m16;
  float* corr = red + NW * EPW;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  if (warp == NW) {   // exception warp: lane = token (NH lanes per token, each a share of the records)
    float* cr = corr + lane * LDC;
#pragma unroll 4
    for (int r = 0; r < ROWS; ++r) cr[r] = 0.f;
    const int tok = lane % MTOK, half = lane / MTOK;
    const int ncnt = ex_cnt[rg];
    const bool act = tok < M;
    const uint2* ep = ex_pad + (size_t)rg * cap;
    for (int c0 = half; c0 < ncnt; c0 += NH * EB) {
      uint2 rec[EB];
      float xv[EB];
#pragma unroll
      for (int i = 0; i < EB; ++i) {
        const int c = c0 + i * NH;
        rec[i] = c < ncnt ? ep[c] : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int i = 0; i < EB; ++i)
        xv[i] = act ? __bfloat162float(x[(size_t)tok * ldx + (rec[i].x & 0xffffu)]) : 0.f;
#pragma unroll
      for (int i = 0; i < EB; ++i)
        if (c0 + i * NH < ncnt) cr[rec[i].x >> 16] += __uint_as_float(rec[i].y) * xv[i];
    }
  } else {
    const int blk0 = warp * KBW;
    long long cb, cj;
    if (LAY == 0) { cb = ((long long)rg * WK + warp) * KBW; cj = 1; }
    else { cb = (long long)rg * WK + warp; cj = (long long)gridDim.x * WK; }
    const uint4* wp = W3 + cb * 96 + lane;
    const uint4* xr[MT];
    bool xok[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int tk = m * 8 + g;
      xok[m] = tk < M;
      xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tk : 0) * ldx + (size_t)blk0 * 32 + t * 8);
    }
    uint4 wr[DD][3];
    uint4 xq[DXX][MT];
#pragma unroll
    for (int j = 0; j < DD; ++j)
#pragma unroll
      for (int q = 0; q < 3; ++q) wr[j][q] = ldg_nc4(wp + j * cj * 96 + q * 32);
#pragma unroll
    for (int j = 0; j < DXX; ++j)
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
    float acc[RT][MT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
    for (int j = 0; j < KBW; ++j) {
      const int s = j % DD, sx = j % DXX;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint32_t A0[4], A1[4];
        dec8(wr[s][r].x, wr[s][r].y, r ? wr[s][2].z : wr[s][2].x, base4, A0);
        dec8(wr[s][r].z, wr[s][r].w, r ? wr[s][2].w : wr[s][2].y, base4, A1);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma16816(acc[r][m], A0[0], A0[1], A0[2], A0[3], xq[sx][m].x, xq[sx][m].y);
          mma16816(acc[r][m], A1[0], A1[1], A1[2], A1[3], xq[sx][m].z, xq[sx][m].w);
        }
      }
      if (j + DXX < KBW) {
#pragma unroll
        for (int m = 0; m < MT; ++m) xq[sx][m] = xok[m] ? __ldg(xr[m] + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (j + DD < KBW) {
#pragma unroll
        for (int q = 0; q < 3; ++q) wr[s][q] = ldg_nc4(wp + (j + DD) * cj * 96 + q * 32);
      }
    }
    if (MT == 1 && M == 1) {
      // one token: only token 0's partials go to shared memory (the lanes with t == 0 hold rows g and g + 8 of
      // each 16-row tile), 32 rows at the start of this warp's region
      if (t == 0) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          red[(size_t)warp * EPW + r * 16 + g] = acc[r][0][0];
          red[(size_t)warp * EPW + r * 16 + g + 8] = acc[r][0][2];
        }
      }
    } else {
      float4* rp4 = reinterpret_cast<float4*>(red + (size_t)warp * EPW) + lane;
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) rp4[(r * MT + m) * 32] = make_float4(acc[r][m][0], acc[r][m][1], acc[r][m][2], acc[r][m][3]);
    }
  }
  __syncthreads();
  if (MT == 1 && M == 1) {
    // one token: warp 0 finishes the CTA's 32 rows (lane = row): the WK warps' partials, then the exception sums,
    // added in the order of the general epilogue below (the same FP32 result), and one BF16 store per row
    if (warp == 0) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sum += red[(size_t)w * EPW + lane];
#pragma unroll
      for (int h = 0; h < NH; ++h) sum += corr[(h * MTOK) * LDC + lane];
      out[(size_t)rg * ROWS + lane] = __float2bfloat16_rn(sum);
    }
    return;
  }
  // epilogue: each thread sums one float4 slot over the WK warps, adds the exception sums, pairs rows g / g + 1
  // with one shuffle and stores two bf162 (whole warps take a slot group, so the shuffle is warp-uniform)
  constexpr int SLOTS = RT * MT * 32;
  const int n0 = rg * ROWS;
  for (int sl = tid; sl < SLOTS; sl += NT) {
    const int rm = sl >> 5, ln = sl & 31;
    float4 sacc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WK; ++w) {
      const float4 v = reinterpret_cast<const float4*>(red + (size_t)w * EPW)[rm * 32 + ln];
      sacc.x += v.x; sacc.y += v.y; sacc.z += v.z; sacc.w += v.w;
    }
    const int r = rm / MT, m = rm - (rm / MT) * MT;
    const int rowb = r * 16;
    const int gg = ln >> 2, tok0 = m * 8 + 2 * (ln & 3);
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      const float* c0p = corr + (h * MTOK + tok0) * LDC + rowb + gg;
      sacc.x += c0p[0]; sacc.y += c0p[LDC]; sacc.z += c0p[8]; sacc.w += c0p[LDC + 8];
    }
    const bool ev = (gg & 1) == 0;
    const float sa = ev ? sacc.z : sacc.x, sb = ev ? sacc.w : sacc.y;
    const float ra = __shfl_xor_sync(0xffffffffu, sa, 4), rb = __shfl_xor_sync(0xffffffffu, sb, 4);
    const int row = n0 + rowb + (ev ? gg : gg + 7);
    const float v00 = ev ? sacc.x : ra, v01 = ev ? ra : sacc.z;
    const float v10 = ev ? sacc.y : rb, v11 = ev ? rb : sacc.w;
    if (tok0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok0 * ldo + row) = __floats2bfloat162_rn(v00, v01);
    if (tok0 + 1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok0 + 1) * ldo + row) = __floats2bfloat162_rn(v10, v11);
  }
}

// sk6: sk3's stream (RT 2, three 16-B loads per lane-step, grid step-major chunks) in a 16-warp CTA WITHOUT an exception
// warp (a 17th warp holds every thread at 96 registers; 16 warps allow 128): the exception records ride on the streaming
// lanes. Lane = token * SUBS + sub (SUBS = 32 / (8 MT)); for i < RPL, the lane handles record (i WK + warp) SUBS + sub
// of its CTA's table for its token: the record is loaded at entry (padded table: no wait on the count), its x value at
// compile-time step XS, and d * x is added into a [token][row] smem table with one shared atomic after the ring loop;
// records beyond WK SUBS RPL (rare: more than the streaming lanes carry) take a slow loop after the ring.
template <int MT, int WK, int KBW, int D, int DX, int MINB, int RPL, int XS>
__global__ void __launch_bounds__(WK * 32, MINB)
sk6_kernel(const uint4* __restrict__ W3, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
           int M, int ldx, int ldo, uint32_t base4, const int* __restrict__ ex_cnt, const uint2* __restrict__ ex_pad,
           int cap) {
  constexpr int RT = 2, NT = WK * 32;
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = 32, LDC = ROWS + 1;
  constexpr int MTOK = MT * 8;
  constexpr int SUBS = 32 / MTOK;
  constexpr int XSS = XS < KBW ? XS : KBW - 1;
  extern __shared__ __align__(16) float smem_m16c[];
  float* red = smem_m16c;
  float* corr = red + WK * EPW;   // [MTOK][LDC]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  for (int i = tid; i < MTOK * LDC; i += NT) corr[i] = 0.f;
  const int ncnt = ex_cnt[rg];
  const uint2* ep = ex_pad + (size_t)rg * cap;
  const int ptok = lane / SUBS, psub = lane - (lane / SUBS) * SUBS;
  int prid[RPL];
  uint2 prec[RPL];
  float pxv[RPL];
#pragma unroll
  for (int i = 0; i < RPL; ++i) {
    prid[i] = (i * WK + warp) * SUBS + psub;
    prec[i] = prid[i] < cap ? ep[prid[i]] : make_uint2(0u, 0u);
    pxv[i] = 0.f;
  }
  __syncthreads();   // corr zeroed before any shared atomic below
  const int blk0 = warp * KBW;
  const long long cj = (long long)gridDim.x * WK;
  const uint4* wp = W3 + ((long long)rg * WK + warp) * 96 + lane;
  const uint4* xr[MT];
  bool xok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tk = m * 8 + g;
    xok[m] = tk < M;
    xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tk : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  }
  uint4 wr[DD][3];
  uint4 xq[DXX][MT];
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int q = 0; q < 3; ++q) wr[j][q] = ldg_nc4(wp + j * cj * 96 + q * 32);
#pragma unroll
  for (int j = 0; j < DXX; ++j)
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD, sx = j % DXX;
    if (j == XSS) {
#pragma unroll
      for (int i = 0; i < RPL; ++i)
        pxv[i] = (prid[i] < ncnt && ptok < M) ? __bfloat162float(x[(size_t)ptok * ldx + (prec[i].x & 0xffffu)]) : 0.f;
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint32_t A0[4], A1[4];
      dec8(wr[s][r].x, wr[s][r].y, r ? wr[s][2].z : wr[s][2].x, base4, A0);
      dec8(wr[s][r].z, wr[s][r].w, r ? wr[s][2].w : wr[s][2].y, base4, A1);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        mma16816(acc[r][m], A0[0], A0[1], A0[2], A0[3], xq[sx][m].x, xq[sx][m].y);
        mma16816(acc[r][m], A1[0], A1[1], A1[2], A1[3], xq[sx][m].z, xq[sx][m].w);
      }
    }
    if (j + DXX < KBW) {
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[sx][m] = xok[m] ? __ldg(xr[m] + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (j + DD < KBW) {
#pragma unroll
      for (int q = 0; q < 3; ++q) wr[s][q] = ldg_nc4(wp + (j + DD) * cj * 96 + q * 32);
    }
  }
  float4* rp4 = reinterpret_cast<float4*>(red + (size_t)warp * EPW) + lane;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) rp4[(r * MT + m) * 32] = make_float4(acc[r][m][0], acc[r][m][1], acc[r][m][2], acc[r][m][3]);
#pragma unroll
  for (int i = 0; i < RPL; ++i)
    if (prid[i] < ncnt && ptok < M)
      atomicAdd(&corr[ptok * LDC + (int)(prec[i].x >> 16)], __uint_as_float(prec[i].y) * pxv[i]);
  if (ncnt > WK * SUBS * RPL) {   // more records than lanes carry: dependent loads after the ring
    const int npair = (ncnt - WK * SUBS * RPL) * M;
    for (int pp = tid; pp < npair; pp += NT) {
      const int c = WK * SUBS * RPL + pp / M, tok = pp - (pp / M) * M;
      const uint2 rec = ep[c];
      const float xv = __bfloat162float(x[(size_t)tok * ldx + (rec.x & 0xffffu)]);
      atomicAdd(&corr[tok * LDC + (int)(rec.x >> 16)], __uint_as_float(rec.y) * xv);
    }
  }
  __syncthreads();
  constexpr int SLOTS = RT * MT * 32;
  const int n0 = rg * ROWS;
  for (int sl = tid; sl < SLOTS; sl += NT) {
    const int rm = sl >> 5, ln = sl & 31;
    float4 sacc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WK; ++w) {
      const float4 v = reinterpret_cast<const float4*>(red + (size_t)w * EPW)[rm * 32 + ln];
      sacc.x += v.x; sacc.y += v.y; sacc.z += v.z; sacc.w += v.w;
    }
    const int r = rm / MT, m = rm - (rm / MT) * MT;
    const int rowb = r * 16;
    const int gg = ln >> 2, tok0 = m * 8 + 2 * (ln & 3);
    const float* c0p = corr + tok0 * LDC + rowb + gg;
    sacc.x += c0p[0]; sacc.y += c0p[LDC]; sacc.z += c0p[8]; sacc.w += c0p[LDC + 8];
    const bool ev = (gg & 1) == 0;
    const float sa = ev ? sacc.z : sacc.x, sb = ev ? sacc.w : sacc.y;
    const float ra = __shfl_xor_sync(0xffffffffu, sa, 4), rb = __shfl_xor_sync(0xffffffffu, sb, 4);
    const int row = n0 + rowb + (ev ? gg : gg + 7);
    const float v00 = ev ? sacc.x : ra, v01 = ev ? ra : sacc.z;
    const float v10 = ev ? sacc.y : rb, v11 = ev ? rb : sacc.w;
    if (tok0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok0 * ldo + row) = __floats2bfloat162_rn(v00, v01);
    if (tok0 + 1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok0 + 1) * ldo + row) = __floats2bfloat162_rn(v10, v11);
  }
}

// bf1: BF16 W, 16-row CTAs (grid N / 16), WK streaming warps (warp w owns k blocks [w KBW, (w + 1) KBW)), 8-token x
// tile. W: 1024-B blocks (mma A fragments of a 16 x 32 tile in lane order: lane l reads uint4 l and 32 + l), block
// (step j, cta c, warp w) at (j * gridDim.x + c) * WK + w (grid step-major).
template <int WK, int KBW, int D, int DX, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
bf1_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int M,
           int ldx, int ldo) {
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = 128;
  extern __shared__ __align__(16) float smem_m16b[];
  float* red = smem_m16b;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  const int blk0 = warp * KBW;
  const long long sj = (long long)gridDim.x * WK * 64;
  const uint4* wa = W + ((long long)rg * WK + warp) * 64 + lane;
  const bool xok = g < M;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)(xok ? g : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  uint4 wr[DD][2];
  uint4 xq[DXX];
#pragma unroll
  for (int j = 0; j < DD; ++j) {
    wr[j][0] = ldg_nc4(wa + j * sj);
    wr[j][1] = ldg_nc4(wa + j * sj + 32);
  }
#pragma unroll
  for (int j = 0; j < DXX; ++j) xq[j] = xok ? __ldg(xr + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD, sx = j % DXX;
    mma16816(acc, wr[s][0].x, wr[s][0].y, wr[s][0].z, wr[s][0].w, xq[sx].x, xq[sx].y);
    mma16816(acc, wr[s][1].x, wr[s][1].y, wr[s][1].z, wr[s][1].w, xq[sx].z, xq[sx].w);
    if (j + DXX < KBW) xq[sx] = xok ? __ldg(xr + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
    if (j + DD < KBW) {
      wr[s][0] = ldg_nc4(wa + (j + DD) * sj);
      wr[s][1] = ldg_nc4(wa + (j + DD) * sj + 32);
    }
  }
  reinterpret_cast<float4*>(red + (size_t)warp * EPW)[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (warp == 0) {
    float4 sacc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WK; ++w) {
      const float4 v = reinterpret_cast<const float4*>(red + (size_t)w * EPW)[lane];
      sacc.x += v.x; sacc.y += v.y; sacc.z += v.z; sacc.w += v.w;
    }
    const int gg = lane >> 2, tok0 = 2 * (lane & 3);
    const bool ev = (gg & 1) == 0;
    const float sa = ev ? sacc.z : sacc.x, sb = ev ? sacc.w : sacc.y;
    const float ra = __shfl_xor_sync(0xffffffffu, sa, 4), rb = __shfl_xor_sync(0xffffffffu, sb, 4);
    const int row = rg * 16 + (ev ? gg : gg + 7);
    const float v00 = ev ? sacc.x : ra, v01 = ev ? ra : sacc.z;
    const float v10 = ev ? sacc.y : rb, v11 = ev ? rb : sacc.w;
    if (tok0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok0 * ldo + row) = __floats2bfloat162_rn(v00, v01);
    if (tok0 + 1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok0 + 1) * ldo + row) = __floats2bfloat162_rn(v10, v11);
  }
}

__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
// rz: router (FP32 out [M, 256]) as the BF16 hi + lo pair; grid (CS + 1, 256 / (16 RT)); CTA (q < CS, rg) streams
// rows [16 RT rg, +16 RT) x k blocks [q NW KBW, (q + 1) NW KBW) of both planes with NW warps (+ 1 helper warp) and
// red.adds its partial; CTA (CS, rg) zeroes the tile and bumps ready[rg] (ctr[64 + rg]) once per call; every compute
// CTA's helper takes ticket t = ctr[rg]++ and waits until ready[rg] >= t / CS + 1 (monotonic: no data across calls).
// Wh / Wl: 1024-B blocks (16 x 32 tile, mma A fragments in lane order) [tile][kb].
template <int RT, int MT, int NW, int KBW, int D, int MINB>
__global__ void __launch_bounds__((NW + 1) * 32, MINB)
rz_kernel(const uint4* __restrict__ Wh, const uint4* __restrict__ Wl, const __nv_bfloat16* __restrict__ x,
          float* __restrict__ out, int M, int ldx, int KB, unsigned* __restrict__ ctr) {
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16;
  constexpr int LDC = ROWS + 4;
  constexpr int NC = NW * 32;
  extern __shared__ __align__(16) float smem_m16r[];
  float* red = smem_m16r;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int q = blockIdx.x, rg = blockIdx.y;
  const int CS = gridDim.x - 1;
  const int n0 = rg * ROWS;
  if (q == CS) {   // zero CTA
    if (warp == 0) {
      float4* oz = reinterpret_cast<float4*>(out);
      for (int i = lane; i < M * (ROWS / 4); i += 32) {
        const int tok = i / (ROWS / 4), c = i - tok * (ROWS / 4);
        oz[((size_t)tok * 256 + n0) / 4 + c] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        atomicAdd(ctr + 64 + rg, 1u);
      }
    }
    return;
  }
  if (warp == NW) {   // helper warp: ticket, then wait for this call's zeroing of the tile
    if (lane == 0) {
      const unsigned ticket = atomicAdd(ctr + rg, 1u);
      const unsigned target = ticket / (unsigned)CS + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + rg) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(32);
      }
    }
    __syncwarp();
    bar_arrive(1, NC + 32);
    return;
  }
  const int blk0 = (q * NW + warp) * KBW;
  const size_t wo = ((size_t)(rg * RT) * KB + blk0) * 64 + lane;
  const uint4* wh = Wh + wo;
  const uint4* wl = Wl + wo;
  const uint4* xr[MT];
  bool xok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tok = m * 8 + g;
    xok[m] = tok < M;
    xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tok : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  }
  uint4 wr[DD][RT][4];
  uint4 xq[DD][MT];
#pragma unroll
  for (int j = 0; j < DD; ++j)   // x first: the first MMA needs it, and the W burst would delay it
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      wr[j][r][0] = ldg_nc4(wh + ((size_t)r * KB + j) * 64);
      wr[j][r][1] = ldg_nc4(wh + ((size_t)r * KB + j) * 64 + 32);
      wr[j][r][2] = ldg_nc4(wl + ((size_t)r * KB + j) * 64);
      wr[j][r][3] = ldg_nc4(wl + ((size_t)r * KB + j) * 64 + 32);
    }
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 4; ++h)
          mma16816(acc[r][m], wr[s][r][h].x, wr[s][r][h].y, wr[s][r][h].z, wr[s][r][h].w,
                   (h & 1) ? xq[s][m].z : xq[s][m].x, (h & 1) ? xq[s][m].w : xq[s][m].y);
      }
    if (j + DD < KBW) {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        wr[s][r][0] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][1] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64 + 32);
        wr[s][r][2] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][3] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64 + 32);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[s][m] = xok[m] ? __ldg(xr[m] + (j + DD) * 4) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  float* rp = red + (size_t)warp * EPW + lane;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) rp[((r * MT + m) * 4 + c) * 32] = acc[r][m][c];
  bar_sync(2, NC);
  float* sC = red + (size_t)NW * EPW;
  for (int e = tid; e < EPW; e += NC) {
    float sacc = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) sacc += red[w * EPW + e];
    const int ln = e & 31, c = (e >> 5) & 3, rm = e >> 7;
    const int r = rm / MT, m = rm % MT;
    const int row = r * 16 + (ln >> 2) + ((c >> 1) << 3);
    const int tok = m * 8 + 2 * (ln & 3) + (c & 1);
    sC[tok * LDC + row] = sacc;
  }
  bar_sync(1, NC + 32);   // also waits for the helper's ready (and orders the sC writes before the reads below)
  for (int i = tid; i < M * (ROWS / 4); i += NC) {
    const int tok = i / (ROWS / 4), c = (i - tok * (ROWS / 4)) * 4;
    const float4 v = *reinterpret_cast<const float4*>(sC + tok * LDC + c);
    float* p = out + (size_t)tok * 256 + n0 + c;
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
  }
}
__device__ __forceinline__ uint2 ldg_nc2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
// exception warp (EXM 2, the only variant): every lane loads records lane, lane + 32, .. < min(cap, RMAX) into smem
// at entry (independent of the count), then each (token, half) lane gathers x for its share in batches of EB.
template <int MT, int ROWS, int EB, int EXM, int RMAX>
__device__ __forceinline__ void exc_warp2(float* corr, uint2* rsm, int lane, int M, int rg,
                                          const __nv_bfloat16* __restrict__ x, int ldx, const int* __restrict__ ex_cnt,
                                          const uint2* __restrict__ ex_pad, int cap) {
  constexpr int LDC = ROWS + 1;
  constexpr int MTOK = MT * 8;
  constexpr int NH = 32 / MTOK;
  float* cr = corr + lane * LDC;
  const uint2* ep = ex_pad + (size_t)rg * cap;
  static_assert(EXM == 2, "records staged at entry: the only exception-warp variant");
  if constexpr (EXM == 2) {
    uint2 pre[RMAX / 32];
#pragma unroll
    for (int i = 0; i < RMAX / 32; ++i) {
      const int c = lane + 32 * i;
      pre[i] = c < cap ? ep[c] : make_uint2(0u, 0u);
    }
    const int ncnt = ex_cnt[rg];
#pragma unroll 4
    for (int r = 0; r < ROWS; ++r) cr[r] = 0.f;
#pragma unroll
    for (int i = 0; i < RMAX / 32; ++i) rsm[lane + 32 * i] = pre[i];
    __syncwarp();
    const int tok = lane % MTOK, half = lane / MTOK;
    const bool act = tok < M;
    const int nl = ncnt < RMAX ? ncnt : RMAX;
    for (int c0 = half; c0 < nl; c0 += NH * EB) {
      uint2 rec[EB];
      float xv[EB];
#pragma unroll
      for (int i = 0; i < EB; ++i) {
        const int c = c0 + i * NH;
        rec[i] = c < nl ? rsm[c] : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int i = 0; i < EB; ++i)
        xv[i] = (act && c0 + i * NH < nl) ? __bfloat162float(x[(size_t)tok * ldx + (rec[i].x & 0xffffu)]) : 0.f;
#pragma unroll
      for (int i = 0; i < EB; ++i)
        if (c0 + i * NH < nl) cr[rec[i].x >> 16] += __uint_as_float(rec[i].y) * xv[i];
    }
    for (int c = RMAX + half; c < ncnt; c += NH) {   // beyond RMAX (rare: more than the staged records): dependent loads
      const uint2 rec = ep[c];
      const float xv = act ? __bfloat162float(x[(size_t)tok * ldx + (rec.x & 0xffffu)]) : 0.f;
      cr[rec.x >> 16] += __uint_as_float(rec.y) * xv;
    }
    return;
  }
}

template <int RT, int MT, int WR, int WK, bool Z, int NT, int WSTRIDE>
__device__ __forceinline__ void epi2(const float* red0, const float* corr, int tid, int rg, int M, int ldo,
                                     __nv_bfloat16* __restrict__ out) {
  constexpr int ROWS = RT * 16 * WR;
  constexpr int LDC = ROWS + 1;
  constexpr int MTOK = MT * 8;
  constexpr int NH = 32 / MTOK;
  constexpr int SLOTS = WR * RT * MT * 32;
  const int n0 = rg * ROWS;
  for (int sl = tid; sl < SLOTS; sl += NT) {
    const int g2 = sl / (RT * MT * 32), rem = sl - g2 * (RT * MT * 32), rm = rem >> 5, ln = rem & 31;
    float4 sacc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WK; ++w) {
      const float4 v = reinterpret_cast<const float4*>(red0 + (size_t)(w * WR + g2) * WSTRIDE)[rm * 32 + ln];
      sacc.x += v.x; sacc.y += v.y; sacc.z += v.z; sacc.w += v.w;
    }
    const int r = rm / MT, m = rm - (rm / MT) * MT;
    const int rowb = (g2 * RT + r) * 16;
    const int gg = ln >> 2, tok0 = m * 8 + 2 * (ln & 3);
    if (Z) {
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const float* c0p = corr + (h * MTOK + tok0) * LDC + rowb + gg;
        sacc.x += c0p[0]; sacc.y += c0p[LDC]; sacc.z += c0p[8]; sacc.w += c0p[LDC + 8];
      }
    }
    const bool ev = (gg & 1) == 0;
    const float sa = ev ? sacc.z : sacc.x, sb = ev ? sacc.w : sacc.y;
    const float ra = __shfl_xor_sync(0xffffffffu, sa, 4), rb = __shfl_xor_sync(0xffffffffu, sb, 4);
    const int row = n0 + rowb + (ev ? gg : gg + 7);
    const float v00 = ev ? sacc.x : ra, v01 = ev ? ra : sacc.z;
    const float v10 = ev ? sacc.y : rb, v11 = ev ? rb : sacc.w;
    if (tok0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok0 * ldo + row) = __floats2bfloat162_rn(v00, v01);
    if (tok0 + 1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok0 + 1) * ldo + row) = __floats2bfloat162_rn(v10, v11);
  }
}

// sky2: the m32 block's sky kernel (z12 only) + the staged exception warp (EXM 2, RMAX)
template <int RT, int MT, int WR, int WK, int KBW, int D, int DX, int MINB, int LAY, int EB, int EXM, int RMAX>
__global__ void __launch_bounds__((WR * WK + 1) * 32, MINB)
sky2_kernel(const uint4* __restrict__ Wa, const uint2* __restrict__ Wn, const __nv_bfloat16* __restrict__ x,
            __nv_bfloat16* __restrict__ out, int M, int ldx, int ldo, uint32_t base4,
            const int* __restrict__ ex_cnt, const uint2* __restrict__ ex_pad, int cap) {
  constexpr int NW = WR * WK;
  constexpr int NT = (NW + 1) * 32;
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16 * WR;
  constexpr int BSA = 32;
  extern __shared__ __align__(16) float smem_sky2[];
  float* red = smem_sky2;
  float* corr = red + NW * EPW;
  uint2* rsm = reinterpret_cast<uint2*>(corr + ((32 * (ROWS + 1) + 1) / 2) * 2);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  if (warp == NW) {
    exc_warp2<MT, ROWS, EB, EXM, RMAX>(corr, rsm, lane, M, rg, x, ldx, ex_cnt, ex_pad, cap);
  } else {
    const int wrg = warp % WR, wk = warp / WR;
    const int KB = WK * KBW;
    const int blk0 = wk * KBW;
    long long bb, sr, sj;
    if (LAY == 0) {
      bb = (long long)((rg * WR + wrg) * RT) * KB + blk0; sr = KB; sj = 1;
    } else if (LAY == 1) {
      bb = (long long)rg * (WR * RT * KB) + wk * WR + wrg; sr = WK * WR; sj = (long long)RT * WK * WR;
    } else {
      bb = (long long)rg * (RT * WK * WR) + wk * WR + wrg; sr = WK * WR; sj = (long long)gridDim.x * RT * WK * WR;
    }
    const uint4* wa = Wa + bb * BSA + lane;
    const uint2* wn = Wn + bb * 32 + lane;
    const uint4* xr[MT];
    bool xok[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int tk = m * 8 + g;
      xok[m] = tk < M;
      xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tk : 0) * ldx + (size_t)blk0 * 32 + t * 8);
    }
    uint4 wr[DD][RT];
    uint2 wq[DD][RT];
    uint4 xq[DXX][MT];
#pragma unroll
    for (int j = 0; j < DD; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const long long o = r * sr + j * sj;
        wr[j][r] = ldg_nc4(wa + o * BSA);
        wq[j][r] = ldg_nc2(wn + o * 32);
      }
#pragma unroll
    for (int j = 0; j < DXX; ++j)
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
    float acc[RT][MT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
    for (int j = 0; j < KBW; ++j) {
      const int s = j % DD, sx = j % DXX;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint32_t A0[4], A1[4];
        dec8(wr[s][r].x, wr[s][r].y, wq[s][r].x, base4, A0);
        dec8(wr[s][r].z, wr[s][r].w, wq[s][r].y, base4, A1);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma16816(acc[r][m], A0[0], A0[1], A0[2], A0[3], xq[sx][m].x, xq[sx][m].y);
          mma16816(acc[r][m], A1[0], A1[1], A1[2], A1[3], xq[sx][m].z, xq[sx][m].w);
        }
      }
      if (j + DXX < KBW) {
#pragma unroll
        for (int m = 0; m < MT; ++m) xq[sx][m] = xok[m] ? __ldg(xr[m] + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (j + DD < KBW) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const long long o = r * sr + (j + DD) * sj;
          wr[s][r] = ldg_nc4(wa + o * BSA);
          wq[s][r] = ldg_nc2(wn + o * 32);
        }
      }
    }
    float4* rp4 = reinterpret_cast<float4*>(red + (size_t)warp * EPW) + lane;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) rp4[(r * MT + m) * 32] = make_float4(acc[r][m][0], acc[r][m][1], acc[r][m][2], acc[r][m][3]);
  }
  __syncthreads();
  epi2<RT, MT, WR, WK, true, NT, EPW>(red, corr, tid, rg, M, ldo, out);
}
}  // namespace m16
"""

_M16_GLUE = r"""
int64_t m16_sk3(torch::Tensor w3, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K,
                  int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad, int64_t cap) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const uint32_t b = (uint32_t)base;
  const uint32_t base4 = b | (b << 8) | (b << 16) | (b << 24);
  const uint4* WP = reinterpret_cast<const uint4*>(w3.data_ptr());
  const __nv_bfloat16* XP = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  __nv_bfloat16* OP = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int ldx = (int)x.stride(0), ldo = (int)out.stride(0);
  const int* EC = ex_cnt.data_ptr<int>();
  const uint2* EP = reinterpret_cast<const uint2*>(ex_pad.data_ptr());
  switch (id) {
#define M16_X(ID, MT, WK, KBW, D, DX, MINB, LAY, EB) case ID: { \
      if (N % 32 || K != 32LL * WK * KBW || M > 8 * MT || M < 1 || cap < 1) return -1; \
      const int smem = (WK * 2 * MT * 128 + 32 * 33) * 4; \
      auto k = m16::sk3_kernel<MT, WK, KBW, D, DX, MINB, LAY, EB>; \
      static bool init = false; \
      if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                   init = true; } \
      k<<<(unsigned)(N / 32), (WK + 1) * 32, smem, s>>>(WP, XP, OP, (int)M, ldx, ldo, base4, EC, EP, (int)cap); \
      return cudaGetLastError() == cudaSuccess ? 0 : -2; }
    M16_SK3(M16_X)
#undef M16_X
    default: return -4;
  }
}

int64_t m16_sk6(torch::Tensor w3, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K,
                  int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad, int64_t cap) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const uint32_t b = (uint32_t)base;
  const uint32_t base4 = b | (b << 8) | (b << 16) | (b << 24);
  const uint4* WP = reinterpret_cast<const uint4*>(w3.data_ptr());
  const __nv_bfloat16* XP = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  __nv_bfloat16* OP = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int ldx = (int)x.stride(0), ldo = (int)out.stride(0);
  const int* EC = ex_cnt.data_ptr<int>();
  const uint2* EP = reinterpret_cast<const uint2*>(ex_pad.data_ptr());
  switch (id) {
#define M16_Y(ID, MT, WK, KBW, D, DX, MINB, RPL, XS) case ID: { \
      if (N % 32 || K != 32LL * WK * KBW || M > 8 * MT || M < 1 || cap < 1) return -1; \
      const int smem = (WK * 2 * MT * 128 + MT * 8 * 33) * 4; \
      auto k = m16::sk6_kernel<MT, WK, KBW, D, DX, MINB, RPL, XS>; \
      static bool init = false; \
      if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                   init = true; } \
      k<<<(unsigned)(N / 32), WK * 32, smem, s>>>(WP, XP, OP, (int)M, ldx, ldo, base4, EC, EP, (int)cap); \
      return cudaGetLastError() == cudaSuccess ? 0 : -2; }
    M16_SK6(M16_Y)
#undef M16_Y
    default: return -4;
  }
}

int64_t m16_bf1(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const uint4* WP = reinterpret_cast<const uint4*>(w.data_ptr());
  const __nv_bfloat16* XP = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  __nv_bfloat16* OP = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int ldx = (int)x.stride(0), ldo = (int)out.stride(0);
  switch (id) {
#define M16_B(ID, WK, KBW, D, DX, MINB) case ID: { \
      if (N % 16 || K != 32LL * WK * KBW || M > 8 || M < 1) return -1; \
      const int smem = WK * 128 * 4; \
      auto k = m16::bf1_kernel<WK, KBW, D, DX, MINB>; \
      static bool init = false; \
      if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                   init = true; } \
      k<<<(unsigned)(N / 16), WK * 32, smem, s>>>(WP, XP, OP, (int)M, ldx, ldo); \
      return cudaGetLastError() == cudaSuccess ? 0 : -2; }
    M16_BF1(M16_B)
#undef M16_B
    default: return -4;
  }
}

int64_t m16_rz(torch::Tensor wh, torch::Tensor wl, torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t id,
                 int64_t M) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int KB = 8192 / 32;
  switch (id) {
#define M16_R(ID, RT, MT, NW, KBW, D, MINB) case ID: { \
      if (KB % (NW * KBW) || M > 8 * MT || M < 1 || x.size(1) != 8192 || out.size(1) != 256) return -1; \
      const int CS = KB / (NW * KBW); \
      if (CS < 2) return -1; \
      const int smem = (NW * RT * MT * 128 + MT * 8 * (RT * 16 + 4)) * 4; \
      auto k = m16::rz_kernel<RT, MT, NW, KBW, D, MINB>; \
      static bool init = false; \
      if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                   init = true; } \
      k<<<dim3(CS + 1, 256 / (16 * RT)), (NW + 1) * 32, smem, s>>>( \
          reinterpret_cast<const uint4*>(wh.data_ptr()), reinterpret_cast<const uint4*>(wl.data_ptr()), \
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M, (int)x.stride(0), KB, \
          reinterpret_cast<unsigned*>(ctr.data_ptr())); \
      return cudaGetLastError() == cudaSuccess ? 0 : -2; }
    M16_RZ(M16_R)
#undef M16_R
    default: return -4;
  }
}

int64_t m16_sky2(torch::Tensor wa, torch::Tensor wn, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M,
                   int64_t N, int64_t K, int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad, int64_t cap) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const uint32_t b = (uint32_t)base;
  const uint32_t base4 = b | (b << 8) | (b << 16) | (b << 24);
  const uint4* WA = reinterpret_cast<const uint4*>(wa.data_ptr());
  const uint2* WN = reinterpret_cast<const uint2*>(wn.data_ptr());
  const __nv_bfloat16* XP = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  __nv_bfloat16* OP = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int ldx = (int)x.stride(0), ldo = (int)out.stride(0);
  const int* EC = ex_cnt.data_ptr<int>();
  const uint2* EP = reinterpret_cast<const uint2*>(ex_pad.data_ptr());
  // several CTAs per SM: launched as clusters of 2 CTAs (a scheduling unit only) when the whole grid fits at once
  switch (id) {
#define M16_S(ID, RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, EXM, RMAX) case ID: { \
      constexpr int ROWS = 16 * RT * WR; \
      if (N % ROWS || K != 32LL * WK * KBW || M > 8 * MT || M < 1 || cap < 1) return -1; \
      const int smem = (WR * WK * RT * MT * 128 + 32 * (ROWS + 1) + 2) * 4 + RMAX * 8 + 16; \
      auto k = m16::sky2_kernel<RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, EXM, RMAX>; \
      static int cw = 0; \
      cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)(N / ROWS)); cfg.blockDim = dim3((WR * WK + 1) * 32); \
      cfg.dynamicSmemBytes = smem; cfg.stream = s; \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; \
      at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; \
      cfg.attrs = at; cfg.numAttrs = 1; \
      if (!cw) { int nc = 0; \
        if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
        cw = MINB > 1 && (N / ROWS) % 2 == 0 && cudaOccupancyMaxActiveClusters(&nc, k, &cfg) == cudaSuccess && \
             2LL * nc >= N / ROWS ? 2 : 1; \
        cudaGetLastError(); } \
      if (cw < 2) cfg.numAttrs = 0; \
      return cudaLaunchKernelEx(&cfg, k, WA, WN, XP, OP, (int)M, ldx, ldo, base4, EC, EP, (int)cap) == cudaSuccess ? 0 : -2; }
    M16_SKY2(M16_S)
#undef M16_S
    default: return -4;
  }
}

// 1 if every CTA of router instance id fits on the GPU at once (the in-kernel zeroing protocol relies on it), else 0
int64_t m16_rz_resident(int64_t id) {
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
  const int KB = 8192 / 32;
  switch (id) {
#define M16_R(ID, RT, MT, NW, KBW, D, MINB) case ID: { \
      const int CS = KB / (NW * KBW); \
      const int smem = (NW * RT * MT * 128 + MT * 8 * (RT * 16 + 4)) * 4; \
      auto k = m16::rz_kernel<RT, MT, NW, KBW, D, MINB>; \
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 0; \
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, (NW + 1) * 32, smem) != cudaSuccess) return 0; \
      return (long long)per_sm * sms >= (long long)(CS + 1) * (256 / (16 * RT)) ? 1 : 0; }
    M16_RZ(M16_R)
#undef M16_R
    default: return 0;
  }
}
"""

_M16_DECL = r"""
int64_t m16_sk3(torch::Tensor w3, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K,
                  int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad, int64_t cap);
int64_t m16_bf1(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K);
int64_t m16_sk6(torch::Tensor w3, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K,
                  int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad, int64_t cap);
int64_t m16_rz(torch::Tensor wh, torch::Tensor wl, torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t id,
                 int64_t M);
int64_t m16_rz_resident(int64_t id);
int64_t m16_sky2(torch::Tensor wa, torch::Tensor wn, torch::Tensor x, torch::Tensor out, int64_t id, int64_t M,
                   int64_t N, int64_t K, int64_t base, torch::Tensor ex_cnt, torch::Tensor ex_pad, int64_t cap);
"""

# sk3 instances: id -> (MT, WK, KBW, D, DX, MINB, LAY, EB). 1: K 1024 (o, 256 CTAs x 5 warps).
# bf1 instances: id -> (WK, KBW, D, DX, MINB). 0: the unpooler slice (n 1024, K 4096: 64 CTAs).
# Routing: layer -> (m_lo, m_hi, kind, instance id); every routed (layer, m) is checked once in _m16_finish.
_M16_SK3 = {1: (1, 4, 8, 8, 2, 2, 2, 4)}
_M16_BF1 = {0: (16, 8, 8, 2, 1)}
_M16_RZ = {0: (1, 1, 8, 2, 2, 2)}     # rz instances: id -> (RT, MT, NW, KBW, D, MINB); 0: 16 splits x 16 tiles + 16 zero CTAs
# sk6 instances: id -> (MT, WK, KBW, D, DX, MINB, RPL, XS); 0: K 8192 (qkv_gate 72 CTAs, pooler 128 CTAs, 16 warps).
_M16_SK6 = {0: (1, 16, 16, 7, 2, 1, 1, 8)}
# sky2 instances: id -> (RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, EXM, RMAX); 0: qkv_gate m 9..16 (72 CTAs x 17
# warps), 1: o m 9..16 (512 CTAs x 9 warps). WR = 1 and EXM = 2 (records staged at entry) are the only values used.
_M16_SKY2 = {0: (2, 2, 1, 16, 16, 4, 2, 1, 2, 8, 2, 64), 1: (1, 2, 1, 8, 4, 4, 2, 4, 0, 4, 2, 32)}
_M16_ROUTE = [("qkv_gate", 1, 8, "sk6", 0), ("pooler", 1, 8, "sk6", 0), ("o", 1, 8, "sk3", 1),
                ("unpooler", 5, 8, "bf1", 0), ("router", 2, 8, "rz", 0), ("qkv_gate", 9, 16, "sky2", 0),
                ("o", 9, 16, "sky2", 1)]
_M16_MAX_EXC = 1 << 16     # a matrix with more 12-bit exception records keeps the default path


def _m16_source():
    t3 = " ".join("M16_X(%d, %s)" % (i, ", ".join(str(v) for v in p)) for i, p in sorted(_M16_SK3.items()))
    tb = " ".join("M16_B(%d, %s)" % (i, ", ".join(str(v) for v in p)) for i, p in sorted(_M16_BF1.items()))
    tr = " ".join("M16_R(%d, %s)" % (i, ", ".join(str(v) for v in p)) for i, p in sorted(_M16_RZ.items()))
    t6 = " ".join("M16_Y(%d, %s)" % (i, ", ".join(str(v) for v in p)) for i, p in sorted(_M16_SK6.items()))
    t2 = " ".join("M16_S(%d, %s)" % (i, ", ".join(str(v) for v in p)) for i, p in sorted(_M16_SKY2.items()))
    return (_M16_CU + "#define M16_SK3(M16_X) " + t3 + "\n#define M16_BF1(M16_B) " + tb
            + "\n#define M16_RZ(M16_R) " + tr + "\n#define M16_SK6(M16_Y) " + t6
            + "\n#define M16_SKY2(M16_S) " + t2 + "\n" + _M16_GLUE)


def _m16_build():
    import hashlib
    src = _m16_source()
    t0 = time.perf_counter()
    ext = load_inline(name="proj_m16_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=[_M16_DECL],
                      cuda_sources=[src], functions=["m16_sk3", "m16_sk6", "m16_bf1", "m16_rz", "m16_rz_resident",
                                                           "m16_sky2"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return ext, time.perf_counter() - t0


def _m16_pack_z12(w):
    """W [N, K] bf16 -> the lossless 12-bit code in the mma fragment order: low bytes L [N/16][K/32][512], nibbles
    Nb [N/16][K/32][256] (nib = sign << 3 | (e[7:1] - base), one window base per matrix), and exception records for
    the elements whose e[7:1] is outside [base, base + 7]: one FP32 record w - dec when that value is exact, else two
    records -dec and w (both BF16 values, exact in FP32). Checked exactly (never asserted): the packed planes decode
    every in-window element to its own value, and each exception's FP32 records sum to w - dec in rational
    arithmetic. Returns None on any failure (NaN / Inf weights included)."""
    from fractions import Fraction
    N, K = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128).cpu()
    cov = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(torch.argmax(cov).item())
    off = (hi7 - base).clamp(0, 7)
    exc = (hi7 - base) != off
    n_out = int(exc.sum().item())   # over the cap: refused now (at least one record per element), not after the check
    if n_out > _M16_MAX_EXC:
        return _packcap_refusal(n_out, base, w.device)
    nib = (((bits >> 15) & 1) << 3) | off
    lo = (bits & 0xFF).to(torch.uint8)
    L = lo.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).contiguous()
    nb = nib.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).contiguous()
    nb = nb.view(N // 16, K // 32, 32, 2, 8)
    Nb = (nb[..., 0:4] | (nb[..., 4:8] << 4)).to(torch.uint8).contiguous()
    # decode the packed planes back to [N, K] (what the kernel computes for every element)
    lo_b = L.view(N // 16, K // 32, 8, 4, 2, 2, 2, 2).permute(0, 6, 2, 1, 3, 4, 5, 7).reshape(N, K).to(torch.int32)
    nb2 = Nb.view(N // 16, K // 32, 32, 2, 4).to(torch.int32)
    nb2 = torch.cat([nb2 & 0xF, nb2 >> 4], dim=-1)
    nb2 = nb2.view(N // 16, K // 32, 8, 4, 2, 2, 2, 2).permute(0, 6, 2, 1, 3, 4, 5, 7).reshape(N, K)
    hi_b = (((nb2 >> 3) & 1) << 7) | (base + (nb2 & 7))
    full = ((hi_b << 8) | lo_b).to(torch.int16).view(torch.bfloat16).float()
    wf = w.float()
    if not torch.equal(full[~exc], wf[~exc]):
        return None
    idx = torch.nonzero(exc, as_tuple=False)
    rl, kl = idx[:, 0].tolist(), idx[:, 1].tolist()
    wl, dl = wf[idx[:, 0], idx[:, 1]].tolist(), full[idx[:, 0], idx[:, 1]].tolist()
    el = (wf[idx[:, 0], idx[:, 1]] - full[idx[:, 0], idx[:, 1]]).tolist()
    R, KS, D = [], [], []
    try:
        need = [Fraction(wl[i]) - Fraction(dl[i]) for i in range(len(rl))]
        for i in range(len(rl)):
            if Fraction(el[i]) == need[i]:
                R.append(rl[i]); KS.append(kl[i]); D.append(el[i])
            else:
                R += [rl[i], rl[i]]; KS += [kl[i], kl[i]]; D += [-dl[i], wl[i]]
        rows = torch.tensor(R, dtype=torch.long, device=w.device)
        ks = torch.tensor(KS, dtype=torch.long, device=w.device)
        d = torch.tensor(D, dtype=torch.float32, device=w.device)
        acc = {}
        for r, k, v in zip(rows.tolist(), ks.tolist(), d.tolist()):
            acc[(r, k)] = acc.get((r, k), Fraction(0)) + Fraction(v)
        if len(acc) != len(rl) or any(acc.get((rl[i], kl[i])) != need[i] for i in range(len(rl))):
            return None
    except (ValueError, OverflowError):
        return None
    return dict(L=L.view(N // 16, K // 32, 512), Nb=Nb.view(N // 16, K // 32, 256), base=base, rows=rows, ks=ks, d=d,
                n_exc=int(rows.numel()))


def _m16_sk3_pack(z, N, K, WK, KBW, LAY):
    """12-bit planes -> sk3 chunks (uint8 flat) + the per-CTA (32 rows) exception table (cnt, pad, cap)."""
    C = N // 32
    L = z["L"].view(C, 2, WK, KBW, 512)
    Nn = z["Nb"].view(C, 2, WK, KBW, 32, 8).permute(0, 2, 3, 4, 1, 5).reshape(C, WK, KBW, 512)
    ch = torch.cat([L[:, 0], L[:, 1], Nn], dim=3)                 # (C, WK, KBW, 1536)
    if LAY == 2:
        ch = ch.permute(2, 0, 1, 3)
    w3 = ch.contiguous().view(-1)
    rows, ks, d = z["rows"], z["ks"], z["d"]
    t = rows // 32
    order = torch.argsort(t * 65536 + ks)
    rows, ks, d, t = rows[order], ks[order], d[order], t[order]
    cnt = torch.bincount(t, minlength=C).to(torch.int32)
    cap = max(1, int(cnt.max().item()) if cnt.numel() else 1)
    first = torch.zeros(C, dtype=torch.long, device=rows.device)
    first[1:] = torch.cumsum(cnt, 0)[:-1].long()
    slot = torch.arange(rows.numel(), device=rows.device) - first[t]
    pad = torch.zeros((C, cap, 2), dtype=torch.int32, device=rows.device)
    pad[t, slot, 0] = (((rows % 32) << 16) | ks).to(torch.int32)
    pad[t, slot, 1] = d.contiguous().view(torch.int32)
    return w3, cnt.contiguous(), pad.contiguous(), cap


def _m16_sky2_pack(z, N, K, RT, WK, KBW, LAY):
    """12-bit planes -> sky2 blocks (low bytes [.., 512], nibbles [.., 256]; LAY 2 grid step-major [j][cta][r][w],
    LAY 0 [tile][kb]) + the per-CTA (16 RT rows) exception table (cnt, pad, cap)."""
    T = N // 16
    L, Nb = z["L"], z["Nb"]
    if LAY == 2:
        L = L.view(T // RT, RT, WK, KBW, 512).permute(3, 0, 1, 2, 4)
        Nb = Nb.view(T // RT, RT, WK, KBW, 256).permute(3, 0, 1, 2, 4)
    wa, wn = L.contiguous().view(-1), Nb.contiguous().view(-1)
    ROWS = 16 * RT
    C = N // ROWS
    rows, ks, d = z["rows"], z["ks"], z["d"]
    t = rows // ROWS
    order = torch.argsort(t * 65536 + ks)
    rows, ks, d, t = rows[order], ks[order], d[order], t[order]
    cnt = torch.bincount(t, minlength=C).to(torch.int32)
    cap = max(1, int(cnt.max().item()) if cnt.numel() else 1)
    first = torch.zeros(C, dtype=torch.long, device=rows.device)
    first[1:] = torch.cumsum(cnt, 0)[:-1].long()
    slot = torch.arange(rows.numel(), device=rows.device) - first[t]
    pad = torch.zeros((C, cap, 2), dtype=torch.int32, device=rows.device)
    pad[t, slot, 0] = (((rows % ROWS) << 16) | ks).to(torch.int32)
    pad[t, slot, 1] = d.contiguous().view(torch.int32)
    return wa, wn, cnt.contiguous(), pad.contiguous(), cap


def _m16_prepare(st):
    """Start the block's load_inline build in a thread (it overlaps the earlier builds) and pack the routed layers'
    weights (lossless 12-bit sk3 chunks + exception tables). State in st["m16"]; no other key of st is touched."""
    s = {"sel": {}, "pk": {}, "notes": []}
    st["m16"] = s
    t0 = time.perf_counter()

    def _work():
        try:
            s["ext"], s["t_build"] = _m16_build()
        except Exception as e:  # noqa: BLE001 - any build failure: route nothing
            s["err"] = f"{type(e).__name__}: {e}"

    th = _m16_threading.Thread(target=_work, name="m16-build", daemon=True)
    th.start()
    s["thread"] = th
    zc = {}
    try:
        for layer, m_lo, m_hi, kind, kid in _M16_ROUTE:
            key = (layer, kind, kid)
            if kind == "rz":     # router: FP32 W [256, 8192] -> the allowed BF16 hi + lo planes, mma fragment order
                w32 = st[layer].float().contiguous()
                RT, MT, NW, KBW, D, MINB = _M16_RZ[kid]
                if tuple(w32.shape) != (256, 8192) or m_hi > 8 * MT:
                    s["notes"].append(f"{layer}: shape not served")
                    continue
                hi = w32.to(torch.bfloat16)
                lo = (w32 - hi.float()).to(torch.bfloat16)

                def _frag(v):
                    N, K = v.shape
                    return v.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(-1)
                s["pk"][key] = dict(kind="rz", wh=_frag(hi), wl=_frag(lo), kid=kid, n=256, k=8192, m_lo=m_lo, m_hi=m_hi,
                                    ctr=torch.zeros(128, dtype=torch.int32, device=w32.device), w=w32, layer=layer)
                continue
            if kind == "bf1":   # the unpooler slice (n 1024 at m <= 8): BF16 blocks, grid step-major
                w = st[layer][:1024].contiguous()
                N, K = w.shape
                WK, KBW, D, DX, MINB = _M16_BF1[kid]
                if w.dtype != torch.bfloat16 or N % 16 or K != 32 * WK * KBW or m_hi > 8:
                    s["notes"].append(f"{layer}: shape / dtype not served")
                    continue
                v = w.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7)   # mma A fragments
                v = v.reshape(N // 16, WK, KBW, 512).permute(2, 0, 1, 3)                     # [j][cta][warp]
                s["pk"][key] = dict(kind="bf1", wb=v.contiguous().view(-1), kid=kid, n=N, k=K, m_lo=m_lo,
                                    m_hi=m_hi, w=w, layer=layer)
                continue
            w = st[layer]
            N, K = w.shape
            if kind == "sky2":
                RT, MT, WR, WK, KBW, D, DX, MINB, LAY, EB, EXM, RMAX = _M16_SKY2[kid]
                if w.dtype != torch.bfloat16 or N % (16 * RT) or K != 32 * WK * KBW or m_hi > 8 * MT:
                    s["notes"].append(f"{layer}: shape / dtype not served")
                    continue
                if layer not in zc:
                    zc[layer] = _m16_pack_z12(w)
                z = zc[layer]
                if z is None or z["n_exc"] > _M16_MAX_EXC:
                    s["notes"].append(f"{layer}: 12-bit code refused ({'check failed' if z is None else z['n_exc']})")
                    continue
                wa, wn, cnt, pad, cap = _m16_sky2_pack(z, N, K, RT, WK, KBW, LAY)
                ecols = torch.unique(z["ks"]) if z["n_exc"] else torch.zeros(0, dtype=torch.long, device=w.device)
                s["pk"][key] = dict(kind=kind, wa=wa, wn=wn, cnt=cnt, pad=pad, cap=cap, base=z["base"], kid=kid, n=N,
                                    k=K, m_lo=m_lo, m_hi=m_hi, ecols=ecols, n_exc=z["n_exc"], w=w, layer=layer)
                continue
            if kind == "sk6":
                MT, WK, KBW, D, DX, MINB, RPL, XS = _M16_SK6[kid]
                LAY = 2
            else:
                MT, WK, KBW, D, DX, MINB, LAY, EB = _M16_SK3[kid]
            if w.dtype != torch.bfloat16 or N % 32 or K != 32 * WK * KBW:
                s["notes"].append(f"{layer}: shape / dtype not served")
                continue
            if layer not in zc:
                zc[layer] = _m16_pack_z12(w)
            z = zc[layer]
            if z is None or z["n_exc"] > _M16_MAX_EXC:
                s["notes"].append(f"{layer}: 12-bit code refused ({'check failed' if z is None else z['n_exc']})")
                continue
            w3, cnt, pad, cap = _m16_sk3_pack(z, N, K, WK, KBW, LAY)
            ecols = torch.unique(z["ks"]) if z["n_exc"] else torch.zeros(0, dtype=torch.long, device=w.device)
            s["pk"][key] = dict(kind=kind, w3=w3, cnt=cnt, pad=pad, cap=cap, base=z["base"], kid=kid, n=N, k=K,
                                m_lo=m_lo, m_hi=m_hi, ecols=ecols, n_exc=z["n_exc"], w=w, layer=layer)
    except Exception as e:  # noqa: BLE001 - a packing failure: route nothing
        s["pk"] = {}
        s["notes"].append(f"packing failed: {type(e).__name__}: {e}")
    s["t_prep"] = time.perf_counter() - t0


def _m16_launch(s, p, x, M):
    if p["kind"] == "rz":
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
        r = s["ext"].m16_rz(p["wh"], p["wl"], x, out, p["ctr"], p["kid"], M)
        if r != 0:
            raise RuntimeError(f"block m16: rz launch failed ({r})")
        return out
    out = torch.empty((M, p["n"]), dtype=torch.bfloat16, device=x.device)
    if p["kind"] == "bf1":
        r = s["ext"].m16_bf1(p["wb"], x, out, p["kid"], M, p["n"], p["k"])
    elif p["kind"] == "sky2":
        r = s["ext"].m16_sky2(p["wa"], p["wn"], x, out, p["kid"], M, p["n"], p["k"], p["base"], p["cnt"], p["pad"],
                                p["cap"])
    elif p["kind"] == "sk6":
        r = s["ext"].m16_sk6(p["w3"], x, out, p["kid"], M, p["n"], p["k"], p["base"], p["cnt"], p["pad"], p["cap"])
    else:
        r = s["ext"].m16_sk3(p["w3"], x, out, p["kid"], M, p["n"], p["k"], p["base"], p["cnt"], p["pad"], p["cap"])
    if r != 0:
        raise RuntimeError(f"block m16: {p['kind']} launch failed ({r})")
    return out


def _m16_finish(st):
    """Join the build, then launch every routed (layer, m) once (warm-up: nothing compiles or initialises during
    capture) and check it against an FP64 reference: dense rows (rel. L2 <= 4e-3) and one-nonzero probe rows on
    columns that hold 12-bit exceptions (W's column within 2^-30 absolute). A failing cell is not routed."""
    s = st.get("m16")
    if not isinstance(s, dict):
        return
    t0 = time.perf_counter()
    th = s.pop("thread", None)
    if th is not None:
        th.join()
    if "ext" not in s or s.get("err"):
        print(f"[proj m16] build failed ({s.get('err')}): routes nothing", flush=True)
        s["sel"] = {}
        s["pk"] = {}
        return
    g = torch.Generator(device=st["router"].device).manual_seed(1616)
    sel = {}
    for key, p in s["pk"].items():
        layer = p["layer"]
        w = p["w"]
        N, K = w.shape
        if p["kind"] == "rz" and not s["ext"].m16_rz_resident(p["kid"]):
            s["notes"].append(f"{layer}: the rz grid cannot be co-resident: the default path")
            continue
        for m in range(p["m_lo"], p["m_hi"] + 1):
            try:
                x = torch.randn((m, K), generator=g, device=w.device).to(torch.bfloat16)
                npr = max(1, m // 2)
                ec = p.get("ecols", torch.zeros(0, dtype=torch.long, device=w.device))
                cols = (ec[torch.randint(0, ec.numel(), (npr,), generator=g, device=w.device)] if ec.numel()
                        else torch.randint(0, K, (npr,), generator=g, device=w.device))
                x[:npr].zero_()
                x[torch.arange(npr, device=w.device), cols] = 1.0
                out = _m16_launch(s, p, x, m)
                for _rep in range(2 if p["kind"] == "rz" else 0):   # the counter protocol across calls
                    out = _m16_launch(s, p, x, m)
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                wc = w.t()[cols].double()
                if p["kind"] == "rz":   # hi + lo: ~16 mantissa bits per weight; FP32 out
                    pe = float(((out[:npr].double() - wc).norm(dim=-1) / wc.norm(dim=-1).clamp(min=1e-30)).max())
                    ok = err <= 2e-5 and pe <= 2e-5 and bool(torch.isfinite(out).all())
                else:
                    pe = float((out[:npr].double() - wc).abs().max())
                    ok = err <= 4e-3 and pe <= 2.0 ** -30 and bool(torch.isfinite(out).all())
            except Exception as e:  # noqa: BLE001
                ok, err, pe = False, float("nan"), float("nan")
                s["notes"].append(f"{layer} m {m}: {type(e).__name__}: {e}")
            if ok:
                sel[(layer, m)] = p
            else:
                s["notes"].append(f"{layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the default path")
    torch.cuda.synchronize()
    s["sel"] = sel
    for n in s["notes"]:
        print(f"[proj m16] {n}", flush=True)
    print(f"[proj m16] build {s.get('t_build', 0):.1f} s (thread), prepare {s.get('t_prep', 0):.1f} s, finish "
          f"{time.perf_counter() - t0:.1f} s; {len(sel)} cells: "
          f"{ {ly: sorted(m for (l2, m) in sel if l2 == ly) for ly in sorted(set(p['layer'] for p in s['pk'].values()))} }",
          flush=True)


def _m16_run(data, state):
    """The block's kernel for this (layer, m), or None (the default path runs). Branches on shapes / dtype /
    contiguity only."""
    s = state.get("m16") if isinstance(state, dict) else None
    if not s or not s["sel"]:
        return None
    x = data["x"]
    M = x.shape[0]
    p = s["sel"].get((data["config"]["layer"], M))
    if (p is None or x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16
            or x.shape[1] != p["k"] or data["config"]["n"] != p["n"]):
        return None
    return _m16_launch(s, p, x, M)


# ============================================================================================================
# block router-a: the router (FP32 W [256, 8192] as the allowed BF16 hi + lo
# pair, FP32 accumulation and output) at 33 <= m <= 256 on a NON-swapped split-K wgmma kernel: A = the x tile (64
# tokens x 16 k, TMA box, 128B swizzle), B = 64 W rows of the hi / lo plane (the packed 16 KB hi|lo unit, one bulk
# copy per k-block), D = [64 tokens][64 W rows] in FP32. Grid 4 zero CTAs + 128 compute CTAs (4 n-tiles x m-tiles x S
# K splits, one CTA per SM). Unlike a swap-AB design (two warpgroups each holding the full tile), the
# accumulator rows are tokens, so each warp stages ITS 16 tokens x 64 rows (8-byte shared stores) and red.v4's them (2 rows x 256 B
# per warp instruction) with no CTA-wide staging barrier and no cross-warpgroup sum (kind 0: one consumer
# warpgroup over every k-block); kind 1 = two warpgroups on alternate k-blocks whose same-token warp pairs sum through
# their drained last stages (one 64-thread barrier per pair). Early W ring (producer warp) + x boxes from their own
# warp, output zeroing by zero CTAs with monotonic per-call ready values (tickets c*S..c*S+S-1 per call, a waiter needs ready >= c + 1, never satisfied by an earlier call). Everything is
# checked against FP64 in prepare (dense + one-hot probe rows, every routed m, three calls each); a failing m or a build
# / residency failure keeps the default path. Names: _router_a_* / _ROUTER_A_*, extension proj_router_a*, C++ router_a.
import threading as _router_a_threading

# layer -> (m_lo, m_hi): narrow the claim here (one-line edit); _router_a_run returns None outside
_ROUTER_A_ROUTE = {"router": (9, 256)}
# (m_lo, m_hi, kind, S): kind 0 = one consumer warpgroup, 1 = two (S = K splits, grid 4 + 4 ceil(m / 64) S); kind 2 =
# skt with 4 dedicated zero CTAs (m <= 16; S unused)
_ROUTER_A_KIND = ((9, 16, 2, 0), (33, 64, 0, 22), (65, 128, 0, 12), (129, 192, 1, 10), (193, 256, 1, 8))
_ROUTER_A_CU = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace router_a {
#define RTA_DEVI __device__ __forceinline__

RTA_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RTA_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
RTA_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
RTA_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
RTA_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
RTA_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
RTA_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  (void)pol;   // x boxes carry no L2 cache hint (no evict_last line, nothing to release)
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
RTA_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
RTA_DEVI uint64_t pol_xn() { return 0; }   // unused (the x boxes carry no L2 cache hint)
RTA_DEVI uint64_t desc_sw128(const void* p) {
  const uint64_t a = smem_u32(p);
  return ((a & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
RTA_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
RTA_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> RTA_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NA> RTA_DEVI void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <int N> struct Mma;
template <> struct Mma<64> {
  static RTA_DEVI void run(float (&d)[32], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b));
  }
};
template <> struct Mma<128> {
  static RTA_DEVI void run(float (&d)[64], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b));
  }
};

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}


namespace w1 {

constexpr int WPL = 64 * 128;   // one plane of one unit: 64 W rows x 64 k, 128B-swizzled (8 KB)
constexpr int NTHR = 224;
constexpr int SPITCH = 72;      // staging row pitch (floats): 8-byte shared stores and 16-byte shared loads conflict-free

template <int TM, int STAGES>
__global__ void __launch_bounds__(224, 1)
rtn_main(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, float* __restrict__ out,
         int M, int m_tiles, int S, int KB, unsigned* __restrict__ ctr, int Z, unsigned long long* __restrict__ ts) {
  // Zeroing protocol: Z zero CTAs zero the output tiles and publish ready[tile] = zero-call count + 1; every
  // compute CTA's helper takes a ticket on ctr[tile] (call c draws [c S, (c + 1) S)) and waits for ready >= c + 1.
  // Named barriers: 3 = stage-barrier inits visible to consumers + x warp (192), 4 = rdy init visible (160).
  constexpr int XB = TM * 128;
  constexpr int STAGE = 2 * WPL + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  uint64_t* rdy = empty + STAGES;
  float* stg = reinterpret_cast<float*>(smem + STAGES * STAGE + 256);   // [4 warps][16 tokens][SPITCH]
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  if ((int)blockIdx.x < Z) {   // zero CTA z: zeroes tiles z, z + Z, ... and publishes them
    const int z = blockIdx.x;
    const int ntiles = 4 * m_tiles;
    const int ntz = (ntiles - z + Z - 1) / Z;   // <= 16 < 224
    unsigned zc = 0;
    if (tid < ntz) zc = atomicAdd(ctr + 128 + z + tid * Z, 1u);
    for (int q = 0; q < ntz; ++q) {
      const int t2 = z + q * Z;
      const int mt2 = t2 >> 2, nt2 = t2 & 3;
      const int mlim2 = M - mt2 * TM;
      float4* oz = reinterpret_cast<float4*>(out + (size_t)(mt2 * TM) * 256 + nt2 * 64);
      for (int i = tid; i < TM * 16; i += NTHR) {
        const int r = i >> 4;
        if (r < mlim2) oz[(size_t)r * 64 + (i & 15)] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();
    if (tid < ntz) {
      __threadfence();
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctr + 64 + z + tid * Z), "r"(zc + 1u) : "memory");
    }
    return;
  }
  int b = (int)blockIdx.x - Z;
  const int nt = b & 3;
  b >>= 2;
  const int mt = b % m_tiles;
  const int split = b / m_tiles;
  const int tile = mt * 4 + nt;
  const int kb0 = (split * KB) / S;
  const int kb1 = ((split + 1) * KB) / S;
  const int nkb = kb1 - kb0;
  const int nfirst = nkb < STAGES ? nkb : STAGES;
  if (warp_id == 4) {   // producer warp: thread 128 inits the stage barriers, releases the consumers, streams W
    if (tid == 128) {
#pragma unroll
      for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }   // 4 consumer warps
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 3, 192;" ::: "memory");
    if (tid == 128) {
      const uint64_t pw = pol_first();
      for (int it = 0; it < nfirst; ++it) {
        mbar_expect_tx(&full[it], STAGE);   // W + x bytes; the x box of the first ring comes from warp 5
        bulk_g2s(smem + it * STAGE, wpk + ((size_t)nt * KB + kb0 + it) * (2 * WPL), 2 * WPL, &full[it], pw);
      }
      const uint64_t px = pol_xn();
      for (int it = nfirst; it < nkb; ++it) {
        const int s = it % STAGES;
        mbar_wait(&empty[s], ((it / STAGES) - 1) & 1);
        mbar_expect_tx(&full[s], STAGE);
        uint8_t* st = smem + s * STAGE;
        const int kb = kb0 + it;
        bulk_g2s(st, wpk + ((size_t)nt * KB + kb) * (2 * WPL), 2 * WPL, &full[s], pw);
        tma_2d(st + 2 * WPL, &tmx, kb * 64, mt * TM, &full[s], px);
      }
    }
    return;
  }
  if (warp_id == 5) {   // x warp: tensor-map prefetch at entry, x boxes of the first ring once the barriers exist
    if (tid == 160) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    asm volatile("bar.sync 3, 192;" ::: "memory");
    if (tid == 160) {
      const uint64_t px = pol_xn();
      for (int it = 0; it < nfirst; ++it)
        tma_2d(smem + it * STAGE + 2 * WPL, &tmx, (kb0 + it) * 64, mt * TM, &full[it], px);
    }
    return;
  }
  if (warp_id == 6) {   // helper warp: ticket + ready barrier at entry, then wait for the zero CTA's ready value
    unsigned ticket = 0;
    if (tid == 192) {
      ticket = atomicAdd(ctr + tile, 1u);   // tickets of one call: [c*S, (c+1)*S)
      mbar_init(rdy, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 4, 160;" ::: "memory");
    if (tid == 192) {
      const unsigned target = ticket / (unsigned)S + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + tile) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(rdy);
    }
    return;
  }
  asm volatile("bar.sync 3, 192;" ::: "memory");
  const int mlim = M - mt * TM;
  // consumer warpgroup: D[TM tokens][64 W rows] += x . Whi^T + x . Wlo^T over every k-block (A = x, B = W)
  const int warp = tid >> 5, lane = tid & 31;
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  float* sw = stg + warp * (16 * SPITCH);
  const int g = lane >> 2, q4 = lane & 3;
  // pass 0 = the epilogue with every memory access predicated off (`real` is opaque to the compiler so the
  // same instructions run in both passes), pass 1 = main loop + the real epilogue
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  int real;
  asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
  if (real) {
  for (int it = 0; it < nkb; ++it) {
    const int s = it % STAGES;
    mbar_wait(&full[s], (it / STAGES) & 1);
    uint8_t* st = smem + s * STAGE;
    const uint64_t dh = desc_sw128(st), dl = desc_sw128(st + WPL), dx = desc_sw128(st + 2 * WPL);
    fence_acc(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      Mma<64>::run(acc, dx + 2 * kk, dh + 2 * kk);
      Mma<64>::run(acc, dx + 2 * kk, dl + 2 * kk);
    }
    wg_commit();
    wg_wait<1>();
    fence_acc(acc);
    if (it >= 1 && lane == 0) mbar_arrive(&empty[(it - 1) % STAGES]);
  }
  wg_wait<0>();
  fence_acc(acc);
  asm volatile("bar.sync 4, 160;" ::: "memory");   // warp 6 initialized rdy
  mbar_wait(rdy, 0);
  }
  // per-warp staging: the warp's 16 tokens x 64 W rows; acc[4j + r]: token 16 warp + g + 8 (r >> 1), row 8 j + 2 q4 + (r & 1)
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (real) {
      *reinterpret_cast<float2*>(sw + g * SPITCH + 8 * j + 2 * q4) = make_float2(acc[4 * j], acc[4 * j + 1]);
      *reinterpret_cast<float2*>(sw + (g + 8) * SPITCH + 8 * j + 2 * q4) = make_float2(acc[4 * j + 2], acc[4 * j + 3]);
    }
  }
  __syncwarp();
  const int c4 = (lane & 15) * 4;
  float* obase = out + (size_t)(mt * TM + 16 * warp) * 256 + nt * 64 + c4;
  const int rlim = mlim - 16 * warp;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int r = (lane >> 4) + 2 * k;
    if (real && r < rlim) {
      const float4 v = *reinterpret_cast<const float4*>(sw + r * SPITCH + c4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(obase + (size_t)r * 256), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
  }
}

template <int TM>
static int launch_t(const void* x, const void* wpk, float* out, int M, int S, int Zreq, unsigned* ctr, cudaStream_t st, unsigned long long* ts) {
  constexpr int STAGE = 2 * WPL + TM * 128;
  constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
  const int smem = STAGES * STAGE + 1024 + 256 + 4 * 16 * SPITCH * 4;
  if (get_encode()) return -1;
  CUtensorMap map;
  cuuint64_t dims[2] = {8192u, (cuuint64_t)M};
  cuuint64_t strides[1] = {8192u * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)TM};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  auto k = rtn_main<TM, STAGES>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  const int m_tiles = (M + TM - 1) / TM;
  const int compute = 4 * m_tiles * S;
  const int Z = Zreq < 132 - compute ? Zreq : 132 - compute;
  if (Z < 1 || m_tiles * 4 > 64) return -3;   // co-residency (one CTA per SM, >= 1 zero CTA) and counter block size
  k<<<Z + compute, NTHR, smem, st>>>(map, reinterpret_cast<const uint8_t*>(wpk), out, M, m_tiles, S, 128, ctr, Z, ts);
  return (int)cudaGetLastError();
}
static int launchn(int64_t x, int64_t wpk, int64_t out, int M, int TMQ, int S, int64_t ctr, int64_t stream, int64_t tsp) {
  unsigned long long* ts = reinterpret_cast<unsigned long long*>(tsp);
  unsigned* c = reinterpret_cast<unsigned*>(ctr) + (size_t)M * 256;   // this m's counter block
  const int TM = TMQ % 1000, Z = TMQ / 1000 ? TMQ / 1000 : 4;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (TM == 64) return launch_t<64>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk),
                                    reinterpret_cast<float*>(out), M, S, Z, c, st, ts);
  return -2;
}
}  // namespace w1

namespace w2 {

constexpr int WPL = 64 * 128;   // one plane of one unit: 64 W rows x 64 k, 128B-swizzled (8 KB)
constexpr int NTHR = 352;
constexpr int SPITCH = 72;      // staging row pitch (floats): 8-byte shared stores and 16-byte shared loads conflict-free

template <int TM, int STAGES>
__global__ void __launch_bounds__(352, 1)
rtn2_main(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, float* __restrict__ out,
         int M, int m_tiles, int S, int KB, unsigned* __restrict__ ctr, int Z, unsigned long long* __restrict__ ts) {
  // Zeroing protocol: Z zero CTAs zero the output tiles and publish ready[tile] = zero-call count + 1; every
  // compute CTA's helper takes a ticket on ctr[tile] (call c draws [c S, (c + 1) S)) and waits for ready >= c + 1.
  // Named barriers: 3 = stage-barrier inits visible to consumers + x warp (320), 4 = rdy init visible (288),
  // 5 + w = epilogue pair (warp w of each WG, 64).
  constexpr int XB = TM * 128;
  constexpr int STAGE = 2 * WPL + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  uint64_t* rdy = empty + STAGES;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  if ((int)blockIdx.x < Z) {   // zero CTA z: zeroes tiles z, z + Z, ... and publishes them
    const int z = blockIdx.x;
    const int ntiles = 4 * m_tiles;
    const int ntz = (ntiles - z + Z - 1) / Z;   // <= 16 < 352
    unsigned zc = 0;
    if (tid < ntz) zc = atomicAdd(ctr + 128 + z + tid * Z, 1u);
    for (int q = 0; q < ntz; ++q) {
      const int t2 = z + q * Z;
      const int mt2 = t2 >> 2, nt2 = t2 & 3;
      const int mlim2 = M - mt2 * TM;
      float4* oz = reinterpret_cast<float4*>(out + (size_t)(mt2 * TM) * 256 + nt2 * 64);
      for (int i = tid; i < TM * 16; i += NTHR) {
        const int r = i >> 4;
        if (r < mlim2) oz[(size_t)r * 64 + (i & 15)] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();
    if (tid < ntz) {
      __threadfence();
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctr + 64 + z + tid * Z), "r"(zc + 1u) : "memory");
    }
    return;
  }
  int b = (int)blockIdx.x - Z;
  const int nt = b & 3;
  b >>= 2;
  const int mt = b % m_tiles;
  const int split = b / m_tiles;
  const int tile = mt * 4 + nt;
  const int kb0 = (split * KB) / S;
  const int kb1 = ((split + 1) * KB) / S;
  const int nkb = kb1 - kb0;
  const int nfirst = nkb < STAGES ? nkb : STAGES;
  if (warp_id == 8) {   // producer warp: thread 256 inits the stage barriers, releases the consumers, streams W
    if (tid == 256) {
#pragma unroll
      for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }   // one WG per stage
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 3, 320;" ::: "memory");
    if (tid == 256) {
      const uint64_t pw = pol_first();
      for (int it = 0; it < nfirst; ++it) {
        mbar_expect_tx(&full[it], STAGE);   // W + x bytes; the x box of the first ring comes from warp 9
        bulk_g2s(smem + it * STAGE, wpk + ((size_t)nt * KB + kb0 + it) * (2 * WPL), 2 * WPL, &full[it], pw);
      }
      const uint64_t px = pol_xn();
      for (int it = nfirst; it < nkb; ++it) {
        const int s = it % STAGES;
        mbar_wait(&empty[s], ((it / STAGES) - 1) & 1);
        mbar_expect_tx(&full[s], STAGE);
        uint8_t* st = smem + s * STAGE;
        const int kb = kb0 + it;
        bulk_g2s(st, wpk + ((size_t)nt * KB + kb) * (2 * WPL), 2 * WPL, &full[s], pw);
        tma_2d(st + 2 * WPL, &tmx, kb * 64, mt * TM, &full[s], px);
      }
    }
    return;
  }
  if (warp_id == 9) {   // x warp: tensor-map prefetch at entry, x boxes of the first ring once the barriers exist
    if (tid == 288) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    asm volatile("bar.sync 3, 320;" ::: "memory");
    if (tid == 288) {
      const uint64_t px = pol_xn();
      for (int it = 0; it < nfirst; ++it)
        tma_2d(smem + it * STAGE + 2 * WPL, &tmx, (kb0 + it) * 64, mt * TM, &full[it], px);
    }
    return;
  }
  if (warp_id == 10) {   // helper warp: ticket + ready barrier at entry, then wait for the zero CTA's ready value
    unsigned ticket = 0;
    if (tid == 320) {
      ticket = atomicAdd(ctr + tile, 1u);   // tickets of one call: [c*S, (c+1)*S)
      mbar_init(rdy, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 4, 288;" ::: "memory");
    if (tid == 320) {
      const unsigned target = ticket / (unsigned)S + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + tile) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(rdy);
    }
    return;
  }
  asm volatile("bar.sync 3, 320;" ::: "memory");
  const int mlim = M - mt * TM;
  // consumer warpgroups 0 / 1: D[TM tokens][64 W rows] += x . Whi^T + x . Wlo^T over k-blocks it = wg, wg + 2, ...
  const int warp = tid >> 5, lane = tid & 31, wg = tid >> 7, wl = warp & 3;
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  const int g = lane >> 2, q4 = lane & 3;
  // pass 0 = the epilogue with every memory access predicated off (`real` is opaque to the compiler so the
  // same instructions run in both passes), pass 1 = main loop + the real epilogue
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  int real;
  asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
  if (real) {
  for (int it = wg; it < nkb; it += 2) {
    const int s = it % STAGES;
    mbar_wait(&full[s], (it / STAGES) & 1);
    uint8_t* st = smem + s * STAGE;
    const uint64_t dh = desc_sw128(st), dl = desc_sw128(st + WPL), dx = desc_sw128(st + 2 * WPL);
    fence_acc(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      Mma<64>::run(acc, dx + 2 * kk, dh + 2 * kk);
      Mma<64>::run(acc, dx + 2 * kk, dl + 2 * kk);
    }
    wg_commit();
    wg_wait<1>();
    fence_acc(acc);
    if (it >= 2 && lane == 0) mbar_arrive(&empty[(it - 2) % STAGES]);
  }
  wg_wait<0>();
  fence_acc(acc);
  asm volatile("bar.sync 4, 288;" ::: "memory");   // warp 10 initialized rdy
  mbar_wait(rdy, 0);
  }
  // this WG's last stage is drained (its own last k-block, wgmma waited; no copy targets it any more): stage the
  // warp's 16 tokens x 64 W rows there; acc[4j + r]: token 16 warp + g + 8 (r >> 1), row 8 j + 2 q4 + (r & 1)
  const int lst0 = (nkb - 1) - ((nkb - 1) & 1), lst1 = (nkb - 1) - (nkb & 1);   // last k-block of WG0 / WG1 (nkb >= 2)
  float* sw = reinterpret_cast<float*>(smem + ((wg ? lst1 : lst0) % STAGES) * STAGE) + wl * (16 * SPITCH);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (real) {
      *reinterpret_cast<float2*>(sw + g * SPITCH + 8 * j + 2 * q4) = make_float2(acc[4 * j], acc[4 * j + 1]);
      *reinterpret_cast<float2*>(sw + (g + 8) * SPITCH + 8 * j + 2 * q4) = make_float2(acc[4 * j + 2], acc[4 * j + 3]);
    }
  }
  asm volatile("bar.sync %0, 64;" :: "r"(5 + wl) : "memory");   // the pair's tiles are staged
  const float* s0 = reinterpret_cast<const float*>(smem + (lst0 % STAGES) * STAGE) + wl * (16 * SPITCH);
  const float* s1 = reinterpret_cast<const float*>(smem + (lst1 % STAGES) * STAGE) + wl * (16 * SPITCH);
  const int c4 = (lane & 15) * 4;
  float* obase = out + (size_t)(mt * TM + 16 * wl) * 256 + nt * 64 + c4;
  const int rlim = mlim - 16 * wl;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = 8 * wg + (lane >> 4) + 2 * k;
    if (real && r < rlim) {
      const float4 a = *reinterpret_cast<const float4*>(s0 + r * SPITCH + c4);
      const float4 b2 = *reinterpret_cast<const float4*>(s1 + r * SPITCH + c4);
      const float4 v = make_float4(a.x + b2.x, a.y + b2.y, a.z + b2.z, a.w + b2.w);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(obase + (size_t)r * 256), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
  }
}

template <int TM>
static int launch_t(const void* x, const void* wpk, float* out, int M, int S, int Zreq, unsigned* ctr, cudaStream_t st, unsigned long long* ts) {
  constexpr int STAGE = 2 * WPL + TM * 128;
  constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
  const int smem = STAGES * STAGE + 1024 + 256;
  static_assert(4 * 16 * SPITCH * 4 <= STAGE, "epilogue staging must fit in one stage");
  static_assert(STAGES % 2 == 0, "each stage must belong to one consumer warpgroup (alternate k-blocks)");
  if (get_encode()) return -1;
  CUtensorMap map;
  cuuint64_t dims[2] = {8192u, (cuuint64_t)M};
  cuuint64_t strides[1] = {8192u * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)TM};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  auto k = rtn2_main<TM, STAGES>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  const int m_tiles = (M + TM - 1) / TM;
  const int compute = 4 * m_tiles * S;
  const int Z = Zreq < 132 - compute ? Zreq : 132 - compute;
  if (Z < 1 || m_tiles * 4 > 64) return -3;   // co-residency (one CTA per SM, >= 1 zero CTA) and counter block size
  k<<<Z + compute, NTHR, smem, st>>>(map, reinterpret_cast<const uint8_t*>(wpk), out, M, m_tiles, S, 128, ctr, Z, ts);
  return (int)cudaGetLastError();
}
static int launchn(int64_t x, int64_t wpk, int64_t out, int M, int TMQ, int S, int64_t ctr, int64_t stream, int64_t tsp) {
  unsigned long long* ts = reinterpret_cast<unsigned long long*>(tsp);
  unsigned* c = reinterpret_cast<unsigned*>(ctr) + (size_t)M * 256;   // this m's counter block
  const int TM = TMQ % 1000, Z = TMQ / 1000 ? TMQ / 1000 : 4;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (TM == 64) return launch_t<64>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk),
                                    reinterpret_cast<float*>(out), M, S, Z, c, st, ts);
  return -2;
}
}  // namespace w2

namespace z1 {

__device__ __forceinline__ uint4 ldg_nc4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int RT, int MT, int NW, int KBW, int D, int MINB, bool ZFIRST>
__global__ void __launch_bounds__((NW + 1) * 32, MINB)
sktz_kernel(const uint4* __restrict__ Wh, const uint4* __restrict__ Wl, const __nv_bfloat16* __restrict__ x,
           float* __restrict__ out, int M, int ldx, int KB, unsigned* __restrict__ ctr) {
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16;
  constexpr int LDC = ROWS + 4;
  constexpr int NC = NW * 32;
  extern __shared__ float red[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int CS = KB / (NW * KBW);
  const int NCMP = CS * (256 / ROWS);
  const int ZX = (int)gridDim.x - NCMP;
  const int bz = ZFIRST ? (int)blockIdx.x : (int)blockIdx.x - NCMP;   // zero-CTA index if 0 <= bz < ZX
  if (bz >= 0 && bz < ZX) {   // zero CTA: row tiles bz, bz + ZX, ...
    const int ntz = (256 / ROWS - bz + ZX - 1) / ZX;
    unsigned zc = 0;
    if (tid < ntz) zc = atomicAdd(ctr + 128 + bz + tid * ZX, 1u);
    for (int u = 0; u < ntz; ++u) {
      const int rz = bz + u * ZX;
      float4* oz = reinterpret_cast<float4*>(out);
      for (int i = tid; i < M * (ROWS / 4); i += (NW + 1) * 32) {
        const int tok = i / (ROWS / 4), c = i - tok * (ROWS / 4);
        oz[((size_t)tok * 256 + rz * ROWS) / 4 + c] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();
    if (tid < ntz) {
      __threadfence();
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctr + 64 + bz + tid * ZX), "r"(zc + 1u) : "memory");
    }
    return;
  }
  const int bc = ZFIRST ? (int)blockIdx.x - ZX : (int)blockIdx.x;
  const int q = bc % CS, rg = bc / CS;
  const int n0 = rg * ROWS;
  if (warp == NW) {   // helper warp
    if (lane == 0) {
      const unsigned ticket = atomicAdd(ctr + rg, 1u);   // tickets of one call: [c CS, (c + 1) CS)
      const unsigned target = ticket / (unsigned)CS + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + rg) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(32);
      }
    }
    __syncwarp();
    bar_arrive(1, NC + 32);
    return;
  }
  const int blk0 = (q * NW + warp) * KBW;
  const size_t wo = ((size_t)(rg * RT) * KB + blk0) * 64 + lane;
  const uint4* wh = Wh + wo;
  const uint4* wl = Wl + wo;
  const uint4* xr[MT];
  bool xok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tok = m * 8 + g;
    xok[m] = tok < M;
    xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tok : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  }
  uint4 wr[DD][RT][4];
  uint4 xq[DD][MT];
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      wr[j][r][0] = ldg_nc4(wh + ((size_t)r * KB + j) * 64);
      wr[j][r][1] = ldg_nc4(wh + ((size_t)r * KB + j) * 64 + 32);
      wr[j][r][2] = ldg_nc4(wl + ((size_t)r * KB + j) * 64);
      wr[j][r][3] = ldg_nc4(wl + ((size_t)r * KB + j) * 64 + 32);
    }
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 4; ++h)
          mma16816(acc[r][m], wr[s][r][h].x, wr[s][r][h].y, wr[s][r][h].z, wr[s][r][h].w,
                   (h & 1) ? xq[s][m].z : xq[s][m].x, (h & 1) ? xq[s][m].w : xq[s][m].y);
      }
    if (j + DD < KBW) {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        wr[s][r][0] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][1] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64 + 32);
        wr[s][r][2] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][3] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64 + 32);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[s][m] = xok[m] ? __ldg(xr[m] + (j + DD) * 4) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  float* rp = red + (size_t)warp * EPW + lane;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) rp[((r * MT + m) * 4 + c) * 32] = acc[r][m][c];
  bar_sync(2, NC);
  float* sC = red + (size_t)NW * EPW;
  for (int e = tid; e < EPW; e += NC) {
    float sacc = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) sacc += red[w * EPW + e];
    const int ln = e & 31, c = (e >> 5) & 3, rm = e >> 7;
    const int r = rm / MT, m = rm % MT;
    const int row = r * 16 + (ln >> 2) + ((c >> 1) << 3);
    const int tok = m * 8 + 2 * (ln & 3) + (c & 1);
    sC[tok * LDC + row] = sacc;
  }
  bar_sync(1, NC + 32);
  for (int i = tid; i < M * (ROWS / 4); i += NC) {
    const int tok = i / (ROWS / 4), c = (i - tok * (ROWS / 4)) * 4;
    const float4 v = *reinterpret_cast<const float4*>(sC + tok * LDC + c);
    float* p = out + (size_t)tok * 256 + n0 + c;
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
  }
}

// m 9..16: skt (one-shot register-ring split-K hi|lo mma.sync stream, RT 1 MT 2 NW 8 KBW 2, CS 16 x 16 row tiles = 256
// CTAs, 2 / SM) with 4 dedicated zero CTAs FIRST in a 1-D grid (260 CTAs, co-residency checked in prepare).
int launchs(int64_t wh, int64_t wl, int64_t x, int64_t out, int M, int ldx, int64_t ctr, int64_t stream) {
  constexpr int RT = 1, MT = 2, NW = 8, KBW = 2, D = 2, MINB = 2, ZXC = 4;
  const int KB = 256;
  const int CS = KB / (NW * KBW);
  const int smem = (NW * RT * MT * 128 + MT * 8 * (RT * 16 + 4)) * 4;
  auto k = sktz_kernel<RT, MT, NW, KBW, D, MINB, true>;
  static bool init = false;
  if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
               init = true; }
  if (M > 8 * MT || M < 1) return -1;
  k<<<CS * (256 / (16 * RT)) + ZXC, (NW + 1) * 32, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint4*>(wh), reinterpret_cast<const uint4*>(wl), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<float*>(out), M, ldx, KB, reinterpret_cast<unsigned*>(ctr));
  return (int)cudaGetLastError();
}
int resident_s(int grid) {
  constexpr int RT = 1, MT = 2, NW = 8, KBW = 2, D = 2, MINB = 2;
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
  const int smem = (NW * RT * MT * 128 + MT * 8 * (RT * 16 + 4)) * 4;
  auto k = sktz_kernel<RT, MT, NW, KBW, D, MINB, true>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, (NW + 1) * 32, smem) != cudaSuccess) return 0;
  return (long long)per_sm * sms >= (long long)grid ? 1 : 0;
}
}  // namespace z1

// kind 0: rtn (one consumer warpgroup), 1: rtn2 (two, alternate k-blocks); TM 64 tokens, S K splits (>= 2 k-blocks
// each), Z = 4 zero CTAs: grid 4 + 4 m-tiles S <= 132, one CTA per SM (checked by resident() in prepare).
int launch(int64_t x, int64_t wpk, int64_t out, int M, int kind, int S, int64_t ctr, int64_t stream) {
  if (M < 1 || M > 256) return -1;
  const int mt = (M + 63) / 64;
  if (S < 1 || 4 + 4 * mt * S > 132 || 128 / S < 2) return -3;
  if (kind == 0) return w1::launchn(x, wpk, out, M, 4064, S, ctr, stream, 0);
  if (kind == 1) return w2::launchn(x, wpk, out, M, 4064, S, ctr, stream, 0);
  return -4;
}
// 1 if a grid of `grid` CTAs of kernel `kind` is co-resident on this GPU (the zeroing protocol relies on it), else 0
int resident(int kind, int grid) {
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
  if (kind == 0) {
    constexpr int STAGE = 2 * w1::WPL + 64 * 128;
    constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
    const int smem = STAGES * STAGE + 1024 + 256 + 4 * 16 * w1::SPITCH * 4;
    auto k = w1::rtn_main<64, STAGES>;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, w1::NTHR, smem) != cudaSuccess) return 0;
  } else if (kind == 1) {
    constexpr int STAGE = 2 * w2::WPL + 64 * 128;
    constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
    const int smem = STAGES * STAGE + 1024 + 256;
    auto k = w2::rtn2_main<64, STAGES>;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, w2::NTHR, smem) != cudaSuccess) return 0;
  } else {
    return 0;
  }
  return (long long)per_sm * sms >= (long long)grid ? 1 : 0;
}
}  // namespace router_a
"""
_ROUTER_A_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
namespace router_a {
int launch(int64_t x, int64_t wpk, int64_t out, int M, int kind, int S, int64_t ctr, int64_t stream);
int resident(int kind, int grid);
namespace z1 {
int launchs(int64_t wh, int64_t wl, int64_t x, int64_t out, int M, int ldx, int64_t ctr, int64_t stream);
int resident_s(int grid);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &router_a::launch, "router-a: split-K hi|lo wgmma router (33 <= m <= 256), FP32 out, in-kernel zeroing");
  m.def("resident", &router_a::resident, "router-a: 1 if the grid is co-resident");
  m.def("launchs", &router_a::z1::launchs, "router-a: skt + zero CTAs (9 <= m <= 16)");
  m.def("resident_s", &router_a::z1::resident_s, "router-a: 1 if the skt-z grid is co-resident");
}
"""
_router_a_EXT = None


def _router_a_build():
    from torch.utils.cpp_extension import CUDA_HOME
    t0 = time.perf_counter()
    inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
    ext = load_inline(name="proj_router_a", cpp_sources=[_ROUTER_A_CPP], cuda_sources=[_ROUTER_A_CU],
                      extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                      extra_include_paths=[inc], extra_ldflags=["-lcuda"], no_implicit_headers=True, verbose=False)
    return ext, time.perf_counter() - t0


def _router_a_pack(hi, lo):
    """hi, lo [256, 8192] bf16 -> [4 n-tiles][128 k-blocks][2 planes][64 rows][64]: every 128-byte row 16-byte-chunk
    swizzled (chunk c of row r stored at c ^ (r % 8)), the smem image of a 128B-swizzle box; one contiguous 16 KB unit
    per (n-tile, k-block). A permutation of the values (checked by unpacking)."""
    def one(w):
        n, k = w.shape
        nt, kb = n // 64, k // 64
        v = w.view(nt, 64, kb, 8, 8).permute(0, 2, 1, 3, 4)
        r = torch.arange(64, device=w.device).view(64, 1)
        p = torch.arange(8, device=w.device).view(1, 8)
        idx = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(nt, kb, 64, 8, 8)
        return torch.gather(v, 3, idx)
    wpk = torch.stack([one(hi), one(lo)], dim=2).contiguous()
    r = torch.arange(64, device=hi.device).view(64, 1)
    p = torch.arange(8, device=hi.device).view(1, 8)
    inv = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(4, 128, 64, 8, 8)
    for i, w in enumerate((hi, lo)):
        u = torch.empty_like(wpk[:, :, i].reshape(4, 128, 64, 8, 8))
        u.scatter_(3, inv, wpk[:, :, i].reshape(4, 128, 64, 8, 8))
        if not torch.equal(u.permute(0, 2, 1, 3, 4).reshape(256, 8192), w):
            return None
    return wpk


def _router_a_pack_sk(w):
    """W [N, K] bf16 -> [N/16][K/32][j 2][g 8][t 4][r2 2][h 2][e 2] (row = 16 tile + 8 h + g, k = 32 b + 8 t + 4 j +
    2 r2 + e): mma A fragments in lane order; a permutation of the same BF16 values (checked by inverting)."""
    N, K = w.shape
    v = w.contiguous().view(N // 16, 2, 8, K // 32, 4, 2, 2, 2)
    pk = v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
    if not torch.equal(pk.permute(0, 6, 3, 1, 4, 2, 5, 7).reshape(N, K), w):
        return None
    return pk.view(-1)


def _router_a_prepare(st):
    """Start the build in a thread (it overlaps the other builds) and pack the router's hi | lo planes. State in
    st["router_a"]; no other key of st is touched."""
    s = {"sel": {}, "notes": []}
    st["router_a"] = s
    t0 = time.perf_counter()

    def _work():
        try:
            s["ext"], s["t_build"] = _router_a_build()
        except Exception as e:  # noqa: BLE001 - any build failure: route nothing
            s["err"] = f"{type(e).__name__}: {e}"

    th = _router_a_threading.Thread(target=_work, name="router_a-build", daemon=True)
    th.start()
    s["thread"] = th
    try:
        w = st["router"]
        if tuple(w.shape) == (256, 8192) and w.dtype == torch.float32:
            w = w.contiguous()
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            s["wpk"] = _router_a_pack(hi, lo)
            s["ctr"] = torch.zeros(257 * 256, dtype=torch.int32, device=w.device)   # per-m counter blocks, zero at start
            if any(k[2] == 2 for k in _ROUTER_A_KIND):
                s["skh"], s["skl"] = _router_a_pack_sk(hi), _router_a_pack_sk(lo)
                s["sctr"] = torch.zeros(256, dtype=torch.int32, device=w.device)   # skt-z tickets / ready / zero calls
    except Exception as e:  # noqa: BLE001
        s["notes"].append(f"pack failed: {type(e).__name__}: {e}")
        s.pop("wpk", None)
    s["t_prep"] = time.perf_counter() - t0


def _router_a_finish(st):
    """Join the build, check co-residency, then run every routed m three times (warm-up: nothing compiles or
    initialises during capture; the counter protocol across calls) and check the last output against FP64: dense rows
    (rel. L2 <= 2e-5) and one-hot probe rows (= W's column, rel. <= 2e-5); a failing m keeps the default path."""
    s = st.get("router_a")
    if not isinstance(s, dict):
        return
    t0 = time.perf_counter()
    th = s.pop("thread", None)
    if th is not None:
        th.join()
    if "ext" not in s or s.get("err") or s.get("wpk") is None:
        print(f"[proj router-a] build / pack failed ({s.get('err')}; {s['notes']}): routes nothing", flush=True)
        s["sel"] = {}
        return
    global _router_a_EXT
    _router_a_EXT = s["ext"]
    w = st["router"].contiguous()
    dev = w.device
    m_lo, m_hi = _ROUTER_A_ROUTE.get("router", (1, 0))
    g = torch.Generator(device=dev).manual_seed(2626)
    sel = {}
    for k_lo, k_hi, kind, S in _ROUTER_A_KIND:
        grid = 4 + 4 * ((k_hi + 63) // 64) * S
        if kind == 2 and (s.get("skh") is None or s.get("skl") is None or not s["ext"].resident_s(260)):
            s["notes"].append(f"kind 2: pack failed or the 260-CTA grid is not co-resident: the default path at m {k_lo}..{k_hi}")
            continue
        if kind != 2 and not s["ext"].resident(kind, grid):
            s["notes"].append(f"kind {kind}: the {grid}-CTA grid is not co-resident: the default path at m {k_lo}..{k_hi}")
            continue
        for m in range(max(k_lo, m_lo), min(k_hi, m_hi) + 1):
            try:
                x = torch.randn((m, 8192), generator=g, device=dev).to(torch.bfloat16)
                npr = max(1, m // 4)
                cols = torch.randint(0, 8192, (npr,), generator=g, device=dev)
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                for _rep in range(3):
                    out = torch.empty((m, 256), dtype=torch.float32, device=dev)
                    if kind == 2:
                        rc = s["ext"].launchs(s["skh"].data_ptr(), s["skl"].data_ptr(), x.data_ptr(), out.data_ptr(), m,
                                              x.stride(0), s["sctr"].data_ptr(), torch.cuda.current_stream(dev).cuda_stream)
                    else:
                        rc = s["ext"].launch(x.data_ptr(), s["wpk"].data_ptr(), out.data_ptr(), m, kind, S,
                                             s["ctr"].data_ptr(), torch.cuda.current_stream(dev).cuda_stream)
                    if rc != 0:
                        raise RuntimeError(f"launch rc {rc}")
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                wc = w.t()[cols].double()
                pe = float(((out[:npr].double() - wc).norm(dim=-1) / wc.norm(dim=-1).clamp(min=1e-30)).max())
                ok = err <= 2e-5 and pe <= 2e-5 and bool(torch.isfinite(out).all())
            except Exception as e:  # noqa: BLE001
                ok, err, pe = False, float("nan"), float("nan")
                s["notes"].append(f"m {m}: {type(e).__name__}: {e}")
            if ok:
                sel[m] = (kind, S)
            else:
                s["notes"].append(f"m {m} kind {kind}: check failed (rel err {err:.2e}, probe {pe:.2e}): the default path")
    torch.cuda.synchronize()
    s["sel"] = sel
    for n in s["notes"][:20]:
        print(f"[proj router-a] {n}", flush=True)
    print(f"[proj router-a] build {s.get('t_build', 0):.1f} s (thread), prepare {s.get('t_prep', 0):.1f} s, finish "
          f"{time.perf_counter() - t0:.1f} s; router routed at {len(sel)} m in {min(sel) if sel else '-'}.."
          f"{max(sel) if sel else '-'}", flush=True)


def _router_a_run(data, state):
    """The router at a routed m on this block's kernel, or None (the default path runs). Branches on shapes / dtype /
    contiguity and the routing set built in prepare only."""
    s = state.get("router_a") if isinstance(state, dict) else None
    if not s or not s["sel"]:
        return None
    x = data["x"]
    m = x.shape[0]
    m_lo, m_hi = _ROUTER_A_ROUTE.get(data["config"]["layer"], (1, 0))
    ks = s["sel"].get(m)
    if (ks is None or not m_lo <= m <= m_hi or x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous()
            or x.shape[1] != 8192 or x.data_ptr() % 16 or data["config"]["n"] != 256):
        return None
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    if ks[0] == 2:
        rc = _router_a_EXT.launchs(s["skh"].data_ptr(), s["skl"].data_ptr(), x.data_ptr(), out.data_ptr(), m, x.stride(0),
                                   s["sctr"].data_ptr(), torch.cuda.current_stream(x.device).cuda_stream)
    else:
        rc = _router_a_EXT.launch(x.data_ptr(), s["wpk"].data_ptr(), out.data_ptr(), m, ks[0], ks[1], s["ctr"].data_ptr(),
                                  torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"block router-a launch failed: {rc}")
    return out



# ============================================================================================================
# block w256: pooler at 129..256, unpooler / o (block o256's fallback) at 241..256 (the verify-32 cells) on an own TMA +
# SS-wgmma BF16 GEMM (namespace w256): one producer thread streams x boxes (128B-swizzled TMA tiles) and W stages
# (one contiguous bulk copy each from a packed copy of W, see below) through an ST-stage mbarrier ring, TM / 64
# consumer warpgroups run m64nBNk16 wgmmas with warp-uniform smem descriptors (FP32 accumulators in registers), whole
# K per CTA (S = 1, every compiled instance; the kernel source also has S = 2 / 3 split-K paths that no instance
# uses), BF16 epilogue by stmatrix + 16-byte stores (EPI 0) or a TMA tensor store (EPI 1). W is repacked once in
# _w256_finish into the 128B-swizzled smem image of every [BN-row tile][64-k block] (_w256_pack: a lossless
# permutation of whole 16-B chunks, checked exactly by inverting it); x stays BF16; nothing is cached across calls.
import threading as _w256_threading

_W256_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace w256 {
#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
DEVI void tma_store_2d(const CUtensorMap* map, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"(map), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NA> DEVI void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
DEVI uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI void st_cg4(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI float4 ld_cg4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}

DEVI void mma128(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(a), "l"(b));
}


template <int BN> struct Mma;
template <> struct Mma<128> { static DEVI void run(float (&d)[64], uint64_t a, uint64_t b) { mma128(d, a, b); } };
// kb_main pooler instance (S 1, EPI 1, TM 64, BN 128): the last PTAIL_TK k16 steps as two n64 column halves on
// FP32 partials; half 0 is stored while half 1's wgmmas run (ptail tail in kb_main)
#ifndef PTAIL_TK
#define PTAIL_TK 4
#endif
template <int BN, int S, int TM, int EPI>
__host__ __device__ constexpr bool ptail_on() { return S == 1 && EPI == 1 && TM == 64 && BN == 128; }
#define PTAIL_F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
DEVI void ptail_mma64(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
               : PTAIL_F4(0), PTAIL_F4(4), PTAIL_F4(8), PTAIL_F4(12), PTAIL_F4(16), PTAIL_F4(20),
                 PTAIL_F4(24), PTAIL_F4(28) : "l"(a), "l"(b));
}
#undef PTAIL_F4
#ifndef STAGGER_L
#define STAGGER_L 4   // stagger: tail k-blocks that warpgroup 1 holds back
#endif
#ifndef STAGGER_A
#define STAGGER_A 1   // stagger: wgmma groups warpgroup 0 still has queued when it releases them
#endif
#ifndef STAGGER_DEEP
#define STAGGER_DEEP 1   // stagger: 1 = tail groups queued back to back
#endif
// stagger: per-warpgroup BF16 epilogue (block o256's epi_wg): the warpgroup's 64 token rows staged in its own smem
// region past the ring (rows of BN * 2 bytes, 16-B chunk c of row r at ((c ^ (r & 7)) << 4)), named barrier bid,
// 16-byte row stores; no CTA-wide barrier, so warpgroup 0 stores while warpgroup 1 still runs MMAs
template <int BN>
DEVI void stagger_epi_wg(float (&acc)[BN / 2], uint8_t* OT, __nv_bfloat16* __restrict__ out, int wl, int lane, int row0,
                        int M, int N, int col0, int bid) {
  constexpr int RB = BN * 2;
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int j = 0; j + 1 < BN / 8; j += 2) {
    const int jj = j + (mi >> 1), hh = mi & 1;
    const int r = 16 * wl + 8 * hh + rr;
    const uint32_t addr = smem_u32(OT + r * RB + ((jj ^ (r & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
  }
  asm volatile("bar.sync %0, 128;" :: "r"(bid) : "memory");
  constexpr int PR = BN / 8;
  const int tg = wl * 32 + lane;
#pragma unroll
  for (int i = 0; i < (64 * PR) / 128; ++i) {
    const int idx = i * 128 + tg;
    const int rw = idx / PR, c = idx % PR;
    const int row = row0 + rw;
    if (row < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(OT + rw * RB + ((c ^ (rw & 7)) << 4));
      *reinterpret_cast<uint4*>(out + (size_t)row * N + col0 + c * 8) = v;
    }
  }
}

// BF16 epilogue of a group of G warps (rows 16 G, warp index wl = 0..G-1 inside the group), staging in smem OT.
// EPI 0: padded rows + 16-byte row stores; EPI 1: 128B-swizzled boxes {64 cols, 16 G rows} + TMA tensor store.
template <int BN, int G, int EPI, int RD = 1>
DEVI void epilogue(float (&acc)[BN / 2], uint8_t* OT, __nv_bfloat16* __restrict__ out, const CUtensorMap* tmo,
                   int wl, int lane, int row0, int M, int N, int col0) {
  constexpr int R = 16 * G;
  const int mi = lane >> 3, rr = lane & 7;
  if (EPI == 0) {
    constexpr int OS = BN * 2 + 16;
#pragma unroll
    for (int j = 0; j + 1 < BN / 8; j += 2) {
      const int jj = j + (mi >> 1), hh = mi & 1;
      const uint32_t addr = smem_u32(OT + (16 * wl + 8 * hh + rr) * OS + jj * 16);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                      "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
    }
    if ((BN / 8) & 1) {
      constexpr int j = BN / 8 - 1;
      const int hh = mi & 1;
      const uint32_t addr = smem_u32(OT + (16 * wl + 8 * hh + rr) * OS + j * 16);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])) : "memory");
    }
    asm volatile("bar.sync 1, %0;" :: "n"(32 * G) : "memory");
    constexpr int PR = BN / 8;
    const int tg = wl * 32 + lane;
#pragma unroll
    for (int i = 0; i < (R * PR + 32 * G - 1) / (32 * G); ++i) {
      const int idx = i * 32 * G + tg;
      if (idx < R * PR) {
        const int rw = idx / PR, c = idx % PR;
        const int row = row0 + rw;
        if (row < M) {
          const uint4 v = *reinterpret_cast<const uint4*>(OT + rw * OS + c * 16);
          *reinterpret_cast<uint4*>(out + (size_t)row * N + col0 + c * 8) = v;
        }
      }
    }
  } else {
    // box b covers cols 64 b .. 64 b + 63 (8 16-byte chunks per row); chunk c of row r at r * 128 + ((c ^ (r & 7)) << 4)
#pragma unroll
    for (int j = 0; j + 1 < BN / 8; j += 2) {
      const int jj = j + (mi >> 1), hh = mi & 1;
      const int r = 16 * wl + 8 * hh + rr;
      const uint32_t addr = smem_u32(OT + (jj >> 3) * (R * 128) + r * 128 + (((jj & 7) ^ (r & 7)) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                      "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
    }
    if ((BN / 8) & 1) {
      constexpr int j = BN / 8 - 1;
      const int hh = mi & 1;
      const int r = 16 * wl + 8 * hh + rr;
      const uint32_t addr = smem_u32(OT + (j >> 3) * (R * 128) + r * 128 + (((j & 7) ^ (r & 7)) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "n"(32 * G) : "memory");
    if (wl == 0 && lane == 0) {
#pragma unroll
      for (int b = 0; b < (BN + 63) / 64; ++b) tma_store_2d(tmo, OT + b * (R * 128), col0 + 64 * b, row0);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      if (RD) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  }
}

template <int BN, int ST, int S, int TM, int EPI, int N_, int K_, int XL = 0>
__global__ void __launch_bounds__(384, 1)
kb_main(const __grid_constant__ CUtensorMap tmx,   // no W tensor map (W = bulk copies from wpk)
        const __grid_constant__ CUtensorMap tmo, __nv_bfloat16* __restrict__ out, float4* __restrict__ ws,
        int* __restrict__ flg, int M, int N, int NTT, int KBS, int KB, unsigned long long* __restrict__ unused,
        const uint8_t* __restrict__ wpk, const __grid_constant__ CUtensorMap tmxl) {
  constexpr int XB = TM * 128;                  // x box: TM tokens x 64 k
  constexpr int WB = BN * 128;                  // W box: BN rows x 64 k
  constexpr int STAGE = XB + ((WB + 1023) & ~1023);
  constexpr int NA = BN / 2;
  constexpr int NW = TM / 16;                   // consumer warps
  constexpr bool ASYM = (S == 3);               // S 3: two CTAs per tile, owner (rank 0) + helper (rank 1)
  constexpr int NS = ASYM ? 2 : S;              // CTAs per tile
  constexpr int G = ASYM ? NW : NW / S;         // warps per owner group
  constexpr int PB = ASYM ? TM * BN * 4 : 0;    // owner: smem for the helper's FP32 partial
  // stagger: tail stagger + per-warpgroup epilogue for the 128-token x 128-row whole-K instances
  constexpr bool STAGGER_FT = (S == 1 && EPI == 0 && TM == 128 && BN == 128 && K_ / 64 > STAGGER_L);
  static_assert(!STAGGER_FT || (STAGGER_L >= 1 && STAGGER_L < ST && STAGGER_A >= 0 && STAGGER_A < STAGGER_L),
                "stagger tail");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + ST * STAGE + PB);
  uint64_t* empty = full + ST;
  uint64_t* pbar = empty + ST;
  const int tid = threadIdx.x;
  // N_ / K_ > 0: layer dims compiled in, so nothing on the producer's path to its first TMA reads a kernel parameter
  // from memory (kernel parameters are passed in constant memory, and after an L2 flush the first read of one is slow)
  if (tid == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    if constexpr (XL) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmxl) : "memory");
  }
  const int NTTr = (N_ > 0) ? (int)(gridDim.x / NS) / (N_ / BN) : NTT;
  const int KBr = (K_ > 0) ? K_ / 64 : KB;
  const int KBSr = (K_ > 0 && S != 3) ? (K_ / 64 + NS - 1) / NS : KBS;
  const int split = (NS > 1) ? (int)(blockIdx.x % NS) : 0;
  const int tile = (NS > 1) ? (int)(blockIdx.x / NS) : (int)blockIdx.x;
  const int wt = tile / NTTr, tt = tile - (tile / NTTr) * NTTr;
  // W's blocks stored [tiles / G][k-blocks][G], G = 1 << wtg_lg (_w256_pack's g): the v32 pooler instance G 16;
  // every other instance tile-major. Block (wt, kb) at wpk + (wtg_w0 + (kb << wtg_lg)) * WB.
  constexpr int wtg_lg = (N_ == 4096 && K_ == 8192 && TM == 64) ? 4 : 0;
  const size_t wtg_w0 = (((size_t)(wt >> wtg_lg) * KBr) << wtg_lg) + (size_t)(wt & ((1 << wtg_lg) - 1));
  // XL: the last token tile loads only its in-bounds rows (tensor map tmxl, box rows M - tt TM)
  const bool xlast = XL && tt == NTTr - 1;
  const CUtensorMap* xmap = xlast ? &tmxl : &tmx;
  const uint32_t xbytes = xlast ? (uint32_t)(M - tt * TM) * 128u : (uint32_t)XB;
  const int kb0 = split * KBSr;              // ASYM: KBS = the owner's k-blocks, the helper takes the rest
  int nkb = KBr - kb0;
  if (nkb > KBSr) nkb = KBSr;
  const int nfirst = nkb < ST ? nkb : ST;
  if (tid == 256) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    if (ASYM) mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int it = 0; it < nfirst; ++it) {
      uint8_t* st = smem + it * STAGE;
      mbar_expect_tx(&full[it], xbytes + WB);
      bulk_g2s(st + XB, wpk + (wtg_w0 + ((size_t)(kb0 + it) << wtg_lg)) * WB, WB, &full[it]);
      tma_2d(st, xmap, (kb0 + it) * 64, tt * TM, &full[it]);
    }
  }
  __syncthreads();
  if (tid >= 256) {
    if (tid == 256) {
      for (int it = ST; it < nkb; ++it) {
        const int s = it % ST;
        mbar_wait(&empty[s], ((it / ST) - 1) & 1);
        uint8_t* st = smem + s * STAGE;
        mbar_expect_tx(&full[s], xbytes + WB);
        bulk_g2s(st + XB, wpk + (wtg_w0 + ((size_t)(kb0 + it) << wtg_lg)) * WB, WB, &full[s]);
        tma_2d(st, xmap, (kb0 + it) * 64, tt * TM, &full[s]);
      }
      if (ASYM && split == 0) {
        // owner: wait for the helper's partial (flag set with release after its stores), reset the flag for the next
        // call, then bulk-copy the partial (fragment order) into smem while the consumers finish their k-blocks
        int* f = flg + tile;
        int v = 0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
          if (v) break;
          __nanosleep(64);
        }
        *f = 0;
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mbar_expect_tx(pbar, PB);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(smem_u32(smem + ST * STAGE)), "l"(ws + (size_t)tile * (PB / 16)), "r"(PB),
                        "r"(smem_u32(pbar)) : "memory");
      }
    }
    if (EPI == 1 && tid == 256) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmo) : "memory");   // the epilogue's TMA store map
    return;   // exited threads do not take part in barrier.cluster (waiting here slowed S = 2 by 3-6 us)
  }
  if (tid >= TM * 2) return;   // TM 64: the second warpgroup has no work
  const int lane = tid & 31;
  const int gw = __shfl_sync(0xffffffffu, tid >> 5, 0);      // consumer warp 0..NW-1 (warp-uniform)
  const int wgu = gw >> 2;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  {
    const uint32_t sb = smem_u32(smem);
    const uint32_t alo = (((sb + (uint32_t)wgu * 8192u) & 0x3FFFFu) >> 4) | (1u << 16);
    const uint32_t blo = (((sb + XB) & 0x3FFFFu) >> 4) | (1u << 16);
    constexpr uint64_t DHI = (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
    const int nmain = STAGGER_FT ? nkb - STAGGER_L : nkb - (ptail_on<BN, S, TM, EPI>() ? 1 : 0);   // stagger: the last STAGGER_L k-blocks run in the tail; ptail: the last k-block runs in its tail
    const int nfull = nmain - nmain % ST;
    for (int it0 = 0; it0 < nfull; it0 += ST) {
      const uint32_t par = (uint32_t)(it0 / ST) & 1u;
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int it = it0 + s;
        mbar_wait(&full[s], par);
        fence_acc(acc);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          Mma<BN>::run(acc, DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)),
                       DHI | (uint64_t)(blo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)));
        wg_commit();
        wg_wait<1>();
        fence_acc(acc);
        if (it >= 1 && lane == 0 && it - 1 + ST < nkb) mbar_arrive(&empty[(s + ST - 1) % ST]);
      }
    }
    for (int it = nfull; it < nmain; ++it) {
      const int s = it - nfull;
      mbar_wait(&full[s], (uint32_t)(it / ST) & 1u);
      fence_acc(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        Mma<BN>::run(acc, DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)),
                     DHI | (uint64_t)(blo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)));
      wg_commit();
      wg_wait<1>();
      fence_acc(acc);
      if (it >= 1 && lane == 0 && it - 1 + ST < nkb) mbar_arrive(&empty[(it - 1) % ST]);
    }
    if constexpr (STAGGER_FT) {
      // stagger tail: no stage is refilled after k-block nkb - ST (L < ST), so no empty arrivals here and no
      // stage is held longer than in the base. Warpgroup 1 waits (named barrier 5) until warpgroup 0 has
      // STAGGER_A + 1 wgmma groups left to complete, then runs its own tail k-blocks.
      if (wgu == 1) asm volatile("bar.sync 5, 256;" ::: "memory");
      for (int it = nmain; it < nkb; ++it) {
        const int s = it % ST;
        mbar_wait(&full[s], (uint32_t)(it / ST) & 1u);
        fence_acc(acc);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          Mma<BN>::run(acc, DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)),
                       DHI | (uint64_t)(blo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)));
        wg_commit();
        if (!STAGGER_DEEP) {
          wg_wait<1>();
          fence_acc(acc);
          if (wgu == 0 && it == nkb - 1 - STAGGER_A) asm volatile("bar.arrive 5, 256;" ::: "memory");
        }
      }
      // deep tail: the tail groups are queued back to back (no wait between them); warpgroup 0 releases
      // warpgroup 1 with STAGGER_A groups still queued
      if (STAGGER_DEEP && wgu == 0) {
        wg_wait<STAGGER_A>();
        asm volatile("bar.arrive 5, 256;" ::: "memory");
      }
    }
    if constexpr (ptail_on<BN, S, TM, EPI>()) {
      // ptail tail: the last k-block's k16 steps 0 .. 3 - TK (n128 on acc) + half 0's last TK (n64 on t0) in one
      // group, half 1's (n64 on t1) in a second group; half 0 stored (no wait) while half 1's group runs
      constexpr int TK = PTAIL_TK;
      static_assert(TK >= 1 && TK <= 4 && K_ / 64 > ST && (K_ / 64 - 1) % ST != 0, "ptail tail");
      float t0[32], t1[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) { t0[i] = 0.f; t1[i] = 0.f; }
      const int s = (nkb - 1) % ST;
      mbar_wait(&full[s], (uint32_t)((nkb - 1) / ST) & 1u);
      fence_acc(acc);
      fence_acc(t0);
      fence_acc(t1);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t ad = DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk));
        const uint64_t bd = DHI | (uint64_t)(blo + (uint32_t)(s * (STAGE >> 4) + 2 * kk));
        if (kk < 4 - TK) Mma<BN>::run(acc, ad, bd);
        else ptail_mma64(t0, ad, bd);
      }
      wg_commit();
#pragma unroll
      for (int kk = 4 - TK; kk < 4; ++kk)
        ptail_mma64(t1, DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)),
                       DHI | (uint64_t)(blo + 512u + (uint32_t)(s * (STAGE >> 4) + 2 * kk)));
      wg_commit();
      wg_wait<1>();
      fence_acc(acc);
      fence_acc(t0);
#pragma unroll
      for (int i = 0; i < 32; ++i) t0[i] = acc[i] + t0[i];
      epilogue<64, 4, 1, 0>(t0, smem, out, &tmo, gw, lane, tt * TM, M, N, wt * BN);
      wg_wait<0>();
      fence_acc(t1);
#pragma unroll
      for (int i = 0; i < 32; ++i) t1[i] = acc[32 + i] + t1[i];
      epilogue<64, 4, 1, 1>(t1, smem + 8192, out, &tmo, gw, lane, tt * TM, M, N, wt * BN + 64);
      return;
    }
  }
  wg_wait<0>();
  fence_acc(acc);
  const int own = ASYM ? 0 : gw / G;   // owner rank of this warp's rows
  const int wl = gw - own * G;         // warp index inside its owner group
  if (ASYM) {
    const int idx0 = gw * (NA / 4) * 32 + lane;
    if (split == 1) {
      // helper: park the whole partial (fragment order) in ws, then release the flag
      float4* slot = ws + (size_t)tile * (PB / 16);
#pragma unroll
      for (int q = 0; q < NA / 4; ++q)
        st_cg4(slot + idx0 + q * 32, make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
      __threadfence();
      asm volatile("bar.sync 2, %0;" :: "n"(32 * NW) : "memory");
      if (gw == 0 && lane == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flg + tile), "r"(1) : "memory");
      return;
    }
    mbar_wait(pbar, 0);
    const float4* P = reinterpret_cast<const float4*>(smem + ST * STAGE);
#pragma unroll
    for (int q = 0; q < NA / 4; ++q) {
      const float4 v = P[idx0 + q * 32];
      acc[4 * q] += v.x; acc[4 * q + 1] += v.y; acc[4 * q + 2] += v.z; acc[4 * q + 3] += v.w;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NW) : "memory");   // every wgmma read of the ring is complete
  } else if (S > 1) {
    float4* slot = ws + ((size_t)(tile * NW + gw) * (NA / 4)) * 32;
    // no cluster: the pair meets through a per-(tile, writer) flag in global memory (1 writer, 1 reader per call; the
    // reader resets it to 0, so every call starts from zeros and no waiter can see an earlier call's flag). The grid
    // (<= 132 CTAs at 1 CTA / SM) is co-resident; prepare checks the occupancy.
    asm volatile("bar.sync 3, %0;" :: "n"(32 * NW) : "memory");   // every consumer warp's wgmmas are complete
    if (own != split) {
#pragma unroll
      for (int q = 0; q < NA / 4; ++q)
        st_cg4(slot + q * 32 + lane, make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
      __threadfence();
      asm volatile("bar.sync 2, %0;" :: "n"(32 * G) : "memory");
      if (wl == 0 && lane == 0)
        asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flg + tile * 2 + split), "r"(1) : "memory");
      return;
    }
    if (wl == 0 && lane == 0) {
      int* f = flg + tile * 2 + (1 - split);
      int v = 0;
      do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory"); } while (v == 0);
      *f = 0;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(32 * G) : "memory");
#pragma unroll
    for (int q = 0; q < NA / 4; ++q) {
      const float4 v = ld_cg4(slot + q * 32 + lane);
      acc[4 * q] += v.x; acc[4 * q + 1] += v.y; acc[4 * q + 2] += v.z; acc[4 * q + 3] += v.w;
    }
  } else if constexpr (!STAGGER_FT) {
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NW) : "memory");   // every wgmma read of the ring is complete
  }
  if constexpr (STAGGER_FT) {
    stagger_epi_wg<BN>(acc, smem + ST * STAGE + PB + 1024 + wgu * (64 * BN * 2), out, gw & 3, lane, tt * TM + 64 * wgu,
                      M, N, wt * BN, 1 + wgu);
  } else {
  epilogue<BN, G, EPI>(acc, smem, out, &tmo, wl, lane, tt * TM + 16 * G * own, M, N, wt * BN);
  }
}


// Ping-pong pair kernel (S == 5): TM 64, each CTA owns ONE W tile and TWO 64-token tiles; consumer WG0 takes token
// tile 2p (stages 0..KB-1 of the CTA's stream), WG1 token tile 2p+1 (stages KB..2KB-1), so WG0's epilogue (own staging
// buffer, TMA store) overlaps WG1's main loop and the W tile's second pass can hit L2.
template <int BN, int ST, int EPI, int N_, int K_>
__global__ void __launch_bounds__(384, 1)
kp_main(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmw,
        const __grid_constant__ CUtensorMap tmo, __nv_bfloat16* __restrict__ out, int M, int N, int NTT, int KB) {
  constexpr int XB = 64 * 128;
  constexpr int WB = BN * 128;
  constexpr int STAGE = XB + ((WB + 1023) & ~1023);
  constexpr int NA = BN / 2;
  constexpr int OB = 64 * BN * 2;               // staging bytes per WG
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + ST * STAGE + 2 * OB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x;
  if (tid == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmw) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
  }
  const int KBr = (K_ > 0) ? K_ / 64 : KB;
  const int npair = (N_ > 0) ? (int)gridDim.x / (N_ / BN) : (NTT + 1) / 2;
  const int wt = (int)blockIdx.x / npair, pp = (int)blockIdx.x - ((int)blockIdx.x / npair) * npair;
  const int ttA = 2 * pp, ttB = 2 * pp + 1;
  if (tid == 256) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int g = 0; g < ST; ++g) {            // KB >= ST: the first ring is tile A's
      uint8_t* st = smem + g * STAGE;
      mbar_expect_tx(&full[g], XB + WB);
      tma_2d(st + XB, &tmw, g * 64, wt * BN, &full[g]);
      tma_2d(st, &tmx, g * 64, ttA * 64, &full[g]);
    }
  }
  __syncthreads();
  if (tid >= 256) {
    if (tid == 256) {
      const int G = (ttB < NTT) ? 2 * KBr : KBr;
      for (int g = ST; g < G; ++g) {
        const int s = g % ST;
        mbar_wait(&empty[s], ((g / ST) - 1) & 1);
        const int second = g >= KBr;
        const int kb = second ? g - KBr : g;
        uint8_t* st = smem + s * STAGE;
        mbar_expect_tx(&full[s], XB + WB);
        tma_2d(st + XB, &tmw, kb * 64, wt * BN, &full[s]);
        tma_2d(st, &tmx, kb * 64, (second ? ttB : ttA) * 64, &full[s]);
      }
    }
    return;
  }
  const int w = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (w == 1 && ttB >= NTT) return;
  const int lane = tid & 31;
  const int gwl = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
  const int G = (ttB < NTT) ? 2 * KBr : KBr;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  const uint32_t sb = smem_u32(smem);
  const uint32_t alo = ((sb & 0x3FFFFu) >> 4) | (1u << 16);
  const uint32_t blo = (((sb + XB) & 0x3FFFFu) >> 4) | (1u << 16);
  constexpr uint64_t DHI = (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
  const int gbase = w * KBr;                    // KBr % ST == 0: stage index = i % ST
  // WG1 starts after WG0 has consumed all of its stages (named barrier 5): parity waits are only safe when the
  // barrier is at most one phase behind, and WG1's stages are later phases of the same mbarriers
  if (w == 1 && ttB < NTT) asm volatile("bar.sync 5, 256;" ::: "memory");
  for (int i0 = 0; i0 < KBr; i0 += ST) {
    const uint32_t par = (uint32_t)((gbase + i0) / ST) & 1u;
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int i = i0 + s;
      mbar_wait(&full[s], par);
      fence_acc(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        Mma<BN>::run(acc, DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)),
                     DHI | (uint64_t)(blo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)));
      wg_commit();
      wg_wait<1>();
      fence_acc(acc);
      if (i >= 1 && lane == 0 && gbase + i - 1 + ST < G) mbar_arrive(&empty[(s + ST - 1) % ST]);
    }
  }
  wg_wait<0>();
  fence_acc(acc);
  if (lane == 0 && gbase + KBr - 1 + ST < G) mbar_arrive(&empty[(KBr - 1) % ST]);
  if (w == 0 && ttB < NTT) asm volatile("bar.arrive 5, 256;" ::: "memory");
  uint8_t* OT = smem + ST * STAGE + w * OB;
  // EPI 1 only: 128B-swizzled boxes {64 cols, 64 rows} + TMA tensor store (named barrier 1 + w for this WG)
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int j = 0; j + 1 < BN / 8; j += 2) {
    const int jj = j + (mi >> 1), hh = mi & 1;
    const int r = 16 * gwl + 8 * hh + rr;
    const uint32_t addr = smem_u32(OT + (jj >> 3) * (64 * 128) + r * 128 + (((jj & 7) ^ (r & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(1 + w) : "memory");
  if (gwl == 0 && lane == 0) {
#pragma unroll
    for (int b = 0; b < BN / 64; ++b) tma_store_2d(&tmo, OT + b * (64 * 128), wt * BN + 64 * b, (w ? ttB : ttA) * 64);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}


// Intra-CTA split-K kernel (S == 6): TM 64 tokens x BN W rows per CTA (whole K), TWO consumer warpgroups taking
// alternate k-blocks (WG w: k-blocks w, w + 2, ...; ST even), so the two warpgroups issue m64nBN wgmmas side by side
// (meant for a narrow BN such as 72, where each wgmma is short); the two FP32 partials meet in smem at the end.
template <int BN, int ST, int EPI, int N_, int K_>
__global__ void __launch_bounds__(384, 1)
kq_main(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmw,
        const __grid_constant__ CUtensorMap tmo, __nv_bfloat16* __restrict__ out, int M, int N, int NTT, int KB) {
  constexpr int XB = 64 * 128;
  constexpr int WB = BN * 128;
  constexpr int STAGE = XB + ((WB + 1023) & ~1023);
  constexpr int NA = BN / 2;
  static_assert(ST % 2 == 0, "two warpgroups alternate stages: ST must be even");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + ST * STAGE);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x;
  if (tid == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmw) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
  }
  const int KBr = (K_ > 0) ? K_ / 64 : KB;
  const int ntt = (N_ > 0) ? (int)gridDim.x / (N_ / BN) : NTT;
  const int wt = (int)blockIdx.x / ntt, tt = (int)blockIdx.x - ((int)blockIdx.x / ntt) * ntt;
  const int nfirst = KBr < ST ? KBr : ST;
  if (tid == 256) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int it = 0; it < nfirst; ++it) {
      uint8_t* st = smem + it * STAGE;
      mbar_expect_tx(&full[it], XB + WB);
      tma_2d(st + XB, &tmw, it * 64, wt * BN, &full[it]);
      tma_2d(st, &tmx, it * 64, tt * 64, &full[it]);
    }
  }
  __syncthreads();
  if (tid >= 256) {
    if (tid == 256) {
      for (int it = ST; it < KBr; ++it) {
        const int s = it % ST;
        mbar_wait(&empty[s], ((it / ST) - 1) & 1);
        uint8_t* st = smem + s * STAGE;
        mbar_expect_tx(&full[s], XB + WB);
        tma_2d(st + XB, &tmw, it * 64, wt * BN, &full[s]);
        tma_2d(st, &tmx, it * 64, tt * 64, &full[s]);
      }
    }
    return;
  }
  const int w = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int lane = tid & 31;
  const int gwl = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  const uint32_t sb = smem_u32(smem) + (uint32_t)w * STAGE;   // WG w: stages w, w + 2, ...
  const uint32_t alo = ((sb & 0x3FFFFu) >> 4) | (1u << 16);
  const uint32_t blo = (((sb + XB) & 0x3FFFFu) >> 4) | (1u << 16);
  constexpr uint64_t DHI = (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
  constexpr int HS = ST / 2;                    // stages per WG per round
  const int nmine = (KBr - w + 1) / 2;          // k-blocks of this WG
  const int nfull = nmine - nmine % HS;
  for (int j0 = 0; j0 < nfull; j0 += HS) {
    const uint32_t par = (uint32_t)((2 * j0 + w) / ST) & 1u;
#pragma unroll
    for (int jj = 0; jj < HS; ++jj) {
      const int j = j0 + jj;                    // this WG's j-th k-block = global it = 2 j + w, stage 2 jj + w
      mbar_wait(&full[2 * jj + w], par);
      fence_acc(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        Mma<BN>::run(acc, DHI | (uint64_t)(alo + (uint32_t)(2 * jj * (STAGE >> 4) + 2 * kk)),
                     DHI | (uint64_t)(blo + (uint32_t)(2 * jj * (STAGE >> 4) + 2 * kk)));
      wg_commit();
      wg_wait<1>();
      fence_acc(acc);
      if (j >= 1 && lane == 0 && 2 * (j - 1) + w + ST < KBr) mbar_arrive(&empty[(2 * jj + w + ST - 2) % ST]);
    }
  }
  for (int j = nfull; j < nmine; ++j) {
    const int it = 2 * j + w;
    const int s = it % ST;
    mbar_wait(&full[s], (uint32_t)(it / ST) & 1u);
    fence_acc(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      Mma<BN>::run(acc, DHI | (uint64_t)(((((smem_u32(smem) + (uint32_t)s * STAGE) & 0x3FFFFu) >> 4) | (1u << 16)) + 2 * kk),
                   DHI | (uint64_t)(((((smem_u32(smem) + (uint32_t)s * STAGE + XB) & 0x3FFFFu) >> 4) | (1u << 16)) + 2 * kk));
    wg_commit();
    wg_wait<1>();
    fence_acc(acc);
    if (j >= 1 && lane == 0 && it - 2 + ST < KBr) mbar_arrive(&empty[(it - 2) % ST]);
  }
  wg_wait<0>();
  fence_acc(acc);
  asm volatile("bar.sync 1, 256;" ::: "memory");   // both WGs' wgmmas are complete: the ring is free
  float4* red = reinterpret_cast<float4*>(smem);   // WG1's partial in fragment order (64 x BN FP32)
  const int idx0 = gwl * (NA / 4) * 32 + lane;
  if (w == 1) {
#pragma unroll
    for (int q = 0; q < NA / 4; ++q) red[idx0 + q * 32] = make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (w == 1) return;
#pragma unroll
  for (int q = 0; q < NA / 4; ++q) {
    const float4 v = red[idx0 + q * 32];
    acc[4 * q] += v.x; acc[4 * q + 1] += v.y; acc[4 * q + 2] += v.z; acc[4 * q + 3] += v.w;
  }
  // epilogue staging after the reduction buffer (64 x BN x 4 bytes, 1024-aligned)
  epilogue<BN, 4, EPI>(acc, smem + ((64 * BN * 4 + 1023) & ~1023), out, &tmo, gwl, lane, tt * 64, M, N, wt * BN);
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}
static int make_map(CUtensorMap* map, const void* p, int rows, int cols, int box_cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2u};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : 1000 + (int)r;
}

template <int BN, int ST, int S, int TM, int EPI, int N_, int K_>
static int smem_of() {
  constexpr int STAGE = TM * 128 + ((BN * 128 + 1023) & ~1023);
  return ST * STAGE + (S == 3 ? TM * BN * 4 : 0) + (S == 5 ? 2 * 64 * BN * 2 : 0) + 1024 + 2 * ST * 8 + 8
         + ((S == 1 && EPI == 0 && TM == 128 && BN == 128) ? 1024 + 2 * 64 * BN * 2 : 0);   // stagger staging
}

template <int BN, int ST, int S, int TM, int EPI, int N_, int K_>
static int launch_t(const void* x, const void* w, void* out, void* ws, int* flg, int M, int N, int K, int KO,
                    cudaStream_t st, unsigned long long* unused) {
  const int smem = smem_of<BN, ST, S, TM, EPI, N_, K_>();
  if constexpr (S == 6) {
    const int NTT = (M + 63) / 64, NWT = N / BN, KB = K / 64;
    const int grid = NWT * NTT;
    if (TM != 64 || N % BN || K % 64 || (EPI == 1 && (BN % 64))) return -8;
    if ((N_ > 0 && N != N_) || (K_ > 0 && K != K_)) return -7;
    if (grid > 132) return -3;
    CUtensorMap mx, mw, mo;
    int rc = make_map(&mx, x, M, K, 64, 64);
    if (rc) return rc;
    rc = make_map(&mw, w, N, K, 64, BN);
    if (rc) return rc;
    rc = make_map(&mo, out, M, N, 64, 64);
    if (rc) return rc;
    auto k = kq_main<BN, ST, EPI, N_, K_>;
    static bool attr6 = false;
    if (!attr6) {
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        cudaGetLastError();
        return -6;
      }
      attr6 = true;
    }
    k<<<grid, 384, smem, st>>>(mx, mw, mo, reinterpret_cast<__nv_bfloat16*>(out), M, N, NTT, KB);
    return (int)cudaGetLastError();
  } else if constexpr (S == 5) {
    const int NTT = (M + 63) / 64, NWT = N / BN, KB = K / 64;
    const int grid = NWT * ((NTT + 1) / 2);
    if (TM != 64 || EPI != 1 || (BN % 64) || N % BN || K % 64 || KB % ST || KB < ST) return -8;
    if ((N_ > 0 && N != N_) || (K_ > 0 && K != K_)) return -7;
    if (grid > 132) return -3;
    CUtensorMap mx, mw, mo;
    int rc = make_map(&mx, x, M, K, 64, 64);
    if (rc) return rc;
    rc = make_map(&mw, w, N, K, 64, BN);
    if (rc) return rc;
    rc = make_map(&mo, out, M, N, 64, 64);
    if (rc) return rc;
    auto k = kp_main<BN, ST, EPI, N_, K_>;
    static bool attr5 = false;
    if (!attr5) {
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        cudaGetLastError();
        return -6;
      }
      attr5 = true;
    }
    k<<<grid, 384, smem, st>>>(mx, mw, mo, reinterpret_cast<__nv_bfloat16*>(out), M, N, NTT, KB);
    return (int)cudaGetLastError();
  } else {
  const int NTT = (M + TM - 1) / TM, NWT = N / BN, KB = K / 64;
  const int NS = (S == 3) ? 2 : S;
  const int KBS = (S == 3) ? (KO > 0 && KO < KB ? KO : KB / 2) : (KB + S - 1) / S;
  const int grid = NWT * NTT * NS;
  if (N % BN || K % 64) return -4;
  if ((N_ > 0 && N != N_) || (K_ > 0 && K != K_)) return -7;
  if (EPI == 1 && (BN % 64)) return -5;
  if (grid > 132) return -3;
  CUtensorMap mx, mo;   // kb_main takes no W tensor map
  int rc = make_map(&mx, x, M, K, 64, TM);
  if (rc) return rc;
  rc = make_map(&mo, out, M, N, 64, TM / (S == 3 ? 1 : S));
  if (rc) return rc;
  auto k = kb_main<BN, ST, S, TM, EPI, N_, K_>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      cudaGetLastError();
      return -6;
    }
    attr = true;
  }
  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
  float4* p = reinterpret_cast<float4*>(ws);
  if constexpr (S == 1) {
    if (M % TM) {   // XL 1: the last token tile's x box holds only its in-bounds rows
      CUtensorMap mxl;
      rc = make_map(&mxl, x, M, K, 64, M - (NTT - 1) * TM);
      if (rc) return rc;
      auto kl = kb_main<BN, ST, S, TM, EPI, N_, K_, 1>;
      static bool attrl = false;
      if (!attrl) {
        if (cudaFuncSetAttribute(kl, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
          cudaGetLastError();
          return -6;
        }
        attrl = true;
      }
      kl<<<grid, 384, smem, st>>>(mx, mo, o, p, flg, M, N, NTT, KBS, KB, unused, reinterpret_cast<const uint8_t*>(w), mxl);
      return (int)cudaGetLastError();
    }
  }
  {
    k<<<grid, 384, smem, st>>>(mx, mo, o, p, flg, M, N, NTT, KBS, KB, unused, reinterpret_cast<const uint8_t*>(w), mx);
    return (int)cudaGetLastError();
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S > 1 ? S : 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, k, mx, mo, o, p, flg, M, N, NTT, KBS, KB, unused,
                                     reinterpret_cast<const uint8_t*>(w), mx);
  return e == cudaSuccess ? 0 : 2000 + (int)e;
  }
}

template <int BN, int ST, int S, int TM, int EPI, int N_, int K_>
static int occ_t() {
  const int smem = smem_of<BN, ST, S, TM, EPI, N_, K_>();
  if constexpr (S == 6) {
    auto k6 = kq_main<BN, ST, EPI, N_, K_>;
    if (cudaFuncSetAttribute(k6, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      cudaGetLastError();
      return -6;
    }
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k6, 384, smem);
    return nb;
  } else if constexpr (S == 5) {
    auto k5 = kp_main<BN, ST, EPI, N_, K_>;
    if (cudaFuncSetAttribute(k5, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      cudaGetLastError();
      return -6;
    }
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k5, 384, smem);
    return nb;
  } else {
  auto k = kb_main<BN, ST, S, TM, EPI, N_, K_>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    cudaGetLastError();
    return -6;
  }
  if (true) {
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 384, smem);
    return nb;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int nc = 0;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, k, &cfg);
  return e == cudaSuccess ? nc : -1000 - (int)e;
  }
}

#define KB_LIST(X) X(128, 6, 1, 128, 0, 8192, 4096) X(128, 8, 1, 64, 1, 4096, 8192) X(128, 6, 1, 128, 0, 8192, 1024)

int launch(int64_t x, int64_t w, int64_t out, int64_t ws, int64_t flg, int M, int N, int K, int BN, int ST, int S, int TM,
           int EPI, int KO, int64_t stream, int64_t unused) {
  if (get_encode()) return -1;
  int* fp = reinterpret_cast<int*>(flg);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  unsigned long long* d = reinterpret_cast<unsigned long long*>(unused);
  const void* xp = reinterpret_cast<const void*>(x);
  const void* wp = reinterpret_cast<const void*>(w);
  void* o = reinterpret_cast<void*>(out);
  void* p = reinterpret_cast<void*>(ws);
#define KB_CASE(bn, st, sk, tm, ep, nn, kk) if (BN == bn && ST == st && S == sk && TM == tm && EPI == ep && (nn == 0 || N == nn) && (kk == 0 || K == kk)) return launch_t<bn, st, sk, tm, ep, nn, kk>(xp, wp, o, p, fp, M, N, K, KO, s, d);
  KB_LIST(KB_CASE)
  return -2;
}
int occupancy(int BN, int ST, int S, int TM, int EPI) {
#define KB_OCC(bn, st, sk, tm, ep, nn, kk) if (BN == bn && ST == st && S == sk && TM == tm && EPI == ep) return occ_t<bn, st, sk, tm, ep, nn, kk>();
  KB_LIST(KB_OCC)
  return -2;
}
}  // namespace w256
"""

_W256_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
namespace w256 {
int launch(int64_t x, int64_t w, int64_t out, int64_t ws, int64_t flg, int M, int N, int K, int BN, int ST, int S, int TM,
           int EPI, int KO, int64_t stream, int64_t unused);
int occupancy(int BN, int ST, int S, int TM, int EPI);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &w256::launch, "w256: kb GEMM");
  m.def("occupancy", &w256::occupancy, "w256: kb occupancy (blocks/SM or clusters)");
}
"""

# layer -> (m_lo, m_hi): the m window this block claims (narrow it with a one-line edit)
_W256_ROUTE = {"pooler": (129, 256), "unpooler": (241, 256), "o": (241, 256)}
# layer -> (BN, ST, S, TM, EPI, N, K, KO) kernel instance (N, K compiled in; KO = owner k-blocks of S code 3)
_W256_CFG = {"pooler": (128, 8, 1, 64, 1, 4096, 8192, 0), "unpooler": (128, 6, 1, 128, 0, 8192, 4096, 0),
                 "o": (128, 6, 1, 128, 0, 8192, 1024, 0)}
_W256_NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
# (N, K, TM) compiled into a kb_main instance -> G: its W tiles stored grouped by G ([tiles / G][k-blocks][G];
# G = 1 << kb_main's wtg_lg of the same instance); every other instance tile-major
WTG_G = {(4096, 8192, 64): 16}
_w256_EXT = None
_w256_BUILD = {}


def _w256_build():
    global _w256_EXT
    if _w256_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        _w256_EXT = load_inline(name="proj_w256", cpp_sources=[_W256_CPP], cuda_sources=[_W256_CU],
                                   extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                                   extra_include_paths=[inc], no_implicit_headers=True, verbose=False)
        _w256_BUILD["s"] = time.perf_counter() - t0
    return _w256_EXT


def _w256_prepare(st):
    # start the build in a thread (it overlaps the other blocks' builds); the packed W copies are built in
    # _w256_finish
    b = {"plan": {}, "t0": time.perf_counter()}
    st["w256"] = b
    err = []

    def _bld():
        try:
            _w256_build()
        except Exception as e:   # noqa: BLE001
            err.append(e)
    th = _w256_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"], b["err"] = th, err
    b["t_prep"] = time.perf_counter() - b["t0"]


def _w256_pack(w, bn, g=1):
    """w [N, K] bf16 -> the 128B-swizzled smem image of every [bn-row tile][64-k block] (bn * 128 bytes each), stored
    [N / bn / g][K / 64][g tiles][bn rows][8 chunks of 16 B] (g 1: tile-major; chunk q of row r stored at q ^ (r % 8)):
    a lossless permutation of whole 16-B chunks, checked exactly by inverting it. None on failure."""
    N, K = w.shape
    if N % bn or K % 64 or w.dtype != torch.bfloat16 or g < 1 or (N // bn) % g:
        return None
    NT, KB = N // bn, K // 64
    v = w.contiguous().view(NT // g, g, bn, KB, 8, 8).permute(0, 3, 1, 2, 4, 5)
    r = torch.arange(bn, device=w.device).view(bn, 1)
    q = torch.arange(8, device=w.device).view(1, 8) ^ (r % 8)
    pk = v[:, :, :, r, q, :].contiguous()
    back = pk[:, :, :, r, q, :].permute(0, 2, 3, 1, 4, 5).reshape(N, K)   # the XOR permutation is its own inverse
    if not torch.equal(back.view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    return pk.view(-1)


def _w256_launch(b, layer, cfg, x, w, out):
    n, k = _W256_NK[layer]
    return b["ext"].launch(x.data_ptr(), w.data_ptr(), out.data_ptr(), b["ws"].data_ptr(), b["flg"].data_ptr(),
                           x.shape[0], n, k, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[7],
                           torch.cuda.current_stream(x.device).cuda_stream, 0)


def _w256_finish(st):
    # join the build, warm up and check every routed (layer, m) once against FP64 (random rows + one-nonzero probe rows
    # that must reproduce W's column exactly); route only the m that pass
    b = st.get("w256")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["plan"] = {}
    if b["err"] or _w256_EXT is None:
        print(f"[proj w256] build failed ({b['err'][:1]}): the default path everywhere", flush=True)
        return
    b["ext"] = _w256_EXT
    dev = st["router"].device
    # S = 2 / 3 partials and pair flags only when a routed instance splits K (none of the S = 1 routes reads them);
    # keeping prepare's allocations small leaves the placement of the later blocks' tensors as it is without this block
    split = any(c[2] > 1 for l, c in _W256_CFG.items() if l in _W256_ROUTE)
    b["ws"] = torch.zeros((4 << 20) if split else 4, dtype=torch.float32, device=dev)
    b["flg"] = torch.zeros(4096 if split else 4, dtype=torch.int32, device=dev)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    g = torch.Generator(device=dev).manual_seed(256)
    plan = {}
    for layer, (lo_m, hi_m) in sorted(_W256_ROUTE.items()):
        cfg = _W256_CFG.get(layer)
        w = st.get(layer)
        n, k = _W256_NK[layer]
        if cfg is None or not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or tuple(w.shape) != (n, k) \
                or not w.is_contiguous():
            continue
        occ = b["ext"].occupancy(*cfg[:5])
        grid = (n // cfg[0]) * ((256 + cfg[3] - 1) // cfg[3]) * (2 if cfg[2] == 3 else cfg[2])
        if occ < 1 or (cfg[2] > 1 and grid > occ * nsm) or tuple(cfg[5:7]) not in ((0, 0), (n, k)):
            print(f"[proj w256] {layer}: grid {grid} cannot be co-resident ({occ} / SM, {nsm} SMs): the default path",
                  flush=True)
            continue
        pk = _w256_pack(w, cfg[0], WTG_G.get((cfg[5], cfg[6], cfg[3]), 1))   # kb_main's grouped W tiles
        if pk is None:
            print(f"[proj w256] {layer}: W repack check failed: the default path", flush=True)
            continue
        b.setdefault("wpk", {})[layer] = pk
        ms = set()
        # small scratch tensors only: every output column against cuBLAS (F.linear, BF16 out), 256 random W rows against an
        # FP64 reference, and one-hot probe rows that must reproduce W's columns exactly
        rows = torch.randperm(n, generator=g, device=dev)[:256]
        w_sub = w[rows].double()
        for m in range(max(lo_m, 129), min(hi_m, 256) + 1):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            npr = 16
            cols = torch.randint(0, k, (npr,), generator=g, device=dev)
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _w256_launch(b, layer, cfg, x, pk, out)
            if rc != 0:
                print(f"[proj w256] {layer} m {m}: launch failed ({rc}): the default path", flush=True)
                break
            lin = F.linear(x, w).float()
            e_lin = float((out.float() - lin).norm() / lin.norm().clamp(min=1e-30))
            ref = x.double() @ w_sub.t()
            e_ref = float((out[:, rows].double() - ref).norm() / ref.norm().clamp(min=1e-30))
            pe = float((out[:npr].float() - w[:, cols].t().float()).abs().max())
            if e_lin <= 4e-3 and e_ref <= 4e-3 and pe == 0.0 and bool(torch.isfinite(out).all().item()):
                ms.add(m)
            else:
                print(f"[proj w256] {layer} m {m}: check failed (rel err vs cuBLAS {e_lin:.2e}, vs FP64 {e_ref:.2e},"
                      f" probe {pe:.2e}): the default path", flush=True)
            del x, out, lin, ref
        del w_sub, rows
        if ms:
            plan[layer] = (tuple(cfg), frozenset(ms))
    torch.cuda.synchronize()
    b["plan"] = plan
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj w256] routed {[(l, len(p[1])) for l, p in sorted(plan.items())]}; build "
          f"{_w256_BUILD.get('s', 0.0):.1f} s, prepare {b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _w256_run(data, state):
    # the routed (layer, m) cells (checked in prepare): this block's kernel; None elsewhere (the default path then runs).
    # Branches on shapes, dtype / contiguity metadata and the routing set only.
    b = state.get("w256") if isinstance(state, dict) else None
    if b is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    p = b["plan"].get(layer)
    r = _W256_ROUTE.get(layer)
    if p is None or r is None:
        return None
    M, K = x.shape
    n, k = _W256_NK[layer]
    if not (r[0] <= M <= r[1]) or M not in p[1] or K != k or data["config"].get("n", n) != n:
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _w256_launch(b, layer, p[0], x, b["wpk"][layer], out)
    if rc != 0:
        raise RuntimeError(f"block w256 kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block o128 (o at 64 < m <= 128, the verify-16 cell): a lean BF16 TMA + SS-wgmma GEMM in the non-swapped
# orientation. CTA pair p (= 128 rows of W) x token half r: CTA 2 p + r computes out[tokens, 128 p .. 128 p + 127] for
# 64 tokens (rank 1 reads the in-bounds x rows [m - 64, m) and stores only tokens >= 64, so no TMA box is ever out of
# bounds), whole K, FP32 accumulators, BF16 out. Each ring stage (8 x 24 KB) holds the W box [128 rows x 64 k] (one 16 KB
# cp.async.bulk of its 128B-swizzled smem image, L2 evict_first) and the x box [64 tokens x 64 k] (2-D TMA box of the
# call's x, BF16, never converted, read WITHOUT an L2 cache hint: no x line is ever marked evict_last, so the call needs
# no x release); one producer thread, one consumer warpgroup: 4 x wgmma m64n128k16 per stage,
# wait_group 1, release. Epilogue: stmatrix into the idle stage memory, 16-B stores of the token rows < m. Plain launch
# (128 CTAs, no cluster, no multicast, no cross-CTA protocol; the template's cluster / multicast / probe options are
# compiled out by the instance's option constant). W is repacked once in prepare (16-B chunks permuted, 16 KB blocks in grouped order, checked). Tensor maps are encoded on the
# host per call. Every global name starts with _o128_ (_O128_); the extension is proj_o128*; C++ in namespace
# o128; state in st["o128"].
import threading as _o128_threading

_o128_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>

namespace o128 {
#define XWD __device__ __forceinline__

XWD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
XWD void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
XWD void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
XWD void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
XWD void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
XWD void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
XWD void bulk_g2s_mc(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint16_t mask, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
               " [%0], [%1], %2, [%3], %4, %5;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"(mask), "l"(pol) : "memory");
}
XWD void bulk_g2s_nh(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
XWD void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
XWD void tma_2d_nh(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
XWD void tma_2d_mc(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint16_t mask, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
XWD void mbar_arrive_cl(uint32_t raddr) {   // default semantics (CUTLASS ClusterBarrier::arrive(cta, pred))
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(raddr) : "memory");
}
XWD uint32_t ctarank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
XWD uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
XWD uint64_t desc_sw128(uint32_t a) {
  return ((uint64_t)((a & 0x3FFFF) >> 4)) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
XWD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
XWD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> XWD void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
XWD uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
XWD void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
XWD void fence_f64(float (&a)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
XWD void o2wg_mma64(float (&d)[32], uint64_t a, uint64_t b) {   // m64n64k16, 32 FP32 accumulators
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {@O2WG_DL32@}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : @O2WG_DO32@
    : "l"(a), "l"(b));
}
XWD void o2wg_fence32(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
XWD void mma_ss128(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {@DLIST64@}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : @DOPS64@
    : "l"(a), "l"(b));
}
XWD uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

// packed W block of (tile, k-block is) in the grouped order [tile >> WGRP_GL][k-block][tile & (2^WGRP_GL - 1)]
// (WGRP_GL 0: tile-major [tile][k-block]): the CTAs of 2^WGRP_GL tiles read one contiguous window per stage
constexpr int WGRP_GL = @WGRP_GL@;
XWD size_t wgrp_blk(int tile, int is, int nst) {
  return ((size_t)((tile >> WGRP_GL) * nst + is) << WGRP_GL) + (size_t)(tile & ((1 << WGRP_GL) - 1));
}
constexpr int XB = 64 * 128;          // x box in a stage: [64 token rows][64 k], 128B swizzle

// ---- BF16 pair (non-swapped): A = x box [64 tok x 64 k] (CTA rank r: tokens 64 r ..), B = W [128 rows x 64 k] of the
// pair's tile as two 64-row TMA boxes (128B swizzle) from the weight as given; CTA h issues box h with .multicast::cluster.
// One consumer warpgroup: SS-wgmma m64n128k16, FP32 accumulators; out tile [64 tok][128 n] by stmatrix + 16-B stores.
constexpr int BW = 16384;             // W stage: [128 rows][64 k] BF16
constexpr int BSTG = BW + XB;         // + x box
constexpr int BOROW = 272;            // output staging row stride (bytes): [token][128 n]
template <int ST>
struct LayB {
  static constexpr int BAR = ST * BSTG;
  static constexpr int TOTAL = BAR + (2 * ST + 2) * 8;
};

// x boxes: plain 2-D TMA loads WITHOUT an L2 cache hint (tma_2d_nh): no line gets a raised eviction priority, so
// nothing is released in the call; the call's re-reads of x by the other CTAs can hit L2.
template <int ST, int OPT>
__global__ void __launch_bounds__(((OPT & 16384) ? 288 : 160), 1)
pb(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmw,
   const __grid_constant__ CUtensorMap tmw2, __nv_bfloat16* __restrict__ out, int M, int N, int nst,
   long long* __restrict__ tsb, const uint8_t* __restrict__ wpk, const char* __restrict__ xg) {
  constexpr bool CLU = (OPT & 64) == 0;
  constexpr bool MC = CLU && (OPT & 4) == 0;
  constexpr int NMC0 = (OPT >> 16) & 15;
  constexpr bool NOW = (OPT & 16) != 0, NOX = (OPT & 32) != 0;
  static_assert((OPT & (2 | 16 | 32 | 128)) == 0, "development variants are never instantiated");
  if constexpr ((OPT & 256) != 0) {   // option: prefetch both tensor-map descriptors first
    if (threadIdx.x == 128) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>((OPT & 2048) ? &tmw2 : &tmw)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmx)) : "memory");
    }
  }
  constexpr bool XF = (OPT & 1024) != 0;    // x box issued before the W box(es)
  constexpr bool W1 = (OPT & 2048) != 0;    // one 128-row W box (map tmw2) instead of two 64-row boxes
  constexpr bool WP = (OPT & 512) != 0;     // W stage = one 16 KB 1-D bulk copy of the packed, pre-swizzled [tile][kb] image
  static_assert(NMC0 <= ST && ST >= 2, "pair ring");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LayB<ST>::BAR);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t rank = CLU ? ctarank() : ((uint32_t)blockIdx.x & 1u);
  const int tile = (int)blockIdx.x >> 1;
  // option 4096: rank 1 reads the in-bounds box of rows [M - 64, M) (no TMA out-of-bounds fill) and stores rows >= 64
  const int tok0 = (OPT & 4096) ? (rank ? M - 64 : 0) : 64 * (int)rank;
  const int tlo = (OPT & 4096) ? 64 * (int)rank - tok0 : 0;   // first staged row this CTA stores
  const int wrow = tile * 128;
  const int nfirst = nst < ST ? nst : ST;
  constexpr uint32_t STB = (uint32_t)((NOW ? 0 : BW) + (NOX ? 0 : XB));
  if constexpr ((OPT & 16384) != 0) {
    // option 16384: two consumer warpgroups (threads 0..255) + one producer thread (256). WG h owns the tile's W rows
    // 64 h .. 64 h + 63 (n64 accumulators; B = the stage's W image + 8 KB h, A = the x box) and stores its own 64
    // columns. TL = (OPT >> 22) & 7: the last TL k-blocks stream per row half (half 0's TL stages, then half 1's: the
    // 8 KB half of the packed W block + the x box), so WG 0 stores while half 1's last stages stream. Same wgmmas per
    // output element and k order as the one-WG form (bitwise equal outputs). Tail stages are never refilled.
    constexpr int TL = (OPT >> 22) & 7;
    constexpr bool ER = (OPT & (1 << 25)) != 0;   // early release (wait 0 + release per main stage)
    static_assert(!CLU && WP && !NOW && !NOX && 2 * TL <= ST, "two-warpgroup pb: plain launch, packed W");
    const int NM = nst - TL, NT = nst + TL;
    uint8_t* const OT = smem + ((LayB<ST>::TOTAL + 1023) & ~1023) + ((tid >> 7) & 1) * 9216;
    if (tid == 256) {
      mbar_init(&full[0], 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(&full[0], (uint32_t)(BW + XB));
      bulk_g2s(smem, wpk + wgrp_blk(tile, 0, nst) * BW, BW, &full[0], pol_first());
      tma_2d_nh(smem + BW, &tmx, 0, tok0, &full[0]);
#pragma unroll
      for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 8);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (tid == 256) {   // first-ring stages 1 .. ST - 1 (no slot reuse yet), issued right after the barrier
      const uint64_t pw1 = pol_first();
#pragma unroll 1
      for (int is = 1; is < ST && is < NT; ++is) {
        const int kb = is < nst ? is : is - TL;
        const uint32_t wb = is < NM ? (uint32_t)BW : 8192u;
        mbar_expect_tx(&full[is], wb + (uint32_t)XB);
        bulk_g2s(smem + is * BSTG, wpk + wgrp_blk(tile, kb, nst) * BW + (is < nst ? 0 : 8192), wb, &full[is], pw1);
        tma_2d_nh(smem + is * BSTG + BW, &tmx, kb * 64, tok0, &full[is]);
      }
    }
    if (warp == 8) {   // producer
      if (lane == 0) {
        const uint64_t pw = pol_first();
#pragma unroll 1
        for (int is = ST; is < NT; ++is) {
          const int s = is % ST, kb = is < nst ? is : is - TL;
          if (is >= ST) mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
          const uint32_t wb = is < NM ? (uint32_t)BW : 8192u;
          mbar_expect_tx(&full[s], wb + (uint32_t)XB);
          bulk_g2s(smem + s * BSTG, wpk + wgrp_blk(tile, kb, nst) * BW + (is < nst ? 0 : 8192), wb, &full[s], pw);
          tma_2d_nh(smem + s * BSTG + BW, &tmx, kb * 64, tok0, &full[s]);
        }
      }
      return;
    }
    const int h = warp >> 2, w4 = warp & 3;
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll 1
    for (int j = 0; j < NM + TL; ++j) {   // j < NM: main stage j (both halves); then this WG's TL tail stages
      const bool tl = j >= NM;
      const int is = tl ? (h ? nst : NM) + (j - NM) : j;
      if (!ER && TL > 0 && h == 1 && j == NM) {   // WG 1 hands back its last main stage before half 1's stages
        wg_wait<0>();
        o2wg_fence32(acc);
        if (lane == 0) mbar_arrive(&empty[(NM - 1) % ST]);
      }
      const int s = is % ST;
      mbar_wait(&full[s], (uint32_t)((is / ST) & 1));
      const uint32_t sa = sbase + s * BSTG;
      o2wg_fence32(acc);
      wg_fence();
      const uint64_t da = desc_sw128(sa + BW), db = desc_sw128(sa + (tl ? 0u : 8192u * (uint32_t)h));
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) o2wg_mma64(acc, da + 2 * kk, db + 2 * kk);
      wg_commit();
      if (!tl) {
        if constexpr (ER) {   // early release: this stage's own MMAs done -> hand the slot back at once
          wg_wait<0>();
          o2wg_fence32(acc);
          if (lane == 0) mbar_arrive(&empty[s]);
        } else {
          wg_wait<1>();
          o2wg_fence32(acc);
          if (j >= 1 && lane == 0) mbar_arrive(&empty[(j - 1) % ST]);
        }
      } else if (!ER && h == 0 && j == NM) {
        wg_wait<1>();
        o2wg_fence32(acc);
        if (lane == 0) mbar_arrive(&empty[(NM - 1) % ST]);
      }
    }
    wg_wait<0>();
    o2wg_fence32(acc);
    {
      const int mi = lane >> 3, rr = lane & 7;
      const int jj = mi >> 1, hh = mi & 1;
#pragma unroll
      for (int jp = 0; jp < 4; ++jp) {
        const uint32_t addr = smem_u32(OT + (16 * w4 + 8 * hh + rr) * 144 + (16 * jp + 8 * jj) * 2);
        const uint32_t r0 = pack_bf2(acc[8 * jp + 0], acc[8 * jp + 1]);
        const uint32_t r1 = pack_bf2(acc[8 * jp + 2], acc[8 * jp + 3]);
        const uint32_t r2 = pack_bf2(acc[8 * jp + 4], acc[8 * jp + 5]);
        const uint32_t r3 = pack_bf2(acc[8 * jp + 6], acc[8 * jp + 7]);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
      }
    }
    bar_sync(1 + h, 128);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int c = it * 128 + (tid & 127);
      const int tl = c >> 3, cc = c & 7;
      const int tok = tok0 + tl;
      if (tok < M && tl >= tlo) {
        const uint4 val = *reinterpret_cast<const uint4*>(OT + tl * 144 + cc * 16);
        *reinterpret_cast<uint4*>(out + (size_t)tok * N + wrow + 64 * h + cc * 8) = val;
      }
    }
    return;
  }
  if (tid == 128) {
    mbar_init(&full[0], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint64_t pw = pol_first();
    mbar_expect_tx(&full[0], STB);
    if constexpr (!NOX && XF) tma_2d_nh(smem + BW, &tmx, 0, tok0, &full[0]);
    if constexpr (!NOW && (NMC0 > 0 || !MC)) {
      if constexpr (WP && (OPT & 8)) bulk_g2s_nh(smem, wpk + wgrp_blk(tile, 0, nst) * BW, BW, &full[0]);
      else if constexpr (WP) bulk_g2s(smem, wpk + wgrp_blk(tile, 0, nst) * BW, BW, &full[0], pw);
      else if constexpr (W1) tma_2d(smem, &tmw2, 0, wrow, &full[0], pw);
      else {
        tma_2d(smem, &tmw, 0, wrow, &full[0], pw);
        tma_2d(smem + 8192, &tmw, 0, wrow + 64, &full[0], pw);
      }
    }
    if constexpr (!NOX && !XF) tma_2d_nh(smem + BW, &tmx, 0, tok0, &full[0]);
#pragma unroll
    for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(&empty[s], MC ? 8 : 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (CLU) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 4) {   // producer
    if constexpr (MC) {
      if (lane == 0) {
        const uint64_t pw = pol_first();
#pragma unroll 1
        for (int is = 1; is < (NMC0 < nfirst ? NMC0 : nfirst); ++is) {
          mbar_expect_tx(&full[is], STB);
          if constexpr (!NOW) {
            if constexpr (WP) bulk_g2s(smem + is * BSTG, wpk + wgrp_blk(tile, is, nst) * BW, BW, &full[is], pw);
            else {
              tma_2d(smem + is * BSTG, &tmw, is * 64, wrow, &full[is], pw);
              tma_2d(smem + is * BSTG + 8192, &tmw, is * 64, wrow + 64, &full[is], pw);
            }
          }
          if constexpr (!NOX) tma_2d_nh(smem + is * BSTG + BW, &tmx, is * 64, tok0, &full[is]);
        }
      }
      __syncwarp();
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    }
    if (lane == 0) {
      const uint64_t pw = pol_first();
      if constexpr (MC && NMC0 == 0 && !NOW) {
        if constexpr (WP) bulk_g2s_mc(smem + rank * 8192, wpk + wgrp_blk(tile, 0, nst) * BW + rank * 8192, 8192, &full[0], (uint16_t)3u, pw);
        else tma_2d_mc(smem + rank * 8192, &tmw, 0, wrow + 64 * (int)rank, &full[0], (uint16_t)3u, pw);
      }
#pragma unroll 1
      for (int is = (MC ? (NMC0 > 1 ? NMC0 : 1) : 1); is < nst; ++is) {
        const int s = is % ST;
        if (is >= ST) mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
        mbar_expect_tx(&full[s], STB);
        if constexpr (!NOX && XF) tma_2d_nh(smem + s * BSTG + BW, &tmx, is * 64, tok0, &full[s]);
        if constexpr (!NOW) {
          if constexpr (MC && WP) bulk_g2s_mc(smem + s * BSTG + rank * 8192, wpk + wgrp_blk(tile, is, nst) * BW + rank * 8192, 8192, &full[s], (uint16_t)3u, pw);
          else if constexpr (MC) tma_2d_mc(smem + s * BSTG + rank * 8192, &tmw, is * 64, wrow + 64 * (int)rank, &full[s], (uint16_t)3u, pw);
          else if constexpr (WP && (OPT & 8)) bulk_g2s_nh(smem + s * BSTG, wpk + wgrp_blk(tile, is, nst) * BW, BW, &full[s]);
          else if constexpr (WP) bulk_g2s(smem + s * BSTG, wpk + wgrp_blk(tile, is, nst) * BW, BW, &full[s], pw);
          else if constexpr (W1) tma_2d(smem + s * BSTG, &tmw2, is * 64, wrow, &full[s], pw);
          else {
            tma_2d(smem + s * BSTG, &tmw, is * 64, wrow, &full[s], pw);
            tma_2d(smem + s * BSTG + 8192, &tmw, is * 64, wrow + 64, &full[s], pw);
          }
        }
        if constexpr (!NOX && !XF) tma_2d_nh(smem + s * BSTG + BW, &tmx, is * 64, tok0, &full[s]);
      }
    }
    return;
  }
  const int t = tid, w4 = t >> 5;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint32_t rempty = mapa(smem_u32(empty), 1u - rank);
  if constexpr (CLU) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  auto release = [&](int j) {
    const int s = j % ST;
    if (lane == 0) mbar_arrive(&empty[s]);
    if (MC && lane == 1 && j + ST < nst) mbar_arrive_cl(rempty + (uint32_t)s * 8u);
  };
#pragma unroll 1
  for (int is = 0; is < nst; ++is) {
    const int s = is % ST;
    mbar_wait(&full[s], (uint32_t)((is / ST) & 1));
    if constexpr (OPT & 2) { release(is); continue; }
    const uint32_t sa = sbase + s * BSTG;
    fence_f64(acc);
    wg_fence();
    const uint64_t da = desc_sw128(sa + BW), db = desc_sw128(sa);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma_ss128(acc, da + 2 * kk, db + 2 * kk);
    wg_commit();
    if constexpr (OPT & 8192) {
      wg_wait<0>();
      fence_f64(acc);
      release(is);
    } else {
      wg_wait<1>();
      fence_f64(acc);
      if (is >= 1) release(is - 1);
    }
  }
  wg_wait<0>();
  fence_f64(acc);
  if (!(OPT & 8192) && !(OPT & 2)) release(nst - 1);
  // epilogue: every stage this CTA was sent has been consumed -> stage memory is idle; stage the BF16 tile
  uint8_t* OT = smem;
  {
    const int mi = lane >> 3, rr = lane & 7;
    const int jj = mi >> 1, hh = mi & 1;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const uint32_t addr = smem_u32(OT + (16 * w4 + 8 * hh + rr) * BOROW + (16 * jp + 8 * jj) * 2);
      const uint32_t r0 = pack_bf2(acc[8 * jp + 0], acc[8 * jp + 1]);
      const uint32_t r1 = pack_bf2(acc[8 * jp + 2], acc[8 * jp + 3]);
      const uint32_t r2 = pack_bf2(acc[8 * jp + 4], acc[8 * jp + 5]);
      const uint32_t r3 = pack_bf2(acc[8 * jp + 6], acc[8 * jp + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
  }
  bar_sync(1, 128);
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int c = it * 128 + t;
    const int tl = c >> 4, cc = c & 15;
    const int tok = tok0 + tl;
    if (tok < M && tl >= tlo) {
      const uint4 val = *reinterpret_cast<const uint4*>(OT + tl * BOROW + cc * 16);
      *reinterpret_cast<uint4*>(out + (size_t)tok * N + wrow + cc * 8) = val;
    }
  }
}

template <int ST, int OPT>
static int launch_b(const CUtensorMap& mx, const CUtensorMap& mw, const CUtensorMap& mw2, void* out, int M, int N, int K, long long* tsb,
                    cudaStream_t st, const uint8_t* wpk, const char* xg) {
  const int smem = ((OPT & 16384) ? (LayB<ST>::TOTAL + 1023) / 1024 * 1024 + 2 * 9216 : LayB<ST>::TOTAL) + 1024;
  const int NTL = N / 128, nst = K / 64;
  if (N % 128 || K % 64 || 2 * NTL > 132 || K % 128 || K > 128 * 128) return -5;
  if ((OPT & 16384) && nst <= ((OPT >> 22) & 7)) return -5;
  auto k = pb<ST, OPT>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
  if constexpr ((OPT & 64) == 0) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(2 * NTL));
    cfg.blockDim = dim3(160);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, mx, mw, mw2, O, M, N, nst, tsb, wpk, xg);
    return e == cudaSuccess ? 0 : (int)e;
  } else {
    k<<<2 * NTL, ((OPT & 16384) ? 288 : 160), smem, st>>>(mx, mw, mw2, O, M, N, nst, tsb, wpk, xg);
    return (int)cudaGetLastError();
  }
}

template <int ST, int OPT>
static int resident_b() {
  const int smem = ((OPT & 16384) ? (LayB<ST>::TOTAL + 1023) / 1024 * 1024 + 2 * 9216 : LayB<ST>::TOTAL) + 1024;
  auto k = pb<ST, OPT>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
  if constexpr ((OPT & 64) == 0) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(132u);
    cfg.blockDim = dim3(160);
    cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int nc = 0;
    if (cudaOccupancyMaxActiveClusters(&nc, k, &cfg) != cudaSuccess) return -4;
    return 1000 + nc;
  } else {
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, ((OPT & 16384) ? 288 : 160), smem) != cudaSuccess) return -4;
    return nb;
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

#define O128_BIDS(X) @BIDS@

static int enc2(CUtensorMap* map, int64_t ptr, int rows, int cols, int brows = 64) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)brows};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(ptr), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : 1000 + (int)r;
}

int launchb(int id, int64_t x, int64_t w, int64_t out, int M, int N, int K, int64_t stream, int64_t tsb, int64_t wpk) {
  if (get_encode()) return -1;
  if (N % 128 || K % 64 || M < 65 || M > 128) return -4;
  CUtensorMap mx, mw, mw2;
  int r = enc2(&mx, x, M, K);
  if (r) return r;
  r = enc2(&mw, w, N, K);
  if (r) return r;
  r = enc2(&mw2, w, N, K, 128);
  if (r) return r;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  void* O = reinterpret_cast<void*>(out);
  switch (id) {
#define O128_BCASE(ID, ST, OPT) case ID: return launch_b<ST, OPT>(mx, mw, mw2, O, M, N, K, reinterpret_cast<long long*>(tsb), st, reinterpret_cast<const uint8_t*>(wpk), reinterpret_cast<const char*>(x));
    O128_BIDS(O128_BCASE)
#undef O128_BCASE
    default: return -2;
  }
}

int residentb(int id) {
  switch (id) {
#define O128_BRES(ID, ST, OPT) case ID: return resident_b<ST, OPT>();
    O128_BIDS(O128_BRES)
#undef O128_BRES
    default: return -2;
  }
}
}  // namespace o128
'''

_o128_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace o128 {
int launchb(int id, int64_t x, int64_t w, int64_t out, int M, int N, int K, int64_t stream, int64_t tsb, int64_t wpk);
int residentb(int id);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launchb", &o128::launchb, "block o128: BF16 TMA + SS-wgmma m64n128k16, 64-token x 128-row tiles");
  m.def("residentb", &o128::residentb, "block o128: CTAs per SM of the instance");
}
'''


def _o128_source():
    dl64 = ", ".join(f"%{i}" for i in range(64))
    dops64 = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    dl32 = ", ".join(f"%{i}" for i in range(32))
    do32 = ", ".join(f'"+f"(d[{i}])' for i in range(32))
    return (_o128_CU.replace("@DLIST64@", dl64).replace("@DOPS64@", dops64)
            .replace("@O2WG_DL32@", dl32).replace("@O2WG_DO32@", do32))


# instance id -> (ring stages, option bits: 64 plain launch (no cluster, no multicast), 512 W stage = one bulk copy of
# the packed W image, 2048 one 128-row W box, 4096 rank 1 reads the in-bounds x rows [m - 64, m); 1 << 21 is kept in
# the constant and no longer read: every x box is unhinted; 16384 two consumer warpgroups (one 64-row W half each)
# and TL = (option >> 22) & 7 last k-blocks streamed per row half (see pb))
_O128_INST = {1: (8, 6720 | (1 << 21) | 16384 | (0 << 22))}
_O128_PLAN = {"o": 1}
# layer -> (m_lo, m_hi): the cells _o128_run claims (narrow it with a one-line edit)
_O128_ROUTE = {"o": (65, 128)}
_O128_NK = {"o": (8192, 1024)}
# the packed W's 16 KB blocks are stored in the grouped order of wgrp_blk (_wgrp_group in prepare): G = 1 <<
# WGRP_GL tiles per group; the build compiles the same constant into pb
WGRP_GL = 5
_o128_EXT = None
_o128_BUILD = {}


def _o128_build(verbose=False, name="proj_o128"):
    global _o128_EXT
    if _o128_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"]
        if verbose:
            flags.append("-Xptxas=-v")
        bids = " ".join(f"X({i}, {v[0]}, {v[1]})" for i, v in sorted(_O128_INST.items()))
        _o128_EXT = load_inline(name=name, cpp_sources=[_o128_CPP],
                                  cuda_sources=[_o128_source().replace("@BIDS@", bids)
                                                .replace("@WGRP_GL@", str(int(WGRP_GL)))],
                                  extra_cuda_cflags=flags, extra_include_paths=[inc], no_implicit_headers=True,
                                  verbose=verbose)
        _o128_BUILD["s"] = time.perf_counter() - t0
    return _o128_EXT


def _o128_pack_bf16(w):
    """w [N, K] bf16 -> the 128B-swizzled smem image of every [128-row tile][64-k block] (16 KB each), tile-major
    [N / 128][K / 64][128 rows][8 chunks of 16 B] (chunk q of row r stored at q ^ (r % 8)): a lossless permutation of
    whole 16-B chunks, checked exactly by inverting it. None on failure."""
    N, K = w.shape
    if N % 128 or K % 64 or w.dtype != torch.bfloat16:
        return None
    NT, KB = N // 128, K // 64
    v = w.contiguous().view(NT, 128, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(128, device=w.device).view(128, 1)
    q = torch.arange(8, device=w.device).view(1, 8) ^ (r % 8)
    pk = v[:, :, r, q, :].contiguous()
    back = pk[:, :, r, q, :].permute(0, 2, 1, 3, 4).reshape(N, K)   # the XOR permutation is its own inverse
    if not torch.equal(back.view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    return pk.view(-1)


def _wgrp_group(pk, n, k, gl):
    """Tile-major packed W [N / 128][K / 64][16 KB] -> the grouped order [N / 128 / G][K / 64][G][16 KB], G = 1 << gl
    (the order pb reads, wgrp_blk): a lossless permutation of whole 16 KB blocks, checked exactly by inverting
    it. None if it cannot be formed (the layer then takes the default path)."""
    g = 1 << gl
    nt, kb = n // 128, k // 64
    if pk is None or nt % g or pk.numel() != nt * kb * 8192:
        return None
    u = pk.view(nt // g, g, kb, 8192).permute(0, 2, 1, 3).contiguous()
    back = u.view(nt // g, kb, g, 8192).permute(0, 2, 1, 3).reshape(-1)
    if not torch.equal(back.view(torch.int16), pk.view(torch.int16)):
        return None
    return u.view(-1)


def _o128_prepare(st):
    """Start the build in a thread (overlaps the other builds); remember the routed layers' weights and repack them (a checked permutation into the kernel's swizzled smem image)."""
    b = {"plan": {}, "w": {}, "wpk": {}, "t0": time.perf_counter()}
    st["o128"] = b
    err = []

    def _bld():
        try:
            _o128_build()
        except Exception as e:   # noqa: BLE001
            err.append(e)
    th = _o128_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"], b["err"] = th, err
    for layer in _O128_ROUTE:
        w = st.get(layer)
        n, k = _O128_NK[layer]
        if (isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and tuple(w.shape) == (n, k)
                and w.is_contiguous() and w.data_ptr() % 16 == 0):
            pk = _wgrp_group(_o128_pack_bf16(w), n, k, WGRP_GL)
            if pk is None:
                print(f"[proj o128] {layer}: BF16 repack check failed: the default path", flush=True)
            else:
                b["w"][layer], b["wpk"][layer] = w, pk
    b["t_prep"] = time.perf_counter() - b["t0"]


def _o128_finish(st):
    """Join the build, warm up and check every routed (layer, m) once against FP64 (random rows and one-nonzero probe
    rows, which must reproduce W's column exactly); route only the cells that pass."""
    b = st.get("o128")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    if b["err"] or _o128_EXT is None:
        print(f"[proj o128] build failed ({b['err'][:1]}): the default path everywhere", flush=True)
        b["plan"] = {}
        return
    ext = _o128_EXT
    b["ext"] = ext
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(1616)
    plan = {}
    for layer, w in b["w"].items():
        try:
            kid = _O128_PLAN[layer]
            n, k = _O128_NK[layer]
            if ext.residentb(kid) < 1:
                print(f"[proj o128] {layer}: kernel cannot launch ({ext.residentb(kid)}): the default path", flush=True)
                continue
            lo, hi = _O128_ROUTE.get(layer, (1, 0))
            lo, hi = max(lo, 65), min(hi, 128)
            cols = torch.randint(0, k, (64,), generator=g, device=dev)
            good = set()
            for m in range(lo, hi + 1):
                x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
                npr = m // 2
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols[:npr]] = 1.0
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = ext.launchb(kid, x.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k,
                                 torch.cuda.current_stream(dev).cuda_stream, 0, b['wpk'][layer].data_ptr())
                if rc != 0:
                    print(f"[proj o128] {layer} m {m}: launch failed ({rc}): the default path", flush=True)
                    continue
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                pe = float((out[:npr].double() - w.t()[cols[:npr]].double()).abs().max())
                if err <= 4e-3 and pe <= 2.0 ** -30 and bool(torch.isfinite(out).all()):
                    good.add(m)
                else:
                    print(f"[proj o128] {layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): "
                          "the default path", flush=True)
            if good:
                plan[layer] = frozenset(good)
        except Exception as e:   # noqa: BLE001
            print(f"[proj o128] {layer}: check failed ({type(e).__name__}: {e}): the default path", flush=True)
    torch.cuda.synchronize()
    b["plan"] = plan
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj o128] routed {[(l, min(v), max(v), len(v)) for l, v in sorted(plan.items())]}; build "
          f"{_o128_BUILD.get('s', 0.0):.1f} s, prepare {b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _o128_run(data, state):
    """64 < m <= 128: the block's kernel where prepare routed (layer, m), else None (the default path runs)."""
    b = state.get("o128") if isinstance(state, dict) else None
    if b is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    ms = b["plan"].get(layer)
    M = x.shape[0]
    if ms is None or M not in ms:
        return None
    n, k = _O128_NK[layer]
    if (x.dim() != 2 or x.shape[1] != k or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 256
            or data["config"].get("n", n) != n):
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = b["ext"].launchb(_O128_PLAN[layer], x.data_ptr(), b["w"][layer].data_ptr(), out.data_ptr(), M, n, k,
                          torch.cuda.current_stream(x.device).cuda_stream, 0, b['wpk'][layer].data_ptr())
    if rc != 0:
        raise RuntimeError(f"block o128 kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block router-b: the router (FP32 W [256, 8192] as the allowed BF16 hi + lo pair, FP32
# accumulation and output) at 2 <= m <= 256, own module proj_router_b (namespace router_b); _ROUTER_B_KIND below maps each
# m window to a kernel:
#  * m 33..256 ("kind 1"): the router-a block's rtn kernel (non-swapped split-K wgmma m64n64k16, one consumer warpgroup,
#    early W ring, 4 zero CTAs with monotonic per-call ready values, per-warp red.v4 epilogue) reused with two
#    edits: the opaque dry-run flag is made warp-uniform with __shfl_sync (so the stage / wgmma-descriptor
#    math under the branch on it is warp-uniform by construction), the zero-ready wait moves from before the
#    staging to right before the reds, and the consumer keeps two wgmma groups in flight (wait<2>); S K splits per m
#    window (fewer, longer CTAs: 96 CTAs at m 65..192).
#  * m 9..32 ("kind 6"): the rts kernel (swap-AB split-K hi|lo wgmma, FP32 accumulation, x boxes into a 16- / 24- /
#    32-row tile) with half-row tiles: each CTA takes 32 W rows and its A tile is [their hi plane; their lo plane],
#    so one wgmma per k-step covers hi and lo and the grid is 4 + 8 S = 132 CTAs at S 16.
#  * m 9..16 / 2..8 ("kind 5" / "21"): block m32's skt register-ring kernel (split 0's helper zeroes; epilogue
#    without a staging pass) at 32-row tiles with a 16- / 8-token tile (MT 2 / 1; kind 21 issues the x loads before
#    the W burst); kind 5 keeps an m in 9..16 only where kind 6 fails prepare's checks; m 2..8 reach this block
#    through block router-small's kernel_fn hook.
#  Every other m keeps the default path.
# Everything is checked against FP64 in prepare
# (dense + one-hot probe rows, every routed m, three calls each); a failing m or a build / residency failure keeps
# the default path. Names: _router_b_* / _ROUTER_B_*, module proj_router_b, C++ namespace router_b, state st["router_b"].
import threading as _router_b_threading

# layer -> (m_lo, m_hi): narrow the claim here (one-line edit); _router_b_run returns None outside
_ROUTER_B_ROUTE = {"router": (2, 256)}   # m 2..8 reach router-b through block router-small's hook
# (m_lo, m_hi, kind, S): kind 1 = rtn-v (S K splits; grid 4 + 4 ceil(m / 64) S), kind 3 = block m32's skt at RT 2, MT 3
# (S unused), kind 4 = rts (S = code TN * 100 + NKB), kind 5 = block m32's skt at RT 2, MT 2 (16-token tile, S unused),
# kind 6 = rts with half-row hi|lo tiles (S = code 10000 + TN * 100 + NKB), kind 21 = block m32's skt at RT 2, MT 1
# (8-token tile, the x loads issued before the W burst; S unused); where windows overlap, a later entry replaces
# an earlier one at each m where it passes prepare's checks; m outside these windows keeps the default path
_ROUTER_B_KIND = ((2, 8, 21, 0), (9, 16, 5, 0), (9, 16, 6, 11608), (17, 24, 6, 12408), (25, 32, 6, 13208), (33, 64, 1, 22), (65, 128, 1, 12), (129, 192, 1, 8), (193, 256, 1, 8))
_ROUTER_B_CU = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace router_b {
#define RTB_DEVI __device__ __forceinline__

RTB_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RTB_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
RTB_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
RTB_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
RTB_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
RTB_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
RTB_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  (void)pol;   // x boxes carry no L2 cache hint (no evict_last line, nothing to release)
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
RTB_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
RTB_DEVI uint64_t pol_xn() { return 0; }   // unused (the x boxes carry no L2 cache hint)
RTB_DEVI uint64_t desc_sw128(const void* p) {
  const uint64_t a = smem_u32(p);
  return ((a & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
RTB_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
RTB_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> RTB_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NA> RTB_DEVI void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <int N> struct Mma;
template <> struct Mma<64> {
  static RTB_DEVI void run(float (&d)[32], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b));
  }
};
template <> struct Mma<128> {
  static RTB_DEVI void run(float (&d)[64], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b));
  }
};

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}



namespace w1v {

constexpr int WPL = 64 * 128;   // one plane of one unit: 64 W rows x 64 k, 128B-swizzled (8 KB)
constexpr int NTHR = 224;
constexpr int SPITCH = 72;      // staging row pitch (floats): 8-byte shared stores and 16-byte shared loads conflict-free

template <int TM, int STAGES>
__global__ void __launch_bounds__(224, 1)
rtn_main(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, float* __restrict__ out,
         int M, int m_tiles, int S, int KB, unsigned* __restrict__ ctr, int Z, unsigned long long* __restrict__ ts) {
  // Zeroing protocol: Z zero CTAs zero the output tiles and publish ready[tile] = zero-call count + 1; every
  // compute CTA's helper takes a ticket on ctr[tile] (call c draws [c S, (c + 1) S)) and waits for ready >= c + 1.
  // Named barriers: 3 = stage-barrier inits visible to consumers + x warp (192), 4 = rdy init visible (160).
  constexpr int XB = TM * 128;
  constexpr int STAGE = 2 * WPL + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  uint64_t* rdy = empty + STAGES;
  // indexed from smem_raw, so the staging is addressed as shared memory (not through generic addresses); same byte offset as smem's
  float* stg = reinterpret_cast<float*>(smem_raw + ((uintptr_t)smem - (uintptr_t)smem_raw) + STAGES * STAGE + 256);   // [4 warps][16 tokens][SPITCH]
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  if ((int)blockIdx.x < Z) {   // zero CTA z: zeroes tiles z, z + Z, ... and publishes them
    const int z = blockIdx.x;
    const int ntiles = 4 * m_tiles;
    const int ntz = (ntiles - z + Z - 1) / Z;   // <= 16 < 224
    unsigned zc = 0;
    if (tid < ntz) zc = atomicAdd(ctr + 128 + z + tid * Z, 1u);
    for (int q = 0; q < ntz; ++q) {
      const int t2 = z + q * Z;
      const int mt2 = t2 >> 2, nt2 = t2 & 3;
      const int mlim2 = M - mt2 * TM;
      float4* oz = reinterpret_cast<float4*>(out + (size_t)(mt2 * TM) * 256 + nt2 * 64);
      for (int i = tid; i < TM * 16; i += NTHR) {
        const int r = i >> 4;
        if (r < mlim2) oz[(size_t)r * 64 + (i & 15)] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();
    if (tid < ntz) {
      __threadfence();
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctr + 64 + z + tid * Z), "r"(zc + 1u) : "memory");
    }
    return;
  }
  int b = (int)blockIdx.x - Z;
  const int nt = b & 3;
  b >>= 2;
  // no integer division before the first copy: __fdividef with +0.5 margins (exact for b < 128, m_tiles <= 4, S <= 32)
  const int split = (int)__fdividef((float)b + 0.5f, (float)m_tiles);
  const int mt = b - split * m_tiles;
  const int tile = mt * 4 + nt;
  const float fS = (float)S;
  const int kb0 = (int)__fdividef((float)(split * KB) + 0.5f, fS);
  const int kb1 = (int)__fdividef((float)((split + 1) * KB) + 0.5f, fS);
  const int nkb = kb1 - kb0;
  const int nfirst = nkb < STAGES ? nkb : STAGES;
  if (warp_id == 4) {   // producer warp: thread 128 inits stage 0's barrier and issues its W unit + x box at once, then
    // the other barriers; releases the consumers; then every stage's W unit and x box from this thread
    if (tid == 128) {
      const uint64_t pw0 = pol_first();
      const uint64_t px0 = pol_xn();
      mbar_init(&full[0], 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(&full[0], STAGE);
      bulk_g2s(smem, wpk + ((size_t)nt * KB + kb0) * (2 * WPL), 2 * WPL, &full[0], pw0);
      tma_2d(smem + 2 * WPL, &tmx, kb0 * 64, mt * TM, &full[0], px0);
#pragma unroll
      for (int s = 1; s < STAGES; ++s) mbar_init(&full[s], 1);
#pragma unroll
      for (int s = 0; s < STAGES; ++s) mbar_init(&empty[s], 4);   // 4 consumer warps
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 3, 192;" ::: "memory");
    if (tid == 128) {
      const uint64_t pw = pol_first();
      const uint64_t px = pol_xn();
      for (int it = 1; it < nfirst; ++it) {
        mbar_expect_tx(&full[it], STAGE);   // W + x bytes
        bulk_g2s(smem + it * STAGE, wpk + ((size_t)nt * KB + kb0 + it) * (2 * WPL), 2 * WPL, &full[it], pw);
        tma_2d(smem + it * STAGE + 2 * WPL, &tmx, (kb0 + it) * 64, mt * TM, &full[it], px);
      }
      for (int it = nfirst; it < nkb; ++it) {
        const int s = it % STAGES;
        mbar_wait(&empty[s], ((it / STAGES) - 1) & 1);
        mbar_expect_tx(&full[s], STAGE);
        uint8_t* st = smem + s * STAGE;
        const int kb = kb0 + it;
        bulk_g2s(st, wpk + ((size_t)nt * KB + kb) * (2 * WPL), 2 * WPL, &full[s], pw);
        tma_2d(st + 2 * WPL, &tmx, kb * 64, mt * TM, &full[s], px);
      }
    }
    return;
  }
  if (warp_id == 5) {   // tensor-map prefetch at entry (the producer issues every x box)
    if (tid == 160) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    asm volatile("bar.sync 3, 192;" ::: "memory");
    return;
  }
  if (warp_id == 6) {   // helper warp: ticket + ready barrier at entry, then wait for the zero CTA's ready value
    unsigned ticket = 0;
    if (tid == 192) {
      ticket = atomicAdd(ctr + tile, 1u);   // tickets of one call: [c*S, (c+1)*S)
      mbar_init(rdy, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 4, 160;" ::: "memory");
    if (tid == 192) {
      const unsigned target = ticket / (unsigned)S + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + tile) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(rdy);
    }
    return;
  }
  asm volatile("bar.sync 3, 192;" ::: "memory");
  const int mlim = M - mt * TM;
  // consumer warpgroup: D[TM tokens][64 W rows] += x . Whi^T + x . Wlo^T over every k-block (A = x, B = W)
  const int warp = tid >> 5, lane = tid & 31;
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  float* sw = stg + warp * (16 * SPITCH);
  const int g = lane >> 2, q4 = lane & 3;
  // pass 0 = the epilogue with every memory access predicated off (`real` is opaque to the compiler so the
  // same instructions run in both passes), pass 1 = main loop + the real epilogue
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  int real;
  asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
  real = __shfl_sync(0xffffffffu, real, 0);
  if (real) {
  for (int it = 0; it < nkb; ++it) {
    const int s = it % STAGES;
    mbar_wait(&full[s], (it / STAGES) & 1);
    uint8_t* st = smem + s * STAGE;
    const uint64_t dh = desc_sw128(st), dl = desc_sw128(st + WPL), dx = desc_sw128(st + 2 * WPL);
    fence_acc(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      Mma<64>::run(acc, dx + 2 * kk, dh + 2 * kk);
      Mma<64>::run(acc, dx + 2 * kk, dl + 2 * kk);
    }
    wg_commit();
    wg_wait<2>();
    fence_acc(acc);
    if (it >= 2 && lane == 0) mbar_arrive(&empty[(it - 2) % STAGES]);
  }
  wg_wait<0>();
  fence_acc(acc);
  }
  // per-warp staging: the warp's 16 tokens x 64 W rows; acc[4j + r]: token 16 warp + g + 8 (r >> 1), row 8 j + 2 q4 + (r & 1)
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (real) {
      *reinterpret_cast<float2*>(sw + g * SPITCH + 8 * j + 2 * q4) = make_float2(acc[4 * j], acc[4 * j + 1]);
      *reinterpret_cast<float2*>(sw + (g + 8) * SPITCH + 8 * j + 2 * q4) = make_float2(acc[4 * j + 2], acc[4 * j + 3]);
    }
  }
  __syncwarp();
  if (real) {
  asm volatile("bar.sync 4, 160;" ::: "memory");   // warp 6 initialized rdy
  mbar_wait(rdy, 0);
  }
  const int c4 = (lane & 15) * 4;
  float* obase = out + (size_t)(mt * TM + 16 * warp) * 256 + nt * 64 + c4;
  const int rlim = mlim - 16 * warp;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int r = (lane >> 4) + 2 * k;
    if (real && r < rlim) {
      const float4 v = *reinterpret_cast<const float4*>(sw + r * SPITCH + c4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(obase + (size_t)r * 256), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
  }
}

template <int TM>
static int launch_t(const void* x, const void* wpk, float* out, int M, int S, int Zreq, unsigned* ctr, cudaStream_t st, unsigned long long* ts) {
  constexpr int STAGE = 2 * WPL + TM * 128;
  constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
  const int smem = STAGES * STAGE + 1024 + 256 + 4 * 16 * SPITCH * 4;
  if (get_encode()) return -1;
  CUtensorMap map;
  cuuint64_t dims[2] = {8192u, (cuuint64_t)M};
  cuuint64_t strides[1] = {8192u * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)TM};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  auto k = rtn_main<TM, STAGES>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  const int m_tiles = (M + TM - 1) / TM;
  const int compute = 4 * m_tiles * S;
  const int Z = Zreq < 132 - compute ? Zreq : 132 - compute;
  if (Z < 1 || m_tiles * 4 > 64) return -3;   // co-residency (one CTA per SM, >= 1 zero CTA) and counter block size
  k<<<Z + compute, NTHR, smem, st>>>(map, reinterpret_cast<const uint8_t*>(wpk), out, M, m_tiles, S, 128, ctr, Z, ts);
  return (int)cudaGetLastError();
}
static int launchn(int64_t x, int64_t wpk, int64_t out, int M, int TMQ, int S, int64_t ctr, int64_t stream, int64_t tsp) {
  unsigned long long* ts = reinterpret_cast<unsigned long long*>(tsp);
  unsigned* c = reinterpret_cast<unsigned*>(ctr) + (size_t)M * 256;   // this m's counter block
  const int TM = TMQ % 1000, Z = TMQ / 1000 ? TMQ / 1000 : 4;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (TM == 64) return launch_t<64>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk),
                                    reinterpret_cast<float*>(out), M, S, Z, c, st, ts);
  return -2;
}
}  // namespace w1v
namespace w1s {
// rts: swap-AB split-K hi|lo router for small m: A = 64 W rows of one n-tile (the hi and lo planes of the rtn unit,
// K-major 128B-swizzled), B = x (TN tokens x 64 k, TMA box of min(M, TN) rows), D[64 W rows][TN tokens] in one
// consumer warpgroup over the CTA's NKB k-blocks (all copies issued at entry: one ring round, no empty barriers);
// Z zero CTAs with ready values (rtn's protocol, n-tile = tile); staged red.v4 epilogue (2 tokens x 256 B per warp
// instruction). Grid Z + 4 S, S = 128 / NKB.
// RH = 1: a CTA takes 32 W rows (half an n-tile); its A tile is [those rows' hi plane; their lo plane] (two 4 KB
// bulk copies per k-block), so one wgmma per k-step covers hi and lo (D rows 0..31 = hi, 32..63 = lo, added in the
// epilogue). Grid Z + 8 S: twice the CTAs at the same S (the same number of partials per output).
constexpr int WPL = 64 * 128;
constexpr int NTHR = 224;
constexpr int SP = 68;          // staging pitch (floats): conflict-free shared stores, 16-B aligned rows
template <int TN> struct MmaS;
template <> struct MmaS<8> {
  static RTB_DEVI void run(float (&d)[4], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b));
  }
};
template <> struct MmaS<16> {
  static RTB_DEVI void run(float (&d)[8], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(a), "l"(b));
  }
};
template <> struct MmaS<24> {
  static RTB_DEVI void run(float (&d)[12], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]) : "l"(a), "l"(b));
  }
};
template <> struct MmaS<32> {
  static RTB_DEVI void run(float (&d)[16], uint64_t a, uint64_t b) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(a), "l"(b));
  }
};

template <int TN, int NKB, int RH = 0>
__global__ void __launch_bounds__(224, 1)
rts_main(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, float* __restrict__ out,
         int M, int S, unsigned* __restrict__ ctr, int Z) {
  // Named barriers: 3 = stage-barrier inits visible to consumers + x warp (192), 4 = rdy init visible (160),
  // 5 = the consumer warpgroup's staging done (128).
  constexpr int XB = TN * 128;
  constexpr int WB = RH ? WPL : 2 * WPL;
  constexpr int STAGE = WB + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + NKB * STAGE);
  uint64_t* rdy = full + NKB;
  float* stg = reinterpret_cast<float*>(smem + NKB * STAGE + 256);   // [TN tokens][SP]
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  if ((int)blockIdx.x < Z) {   // zero CTA z: zeroes n-tiles z, z + Z, ... and publishes them
    const int z = blockIdx.x;
    const int ntz = (4 - z + Z - 1) / Z;
    unsigned zc = 0;
    if (tid < ntz) zc = atomicAdd(ctr + 128 + z + tid * Z, 1u);
    for (int q = 0; q < ntz; ++q) {
      float4* oz = reinterpret_cast<float4*>(out + (z + q * Z) * 64);
      for (int i = tid; i < M * 16; i += NTHR) oz[(size_t)(i >> 4) * 64 + (i & 15)] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    if (tid < ntz) {
      __threadfence();
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ctr + 64 + z + tid * Z), "r"(zc + 1u) : "memory");
    }
    return;
  }
  const int b = (int)blockIdx.x - Z;
  const int nq = RH ? (b & 7) : (b & 3);   // column tile: 32 (RH) or 64 W rows
  const int nt = RH ? (nq >> 1) : nq;      // the 64-row n-tile (unit, zero tile, ready value)
  const int kb0 = (RH ? (b >> 3) : (b >> 2)) * NKB;
  if (warp_id == 4) {   // producer: thread 128 inits stage 0's barrier and issues its W unit + x box at once, then the
    // other barriers, releases the consumers, and issues every later stage's W unit and x box (x without L2 hint)
    const uint32_t xbytes = (uint32_t)(M < TN ? M : TN) * 128u;
    const uint8_t* wsrc = wpk + ((size_t)nt * 128 + kb0) * (2 * WPL) + (RH ? (nq & 1) * (WPL / 2) : 0);
    if (tid == 128) {
      const uint64_t pw0 = pol_first();
      const uint64_t px0 = pol_xn();
      mbar_init(&full[0], 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(&full[0], WB + xbytes);
      if (RH) {
        bulk_g2s(smem, wsrc, WPL / 2, &full[0], pw0);
        bulk_g2s(smem + WPL / 2, wsrc + WPL, WPL / 2, &full[0], pw0);
      } else {
        bulk_g2s(smem, wsrc, 2 * WPL, &full[0], pw0);
      }
      tma_2d(smem + WB, &tmx, kb0 * 64, 0, &full[0], px0);
#pragma unroll
      for (int s = 1; s < NKB; ++s) mbar_init(&full[s], 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 3, 192;" ::: "memory");
    if (tid == 128) {
      const uint64_t pw = pol_first();
      const uint64_t px = pol_xn();
#pragma unroll
      for (int it = 1; it < NKB; ++it) {
        mbar_expect_tx(&full[it], WB + xbytes);
        if (RH) {
          bulk_g2s(smem + it * STAGE, wsrc + (size_t)it * (2 * WPL), WPL / 2, &full[it], pw);
          bulk_g2s(smem + it * STAGE + WPL / 2, wsrc + (size_t)it * (2 * WPL) + WPL, WPL / 2, &full[it], pw);
        } else {
          bulk_g2s(smem + it * STAGE, wsrc + (size_t)it * (2 * WPL), 2 * WPL, &full[it], pw);
        }
        tma_2d(smem + it * STAGE + WB, &tmx, (kb0 + it) * 64, 0, &full[it], px);
      }
    }
    return;
  }
  if (warp_id == 5) {   // tensor-map prefetch at entry (the producer issues every x box)
    if (tid == 160) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    asm volatile("bar.sync 3, 192;" ::: "memory");
    return;
  }
  if (warp_id == 6) {   // helper warp: ticket + ready barrier at entry, then wait for the zero CTA's ready value
    unsigned ticket = 0;
    if (tid == 192) {
      ticket = atomicAdd(ctr + nq, 1u);   // tickets of one call: [c*S, (c+1)*S)
      mbar_init(rdy, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 4, 160;" ::: "memory");
    if (tid == 192) {
      const unsigned target = ticket / (unsigned)S + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + nt) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(rdy);
    }
    return;
  }
  asm volatile("bar.sync 3, 192;" ::: "memory");
  // consumer warpgroup: D[64 W rows][TN tokens] += Whi . x^T + Wlo . x^T over the CTA's k-blocks (A = W, B = x)
  const int warp = tid >> 5, lane = tid & 31;
  float acc[TN / 2], acc2[TN / 2];   // odd k-steps accumulate on the second set (added after the loop)
#pragma unroll
  for (int i = 0; i < TN / 2; ++i) acc[i] = acc2[i] = 0.f;
#pragma unroll
  for (int it = 0; it < NKB; ++it) {
    mbar_wait(&full[it], 0);
    uint8_t* st = smem + it * STAGE;
    const uint64_t dh = desc_sw128(st), dl = desc_sw128(st + WPL), dx = desc_sw128(st + WB);
    fence_acc(acc);
    fence_acc(acc2);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      if (kk & 1) {
        MmaS<TN>::run(acc2, dh + 2 * kk, dx + 2 * kk);
        if (!RH) MmaS<TN>::run(acc2, dl + 2 * kk, dx + 2 * kk);
      } else {
        MmaS<TN>::run(acc, dh + 2 * kk, dx + 2 * kk);
        if (!RH) MmaS<TN>::run(acc, dl + 2 * kk, dx + 2 * kk);
      }
    }
    wg_commit();
  }
  wg_wait<0>();
  fence_acc(acc);
  fence_acc(acc2);
#pragma unroll
  for (int i = 0; i < TN / 2; ++i) acc[i] += acc2[i];
  // staging: acc[4j + r] = D[W row 16 warp + g + 8 (r >> 1)][token 8 j + 2 q4 + (r & 1)] -> stg[token][W row]
  const int g = lane >> 2, q4 = lane & 3;
#pragma unroll
  for (int j = 0; j < TN / 8; ++j)
#pragma unroll
    for (int r = 0; r < 4; ++r)
      stg[(8 * j + 2 * q4 + (r & 1)) * SP + 16 * warp + g + 8 * (r >> 1)] = acc[4 * j + r];
  asm volatile("bar.sync 5, 128;" ::: "memory");
  constexpr int CW = RH ? 8 : 16;                   // float4 per token row of this CTA's columns
  constexpr int NIT = (TN * CW + 127) / 128;        // float4s per consumer thread, loaded before the ready wait
  float* obase = out + (RH ? nq * 32 : nt * 64);
  float4 v[NIT];
#pragma unroll
  for (int k = 0; k < NIT; ++k) {
    const int i = tid + 128 * k, tok = i / CW, c4 = (i % CW) * 4;
    v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (i < TN * CW && tok < M) {
      v[k] = *reinterpret_cast<const float4*>(stg + tok * SP + c4);
      if (RH) {   // hi rows + lo rows of the same W rows
        const float4 u = *reinterpret_cast<const float4*>(stg + tok * SP + 32 + c4);
        v[k].x += u.x; v[k].y += u.y; v[k].z += u.z; v[k].w += u.w;
      }
    }
  }
  asm volatile("bar.sync 4, 160;" ::: "memory");   // warp 6 initialized rdy
  mbar_wait(rdy, 0);                                // this call's zeroes of the n-tile are visible
#pragma unroll
  for (int k = 0; k < NIT; ++k) {
    const int i = tid + 128 * k, tok = i / CW, c4 = (i % CW) * 4;
    if (i < TN * CW && tok < M)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(obase + (size_t)tok * 256 + c4), "f"(v[k].x), "f"(v[k].y), "f"(v[k].z), "f"(v[k].w) : "memory");
  }
}

template <int TN, int NKB, int RH>
static int smem_bytes() { return NKB * ((RH ? WPL : 2 * WPL) + TN * 128) + 1024 + 256 + TN * SP * 4; }

template <int TN, int NKB, int RH = 0>
static int launch_t(const void* x, const void* wpk, float* out, int M, unsigned* ctr, cudaStream_t st, bool query) {
  const int smem = smem_bytes<TN, NKB, RH>();
  auto k = rts_main<TN, NKB, RH>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -5;
    attr = true;
  }
  const int S = 128 / NKB;
  const int compute = (RH ? 8 : 4) * S;
  const int Z = 4;
  if (query) {
    int dev = 0, sms = 0, per_sm = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, NTHR, smem) != cudaSuccess) return 0;
    return (long long)per_sm * sms >= (long long)(Z + compute) ? 1 : 0;
  }
  if (M < 1 || M > TN || Z + compute > 132) return -3;
  if (get_encode()) return -1;
  CUtensorMap map;
  cuuint64_t dims[2] = {8192u, (cuuint64_t)M};
  cuuint64_t strides[1] = {8192u * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)(M < TN ? M : TN)};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  k<<<Z + compute, NTHR, smem, st>>>(map, reinterpret_cast<const uint8_t*>(wpk), out, M, S, ctr, Z);
  return (int)cudaGetLastError();
}
static int go(int code, const void* x, const void* wpk, float* out, int M, unsigned* ctr, cudaStream_t st, bool query) {
  switch (code) {
    case 13208: return launch_t<32, 8, 1>(x, wpk, out, M, ctr, st, query);
    case 12408: return launch_t<24, 8, 1>(x, wpk, out, M, ctr, st, query);
    case 11608: return launch_t<16, 8, 1>(x, wpk, out, M, ctr, st, query);
    default: return query ? 0 : -2;
  }
}
}  // namespace w1s

namespace skt {
__device__ __forceinline__ uint4 ldg_nc4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int RT, int MT, int NW, int KBW, int D, int MINB, bool XF = false>
__global__ void __launch_bounds__((NW + 1) * 32, MINB)
skt_kernel(const uint4* __restrict__ Wh, const uint4* __restrict__ Wl, const __nv_bfloat16* __restrict__ x,
           float* __restrict__ out, int M, int ldx, int KB, unsigned* __restrict__ ctr) {
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16;
  constexpr int LDC = ROWS + 4;
  constexpr int NC = NW * 32;
  extern __shared__ float red[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int q = blockIdx.x, rg = blockIdx.y;
  const int CS = gridDim.x;
  const int n0 = rg * ROWS;
  if (warp == NW) {   // helper warp
    if (q == 0) {
      float4* oz = reinterpret_cast<float4*>(out);
      for (int i = lane; i < M * (ROWS / 4); i += 32) {
        const int tok = i / (ROWS / 4), c = i - tok * (ROWS / 4);
        oz[((size_t)tok * 256 + n0) / 4 + c] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        atomicAdd(ctr + 64 + rg, 1u);
      }
    } else if (lane == 0) {
      const unsigned ticket = atomicAdd(ctr + rg, 1u);
      const unsigned target = ticket / (unsigned)(CS - 1) + 1u;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + 64 + rg) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(32);
      }
    }
    __syncwarp();
    bar_arrive(1, NC + 32);
    return;
  }
  const int blk0 = (q * NW + warp) * KBW;
  const size_t wo = ((size_t)(rg * RT) * KB + blk0) * 64 + lane;
  const uint4* wh = Wh + wo;
  const uint4* wl = Wl + wo;
  const uint4* xr[MT];
  bool xok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tok = m * 8 + g;
    xok[m] = tok < M;
    xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tok : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  }
  uint4 wr[DD][RT][4];
  uint4 xq[DD][MT];
  if constexpr (XF) {   // x first (the first MMA needs it; rz's order)
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      wr[j][r][0] = ldg_nc4(wh + ((size_t)r * KB + j) * 64);
      wr[j][r][1] = ldg_nc4(wh + ((size_t)r * KB + j) * 64 + 32);
      wr[j][r][2] = ldg_nc4(wl + ((size_t)r * KB + j) * 64);
      wr[j][r][3] = ldg_nc4(wl + ((size_t)r * KB + j) * 64 + 32);
    }
  if constexpr (!XF) {
#pragma unroll
  for (int j = 0; j < DD; ++j)
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  }
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 4; ++h)
          mma16816(acc[r][m], wr[s][r][h].x, wr[s][r][h].y, wr[s][r][h].z, wr[s][r][h].w,
                   (h & 1) ? xq[s][m].z : xq[s][m].x, (h & 1) ? xq[s][m].w : xq[s][m].y);
      }
    if (j + DD < KBW) {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        wr[s][r][0] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][1] = ldg_nc4(wh + ((size_t)r * KB + j + DD) * 64 + 32);
        wr[s][r][2] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64);
        wr[s][r][3] = ldg_nc4(wl + ((size_t)r * KB + j + DD) * 64 + 32);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[s][m] = xok[m] ? __ldg(xr[m] + (j + DD) * 4) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // token-major partial tiles (pitch LDC: conflict-free shared stores); one float4 (token, 4 rows) per thread, summed over the
  // NW warps in a fixed tree before the helper join, its red right after the join
  constexpr int TPW = MT * 8 * LDC;
  static_assert(MT * 8 * (ROWS / 4) <= NC && NW * TPW <= NW * EPW + MT * 8 * LDC && (NW & (NW - 1)) == 0, "epilogue");
  float* rw = red + (size_t)warp * TPW;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) rw[(m * 8 + 2 * t + (c & 1)) * LDC + r * 16 + g + 8 * (c >> 1)] = acc[r][m][c];
  bar_sync(2, NC);
  const bool act = tid < M * (ROWS / 4);
  const int tok = tid / (ROWS / 4), c4 = (tid - tok * (ROWS / 4)) * 4;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (act) {
    float4 p[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) p[w] = *reinterpret_cast<const float4*>(red + (size_t)w * TPW + tok * LDC + c4);
#pragma unroll
    for (int hs = NW / 2; hs >= 1; hs >>= 1)
#pragma unroll
      for (int a = 0; a < hs; ++a) {
        p[a].x += p[a + hs].x; p[a].y += p[a + hs].y; p[a].z += p[a + hs].z; p[a].w += p[a + hs].w;
      }
    v = p[0];
  }
  bar_sync(1, NC + 32);   // the helper warp joins: this call's zeroes of the row tile are visible
  if (act) {
    float* p = out + (size_t)tok * 256 + n0 + c4;
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
  }
}
}  // namespace skt

// kind 4: rts (swap-AB, TN tokens, NKB k-blocks per CTA; code = TN * 100 + NKB), 4 zero CTAs, grid 4 + 512 / NKB
int launch_rts(int64_t x, int64_t wpk, int64_t out, int M, int code, int64_t ctr, int64_t stream) {
  unsigned* c = reinterpret_cast<unsigned*>(ctr) + (size_t)M * 256;   // this m's counter block
  return w1s::go(code, reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(wpk), reinterpret_cast<float*>(out),
                 M, c, reinterpret_cast<cudaStream_t>(stream), false);
}
int resident_rts(int code) { return w1s::go(code, nullptr, nullptr, nullptr, 1, nullptr, 0, true); }
// kind 1: rtn-v (the router-a block's rtn + warp-uniform descriptors + late zero-ready wait), TM 64, 4 zero CTAs, S K splits
// (>= 2 k-blocks each): grid 4 + 4 ceil(M / 64) S <= 132, one CTA per SM (checked by resident() in prepare)
int launch(int64_t x, int64_t wpk, int64_t out, int M, int S, int64_t ctr, int64_t stream) {
  if (M < 1 || M > 256) return -1;
  const int mt = (M + 63) / 64;
  if (S < 1 || 4 + 4 * mt * S > 132 || 128 / S < 2) return -3;
  return w1v::launchn(x, wpk, out, M, 4064, S, ctr, stream, 0);
}
// 1 if a grid of `grid` CTAs of the kind-1 kernel is co-resident on this GPU (the zeroing protocol relies on it)
int resident(int grid) {
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
  constexpr int STAGE = 2 * w1v::WPL + 64 * 128;
  constexpr int STAGES = (196608 / STAGE) > 8 ? 8 : (196608 / STAGE);
  const int smem = STAGES * STAGE + 1024 + 256 + 4 * 16 * w1v::SPITCH * 4;
  auto k = w1v::rtn_main<64, STAGES>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, w1v::NTHR, smem) != cudaSuccess) return 0;
  return (long long)per_sm * sms >= (long long)grid ? 1 : 0;
}
// kind 3: block m32's skt <RT 2, MT 3, NW 8, KBW 1, D 1, MINB 2> (24-token tile): grid (CS 32, 8 row groups), split 0's helper
// warp zeroes its row tile, the other splits' helpers take tickets and wait for its ready value (the earlier protocol)
template <int RT, int MT, int NW, int KBW, int D, int MINB, bool XF = false>
static int skt_go(const void* wh, const void* wl, const void* x, float* out, int M, int ldx, unsigned* ctr, cudaStream_t s,
                  bool query) {
  const int KB = 256;
  const int CS = KB / (NW * KBW);
  const int smem = (NW * RT * MT * 128 + MT * 8 * (RT * 16 + 4)) * 4;
  auto k = skt::skt_kernel<RT, MT, NW, KBW, D, MINB, XF>;
  static bool init = false;
  if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
               init = true; }
  if (query) {
    int dev = 0, sms = 0, per_sm = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, (NW + 1) * 32, smem) != cudaSuccess) return 0;
    return (long long)per_sm * sms >= (long long)CS * (256 / (16 * RT)) ? 1 : 0;
  }
  if (M > 8 * MT || M < 1 || KB % (NW * KBW) || CS < 2) return -1;
  k<<<dim3(CS, 256 / (16 * RT)), (NW + 1) * 32, smem, s>>>(reinterpret_cast<const uint4*>(wh), reinterpret_cast<const uint4*>(wl),
      reinterpret_cast<const __nv_bfloat16*>(x), out, M, ldx, KB, ctr);
  return (int)cudaGetLastError();
}
int launch_skt(int kind, int64_t wh, int64_t wl, int64_t x, int64_t out, int M, int ldx, int64_t ctr, int64_t stream) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const void* a = (const void*)wh; const void* b = (const void*)wl; const void* c = (const void*)x;
  if (kind == 3) return skt_go<2, 3, 8, 1, 1, 2>(a, b, c, (float*)out, M, ldx, (unsigned*)ctr, s, false);
  if (kind == 5) return skt_go<2, 2, 8, 1, 1, 2>(a, b, c, (float*)out, M, ldx, (unsigned*)ctr, s, false);
  if (kind == 21) return skt_go<2, 1, 8, 2, 2, 1, true>(a, b, c, (float*)out, M, ldx, (unsigned*)ctr, s, false);
  return -4;
}
int resident_skt(int kind) {
  if (kind == 3) return skt_go<2, 3, 8, 1, 1, 2>(nullptr, nullptr, nullptr, nullptr, 1, 0, nullptr, 0, true);
  if (kind == 5) return skt_go<2, 2, 8, 1, 1, 2>(nullptr, nullptr, nullptr, nullptr, 1, 0, nullptr, 0, true);
  if (kind == 21) return skt_go<2, 1, 8, 2, 2, 1, true>(nullptr, nullptr, nullptr, nullptr, 1, 0, nullptr, 0, true);
  return 0;
}
}  // namespace router_b
"""
_ROUTER_B_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
namespace router_b {
int launch(int64_t x, int64_t wpk, int64_t out, int M, int S, int64_t ctr, int64_t stream);
int resident(int grid);
int launch_skt(int kind, int64_t wh, int64_t wl, int64_t x, int64_t out, int M, int ldx, int64_t ctr, int64_t stream);
int resident_skt(int kind);
int launch_rts(int64_t x, int64_t wpk, int64_t out, int M, int code, int64_t ctr, int64_t stream);
int resident_rts(int code);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &router_b::launch, "router-b: rtn-v split-K hi|lo wgmma router (33 <= m <= 256), FP32 out, in-kernel zeroing");
  m.def("resident", &router_b::resident, "router-b: 1 if the rtn-v grid is co-resident");
  m.def("launch_skt", &router_b::launch_skt, "router-b: skt router at RT 2, MT 3 / 2 / 1 (kinds 3 / 5 / 21: 17 <= m <= 24 / 9..16 / 2..8)");
  m.def("resident_skt", &router_b::resident_skt, "router-b: 1 if the skt grid is co-resident");
  m.def("launch_rts", &router_b::launch_rts, "router-b: rts swap-AB split-K hi|lo wgmma router (small m)");
  m.def("resident_rts", &router_b::resident_rts, "router-b: 1 if the rts grid is co-resident");
}
"""
_router_b_EXT = None


def _router_b_build():
    from torch.utils.cpp_extension import CUDA_HOME
    t0 = time.perf_counter()
    inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
    ext = load_inline(name="proj_router_b", cpp_sources=[_ROUTER_B_CPP], cuda_sources=[_ROUTER_B_CU],
                      extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                      extra_include_paths=[inc], extra_ldflags=["-lcuda"], no_implicit_headers=True, verbose=False)
    return ext, time.perf_counter() - t0


def _router_b_pack(hi, lo):
    """hi, lo [256, 8192] bf16 -> [4 n-tiles][128 k-blocks][2 planes][64 rows][64]: every 128-byte row 16-byte-chunk
    swizzled (chunk c of row r stored at c ^ (r % 8)), the smem image of a 128B-swizzle box; one contiguous 16 KB unit
    per (n-tile, k-block) (the router-a block's layout). A permutation of the values (checked by unpacking)."""
    def one(w):
        n, k = w.shape
        nt, kb = n // 64, k // 64
        v = w.view(nt, 64, kb, 8, 8).permute(0, 2, 1, 3, 4)
        r = torch.arange(64, device=w.device).view(64, 1)
        p = torch.arange(8, device=w.device).view(1, 8)
        idx = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(nt, kb, 64, 8, 8)
        return torch.gather(v, 3, idx)
    wpk = torch.stack([one(hi), one(lo)], dim=2).contiguous()
    r = torch.arange(64, device=hi.device).view(64, 1)
    p = torch.arange(8, device=hi.device).view(1, 8)
    inv = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(4, 128, 64, 8, 8)
    for i, w in enumerate((hi, lo)):
        u = torch.empty_like(wpk[:, :, i].reshape(4, 128, 64, 8, 8))
        u.scatter_(3, inv, wpk[:, :, i].reshape(4, 128, 64, 8, 8))
        if not torch.equal(u.permute(0, 2, 1, 3, 4).reshape(256, 8192), w):
            return None
    return wpk


def _router_b_pack_sk(w):
    """W [N, K] bf16 -> [N/16][K/32][j 2][g 8][t 4][r2 2][h 2][e 2] (row = 16 tile + 8 h + g, k = 32 b + 8 t + 4 j +
    2 r2 + e): mma A fragments in lane order (block m32's skt layout); a permutation of the same BF16 values (checked
    by inverting)."""
    N, K = w.shape
    v = w.contiguous().view(N // 16, 2, 8, K // 32, 4, 2, 2, 2)
    pk = v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
    if not torch.equal(pk.permute(0, 6, 3, 1, 4, 2, 5, 7).reshape(N, K), w):
        return None
    return pk.view(-1)


def _router_b_prepare(st):
    """Start the build in a thread (it overlaps the other builds) and pack the router's hi | lo planes. State in
    st["router_b"]; no other key of st is touched."""
    s = {"sel": {}, "notes": []}
    st["router_b"] = s
    t0 = time.perf_counter()

    def _work():
        try:
            s["ext"], s["t_build"] = _router_b_build()
        except Exception as e:  # noqa: BLE001 - any build failure: route nothing
            s["err"] = f"{type(e).__name__}: {e}"

    th = _router_b_threading.Thread(target=_work, name="router_b-build", daemon=True)
    th.start()
    s["thread"] = th
    try:
        w = st["router"]
        if tuple(w.shape) == (256, 8192) and w.dtype == torch.float32:
            w = w.contiguous()
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            if any(k[2] in (1, 4, 6) for k in _ROUTER_B_KIND):
                s["wpk"] = _router_b_pack(hi, lo)
                s["ctr"] = torch.zeros(257 * 256, dtype=torch.int32, device=w.device)   # per-m counter blocks
                s["ctr4"] = torch.zeros(65 * 256, dtype=torch.int32, device=w.device)   # per-m counter blocks (kind 4)
                s["ctr6"] = torch.zeros(65 * 256, dtype=torch.int32, device=w.device)   # per-m counter blocks (kind 6)
            if any(k[2] in (3, 5, 21) for k in _ROUTER_B_KIND):
                s["skh"], s["skl"] = _router_b_pack_sk(hi), _router_b_pack_sk(lo)
                s["sctr"] = torch.zeros(22 * 256, dtype=torch.int32, device=w.device)   # one 256-int block per kind (block = kind)
    except Exception as e:  # noqa: BLE001
        s["notes"].append(f"pack failed: {type(e).__name__}: {e}")
        s.pop("wpk", None)
        s.pop("skh", None)
    s["t_prep"] = time.perf_counter() - t0


def _router_b_call(s, ext, m, ks, x, out, stream):
    if ks[0] == 6:
        return ext.launch_rts(x.data_ptr(), s["wpk"].data_ptr(), out.data_ptr(), m, ks[1], s["ctr6"].data_ptr(), stream)
    if ks[0] == 4:
        return ext.launch_rts(x.data_ptr(), s["wpk"].data_ptr(), out.data_ptr(), m, ks[1], s["ctr4"].data_ptr(), stream)
    if ks[0] == 1:
        return ext.launch(x.data_ptr(), s["wpk"].data_ptr(), out.data_ptr(), m, ks[1], s["ctr"].data_ptr(), stream)
    return ext.launch_skt(ks[0], s["skh"].data_ptr(), s["skl"].data_ptr(), x.data_ptr(), out.data_ptr(), m, x.stride(0),
                          s["sctr"].data_ptr() + 4 * 256 * ks[0], stream)


def _router_b_finish(st):
    """Join the build, check co-residency, then run every routed m three times (warm-up: nothing compiles or
    initialises during capture; the counter protocols across calls) and check the last output against FP64: dense rows
    (rel. L2 <= 2e-5) and one-hot probe rows (= W's column, rel. <= 2e-5); a failing m keeps the default path."""
    s = st.get("router_b")
    if not isinstance(s, dict):
        return
    t0 = time.perf_counter()
    th = s.pop("thread", None)
    if th is not None:
        th.join()
    if "ext" not in s or s.get("err"):
        print(f"[proj router-b] build failed ({s.get('err')}; {s['notes']}): routes nothing", flush=True)
        s["sel"] = {}
        return
    global _router_b_EXT
    _router_b_EXT = s["ext"]
    w = st["router"].contiguous()
    dev = w.device
    m_lo, m_hi = _ROUTER_B_ROUTE.get("router", (1, 0))
    g = torch.Generator(device=dev).manual_seed(3131)
    sel = {}
    for k_lo, k_hi, kind, S in _ROUTER_B_KIND:
        if kind == 1:
            if s.get("wpk") is None:
                s["notes"].append(f"kind 1: pack failed: the default path at m {k_lo}..{k_hi}")
                continue
            grid = 4 + 4 * ((k_hi + 63) // 64) * S
            if not s["ext"].resident(grid):
                s["notes"].append(f"kind 1: the {grid}-CTA grid is not co-resident: the default path at m {k_lo}..{k_hi}")
                continue
        elif kind == 6:
            if s.get("wpk") is None or not s["ext"].resident_rts(S):
                s["notes"].append(f"kind 6: pack failed or the grid is not co-resident: an earlier entry or the default "
                                  f"path at m {k_lo}..{k_hi}")
                continue
        elif kind == 4:
            if s.get("wpk") is None or not s["ext"].resident_rts(S):
                s["notes"].append(f"kind 4: pack failed or the rts grid is not co-resident: the default path at m {k_lo}..{k_hi}")
                continue
        else:
            if s.get("skh") is None or s.get("skl") is None or not s["ext"].resident_skt(kind):
                s["notes"].append(f"kind {kind}: pack failed or the grid is not co-resident: the default path at m {k_lo}..{k_hi}")
                continue
        for m in range(max(k_lo, m_lo), min(k_hi, m_hi) + 1):
            try:
                x = torch.randn((m, 8192), generator=g, device=dev).to(torch.bfloat16)
                npr = max(1, m // 4)
                cols = torch.randint(0, 8192, (npr,), generator=g, device=dev)
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                for _rep in range(3):
                    out = torch.empty((m, 256), dtype=torch.float32, device=dev)
                    rc = _router_b_call(s, s["ext"], m, (kind, S), x, out, torch.cuda.current_stream(dev).cuda_stream)
                    if rc != 0:
                        raise RuntimeError(f"launch rc {rc}")
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                wc = w.t()[cols].double()
                pe = float(((out[:npr].double() - wc).norm(dim=-1) / wc.norm(dim=-1).clamp(min=1e-30)).max())
                ok = err <= 2e-5 and pe <= 2e-5 and bool(torch.isfinite(out).all())
            except Exception as e:  # noqa: BLE001
                ok, err, pe = False, float("nan"), float("nan")
                s["notes"].append(f"m {m}: {type(e).__name__}: {e}")
            if ok:
                sel[m] = (kind, S)
            else:
                s["notes"].append(f"m {m} kind {kind}: check failed (rel err {err:.2e}, probe {pe:.2e}): an earlier entry "
                                  "or the default path")
    torch.cuda.synchronize()
    s["sel"] = sel
    for n in s["notes"][:20]:
        print(f"[proj router-b] {n}", flush=True)
    print(f"[proj router-b] build {s.get('t_build', 0):.1f} s (thread), prepare {s.get('t_prep', 0):.1f} s, finish "
          f"{time.perf_counter() - t0:.1f} s; router routed at {len(sel)} m in {min(sel) if sel else '-'}.."
          f"{max(sel) if sel else '-'}", flush=True)


def _router_b_run(data, state):
    """The router at a routed m on this block's kernels, or None (the default path runs). Branches on shapes / dtype /
    contiguity and the routing set built in prepare only."""
    s = state.get("router_b") if isinstance(state, dict) else None
    if not s or not s["sel"]:
        return None
    x = data["x"]
    m = x.shape[0]
    m_lo, m_hi = _ROUTER_B_ROUTE.get(data["config"]["layer"], (1, 0))
    ks = s["sel"].get(m)
    if (ks is None or not m_lo <= m <= m_hi or x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous()
            or x.shape[1] != 8192 or x.data_ptr() % 16 or data["config"]["n"] != 256):
        return None
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    rc = _router_b_call(s, _router_b_EXT, m, ks, x, out, torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"block router-b router launch failed: {rc}")
    return out


# ============================================================================================================
# block stream128 (pooler / unpooler at 64 < m <= 128, the verify-16 cells): the narrow 12-bit swap-AB RS-wgmma
# weight stream `wnk` of an earlier design (64-row W tiles in the lossless 12-bit code decoded in the consumer
# warpgroups' registers, x by 2-D TMA boxes, FP32 accumulation, out-of-window weights folded exactly by exception
# warps; pooler: K halves as 2-CTA clusters with a token-half DSMEM reduce-scatter, the half sent to the partner as
# BF16 pairs and added in FP32) with four changes: a ring stage
# holds TWO consecutive 64-k blocks and each consumer warpgroup decodes both and issues 8 wgmmas per step (one
# wait_group 0 round trip per 2 k-blocks; 4 x 44 KB stages); the first ring is time-paced (stage 0 at entry, stage s
# 500 s clocks later, so stage 0 is not requested together with every CTA's later stages); the exception warps read each
# stage's record table entries before its full wait (a shorter per-record chain while they hold the stage); and the
# epilogue lets the warpgroup that finishes first hand its partial (corrections included) to the other one while that
# one still runs its last stage (the pooler's push then starts right after the last stage). Weights: the lossless 12-bit
# packer and narrow-grid layout reused (renamed); every routed (layer, m) is checked against FP64 in prepare
# (dense + one-nonzero probe rows on columns that hold exceptions) and a failing cell keeps the default path. One
# kernel per call, no global workspace, nothing kept across calls; branches only on shapes, dtype / contiguity
# metadata and the routing set. Every global name starts with _stream128_ (_STREAM128_); the extension is proj_stream128; C++ in
# namespace stream128; state in st["stream128"].
import threading as _stream128_threading

_stream128_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>

namespace stream128 {
#define XWD __device__ __forceinline__

XWD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
XWD void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
XWD void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
XWD void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
XWD void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
// wak's mbarrier waits: the 2-CTA cluster instance (S > 1) uses a plain try_wait retry loop without a suspendTimeHint
// (a waiting thread re-tests the phase as soon as try_wait returns); the S == 1 instance uses mbar_wait above
template <int S> XWD void ks_wait(uint64_t* bar, uint32_t parity) {
  if constexpr (S > 1) {
    asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra BW_%=;\n}\n"
                 :: "r"(smem_u32(bar)), "r"(parity) : "memory");
  } else {
    mbar_wait(bar, parity);
  }
}
XWD void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
XWD void bulk_g2s_nh(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
XWD void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {   // no L2 cache hint
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
XWD void mbar_arrive_remote(uint32_t raddr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(raddr) : "memory");
}
XWD uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
XWD uint64_t desc_sw128(uint32_t a) {
  return ((uint64_t)((a & 0x3FFFF) >> 4)) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
XWD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
XWD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> XWD void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
XWD void fence_f(float (&a)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
XWD uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
XWD void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
XWD void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
XWD uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
XWD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// 12-bit code -> A fragment (8 BF16): lo0 / lo1 = low bytes of elements 0-3 / 4-7; n byte i = off(e_i) | sign(e_{i+4}) << 3
// | off(e_{4 + (i + 1) % 4}) << 4 | sign(e_i) << 7 with off = hi7 - base (0..7, base <= 120), so h0 = (n & 0x87878787) + base4
// and h1 = (rotl(n, 4) & 0x87878787) + base4 are the high bytes of elements 0-3 / 4-7; element e = (hk, h, e1): row
// g + 8 h, k 2 t + 8 hk + e1 -> a[0..3] = (e0 e1)(e2 e3)(e4 e5)(e6 e7)
XWD void dec8(uint32_t lo0, uint32_t lo1, uint32_t n, uint32_t base4, uint32_t (&a)[4]) {
  const uint32_t h0 = (n & 0x87878787u) + base4;
  const uint32_t h1 = (__funnelshift_l(n, n, 4) & 0x87878787u) + base4;
  a[0] = prmt(lo0, h0, 0x5140u);
  a[1] = prmt(lo0, h0, 0x7362u);
  a[2] = prmt(lo1, h1, 0x5140u);
  a[3] = prmt(lo1, h1, 0x7362u);
}
XWD void mma_rs(float (&d)[64], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {@DLIST@}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : @DOPS@
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
XWD uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
// Split-K partial sums travel between the K pieces as pairs of 16-bit values (cvt.rn; the first value in the low
// half); the piece that adds them converts each back to FP32 exactly and adds it in FP32 (BF16 pairs).
XWD uint32_t bf16p_pk(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
XWD void bf16p_st_async4(uint32_t raddr, uint4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar) : "memory");
}
XWD float bf16p_lo(uint32_t v) { return __uint_as_float(v << 16); }
XWD float bf16p_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

constexpr int UB = 6144;              // 12-bit W unit: 64 rows x 64 k (low bytes 4096 B, nibbles 2048 B)
constexpr int XB = 128 * 128;         // x tile in a stage: [128 token rows][64 k] (the box writes m rows)
constexpr int OROW = 144;             // BF16 output staging row stride (bytes): [token][64 n]
constexpr int TBLMAX = 64;            // k-blocks per CTA covered by the record table ([kb] x 32 B)

// ---- block stream128 kernel `wak` (the narrow wnk stream with these changes): a ring stage holds KS = 2
// consecutive 64-k blocks (2 x 6 KB 12-bit W units by one bulk copy + 2 x 16 KB x boxes) and each consumer warpgroup
// takes alternate whole stages: per step it loads both units, then decodes each into registers and issues its 4
// RS-wgmma m64n128k16 right away (8 per step as one group: twice the MMA per wait_group 0 round trip, the per-step
// chain of a 1-k-block step is hidden behind the other warpgroup's 8 MMAs), then waits for its group and releases the stage (wnk's option 8192). ST 4 stages of 44 KB (the
// same bytes in flight as wnk's 8 x 22 KB). Everything else as wnk: one producer thread, NE exception warps folding
// out-of-window weights into the dense FP32 correction tile, token-half exchange through smem, S = 2: K halves as a
// 2-CTA cluster (relaxed entry arrive after fence.mbarrier_init, wnk's option 16384) with the 8 KB token-half
// st.async reduce-scatter (BF16 pairs). First ring: the producer issues stage 0 at entry and stage s (1 <= s < ST) 500 s clocks
// later (when 4 x 44 KB per CTA on 128 CTAs are issued all at once, stage 0 lands later).
// XR 1: the exception warps load each stage's record table entries (2 units x 8 words) with 16-byte shared loads before the full
// wait and walk them through a register shift chain, so a record's chain has one dependent shared load less; XR 2:
// the two warps also split the records by row half.
// Epilogue: token half H(wg) = wg ^ (S == 2 ? split : 0), so warpgroup 1 (it finishes last: its last stage is
// nst - 1) is the pooler's pusher in both CTAs. WG0 waits for the exception warps (bar 7: corr is final), adds the
// corrections of BOTH halves to its partial, writes WG1's half of it into slot rsx + 1 (after that slot's final
// release) and arrives on bar 4 while WG1 still runs its last stage; WG1 syncs bar 4, adds that half and pushes it to
// the partner (S 2) or first writes WG0's half of its own partial into slot rsx + 2 (bar 6) and then stores its half
// (S 1); S 2: after its push WG1 writes WG0's half into slot rsx + 2 (bar 6). WG0 syncs bar 6, adds it, (S 2: adds the
// partner's half pushed into its slot rsx) and stores its half. Neither warpgroup touches corr after WG1's loop.
template <int ST, int KS>
struct LayA {
  static constexpr int STGN = KS * (UB + XB);                   // [KS W units][KS x boxes], multiple of 1024
  static constexpr int CORR = ST * STGN;                        // exception corrections, dense, in the consumers'
  static constexpr int TBL = CORR + 32768;                      // accumulator fragment order [16 j][128 t] float4
  static constexpr int BAR = TBL + TBLMAX * 32;                 // record table [kb] x (count + 7 records)
  static constexpr int TOTAL = BAR + (2 * ST + 6) * 8;
};

// x boxes: plain 2-D TMA loads WITHOUT an L2 cache hint: no line gets a raised eviction priority, so nothing is
// released in the call; the call's re-reads of x can hit L2.
template <int S, int ST, int KS, int NE, int XR>
__global__ void __launch_bounds__(288 + 32 * NE, 1)
wak(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, const uint8_t* __restrict__ tbl,
    __nv_bfloat16* __restrict__ out, int M, int N, int KB, int TBS, uint32_t base4, const char* __restrict__ xg) {
  using L = LayA<ST, KS>;
  constexpr int STGN = L::STGN, WP = KS * UB;
  constexpr int NBX = 256 + 32 * NE;                       // named barriers 4 / 5: consumers + exception warps
  constexpr bool CLU = S > 1;
  static_assert(ST % 2 == 0 && ST >= 4, "alternating warpgroups need an even ring of >= 4 stages");
  static_assert(NE == 1 || NE == 2, "one or two exception warps");
  static_assert(KS == 2, "two k-blocks per ring stage");
  static_assert(XR >= 0 && XR <= 2 && (XR < 2 || NE == 2), "XR: 0 plain record loop, 1 entries read early, 2 + row split (NE 2)");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* pbar = empty + ST;
  uint64_t* tbar = pbar + 1;
  uint64_t* fbar = pbar + 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = (int)gridDim.x;
  const int split = CLU ? (int)blockIdx.x % 2 : 0;
  const int nt = (int)blockIdx.x / S;
  const int nkb = KB / S;
  const int kb0 = split * nkb;
  const int nst = nkb / KS;
  const int nfirst = nst < ST ? nst : ST;
  const uint32_t STB = (uint32_t)(WP + KS * M * 128);
  // the stage whose last use comes first (stage nst - ST): the partner's half lands there (S = 2)
  const int rsx = ((nst - ST) % ST + ST) % ST;
  auto wsrc = [&](int is) -> const uint8_t* { return wpk + ((size_t)is * G + blockIdx.x) * WP; };
  long long pc0 = 0;   // producer: clock64 when stage 0 was issued (first-ring pacing)
  if (tid == 256) {
    mbar_init(tbar, 1);
    mbar_init(&full[0], 1);
    mbar_init(pbar, 1);
    mbar_init(fbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(tbar, (uint32_t)TBS);
    bulk_g2s_nh(smem + L::TBL, tbl + (size_t)blockIdx.x * TBS, (uint32_t)TBS, tbar);
    if constexpr (CLU) mbar_expect_tx(pbar, 8192u);   // armed before the cluster barrier
    const uint64_t pw = pol_first();
    mbar_expect_tx(&full[0], STB);
    bulk_g2s(smem, wsrc(0), WP, &full[0], pw);
#pragma unroll
    for (int u = 0; u < KS; ++u) tma_2d(smem + WP + u * XB, &tmx, (kb0 + u) * 64, 0, &full[0]);
    pc0 = clock64();
#pragma unroll
    for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 4 + NE);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (CLU) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pw = pol_first();
#pragma unroll 1
      for (int is = 1; is < nfirst; ++is) {
        while (clock64() - pc0 < (long long)500 * is) { }   // issue pacing (spreads the first ring's requests over time), not a measurement: first-ring stage `is` is requested 500 * is clocks after stage 0
        mbar_expect_tx(&full[is], STB);
        bulk_g2s(smem + is * STGN, wsrc(is), WP, &full[is], pw);
#pragma unroll
        for (int u = 0; u < KS; ++u) tma_2d(smem + is * STGN + WP + u * XB, &tmx, (kb0 + is * KS + u) * 64, 0, &full[is]);
      }
#pragma unroll 1
      for (int is = nfirst; is < nst; ++is) {
        const int s = is % ST;
        ks_wait<S>(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
        mbar_expect_tx(&full[s], STB);
        bulk_g2s(smem + s * STGN, wsrc(is), WP, &full[s], pw);
#pragma unroll
        for (int u = 0; u < KS; ++u) tma_2d(smem + s * STGN + WP + u * XB, &tmx, (kb0 + is * KS + u) * 64, 0, &full[s]);
      }
    }
    if constexpr (CLU) {   // stage rsx released for the last time -> the partner may push its half there
      __syncwarp();
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (lane == 0) {
        const int is = nst - ST;
        if (is >= 0) ks_wait<S>(&empty[is % ST], (uint32_t)((is / ST) & 1));
        mbar_arrive_remote(mapa(smem_u32(fbar), (uint32_t)(1 - split)));
      }
    }
    return;
  }
  if (warp >= 9) {   // exception warp(s): corr(row, tok) += w x - dec x (tokens lane + 32 q) from each stage's x boxes, in
                     // the consumers' fragment order (row r, tok: j = tok / 8, t = 32 (r / 16) + 4 (r % 8) + tok % 8 / 2,
                     // component 2 (r % 16 / 8) + tok % 2)
    float* corr = reinterpret_cast<float*>(smem + L::CORR);
    const float decf = __uint_as_float((base4 & 0xFFu) << 24);
    const uint32_t* tbw = reinterpret_cast<const uint32_t*>(smem + L::TBL);
    const uint32_t sw = (uint32_t)lane & 7u;
    // this block's tokens lane + 32 q: j = (lane >> 3) + 4 q, tq = (lane >> 1) & 3, e = lane & 1
    const uint32_t lofs = ((uint32_t)(lane >> 3) * 128u + ((lane >> 1) & 3)) * 4u + (lane & 1);
    const int q0 = (warp - 9) * (4 / NE);                    // this warp's token groups q0 .. q0 + 4 / NE - 1
    ks_wait<S>(tbar, 0);
    bar_sync(5, NBX);   // the consumers have zeroed corr
#pragma unroll 1
    for (int is = 0; is < nst; ++is) {
      const int s = is % ST;
      uint32_t ne[KS];
      uint4 SRA[KS], SRB[KS];   // XR > 0: the units' table entries (count, 7 records), loaded before the wait
      if constexpr (XR > 0) {
#pragma unroll
        for (int u = 0; u < KS; ++u) {
          SRA[u] = *reinterpret_cast<const uint4*>(tbw + (is * KS + u) * 8);
          SRB[u] = *reinterpret_cast<const uint4*>(tbw + (is * KS + u) * 8 + 4);
          ne[u] = SRA[u].x;
        }
      } else {
#pragma unroll
        for (int u = 0; u < KS; ++u) ne[u] = tbw[(is * KS + u) * 8];
      }
      ks_wait<S>(&full[s], (uint32_t)((is / ST) & 1));
#pragma unroll
      for (int u = 0; u < KS; ++u) {
        if (ne[u] == 0u) continue;
        const unsigned short* xs = reinterpret_cast<const unsigned short*>(smem + s * STGN + WP + u * XB) + lane * 64;
        if constexpr (XR > 0) {
          uint32_t w0 = SRA[u].y, w1 = SRA[u].z, w2 = SRA[u].w, w3 = SRB[u].x, w4 = SRB[u].y, w5 = SRB[u].z,
                   w6 = SRB[u].w;
          constexpr int NQ = XR == 2 ? 4 : 4 / NE;               // token groups per record in this warp
          const int qb = XR == 2 ? 0 : q0;
#pragma unroll 1
          for (uint32_t i = 0; i < ne[u]; ++i) {
            const uint32_t r = w0;
            w0 = w1; w1 = w2; w2 = w3; w3 = w4; w4 = w5; w5 = w6;
            const uint32_t row = r >> 22;
            if constexpr (XR == 2) { if ((row >> 5) != (uint32_t)(warp - 9)) continue; }   // the other warp's rows
            const uint32_t kk = (r >> 16) & 63u;
            const uint32_t xo = (((kk >> 3) ^ sw) << 3) | (kk & 7u);
            const float wv = __uint_as_float(r << 16);
            float* cr = corr + lofs + ((row >> 4) * 32u + (row & 7u) * 4u) * 4u + ((row >> 3) & 1u) * 2u;
            float xv[NQ], cv[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
              xv[q] = __uint_as_float(((uint32_t)xs[(qb + q) * 2048 + xo]) << 16);
              cv[q] = cr[(qb + q) * 2048];
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) cr[(qb + q) * 2048] = cv[q] + fmaf(-decf, xv[q], wv * xv[q]);
          }
          continue;
        }
#pragma unroll 1
        for (uint32_t i = 0; i < ne[u]; ++i) {
          const uint32_t r = tbw[(is * KS + u) * 8 + 1 + i];
          const uint32_t row = r >> 22, kk = (r >> 16) & 63u;
          const uint32_t xo = (((kk >> 3) ^ sw) << 3) | (kk & 7u);
          const float wv = __uint_as_float(r << 16);
          float* cr = corr + lofs + ((row >> 4) * 32u + (row & 7u) * 4u) * 4u + ((row >> 3) & 1u) * 2u;
          float xv[4 / NE], cv[4 / NE];
#pragma unroll
          for (int q = 0; q < 4 / NE; ++q) {
            xv[q] = __uint_as_float(((uint32_t)xs[(q0 + q) * 2048 + xo]) << 16);
            cv[q] = cr[(q0 + q) * 2048];
          }
#pragma unroll
          for (int q = 0; q < 4 / NE; ++q) cr[(q0 + q) * 2048] = cv[q] + fmaf(-decf, xv[q], wv * xv[q]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    __syncwarp();
    bar_arrive(7, 128 + 32 * NE);   // corr is final (WG0 adds it)
    return;
  }
  // consumers: warpgroup wg takes stages wg, wg + 2, ... (all 64 rows of the tile, KS k-blocks per step)
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), t = tid & 127, w4 = t >> 5;
  {   // zero the dense corrections, then let the exception warp start
    float4* cz = reinterpret_cast<float4*>(smem + L::CORR);
#pragma unroll
    for (int i = 0; i < 8; ++i) cz[i * 256 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
    bar_arrive(5, NBX);
  }
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  uint32_t A0[KS * 4][4], A1[KS * 4][4];
#pragma unroll
  for (int i = 0; i < KS * 4; ++i)
#pragma unroll
    for (int q = 0; q < 4; ++q) { A0[i][q] = 0u; A1[i][q] = 0u; }
  auto step = [&](int is, uint32_t (&a)[KS * 4][4]) {
    const int s = is % ST;
    ks_wait<S>(&full[s], (uint32_t)((is / ST) & 1));
    const uint32_t sa = sbase + s * STGN;
    uint4 L0[KS], L1[KS], NN[KS];
#pragma unroll
    for (int u = 0; u < KS; ++u) {   // the stage's shared loads first
      const uint32_t wa = sa + u * UB;
      L0[u] = lds128(wa + ((w4 * 2 + 0) * 32 + lane) * 16);
      L1[u] = lds128(wa + ((w4 * 2 + 1) * 32 + lane) * 16);
      NN[u] = lds128(wa + 4096 + (w4 * 32 + lane) * 16);
    }
    fence_f(acc);
#pragma unroll
    for (int u = 0; u < KS; ++u) {   // per k-block: decode, fence, its 4 wgmmas
      dec8(L0[u].x, L0[u].y, NN[u].x, base4, a[4 * u + 0]);
      dec8(L0[u].z, L0[u].w, NN[u].y, base4, a[4 * u + 1]);
      dec8(L1[u].x, L1[u].y, NN[u].z, base4, a[4 * u + 2]);
      dec8(L1[u].z, L1[u].w, NN[u].w, base4, a[4 * u + 3]);
#pragma unroll
      for (int i = 4 * u; i < 4 * u + 4; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(a[i][q]) :: "memory");
      wg_fence();
      const uint64_t dx = desc_sw128(sa + WP + u * XB);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) mma_rs(acc, a[4 * u + kk], dx + 2 * kk);
    }
    wg_commit();
    wg_wait<0>();   // this warpgroup's group done: release its stage at once
    fence_f(acc);
    if (lane == 0) mbar_arrive(&empty[s]);
  };
  int is = wg;
#pragma unroll 1
  for (; is + 2 < nst; is += 4) {
    step(is, A0);
    step(is + 2, A1);
  }
  if (is < nst) step(is, A0);
  float4* XCA = reinterpret_cast<float4*>(smem + ((rsx + 1) % ST) * STGN);   // WG0's partial of WG1's half
  float4* XCB = reinterpret_cast<float4*>(smem + ((rsx + 2) % ST) * STGN);   // WG1's partial of WG0's half
  const float4* C = reinterpret_cast<const float4*>(smem + L::CORR);
  auto bf16p_addh = [&](auto Hc, const uint4* src) {   // acc half H += the partner's [4][128] uint4 tile of 16-bit pairs
    constexpr int H = decltype(Hc)::value;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const uint4 p = src[jj * 128 + t];
      acc[32 * H + 8 * jj] += bf16p_lo(p.x); acc[32 * H + 8 * jj + 1] += bf16p_hi(p.x);
      acc[32 * H + 8 * jj + 2] += bf16p_lo(p.y); acc[32 * H + 8 * jj + 3] += bf16p_hi(p.y);
      acc[32 * H + 8 * jj + 4] += bf16p_lo(p.z); acc[32 * H + 8 * jj + 5] += bf16p_hi(p.z);
      acc[32 * H + 8 * jj + 6] += bf16p_lo(p.w); acc[32 * H + 8 * jj + 7] += bf16p_hi(p.w);
    }
  };
  auto addp = [&](auto Hc, const float4* src) {   // acc half H += a [8][128] float4 tile in fragment order
    constexpr int H = decltype(Hc)::value;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const float4 p = src[jj * 128 + t];
      acc[32 * H + 4 * jj] += p.x; acc[32 * H + 4 * jj + 1] += p.y;
      acc[32 * H + 4 * jj + 2] += p.z; acc[32 * H + 4 * jj + 3] += p.w;
    }
  };
  auto putp = [&](auto Hc, float4* dst) {
    constexpr int H = decltype(Hc)::value;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
      dst[jj * 128 + t] = make_float4(acc[32 * H + 4 * jj], acc[32 * H + 4 * jj + 1], acc[32 * H + 4 * jj + 2],
                                      acc[32 * H + 4 * jj + 3]);
  };
  auto store_half = [&](auto Hc, uint8_t* OT, int barid) {   // BF16 tile [64 tokens][64 n] via stmatrix.trans, 16-B stores
    constexpr int H = decltype(Hc)::value;
    {
      const int mi = lane >> 3, rr = lane & 7;
      const int jj = mi >> 1, hh = mi & 1;
#pragma unroll
      for (int jp = 0; jp < 4; ++jp) {
        const uint32_t addr = smem_u32(OT + (16 * jp + 8 * jj + rr) * OROW + (16 * w4 + 8 * hh) * 2);
        const uint32_t r0 = pack_bf2(acc[32 * H + 8 * jp + 0], acc[32 * H + 8 * jp + 1]);
        const uint32_t r1 = pack_bf2(acc[32 * H + 8 * jp + 2], acc[32 * H + 8 * jp + 3]);
        const uint32_t r2 = pack_bf2(acc[32 * H + 8 * jp + 4], acc[32 * H + 8 * jp + 5]);
        const uint32_t r3 = pack_bf2(acc[32 * H + 8 * jp + 6], acc[32 * H + 8 * jp + 7]);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
      }
    }
    bar_sync(barid, 128);
    const size_t n0 = (size_t)nt * 64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int c = it * 128 + t;
      const int tl = c >> 3, cc = c & 7;
      const int tok = 64 * H + tl;
      if (tok < M) {
        const uint4 val = *reinterpret_cast<const uint4*>(OT + tl * OROW + cc * 16);
        *reinterpret_cast<uint4*>(out + (size_t)tok * N + n0 + cc * 8) = val;
      }
    }
  };
  auto epi = [&](auto H0c) {
    constexpr int H0 = decltype(H0c)::value, H1 = 1 - H0;   // token halves of WG0 / WG1
    if (wg == 0) {
      {   // slot rsx + 1 (stage nst - 3) released for the last time (its last phase: no aliasing)
        const int isx = nst - 3;
        ks_wait<S>(&empty[isx % ST], (uint32_t)((isx / ST) & 1));
      }
      bar_sync(7, 128 + 32 * NE);   // the exception warps are done: corr is final
#pragma unroll
      for (int jj = 0; jj < 16; ++jj) {   // this CTA's exception corrections, both halves (dense, fragment order)
        const float4 c = C[jj * 128 + t];
        acc[4 * jj] += c.x; acc[4 * jj + 1] += c.y; acc[4 * jj + 2] += c.z; acc[4 * jj + 3] += c.w;
      }
      putp(std::integral_constant<int, H1>{}, XCA);
      bar_arrive(4, 256);
      bar_sync(6, 256);   // WG1's partial of this half is in slot rsx + 2
      addp(std::integral_constant<int, H0>{}, XCB);
      if constexpr (CLU) {   // receiver (H0 == split): the partner's half lands in this CTA's slot rsx
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        ks_wait<S>(pbar, 0);
        bf16p_addh(std::integral_constant<int, H0>{}, reinterpret_cast<const uint4*>(smem + rsx * STGN));
      }
      store_half(std::integral_constant<int, H0>{}, smem + ((rsx + 3) % ST) * STGN, 2);
    } else {
      bar_sync(4, 256);   // WG0's partial of this half (corrections included) is in slot rsx + 1
      if constexpr (CLU) {   // pusher (H1 != split): push the sum into the partner's stage rsx, then WG0's half
        addp(std::integral_constant<int, H1>{}, XCA);
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        ks_wait<S>(fbar, 0);
        const uint32_t ra = mapa(sbase + rsx * STGN + (uint32_t)t * 16u, (uint32_t)H1);
        const uint32_t rb = mapa(smem_u32(pbar), (uint32_t)H1);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)   // the summed half as 16-bit pairs: 4 x 16 B per thread
          bf16p_st_async4(ra + jj * 2048u,
                           make_uint4(bf16p_pk(acc[32 * H1 + 8 * jj], acc[32 * H1 + 8 * jj + 1]),
                                      bf16p_pk(acc[32 * H1 + 8 * jj + 2], acc[32 * H1 + 8 * jj + 3]),
                                      bf16p_pk(acc[32 * H1 + 8 * jj + 4], acc[32 * H1 + 8 * jj + 5]),
                                      bf16p_pk(acc[32 * H1 + 8 * jj + 6], acc[32 * H1 + 8 * jj + 7])), rb);
        putp(std::integral_constant<int, H0>{}, XCB);
        bar_arrive(6, 256);
      } else {   // S 1: WG0's half first, then this warpgroup's half (output staged in slot rsx)
        putp(std::integral_constant<int, H0>{}, XCB);
        bar_arrive(6, 256);
        addp(std::integral_constant<int, H1>{}, XCA);
        store_half(std::integral_constant<int, H1>{}, smem + (rsx % ST) * STGN, 3);
      }
    }
  };
  if (CLU && split) epi(std::integral_constant<int, 1>{});
  else epi(std::integral_constant<int, 0>{});
}

template <int S, int ST, int KS, int NE, int XR>
static int launch_a(const CUtensorMap& map, const void* wpk, const void* tbl, void* out, int M, int N, int K, int TBS,
                    uint32_t base4, cudaStream_t st, const char* xg) {
  const int smem = LayA<ST, KS>::TOTAL + 1024;
  const int NT = N / 64, KB = K / 64;
  if (N % 64 || KB % (S * KS) || KB / S > TBLMAX || NT * S > 132 || TBS != (KB / S) * 32) return -5;
  if (KB / S / KS < ST) return -6;   // the epilogue reuses the last ST stages' slots
  auto k = wak<S, ST, KS, NE, XR>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  const uint8_t* W = reinterpret_cast<const uint8_t*>(wpk);
  const uint8_t* T = reinterpret_cast<const uint8_t*>(tbl);
  __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(NT * S));
    cfg.blockDim = dim3(288 + 32 * NE);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, map, W, T, O, M, N, KB, TBS, base4, xg);
    return e == cudaSuccess ? 0 : (int)e;
  } else {
    k<<<NT, 288 + 32 * NE, smem, st>>>(map, W, T, O, M, N, KB, TBS, base4, xg);
    return (int)cudaGetLastError();
  }
}

template <int S, int ST, int KS, int NE, int XR>
static int resident_a() {
  const int smem = LayA<ST, KS>::TOTAL + 1024;
  auto k = wak<S, ST, KS, NE, XR>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(132u);
    cfg.blockDim = dim3(288 + 32 * NE);
    cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int nc = 0;
    if (cudaOccupancyMaxActiveClusters(&nc, k, &cfg) != cudaSuccess) return -4;
    return 1000 + nc;
  } else {
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 288 + 32 * NE, smem) != cudaSuccess) return -4;
    return nb;
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

#define STREAM128_IDS(X) @IDS@

int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int TBS, int64_t base4,
           int64_t stream) {
  if (get_encode()) return -1;
  if (N % 64 || K % 64 || M < 1 || M > 128) return -4;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)M};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const void* W = reinterpret_cast<const void*>(wpk);
  const void* T = reinterpret_cast<const void*>(tbl);
  void* O = reinterpret_cast<void*>(out);
  switch (id) {
#define STREAM128_CASE(ID, S, ST, KS, NE, XR) case ID: return launch_a<S, ST, KS, NE, XR>(map, W, T, O, M, N, K, TBS, (uint32_t)base4, st, reinterpret_cast<const char*>(x));
    STREAM128_IDS(STREAM128_CASE)
#undef STREAM128_CASE
    default: return -2;
  }
}

int resident(int id) {
  switch (id) {
#define STREAM128_RES(ID, S, ST, KS, NE, XR) case ID: return resident_a<S, ST, KS, NE, XR>();
    STREAM128_IDS(STREAM128_RES)
#undef STREAM128_RES
    default: return -2;
  }
}
}  // namespace stream128
'''

_stream128_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace stream128 {
int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int TBS, int64_t base4,
           int64_t stream);
int resident(int id);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &stream128::launch, "stream128: swap-AB wgmma m64n128k16 12-bit weight stream, 128 tokens");
  m.def("resident", &stream128::resident, "stream128: CTAs per SM (S = 1) or 1000 + co-resident clusters (S = 2)");
}
'''


def _stream128_source():
    dl = ", ".join(f"%{i}" for i in range(64))
    dops = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    return _stream128_CU.replace("@DLIST@", dl).replace("@DOPS@", dops)


# instance id -> (S K parts per 64-row tile (1: whole K; 2: K halves as a 2-CTA cluster), ring stages (even, >= 4),
# k-blocks per stage, exception warps, XR exception record loop (0: wnk's, 1: table entries read before the full wait,
# 2: as 1 with the records split between the two exception warps by row half))
_STREAM128_INST = {1: (1, 4, 2, 2, 1), 2: (2, 4, 2, 2, 1)}
# layer -> instance id at 64 < m <= 128
_STREAM128_PLAN = {"unpooler": 1, "pooler": 2}
# layer -> (m_lo, m_hi): the cells _stream128_run claims (narrow it with a one-line edit)
_STREAM128_ROUTE = {"unpooler": (65, 128), "pooler": (65, 128)}
_STREAM128_NK = {"pooler": (4096, 8192), "unpooler": (8192, 4096)}
_STREAM128_MAX_EXC = 1 << 16       # a matrix with more 12-bit exceptions than this keeps the default path
_stream128_EXT = None
_stream128_BUILD = {}


def _stream128_build(name="proj_stream128"):
    global _stream128_EXT
    if _stream128_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"]
        ids = " ".join(f"X({i}, {v[0]}, {v[1]}, {v[2]}, {v[3]}, {v[4]})" for i, v in sorted(_STREAM128_INST.items())
                       if i in _STREAM128_PLAN.values())
        _stream128_EXT = load_inline(name=name, cpp_sources=[_stream128_CPP],
                                cuda_sources=[_stream128_source().replace("@IDS@", ids)],
                                extra_cuda_cflags=flags, extra_include_paths=[inc], no_implicit_headers=True)
        _stream128_BUILD["s"] = time.perf_counter() - t0
    return _stream128_EXT


# The 12-bit packer and narrow-grid layout: the lossless 12-bit code with exact
# out-of-window records, checked exactly from the packed bytes (None on any failure or more than 7 records in a unit)
def _stream128_z12_planes(nib, lo, nt, kb):
    """(nib, lo) [N, K] (int32, nib = sign << 3 | off < 16, lo < 256) -> 6 KB units [NT][KB][L 4096 | N 2048] bytes in
    the RS-wgmma A-fragment order: L [w 4][half 2][g 8][t 4][kk2 2][hk 2][h 2][e 2], N [w 4][g 8][t 4][kk 4][i 4]
    (i = 2 h + e; byte = off(hk 0, i) | sign(hk 1, i) << 3 | off(hk 1, i + 1 mod 4) << 4 | sign(hk 0, i) << 7);
    row = 64 nt + 16 w + 8 h + g, k = 64 kb + 16 (2 half + kk2) + 8 hk + 2 t + e."""
    L = lo.view(nt, 4, 2, 8, kb, 2, 2, 2, 4, 2).permute(0, 4, 1, 5, 3, 8, 6, 7, 2, 9).reshape(nt, kb, 4096)
    q = nib.view(nt, 4, 2, 8, kb, 2, 2, 2, 4, 2).permute(0, 4, 1, 3, 8, 5, 6, 2, 9, 7)
    q0 = q[..., 0].reshape(nt, kb, 4, 8, 4, 4, 4)
    q1 = q[..., 1].reshape(nt, kb, 4, 8, 4, 4, 4)
    q1n = torch.roll(q1, -1, dims=-1)
    Nn = ((q0 & 7) | ((q1 >> 3) << 3) | ((q1n & 7) << 4) | ((q0 >> 3) << 7)).reshape(nt, kb, 2048)
    return torch.cat([L, Nn], dim=2).to(torch.uint8).contiguous()


def _stream128_pack_z12(w):
    """w [N, K] bf16 -> lossless 12-bit code in 6144-byte units per (64-row tile, 64-k block): sign, hi7 - base
    (3 bits, a window of 16 exponents) and the low byte of each in-window element in the RS-wgmma A-fragment order,
    plus a 32-byte record entry per unit [count, 7 records]: every out-of-window element gets code 0 (decodes to
    dec = 2^(2 base - 127)) and an exact record (row << 22 | k << 16 | w bits); the kernel adds w x - dec x. Checked
    exactly from the packed bytes: the decoded code with the records' w bits written over it reproduces every element
    of w, every record sits on an out-of-window element and the code decodes to dec there. None on any failure or more
    than 7 records in a unit (the default path then). (The m32b block's packer.)"""
    N, K = w.shape
    nt, kb = N // 64, K // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (bits >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128).cpu()
    cov = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(torch.argmax(cov).item())
    off = hi7 - base
    exc = (off < 0) | (off > 7)
    sgn = (bits >> 15) & 1
    nib = torch.where(exc, torch.zeros_like(off), (sgn << 3) | off)
    lo = torch.where(exc, torch.zeros_like(bits), bits & 0xFF)
    code = _stream128_z12_planes(nib, lo, nt, kb)
    del nib, lo, off, hi7, sgn
    idx = torch.nonzero(exc, as_tuple=False)
    rows, ks = idx[:, 0], idx[:, 1]
    n_exc = int(rows.numel())
    unit = (rows // 64) * kb + ks // 64
    cntu = torch.bincount(unit, minlength=nt * kb)
    if n_exc > _STREAM128_MAX_EXC or (n_exc and int(cntu.max().item()) > 7):
        print(f"[proj stream128] 12-bit code not used ({n_exc} out-of-window weights)", flush=True)
        return None
    order = torch.argsort(unit * 4096 + (rows % 64) * 64 + ks % 64)
    rows, ks, unit = rows[order], ks[order], unit[order]
    first = torch.zeros(nt * kb, dtype=torch.long, device=w.device)
    first[1:] = torch.cumsum(cntu, 0)[:-1]
    slot = torch.arange(n_exc, device=w.device) - first[unit]
    tail = torch.zeros((nt * kb, 8), dtype=torch.int32, device=w.device)
    tail[:, 0] = cntu.to(torch.int32)
    tail[unit, 1 + slot] = (((rows % 64) << 22) | ((ks % 64) << 16) | bits[rows, ks]).to(torch.int32)
    units = code.view(nt * kb, 6144).contiguous()
    tbl = tail.view(torch.uint8).view(nt * kb, 32).contiguous()
    # independent check from the packed bytes (the kernel's word arithmetic)
    U = units.view(nt, kb, 6144).to(torch.int32)
    Lb = U[..., :4096].reshape(nt, kb, 4, 2, 8, 4, 2, 2, 2, 2).permute(0, 2, 8, 4, 1, 3, 6, 7, 5, 9).reshape(N, K)
    Wd = U[..., 4096:].reshape(nt, kb, 4, 8, 4, 2, 2, 4).to(torch.int64)
    Wd = Wd[..., 0] | (Wd[..., 1] << 8) | (Wd[..., 2] << 16) | (Wd[..., 3] << 24)
    b4 = base | (base << 8) | (base << 16) | (base << 24)
    h0 = ((Wd & 0x87878787) + b4) & 0xFFFFFFFF
    h1 = ((((Wd << 4) | (Wd >> 28)) & 0x87878787) + b4) & 0xFFFFFFFF
    sh = torch.arange(4, device=w.device, dtype=torch.int64) * 8
    Hb = torch.stack([(h0.unsqueeze(-1) >> sh) & 0xFF, (h1.unsqueeze(-1) >> sh) & 0xFF], dim=-1)
    Hb = Hb.reshape(nt, kb, 4, 8, 4, 2, 2, 2, 2, 2).permute(0, 2, 7, 3, 1, 5, 6, 9, 4, 8).reshape(N, K).to(torch.int32)
    dbits = (Hb << 8) | Lb
    del U, Lb, Wd, h0, h1, Hb
    dec_c = base << 8
    T = tbl.view(torch.int32).view(nt * kb, 8)
    tc = T[:, 0].long()
    sl = torch.arange(7, device=w.device).view(1, 7)
    valid = sl < tc.view(-1, 1)
    uu = torch.arange(nt * kb, device=w.device).view(-1, 1).expand(-1, 7)[valid]
    rec = T[:, 1:][valid].long()
    rr = (uu // kb) * 64 + (rec >> 22)
    rk = (uu % kb) * 64 + ((rec >> 16) & 63)
    ok = int(tc.sum().item()) == n_exc and bool(exc[rr, rk].all().item()) if n_exc else int(tc.sum().item()) == 0
    if ok and n_exc:
        ok = bool((dbits[rr, rk] == dec_c).all().item())
        dbits[rr, rk] = (rec & 0xFFFF).to(torch.int32)
    ok = ok and torch.equal(dbits, bits)
    if not ok:
        print("[proj stream128] 12-bit pack check failed: the default path", flush=True)
        return None
    ecols = torch.unique(ks)[:256] if n_exc else None
    return {"u": units.view(-1), "tbl": tbl.view(-1), "base": base, "n_exc": n_exc, "ecols": ecols}


def _stream128_layout_n(pk, N, K, S, KS):
    """Narrow-grid layout (CTA c = 64-row tile c // S, K half c % S): W stage-major [stage][CTA][KS units] (a checked
    permutation of whole 6 KB units) and per CTA its units' record entries [k-block] x (count + 7 records (row << 22 |
    k << 16 | w bits)), 32 B each."""
    NT, KB = N // 64, K // 64
    G, nkb = NT * S, KB // S
    nst = nkb // KS
    dev = pk["u"].device
    c = torch.arange(G, device=dev).view(1, G, 1)
    ist = torch.arange(nst, device=dev).view(nst, 1, 1)
    u = torch.arange(KS, device=dev).view(1, 1, KS)
    order = ((c // S) * KB + (c % S) * nkb + ist * KS + u).reshape(-1)
    if order.numel() != NT * KB or not torch.equal(torch.sort(order).values, torch.arange(NT * KB, device=dev)):
        return None
    wl = pk["u"].view(NT * KB, 6144)[order].contiguous().view(-1)
    cta = torch.arange(G, device=dev).view(G, 1)
    j = torch.arange(nkb, device=dev).view(1, nkb)
    tb = pk["tbl"].view(NT * KB, 32)[((cta // S) * KB + (cta % S) * nkb + j).reshape(-1)].contiguous().view(-1)
    cnt = pk["tbl"].view(torch.int32).view(NT, KB, 8)[..., 0]
    mrec = int(cnt.view(NT, S, nkb).sum(-1).max().item())
    return {"w": wl, "tbl": tb, "TBS": nkb * 32, "base": pk["base"], "maxrec": mrec}


def _stream128_launch(ext, kid, lay, x, out, n, k):
    base = lay["base"]
    return ext.launch(kid, x.data_ptr(), lay["w"].data_ptr(), lay["tbl"].data_ptr(), out.data_ptr(), x.shape[0], n, k,
                      lay["TBS"], base | (base << 8) | (base << 16) | (base << 24),
                      torch.cuda.current_stream(x.device).cuda_stream)


def _stream128_prepare(st):
    """Start the build in a thread (it overlaps the other blocks' builds) and pack the routed layers (12-bit code, exact check,
    narrow-grid layout with KS k-blocks per stage)."""
    b = {"plan": {}, "lay": {}, "t0": time.perf_counter()}
    st["stream128"] = b
    err = []

    def _bld():
        try:
            _stream128_build()
        except Exception as e:   # noqa: BLE001
            err.append(e)
    th = _stream128_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"], b["err"] = th, err
    for layer, kid in _STREAM128_PLAN.items():
        try:
            if layer not in _STREAM128_ROUTE:
                continue
            pk = _stream128_pack_z12(st[layer])
            if pk is None:
                continue
            n, k = _STREAM128_NK[layer]
            v = _STREAM128_INST[kid]
            lay = _stream128_layout_n(pk, n, k, v[0], v[2])
            if lay is not None:
                lay["kid"], lay["ecols"], lay["n_exc"] = kid, pk["ecols"], pk["n_exc"]
                b["lay"][layer] = lay
            del pk
        except Exception as e:   # noqa: BLE001
            print(f"[proj stream128] {layer}: packing failed ({type(e).__name__}): the default path", flush=True)
    b["t_prep"] = time.perf_counter() - b["t0"]


def _stream128_finish(st):
    """Join the build, check co-residency, warm up and check every routed (layer, m) once against FP64 (random rows and
    one-nonzero probe rows on columns that hold out-of-window weights); route only the cells that pass. On any failure:
    one line, and the default path for that layer (or everywhere)."""
    b = st.get("stream128")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["plan"] = {}
    if b["err"] or _stream128_EXT is None:
        print(f"[proj stream128] build failed ({b['err'][:1]}): the default path everywhere", flush=True)
        return
    ext = _stream128_EXT
    b["ext"] = ext
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(4128)
    plan = {}
    for layer, lay in b["lay"].items():
        try:
            kid = lay["kid"]
            lo, hi = _STREAM128_ROUTE.get(layer, (1, 0))
            lo, hi = max(lo, 65), min(hi, 128)
            if lo > hi:
                continue
            if lay["n_exc"] > _STREAM128_MAX_EXC:
                print(f"[proj stream128] {layer}: {lay['n_exc']} 12-bit exceptions > cap {_STREAM128_MAX_EXC}: the default path",
                      flush=True)
                continue
            S = _STREAM128_INST[kid][0]
            n, k = _STREAM128_NK[layer]
            ctas = (n // 64) * S
            res = ext.resident(kid)
            nsm = torch.cuda.get_device_properties(dev).multi_processor_count
            if (S > 1 and res - 1000 < ctas // 2) or (S == 1 and res < 1) or ctas > nsm:
                print(f"[proj stream128] {layer}: grid cannot be co-resident ({res}): the default path", flush=True)
                continue
            w = st[layer]
            ks = lay["ecols"]
            cols = (ks[torch.randint(0, ks.numel(), (64,), generator=g, device=dev)] if ks is not None
                    else torch.randint(0, k, (64,), generator=g, device=dev))
            good = set()
            for m in range(lo, hi + 1):
                x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
                npr = m // 2
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols[:npr]] = 1.0
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = _stream128_launch(ext, kid, lay, x, out, n, k)
                if rc != 0:
                    print(f"[proj stream128] {layer} m {m}: launch failed ({rc}): the default path", flush=True)
                    continue
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                # probe rows: bit-exact where |w| >= 2^-17 (16-bit partial sums hold such values exactly), within
                # 2^-24 below
                wc = w.t()[cols[:npr]].double()
                pd = (out[:npr].double() - wc).abs()
                big = wc.abs() >= 2.0 ** -17
                pe = float(pd[big].max()) if bool(big.any()) else 0.0
                ps = float(pd[~big].max()) if bool((~big).any()) else 0.0
                if err <= 4e-3 and pe <= 2.0 ** -30 and ps < 2.0 ** -24 and bool(torch.isfinite(out).all()):
                    good.add(m)
                else:
                    print(f"[proj stream128] {layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e} / {ps:.2e}): the default "
                          "path", flush=True)
            if good:
                plan[layer] = (kid, lay, frozenset(good))
        except Exception as e:   # noqa: BLE001
            print(f"[proj stream128] {layer}: check failed ({type(e).__name__}: {e}): the default path", flush=True)
    torch.cuda.synchronize()
    b["plan"] = plan
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj stream128] routed {[(l, min(p[2]), max(p[2]), len(p[2])) for l, p in sorted(plan.items())]}; build "
          f"{_stream128_BUILD.get('s', 0.0):.1f} s, prepare {b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s; records "
          f"{ {l: (p[1]['n_exc'], p[1]['maxrec']) for l, p in plan.items()} }", flush=True)


def _stream128_run(data, state):
    """64 < m <= 128, pooler / unpooler: this block's kernel where prepare routed (layer, m), else None (the default path
    runs). Branches on shapes, dtype / contiguity metadata and the routing set only."""
    b = state.get("stream128") if isinstance(state, dict) else None
    if b is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    p = b["plan"].get(layer)
    r = _STREAM128_ROUTE.get(layer)
    if p is None or r is None:
        return None
    M = x.shape[0]
    n, k = _STREAM128_NK[layer]
    if not (r[0] <= M <= r[1]) or M not in p[2] or x.dim() != 2 or x.shape[1] != k:
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 256 or data["config"].get("n", n) != n:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _stream128_launch(b["ext"], p[0], p[1], x, out, n, k)
    if rc != 0:
        raise RuntimeError(f"block stream128 kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block wide128 (unpooler at _WIDE128_M_LO <= m <= 128): block stream128's lossless 12-bit weight stream on 128-row
# W tiles. 128 CTAs = 64 two-CTA clusters; CTA c owns W rows 128 (c / 2) .. + 127 and K half c % 2 (its cluster
# rank). A ring stage (6 x 28 KB, the first ring time-paced as in stream128) is one 64-k block: both 64-row units of
# the CTA's rows (12 KB, one bulk copy, evict_first) + one x box [m x 64 k] (2-D TMA, no L2 cache hint) that both
# consumer warpgroups read as their B operand, so a CTA reads half the x bytes per weight byte of a 64-row tile.
# Out-of-window weights: two exception warps add w x - dec x of each stage's records into an FP32 tile of row slots
# [64 rows that hold records][128 tokens]; the consumers add their rows' slots to their FP32 accumulators. K pair:
# cluster rank r finalizes tokens 64 r .. 64 r + 63; each warpgroup sends its partial of the partner's token half as
# BF16 pairs (st.async), the receiver widens them exactly and adds in FP32. Weights: stream128's packed unpooler units
# re-laid once in prepare into this block's stage order (a checked permutation, 50.3 MB) + a 2,816-byte table per CTA.
# Every routed m is checked against FP64 in prepare; a failing m, a refused layout or a failed build leaves the
# unpooler with stream128 or the default path. One kernel per call, no workspace, nothing carried from one call to
# the next. Names _wide128_* / _WIDE128_*, extension proj_wide128, C++ namespace wide128, state st["wide128"].
import threading as _wide128_threading

_wide128_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>

namespace wide128 {
#define XWD __device__ __forceinline__

XWD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
XWD void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
XWD void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
XWD void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
XWD void mbar_arrive_pu(uint32_t bar, uint32_t lane) {   // lane 0 arrives (predicated, no branch); bar = shared address
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar), "r"(lane) : "memory");
}
XWD void mbar_wait_u(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(bar), "r"(parity), "r"(0x989680) : "memory");
}
XWD void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
XWD void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
XWD void bulk_g2s_nh(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
XWD void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {   // no L2 cache hint
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
XWD uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
XWD uint64_t desc_sw128(uint32_t a) {
  return ((uint64_t)((a & 0x3FFFF) >> 4)) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
XWD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
XWD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> XWD void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
XWD void fence_f(float (&a)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
XWD uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
XWD void st_async4u(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
// a BF16 pair (first value in the low half) widened exactly to two FP32 values
XWD float2 unpk_b2(uint32_t w) { return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u)); }
XWD void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
XWD void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
XWD uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
XWD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// block stream128's 12-bit decode: lo0 / lo1 = low bytes of elements 0-3 / 4-7, n byte i = off(e_i) |
// sign(e_{i+4}) << 3 | off(e_{4 + (i + 1) % 4}) << 4 | sign(e_i) << 7 -> a[0..3] = (e0 e1)(e2 e3)(e4 e5)(e6 e7)
XWD void dec8(uint32_t lo0, uint32_t lo1, uint32_t n, uint32_t base4, uint32_t (&a)[4]) {
  const uint32_t h0 = (n & 0x87878787u) + base4;
  const uint32_t h1 = (__funnelshift_l(n, n, 4) & 0x87878787u) + base4;
  a[0] = prmt(lo0, h0, 0x5140u);
  a[1] = prmt(lo0, h0, 0x7362u);
  a[2] = prmt(lo1, h1, 0x5140u);
  a[3] = prmt(lo1, h1, 0x7362u);
}
XWD void mma_rs(float (&d)[64], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {@DLIST@}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : @DOPS@
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
XWD uint32_t pack_bf2(float a, float b) {   // a -> low half, b -> high half (round to nearest even)
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

constexpr int UB = 6144;              // 12-bit W unit: 64 rows x 64 k (low bytes 4096 B, nibbles 2048 B)
constexpr int WSB = 2 * UB;           // W part of a stage: the two 64-row units of one 64-k block (one bulk copy)
constexpr int XB = 128 * 128;         // x part of a stage: [128 token rows][64 k] BF16 (the box writes m rows)
constexpr int STG = WSB + XB;         // 28672 B, multiple of 1024
constexpr int OROW = 144;             // BF16 output staging row stride (bytes): [token][64 n]
constexpr int NKB = 32;               // k-blocks per K half (K 4096 in halves)
constexpr int ST = 6;                 // ring stages
constexpr int NSL = 64;               // row slots per CTA (rows that hold records)
constexpr int NTH = 352;              // 2 consumer warpgroups + producer warp + 2 exception warps

// shared memory: ring [ST][28 KB] | receive [2 warpgroups][8 KB] BF16 pairs | row slots [NSL][128 tokens] FP32 |
// table (records [32 stages][2 units] x (count + 7 records) | row map [128 rows] x 4 B | [NSL] int32) | barriers
struct Lay {
  static constexpr int NJ = NKB;                    // stages per CTA
  static constexpr int TBLB = NJ * 64;              // record table [stage][2 units] x 32 B
  static constexpr int RCV = ST * STG;              // the partner's BF16 partials, outside the ring
  static constexpr int CORR = RCV + 16384;          // row slots [NSL][128 tokens] FP32
  static constexpr int TBL = CORR + NSL * 512;      // record table | row map | used-slot count
  static constexpr int TBS = TBLB + 512 + 4 * NSL;  // table bytes per CTA (one bulk copy)
  static constexpr int BAR = TBL + ((TBS + 15) / 16) * 16;
  static constexpr int TOTAL = BAR + (2 * ST + 3) * 8;   // full[ST], empty[ST], table, receive, first-release
};

// grid = 2 N / 128 CTAs in 2-CTA clusters (CTA c: 128-row tile c / 2, K half c % 2 = cluster rank); 352 threads:
// warpgroups 0-1 (row halves, both on every stage), warp 8 lane 0 producer, warps 9-10 exception warps.
__global__ void __launch_bounds__(NTH, 1)
wsk(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, const uint8_t* __restrict__ tbl,
    __nv_bfloat16* __restrict__ out, int M, int N, uint32_t base4) {
  using L = Lay;
  constexpr int NJ = L::NJ;   // stages per CTA
  constexpr int NB = NKB;     // consumer steps
  constexpr int TBLB = L::TBLB;
  static_assert((NB & 1) == 0 && ST >= 3 && ST <= NB, "ring depth; the consumers take the stages in pairs");
  static_assert(L::TOTAL + 1024 <= 232448, "shared memory");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* tbar = empty + ST;
  uint64_t* rbar = tbar + 1;
  uint64_t* dbar = rbar + 1;   // the consumers' release target before stage 0 (never completes)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = (int)gridDim.x;
  const int split = (int)blockIdx.x & 1;   // cluster rank = K half; this CTA finalizes tokens 64 split .. 64 split + 63
  const int ntw = (int)blockIdx.x >> 1;
  const uint32_t XBB = (uint32_t)(M * 128);
  // stage j's global k-block: rank 0 j, rank 1 NKB + j
  auto kx = [&](int j) -> int { return split ? NKB + j : j; };
  auto wsrc = [&](int j) -> const uint8_t* { return wpk + ((size_t)j * G + blockIdx.x) * WSB; };
  auto issue = [&](int j, int s, uint64_t pw) {
    mbar_expect_tx(&full[s], (uint32_t)WSB + XBB);
    bulk_g2s(smem + s * STG, wsrc(j), (uint32_t)WSB, &full[s], pw);
    tma_2d(smem + s * STG + WSB, &tmx, kx(j) * 64, 0, &full[s]);
  };
  const int t = tid & 127;
  long long pc0 = 0;   // producer: the SM clock when stage 0 was issued (first-ring pacing)
  if (tid == 256) {
    mbar_init(tbar, 1);
    mbar_init(&full[0], 1);
    mbar_init(rbar, 1);
    mbar_init(dbar, 0xFFFFF);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(tbar, (uint32_t)L::TBS);
    bulk_g2s_nh(smem + L::TBL, tbl + (size_t)blockIdx.x * L::TBS, (uint32_t)L::TBS, tbar);
    // armed before the cluster barrier: the partner's two 8 KB pushes of BF16 pairs
    mbar_expect_tx(rbar, 16384u);
    issue(0, 0, pol_first());
    pc0 = clock64();
#pragma unroll
    for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 10);   // 8 consumer warps + 2 exception warps
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {   // producer: the first ring time-paced, then each stage after its slot's release
    if (lane == 0) {
      const uint64_t pw = pol_first();
#pragma unroll 1
      for (int is = 1; is < ST; ++is) {
        while (clock64() - pc0 < (long long)500 * is) { }   // issue pacing (spreads the first ring's requests over time), not a measurement: first-ring stage `is` is requested 500 * is clocks after stage 0
        issue(is, is, pw);
      }
#pragma unroll 1
      for (int j = ST; j < NJ; ++j) {
        const int s = j % ST;
        mbar_wait(&empty[s], (uint32_t)(((j / ST) - 1) & 1));
        issue(j, s, pw);
      }
    }
    return;
  }
  if (warp >= 9) {   // exception warp e = warp - 9 takes the token groups q = 2 e, 2 e + 1 (tokens lane + 32 q) of every
                     // record of both units: corr[slot][tok] += w x - dec x, slot = the record's row slot (bits 22..31)
    const int q0 = 2 * (warp - 9);
    float* corr = reinterpret_cast<float*>(smem + L::CORR);
    const float decf = __uint_as_float((base4 & 0xFFu) << 24);
    const uint32_t* tbw = reinterpret_cast<const uint32_t*>(smem + L::TBL);
    const uint32_t sw = (uint32_t)lane & 7u;
    mbar_wait(tbar, 0);
    {   // zero this warp's elements of the used row slots (count: the word after the row map)
      const uint32_t nrs = tbw[(TBLB + 512) / 4];
#pragma unroll 1
      for (uint32_t sl = 0; sl < nrs; ++sl) {
        corr[sl * 128u + (uint32_t)(lane + 32 * q0)] = 0.f;
        corr[sl * 128u + (uint32_t)(lane + 32 * q0 + 32)] = 0.f;
      }
    }
#pragma unroll 1
    for (int j = 0; j < NJ; ++j) {
      const int s = j % ST;
      const uint32_t* t0 = tbw + j * 16;       // unit 0: count, 7 records (read before the full wait)
      const uint32_t* t1 = tbw + j * 16 + 8;   // unit 1
      const uint4 E0 = *reinterpret_cast<const uint4*>(t0);
      const uint4 E1 = *reinterpret_cast<const uint4*>(t0 + 4);
      const uint4 F0 = *reinterpret_cast<const uint4*>(t1);
      const uint4 F1 = *reinterpret_cast<const uint4*>(t1 + 4);
      mbar_wait(&full[s], (uint32_t)((j / ST) & 1));
      {
        const unsigned short* xs = reinterpret_cast<const unsigned short*>(smem + s * STG + WSB) + lane * 64;
        float* cl = corr + lane + 32 * q0;
        auto unit = [&](const uint4& A, const uint4& B) {
          uint32_t w0 = A.y, w1 = A.z, w2 = A.w, w3 = B.x, w4 = B.y, w5 = B.z, w6 = B.w;
#pragma unroll 1
          for (uint32_t i = 0; i < A.x; ++i) {
            const uint32_t r = w0;
            w0 = w1; w1 = w2; w2 = w3; w3 = w4; w4 = w5; w5 = w6;
            const uint32_t sl = r >> 22, kk = (r >> 16) & 63u;
            const uint32_t xo = (((kk >> 3) ^ sw) << 3) | (kk & 7u);   // the x box's 128B swizzle (token row & 7)
            const float wv = __uint_as_float(r << 16);
            const float x0 = __uint_as_float(((uint32_t)xs[q0 * 2048 + xo]) << 16);
            const float x1 = __uint_as_float(((uint32_t)xs[q0 * 2048 + 2048 + xo]) << 16);
            float* cr = cl + sl * 128u;
            const float c0 = cr[0], c1 = cr[32];
            cr[0] = c0 + fmaf(-decf, x0, wv * x0);
            cr[32] = c1 + fmaf(-decf, x1, wv * x1);
          }
        };
        unit(E0, E1);
        unit(F0, F1);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    __syncwarp();
    bar_arrive(4, 320);   // the row slots are final
    return;
  }
  // consumers: warpgroup wg = rows 64 wg .. 64 wg + 63 of the tile, both warpgroups on every stage
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), w4 = t >> 5;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  uint32_t A0[4][4], A1[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int q = 0; q < 4; ++q) { A0[i][q] = 0u; A1[i][q] = 0u; }
  const uint32_t uow = (uint32_t)wg * UB;
  {   // the NEXT stage's full wait + code loads are issued before wait_group 1 (they overlap the groups in flight);
      // only the decode sits between a group's completion and the next group's issue. Slot / parity / addresses
      // are carried, lane 0 releases without a branch, no control flow between a group's issue and the wait_group
      // that retires the previous one.
    const uint32_t fb0 = smem_u32(full), eb0 = smem_u32(empty);
    const uint32_t o0 = (uint32_t)(((w4 * 2 + 0) * 32 + lane) * 16), o1 = o0 + 512u;
    const uint32_t on = 4096u + (uint32_t)((w4 * 32 + lane) * 16);
    uint32_t sl = 0u, ph = 0u, lprev = smem_u32(dbar);
    uint4 l0, l1, nn;
    mbar_wait(&full[0], 0u);
    { const uint32_t wa = sbase + uow; l0 = lds128(wa + o0); l1 = lds128(wa + o1); nn = lds128(wa + on); }
    dec8(l0.x, l0.y, nn.x, base4, A0[0]); dec8(l0.z, l0.w, nn.y, base4, A0[1]);
    dec8(l1.x, l1.y, nn.z, base4, A0[2]); dec8(l1.z, l1.w, nn.w, base4, A0[3]);
    auto lstep = [&](int j, uint32_t (&a)[4][4], uint32_t (&an)[4][4]) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(a[i][q]) :: "memory");
      fence_f(acc);
      wg_fence();
      const uint64_t dx = desc_sw128(sbase + sl * (uint32_t)STG + (uint32_t)WSB);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) mma_rs(acc, a[kk], dx + 2 * kk);
      wg_commit();
      const bool wrap = sl + 1u == (uint32_t)ST, more = j + 1 < NB;   // the last step re-reads its own stage
      const uint32_t sl1 = more ? (wrap ? 0u : sl + 1u) : sl, ph1 = (more && wrap) ? (ph ^ 1u) : ph;
      mbar_wait_u(fb0 + 8u * sl1, ph1);   // next stage full: before the wait_group (off the release -> issue chain)
      { const uint32_t wa = sbase + sl1 * (uint32_t)STG + uow; l0 = lds128(wa + o0); l1 = lds128(wa + o1); nn = lds128(wa + on); }
      wg_wait<1>();   // the previous stage's group is done
      fence_f(acc);
      mbar_arrive_pu(lprev, (uint32_t)lane);
      lprev = eb0 + 8u * sl;
      dec8(l0.x, l0.y, nn.x, base4, an[0]); dec8(l0.z, l0.w, nn.y, base4, an[1]);
      dec8(l1.x, l1.y, nn.z, base4, an[2]); dec8(l1.z, l1.w, nn.w, base4, an[3]);
      sl = sl1; ph = ph1;
    };
    // two steps per iteration (A register sets alternate); the last two steps run after the loop, so every step
    // inside it has a next stage
#pragma unroll 1
    for (int j = 0; j < NB - 2; j += 2) {
      lstep(j, A0, A1);
      lstep(j + 1, A1, A0);
    }
    lstep(NB - 2, A0, A1);
    lstep(NB - 1, A1, A0);
    wg_wait<0>();
    fence_f(acc);
    mbar_arrive_pu(lprev, (uint32_t)lane);   // the last stage
  }
  bar_sync(4, 320);   // the exception warps are done: the row slots are final
  const int g = lane >> 2, tq = lane & 3;
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  {   // token-half reduce-scatter: cluster rank r finalizes tokens 64 r .. 64 r + 63 of all 128 rows; each warpgroup
      // pushes its partial of the partner's token half (BF16 pairs, 8 KB, receive slot [wg]) and finalizes its own
      // rows of this CTA's token half (both warpgroups push, receive, add and store in parallel)
    constexpr uint32_t RSL = 8192u;   // receive slot per warpgroup
    // this thread's two rows' FP32 row-slot corrections of the token half HH (jj = 8 HH .. 8 HH + 7), rows with a
    // slot only (a row without records loads nothing)
    auto radd = [&](auto hhc) {
      constexpr int HH = decltype(hhc)::value;
      const uint32_t* rrw = reinterpret_cast<const uint32_t*>(smem + L::TBL + TBLB);
      const float* C = reinterpret_cast<const float*>(smem + L::CORR);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t sl = rrw[64 * wg + 16 * w4 + g + 8 * hh] & 0xFFu;
        if (sl != 0xFFu) {
          const float2* cp = reinterpret_cast<const float2*>(C + sl * 128u + 2u * (uint32_t)tq);
#pragma unroll
          for (int jj = 8 * HH; jj < 8 * HH + 8; ++jj) {
            const float2 c = cp[4 * jj];
            acc[4 * jj + 2 * hh] += c.x;
            acc[4 * jj + 2 * hh + 1] += c.y;
          }
        }
      }
    };
    auto txe = [&](auto hsc) {
      constexpr int hs = decltype(hsc)::value;   // this CTA's token half
      constexpr int hp = 1 - hs;                 // the partner's
      radd(std::integral_constant<int, hp>{});   // the pushed token half's row slots first
      {
        const uint32_t ra = mapa(sbase + (uint32_t)L::RCV + (uint32_t)wg * RSL + (uint32_t)t * 16u, (uint32_t)hp);
        const uint32_t rb = mapa(smem_u32(rbar), (uint32_t)hp);
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // 32 values -> 16 words, 4 x st.async.v4.b32 (pieces jq 2 i, 2 i + 1)
          const int j0 = 8 * hp + 2 * i, j1 = j0 + 1;
          st_async4u(ra + i * 2048u, pack_bf2(acc[4 * j0], acc[4 * j0 + 1]), pack_bf2(acc[4 * j0 + 2], acc[4 * j0 + 3]),
                     pack_bf2(acc[4 * j1], acc[4 * j1 + 1]), pack_bf2(acc[4 * j1 + 2], acc[4 * j1 + 3]), rb);
        }
      }
      radd(std::integral_constant<int, hs>{});   // the own token half's, while the push flies
      mbar_wait(rbar, 0);   // both partner warpgroups' partials of this token half have landed
      {
        const uint4* P = reinterpret_cast<const uint4*>(smem + L::RCV + wg * RSL);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j0 = 8 * hs + 2 * i, j1 = j0 + 1;
          const uint4 p = P[i * 128 + t];
          const float2 a = unpk_b2(p.x), b = unpk_b2(p.y);
          const float2 c = unpk_b2(p.z), d = unpk_b2(p.w);
          acc[4 * j0] += a.x; acc[4 * j0 + 1] += a.y; acc[4 * j0 + 2] += b.x; acc[4 * j0 + 3] += b.y;
          acc[4 * j1] += c.x; acc[4 * j1 + 1] += c.y; acc[4 * j1 + 2] += d.x; acc[4 * j1 + 3] += d.y;
        }
      }
      bar_sync(3, 256);   // both warpgroups' wgmmas (which read the ring) are complete before the ring is reused
      uint8_t* OT = smem + wg * 16384;   // [64 tokens][64 n] BF16 staging per warpgroup, inside ring stage 0
      {
        const int mi = lane >> 3, rr = lane & 7;
        const int jq = mi >> 1, hq = mi & 1;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
          const int jg = 4 * hs + jp;
          const int tok = 16 * jp + 8 * jq + rr;
          const uint32_t addr = smem_u32(OT + tok * OROW + (16 * w4 + 8 * hq) * 2);
          const uint32_t r0 = pack_bf2(acc[8 * jg + 0], acc[8 * jg + 1]);
          const uint32_t r1 = pack_bf2(acc[8 * jg + 2], acc[8 * jg + 3]);
          const uint32_t r2 = pack_bf2(acc[8 * jg + 4], acc[8 * jg + 5]);
          const uint32_t r3 = pack_bf2(acc[8 * jg + 6], acc[8 * jg + 7]);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                       :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
      }
      bar_sync(8 + wg, 128);
      const size_t n0 = (size_t)ntw * 128 + 64 * wg;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int c = it * 128 + t;
        const int tl = c >> 3, cc = c & 7;
        const int tok = 64 * hs + tl;
        if (tok < M) {
          const uint4 val = *reinterpret_cast<const uint4*>(OT + tl * OROW + cc * 16);
          *reinterpret_cast<uint4*>(out + (size_t)tok * N + n0 + cc * 8) = val;
        }
      }
    };
    if (split) txe(std::integral_constant<int, 1>{});
    else txe(std::integral_constant<int, 0>{});
  }
}

static int launch_w(const CUtensorMap& map, const void* wpk, const void* tbl, void* out, int M, int N, int K,
                    uint32_t base4, cudaStream_t st) {
  const int smem = Lay::TOTAL + 1024;
  if (N % 128 || K != 2 * NKB * 64 || (N / 128) * 2 > 132) return -5;
  auto k = wsk;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((N / 128) * 2));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, k, map, reinterpret_cast<const uint8_t*>(wpk),
                                     reinterpret_cast<const uint8_t*>(tbl), reinterpret_cast<__nv_bfloat16*>(out), M, N,
                                     base4);
  return e == cudaSuccess ? 0 : (int)e;
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

int launch(int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int64_t base4, int64_t stream) {
  if (get_encode()) return -1;
  if (K % 64 || M < 1 || M > 128) return -4;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)M};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  return launch_w(map, reinterpret_cast<const void*>(wpk), reinterpret_cast<const void*>(tbl), reinterpret_cast<void*>(out),
                  M, N, K, (uint32_t)base4, reinterpret_cast<cudaStream_t>(stream));
}

int resident() {   // co-resident 2-CTA clusters of the launch configuration
  const int smem = Lay::TOTAL + 1024;
  auto k = wsk;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128u);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = (size_t)smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int nc = 0;
  if (cudaOccupancyMaxActiveClusters(&nc, k, &cfg) != cudaSuccess) return -4;
  return nc;
}
}  // namespace wide128
"""

_wide128_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
namespace wide128 {
int launch(int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int64_t base4, int64_t stream);
int resident();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &wide128::launch, "wide128: 12-bit weight stream on 128-row tiles, K halves on 2-CTA clusters");
  m.def("resident", &wide128::resident, "wide128: co-resident 2-CTA clusters");
}
"""

_WIDE128_M_LO = 72             # the unpooler at _WIDE128_M_LO <= m <= 128 (65 <= _WIDE128_M_LO)
_WIDE128_NSL = 64             # row slots per CTA (a CTA with records in more rows: block stream128 keeps the unpooler)
_WIDE128_NK = (8192, 4096)    # unpooler N, K
_wide128_EXT = None
_wide128_BUILD = {}


def _wide128_source():
    dl = ", ".join(f"%{i}" for i in range(64))
    dops = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    return _wide128_CU.replace("@DLIST@", dl).replace("@DOPS@", dops)


def _wide128_build(name="proj_wide128"):
    global _wide128_EXT
    if _wide128_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"]
        _wide128_EXT = load_inline(name=name, cpp_sources=[_wide128_CPP], cuda_sources=[_wide128_source()],
                                   extra_cuda_cflags=flags, extra_include_paths=[inc], no_implicit_headers=True)
        _wide128_BUILD["s"] = time.perf_counter() - t0
    return _wide128_EXT


def _wide128_layout(st):
    """This block's weights from block stream128's packed unpooler (st["stream128"]["lay"]["unpooler"]: 6 KB 12-bit units
    in stream128's stage order, record entries [64-row tile][k-block] x 32 B, both permutations of the packer's
    units): W in this block's order [k-block j][CTA c][row half h] = the unit of 64-row tile 2 (c / 2) + h, k-block
    32 (c % 2) + j, gathered on the GPU through a checked permutation and checked byte for byte by the inverse
    gather; per CTA one 2,816-byte table: [j][h] x (count + 7 records (row slot << 22 | k << 16 | w bits)) | row map
    [128 rows] x 4 B (byte 0 = the row's slot, 0xFF none) | [64] int32 (word 0 = slots used); a row's slot is assigned
    at its first record in stage order. None (block stream128 or the default path keeps the unpooler) without
    stream128's unpooler pack, on a shape mismatch or a failed check, or with a unit of more than 7 records or a CTA
    with records in more than _WIDE128_NSL rows."""
    b = st.get("stream128")
    src = (b.get("lay") or {}).get("unpooler") if isinstance(b, dict) else None
    if src is None:
        print("[proj wide128] no block stream128 unpooler pack: not routed", flush=True)
        return None
    N, K = _WIDE128_NK
    NT, KB = N // 64, K // 64
    S, KS = _STREAM128_INST[src["kid"]][0], _STREAM128_INST[src["kid"]][2]
    if (tuple(st["unpooler"].shape) != (N, K) or KB % (2 * S) or (KB // S) % KS or src["w"].numel() != NT * KB * 6144
            or src["tbl"].numel() != NT * KB * 32 or KB // 2 != 32):
        print("[proj wide128] unpooler shape / pack mismatch: not routed", flush=True)
        return None
    dev = src["w"].device
    G, nkb = NT * S, KB // S
    nst = nkb // KS
    ar = torch.arange(NT * KB, device=dev)
    # stream128's orders (as _stream128_layout_n): W position (ist G + c) KS + u holds unit (c / S) KB + (c % S) nkb +
    # ist KS + u; table position c nkb + j holds unit (c / S) KB + (c % S) nkb + j
    c = torch.arange(G, device=dev).view(1, G, 1)
    order = ((c // S) * KB + (c % S) * nkb + torch.arange(nst, device=dev).view(nst, 1, 1) * KS
             + torch.arange(KS, device=dev).view(1, 1, KS)).reshape(-1)
    cta = torch.arange(G, device=dev).view(G, 1)
    tord = ((cta // S) * KB + (cta % S) * nkb + torch.arange(nkb, device=dev).view(1, nkb)).reshape(-1)
    # this block's order: position (j 128 + c) 2 + h holds unit (2 (c / 2) + h) KB + 32 (c % 2) + j
    cw = torch.arange(NT, device=dev).view(1, NT, 1)
    hw = torch.arange(2, device=dev).view(1, 1, 2)
    wun = ((2 * (cw // 2) + hw) * KB + 32 * (cw % 2) + torch.arange(32, device=dev).view(32, 1, 1)).reshape(-1)
    if not all(torch.equal(torch.sort(p).values, ar) for p in (order, tord, wun)):
        print("[proj wide128] unit order is not a permutation: not routed", flush=True)
        return None
    pos = torch.empty_like(ar)
    pos[order] = ar
    tpos = torch.empty_like(ar)
    tpos[tord] = ar
    gi = pos[wun]
    U = src["w"].view(NT * KB, 6144)
    wl = U.index_select(0, gi).contiguous()
    inv = torch.empty_like(ar)
    inv[gi] = ar
    if not torch.equal(wl.index_select(0, inv), U):
        print("[proj wide128] re-laid units differ from stream128's: not routed", flush=True)
        return None
    ent = src["tbl"].view(NT * KB, 32).index_select(0, tpos[wun]).view(torch.int32).view(32, NT, 2, 8)
    ent = ent.permute(1, 0, 2, 3).contiguous().cpu().tolist()   # [CTA][stage][h] x (count, 7 records)
    R = _WIDE128_NSL
    tbf = [0] * (NT * 32 * 16)
    rmap = [255] * (NT * 128 * 4)
    nw = [0] * (NT * R)
    total, maxrow, maxu = 0, 0, 0
    for cc in range(NT):
        slot = {}
        for j in range(32):
            for h in range(2):
                e = ent[cc][j][h]
                n = e[0]
                if n < 0 or n > 7:
                    print(f"[proj wide128] a unit holds {n} records: not routed", flush=True)
                    return None
                bi = (cc * 32 + j) * 16 + h * 8
                tbf[bi] = n
                maxu = max(maxu, n)
                for i in range(n):
                    r = e[1 + i] & 0xFFFFFFFF
                    row, kk, wb = r >> 22, (r >> 16) & 63, r & 0xFFFF
                    if row > 63:
                        print("[proj wide128] a record outside its unit: not routed", flush=True)
                        return None
                    rw = 64 * h + row
                    if rw not in slot:
                        if len(slot) >= R:
                            print(f"[proj wide128] a CTA has records in more than {R} rows: not routed", flush=True)
                            return None
                        slot[rw] = len(slot)
                        rmap[(cc * 128 + rw) * 4] = slot[rw]
                    tbf[bi + 1 + i] = (slot[rw] << 22) | (kk << 16) | wb
                    total += 1
        nw[cc * R] = len(slot)
        maxrow = max(maxrow, len(slot))
    if total != src["n_exc"]:
        print(f"[proj wide128] {total} records != the pack's {src['n_exc']}: not routed", flush=True)
        return None
    tb = torch.tensor(tbf, dtype=torch.int32).view(NT, 32 * 16).view(torch.uint8)
    rm = torch.tensor(rmap, dtype=torch.uint8).view(NT, 512)
    ns = torch.tensor(nw, dtype=torch.int32).view(NT, R).view(torch.uint8)
    blob = torch.cat([tb, rm, ns], dim=1).contiguous().view(-1).to(dev)
    del U, inv, ent, pos, tpos, gi
    return {"w": wl.view(-1), "tbl": blob, "base": src["base"], "ecols": src["ecols"], "nrec": total,
            "maxrow": maxrow, "maxu": maxu}


def _wide128_launch(ext, lay, x, out):
    base = lay["base"]
    n, k = _WIDE128_NK
    return ext.launch(x.data_ptr(), lay["w"].data_ptr(), lay["tbl"].data_ptr(), out.data_ptr(), x.shape[0], n, k,
                      base | (base << 8) | (base << 16) | (base << 24), torch.cuda.current_stream(x.device).cuda_stream)


def _wide128_prepare(st):
    """Start the build in a thread (it overlaps the other blocks' preparation) and re-lay the unpooler from block
    stream128's pack (_wide128_layout); runs after _stream128_prepare."""
    b = {"plan": None, "lay": None, "t0": time.perf_counter()}
    st["wide128"] = b
    err = []

    def _bld():
        try:
            _wide128_build()
        except Exception as e:   # noqa: BLE001
            err.append(e)
    th = _wide128_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"], b["err"] = th, err
    try:
        b["lay"] = _wide128_layout(st)
    except Exception as e:   # noqa: BLE001
        print(f"[proj wide128] layout failed ({type(e).__name__}): not routed", flush=True)
    b["t_prep"] = time.perf_counter() - b["t0"]


def _wide128_finish(st):
    """Join the build, check co-residency (64 two-CTA clusters, 128 SMs), run every m in [_WIDE128_M_LO, 128] once and
    check it against FP64 (random rows and one-nonzero probe rows on columns that hold out-of-window weights); route
    only the m that pass. On any failure: one line, and block stream128 or the default path keeps the unpooler (at
    that m or at all m)."""
    b = st.get("wide128")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["plan"] = None
    lay = b.get("lay")
    if b["err"] or _wide128_EXT is None:
        print(f"[proj wide128] build failed ({b['err'][:1]}): not routed", flush=True)
        return
    if lay is None:
        return
    ext = _wide128_EXT
    b["ext"] = ext
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(4128)
    n, k = _WIDE128_NK
    good = set()
    try:
        res = ext.resident()
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        if res < n // 128 or 2 * (n // 128) > nsm:
            print(f"[proj wide128] grid cannot be co-resident ({res} clusters): not routed", flush=True)
            return
        w = st["unpooler"]
        wd = w.double()
        ks = lay["ecols"]
        cols = (ks[torch.randint(0, ks.numel(), (64,), generator=g, device=dev)] if ks is not None
                else torch.randint(0, k, (64,), generator=g, device=dev))
        for m in range(max(_WIDE128_M_LO, 65), 129):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            npr = m // 2
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols[:npr]] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _wide128_launch(ext, lay, x, out)
            if rc != 0:
                print(f"[proj wide128] m {m}: launch failed ({rc}): block stream128", flush=True)
                continue
            ref = x.double() @ wd.t()
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            # probe rows: bit-exact where |w| >= 2^-17 (16-bit partial sums hold such values exactly), within 2^-24
            # below
            wc = w.t()[cols[:npr]].double()
            pd = (out[:npr].double() - wc).abs()
            big = wc.abs() >= 2.0 ** -17
            pe = float(pd[big].max()) if bool(big.any()) else 0.0
            ps = float(pd[~big].max()) if bool((~big).any()) else 0.0
            if err <= 4e-3 and pe <= 2.0 ** -30 and ps < 2.0 ** -24 and bool(torch.isfinite(out).all()):
                good.add(m)
            else:
                print(f"[proj wide128] m {m}: check failed (rel err {err:.2e}, probe {pe:.2e} / {ps:.2e}): block "
                      "stream128", flush=True)
        del wd
    except Exception as e:   # noqa: BLE001
        print(f"[proj wide128] check failed ({type(e).__name__}: {e}): not routed", flush=True)
        good = set()
    torch.cuda.synchronize()
    b["plan"] = frozenset(good) if good else None
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj wide128] routed unpooler m {min(good) if good else '-'}..{max(good) if good else '-'} ({len(good)} m); build "
          f"{_wide128_BUILD.get('s', 0.0):.1f} s, prepare {b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s; records "
          f"{lay['nrec']}, at most {lay['maxu']} per unit, at most {lay['maxrow']} record rows per CTA", flush=True)


def _wide128_run(data, state):
    """The unpooler at the m prepare routed: this block's kernel into a fresh output, else None (block stream128 runs).
    Branches on shapes, the config, dtype / contiguity / pointer-alignment metadata and the routing set only."""
    b = state.get("wide128") if isinstance(state, dict) else None
    if b is None or b.get("plan") is None or data["config"]["layer"] != "unpooler":
        return None
    x = data["x"]
    M = x.shape[0]
    n, k = _WIDE128_NK
    if M not in b["plan"] or x.dim() != 2 or x.shape[1] != k:
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 256 or data["config"].get("n", n) != n:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _wide128_launch(b["ext"], b["lay"], x, out)
    if rc != 0:
        raise RuntimeError(f"block wide128 kernel failed: {rc} (unpooler, m {M})")
    return out


# ============================================================================================================
# block small32 (pooler / unpooler at 1 <= m <= 32). Two cells move off the older blocks' paths, everything else
# returns None:
#  - pooler at 17 <= m <= 32: block m32b's wgk kernel (12-bit weight code, swap-AB RS-wgmma m64n32k16, K halves
#    on 2-CTA clusters, the helper's FP32 token half pushed into the owner by st.async), the same source, built
#    as instance (S 2, ST 8, PRO 0, SM 1): the producer issues stage 0 right after its own barrier init (m32b runs the
#    pooler as PRO 1: every barrier first, the first ring after the block barrier). Same packed weights (m32b's own
#    packer _m32b_pack_z12 + _m32b_relayout_sm, called read-only: lossless, checked bit for bit there, None -> this
#    cell stays on the default path), same cluster protocol as m32b's qkv_gate instance (PRO 0, S 3).
#  - the unpooler slice (rows 0..1023, n 1024) at 1 <= m <= 4: block m16's bf1 kernel (BF16 weights, 64 CTAs x 16
#    warps, mma.sync with W as the A operand, grid step-major 1 KB blocks), the same source; m16 runs bf1 at m 5..8 and
#    the m8 block's wr kernel at m 1..4.
# Every routed (layer, m) is launched once in _small32_finish and checked against FP64 (dense rows + one-nonzero probe
# rows on columns that hold 12-bit exceptions: W's column within 2^-30); a failing cell is not routed. The cluster
# grid's co-residency is checked (cudaOccupancyMaxActiveClusters) before routing it. One kernel per call, fresh
# output every call, no workspace, no counters, no PDL.
# Global names _small32_* / _SMALL32_*, load_inline module proj_small32_*, C++ namespaces small32 / small32_s, state st["small32"].
import threading as _small32_threading


_SMALL32_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
namespace small32 {
int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int KBH, int64_t base4,
           int64_t stream);
int resident(int id);
}
namespace small32_s {
int bf1(int64_t w, int64_t x, int64_t out, int M, int N, int K, int ldx, int ldo, int64_t stream);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &small32::launch, "small32: wgk 12-bit weight stream (pooler, 17 <= m <= 32)");
  m.def("resident", &small32::resident, "small32: co-resident clusters of the wgk instance (1000 + n)");
  m.def("bf1", &small32_s::bf1, "small32: BF16 unpooler-slice stream (1 <= m <= 4)");
}
"""

# routing table (narrow a layer's range here with a one-line edit; _small32_run returns None outside it and outside the cells
# checked in _small32_finish)
_SMALL32_ROUTE = {"pooler": (17, 32), "unpooler": (1, 4)}
_SMALL32_WGK_KID = 1        # instance (S 2, ST 8, PRO 0, SM 1) in M32B_IDS of _SMALL32_CU
_SMALL32_WGK_KBH = 62       # k-blocks of the helper split (the owner takes the other 66), as m32b's pooler plan
_SMALL32_NK = {"pooler": (4096, 8192), "unpooler": (1024, 4096)}


def _small32_build():
    import hashlib
    from torch.utils.cpp_extension import CUDA_HOME
    t0 = time.perf_counter()
    inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
    ext = load_inline(name="proj_small32_" + hashlib.sha1((_SMALL32_CU + _SMALL32_CPP).encode()).hexdigest()[:12],
                      cpp_sources=[_SMALL32_CPP], cuda_sources=[_SMALL32_CU],
                      extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                      extra_include_paths=[inc], no_implicit_headers=True, verbose=False)
    return ext, time.perf_counter() - t0


def _small32_prepare(st):
    """Start the block's build in a thread and pack its weights (m32b's lossless 12-bit packer for the pooler, read
    only; the unpooler slice's BF16 blocks in bf1's order). State in st["small32"]; no other key of st is touched."""
    s = {"sel": {}, "pk": {}, "notes": []}
    st["small32"] = s
    t0 = time.perf_counter()

    def _work():
        try:
            s["ext"], s["t_build"] = _small32_build()
        except Exception as e:  # noqa: BLE001 - any build failure: route nothing
            s["err"] = f"{type(e).__name__}: {e}"

    th = _small32_threading.Thread(target=_work, name="small32-build", daemon=True)
    th.start()
    s["thread"] = th
    try:
        w = st["pooler"]
        n, k = _SMALL32_NK["pooler"]
        if tuple(w.shape) == (n, k) and w.dtype == torch.bfloat16:
            pk = _m32b_pack_z12(w)
            if pk is not None:
                u2 = _m32b_relayout_sm(pk["u"], n, k, 2, _SMALL32_WGK_KBH)
                if u2 is not None:
                    s["pk"]["pooler"] = dict(kind="wgk", u=u2, tbl=pk["tbl"], base=pk["base"], ecols=pk["ecols"],
                                             n=n, k=k, w=w)
            if "pooler" not in s["pk"]:
                s["notes"].append("pooler: 12-bit code refused: the default path")
        w = st["unpooler"][:1024].contiguous()
        N, K = w.shape
        if w.dtype == torch.bfloat16 and (N, K) == _SMALL32_NK["unpooler"]:
            v = w.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7)   # mma A fragments
            v = v.reshape(N // 16, 16, 8, 512).permute(2, 0, 1, 3)                        # [j][cta][warp]
            s["pk"]["unpooler"] = dict(kind="bf1", wb=v.contiguous().view(-1), n=N, k=K, w=w)
    except Exception as e:  # noqa: BLE001 - a packing failure: route nothing
        s["pk"] = {}
        s["notes"].append(f"packing failed: {type(e).__name__}: {e}")
    s["t_prep"] = time.perf_counter() - t0


def _small32_launch(s, p, x, M):
    out = torch.empty((M, p["n"]), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if p["kind"] == "wgk":
        b = p["base"]
        r = s["ext"].launch(_SMALL32_WGK_KID, x.data_ptr(), p["u"].data_ptr(), p["tbl"].data_ptr(), out.data_ptr(), M,
                            p["n"], p["k"], _SMALL32_WGK_KBH, b | (b << 8) | (b << 16) | (b << 24), stream)
    else:
        r = s["ext"].bf1(p["wb"].data_ptr(), x.data_ptr(), out.data_ptr(), M, p["n"], p["k"], x.stride(0),
                         out.stride(0), stream)
    if r != 0:
        raise RuntimeError(f"small32: {p['kind']} launch failed ({r})")
    return out


def _small32_finish(st):
    """Join the build, check the cluster grid's co-residency, then launch every routed (layer, m) once (warm-up:
    nothing compiles or initialises during capture) and check it against FP64: dense rows (rel. L2 <= 4e-3) and
    one-nonzero probe rows on columns that hold 12-bit exceptions (W's column within 2^-30 absolute). A failing
    cell is not routed (the default path runs there)."""
    s = st.get("small32")
    if not isinstance(s, dict):
        return
    t0 = time.perf_counter()
    th = s.pop("thread", None)
    if th is not None:
        th.join()
    if "ext" not in s or s.get("err"):
        print(f"[proj small32] build failed ({s.get('err')}): routes nothing", flush=True)
        s["sel"], s["pk"] = {}, {}
        return
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(4404)
    sel = {}
    for layer, p in s["pk"].items():
        lo, hi = _SMALL32_ROUTE.get(layer, (1, 0))
        if p["kind"] == "wgk":
            res = s["ext"].resident(_SMALL32_WGK_KID)
            if res - 1000 < p["n"] // 64:
                s["notes"].append(f"{layer}: the cluster grid cannot be co-resident ({res}): the default path")
                continue
            lo, hi = max(lo, 17), min(hi, 32)
        else:
            lo, hi = max(lo, 1), min(hi, 8)
        w = p["w"]
        N, K = w.shape
        ec = p.get("ecols")
        for m in range(lo, hi + 1):
            try:
                x = torch.randn((m, K), generator=g, device=dev).to(torch.bfloat16)
                npr = max(1, m // 2)
                cols = (ec[torch.randint(0, ec.numel(), (npr,), generator=g, device=dev)]
                        if ec is not None and ec.numel() else torch.randint(0, K, (npr,), generator=g, device=dev))
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                out = _small32_launch(s, p, x, m)
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                pe = float((out[:npr].double() - w.t()[cols].double()).abs().max())
                ok = err <= 4e-3 and pe <= 2.0 ** -30 and bool(torch.isfinite(out).all())
            except Exception as e:  # noqa: BLE001
                ok, err, pe = False, float("nan"), float("nan")
                s["notes"].append(f"{layer} m {m}: {type(e).__name__}: {e}")
            if ok:
                sel[(layer, m)] = p
            else:
                s["notes"].append(f"{layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the default path")
    torch.cuda.synchronize()
    s["sel"] = sel
    for n in s["notes"]:
        print(f"[proj small32] {n}", flush=True)
    print(f"[proj small32] build {s.get('t_build', 0):.1f} s (thread), prepare {s.get('t_prep', 0):.1f} s, finish "
          f"{time.perf_counter() - t0:.1f} s; {len(sel)} cells: "
          f"{ {ly: sorted(m for (l2, m) in sel if l2 == ly) for ly in sorted(s['pk'])} }", flush=True)


def _small32_run(data, state):
    """The block's kernel for this (layer, m), or None (the default path runs). Branches on shapes / dtype / contiguity and
    the routing set built in prepare only."""
    s = state.get("small32") if isinstance(state, dict) else None
    if not s or not s["sel"]:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    M = x.shape[0]
    rg = _SMALL32_ROUTE.get(layer)
    if rg is None or not rg[0] <= M <= rg[1]:
        return None
    p = s["sel"].get((layer, M))
    if (p is None or x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16
            or x.shape[1] != p["k"] or data["config"]["n"] != p["n"]):
        return None
    return _small32_launch(s, p, x, M)


# ============================================================================================================
# block qkv128t: qkv_gate at 65 <= m <= 128 (the verify-16 cell) on the qk kernel (an earlier design,
# namespace qkv128t) with TOKEN-SPLIT warpgroups (template TQ 1): both consumer warpgroups take every ring stage and run
# SS-wgmma m64n64k16 on their own 64-token half of the x box (A = the packed BF16 W unit, B = token rows 64 w ..
# 64 w + 63), warp-uniform descriptors with the stage loop unrolled ST-wide, a 7-stage ring (24 KB stages), so each
# warpgroup holds exactly the half it finalizes and the alternating form's smem half exchange disappears; FP32 accumulation; 36 W
# tiles x 3 equal K splits as clusters of 3 (108 CTAs, co-residency checked here), DSMEM reduce-scatter into dedicated
# receive buffers and 16-byte stores. BF16 W repacked once (a lossless 128B-swizzle permutation,
# checked by unpacking); x stays BF16; no workspace, counters or state kept across calls; one kernel per
# call. Every global name starts with _qkv128t_ (constants _QKV128T_); the extension is proj_qkv128t; C++ in namespace
# qkv128t; state in st["qkv128t"].
import threading as _qkv128t_threading

_QKV128T_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace qkv128t {
#define QKV128T_DEVI __device__ __forceinline__
QKV128T_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
QKV128T_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
QKV128T_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
QKV128T_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
QKV128T_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
QKV128T_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
QKV128T_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {   // no L2 cache hint
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
QKV128T_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
QKV128T_DEVI uint64_t desc_sw128(uint32_t a) {
  return ((uint64_t)((a & 0x3FFFF) >> 4)) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
QKV128T_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
QKV128T_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> QKV128T_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
QKV128T_DEVI void fence_f(float (&a)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
QKV128T_DEVI uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
QKV128T_DEVI void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
QKV128T_DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
QKV128T_DEVI float4 lds128f(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
QKV128T_DEVI void mma_ss(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(a), "l"(b));
}
QKV128T_DEVI void mma_ss64(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b));
}
QKV128T_DEVI void fence_f32(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
QKV128T_DEVI uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}


constexpr int UB = 8192;              // BF16 W unit: 64 rows x 64 k, the 128B-swizzled smem image of a TMA box
constexpr int XB = 128 * 128;         // x tile in smem: 128 token rows x 64 k (the box writes m rows), 1024-aligned
constexpr int SSTAGE = UB + XB;       // one k-block per ring stage: [W unit][x tile]
constexpr int OROW = 144;             // BF16 output staging row stride (bytes): 128 B of data + 16 B pad
constexpr int TBLMAX = 64;            // k-blocks per CTA (host-side check)
constexpr int BLK = 128 * 16;         // one 8-token block of the tile in fragment order: [128 thr] float4 (2 KB)
constexpr int HALF = 8 * BLK;         // one warpgroup's 64-token half in fragment order: [8 q][128 thr] float4 (16 KB)

template <int ST>
struct Lay {
  static constexpr int BP = ST * SSTAGE;                       // end of the ring
  static constexpr int RCVD = BP;                              // dedicated receive buffer [2 sources][3 q][2 wg] x BLK
  static constexpr int BAR = RCVD + 2 * 3 * 2 * BLK;
  static constexpr int TOTAL = BAR + (2 * ST + 3) * 8;
  // epilogue regions inside the ring (free once both consumer warpgroups are past the main loop)
  static constexpr int XCH = 0;                                // 2 x HALF: warpgroup half exchange
  static constexpr int OT = 2 * HALF;                          // 2 x 64 tokens x OROW
  static_assert(OT + 2 * 64 * OROW <= BP, "epilogue regions must fit in the ring");
};

// one stage (one k-block) of a consumer warpgroup: 4 SS-wgmmas (A = the W unit, B = the x tile); the warpgroup's
// previous stage (is - 2) is released at the end.
template <int ST, int OPT>
QKV128T_DEVI void step(int is, uint32_t sbase, uint64_t* full, uint64_t* empty, float (&acc)[64], int lane) {
  const int s = is % ST;
  mbar_wait(&full[s], (uint32_t)((is / ST) & 1));
  if constexpr ((OPT & 1) != 0) {   // ring only: release at once
    if (lane == 0) mbar_arrive(&empty[s]);
    return;
  }
  const uint32_t sa = sbase + s * SSTAGE;
  fence_f(acc);
  wg_fence();
  const uint64_t dw = desc_sw128(sa), dx = desc_sw128(sa + UB);
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) mma_ss(acc, dw + 2 * kk, dx + 2 * kk);
  wg_commit();
  wg_wait<1>();
  fence_f(acc);
  if (is >= 2 && lane == 0) mbar_arrive(&empty[(is - 2) % ST]);
}

// grid = NT * S CTAs; S > 1: one cluster of the S K-splits per row tile (split = rank; the last split takes the rest
// of K). 288 threads: warpgroups 0-1 consume alternate stages (4 SS-wgmmas m64n128k16 per 64-k block, A = the BF16 W
// unit, B = the x tile [m tokens x 64 k]), warp 8 lane 0 produces (one 8 KB bulk copy + one 2-D TMA box per stage).
// Barrier inits unrolled, stage 0 issued right after its own barrier init. After the loop the warpgroups exchange
// halves through smem, then the cluster reduce-scatters the FP32 tile through DSMEM: each CTA pushes (st.async) the
// 8-token blocks its peers own (q % S == rank) into the peers' dedicated receive buffers, completing one mbarrier per
// CTA (armed at entry; a relaxed cluster arrive at entry + a wait before the first push make the peers' barrier inits
// visible); each CTA adds what it received to its own blocks and stores them (tokens < m). No global workspace,
// counters or state kept across calls.
// OPT must be 0 in every instance (static_assert below): its bits select development variants that are
// compiled out.
// x boxes: plain 2-D TMA loads WITHOUT an L2 cache hint: no line gets a raised eviction priority, so nothing is
// released in the call; the call's re-reads of x can hit L2.
template <int S, int ST, int OPT, int TQ>
__global__ void __launch_bounds__(288, 1)
qk(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, const uint8_t* __restrict__ tbl,
   __nv_bfloat16* __restrict__ out, int M, int N, int KB, int KBH, uint32_t base4, unsigned long long* ts,
   const char* __restrict__ xg) {
  using L = Lay<ST>;
  constexpr bool CLU = S > 1;
  static_assert(OPT == 0, "development variants are never instantiated");
  static_assert(TQ == 1 || (ST % 2 == 0 && ST >= 4), "alternating warpgroups need an even ring of >= 4 stages");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* tbar = empty + ST;
  uint64_t* rbar = tbar + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = CLU ? (int)blockIdx.x % S : 0;
  const int nt = CLU ? (int)blockIdx.x / S : (int)blockIdx.x;
  const int kb0 = split * KBH;
  const int nkb = split == S - 1 ? KB - kb0 : KBH;
  const int nfirst = nkb < ST ? nkb : ST;
  const uint32_t STB = (uint32_t)(UB + M * 128);
  const uint8_t* wbase = wpk + ((size_t)nt * KB + kb0) * UB;
  // reduce-scatter: CTA rank r owns the 8-token blocks q (0..7 of each warpgroup half) with q % S == r
  const int nown = (8 - split + S - 1) / S;
  if (tid == 256) {   // producer: barriers (init loops unrolled), stage 0
    mbar_init(&full[0], 1);
    mbar_init(tbar, 1);
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint64_t pw = pol_first();
    if constexpr ((OPT & 4) != 0) {
      mbar_arrive(&full[0]);
    } else {
      mbar_expect_tx(&full[0], STB);
      bulk_g2s(smem, wbase, UB, &full[0], pw);
      tma_2d(smem + UB, &tmx, kb0 * 64, 0, &full[0]);
    }
#pragma unroll
    for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(&empty[s], TQ ? 8 : 4);
    if constexpr (CLU) mbar_expect_tx(rbar, (uint32_t)((S - 1) * nown * 2 * BLK));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (CLU && (OPT & 1) == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pw = pol_first();
#pragma unroll 1
      for (int is = 1; is < nfirst; ++is) {
        if constexpr ((OPT & 4) != 0) {
          mbar_arrive(&full[is]);
        } else {
          mbar_expect_tx(&full[is], STB);
          bulk_g2s(smem + is * SSTAGE, wbase + (size_t)is * UB, UB, &full[is], pw);
          tma_2d(smem + is * SSTAGE + UB, &tmx, (kb0 + is) * 64, 0, &full[is]);
        }
      }
#pragma unroll 1
      for (int is = nfirst; is < nkb; ++is) {
        const int s = is % ST;
        mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
        if constexpr ((OPT & 4) != 0) {
          mbar_arrive(&full[s]);
        } else {
          mbar_expect_tx(&full[s], STB);
          bulk_g2s(smem + s * SSTAGE, wbase + (size_t)is * UB, UB, &full[s], pw);
          tma_2d(smem + s * SSTAGE + UB, &tmx, (kb0 + is) * 64, 0, &full[s]);
        }
      }
    }
    return;
  }
  // consumers. T 0: warpgroup wg takes stages wg, wg + 2, ... (the alternating form); T 1: both take every stage, wg = token half
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), t = tid & 127, w4 = t >> 5;
  float v[32];
  if constexpr (TQ != 0) {
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
    constexpr uint64_t DHI = (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
    constexpr uint32_t SD = (uint32_t)(SSTAGE >> 4);
    const uint32_t alo = ((sbase & 0x3FFFFu) >> 4) | (1u << 16);
    const uint32_t blo = (((sbase + (uint32_t)UB + (uint32_t)wg * 8192u) & 0x3FFFFu) >> 4) | (1u << 16);
    const int nfull = nkb - nkb % ST;
#pragma unroll 1
    for (int it0 = 0; it0 < nfull; it0 += ST) {
      const uint32_t par = (uint32_t)(it0 / ST) & 1u;
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        mbar_wait(&full[s], par);
        fence_f32(acc);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss64(acc, DHI | (uint64_t)(alo + (uint32_t)s * SD + 2u * kk), DHI | (uint64_t)(blo + (uint32_t)s * SD + 2u * kk));
        wg_commit();
        wg_wait<1>();
        fence_f32(acc);
        if (it0 + s >= 1 && lane == 0) mbar_arrive(&empty[(s + ST - 1) % ST]);
      }
    }
#pragma unroll 1
    for (int it = nfull; it < nkb; ++it) {
      const int s = it - nfull;
      mbar_wait(&full[s], (uint32_t)(it / ST) & 1u);
      fence_f32(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        mma_ss64(acc, DHI | (uint64_t)(alo + (uint32_t)s * SD + 2u * kk), DHI | (uint64_t)(blo + (uint32_t)s * SD + 2u * kk));
      wg_commit();
      wg_wait<1>();
      fence_f32(acc);
      if (it >= 1 && lane == 0) mbar_arrive(&empty[(it - 1) % ST]);
    }
    wg_wait<0>();
    fence_f32(acc);
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = acc[i];
  } else {
    float acc[64];
  #pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.f;
    int is = wg;
  #pragma unroll 1
    for (; is + 2 < nkb; is += 4) {
      step<ST, OPT>(is, sbase, full, empty, acc, lane);
      step<ST, OPT>(is + 2, sbase, full, empty, acc, lane);
    }
    if (is < nkb) step<ST, OPT>(is, sbase, full, empty, acc, lane);
    if constexpr ((OPT & 1) != 0) return;
    wg_wait<0>();
    fence_f(acc);
    const int g = lane >> 2, tq = lane & 3;
    // every ring stage is drained once both warpgroups pass here
    bar_sync(4, 256);
    // warpgroup halves: WG0 finalizes tokens 0..63 (acc[0..31]), WG1 tokens 64..127 (acc[32..63])
    // (compile-time accumulator indices only: a runtime offset into acc[] would put it in local memory)
    float4* XC = reinterpret_cast<float4*>(smem + L::XCH);
    if (wg == 0) {
  #pragma unroll
      for (int q = 0; q < 8; ++q) XC[(0 * 8 + q) * 128 + t] = make_float4(acc[32 + 4 * q], acc[33 + 4 * q], acc[34 + 4 * q], acc[35 + 4 * q]);
  #pragma unroll
      for (int i = 0; i < 32; ++i) v[i] = acc[i];
    } else {
  #pragma unroll
      for (int q = 0; q < 8; ++q) XC[(1 * 8 + q) * 128 + t] = make_float4(acc[4 * q], acc[1 + 4 * q], acc[2 + 4 * q], acc[3 + 4 * q]);
  #pragma unroll
      for (int i = 0; i < 32; ++i) v[i] = acc[32 + i];
    }
    bar_sync(1, 256);
  #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 p = XC[((1 - wg) * 8 + q) * 128 + t];
      v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
    }
  }
  if constexpr (CLU) {
    // push the pieces the peers own into their dedicated receive buffers
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peers' barriers are initialised
    const uint32_t rcv = sbase + L::RCVD;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int dst = q % S;
      if (dst == split) continue;
      const int j = split < dst ? split : split - 1;   // my source slot at dst
      const uint32_t off = rcv + (uint32_t)(((j * 3 + q / S) * 2 + wg) * BLK + t * 16);
      st_async4(mapa(off, (uint32_t)dst), v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3],
                mapa(smem_u32(rbar), (uint32_t)dst));
    }
    mbar_wait(rbar, 0);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      if (q % S != split) continue;
#pragma unroll
      for (int j = 0; j < S - 1; ++j) {
        const float4 p = lds128f(rcv + (uint32_t)(((j * 3 + q / S) * 2 + wg) * BLK + t * 16));
        v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
      }
    }
  }
  if constexpr (TQ != 0) bar_sync(4, 256);   // both warpgroups' wgmma reads of the ring are done before the staging
  // owned 8-token blocks -> BF16, transposed into the staging tile [64 tokens][OROW] of this warpgroup, 16-B stores
  uint8_t* OT = smem + L::OT + wg * (64 * OROW);
  {
    const int mi = (lane >> 3) & 1, rr = lane & 7;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      if (q % S != split) continue;
      const uint32_t addr = smem_u32(OT + (8 * q + rr) * OROW + (16 * w4 + 8 * mi) * 2);
      const uint32_t r0 = pack_bf2(v[4 * q + 0], v[4 * q + 1]);
      const uint32_t r1 = pack_bf2(v[4 * q + 2], v[4 * q + 3]);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(r0), "r"(r1) : "memory");
    }
  }
  bar_sync(2 + wg, 128);
  const int mlim = M - 64 * wg;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 128 + t;   // 512 16-byte pieces: token r = idx >> 3, piece c = idx & 7
    const int r = idx >> 3, c = idx & 7;
    if (((r >> 3) % S) == split && r < mlim) {
      const uint4 val = *reinterpret_cast<const uint4*>(OT + r * OROW + c * 16);
      *reinterpret_cast<uint4*>(out + (size_t)(64 * wg + r) * N + nt * 64 + c * 8) = val;
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

template <int ST>
static int smem_bytes() { return Lay<ST>::TOTAL + 1024; }

template <int S, int ST, int OPT, int TQ>
static int launch_t(const CUtensorMap& map, const void* wpk, const void* tbl, void* out, int M, int N, int K, int KBH,
                    uint32_t base4, cudaStream_t st, unsigned long long* ts, const char* xg) {
  const int smem = smem_bytes<ST>();
  const int NT = N / 64, KB = K / 64;
  if (S == 1) KBH = KB;
  const int nlast = KB - (S - 1) * KBH;
  if (KBH < 1 || nlast < 1 || KBH > TBLMAX || nlast > TBLMAX || NT * S > 132 || KB % 2 || KB > 256) return -5;
    auto k = qk<S, ST, OPT, TQ>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  const uint8_t* W = reinterpret_cast<const uint8_t*>(wpk);
  const uint8_t* T = reinterpret_cast<const uint8_t*>(tbl);
  __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(NT * S));
    cfg.blockDim = dim3(288);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, map, W, T, O, M, N, KB, KBH, base4, ts, xg);
    return e == cudaSuccess ? 0 : (int)e;
  } else {
    k<<<NT, 288, smem, st>>>(map, W, T, O, M, N, KB, KBH, base4, ts, xg);
    return (int)cudaGetLastError();
  }
}

template <int S, int ST, int OPT, int TQ>
static int resident_t() {   // S = 1: CTAs per SM; S > 1: 1000 + co-resident clusters of S CTAs
  const int smem = smem_bytes<ST>();
  auto k = qk<S, ST, OPT, TQ>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(132u / S * S);
    cfg.blockDim = dim3(288);
    cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int nc = 0;
    if (cudaOccupancyMaxActiveClusters(&nc, k, &cfg) != cudaSuccess) return -4;
    return 1000 + nc;
  } else {
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 288, smem) != cudaSuccess) return -4;
    return nb;
  }
}

#define QKV128T_IDS(X) @IDS@

int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int KBH, int64_t base4,
           int64_t stream, int64_t ts) {
  if (get_encode()) return -1;
  if (N % 64 || K % 64 || M < 1 || M > 128) return -4;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)8192 * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)M};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const void* W = reinterpret_cast<const void*>(wpk);
  const void* T = reinterpret_cast<const void*>(tbl);
  void* O = reinterpret_cast<void*>(out);
  unsigned long long* TS = reinterpret_cast<unsigned long long*>(ts);
  switch (id) {
#define QKV128T_CASE(ID, S, ST, OPT, TT) case ID: return launch_t<S, ST, OPT, TT>(map, W, T, O, M, N, K, KBH, (uint32_t)base4, st, TS, reinterpret_cast<const char*>(x));
    QKV128T_IDS(QKV128T_CASE)
#undef QKV128T_CASE
    default: return -2;
  }
}

int resident(int id) {
  switch (id) {
#define QKV128T_RES(ID, S, ST, OPT, TT) case ID: return resident_t<S, ST, OPT, TT>();
    QKV128T_IDS(QKV128T_RES)
#undef QKV128T_RES
    default: return -2;
  }
}
}  // namespace qkv128t
'''

_QKV128T_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace qkv128t {
int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int KBH, int64_t base4,
           int64_t stream, int64_t ts);
int resident(int id);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &qkv128t::launch, "qkv128t: token-split qk");
  m.def("resident", &qkv128t::resident, "qkv128t: 1000 + co-resident clusters");
}
'''

# instance id -> (S K-splits per row tile (one cluster), ring stages, OPT, TQ); compiled into QKV128T_IDS
_QKV128T_INST = {1: (3, 7, 0, 1)}
# layer -> (instance id, k-blocks per non-last split); the last split takes the rest of K
_QKV128T_PLAN = {"qkv_gate": (1, 43)}
# routing table: layer -> (m_lo, m_hi) that _qkv128t_run claims (narrow it with a one-line edit)
_QKV128T_ROUTE = {"qkv_gate": (65, 128)}
_QKV128T_NK = {"qkv_gate": (2304, 8192)}
_qkv128t_EXT = None
_qkv128t_BUILD = {}


def _qkv128t_build(verbose=False, name="proj_qkv128t"):
    global _qkv128t_EXT
    if _qkv128t_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"]
        if verbose:
            flags.append("-Xptxas=-v")
        ids = " ".join(f"X({i}, {s}, {t}, {d}, {q})" for i, (s, t, d, q) in sorted(_QKV128T_INST.items()))
        _qkv128t_EXT = load_inline(name=name, cpp_sources=[_QKV128T_CPP], cuda_sources=[_QKV128T_CU.replace("@IDS@", ids)],
                                 extra_cuda_cflags=flags, extra_include_paths=[inc], no_implicit_headers=True,
                                 verbose=verbose)
        _qkv128t_BUILD["s"] = time.perf_counter() - t0
    return _qkv128t_EXT


def _qkv128t_pack_bf16(w):
    # w [N, K] bf16 -> [N/64][K/64][64 rows][64]: every 128-byte row 16-byte-chunk swizzled (chunk c of row r stored at
    # c ^ (r % 8)), the smem image of a 128B-swizzle TMA box, one contiguous 8 KB unit per (row tile, k-block). A
    # permutation of the values (lossless), checked by unpacking; None if the check fails.
    n, k = w.shape
    nt, kb = n // 64, k // 64
    v = w.view(nt, 64, kb, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device).view(64, 1)
    p = torch.arange(8, device=w.device).view(1, 8)
    idx = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(nt, kb, 64, 8, 8)
    u = torch.gather(v, 3, idx).contiguous()
    back = torch.empty_like(u)
    back.scatter_(3, idx, u)
    if not torch.equal(back.permute(0, 2, 1, 3, 4).reshape(n, k), w):
        return None
    return u.view(-1)


def _qkv128t_launch(st, layer, kid, kbh, x, out):
    b = st["qkv128t"]
    n, k = _QKV128T_NK[layer]
    u = b["w"][layer]
    return b["ext"].launch(kid, x.data_ptr(), u.data_ptr(), u.data_ptr(), out.data_ptr(), x.shape[0], n, k, kbh, 0,
                           torch.cuda.current_stream(x.device).cuda_stream, 0)


def _qkv128t_prepare(st):
    # start the build in a thread (it overlaps the other blocks' builds) and repack qkv_gate (BF16, lossless permutation)
    b = {"plan": {}, "w": {}, "t0": time.perf_counter(), "err": []}
    st["qkv128t"] = b

    def _bld():
        try:
            _qkv128t_build()
        except Exception as e:   # noqa: BLE001
            b["err"].append(e)
    th = _qkv128t_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"] = th
    for layer in _QKV128T_PLAN:
        n, k = _QKV128T_NK[layer]
        w = st.get(layer)
        u = None
        if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and tuple(w.shape) == (n, k):
            try:
                u = _qkv128t_pack_bf16(w.contiguous())
            except Exception as e:   # noqa: BLE001
                print(f"[proj qkv128t] {layer}: pack failed ({type(e).__name__}): the default path", flush=True)
        if u is not None:
            b["w"][layer] = u
    b["t_prep"] = time.perf_counter() - b["t0"]


def _qkv128t_finish(st):
    # join the build, check co-residency, warm up and check every routed (layer, m) once against FP64 (random rows and
    # one-nonzero probe rows, which must reproduce W's column exactly); route only the m that pass
    b = st.get("qkv128t")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["plan"] = {}
    if b["err"] or _qkv128t_EXT is None:
        print(f"[proj qkv128t] build failed ({b['err'][:1]}): the default path everywhere", flush=True)
        return
    b["ext"] = _qkv128t_EXT
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(4128)
    plan = {}
    for layer, (kid, kbh) in _QKV128T_PLAN.items():
        S = _QKV128T_INST[kid][0]
        lo_m, hi_m = _QKV128T_ROUTE.get(layer, (1, 0))
        lo_m, hi_m = max(lo_m, 65), min(hi_m, 128)
        if layer not in b["w"] or lo_m > hi_m:
            continue
        n, k = _QKV128T_NK[layer]
        res = b["ext"].resident(kid)
        if res - 1000 < n // 64:
            print(f"[proj qkv128t] {layer}: grid cannot be co-resident ({res}): the default path", flush=True)
            continue
        w = st[layer]
        wd = w.double()
        ms = set()
        for m in range(lo_m, hi_m + 1):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            npr = min(m // 2, 32)
            cols = torch.randint(0, k, (npr,), generator=g, device=dev)
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _qkv128t_launch(st, layer, kid, kbh, x, out)
            if rc != 0:
                print(f"[proj qkv128t] {layer} m {m}: launch failed ({rc}): the default path", flush=True)
                break
            ref = x.double() @ wd.t()
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            pe = float((out[:npr].double() - wd.t()[cols]).abs().max())
            if err <= 4e-3 and pe == 0.0 and bool(torch.isfinite(out).all().item()):
                ms.add(m)
            else:
                print(f"[proj qkv128t] {layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the default path",
                      flush=True)
        del wd
        if ms:
            plan[layer] = (kid, kbh, frozenset(ms))
    torch.cuda.synchronize()
    b["plan"] = plan
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj qkv128t] routed {[(l, len(p[2])) for l, p in sorted(plan.items())]}; build "
          f"{_qkv128t_BUILD.get('s', 0.0):.1f} s, prepare {b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _qkv128t_run(data, state):
    # qkv_gate at the m in _QKV128T_ROUTE that passed the prepare check: this kernel; None elsewhere (the default path then
    # runs). Branches on shapes, dtype / contiguity metadata and the routing set only.
    b = state.get("qkv128t") if isinstance(state, dict) else None
    if b is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    p = b["plan"].get(layer)
    r = _QKV128T_ROUTE.get(layer)
    if p is None or r is None:
        return None
    M, K = x.shape
    n, k = _QKV128T_NK[layer]
    if not (r[0] <= M <= r[1]) or M not in p[2] or K != k or data["config"].get("n", n) != n:
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 256:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _qkv128t_launch(state, layer, p[0], p[1], x, out)
    if rc != 0:
        raise RuntimeError(f"block qkv128t kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block o256: o at 241 <= m <= 256 (the verify-32 cell) on a copy of block w256's kb_main (w256's CUDA source
# under namespace o256kb, one instance: 128 tokens x 128 W rows per CTA, 128 CTAs, 6 x 32 KB ring of one 16 KB
# packed-W bulk copy + one 128-token x box per 64-k stage, one producer thread, 2 consumer warpgroups of SS-wgmma
# m64n128k16 with warp-uniform descriptors, FP32 accumulators) with these edits: (1) a time-paced first ring: the
# producer issues ring stage 0 at entry and stage s (1 <= s < 6) 250 s clocks later (issuing all six at once requests
# ~6 MB of distinct W in one burst and stage 0 then lands later); (2) a per-warpgroup epilogue: no CTA-wide barrier after
# the loop; each consumer warpgroup stages its 64 token rows (stmatrix, 256-B rows with a 16-B chunk XOR swizzle) in
# its own smem region past the ring and stores them (named barrier 1 + wg), so warpgroup 0's stores overlap
# warpgroup 1's last MMAs. W is repacked once in prepare (block w256's packer, reused: the 128B-swizzled smem image of
# every [128-row tile][64-k block], a lossless permutation of 16-B chunks checked exactly by inverting it); x stays
# BF16; plain launch, no cross-CTA protocol, nothing cached across calls. Every routed m is checked in prepare against
# FP64 / cuBLAS (dense rows + one-hot probe rows that must reproduce W's columns exactly) before it is routed. Global
# names _o256_ / _O256_, load_inline module proj_o256, C++ namespace o256kb, state st["o256"].
import threading as _o256_threading


_O256_KB_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
namespace o256kb {
int launch(int64_t x, int64_t w, int64_t out, int64_t ws, int64_t flg, int M, int N, int K, int BN, int ST, int S, int TM,
           int EPI, int KO, int64_t stream, int64_t unused);
int occupancy(int BN, int ST, int S, int TM, int EPI);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &o256kb::launch, "o256: kb_main copy (o, m 241..256)");
  m.def("occupancy", &o256kb::occupancy, "o256: CTAs per SM");
}
"""

# layer -> (m_lo, m_hi): the cells _o256_run claims (narrow it with a one-line edit)
_O256_ROUTE = {"o": (241, 256)}
# o instance: (BN, ST, S, TM, EPI) + (N, K) compiled in
_O256_KB_CFG = (128, 6, 1, 128, 0)
_O256_NK = (8192, 1024)
_o256_EXT = None
_o256_BUILD = {}


def _o256_build():
    global _o256_EXT
    if _o256_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        _o256_EXT = load_inline(name="proj_o256", cpp_sources=[_O256_KB_CPP], cuda_sources=[_O256_KB_CU],
                               extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                               extra_include_paths=[inc], no_implicit_headers=True, verbose=False)
        _o256_BUILD["s"] = time.perf_counter() - t0
    return _o256_EXT


def _o256_pack(w, bn):
    """w [N, K] bf16 -> the 128B-swizzled smem image of every [bn-row tile][64-k block] (bn * 128 bytes each), tile-major
    [N / bn][K / 64][bn rows][8 chunks of 16 B] (chunk q of row r stored at q ^ (r % 8)): a lossless permutation of whole
    16-B chunks, checked exactly by inverting it. None on failure. (Copy of block w256's packer.)"""
    N, K = w.shape
    if N % bn or K % 64 or w.dtype != torch.bfloat16:
        return None
    NT, KB = N // bn, K // 64
    v = w.contiguous().view(NT, bn, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(bn, device=w.device).view(bn, 1)
    q = torch.arange(8, device=w.device).view(1, 8) ^ (r % 8)
    pk = v[:, :, r, q, :].contiguous()
    back = pk[:, :, r, q, :].permute(0, 2, 1, 3, 4).reshape(N, K)   # the XOR permutation is its own inverse
    if not torch.equal(back.view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    return pk.view(-1)


def _o256_prepare(st):
    """Start the build in a thread (it overlaps the other blocks' builds) and repack o's weight (a checked permutation)."""
    b = {"plan": None, "wpk": None, "t0": time.perf_counter()}
    st["o256"] = b
    err = []

    def _bld():
        try:
            _o256_build()
        except Exception as e:   # noqa: BLE001
            err.append(e)
    th = _o256_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"], b["err"] = th, err
    w = st.get("o")
    n, k = _O256_NK
    if (isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and tuple(w.shape) == (n, k) and w.is_contiguous()
            and "o" in _O256_ROUTE):
        try:
            b["wpk"] = _o256_pack(w, _O256_KB_CFG[0])
            ntw, kbw = n // _O256_KB_CFG[0], k // 64
            if b["wpk"] is not None and ntw % 32 == 0:   # W tiles grouped by 32: [tiles / 32][k-blocks][32]
                g = b["wpk"].view(ntw // 32, 32, kbw, -1).permute(0, 2, 1, 3).contiguous()
                b["wpk"] = g.view(-1) if torch.equal(g.permute(0, 2, 1, 3).reshape(-1), b["wpk"]) else None
            else:
                b["wpk"] = None
        except Exception as e:   # noqa: BLE001
            print(f"[proj o256] o: repack failed ({type(e).__name__}): the default path", flush=True)
    b["t_prep"] = time.perf_counter() - b["t0"]


def _o256_launch(b, x, out):
    n, k = _O256_NK
    c = _O256_KB_CFG
    return b["ext"].launch(x.data_ptr(), b["wpk"].data_ptr(), out.data_ptr(), b["ws"].data_ptr(), b["flg"].data_ptr(),
                           x.shape[0], n, k, c[0], c[1], c[2], c[3], c[4], 0,
                           torch.cuda.current_stream(x.device).cuda_stream, 0)


def _o256_finish(st):
    """Join the build, check the occupancy, warm up and check every routed m once against FP64 / cuBLAS (small
    scratch tensors: every output column against F.linear, 256 random W rows against an FP64 reference, one-hot probe rows
    that must reproduce W's columns exactly); route only the m that pass. On any failure: route nothing."""
    b = st.get("o256")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["plan"] = frozenset()
    if b["err"] or _o256_EXT is None or b["wpk"] is None:
        print(f"[proj o256] build or repack failed ({b['err'][:1]}): the default path everywhere", flush=True)
        return
    try:
        ext = _o256_EXT
        b["ext"] = ext
        dev = st["o"].device
        b["ws"] = torch.zeros(4, dtype=torch.float32, device=dev)    # unused by the S = 1 instance
        b["flg"] = torch.zeros(4, dtype=torch.int32, device=dev)     # unused by the S = 1 instance
        occ = ext.occupancy(*_O256_KB_CFG)
        if occ < 1:
            print(f"[proj o256] o: kernel cannot launch ({occ}): the default path", flush=True)
            return
        w = st["o"]
        n, k = _O256_NK
        g = torch.Generator(device=dev).manual_seed(4256)
        rows = torch.randperm(n, generator=g, device=dev)[:256]
        w_sub = w[rows].double()
        lo, hi = _O256_ROUTE.get("o", (1, 0))
        ms = set()
        for m in range(max(lo, 129), min(hi, 256) + 1):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            npr = 16
            cols = torch.randint(0, k, (npr,), generator=g, device=dev)
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _o256_launch(b, x, out)
            if rc != 0:
                print(f"[proj o256] o m {m}: launch failed ({rc}): the default path", flush=True)
                continue
            lin = F.linear(x, w).float()
            e_lin = float((out.float() - lin).norm() / lin.norm().clamp(min=1e-30))
            ref = x.double() @ w_sub.t()
            e_ref = float((out[:, rows].double() - ref).norm() / ref.norm().clamp(min=1e-30))
            pe = float((out[:npr].float() - w[:, cols].t().float()).abs().max())
            if e_lin <= 4e-3 and e_ref <= 4e-3 and pe == 0.0 and bool(torch.isfinite(out).all().item()):
                ms.add(m)
            else:
                print(f"[proj o256] o m {m}: check failed (rel err vs cuBLAS {e_lin:.2e}, vs FP64 {e_ref:.2e}, probe "
                      f"{pe:.2e}): the default path", flush=True)
            del x, out, lin, ref
        del w_sub, rows
        torch.cuda.synchronize()
        b["plan"] = frozenset(ms)
    except Exception as e:   # noqa: BLE001
        print(f"[proj o256] o: check failed ({type(e).__name__}: {e}): the default path", flush=True)
        b["plan"] = frozenset()
    b["t_finish"] = time.perf_counter() - t0
    p = sorted(b["plan"])
    print(f"[proj o256] o routed at {len(p)} m in {p[0] if p else '-'}..{p[-1] if p else '-'}; build "
          f"{_o256_BUILD.get('s', 0.0):.1f} s (thread), prepare {b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _o256_run(data, state):
    """o at a routed m (checked in prepare): this block's kernel; None elsewhere (the default path then runs). Branches on
    shapes, dtype / contiguity metadata and the routing set only."""
    b = state.get("o256") if isinstance(state, dict) else None
    if not b or not b.get("plan"):
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    r = _O256_ROUTE.get(layer)
    if layer != "o" or r is None:
        return None
    M = x.shape[0]
    n, k = _O256_NK
    if (not r[0] <= M <= r[1] or M not in b["plan"] or x.dim() != 2 or x.shape[1] != k or x.dtype != torch.bfloat16
            or not x.is_contiguous() or x.data_ptr() % 16 or data["config"].get("n", n) != n):
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _o256_launch(b, x, out)
    if rc != 0:
        raise RuntimeError(f"block o256 kernel failed: {rc} (o, m {M})")
    return out


# ============================================================================================================
# block quad32 (17 <= m <= 32: qkv_gate / o / pooler / unpooler): block m32b's swap-AB wgmma m64n32k16 weight stream
# (TMA ring of 2-k-block stages, 2 consumer warpgroups on alternate stages, RS-wgmma with W decoded in registers, K
# splits on thread-block clusters with a DSMEM reduce; it reuses block m32b's source in namespace quad32) on a
# lossless 11.4-11.5-bit QUAD weight code instead of the 12-bit nibble code. Per BF16 weight: its low byte (exponent
# bit 0 | mantissa, block m32b's L plane) and its sign (a bit plane); per 2 x 2 quad of weights (rows g / g + 8, k /
# k + 1: the two RS-wgmma A registers of one 8-element group) a 9-bit code into a 512-word table per ring slot: words
# 0..R-1 = the matrix's R most frequent quads of e[7:1] values (written into every slot once per CTA from a 2 KB
# prepare-built table), words R..511 = that stage's escaped quads, whose exact words travel at the head of the stage's
# single bulk copy. Decode per quad: table load, sign merge, 2 byte permutes (prmt.b32) with the low bytes; every weight decodes exactly,
# so there are no exception records and no exception warp (288 threads). Stage blocks are 11648 / 11776 / 11904 /
# 12032 bytes (E = 32 / 64 / 96 / 128 escape words, the smallest that fits; kept 128-byte aligned) instead of 12288.
# The packer runs on the GPU in torch and re-decodes every stage block from its bytes and compares all bits of the
# matrix; a matrix whose stages need more than 128 escape words, or that fails the check, keeps the default path.
# FP32 accumulation (qkv_gate's 32-token, 3-CTA K-split instances send the helpers' partials to the owner as BF16
# pairs, added in FP32); x stays BF16; no workspace or state
# kept across calls; one kernel per call. Every global name starts with _quad32_ (constants _QUAD32_); the extension is
# proj_quad32; C++ in namespace quad32; state in st["quad32"].
import threading as _quad32_threading

_QUAD32_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace quad32 {
#define M32B_DEVI __device__ __forceinline__

M32B_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
M32B_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
M32B_DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
M32B_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
M32B_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
M32B_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
M32B_DEVI void bulk_g2s_nh(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
M32B_DEVI void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {   // no L2 cache hint
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
M32B_DEVI uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
M32B_DEVI uint64_t desc_sw128(uint32_t a) {
  return ((uint64_t)((a & 0x3FFFF) >> 4)) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
M32B_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
M32B_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> M32B_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
M32B_DEVI void fence_f(float (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
M32B_DEVI uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
M32B_DEVI void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
M32B_DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
M32B_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
M32B_DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
M32B_DEVI uint32_t lds16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
  return (uint32_t)v;
}
// q9var: trim table (q9v reads): one byte per stage of a CTA (16-B units of its escape area to read)
constexpr int Q9VAR_TW = 64;
M32B_DEVI uint32_t q9var_lds8(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
  return (uint32_t)v;
}
M32B_DEVI void q9var_sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
M32B_DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
M32B_DEVI void mma_rs(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
M32B_DEVI uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
// K-split partials as BF16 pairs (two values per 32-bit word, the lower half first): q32bp_st4 stores 4 words
// into a cluster CTA's shared memory, completing its mbarrier's transaction bytes; q32bp_add8 widens 8 BF16
// values to FP32 exactly and adds them in order
M32B_DEVI void q32bp_st4(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
M32B_DEVI void q32bp_add8(float (&v)[8], const uint4 p) {
  v[0] += __uint_as_float(p.x << 16); v[1] += __uint_as_float(p.x & 0xFFFF0000u);
  v[2] += __uint_as_float(p.y << 16); v[3] += __uint_as_float(p.y & 0xFFFF0000u);
  v[4] += __uint_as_float(p.z << 16); v[5] += __uint_as_float(p.z & 0xFFFF0000u);
  v[6] += __uint_as_float(p.w << 16); v[7] += __uint_as_float(p.w & 0xFFFF0000u);
}
// q32bp_bf: the K-split instances whose helpers push their halves as BF16 pairs (TK 32 with S 3: qkv_gate at m 17..32);
// the others push FP32
constexpr bool q32bp_bf(int S, int TK) { return TK == 32 && S == 3; }

constexpr int KS = 2;                 // k-blocks per ring stage
constexpr int HALFB = 2 * 128 * 16;   // one warpgroup's 16-token half in fragment order: [2 q][128 thr] float4
constexpr int OROW = 144;             // BF16 output staging row stride (bytes)


constexpr int QLUT = 2048;            // per-slot quad LUT (512 words)
constexpr int QL = QLUT;              // L planes of the KS units (4096 B each)
constexpr int QSG = QL + KS * 4096;   // sign words [128 thr][KS] u32
constexpr int QCA = QSG + KS * 512;   // code words A [128 thr] uint4 (stream bits 0..127)
constexpr int QCB = QCA + 2048;       // code words B [128 thr] u16 (stream bits 128..143)
constexpr int QX = 14336;             // x tiles (1024-aligned)
constexpr int QWB = QCB + 256 - QLUT; // 11520: W bytes of a stage without the escape words

// TK = tokens per CTA tile (32: m64n32k16, the 17..32 instances; 64: m64n64k16, the 33..64 instances). TK 64 slots
// hold 64-row x tiles; its warpgroup half exchange and output staging reuse the warpgroup's own ring slots (wg and
// 2 + wg) after its last stage, so only the helpers' halves (GB) sit past the ring.
// STX > 0 (split rings, TK 64): the ring slots hold only the LUT + W stage block (QX bytes) and the x tiles travel in
// a separate ring of STX slots (XR); stage is uses W slot is % ST and x slot is % STX, full / empty barriers per W slot.
template <int S, int ST, int TK, int STX>
struct Lay {
  static constexpr int SLOT = STX ? QX : QX + KS * TK * 128;  // ring slot (TK 32: 22528 = 11 x 2048 B)
  static constexpr int XR = ST * SLOT;                         // STX > 0: x ring
  static constexpr int XSLOT = KS * TK * 128;
  static constexpr int HB = TK * 128;                          // one warpgroup half [TK / 8][128 thr] float4 (32: HALFB)
  static constexpr int XCH = ST * SLOT;                        // TK 32: 2 x HALFB: warpgroup half exchange
  static constexpr int OT = XCH + 2 * HALFB;                   // TK 32: 2 x 16 tokens x OROW
  static constexpr int GB = TK != 64 ? OT + 2 * 16 * OROW : XR + STX * XSLOT;   // 2 (S - 1) helper halves (owner)
  static constexpr int BAR = GB + 2 * (S - 1) * HB;
  static constexpr int TB = BAR + (2 * ST + 2) * 8;                   // q9var: the CTA's trim table (Q9VAR_TW B)
  static constexpr int TOTAL = TB + Q9VAR_TW;
};

// raw BF16 last stage (wgq template parameter XR != 0): the stage's W (64 rows x 128 k, the exact BF16 values as two
// K-major 128B-swizzled 64 x 64 tiles, one 16 KB block per CTA built in prepare after the coded stage blocks) lands in
// a 1024-aligned buffer past the layout (EXTRA bytes of shared memory) and runs as SS-wgmma
constexpr int Q32RAW_RB = 16384;
template <int S, int ST, int TK, int STX>
struct Q32RAW_LAY {
  static constexpr int OFF = (Lay<S, ST, TK, STX>::TOTAL + 1023) & ~1023;
  static constexpr int EXTRA = STX ? 0 : OFF + Q32RAW_RB - Lay<S, ST, TK, STX>::TOTAL;
};

M32B_DEVI void fence_f(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
M32B_DEVI void mma_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

M32B_DEVI void fence_f(float (&a)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
M32B_DEVI void mma_rs(float (&d)[8], const uint32_t (&a)[4], uint64_t b) {   // TK 16: m64n16k16
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

M32B_DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}

// address bits of quad code j (stream bits 9 j .. 9 j + 8) as (code << 2): compile-time word / shift
template <int J>
M32B_DEVI uint32_t qaddr(const uint32_t (&cw)[5], uint32_t sa) {
  constexpr int P = 9 * J, W = P >> 5, SH = P & 31;
  uint32_t x;
  if constexpr (SH == 0) x = cw[W] << 2;
  else if constexpr (SH + 9 <= 32) x = cw[W] >> (SH - 2);
  else x = __funnelshift_r(cw[W], cw[W + 1], SH - 2);
  return (x & 0x7FCu) | sa;   // sa is 2048-aligned
}

template <int J>
M32B_DEVI void qdec(const uint32_t (&cw)[5], uint32_t sa, uint32_t sg, uint32_t lw, uint32_t& a0, uint32_t& a1) {
  constexpr int QD = J & 7;
  const uint32_t v = lds32(qaddr<J>(cw, sa));
  const uint32_t h = v | ((sg << (7 - QD)) & 0x80808080u);
  a0 = prmt(lw, h, 0x5140u);
  a1 = prmt(lw, h, 0x7362u);
}

// one stage (KS = 2 k-blocks) of a consumer warpgroup on the q9 code; previous stage (is - 2) released at the end.
// _tune_pu: each k-block unit's 4 RS-wgmma committed as their own group right after that unit's decode (the
// 32-token instances of the K-split clusters, S > 1); otherwise both units in one group
template <int ST, int TK, int STX, bool _tune_pu = false>
M32B_DEVI void stepq(int is, uint32_t sbase, uint64_t* full, uint64_t* empty, float (&acc)[TK / 2], uint32_t (&a)[KS * 4][4],
               uint32_t (&ao)[KS * 4][4], int w4, int lane) {
  const int s = is % ST;
  mbar_wait(&full[s], (uint32_t)((is / ST) & 1));
  const uint32_t sa = sbase + s * (STX ? QX : QX + KS * TK * 128);
  const uint32_t sxb = STX ? sbase + ST * QX + (uint32_t)(is % (STX ? STX : 1)) * (KS * TK * 128) : sa + QX;
  const int t = w4 * 32 + lane;
  const uint4 ca = lds128(sa + QCA + t * 16);
  const uint32_t cb = lds16(sa + QCB + t * 2);
  const uint2 sg = lds64(sa + QSG + t * 8);
  const uint32_t cw[5] = {ca.x, ca.y, ca.z, ca.w, cb};
  {
    const uint32_t wa = sa + QL;
    const uint4 l0 = lds128(wa + ((w4 * 2 + 0) * 32 + lane) * 16);
    const uint4 l1 = lds128(wa + ((w4 * 2 + 1) * 32 + lane) * 16);
    qdec<0>(cw, sa, sg.x, l0.x, a[0][0], a[0][1]);
    qdec<1>(cw, sa, sg.x, l0.y, a[0][2], a[0][3]);
    qdec<2>(cw, sa, sg.x, l0.z, a[1][0], a[1][1]);
    qdec<3>(cw, sa, sg.x, l0.w, a[1][2], a[1][3]);
    qdec<4>(cw, sa, sg.x, l1.x, a[2][0], a[2][1]);
    qdec<5>(cw, sa, sg.x, l1.y, a[2][2], a[2][3]);
    qdec<6>(cw, sa, sg.x, l1.z, a[3][0], a[3][1]);
    qdec<7>(cw, sa, sg.x, l1.w, a[3][2], a[3][3]);
  }
  if constexpr (_tune_pu) {   // unit 0: its own commit group, issued before unit 1's decode
    static_assert(KS == 2, "two k-block units per stage");
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
    fence_f(acc);
    wg_fence();
    const uint64_t dx = desc_sw128(sxb);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma_rs(acc, a[kk], dx + 2 * kk);
    wg_commit();
  }
  {
    const uint32_t wa = sa + QL + 4096;
    const uint4 l0 = lds128(wa + ((w4 * 2 + 0) * 32 + lane) * 16);
    const uint4 l1 = lds128(wa + ((w4 * 2 + 1) * 32 + lane) * 16);
    qdec<8>(cw, sa, sg.y, l0.x, a[4][0], a[4][1]);
    qdec<9>(cw, sa, sg.y, l0.y, a[4][2], a[4][3]);
    qdec<10>(cw, sa, sg.y, l0.z, a[5][0], a[5][1]);
    qdec<11>(cw, sa, sg.y, l0.w, a[5][2], a[5][3]);
    qdec<12>(cw, sa, sg.y, l1.x, a[6][0], a[6][1]);
    qdec<13>(cw, sa, sg.y, l1.y, a[6][2], a[6][3]);
    qdec<14>(cw, sa, sg.y, l1.z, a[7][0], a[7][1]);
    qdec<15>(cw, sa, sg.y, l1.w, a[7][2], a[7][3]);
  }
  if constexpr (_tune_pu) {   // unit 1: its own commit group; wait 2: the previous stage's two groups (they read ao) are complete
#pragma unroll
    for (int i = 4; i < 8; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
    fence_f(acc);
    wg_fence();
    const uint64_t dx = desc_sw128(sxb + TK * 128);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma_rs(acc, a[4 + kk], dx + 2 * kk);
    wg_commit();
    wg_wait<2>();
  } else {
#pragma unroll
  for (int i = 0; i < KS * 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  fence_f(acc);
  wg_fence();
#pragma unroll
  for (int u = 0; u < KS; ++u) {
    const uint64_t dx = desc_sw128(sxb + u * (TK * 128));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma_rs(acc, a[4 * u + kk], dx + 2 * kk);
  }
  wg_commit();
  wg_wait<1>();
  }
  fence_f(acc);
#pragma unroll
  for (int i = 0; i < KS * 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(ao[i][j]) :: "memory");   // the group that read ao is complete
  if (is >= 2 && lane == 0) mbar_arrive(&empty[(is - 2) % ST]);
}

M32B_DEVI void q32raw_mma_ss(float (&d)[8], uint64_t a, uint64_t b) {   // m64n16k16, A and B from smem
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(a), "l"(b));
}
M32B_DEVI void q32raw_mma_ss(float (&d)[16], uint64_t a, uint64_t b) {   // m64n32k16, A and B from smem
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "l"(a), "l"(b));
}

// the raw last stage (stage is) of a consumer warpgroup: 8 SS-wgmma on the same accumulators, A = the stage's W tiles at
// ra, B = its x tiles in slot is % ST; no LUT, no decode, no A registers
template <int ST, int TK>
M32B_DEVI void q32raw_stepr(int is, uint32_t sbase, uint32_t ra, uint64_t* full, float (&acc)[TK / 2]) {
  const int s = is % ST;
  mbar_wait(&full[s], (uint32_t)((is / ST) & 1));
  const uint32_t sxb = sbase + (uint32_t)s * (QX + KS * TK * 128) + QX;
  fence_f(acc);
  wg_fence();
#pragma unroll
  for (int u = 0; u < KS; ++u) {
    const uint64_t dx = desc_sw128(sxb + u * (TK * 128));
    const uint64_t dw = desc_sw128(ra + u * (Q32RAW_RB / KS));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) q32raw_mma_ss(acc, dw + 2 * kk, dx + 2 * kk);
  }
  wg_commit();
}

// grid = NT * S CTAs; S > 1: clusters of the S K-splits of a row tile (rank S-1 = owner). 288 threads: warpgroups
// 0-1 consume alternate stages, warp 8 lane 0 produces (empty count 4 consumer warps). PRO 0: stage 0 is issued
// before the other barriers are initialised; PRO 1: all barriers first. SM 1: stage blocks grid stage-major
// ([KBH / KS][NT * S], then the owner's extra stages [..][NT]); SM > 1: the common stages grouped by SM
// consecutive CTAs ([NT * S / SM][KBH / KS][SM]), then the owner's extra stages; SM 0: per CTA
// ([NT][KB / KS]). esc4 = 4 E bytes of
// escape words per stage; a stage's W block (esc4 + QWB bytes) lands at slot + QLUT - esc4.
// x boxes: plain 2-D TMA loads WITHOUT an L2 cache hint: no line gets a raised eviction priority, so nothing is
// released in the call; the call's re-reads of x by the other CTAs can hit L2.

template <int S, int ST, int PRO, int SM, int TK, int STX, int XR = 0>
__global__ void __launch_bounds__(288, 1)
wgq(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, const uint8_t* __restrict__ lutg,
    __nv_bfloat16* __restrict__ out, int M, int N, int NT, int KB, int KBH, int esc4x, const char* __restrict__ xg) {
  static_assert(ST % 2 == 0 && ST >= 4, "alternating warpgroups need an even ring of >= 4 stages");
  const int esc4 = esc4x & 0xFFFF;   // BASE mode: the chunk's escape area (4 E); q9v mode: 4 E16 (LUT words 512 - E16 ..)
  const bool FQ = STX == 0 && ((esc4x >> 16) & 1) != 0;   // q9var: q9v reads
  const bool FQT = FQ && ((esc4x >> 17) & 1) == 0;        // q9var: trimmed escape reads after region A
  using L = Lay<S, ST, TK, STX>;
  constexpr bool CLU = S > 1;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((2048u - (smem_u32(smem_raw) & 2047u)) & 2047u);
  const uint32_t sbase = smem_u32(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* pbar = empty + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = CLU ? (int)blockIdx.x % S : 0;
  const int nt = CLU ? (int)blockIdx.x / S : (int)blockIdx.x;
  const bool owner = split == S - 1;
  const int kb0 = split * KBH;
  const int nkb = owner ? KB - kb0 : KBH;   // a multiple of KS (checked on the host)
  // XR != 0 (raw last stage; bit 0 the helpers', bit 1 the owner's; a CTA with >= 2 stages): nst counts the coded
  // stages, the raw stage is stage nst
  constexpr bool XRK = XR != 0 && STX == 0 && TK != 64;
  const bool q32raw_r = XRK && nkb >= 2 * KS && (((owner ? XR >> 1 : XR) & 1) != 0);
  const int nst = nkb / KS - (q32raw_r ? 1 : 0);
  const int nfirst = nst < ST ? nst : ST;
  const uint32_t SWQ = (uint32_t)(QWB + esc4);
  const uint32_t STB = SWQ + (uint32_t)(KS * M * 128);
  const int ncom = (S > 1 ? KBH : KB) / KS;
  // SM > 1 (stage blocks grouped by SM consecutive CTAs, [NT * S / SM][ncom][SM]): CTA b's common stage is sits
  // at chunk is * SM + grp_b, grp_b = (b / SM) SM ncom + b % SM (a constant divisor; unused for SM 0 / 1)
  constexpr unsigned GSM = SM > 1 ? (unsigned)SM : 1u;
  const int grp_b = (int)(blockIdx.x / GSM * GSM) * ncom + (int)(blockIdx.x % GSM);
  auto wsrc = [&](int is) -> const uint8_t* {
    if constexpr (SM != 0) {
      if constexpr (SM > 1) {
        if (is < ncom) return wpk + (size_t)(is * SM + grp_b) * SWQ;
      }
      if (is < ncom) return wpk + ((size_t)is * (NT * S) + blockIdx.x) * SWQ;
      return wpk + (size_t)ncom * (NT * S) * SWQ + ((size_t)(is - ncom) * NT + nt) * SWQ;
    } else {
      return wpk + ((size_t)nt * (KB / KS) + kb0 / KS + is) * SWQ;
    }
  };
  // q9var: q9v reads (FQ). A q9v-packed stage is BASE's chunk shape: [escape area FQA = 4 EA bytes][main part QWB]
  // (EA = E16 rounded up to 32 words, so chunks stay 128-B aligned). The area holds the static LUT words 512 - EA ..
  // 511 - E16 (so a whole-chunk BASE-mode read lands a complete LUT), a zero pad, then the stage's e4 escape words
  // right-aligned (coded 512 - e4 + i). q9v mode reads the main part (aligned at both ends: a misaligned 11.6-KB copy
  // costs +0.8..1.8 us per cell, a small misaligned copy is free) and the area's last eb bytes: region A (issued
  // before the CTA's trim table arrives) eb = esc4 = 4 E16, later stages eb = 16 q from the trim table (Q9VAR_TW bytes
  // at lutg + QLUT + Q9VAR_TW blockIdx.x, prepare-built from the weights only, staged in smem L::TB: in the PRO 0 /
  // STX 0 pooler / unpooler (SM 32) instances one bulk copy without an L2 hint that tid 256 issues right after
  // stage 0 on barrier pbar + 1, elsewhere loaded by warp 8's lanes while lane 0 issues region A). The LUT fill
  // covers words 0 .. 511 - E16 in q9v mode.
  auto gidx = [&](int is) -> size_t {
    if constexpr (SM != 0) {
      if constexpr (SM > 1) {
        if (is < ncom) return (size_t)(is * SM + grp_b);
      }
      if (is < ncom) return (size_t)is * (NT * S) + blockIdx.x;
      return (size_t)ncom * (NT * S) + (size_t)(is - ncom) * NT + nt;
    } else {
      return (size_t)nt * (KB / KS) + kb0 / KS + is;
    }
  };
  const uint32_t FQA = ((uint32_t)esc4 + 127u) & ~127u;
  auto wcopy = [&](int is, uint8_t* sl, uint64_t* bar, uint32_t eb, uint64_t pol) {
    if (FQ) {
      const uint8_t* ch = wpk + gidx(is) * (size_t)(QWB + FQA);
      mbar_expect_tx(bar, (uint32_t)QWB + eb + (uint32_t)(KS * M * 128));
      bulk_g2s(sl + QLUT, ch + FQA, (uint32_t)QWB, bar, pol);
      bulk_g2s(sl + QLUT - eb, ch + FQA - eb, eb, bar, pol);
    } else {
      mbar_expect_tx(bar, STB);
      bulk_g2s(sl + QLUT - esc4, wsrc(is), SWQ, bar, pol);
    }
  };
  auto fq_eb = [&](int is) -> uint32_t {
    return (FQT && is < Q9VAR_TW) ? 16u * q9var_lds8(sbase + (uint32_t)L::TB + (uint32_t)is) : (uint32_t)esc4;
  };
  if (tid == 256) {   // producer: barriers (init loops unrolled), stage 0
    if constexpr (PRO == 0) {
      mbar_init(&full[0], 1);
      mbar_init(pbar, 1);
      if constexpr (STX == 0 && SM == 32) mbar_init(pbar + 1, 1);   // the trim table's barrier (spare slot)
    } else {
#pragma unroll
      for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }
      mbar_init(pbar, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (CLU) {
      // q32bp_bf(S, TK): the helpers' halves arrive as BF16 pairs (half of the FP32 halves' bytes)
      if (owner) mbar_expect_tx(pbar, (uint32_t)((q32bp_bf(S, TK) ? 1 : 2) * (S - 1) * L::HB));   // armed before the cluster barrier
    }
    const uint64_t pw = pol_first();
    if constexpr (PRO == 0) {
      wcopy(0, smem, &full[0], (uint32_t)esc4, pw);
#pragma unroll
      for (int u = 0; u < KS; ++u) tma_2d(smem + (STX ? L::XR : QX) + u * (TK * 128), &tmx, (kb0 + u) * 64, 0, &full[0]);
      if constexpr (STX == 0 && SM == 32) {   // q9var: the CTA's trim table (unhinted) right after stage 0
        if (FQT) {
          mbar_expect_tx(pbar + 1, (uint32_t)Q9VAR_TW);
          bulk_g2s_nh(smem + L::TB, lutg + QLUT + Q9VAR_TW * blockIdx.x, (uint32_t)Q9VAR_TW, pbar + 1);
        }
      }
#pragma unroll
      for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 4);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  __syncthreads();
  if constexpr (CLU) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr (PRO == 0 && STX == 0) {   // the rest of the first ring right after the barrier
    if (tid == 256) {
      const uint64_t pw = pol_first();
#pragma unroll 1
      for (int is = 1; is < nfirst; ++is) {
        wcopy(is, smem + is * L::SLOT, &full[is], (uint32_t)esc4, pw);
#pragma unroll
        for (int u = 0; u < KS; ++u)
          tma_2d(smem + is * L::SLOT + QX + u * (TK * 128), &tmx, (kb0 + is * KS + u) * 64, 0, &full[is]);
      }
    }
  }
  if (warp == 8) {
    uint32_t fq_tv = 0;   // q9var: this lane's 4 trim-table bytes (in flight while lane 0 issues region A)
    if (!(PRO == 0 && STX == 0 && SM == 32) && FQT && lane < Q9VAR_TW / 4)
      asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(fq_tv) : "l"(lutg + QLUT + Q9VAR_TW * blockIdx.x + 4 * lane));
    if (lane == 0) {
      const uint64_t pw = pol_first();
      if constexpr (STX == 0) {
#pragma unroll 1
        for (int is = (PRO == 0 ? nfirst : 0); is < nfirst; ++is) {
          wcopy(is, smem + is * L::SLOT, &full[is], (uint32_t)esc4, pw);
#pragma unroll
          for (int u = 0; u < KS; ++u)
            tma_2d(smem + is * L::SLOT + QX + u * (TK * 128), &tmx, (kb0 + is * KS + u) * 64, 0, &full[is]);
        }
      } else {
        // split rings: first W blocks of stages 0..ST-1 (each arms its stage's full barrier with the W + x bytes) and
        // x tiles of stages 0..STX-1; then, once stage g is released (its W slot and its x slot are free), x of
        // stage g + STX (whose full barrier W(g + STX) armed earlier) and W of stage g + ST
        const int nfx = nst < STX ? nst : STX;
#pragma unroll 1
        for (int is = (PRO == 0 ? 1 : 0); is < nfirst; ++is) {
          mbar_expect_tx(&full[is], STB);
          bulk_g2s(smem + is * L::SLOT + QLUT - esc4, wsrc(is), SWQ, &full[is], pw);
          if (is < nfx) {
#pragma unroll
            for (int u = 0; u < KS; ++u)
              tma_2d(smem + L::XR + is * L::XSLOT + u * (TK * 128), &tmx, (kb0 + is * KS + u) * 64, 0, &full[is]);
          }
        }
#pragma unroll 1
        for (int g = 0; g + STX < nst; ++g) {
          mbar_wait(&empty[g % ST], (uint32_t)((g / ST) & 1));
          const int jx = g + STX;
#pragma unroll
          for (int u = 0; u < KS; ++u)
            tma_2d(smem + L::XR + (jx % STX) * L::XSLOT + u * (TK * 128), &tmx, (kb0 + jx * KS + u) * 64, 0,
                   &full[jx % ST]);
          const int jw = g + ST;
          if (jw < nst) {
            const int s = jw % ST;
            mbar_expect_tx(&full[s], STB);
            bulk_g2s(smem + s * L::SLOT + QLUT - esc4, wsrc(jw), SWQ, &full[s], pw);
          }
        }
      }
    }
    if constexpr (STX == 0) {
      __syncwarp();
      if (!(PRO == 0 && SM == 32) && FQT && lane < Q9VAR_TW / 4)
        q9var_sts32(sbase + (uint32_t)L::TB + 4u * (uint32_t)lane, fq_tv);
      __syncwarp();
      if (lane == 0) {
        const uint64_t pw = pol_first();
        if constexpr (PRO == 0 && SM == 32) {
          if (FQT) mbar_wait(pbar + 1, 0);   // the trim table landed
        }
#pragma unroll 1
        for (int is = nfirst; is < nst; ++is) {
          const int s = is % ST;
          const uint32_t eb = fq_eb(is);
          mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
          wcopy(is, smem + s * L::SLOT, &full[s], eb, pw);
#pragma unroll
          for (int u = 0; u < KS; ++u)
            tma_2d(smem + s * L::SLOT + QX + u * (TK * 128), &tmx, (kb0 + is * KS + u) * 64, 0, &full[s]);
        }
        if constexpr (XRK) {
          if (q32raw_r) {   // the raw stage (stage nst): its 16 KB W block (blockIdx order, after the coded blocks)
            const int s = nst % ST;
            if (nst >= ST) mbar_wait(&empty[s], (uint32_t)(((nst / ST) - 1) & 1));
            mbar_expect_tx(&full[s], (uint32_t)Q32RAW_RB + (uint32_t)(KS * M * 128));
            bulk_g2s(smem + Q32RAW_LAY<S, ST, TK, STX>::OFF, wpk + (size_t)NT * (KB / KS) * (size_t)(FQ ? QWB + FQA : SWQ)
                     + (size_t)blockIdx.x * Q32RAW_RB, (uint32_t)Q32RAW_RB, &full[s], pw);
#pragma unroll
            for (int u = 0; u < KS; ++u)
              tma_2d(smem + s * L::SLOT + QX + u * (TK * 128), &tmx, (kb0 + nst * KS + u) * 64, 0, &full[s]);
          }
        }
      }
    }
    return;
  }
  // consumers: warpgroup wg takes stages wg, wg + 2, ... (slots s % 2 == wg: it fills their static LUT first);
  // wg is warp-uniform by construction, so the slot / descriptor arithmetic on it is warp-uniform too
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), t = tid & 127, w4 = t >> 5;
  {
    const int n16 = (QLUT - esc4) >> 4;
    if (t < n16) {
      uint4 v;
      asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(lutg + 16 * t));
#pragma unroll
      for (int s = 0; s < ST; s += 2)
        *reinterpret_cast<uint4*>(smem + (s + wg) * L::SLOT + 16 * t) = v;
    }
    bar_sync(5 + wg, 128);
  }
  float acc[TK / 2];
#pragma unroll
  for (int i = 0; i < TK / 2; ++i) acc[i] = 0.f;
  uint32_t A0[KS * 4][4], A1[KS * 4][4];
#pragma unroll
  for (int i = 0; i < KS * 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) { A0[i][j] = 0u; A1[i][j] = 0u; }
  int is = wg;
#pragma unroll 1
  for (; is + 2 < nst; is += 4) {
    stepq<ST, TK, STX, (TK == 32 && S > 1)>(is, sbase, full, empty, acc, A0, A1, w4, lane);
    stepq<ST, TK, STX, (TK == 32 && S > 1)>(is + 2, sbase, full, empty, acc, A1, A0, w4, lane);
  }
  if (is < nst) stepq<ST, TK, STX, (TK == 32 && S > 1)>(is, sbase, full, empty, acc, A0, A1, w4, lane);
  if constexpr (XRK) {   // the raw stage (stage nst) on its warpgroup
    if (q32raw_r && (nst & 1) == wg)
      q32raw_stepr<ST, TK>(nst, sbase, sbase + (uint32_t)Q32RAW_LAY<S, ST, TK, STX>::OFF, full, acc);
  }
  wg_wait<0>();
  fence_f(acc);
  if constexpr (TK == 64) {
    // warpgroup halves: WG0 finalizes tokens 0..31 (acc[0..15]), WG1 tokens 32..63 (acc[16..31]); each warpgroup
    // writes the half it hands over into its own slot wg (its stages are all consumed, nothing refills them) and
    // stages its output rows in its own slot 2 + wg
    float v[16];
    {
      float4* XW = reinterpret_cast<float4*>(smem + wg * L::SLOT);
      if (wg == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) XW[q * 128 + t] = make_float4(acc[16 + 4 * q], acc[17 + 4 * q], acc[18 + 4 * q], acc[19 + 4 * q]);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = acc[i];
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) XW[q * 128 + t] = make_float4(acc[4 * q], acc[1 + 4 * q], acc[2 + 4 * q], acc[3 + 4 * q]);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = acc[16 + i];
      }
    }
    bar_sync(1, 256);
    {
      const float4* XH = reinterpret_cast<const float4*>(smem + (1 - wg) * L::SLOT);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 p = XH[q * 128 + t];
        v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
      }
    }
    if constexpr (CLU) {
      if (!owner) {   // helper: push the FP32 half into the owner's GB slot 2 split + wg (DSMEM), completing its pbar
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        const uint32_t la = smem_u32(smem + L::GB + (2 * split + wg) * L::HB) + (uint32_t)t * 16u;
        const uint32_t ra = mapa(la, (uint32_t)(S - 1));
        const uint32_t rb = mapa(smem_u32(pbar), (uint32_t)(S - 1));
#pragma unroll
        for (int q = 0; q < 4; ++q) st_async4(ra + 2048u * q, v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3], rb);
        return;
      }
      mbar_wait(pbar, 0);
#pragma unroll
      for (int h = 0; h < S - 1; ++h) {
        const float4* P = reinterpret_cast<const float4*>(smem + L::GB + (2 * h + wg) * L::HB);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 p = P[q * 128 + t];
          v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
        }
      }
    }
    uint8_t* OT = smem + (2 + wg) * L::SLOT;
    {
      const int mi = lane >> 3, rr = lane & 7;
      const int jj = mi >> 1, hh = mi & 1;
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const uint32_t addr = smem_u32(OT + (16 * g2 + 8 * jj + rr) * OROW + (16 * w4 + 8 * hh) * 2);
        const uint32_t r0 = pack_bf2(v[8 * g2 + 0], v[8 * g2 + 1]);
        const uint32_t r1 = pack_bf2(v[8 * g2 + 2], v[8 * g2 + 3]);
        const uint32_t r2 = pack_bf2(v[8 * g2 + 4], v[8 * g2 + 5]);
        const uint32_t r3 = pack_bf2(v[8 * g2 + 6], v[8 * g2 + 7]);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
      }
    }
    bar_sync(2 + wg, 128);
#pragma unroll
    for (int g2 = 0; g2 < 2; ++g2) {
      const int r = 16 * g2 + (t >> 3), c = t & 7;
      const int tok = 32 * wg + r;
      if (tok < M) {
        const uint4 val = *reinterpret_cast<const uint4*>(OT + r * OROW + c * 16);
        *reinterpret_cast<uint4*>(out + (size_t)tok * N + nt * 64 + c * 8) = val;
      }
    }
  } else if constexpr (TK == 16 && S < 3) {
  // TK 16 (m <= 16): one finalizing warpgroup: WG1 hands its 8 FP32 sums (acc[0..3] tokens 0..7, acc[4..7] tokens
  // 8..15) to WG0 through XC and exits; WG0 adds them (the same FP32 sums as the halves form: a + b == b + a) and
  // finalizes all 16 tokens
  float4* XC = reinterpret_cast<float4*>(smem + L::XCH);
  if (wg == 1) {
#pragma unroll
    for (int q = 0; q < 2; ++q) XC[q * 128 + t] = make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]);
  }
  bar_sync(1, 256);
  if (wg == 1) return;
  float v[8];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const float4 p = XC[q * 128 + t];
    v[4 * q] = acc[4 * q] + p.x; v[4 * q + 1] = acc[4 * q + 1] + p.y;
    v[4 * q + 2] = acc[4 * q + 2] + p.z; v[4 * q + 3] = acc[4 * q + 3] + p.w;
  }
  if constexpr (CLU) {
    if (!owner) {   // helper: the FP32 tile into the owner's GB slots 2 split, 2 split + 1 (DSMEM), completing its pbar
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      const uint32_t la = smem_u32(smem + L::GB + (2 * split) * L::HB) + (uint32_t)t * 16u;
      const uint32_t ra = mapa(la, (uint32_t)(S - 1));
      const uint32_t rb = mapa(smem_u32(pbar), (uint32_t)(S - 1));
      st_async4(ra, v[0], v[1], v[2], v[3], rb);
      st_async4(ra + (uint32_t)L::HB, v[4], v[5], v[6], v[7], rb);
      return;
    }
    mbar_wait(pbar, 0);
#pragma unroll
    for (int h = 0; h < S - 1; ++h) {
      const float4* P = reinterpret_cast<const float4*>(smem + L::GB + (2 * h) * L::HB);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float4 p = P[q * 128 + t];
        v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
      }
    }
  }
  uint8_t* OT = smem + L::OT;
  {
    const int mi = lane >> 3, rr = lane & 7;
    const int jj = mi >> 1, hh = mi & 1;
    const uint32_t addr = smem_u32(OT + (8 * jj + rr) * OROW + (16 * w4 + 8 * hh) * 2);
    const uint32_t r0 = pack_bf2(v[0], v[1]);
    const uint32_t r1 = pack_bf2(v[2], v[3]);
    const uint32_t r2 = pack_bf2(v[4], v[5]);
    const uint32_t r3 = pack_bf2(v[6], v[7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
  bar_sync(2, 128);
  {
    const int r = t >> 3, c = t & 7;
    if (r < M) {
      const uint4 val = *reinterpret_cast<const uint4*>(OT + r * OROW + c * 16);
      *reinterpret_cast<uint4*>(out + (size_t)r * N + nt * 64 + c * 8) = val;
    }
  }
  } else if constexpr (TK == 16) {
  // TK 16 (m <= 16): warpgroup halves: WG0 finalizes tokens 0..7 (acc[0..3]), WG1 tokens 8..15 (acc[4..7])
  float4* XC = reinterpret_cast<float4*>(smem + L::XCH);
  float v[4];
  if (wg == 0) {
    XC[t] = make_float4(acc[4], acc[5], acc[6], acc[7]);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = acc[i];
  } else {
    XC[128 + t] = make_float4(acc[0], acc[1], acc[2], acc[3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = acc[4 + i];
  }
  bar_sync(1, 256);
  {
    const float4 p = XC[(1 - wg) * 128 + t];
    v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
  }
  if constexpr (CLU) {
    if (!owner) {   // helper: push the FP32 half into the owner's GB slot 2 split + wg (DSMEM), completing its pbar
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      const uint32_t la = smem_u32(smem + L::GB + (2 * split + wg) * L::HB) + (uint32_t)t * 16u;
      const uint32_t ra = mapa(la, (uint32_t)(S - 1));
      const uint32_t rb = mapa(smem_u32(pbar), (uint32_t)(S - 1));
      st_async4(ra, v[0], v[1], v[2], v[3], rb);
      return;
    }
    mbar_wait(pbar, 0);
#pragma unroll
    for (int h = 0; h < S - 1; ++h) {
      const float4 p = reinterpret_cast<const float4*>(smem + L::GB + (2 * h + wg) * L::HB)[t];
      v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
  }
  uint8_t* OT = smem + L::OT + wg * (16 * OROW);
  {
    const int hh = (lane >> 3) & 1, rr = lane & 7;
    const uint32_t addr = smem_u32(OT + rr * OROW + (16 * w4 + 8 * hh) * 2);
    const uint32_t r0 = pack_bf2(v[0], v[1]);
    const uint32_t r1 = pack_bf2(v[2], v[3]);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 :: "r"(addr), "r"(r0), "r"(r1) : "memory");
  }
  bar_sync(2 + wg, 128);
  if (t < 64) {
    const int r = t >> 3, c = t & 7;
    const int tok = 8 * wg + r;
    if (tok < M) {
      const uint4 val = *reinterpret_cast<const uint4*>(OT + r * OROW + c * 16);
      *reinterpret_cast<uint4*>(out + (size_t)tok * N + nt * 64 + c * 8) = val;
    }
  }
  } else {
  // warpgroup halves: WG0 finalizes tokens 0..15 (acc[0..7]), WG1 tokens 16..31 (acc[8..15])
  float4* XC = reinterpret_cast<float4*>(smem + L::XCH);
  float v[8];
  if (wg == 0) {
#pragma unroll
    for (int q = 0; q < 2; ++q) XC[(0 * 2 + q) * 128 + t] = make_float4(acc[8 + 4 * q], acc[9 + 4 * q], acc[10 + 4 * q], acc[11 + 4 * q]);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = acc[i];
  } else {
#pragma unroll
    for (int q = 0; q < 2; ++q) XC[(1 * 2 + q) * 128 + t] = make_float4(acc[4 * q], acc[1 + 4 * q], acc[2 + 4 * q], acc[3 + 4 * q]);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = acc[8 + i];
  }
  bar_sync(1, 256);
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const float4 p = XC[((1 - wg) * 2 + q) * 128 + t];
    v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
  }
  if constexpr (CLU) {
    if (!owner) {   // helper: push its half into the owner's GB slot 2 split + wg (DSMEM), completing its pbar:
      // as BF16 pairs where q32bp_bf(S, TK) (one 16-B st.async per thread, the first half of the slot), else FP32
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      const uint32_t la = smem_u32(smem + L::GB + (2 * split + wg) * HALFB) + (uint32_t)t * 16u;
      const uint32_t ra = mapa(la, (uint32_t)(S - 1));
      const uint32_t rb = mapa(smem_u32(pbar), (uint32_t)(S - 1));
      if constexpr (q32bp_bf(S, TK)) {
        q32bp_st4(ra, pack_bf2(v[0], v[1]), pack_bf2(v[2], v[3]), pack_bf2(v[4], v[5]), pack_bf2(v[6], v[7]), rb);
      } else {
        st_async4(ra, v[0], v[1], v[2], v[3], rb);
        st_async4(ra + 2048u, v[4], v[5], v[6], v[7], rb);
      }
      return;
    }
    mbar_wait(pbar, 0);
#pragma unroll
    for (int h = 0; h < S - 1; ++h) {
      if constexpr (q32bp_bf(S, TK)) {   // each helper's BF16 half, widened to FP32, added in order
        q32bp_add8(v, *reinterpret_cast<const uint4*>(smem + L::GB + (2 * h + wg) * HALFB + t * 16));
      } else {
        const float4* P = reinterpret_cast<const float4*>(smem + L::GB + (2 * h + wg) * HALFB);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float4 p = P[q * 128 + t];
          v[4 * q] += p.x; v[4 * q + 1] += p.y; v[4 * q + 2] += p.z; v[4 * q + 3] += p.w;
        }
      }
    }
  }
  uint8_t* OT = smem + L::OT + wg * (16 * OROW);
  {
    const int mi = lane >> 3, rr = lane & 7;
    const int jj = mi >> 1, hh = mi & 1;
    const uint32_t addr = smem_u32(OT + (8 * jj + rr) * OROW + (16 * w4 + 8 * hh) * 2);
    const uint32_t r0 = pack_bf2(v[0], v[1]);
    const uint32_t r1 = pack_bf2(v[2], v[3]);
    const uint32_t r2 = pack_bf2(v[4], v[5]);
    const uint32_t r3 = pack_bf2(v[6], v[7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
  bar_sync(2 + wg, 128);
  {
    const int r = t >> 3, c = t & 7;
    const int tok = 16 * wg + r;
    if (tok < M) {
      const uint4 val = *reinterpret_cast<const uint4*>(OT + r * OROW + c * 16);
      *reinterpret_cast<uint4*>(out + (size_t)tok * N + nt * 64 + c * 8) = val;
    }
  }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

template <int S, int ST, int NTK, int STX, int XR = 0>
static int smem_bytes() { return Lay<S, ST, NTK, STX>::TOTAL + 2048 + (XR ? Q32RAW_LAY<S, ST, NTK, STX>::EXTRA : 0); }

template <int S, int ST, int PRO, int SM, int NTK, int STX, int XR = 0>
static int launch_t(const CUtensorMap& map, const void* wpk, const void* tbl, void* out, int M, int N, int K, int KBH,
                    uint32_t base4, cudaStream_t st, const char* xg) {
  const int smem = smem_bytes<S, ST, NTK, STX, XR>();
  const int NT = N / 64, KB = K / 64;
  if (M > NTK) return -6;
  if (S == 1) KBH = KB;
  const int nown = KB - (S - 1) * KBH;
  if (KBH < 1 || nown < 1 || NT * S > 132) return -5;
  if ((S > 1 && KBH % KS) || nown % KS) return -8;
  auto k = wgq<S, ST, PRO, SM, NTK, STX, XR>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  const uint8_t* W = reinterpret_cast<const uint8_t*>(wpk);
  const uint8_t* T = reinterpret_cast<const uint8_t*>(tbl);
  __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out);
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(NT * S));
    cfg.blockDim = dim3(288);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, map, W, T, O, M, N, NT, KB, KBH, (int)base4, xg);
    return e == cudaSuccess ? 0 : (int)e;
  } else {
    k<<<NT, 288, smem, st>>>(map, W, T, O, M, N, NT, KB, KBH, (int)base4, xg);
    return (int)cudaGetLastError();
  }
}

template <int S, int ST, int PRO, int SM, int NTK, int STX, int XR = 0>
static int resident_t() {   // S = 1: CTAs per SM; S > 1: 1000 + co-resident clusters of S CTAs
  const int smem = smem_bytes<S, ST, NTK, STX, XR>();
  auto k = wgq<S, ST, PRO, SM, NTK, STX, XR>;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
  if constexpr (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(132u / S * S);
    cfg.blockDim = dim3(288);
    cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int nc = 0;
    if (cudaOccupancyMaxActiveClusters(&nc, k, &cfg) != cudaSuccess) return -4;
    return 1000 + nc;
  } else {
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 288, smem) != cudaSuccess) return -4;
    return nb;
  }
}

#define M32B_IDS(X) @IDS@

int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int KBH, int64_t base4,
           int64_t stream) {
  if (get_encode()) return -1;
  if (N % 64 || K % 64 || M < 1 || M > 64) return -4;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)M};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const void* W = reinterpret_cast<const void*>(wpk);
  const void* T = reinterpret_cast<const void*>(tbl);
  void* O = reinterpret_cast<void*>(out);
  switch (id) {
#define M32B_CASE(ID, S, ST, PRO, SM, NTK, STX) case ID: return launch_t<S, ST, PRO, SM, NTK, STX>(map, W, T, O, M, N, K, KBH, (uint32_t)base4, st, reinterpret_cast<const char*>(x));
    M32B_IDS(M32B_CASE)
#undef M32B_CASE
#define M32B_XIDS(X) @XIDS@   // raw last-stage instances (id, S, ST, PRO, SM, NTK, STX, XR)
#define M32B_XCASE(ID, S, ST, PRO, SM, NTK, STX, XR) case ID: return launch_t<S, ST, PRO, SM, NTK, STX, XR>(map, W, T, O, M, N, K, KBH, (uint32_t)base4, st, reinterpret_cast<const char*>(x));
    M32B_XIDS(M32B_XCASE)
#undef M32B_XCASE
    default: return -2;
  }
}

int resident(int id) {
  switch (id) {
#define M32B_RES(ID, S, ST, PRO, SM, NTK, STX) case ID: return resident_t<S, ST, PRO, SM, NTK, STX>();
    M32B_IDS(M32B_RES)
#undef M32B_RES
#define M32B_XRES(ID, S, ST, PRO, SM, NTK, STX, XR) case ID: return resident_t<S, ST, PRO, SM, NTK, STX, XR>();
    M32B_XIDS(M32B_XRES)
#undef M32B_XRES
    default: return -2;
  }
}
}  // namespace quad32
'''

_QUAD32_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace quad32 {
int launch(int id, int64_t x, int64_t wpk, int64_t tbl, int64_t out, int M, int N, int K, int KBH, int64_t base4,
           int64_t stream);
int resident(int id);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &quad32::launch, "block quad32: swap-AB wgmma m64n32k16 stream on the 9-bit quad weight code");
  m.def("resident", &quad32::resident, "block quad32: CTAs per SM (S = 1) or 1000 + co-resident clusters (S > 1)");
}
'''

# routing table (narrow a layer's range here with a one-line edit; _quad32_run returns None outside it and outside the
# cells checked in _quad32_finish). The kernels serve any 1 <= m <= 64 (32-token instances up to m 32, 64-token
# instances above); the dispatch hooks call _quad32_run at 17 <= m <= 32 (block quad32's) and 33 <= m <= 64 (block
# bigm's).
_QUAD32_ROUTE = {"qkv_gate": (9, 64), "o": (17, 64), "pooler": (16, 64), "unpooler": (9, 64)}   # m <= 16: tk16
# instance id -> (S K-splits per row tile, ring stages of 2 k-blocks, prologue order, W stage-block layout (1: grid
# stage-major; G > 1: the common stages of G consecutive CTAs stored together), tokens per tile, x ring stages (0: x
# in the W ring's slots)): qkv_gate (3, 8, 0, 1, 32, 0), pooler (2, 8, 0, 32, 32, 0), unpooler (1, 8, 0, 32, 32, 0),
# o (1, 8, 0, 1, 32, 0); m 33..64 the same S / KBH / layout on 64-token tiles with separate x rings (same packed stage
# blocks). Every instance of a layer has the same layout (one pack per layer).
_QUAD32_INST = {1: (3, 8, 0, 1, 32, 0), 2: (2, 8, 0, 32, 32, 0), 3: (1, 8, 0, 1, 32, 0),
                4: (3, 8, 0, 1, 64, 5), 5: (2, 8, 0, 32, 64, 6), 6: (1, 8, 0, 1, 64, 6),
                7: (2, 8, 0, 32, 16, 0), 8: (1, 8, 0, 32, 16, 0), 9: (3, 8, 0, 1, 16, 0),
                10: (1, 8, 0, 32, 32, 0), 11: (1, 8, 0, 32, 64, 6)}   # 7 / 8: block tk16 (TK16, m <= 16)
_QUAD32_PLAN = {"qkv_gate": (1, 42), "pooler": (2, 62), "unpooler": (10, 0), "o": (3, 0)}   # layer -> (id, KBH)
_QUAD32_PLAN64 = {"qkv_gate": (4, 42), "pooler": (5, 62), "unpooler": (11, 0), "o": (6, 0)}   # m 33..64
_QUAD32_NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
_QUAD32_MAX_ESC = 128   # escape words per stage: a matrix whose stages need more keeps the default path
# m 9..16 cells of these layers that block quad16 did not route (its code refused the weights, or its check / build
# failed) run on this block's 32-token instances, checked in _quad32_finish like every other cell
_QUAD32_Q16FB = {"pooler": (9, 16), "unpooler": (9, 16)}
_quad32_EXT = None


def _quad32_build():
    global _quad32_EXT
    from torch.utils.cpp_extension import CUDA_HOME
    t0 = time.perf_counter()
    inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
    ids = " ".join(f"X({i}, {s}, {t}, {p}, {sm}, {nk}, {sx})" for i, (s, t, p, sm, nk, sx) in sorted(_QUAD32_INST.items()))
    _quad32_EXT = load_inline(name="proj_quad32", cpp_sources=[_QUAD32_CPP],
                              cuda_sources=[_QUAD32_CU.replace("@IDS@", ids).replace("@XIDS@", _q32raw_xids())],
                              extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                              extra_include_paths=[inc], no_implicit_headers=True, verbose=False)
    return time.perf_counter() - t0


def _quad32_qv(x, nt, kb):
    """[N, K] -> [nt, kb, 128 threads (w, g, t), 8 quads (half, kk2, hk), 4 elements (h, e)]: row = 64 nt + 16 w + 8 h
    + g, k = 64 kb + 32 half + 16 kk2 + 8 hk + 2 t + e (the RS-wgmma A-fragment order of block m32b)."""
    return x.view(nt, 4, 2, 8, kb, 2, 2, 2, 4, 2).permute(0, 4, 1, 3, 8, 5, 6, 7, 2, 9).reshape(nt, kb, 128, 8, 4)


def _quad32_pack_q9(w, cap=None, q9var=False):
    """w [N, K] bf16 -> lossless quad code: stage blocks [N / 64][K / 128] of 4 E + 11520 bytes (E escape words, the
    two units' low-byte planes in block m32b's L order, the sign words [128 thr][2] u32 (byte j bit qd = sign of
    element j of quad qd), the code stream [128 thr] 16 B + 2 B (code j = 8 u + qd at bits 9 j)) and the 2048-byte
    static LUT (words 0..R-1 = the R = 512 - E most frequent quads of e[7:1] values [hi7 e0 | hi7 e1 << 8 | ..]).
    E = 32, 64, 96 or 128, the smallest that fits (stage blocks stay 128-byte aligned). Checked exactly from the
    packed bytes: the decode of every stage block reproduces every bit of w. None on any failure or more than the
    cap's escapes in a stage."""
    cap = _QUAD32_MAX_ESC if cap is None else cap
    N, K = w.shape
    if N % 64 or K % 128:
        return None
    nt, kb = N // 64, K // 64
    ns = nt * (kb // 2)
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    H = _quad32_qv((bits >> 8) & 0x7F, nt, kb)
    key = H[..., 0] | (H[..., 1] << 7) | (H[..., 2] << 14) | (H[..., 3] << 21)
    del H
    uq, inv, cnt = torch.unique(key.reshape(-1), return_inverse=True, return_counts=True)
    del key
    order_uq = torch.argsort(cnt, descending=True, stable=True)
    rank_of = torch.empty_like(cnt)
    rank_of[order_uq] = torch.arange(cnt.numel(), device=dev)
    rank = rank_of[inv].view(nt, kb // 2, 2, 128, 8).permute(0, 1, 3, 2, 4).reshape(ns, 2048)   # stage order (thr, u, qd)
    E = None
    for e_try in (range(4, 129, 4) if q9var else (32, 64, 96, 128)):   # q9var: E16 (4-word steps, >= 4 read per stage)
        es = (rank >= 512 - e_try).sum(1)
        if e_try <= cap and int(((((es + 3) // 4) * 4).clamp(min=4) if q9var else es).max().item()) <= e_try:
            E = e_try
            break
    if E is None:
        return None
    R = 512 - E
    esc = rank >= R
    slot = torch.cumsum(esc.to(torch.int32), dim=1) - 1
    EA = (E + 31) // 32 * 32 if q9var else E   # q9var: escape area of a 128-B aligned chunk
    e4 = (((esc.sum(1) + 3) // 4) * 4).clamp(min=4) if q9var else torch.full((ns,), E, device=dev)   # escape words read
    code = torch.where(esc, (512 - e4).view(ns, 1) + slot, rank).to(torch.int64).view(ns, 128, 16)   # j = 8 u + qd
    uqw = (uq & 0x7F) | (((uq >> 7) & 0x7F) << 8) | (((uq >> 14) & 0x7F) << 16) | (((uq >> 21) & 0x7F) << 24)
    lut = torch.zeros(512, dtype=torch.int64, device=dev)
    nr = min(R, uq.numel())
    lut[:nr] = uqw[order_uq[:nr]].to(torch.int64)
    qw = uqw[inv].view(nt, kb // 2, 2, 128, 8).permute(0, 1, 3, 2, 4).reshape(ns, 2048).to(torch.int64)
    escw = torch.zeros((ns, EA), dtype=torch.int64, device=dev)
    if EA > E:   # q9var: static LUT words 512 - EA .. R - 1 in every chunk (a whole-chunk read lands a full LUT)
        escw[:, :EA - E] = lut[512 - EA:R].view(1, EA - E)
    si, ji = torch.nonzero(esc, as_tuple=True)
    escw[si, (EA - e4[si]) + slot[si, ji].long()] = qw[si, ji]   # escapes right-aligned in the area
    del qw, inv, rank, slot
    SG = _quad32_qv((bits >> 15) & 1, nt, kb)
    sgb = (SG.permute(0, 1, 2, 4, 3) << torch.arange(8, device=dev).view(1, 1, 1, 1, 8)).sum(-1)
    sgb = sgb.view(nt, kb // 2, 2, 128, 4).permute(0, 1, 3, 2, 4).reshape(ns, 1024).to(torch.uint8)
    del SG
    Lp = (bits & 0xFF).view(nt, 4, 2, 8, kb, 2, 2, 2, 4, 2).permute(0, 4, 1, 5, 3, 8, 6, 7, 2, 9).reshape(ns, 8192)
    words = torch.zeros((ns, 128, 5), dtype=torch.int64, device=dev)
    for j in range(16):
        p = 9 * j
        wi, sh = p >> 5, p & 31
        words[:, :, wi] |= (code[:, :, j] << sh) & 0xFFFFFFFF
        if sh + 9 > 32:
            words[:, :, wi + 1] |= code[:, :, j] >> (32 - sh)

    def le(x, nb):
        return torch.stack([((x >> (8 * i)) & 0xFF) for i in range(nb)], dim=-1).to(torch.uint8)
    blk = torch.cat([le(escw, 4).reshape(ns, 4 * EA), Lp.to(torch.uint8), sgb, le(words[:, :, :4], 4).reshape(ns, 2048),
                     le(words[:, :, 4], 2).reshape(ns, 256)], dim=1).contiguous()
    del words, Lp, sgb, escw, code
    lutb = le(lut, 4).reshape(2048).contiguous()
    # ---- exact check: decode every stage block back from its bytes and compare all bits of w
    B = blk.to(torch.int64)
    o = 4 * EA
    ew = (B[:, 0:o].view(ns, EA, 4) << torch.tensor([0, 8, 16, 24], device=dev)).sum(-1)
    sgv = B[:, o + 8192:o + 9216].view(ns, 128, 2, 4)
    st18 = torch.cat([B[:, o + 9216:o + 11264].view(ns, 128, 16), B[:, o + 11264:o + 11520].view(ns, 128, 2)], dim=2)
    dc = []
    for j in range(16):
        p = 9 * j
        by, bi = p >> 3, p & 7
        v = st18[:, :, by] | (st18[:, :, by + 1] << 8)
        if by + 2 < 18:
            v = v | (st18[:, :, by + 2] << 16)
        dc.append((v >> bi) & 0x1FF)
    dc = torch.stack(dc, dim=2).view(ns, 2048)
    ok = bool((dc < 512).all().item())
    ok = ok and not bool(((dc >= R) & (dc < (512 - e4).view(ns, 1))).any().item())   # q9var: never a stale LUT word
    regw = torch.gather(lut.view(1, 512).expand(ns, 512), 1, dc.clamp(max=511))
    escv = torch.gather(ew, 1, (dc - (512 - EA)).clamp(min=0, max=EA - 1))
    sbit = torch.stack([(sgv >> q) & 1 for q in range(8)], dim=-1)                         # [stage, thr, u, elem, qd]
    sbit = sbit.permute(0, 1, 2, 4, 3).reshape(ns, 128, 16, 4)
    Lq = B[:, o:o + 8192].view(ns, 2, 4, 2, 8, 4, 2, 2, 2, 2).permute(0, 2, 4, 5, 1, 3, 6, 7, 8, 9).reshape(ns, 128, 16, 4)
    ref = _quad32_qv(bits, nt, kb).view(nt, kb // 2, 2, 128, 8, 4).permute(0, 1, 3, 2, 4, 5).reshape(ns, 128, 16, 4)
    for lim in ((R, 512 - EA) if q9var else (R,)):   # q9var: trimmed / whole-area reads (LUT fill to R) and whole chunks
        qword = torch.where(dc < lim, regw, escv).view(ns, 128, 16)
        hb = torch.stack([(qword >> (8 * i)) & 0xFF for i in range(4)], dim=-1)           # [stage, thr, j, elem]
        ok = ok and bool((hb < 128).all().item())
        ok = ok and torch.equal((((sbit << 7) | hb) << 8) | Lq, ref.to(torch.int64))
        del qword, hb
    del regw, escv, dc, sbit, Lq, B, ref
    if not ok:
        return None
    # columns of escaped quads (probe-row targets for the check in _quad32_finish)
    ecols = None
    if si.numel():
        jj = ji[:4096]
        thr, u, qd = jj // 16, (jj // 8) % 2, jj % 8
        half, kk2, hk, t = qd // 4, (qd // 2) % 2, qd % 2, thr % 4
        kbi = (si[:4096] % (kb // 2)) * 2 + u
        ecols = torch.unique(kbi * 64 + half * 32 + kk2 * 16 + hk * 8 + t * 2)[:256]
    return {"blk": blk, "lut": lutb, "esc4": 4 * E, "E": E, "R": R, "n_esc": int(si.numel()), "nt": nt, "kb": kb,
            "swq": 11520 + 4 * EA, "ecols": ecols, "area": 4 * EA, "e4": e4}


def _quad32_stage_order(NT, KB, S, KBH, dev, G=0):
    """stage blocks [NT][KB / 2] -> the kernel's SM 1 order (grid stage-major: [KBH / 2][NT * S], then the owner's
    extra stages [..][NT]); G > 1 (an SM = G instance): the common part grouped by G consecutive CTAs,
    [NT * S / G][KBH / 2][G]; None unless it is a permutation."""
    nst = KB // 2
    idx = torch.arange(NT * nst, device=dev).view(NT, nst)
    if S == 1:
        order = idx.permute(1, 0).reshape(-1)
    else:
        nc = KBH // 2
        com = torch.stack([idx[:, sp * nc:(sp + 1) * nc] for sp in range(S)], dim=1)
        parts = [com.permute(2, 0, 1).reshape(-1)]
        ext = idx[:, S * nc:]
        if ext.shape[1]:
            parts.append(ext.permute(1, 0).reshape(-1))
        order = torch.cat(parts)
    if G > 1:
        nc, nb = (KBH if S > 1 else KB) // 2, NT * S
        if nb % G:
            return None
        order = torch.cat([order[:nc * nb].view(nc, nb // G, G).permute(1, 0, 2).reshape(-1), order[nc * nb:]])
    if order.numel() != NT * nst or not torch.equal(torch.sort(order).values, torch.arange(NT * nst, device=dev)):
        return None
    return order


def _quad32_launch(b, layer, x, out):
    p = b["pk"][layer]
    kid, kbh = (_TK16_PLAN16 if x.shape[0] <= 16 and layer in _TK16_PLAN16
                else _QUAD32_PLAN if x.shape[0] <= 32 else _QUAD32_PLAN64)[layer]
    n, k = _QUAD32_NK[layer]
    return b["ext"].launch(_q32raw_kid(p, kid, x.shape[0]), x.data_ptr(), p["u"].data_ptr(), p["lut"].data_ptr(),
                           out.data_ptr(), x.shape[0], n, k,
                           kbh, _q9var_esc4x(p, layer, x.shape[0]), torch.cuda.current_stream(x.device).cuda_stream)


def _quad32_prepare(st):
    """Start the block's build in a thread (overlaps the other builds) and pack its weights on the GPU (quad code,
    exact check, the instances' stage order). State in st["quad32"]; no other key of st is touched."""
    b = {"pk": {}, "sel": set(), "notes": [], "t0": time.perf_counter()}
    st["quad32"] = b
    err = []

    def _bld():
        try:
            b["t_build"] = _quad32_build()
        except Exception as e:  # noqa: BLE001 - any build failure: route nothing
            err.append(f"{type(e).__name__}: {e}")
    th = _quad32_threading.Thread(target=_bld, name="quad32-build", daemon=True)
    th.start()
    b["thread"], b["err"] = th, err
    for layer, (kid, kbh) in _QUAD32_PLAN.items():
        if layer not in _QUAD32_ROUTE:
            continue
        try:
            w = st[layer]
            n, k = _QUAD32_NK[layer]
            if tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16:
                continue
            pk = _q9var_layer(w, layer, kid, kbh) if layer in _Q9VAR_ROUTE else None   # q9var: q9v stage chunks
            if pk is not None:
                pk["w"] = w
                b["pk"][layer] = pk
                continue
            pk = _quad32_pack_q9(w)
            if pk is None:
                b["notes"].append(f"{layer}: quad code refused: the default path")
                continue
            S, ST, PRO, SM = _QUAD32_INST[kid][:4]
            blk = pk.pop("blk")
            if SM:
                order = _quad32_stage_order(n // 64, k // 64, S, kbh if S > 1 else k // 64, blk.device,
                                            SM if SM > 1 else 0)
                if order is None:
                    continue
                blk = blk[order]
            pk["u"] = blk.contiguous().view(-1)
            pk["w"] = w
            b["pk"][layer] = pk
        except Exception as e:  # noqa: BLE001 - a packing failure: that layer keeps the default path
            b["notes"].append(f"{layer}: packing failed: {type(e).__name__}: {e}")
    b["t_prep"] = time.perf_counter() - b["t0"]


def _quad32_finish(st):
    """Join the build, check co-residency, then launch every routed (layer, m) once (warm-up: nothing compiles or
    initialises during capture) and check it against FP64: dense rows (rel. L2 <= 4e-3) and one-nonzero probe rows on
    columns that hold escaped quads (W's column within 2^-30 absolute). A failing cell is not routed."""
    b = st.get("quad32")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    th = b.pop("thread", None)
    if th is not None:
        th.join()
    if b["err"] or _quad32_EXT is None:
        print(f"[proj quad32] build failed ({b['err'][:1]}): routes nothing", flush=True)
        b["pk"], b["sel"] = {}, set()
        return
    b["ext"] = _quad32_EXT
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(5032)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    sel = set()
    for layer, p in b["pk"].items():
        kid, kbh = _QUAD32_PLAN[layer]
        S, SMk = _QUAD32_INST[kid][0], _QUAD32_INST[kid][3]
        n, k = _QUAD32_NK[layer]
        res = b["ext"].resident(kid)
        if (S > 1 and res - 1000 < n // 64) or (S == 1 and (res < 1 or n // 64 > nsm)):
            b["notes"].append(f"{layer}: grid cannot be co-resident ({res}): the default path")
            continue
        lo, hi = _QUAD32_ROUTE.get(layer, (1, 0))
        if lo <= 16:   # block tk16: m <= 16 on the TK16 instance (same S, KBH and stage blocks)
            kid16, kbh16 = _TK16_PLAN16.get(layer, (0, -1))
            res16 = b["ext"].resident(kid16) if kid16 else -1
            if (not kid16 or (S > 1 and res16 - 1000 < n // 64) or (S == 1 and (res16 < 1 or n // 64 > nsm))
                    or _QUAD32_INST[kid16][0] != S or kbh16 != kbh or _QUAD32_INST[kid16][3] != SMk):
                b["notes"].append(f"{layer}: TK16 grid not served ({res16}): m >= 17 only")
                lo = 17
        kid64 = _QUAD32_PLAN64[layer][0]
        res64 = b["ext"].resident(kid64)
        mmax = 64
        if (S > 1 and res64 - 1000 < n // 64) or (S == 1 and (res64 < 1 or n // 64 > nsm)) \
                or _QUAD32_INST[kid64][0] != S or _QUAD32_PLAN64[layer][1] != kbh or _QUAD32_INST[kid64][3] != SMk:
            b["notes"].append(f"{layer}: 64-token grid cannot be co-resident ({res64}): m <= 32 only")
            mmax = 32
        w = p["w"]
        ec = p.get("ecols")
        q16 = (st.get("quad16") or {}).get("sel") or {}
        fb = _QUAD32_Q16FB.get(layer, (0, -1))
        for m in sorted({m for m in range(fb[0], fb[1] + 1) if (layer, m) not in q16}
                        | set(range(max(lo, 1), min(hi, mmax) + 1))):
            try:
                x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
                npr = max(1, m // 2)
                cols = (ec[torch.randint(0, ec.numel(), (npr,), generator=g, device=dev)]
                        if ec is not None and ec.numel() else torch.randint(0, k, (npr,), generator=g, device=dev))
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = _quad32_launch(b, layer, x, out)
                if rc != 0:
                    raise RuntimeError(f"launch failed ({rc})")
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                pe = float((out[:npr].double() - w.t()[cols].double()).abs().max())
                ok = err <= 4e-3 and pe <= 2.0 ** -30 and bool(torch.isfinite(out).all())
            except Exception as e:  # noqa: BLE001
                ok, err, pe = False, float("nan"), float("nan")
                b["notes"].append(f"{layer} m {m}: {type(e).__name__}: {e}")
            if ok:
                sel.add((layer, m))
            else:
                b["notes"].append(f"{layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the default path")
    torch.cuda.synchronize()
    b["sel"] = sel
    for nt_ in b["notes"]:
        print(f"[proj quad32] {nt_}", flush=True)
    print(f"[proj quad32] build {b.get('t_build', 0.0):.1f} s (thread), prepare {b['t_prep']:.1f} s, finish "
          f"{time.perf_counter() - t0:.1f} s; E {({ly: p['E'] for ly, p in b['pk'].items()})}; {len(sel)} cells: "
          f"{ {ly: sorted(m for (l2, m) in sel if l2 == ly) for ly in sorted(b['pk'])} }", flush=True)


def _quad32_run(data, state):
    """The block's kernel for this (layer, m) when _QUAD32_ROUTE and the checks of _quad32_finish cover it, or None
    (the default path runs). Branches on shapes, dtype / contiguity and the routing set built in prepare only."""
    b = state.get("quad32") if isinstance(state, dict) else None
    if not b or not b["sel"]:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    M = x.shape[0]
    rg = _QUAD32_ROUTE.get(layer)
    fb = _QUAD32_Q16FB.get(layer, (0, -1))
    if rg is None or not (rg[0] <= M <= rg[1] or fb[0] <= M <= fb[1]) or (layer, M) not in b["sel"]:
        return None
    n, k = _QUAD32_NK[layer]
    if (x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 256 or x.shape[1] != k
            or data["config"]["n"] != n):
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _quad32_launch(b, layer, x, out)
    if rc != 0:
        raise RuntimeError(f"block quad32 kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block quad16 (9 <= m <= 16; pooler, unpooler): the BF16 weights as a lossless 11.25-bit code ("bq") streamed by a
# register-ring mma.sync kernel (the m32 block's sky stream: warp w of a CTA owns k blocks [w KBW, (w + 1) KBW) of the
# CTA's RT 16-row tiles, a D-deep register ring of 16-B loads, two n8 token tiles at m 9..16, FP32 accumulation, the
# warps' partials summed through smem, BF16 out). Code per BF16 weight w = s | E[7:0] | m[6:0]: the low byte (E0 | m7)
# per weight (one uint4 per lane per chunk of 16 weights, as z12), and per (CTA, warp, lane) a side stream of the sign
# bits (one 32-bit word per 2 chunks) and one 9-bit code per quad of weights (the 4 weights of one low-plane word)
# that indexes the warp's 512-entry shared-memory table of quad words (byte i = E[7:1] of element i): entries
# [0, G) = the matrix's G most frequent quads (shared by every warp; 32 replicas in global memory), [G, 512) = the
# warp's own other quads. 8 + 1 + 9 / 4 = 11.25 bits per weight and no exceptions. The table is built in prepare
# from the (fixed) weights only; the packer decodes the packed arrays back to [N, K] and compares every bit, and a
# matrix whose warps need more own entries than the cap (none for N(0, 1/K) weights: max 64 / 85 of 96) keeps
# the default path. Each routed (layer, m) is checked once in prepare against FP64 (dense rows and one-nonzero probe
# rows on columns that hold own-table quads); a failing cell keeps the default path.
# Global names _quad16_* / _QUAD16_*, load_inline module proj_quad16_*, C++ namespace quad16, state st["quad16"].
import threading as _quad16_threading

_QUAD16_CU = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace quad16 {
__device__ __forceinline__ uint4 ldg_nc4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// side stream of NC chunks per warp: NC / 2 sign words, then the 9-bit code bit stream (36 bits per chunk)
__host__ __device__ constexpr int bq_nsw(int NC) { return NC / 2; }
__host__ __device__ constexpr int bq_ncw(int NC) { return (NC * 36 + 31) / 32; }
__host__ __device__ constexpr int bq_nsq(int NC) { return (NC / 2 + 3) / 4; }
__host__ __device__ constexpr int bq_ncq(int NC) { return ((NC * 36 + 31) / 32 + 3) / 4; }
// first chunk that reads side uint4 q (sign uint4s first, then code uint4s)
__host__ __device__ constexpr int bq_first_chunk(int NC, int q) {
  if (q < bq_nsq(NC)) return 8 * q;
  const int w0 = 4 * (q - bq_nsq(NC));
  int c = 0;
  while (c < NC && (36 * c + 35) / 32 < w0) ++c;
  return c;
}

// bq: grid N / (16 RT) CTAs of WK warps; warp w streams k blocks [w KBW, (w + 1) KBW) of its CTA's RT row tiles
// (chunk c = j RT + r: 16 weights per lane = one uint4 of low bytes + 4 quad codes + 16 sign bits), D-deep register ring.
template <int RT, int MT, int WK, int KBW, int D, int DX, int MINB, int LAY, int G, int LAYS>
__global__ void __launch_bounds__(WK * 32, MINB)
bq_kernel(const uint4* __restrict__ Wa, const uint4* __restrict__ Ws, const uint4* __restrict__ Gt,
          const uint4* __restrict__ Lt, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
          int M, int ldx, int ldo, int gr) {
  constexpr int NW = WK;
  constexpr int NT = NW * 32;
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = RT * MT * 128;
  constexpr int ROWS = RT * 16;
  constexpr int NC = KBW * RT;
  static_assert(NC % 8 == 0, "chunks per warp must be a multiple of 8");
  static_assert(G % 4 == 0 && G >= 96 && G <= 512 - 4, "table split");
  constexpr int NSW = bq_nsw(NC), NCW = bq_ncw(NC), NSQ = bq_nsq(NC), NCQ = bq_ncq(NC), NQ = NSQ + NCQ;
  constexpr int GQ = G / 4, LQ = (512 - G) / 4;
  __shared__ __align__(16) uint32_t lut[NW * 512];
  extern __shared__ __align__(16) float red[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  if (warp < NW) {   // every warp of the CTA
  // the warp's table: 128 uint4, lane l holds l, l + 32, l + 64, l + 96 (global part first, then the warp's own part)
  uint4 lv[4];
  const uint4* lw = Lt + ((size_t)rg * NW + warp) * LQ;
  const uint4* gw = Gt + (size_t)((rg * NW + warp) % gr) * GQ;
  {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = lane + 32 * i;
      lv[i] = idx < GQ ? __ldg(gw + idx) : __ldg(lw + (idx - GQ));
    }
  }
  const int wk = warp;
  const int KB = WK * KBW;
  const int blk0 = wk * KBW;
  long long bb, sr, sj;
  if (LAY == 0) {
    bb = (long long)(rg * RT) * KB + blk0; sr = KB; sj = 1;
  } else if (LAY == 1) {
    bb = (long long)rg * (RT * KB) + wk; sr = WK; sj = (long long)RT * WK;
  } else {
    bb = (long long)rg * (RT * WK) + wk; sr = WK; sj = (long long)gridDim.x * RT * WK;
  }
  const uint4* wa = Wa + bb * 32 + lane;
  const uint4* ws = LAYS == 0 ? Ws + ((size_t)rg * NW + warp) * (NQ * 32) + lane
                               : Ws + ((size_t)rg * NW + warp) * 32 + lane;
  const size_t qs = LAYS == 0 ? 32 : (size_t)gridDim.x * NW * 32;
  const uint4* xr[MT];
  bool xok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tk = m * 8 + g;
    xok[m] = tk < M;
    xr[m] = reinterpret_cast<const uint4*>(x + (size_t)(xok[m] ? tk : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  }
  uint4 wr[DD][RT];
  uint32_t sw[NSW > 0 ? NSW : 1];
  uint32_t cw[NCW > 0 ? NCW : 1];
  uint4 xq[DXX][MT];
#pragma unroll
  for (int j = 0; j < DD; ++j) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const long long o = r * sr + j * sj;
      wr[j][r] = ldg_nc4(wa + o * 32);
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      if (bq_first_chunk(NC, q) / RT == j) {
        const uint4 v = ldg_nc4(ws + q * qs);
        if (q < NSQ) {
          if (4 * q + 0 < NSW) sw[4 * q + 0] = v.x;
          if (4 * q + 1 < NSW) sw[4 * q + 1] = v.y;
          if (4 * q + 2 < NSW) sw[4 * q + 2] = v.z;
          if (4 * q + 3 < NSW) sw[4 * q + 3] = v.w;
        } else {
          const int b = 4 * (q - NSQ);
          if (b + 0 < NCW) cw[b + 0] = v.x;
          if (b + 1 < NCW) cw[b + 1] = v.y;
          if (b + 2 < NCW) cw[b + 2] = v.z;
          if (b + 3 < NCW) cw[b + 3] = v.w;
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < DXX; ++j)
#pragma unroll
    for (int m = 0; m < MT; ++m) xq[j][m] = xok[m] ? __ldg(xr[m] + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  uint4* lsm = reinterpret_cast<uint4*>(lut + warp * 512);
  {
#pragma unroll
    for (int i = 0; i < 4; ++i) lsm[lane + 32 * i] = lv[i];
  }
  __syncwarp();
  const uint32_t lutoff = (uint32_t)warp * 2048u;
  const char* lutb = reinterpret_cast<const char*>(lut);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m][0] = acc[r][m][1] = acc[r][m][2] = acc[r][m][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD, sx = j % DXX;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int c = j * RT + r;
      uint32_t h[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) {
        const int p = 36 * c + 9 * qi;
        uint32_t v;
        if (p < 2) {
          v = cw[0] << (2 - p);
        } else {
          const int k = (p - 2) >> 5, sh = (p - 2) & 31;
          v = (sh + 11 <= 32) ? (cw[k] >> sh) : __funnelshift_r(cw[k], cw[k + 1 < NCW ? k + 1 : k], sh);
        }
        const uint32_t a = (v & 0x7FCu) | lutoff;
        const uint32_t e = *reinterpret_cast<const uint32_t*>(lutb + a);
        const int qq = (c & 1) * 4 + qi;
        h[qi] = e | ((sw[c >> 1] << qq) & 0x80808080u);
      }
      uint32_t A0[4], A1[4];
      A0[0] = prmt(wr[s][r].x, h[0], 0x5140u);
      A0[1] = prmt(wr[s][r].x, h[0], 0x7362u);
      A0[2] = prmt(wr[s][r].y, h[1], 0x5140u);
      A0[3] = prmt(wr[s][r].y, h[1], 0x7362u);
      A1[0] = prmt(wr[s][r].z, h[2], 0x5140u);
      A1[1] = prmt(wr[s][r].z, h[2], 0x7362u);
      A1[2] = prmt(wr[s][r].w, h[3], 0x5140u);
      A1[3] = prmt(wr[s][r].w, h[3], 0x7362u);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        mma16816(acc[r][m], A0[0], A0[1], A0[2], A0[3], xq[sx][m].x, xq[sx][m].y);
        mma16816(acc[r][m], A1[0], A1[1], A1[2], A1[3], xq[sx][m].z, xq[sx][m].w);
      }
    }
    if (j + DXX < KBW) {
#pragma unroll
      for (int m = 0; m < MT; ++m) xq[(j + DXX) % DXX][m] = xok[m] ? __ldg(xr[m] + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (j + DD < KBW) {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const long long o = r * sr + (j + DD) * sj;
        wr[(j + DD) % DD][r] = ldg_nc4(wa + o * 32);
      }
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        if (bq_first_chunk(NC, q) / RT == j + DD) {
          const uint4 v = ldg_nc4(ws + q * qs);
          if (q < NSQ) {
            if (4 * q + 0 < NSW) sw[4 * q + 0] = v.x;
            if (4 * q + 1 < NSW) sw[4 * q + 1] = v.y;
            if (4 * q + 2 < NSW) sw[4 * q + 2] = v.z;
            if (4 * q + 3 < NSW) sw[4 * q + 3] = v.w;
          } else {
            const int b = 4 * (q - NSQ);
            if (b + 0 < NCW) cw[b + 0] = v.x;
            if (b + 1 < NCW) cw[b + 1] = v.y;
            if (b + 2 < NCW) cw[b + 2] = v.z;
            if (b + 3 < NCW) cw[b + 3] = v.w;
          }
        }
      }
    }
  }
  float4* rp4 = reinterpret_cast<float4*>(red + (size_t)warp * EPW) + lane;
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) rp4[(r * MT + m) * 32] = make_float4(acc[r][m][0], acc[r][m][1], acc[r][m][2], acc[r][m][3]);
  }
  __syncthreads();
  constexpr int SLOTS = RT * MT * 32;
  const int n0 = rg * ROWS;
  for (int sl = tid; sl < SLOTS; sl += NT) {   // whole warps take a slot group: the shuffle below is warp-uniform
    const int rm = sl >> 5, ln = sl & 31;
    float4 sacc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WK; ++w) {
      const float4 v = reinterpret_cast<const float4*>(red + (size_t)w * EPW)[rm * 32 + ln];
      sacc.x += v.x; sacc.y += v.y; sacc.z += v.z; sacc.w += v.w;
    }
    const int r = rm / MT, m = rm - (rm / MT) * MT;
    const int rowb = r * 16;
    const int gg = ln >> 2, tok0 = m * 8 + 2 * (ln & 3);
    const bool ev = (gg & 1) == 0;
    const float sa = ev ? sacc.z : sacc.x, sb = ev ? sacc.w : sacc.y;
    const float ra = __shfl_xor_sync(0xffffffffu, sa, 4), rb = __shfl_xor_sync(0xffffffffu, sb, 4);
    const int row = n0 + rowb + (ev ? gg : gg + 7);
    const float v00 = ev ? sacc.x : ra, v01 = ev ? ra : sacc.z;
    const float v10 = ev ? sacc.y : rb, v11 = ev ? rb : sacc.w;
    if (tok0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok0 * ldo + row) = __floats2bfloat162_rn(v00, v01);
    if (tok0 + 1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok0 + 1) * ldo + row) = __floats2bfloat162_rn(v10, v11);
  }
}
}  // namespace quad16
"""

_QUAD16_GLUE = r"""
int64_t quad16_gemm(torch::Tensor wa, torch::Tensor ws, torch::Tensor gt, torch::Tensor lt, torch::Tensor x,
                    torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const uint4* WA = reinterpret_cast<const uint4*>(wa.data_ptr());
  const uint4* WS = reinterpret_cast<const uint4*>(ws.data_ptr());
  const uint4* GT = reinterpret_cast<const uint4*>(gt.data_ptr());
  const uint4* LT = reinterpret_cast<const uint4*>(lt.data_ptr());
  const __nv_bfloat16* XP = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  __nv_bfloat16* OP = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int ldx = (int)x.stride(0), ldo = (int)out.stride(0);
  switch (id) {
#define QUAD16_Q(ID, RT, MT, WK, KBW, D, DX, MINB, LAY, G, LAYS) case ID: { \
      constexpr int ROWS = 16 * RT; \
      if (N % ROWS || K != 32LL * WK * KBW || M > 8 * MT || M < 1) return -1; \
      const int smem = WK * RT * MT * 128 * 4; \
      auto k = quad16::bq_kernel<RT, MT, WK, KBW, D, DX, MINB, LAY, G, LAYS>; \
      static bool init = false; \
      if (!init) { if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3; \
                   init = true; } \
      const int gr = (int)(gt.numel() / G); \
      if (gr < 1 || gt.numel() % G) return -5; \
      k<<<(unsigned)(N / ROWS), WK * 32, smem, s>>>(WA, WS, GT, LT, XP, OP, (int)M, ldx, ldo, gr); \
      return cudaGetLastError() == cudaSuccess ? 0 : -2; }
    QUAD16_INST(QUAD16_Q)
#undef QUAD16_Q
    default: return -4;
  }
}
"""

_QUAD16_DECL = r"""
int64_t quad16_gemm(torch::Tensor wa, torch::Tensor ws, torch::Tensor gt, torch::Tensor lt, torch::Tensor x,
                    torch::Tensor out, int64_t id, int64_t M, int64_t N, int64_t K);
"""

# instances: id -> (RT, MT, WK, KBW, D, DX, MINB, LAY, G, LAYS)
_QUAD16_INST = {0: (2, 2, 16, 16, 5, 2, 1, 2, 416, 1), 1: (2, 2, 8, 16, 7, 2, 2, 2, 416, 1)}
_QUAD16_LAYER = {'pooler': 0, 'unpooler': 1}
_QUAD16_NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
_QUAD16_GR = 32
_QUAD16_MAX_OWN = -1   # cap on a warp's own table entries (-1: all 512 - G slots)
# routing: layer -> (m_lo, m_hi); _quad16_run serves only these cells (and only those that passed the prepare check)
_QUAD16_ROUTE = {'pooler': (9, 16), 'unpooler': (9, 16)}


def _quad16_source():
    tb = " ".join("QUAD16_Q(%d, %s)" % (i, ", ".join(str(v) for v in p)) for i, p in sorted(_QUAD16_INST.items()))
    return _QUAD16_CU + "#define QUAD16_INST(QUAD16_Q) " + tb + "\n" + _QUAD16_GLUE


def _quad16_build():
    import hashlib
    src = _quad16_source()
    t0 = time.perf_counter()
    ext = load_inline(name="proj_quad16_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=[_QUAD16_DECL],
                      cuda_sources=[src], functions=["quad16_gemm"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return ext, time.perf_counter() - t0


def _quad16_frag(t, N, K):
    """[N, K] -> [N/16][K/32][lane 32][16] (the mma A-fragment byte order of the m32 block's z12 low plane)."""
    v = t.view(N // 16, 2, 8, K // 32, 4, 2, 2, 2)
    return v.permute(0, 3, 2, 4, 5, 6, 1, 7).contiguous().view(N // 16, K // 32, 32, 16)


def _quad16_unfrag(f, N, K):
    v = f.view(N // 16, K // 32, 8, 4, 2, 2, 2, 2)
    return v.permute(0, 6, 2, 1, 3, 4, 5, 7).contiguous().view(N, K)


def _quad16_relayout(blocks, n_cta, RT, WK, KBW, LAY):
    """[tile][kb][...] blocks (tile = cta * RT + r, kb = wk * KBW + j) -> the kernel's block order."""
    if LAY == 0:
        return blocks.contiguous()
    v = blocks.view(n_cta, RT, WK, KBW, *blocks.shape[2:])
    rest = tuple(range(4, v.dim()))
    v = v.permute(0, 3, 1, 2, *rest) if LAY == 1 else v.permute(3, 0, 1, 2, *rest)
    return v.contiguous()


def _quad16_unrelayout(v, n_cta, RT, WK, KBW, LAY, tail):
    if LAY == 0:
        return v.view(n_cta * RT, WK * KBW, *tail)
    if LAY == 1:
        v = v.view(n_cta, KBW, RT, WK, *tail)
        rest = tuple(range(4, v.dim()))
        v = v.permute(0, 2, 3, 1, *rest)
    else:
        v = v.view(KBW, n_cta, RT, WK, *tail)
        rest = tuple(range(4, v.dim()))
        v = v.permute(1, 2, 3, 0, *rest)
    return v.contiguous().view(n_cta * RT, WK * KBW, *tail)


def _quad16_pack(w, RT, WK, KBW, LAY, G, LAYS, GR, lcap):
    """W [N, K] bf16 -> the bq planes (wa low bytes, ws side stream, gt global table x GR replicas, lt the warps' own
    tables) or (None, reason). A warp needing more than lcap own quads -> refused. The exact check decodes the packed
    arrays back to [N, K] (_quad16_decode_bits, as the kernel decodes them) and compares every bit."""
    N, K = w.shape
    if w.dtype != torch.bfloat16 or w.dim() != 2 or N % (16 * RT) or K != 32 * WK * KBW or K > 65535:
        return None, "shape"
    L = 512 - G
    lcap = L if lcap is None else min(int(lcap), L)
    n_cta = N // (16 * RT)
    NC = KBW * RT
    dev = w.device
    nwp = n_cta * WK
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo = (bits & 0xFF).to(torch.uint8)
    hi = (bits >> 8) & 0xFF
    wa = _quad16_relayout(_quad16_frag(lo, N, K), n_cta, RT, WK, KBW, LAY).view(-1)
    Hw = _quad16_frag(hi, N, K).view(n_cta, RT, WK, KBW, 32, 16).permute(0, 2, 3, 1, 4, 5).contiguous().view(
        nwp, NC, 32, 4, 4)                                  # [warp][c = j RT + r][lane][quad][element]
    ex = Hw & 0x7F
    sg = (Hw >> 7) & 1
    flat = (ex[..., 0] | (ex[..., 1] << 8) | (ex[..., 2] << 16) | (ex[..., 3] << 24)).reshape(-1)
    uq, cnt = torch.unique(flat, return_counts=True)
    gsel = uq[torch.argsort(cnt, descending=True, stable=True)[:G]]
    gtab = torch.zeros(G, dtype=torch.int32, device=dev)
    gtab[:gsel.numel()] = gsel
    gs, gi = torch.sort(gsel)
    pos = torch.searchsorted(gs, flat).clamp(max=gs.numel() - 1)
    isg = gs[pos] == flat
    code = torch.where(isg, gi[pos], torch.zeros_like(pos)).to(torch.int64)
    ltab = torch.zeros((nwp, L), dtype=torch.int32, device=dev)
    nloc_max = 0
    ng = ~isg
    if bool(ng.any()):
        widx = torch.arange(nwp, device=dev, dtype=torch.int64).view(nwp, 1).expand(nwp, NC * 32 * 4).reshape(-1)
        lk = (widx[ng] << 32) | (flat[ng].to(torch.int64) & 0xFFFFFFFF)
        lu, linv = torch.unique(lk, return_inverse=True)
        lw = lu >> 32
        wcnt = torch.bincount(lw, minlength=nwp)
        nloc_max = int(wcnt.max().item())
        if nloc_max > lcap:
            return None, f"own quads {nloc_max} > {lcap}"
        first = torch.zeros(nwp, dtype=torch.int64, device=dev)
        first[1:] = torch.cumsum(wcnt, 0)[:-1]
        rank = torch.arange(lu.numel(), device=dev) - first[lw]
        ltab[lw, rank] = (lu & 0x7FFFFFFF).to(torch.int32)
        code[ng] = G + rank[linv]
    # side stream per (warp, lane): sign words (bit 8 i + 7 - ((c & 1) * 4 + qi) of word c // 2), then code 4 c + qi
    # at bit 9 (4 c + qi) of the code words
    code = code.view(nwp, NC, 32, 4)
    NCW = (NC * 36 + 31) // 32
    NSW = NC // 2
    NSQ = (NSW + 3) // 4
    NCQ = (NCW + 3) // 4
    NQ = NSQ + NCQ
    cl = code.permute(0, 2, 1, 3).reshape(nwp, 32, NC * 4)
    cwd = torch.zeros((nwp, 32, NCQ * 4 + 1), dtype=torch.int64, device=dev)
    for n in range(NC * 4):
        p = 9 * n
        k_, s_ = p // 32, p % 32
        cwd[:, :, k_] |= (cl[:, :, n] << s_) & 0xFFFFFFFF
        if s_ + 9 > 32:
            cwd[:, :, k_ + 1] |= cl[:, :, n] >> (32 - s_)
    cwd = cwd[:, :, :NCQ * 4]
    sgl = sg.permute(0, 2, 1, 3, 4).reshape(nwp, 32, NSW, 2, 4, 4).to(torch.int64)
    ii = torch.arange(4, device=dev).view(1, 1, 4)
    pq = torch.arange(2, device=dev).view(2, 1, 1) * 4 + torch.arange(4, device=dev).view(1, 4, 1)
    swd = (sgl << (8 * ii + 7 - pq).view(1, 1, 1, 2, 4, 4)).sum(dim=(3, 4, 5))
    swp = torch.zeros((nwp, 32, NSQ * 4), dtype=torch.int64, device=dev)
    swp[:, :, :NSW] = swd
    side = torch.cat([swp, cwd], dim=2)
    side = ((side & 0xFFFFFFFF) - ((side & 0x80000000) << 1)).to(torch.int32)
    ws = side.view(nwp, 32, NQ, 4).permute(0, 2, 1, 3)
    ws = (ws if LAYS == 0 else ws.permute(1, 0, 2, 3)).contiguous().view(-1)
    # probe columns for the prepare check: columns of own-table quads (element 0)
    lq = torch.nonzero(code.view(-1) >= G, as_tuple=False).flatten()[:4096]
    if lq.numel():
        qi_, lane_, c_, wv_ = lq % 4, (lq // 4) % 32, (lq // 128) % NC, lq // (128 * NC)
        kb_ = (wv_ % WK) * KBW + c_ // RT
        b0 = 4 * qi_
        ecols = torch.unique(kb_ * 32 + (lane_ % 4) * 8 + (b0 // 8) * 4 + ((b0 // 4) % 2) * 2)
    else:
        ecols = torch.zeros(0, dtype=torch.int64, device=dev)
    res = dict(wa=wa, ws=ws, gt=gtab.repeat(GR).contiguous(), lt=ltab.contiguous().view(-1), nloc_max=nloc_max,
               ecols=ecols)
    if not torch.equal(_quad16_decode_bits(res, N, K, RT, WK, KBW, LAY, G, LAYS), bits.to(torch.int64)):
        return None, "exact check failed"
    return res, "ok"


def _quad16_decode_bits(res, N, K, RT, WK, KBW, LAY, G, LAYS):
    """The packed arrays decoded back to [N, K] BF16 bit patterns (int64), as the kernel decodes them."""
    n_cta = N // (16 * RT)
    NC = KBW * RT
    nwp = n_cta * WK
    L = 512 - G
    NCW = (NC * 36 + 31) // 32
    NSW = NC // 2
    NSQ = (NSW + 3) // 4
    NCQ = (NCW + 3) // 4
    NQ = NSQ + NCQ
    dev = res["wa"].device
    sv = res["ws"].view(nwp, NQ, 32, 4) if LAYS == 0 else res["ws"].view(NQ, nwp, 32, 4).permute(1, 0, 2, 3)
    side = sv.permute(0, 2, 1, 3).reshape(nwp, 32, NQ * 4).to(torch.int64) & 0xFFFFFFFF
    swd = side[:, :, :NSW]
    cwd = torch.cat([side[:, :, NSQ * 4:], torch.zeros_like(side[:, :, :1])], dim=2)
    gr = res["gt"].numel() // G
    gsel = res["gt"].view(gr, G)[torch.arange(nwp, device=dev) % gr]
    lut = torch.cat([gsel, res["lt"].view(nwp, L)], dim=1).to(torch.int64) & 0xFFFFFFFF
    codes = []
    for n in range(NC * 4):
        p = 9 * n
        k, s = p // 32, p % 32
        codes.append(((cwd[:, :, k] | (cwd[:, :, k + 1] << 32)) >> s) & 0x1FF)
    code = torch.stack(codes, dim=2).view(nwp, 32, NC, 4)
    ent = torch.gather(lut, 1, code.reshape(nwp, -1)).view(nwp, 32, NC, 4)
    cidx = torch.arange(NC, device=dev)
    sword = swd[:, :, cidx // 2]
    hi = torch.zeros((nwp, 32, NC, 4, 4), dtype=torch.int64, device=dev)
    for qi in range(4):
        for i in range(4):
            e = (ent[:, :, :, qi] >> (8 * i)) & 0xFF
            sgn = (sword >> (8 * i + 7 - ((cidx & 1) * 4 + qi)).view(1, 1, NC)) & 1
            hi[:, :, :, qi, i] = (e & 0x7F) | (sgn << 7) | ((e & 0x80) << 1)
    hi = hi.permute(0, 2, 1, 3, 4).reshape(n_cta, WK, KBW, RT, 32, 16).permute(0, 3, 1, 2, 4, 5).reshape(
        n_cta * RT, WK * KBW, 32, 16)
    lo = _quad16_unrelayout(res["wa"].view(-1), n_cta, RT, WK, KBW, LAY, (32, 16)).to(torch.int64)
    return _quad16_unfrag(((hi << 8) | lo).view(N // 16, K // 32, 32, 16), N, K)


def _quad16_prepare(st):
    """Start the block's load_inline build in a thread (it overlaps the other builds) and pack the routed layers'
    weights (the exact check runs on the GPU). State in st["quad16"]; no other key of st is touched."""
    s = {"sel": {}, "pk": {}, "notes": []}
    st["quad16"] = s
    t0 = time.perf_counter()

    def _work():
        try:
            s["ext"], s["t_build"] = _quad16_build()
        except Exception as e:  # noqa: BLE001 - any build failure: route nothing
            s["err"] = f"{type(e).__name__}: {e}"

    th = _quad16_threading.Thread(target=_work, name="quad16-build", daemon=True)
    th.start()
    s["thread"] = th
    try:
        for layer in sorted(_QUAD16_ROUTE):
            if layer not in _QUAD16_LAYER or layer not in st:
                continue
            kid = _QUAD16_LAYER[layer]
            RT, MT, WK, KBW, D, DX, MINB, LAY, G, LAYS = _QUAD16_INST[kid]
            w = st[layer]
            if (w.dtype != torch.bfloat16 or w.dim() != 2 or tuple(w.shape) != _QUAD16_NK[layer]
                    or _QUAD16_ROUTE[layer][1] > 8 * MT):
                s["notes"].append(f"{layer}: shape / dtype not served")
                continue
            own = None if _QUAD16_MAX_OWN < 0 else _QUAD16_MAX_OWN
            pk, why = _quad16_pack(w.contiguous(), RT, WK, KBW, LAY, G, LAYS, _QUAD16_GR, own)
            if pk is None:
                s["notes"].append(f"{layer}: 11.25-bit code refused ({why}): default path")
                continue
            N, K = w.shape
            s["pk"][layer] = dict(pk, kid=kid, n=N, k=K, w=w, layer=layer)
    except Exception as e:  # noqa: BLE001 - a packing failure: route nothing
        s["pk"] = {}
        s["notes"].append(f"packing failed: {type(e).__name__}: {e}")
    s["t_prep"] = time.perf_counter() - t0


def _quad16_launch(s, p, x, M):
    out = torch.empty((M, p["n"]), dtype=torch.bfloat16, device=x.device)
    r = s["ext"].quad16_gemm(p["wa"], p["ws"], p["gt"], p["lt"], x, out, p["kid"], M, p["n"], p["k"])
    if r != 0:
        raise RuntimeError(f"block quad16: launch failed ({r})")
    return out


def _quad16_finish(st):
    """Join the build, then launch every routed (layer, m) once (warm-up: nothing compiles or initialises during
    capture) and check it against an FP64 reference: dense rows (rel. L2 <= 4e-3) and one-nonzero probe rows on
    columns that hold own-table quads (W's column within 2^-30 absolute). A failing cell is not routed."""
    s = st.get("quad16")
    if not isinstance(s, dict):
        return
    t0 = time.perf_counter()
    th = s.pop("thread", None)
    if th is not None:
        th.join()
    if "ext" not in s or s.get("err"):
        print(f"[proj quad16] build failed ({s.get('err')}): routes nothing", flush=True)
        s["sel"] = {}
        s["pk"] = {}
        return
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(5016)
    sel = {}
    for layer, p in s["pk"].items():
        w = p["w"]
        N, K = w.shape
        m_lo, m_hi = _QUAD16_ROUTE[layer]
        for m in range(m_lo, m_hi + 1):
            try:
                x = torch.randn((m, K), generator=g, device=dev).to(torch.bfloat16)
                npr = max(1, m // 2)
                ec = p["ecols"]
                cols = (ec[torch.randint(0, ec.numel(), (npr,), generator=g, device=dev)] if ec.numel()
                        else torch.randint(0, K, (npr,), generator=g, device=dev))
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                out = _quad16_launch(s, p, x, m)
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                pe = float((out[:npr].double() - w.t()[cols].double()).abs().max())
                ok = err <= 4e-3 and pe <= 2.0 ** -30 and bool(torch.isfinite(out).all())
            except Exception as e:  # noqa: BLE001
                ok, err, pe = False, float("nan"), float("nan")
                s["notes"].append(f"{layer} m {m}: {type(e).__name__}: {e}")
            if ok:
                sel[(layer, m)] = p
            else:
                s["notes"].append(f"{layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): default path")
    torch.cuda.synchronize()
    s["sel"] = sel
    for n in s["notes"]:
        print(f"[proj quad16] {n}", flush=True)
    print(f"[proj quad16] build {s.get('t_build', 0):.1f} s (thread), prepare {s.get('t_prep', 0):.1f} s, finish "
          f"{time.perf_counter() - t0:.1f} s; {len(sel)} cells: "
          f"{ {ly: sorted(m for (l2, m) in sel if l2 == ly) for ly in sorted(s['pk'])} }; own-table max "
          f"{ {ly: p['nloc_max'] for ly, p in s['pk'].items()} }", flush=True)


def _quad16_run(data, state):
    """The block's kernel for this (layer, m), or None (the default path runs). Branches on shapes / dtype / contiguity and
    the routing set built in prepare only."""
    s = state.get("quad16") if isinstance(state, dict) else None
    if not s or not s["sel"]:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    M = x.shape[0]
    rr = _QUAD16_ROUTE.get(layer)
    p = s["sel"].get((layer, M))
    if (rr is None or p is None or not rr[0] <= M <= rr[1] or x.dtype != torch.bfloat16 or x.dim() != 2
            or not x.is_contiguous() or x.data_ptr() % 16 or x.shape[1] != p["k"] or data["config"]["n"] != p["n"]):
        return None
    return _quad16_launch(s, p, x, M)


# block router-small: a kernel_fn hook so that block router-b can serve the router at 2 <= m <= 8
# (kernel_fn's router-b predicate starts at m 9; m 2..8 otherwise runs block m16's rz). Router-b checks those m itself
# (FP64: dense + one-hot probe rows, three calls per m, in _router_b_finish) and routes them to its skt kernel (kind 21:
# <2, 1, 8, 2, 2, 1> with the x loads issued before the W burst); _rsmall_run returns None wherever router-b did not route the m.
# This block adds no kernel, workspace or check of its own. Names: _rsmall_* / _RSMALL_*, state st["rsmall"].
# layer -> (m_lo, m_hi): narrow the claim here (one-line edit)
_RSMALL_ROUTE = {"router": (2, 8)}


def _rsmall_prepare(st):
    st["rsmall"] = {}


def _rsmall_finish(st):
    return None   # block router-b's finish (later in prepare) checks and routes these m; nothing to do here


def _rsmall_run(data, state):
    m_lo, m_hi = _RSMALL_ROUTE.get(data["config"]["layer"], (1, 0))
    if not m_lo <= data["x"].shape[0] <= m_hi:
        return None
    return _router_b_run(data, state)


# ============================================================================================================
# block qkv256: qkv_gate at 129 <= m <= 256 (the verify-32 cell, m 256) on an own non-clustered TMA GEMM in the
# geometry of the cuBLASLt pin it replaces there (nvjet 72x64 tiles), with a tight producer and a rolled consumer:
# CTA tile = 72 W rows x 64 tokens over the whole K, 32 * ceil(m / 64) CTAs (the CTAs that share a W tile adjacent,
# so that tile's re-reads can hit L2), a 13-stage ring of one W box (72 x 64 k) + one x box (64 x 64 k)
# per stage (TMA from the ORIGINAL row-major BF16 W and x, SWIZZLE_128B, L2 promotion 128B, NO L2 cache hint, so
# nothing is marked evict_last), one producer warp issuing each stage from one elect.sync block with carried
# shared-window addresses, one consumer warpgroup running 4 SS-wgmma m64n72k16 per stage as one rolled loop body
# (warp-uniform descriptors carried across iterations), FP32 accumulators, BF16 epilogue (stmatrix staging, 16-byte stores of
# the rows < m; each tile's x box holds exactly its rows, the last tile through its own map, and MMA rows past them
# are never stored). W is used as given (no repack); no workspace,
# counter, cluster or state kept across calls; one kernel per call. Every routed m is checked in prepare against FP64
# (random rows and one-nonzero probe rows that must reproduce W's column exactly). Every global name starts with
# _qkv256_ (constants _QKV256_); the extension is proj_qkv256; C++ in namespace qkv256; state in st["qkv256"].
import threading as _qkv256_threading

# routing table: layer -> (m_lo, m_hi) that _qkv256_run claims (narrow it with a one-line edit)
_QKV256_ROUTE = {"qkv_gate": (129, 256)}
_QKV256_NK = {"qkv_gate": (2304, 8192)}
# the compiled instance: (ring stages, template bits)
_QKV256_INST = (13, 14)
_qkv256_EXT = None
_qkv256_BUILD = {}

_QKV256_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace qkv256 {
#define FNV_D __device__ __forceinline__
constexpr int BN = 72, TMT = 64, N_ = 2304, K_ = 8192, KB = K_ / 64, NWT = N_ / BN;
constexpr int WB = BN * 128;          // W box: 72 rows x 64 k (9,216 B, 128B swizzle)
constexpr int XB = TMT * 128;         // x box: 64 tokens x 64 k (8,192 B)
constexpr int STAGE = WB + XB;        // 17,408 = 17 x 1024
constexpr int NA = BN / 2;            // 36 FP32 accumulators per thread
constexpr int OS = BN * 2 + 16;       // epilogue staging row pitch (bytes)
constexpr int OTB = 64 * OS;          // 10,240
static_assert(STAGE % 1024 == 0, "stage alignment");

FNV_D uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FNV_D void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
FNV_D void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nFNVW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra FNVW_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
FNV_D void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
// one ring stage, issued by the whole producer warp: elect.sync picks the lane that issues the W box, the x box and
// the arrive.expect_tx of the stage's full barrier (no L2 cache hint on either box)
FNV_D void stage_issue(uint32_t dst, uint64_t mw, uint64_t mx, uint32_t bar, int k, int wrow, int xrow, uint32_t tx) {
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n"
               "@P cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%4, %5}], [%3];\n"
               "@P cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%6], [%2, {%4, %7}], [%3];\n"
               "@P mbarrier.arrive.expect_tx.shared::cta.b64 _, [%3], %8;\n}\n"
               :: "r"(dst), "l"(mw), "l"(mx), "r"(bar), "r"(k), "r"(wrow), "r"(dst + (uint32_t)WB), "r"(xrow),
                  "r"(tx) : "memory");
}
FNV_D void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
FNV_D void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> FNV_D void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
FNV_D void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
FNV_D uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
FNV_D void mma72(float (&d)[NA], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
               "%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "l"(a), "l"(b));
}

template <int ST, int V>
__global__ void __launch_bounds__((V & 4) ? 256 : 384, 1)
nv_main(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmxl,
        const __grid_constant__ CUtensorMap tmw, __nv_bfloat16* __restrict__ out, int M, int ntiles, int R,
        unsigned long long* __restrict__ unused) {
  // R = token rows per tile (64, or ceil(M / NTT) with BAL); the last tile has M - (NTT - 1) R rows and its own x
  // map (box of exactly its rows), so no box reaches past row M
  constexpr bool OTR = (V & 2) != 0;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-aligned ring base computed on the shared-window offset (every derived address stays warp-uniform)
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  uint8_t* OT = OTR ? smem : smem + ST * STAGE;
  uint8_t* bars = smem + ST * STAGE + (OTR ? 0 : OTB);
  const uint32_t fullb = smem_u32(bars), emptyb = fullb + 8u * ST;
  const int tid = threadIdx.x;
  const int tile = (int)blockIdx.x;
  if (tile >= ntiles) return;
  const int NTT = ntiles / NWT;
  const int wt = tile / NTT, tt = tile - (tile / NTT) * NTT;
  const bool lastt = tt == NTT - 1;
  const int rows = lastt ? M - (NTT - 1) * R : R;   // valid token rows of this tile (>= 1)
  const CUtensorMap* xmap = lastt ? &tmxl : &tmx;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmw) : "memory");
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(fullb + 8u * s, 1); mbar_init(emptyb + 8u * s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // warp-uniform role split
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  if (warp < 4) {
    if (warp == 0) {
      const uint32_t sb = smem_u32(smem);
      const uint64_t mw = reinterpret_cast<uint64_t>(&tmw), mx = reinterpret_cast<uint64_t>(xmap);
      const int wrow = wt * BN, xrow = tt * R;
      const uint32_t tx = (uint32_t)WB + (uint32_t)rows * 128u;
      uint32_t dst = sb, bar = fullb, ebar = emptyb, rpar = 0;
      int s = 0;
#pragma unroll 1
      for (int it = 0; it < KB; ++it) {
        if (it >= ST) mbar_wait(ebar, rpar ^ 1u);
        stage_issue(dst, mw, mx, bar, it * 64, wrow, xrow, tx);
        if (++s == ST) { s = 0; dst = sb; bar = fullb; ebar = emptyb; rpar ^= 1u; }
        else { dst += (uint32_t)STAGE; bar += 8u; ebar += 8u; }
      }
    }
    return;
  }
  if (warp >= 8) return;
  const int lane = tid & 31, wl = warp & 3;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  {
    const uint32_t sb = smem_u32(smem);
    constexpr uint64_t DHI = (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62) | (uint64_t(1) << 16);
    const uint64_t da0 = DHI | (uint64_t)(((sb + (uint32_t)WB) & 0x3FFFFu) >> 4);   // A = x box
    const uint64_t db0 = DHI | (uint64_t)((sb & 0x3FFFFu) >> 4);                    // B = W box
    constexpr uint64_t SD = (uint64_t)(STAGE >> 4);
    uint64_t da = da0, db = db0;
    uint32_t s = 0, par = 0, prev = 0;
#pragma unroll 1
    for (int it = 0; it < KB; ++it) {
      mbar_wait(fullb + 8u * s, par);
      fence_acc(acc);
      wg_fence();
      mma72(acc, da, db);
      mma72(acc, da + 2, db + 2);
      mma72(acc, da + 4, db + 4);
      mma72(acc, da + 6, db + 6);
      wg_commit();
      wg_wait<1>();
      fence_acc(acc);
      if (lane == 0 && it >= 1 && it - 1 + ST < KB) mbar_arrive(emptyb + 8u * prev);
      prev = s;
      if (++s == (uint32_t)ST) { s = 0; par ^= 1u; da = da0; db = db0; } else { da += SD; db += SD; }
    }
  }
  wg_wait<0>();
  fence_acc(acc);
  // BF16 epilogue: stmatrix into the padded staging rows (64 token rows x 72 cols), named barrier 1 (128 threads),
  // then 16-byte row stores of the rows < M
  {
    const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int j = 0; j + 1 < BN / 8; j += 2) {
      const int jj = j + (mi >> 1), hh = mi & 1;
      const uint32_t addr = smem_u32(OT + (16 * wl + 8 * hh + rr) * OS + jj * 16);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                      "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
    }
    {
      constexpr int j = BN / 8 - 1;
      const int hh = mi & 1;
      const uint32_t addr = smem_u32(OT + (16 * wl + 8 * hh + rr) * OS + j * 16);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])) : "memory");
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    constexpr int PR = BN / 8;
    const int tg = wl * 32 + lane, row0 = tt * R, col0 = wt * BN;
#pragma unroll
    for (int i = 0; i < (64 * PR + 127) / 128; ++i) {
      const int idx = i * 128 + tg;
      if (idx < 64 * PR) {
        const int rw = idx / PR, c = idx - (idx / PR) * PR;
        const int row = row0 + rw;
        if (rw < rows) {
          const uint4 v = *reinterpret_cast<const uint4*>(OT + rw * OS + c * 16);
          *reinterpret_cast<uint4*>(out + (size_t)row * N_ + col0 + c * 8) = v;
        }
      }
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}
// row-major [rows, cols] BF16 -> 2D map with a {64, box_rows} box, 128B swizzle, L2 promotion 128B
static int make_map(CUtensorMap* map, const void* p, int rows, int cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : 1000 + (int)r;
}
template <int ST, int V>
static int smem_of() { return ST * STAGE + ((V & 2) ? 0 : OTB) + 1024 + 2 * ST * 8; }
template <int ST, int V>
static int launch_t(const void* x, const void* w, void* out, int M, cudaStream_t st, unsigned long long* unused) {
  if (M < 129 || M > 256) return -4;
  if ((reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(w) & 15) || (reinterpret_cast<uintptr_t>(out) & 15))
    return -5;
  const int smem = smem_of<ST, V>();
  const int NTT = (M + TMT - 1) / TMT, ntiles = NWT * NTT;
  // BAL (V & 8): equal tiles of R = ceil(M / NTT) rows; else 64-row tiles. The last tile gets a box of exactly its rows.
  const int R = (V & 8) ? (M + NTT - 1) / NTT : TMT;
  const int last = M - (NTT - 1) * R;
  CUtensorMap mx, mxl, mw;
  int rc = make_map(&mx, x, M, K_, R);
  if (rc) return rc;
  if (last != R) {
    rc = make_map(&mxl, x, M, K_, last);
    if (rc) return rc;
  } else {
    mxl = mx;
  }
  rc = make_map(&mw, w, N_, K_, BN);
  if (rc) return rc;
  auto k = nv_main<ST, V>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      cudaGetLastError();
      return -6;
    }
    attr = true;
  }
  k<<<ntiles, (V & 4) ? 256 : 384, smem, st>>>(mx, mxl, mw, reinterpret_cast<__nv_bfloat16*>(out), M, ntiles, R, unused);
  return (int)cudaGetLastError();
}
@@LIST@@
int launch(int64_t x, int64_t w, int64_t out, int M, int ST, int V, int64_t stream, int64_t unused) {
  if (get_encode()) return -1;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  unsigned long long* d = reinterpret_cast<unsigned long long*>(unused);
#define QKV256_CASE(st, v) if (ST == st && V == v) return launch_t<st, v>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(w), reinterpret_cast<void*>(out), M, s, d);
  QKV256_LIST(QKV256_CASE)
  return -2;
}
}  // namespace qkv256
'''

_QKV256_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace qkv256 {
int launch(int64_t x, int64_t w, int64_t out, int M, int ST, int V, int64_t stream, int64_t unused);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &qkv256::launch, "qkv256: qkv_gate GEMM at 129 <= m <= 256");
}
'''


def _qkv256_build():
    global _qkv256_EXT
    if _qkv256_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        src = _QKV256_CU.replace("@" + "@LIST@" + "@", "#define QKV256_LIST(X) X(%d, %d)" % _QKV256_INST)
        _qkv256_EXT = load_inline(name="proj_qkv256", cpp_sources=[_QKV256_CPP], cuda_sources=[src],
                                 extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                                 extra_include_paths=[inc], no_implicit_headers=True, verbose=False)
        _qkv256_BUILD["s"] = time.perf_counter() - t0
    return _qkv256_EXT


def _qkv256_launch(x, w, out):
    return _qkv256_EXT.launch(x.data_ptr(), w.data_ptr(), out.data_ptr(), x.shape[0], _QKV256_INST[0], _QKV256_INST[1],
                             torch.cuda.current_stream(x.device).cuda_stream, 0)


def _qkv256_prepare(st):
    # start the build in a thread (it overlaps the other blocks' builds); W needs no repack
    b = {"sel": {}, "t0": time.perf_counter(), "err": []}
    st["qkv256"] = b

    def _bld():
        try:
            _qkv256_build()
        except Exception as e:   # noqa: BLE001
            b["err"].append(e)
    th = _qkv256_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"] = th


def _qkv256_finish(st):
    # join the build, warm up and check every routed (layer, m) once against FP64 (random rows and one-nonzero probe
    # rows, which must reproduce W's column exactly); route only the m that pass
    b = st.get("qkv256")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["sel"] = {}
    if b["err"] or _qkv256_EXT is None:
        print(f"[proj qkv256] build failed ({b['err'][:1]}): the default path everywhere", flush=True)
        return
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(4129)
    sel = {}
    for layer, (lo_m, hi_m) in _QKV256_ROUTE.items():
        n, k = _QKV256_NK[layer]
        w = st.get(layer)
        if not (isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and tuple(w.shape) == (n, k)
                and w.is_contiguous()):
            continue
        lo_m, hi_m = max(lo_m, 129), min(hi_m, 256)
        wd = w.double()
        ms = set()
        for m in range(lo_m, hi_m + 1):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            npr = min(m // 2, 32)
            cols = torch.randint(0, k, (npr,), generator=g, device=dev)
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _qkv256_launch(x, w, out)
            if rc != 0:
                print(f"[proj qkv256] {layer} m {m}: launch failed ({rc}): the default path", flush=True)
                break
            ref = x.double() @ wd.t()
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            pe = float((out[:npr].double() - wd.t()[cols]).abs().max())
            if err <= 4e-3 and pe == 0.0 and bool(torch.isfinite(out).all().item()):
                ms.add(m)
            else:
                print(f"[proj qkv256] {layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the default path",
                      flush=True)
        del wd
        if ms:
            sel[layer] = frozenset(ms)
    torch.cuda.synchronize()
    b["sel"] = sel
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj qkv256] routed {[(l, len(v)) for l, v in sorted(sel.items())]}; build "
          f"{_qkv256_BUILD.get('s', 0.0):.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _qkv256_run(data, state):
    # qkv_gate at the m in _QKV256_ROUTE that passed the prepare check: this kernel; None elsewhere (the existing path
    # then runs). Branches on shapes, dtype / contiguity metadata and the routing set only.
    b = state.get("qkv256") if isinstance(state, dict) else None
    if b is None or _qkv256_EXT is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    ms = b["sel"].get(layer)
    r = _QKV256_ROUTE.get(layer)
    if ms is None or r is None:
        return None
    M, K = x.shape
    n, k = _QKV256_NK[layer]
    if not (r[0] <= M <= r[1]) or M not in ms or K != k or data["config"].get("n", n) != n:
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    w = state[layer]
    if w.dtype != torch.bfloat16 or not w.is_contiguous() or w.data_ptr() % 16:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _qkv256_launch(x, w, out)
    if rc != 0:
        raise RuntimeError(f"block qkv256 kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block qkv128c: qkv_gate at 65 <= m <= 128 (the verify-16 cell) on a CLUSTER-4 K
# SPLIT over 80-row NON-SWAPPED tiles with TAIL REDISTRIBUTION. 29 W tiles (28 x 80 rows + 1 x 64) x 4 K splits of
# 2048 = 116 CTAs as clusters of 4 (cluster rank = K split; co-residency checked here). Per CTA two consumer
# warpgroups (A = their 64 token rows of the x box, B = the tile's BF16 W, SS-wgmma m64n80k16 with warp-uniform
# descriptors, FP32 accumulators) stream the first 32 - T k-blocks of the CTA's K range through a 6-stage ring (one
# 10 KB packed W bulk copy evict_first + one x TMA box {64 k, m tokens} per stage); x boxes carry NO L2 cache hint
# (no evict_last line anywhere, nothing to release). Rank d owns tokens 64 (d >> 1) .. + 63 x columns 40 (d & 1) ..
# + 39 of the tile: after the main stream every CTA pushes the non-owned cells of its main partial to their owners
# (st.async v4 + remote mbarrier complete_tx into dedicated receive buffers armed at entry, made visible by one relaxed
# cluster arrive at entry + a wait before the first push, rotated destination order), then the owner warpgroup
# computes its own cells over the last T k-blocks of all four K ranges (2 T tail stages of 2 k-blocks: 5 KB of W rows +
# a 64-token x box each, m64n40k16), so the exchange overlaps the tail; it adds the three received partials (sent
# as BF16 pairs and widened to FP32 before the adds) and stores
# BF16 pairs (token < m, column < N). FP32 accumulation throughout; BF16 W repacked once (zero-padded to 29 x 80
# rows, every 128-B row's 16-B chunks swizzled: a lossless permutation checked by unpacking; the pad rows are never
# read); no workspace, counters or state kept across calls; one kernel per call. Every global name starts with _qkv128c_
# (constants _QKV128C_); the extension is proj_qkv128c_*; C++ in namespace qkv128c; state in st["qkv128c"].
import threading as _qkv128c_threading

_QKV128C_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace qkv128c {
#define FD __device__ __forceinline__
FD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FD void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
FD void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
FD void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
FD void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity), "r"(0x989680) : "memory");
}
FD void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
// activation boxes: no L2 cache hint
FD void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
FD uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
FD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
FD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> FD void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> FD void fence_r(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
FD void mma80(float (&d)[40], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
    "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "l"(a), "l"(b));
}
FD void mma40(float (&d)[20], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
    : "l"(a), "l"(b));
}
FD uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
FD void sts128(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
FD float4 lds128f(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
// split-K partials sent to another K split travel as bf16x2 words: two FP32
// partials rounded to BF16 per 32-bit word; the receiver widens them to FP32 (exact) and adds in FP32
FD uint32_t bf16x_pk(float lo, float hi) {   // two FP32 partials -> one bf16x2 word (round to nearest)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
FD float bf16x_lo(uint32_t v) { return __uint_as_float(v << 16); }          // low BF16 half -> FP32
FD float bf16x_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }  // high BF16 half -> FP32
FD void bf16x_st4(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
FD void bf16x_st2(uint32_t raddr, uint32_t a, uint32_t b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               :: "r"(raddr), "r"(a), "r"(b), "r"(rbar) : "memory");
}
FD uint4 bf16x_ld4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
FD uint2 bf16x_ld2(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
FD void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
FD uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

constexpr int WR = 80;                // W rows per tile
constexpr int WB = WR * 128;          // one W stage: 80 rows x 64 k BF16, the 128B-swizzled smem image (10 KB)
constexpr int KBS = 32;               // k-blocks (of 64) per K split: K 8192 / 4
constexpr int CS = 4;                 // cluster size = K splits
constexpr int XB = 2 * 8192;          // x box: 128 token rows x 64 k (the box writes m rows)
constexpr int SSTAGE = XB + WB;       // ring stage [x box][W tile]; a tail stage holds [x a][x b][W a][W b]
constexpr int RSRC = 128 * 40;        // receive bytes per source: [2 v4 pieces][128 owner-warpgroup threads] x 16 B
                                      // + [128] x 8 B of 2-partial words
constexpr int RPHASE_NPH = 3;        // receive phases: pieces [0, B1) of every slice on rbar, [B1, B2) on rbar + 1,
constexpr int RPHASE_B1 = 2;         // [B2, 5) on rbar + 2
constexpr int RPHASE_B2 = 3;
FD constexpr int rphase_bnd(int ph) { return ph <= 0 ? 0 : ph >= RPHASE_NPH ? 5 : ph == 1 ? RPHASE_B1 : RPHASE_B2; }

// W stage blocks are stored [tile][KBS local k-blocks][CS K splits]: the cluster's CS CTAs read adjacent blocks at
// each local step (a lossless permutation of the tile-major pack, made in prepare)
FD size_t _tune_wb(int tile, int kb) {
  return ((size_t)tile * KBS + (size_t)(kb % KBS)) * CS + (size_t)(kb / KBS);
}

template <int ST, int T>
struct Lay {
  static constexpr int RCV = ST * SSTAGE;
  static constexpr int HLP = RCV + (CS - 1) * RSRC;    // the helper warpgroup's tail partial [5][128] x 16 B
  static constexpr int BAR = HLP + 128 * 80;
  static constexpr int TOTAL = BAR + (2 * ST + 1 + RPHASE_NPH) * 8;   // full, empty, one receive barrier per phase
};

// OWN 1: the owner warpgroup takes every tail stage (the helper exits after its pushes); OWN 0: the warpgroups take
// alternate tail stages and the helper hands its partial over through smem.
template <int ST, int T, int OWN>
__global__ void __launch_bounds__(288, 1)
c4t(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tm64, const uint8_t* __restrict__ wpk,
    __nv_bfloat16* __restrict__ out, int M, int N) {
  using L = Lay<ST, T>;
  constexpr int KM = KBS - T;          // main k-blocks per CTA
  constexpr int NS = KM + 2 * T;       // ring stages per CTA
  static_assert(OWN == 0 || 2 * T <= ST, "owner-only tail needs every tail stage in flight at once");
  static_assert(RPHASE_NPH == 3 && 0 < RPHASE_B1 && RPHASE_B1 < RPHASE_B2 && RPHASE_B2 < 5, "every receive phase carries pieces");
  static_assert(RPHASE_B1 <= 2 && RPHASE_B2 - RPHASE_B1 <= 2 && 5 - RPHASE_B2 <= 2, "a phase is one 8-B or 16-B piece of words");
  static_assert(L::TOTAL >= L::BAR + (2 * ST + RPHASE_NPH) * 8, "one barrier slot per receive phase");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* rbar = empty + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = (int)(blockIdx.x & 3u);      // cluster rank (clusters of 4 along x) = K split
  const int tile = (int)(blockIdx.x >> 2);
  const int kb0 = rank * KBS;
  const int wh = rank >> 1, ch = rank & 1;      // owned token half / column half
  const int wrows = min(WR, N - tile * WR);
  const uint32_t wbytes = (uint32_t)wrows * 128u;
  const uint32_t tbytes = (uint32_t)max(0, min(40, wrows - 40 * ch)) * 128u;
  const uint32_t STB = wbytes + (uint32_t)M * 128u;
  const uint32_t STBT = 2u * (tbytes + 8192u);
  if (tid == 256) {   // producer thread: barriers, stage 0 right after its own barrier init
    mbar_init(&full[0], 1);
    mbar_init(rbar, 1);
#pragma unroll
    for (int ph = 1; ph < RPHASE_NPH; ++ph) mbar_init(rbar + ph, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(&full[0], STB);
    bulk_g2s(smem + XB, wpk + _tune_wb(tile, kb0) * WB, wbytes, &full[0], pol_first());
    tma_2d(smem, &tmx, kb0 * 64, 0, &full[0]);
#pragma unroll
    for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 8);
#pragma unroll
    for (int ph = 0; ph < RPHASE_NPH; ++ph)
      mbar_expect_tx(rbar + ph, (uint32_t)((CS - 1) * (rphase_bnd(ph + 1) - rphase_bnd(ph)) * 1024));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid == 256) {   // first-ring stages 1 and 2 (no slot reuse yet), issued right after the barrier
    static_assert(3 <= ST && 3 <= KM, "stages 1 and 2 are main stages of the first ring");
    const uint64_t pw1 = pol_first();
#pragma unroll 1
    for (int is = 1; is < 3; ++is) {
      uint8_t* dst = smem + is * SSTAGE;
      mbar_expect_tx(&full[is], STB);
      bulk_g2s(dst + XB, wpk + _tune_wb(tile, kb0 + is) * WB, wbytes, &full[is], pw1);
      tma_2d(dst, &tmx, (kb0 + is) * 64, 0, &full[is]);
    }
  }
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pw = pol_first();
#pragma unroll 1
      for (int is = 3; is < NS; ++is) {
        const int s = is % ST;
        if (is >= ST) mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
        uint8_t* dst = smem + s * SSTAGE;
        if (is < KM) {
          mbar_expect_tx(&full[s], STB);
          bulk_g2s(dst + XB, wpk + _tune_wb(tile, kb0 + is) * WB, wbytes, &full[s], pw);
          tma_2d(dst, &tmx, (kb0 + is) * 64, 0, &full[s]);
        } else {   // tail stage q = is - KM: tail k-blocks 2 q, 2 q + 1 (k-block tt % T of the last T of K range tt / T)
          mbar_expect_tx(&full[s], STBT);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int tt = 2 * (is - KM) + e, kb = (tt / T) * KBS + KM + tt % T;
            if (tbytes) bulk_g2s(dst + XB + e * 5120, wpk + _tune_wb(tile, kb) * WB + (size_t)ch * 5120, tbytes, &full[s], pw);
            tma_2d(dst + e * 8192, &tm64, kb * 64, 64 * wh, &full[s]);
          }
        }
      }
    }
    return;
  }
  // consumers: warpgroup wg (warp-uniform) = token rows 64 wg .. 64 wg + 63 of the x box
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), t = tid & 127, w4 = t >> 5;
  float acc[40];
#pragma unroll
  for (int i = 0; i < 40; ++i) acc[i] = 0.f;
  constexpr uint64_t DHI = (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
  constexpr uint32_t SD = (uint32_t)(SSTAGE >> 4);
  const uint32_t a0 = ((sbase & 0x3FFFFu) >> 4) | (1u << 16);
  const uint32_t alo = a0 + (uint32_t)wg * 512u;
  const uint32_t blo = a0 + (uint32_t)(XB >> 4);
  constexpr int NFULL = KM - KM % ST;
  auto step = [&](const int it0, const int u) {
    mbar_wait(&full[u], (uint32_t)(it0 / ST) & 1u);
    fence_r(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      mma80(acc, DHI | (uint64_t)(alo + (uint32_t)u * SD + 2u * kk), DHI | (uint64_t)(blo + (uint32_t)u * SD + 2u * kk));
    wg_commit();
    wg_wait<1>();
    fence_r(acc);
    if (it0 + u >= 1 && lane == 0) mbar_arrive(&empty[(u + ST - 1) % ST]);
  };
#pragma unroll 1
  for (int it0 = 0; it0 < NFULL; it0 += ST) {
#pragma unroll
    for (int u = 0; u < ST; ++u) step(it0, u);
  }
#pragma unroll
  for (int u = 0; u < KM - NFULL; ++u) step(NFULL, u);
  wg_wait<0>();
  fence_r(acc);
  if (lane == 0) mbar_arrive(&empty[(KM - 1) % ST]);
  // push the main partial's non-owned cells: warpgroup wg holds the tokens of half wg; their column half c belongs to
  // rank d = 2 wg + c (receiver thread = the same fragment position in d's owner warpgroup wg); rotated order
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peers' receive barriers are armed
  const uint32_t rcv = sbase + (uint32_t)L::RCV;
  {   // phase ph: pieces [rphase_bnd(ph), rphase_bnd(ph + 1)) of every slice to every destination on rbar + ph
    const uint32_t rb = smem_u32(rbar);
#pragma unroll
    for (int ph = 0; ph < RPHASE_NPH; ++ph) {
#pragma unroll
      for (int c0 = 0; c0 < 2; ++c0) {
        const int c = c0 ^ ch;
        const int d = 2 * wg + c;
        if (d == rank) continue;
        const int j = rank < d ? rank : rank - 1;   // my source slot at d
        const uint32_t dst = mapa(rcv + (uint32_t)(j * RSRC) + (uint32_t)t * 16u, (uint32_t)d);
        const uint32_t rbd = mapa(rb + 8u * (uint32_t)ph, (uint32_t)d);
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          if (c2 != c) continue;
          const int bf16x_b0 = rphase_bnd(ph);
          const int bf16x_nb = rphase_bnd(ph + 1) - bf16x_b0;   // 4-partial pieces in this phase (1 or 2)
          const uint32_t bf16x_pd = dst - (uint32_t)t * 16u + 1024u * (uint32_t)bf16x_b0 + (uint32_t)(t * 8 * bf16x_nb);
          uint32_t bf16x_w[4];
#pragma unroll
          for (int i = 0; i < 2 * bf16x_nb; ++i)
            bf16x_w[i] = bf16x_pk(acc[20 * c2 + 4 * bf16x_b0 + 2 * i], acc[20 * c2 + 4 * bf16x_b0 + 2 * i + 1]);
          if (bf16x_nb == 2)
            bf16x_st4(bf16x_pd, bf16x_w[0], bf16x_w[1], bf16x_w[2], bf16x_w[3], rbd);
          else
            bf16x_st2(bf16x_pd, bf16x_w[0], bf16x_w[1], rbd);
        }
      }
    }
  }
  // tail: own cells over the last T k-blocks of all four K ranges (A = the 64-token box, B = 40 W rows)
  float tacc[20];
#pragma unroll
  for (int i = 0; i < 20; ++i) tacc[i] = 0.f;
  if constexpr (OWN != 0) {
    if (wg != wh) return;
#pragma unroll
    for (int q = 0; q < 2 * T; ++q) {
      const int sa = (KM + q) % ST;
      mbar_wait(&full[sa], (uint32_t)((KM + q) / ST) & 1u);
      fence_r(tacc);
      wg_fence();
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma40(tacc, DHI | (uint64_t)(a0 + (uint32_t)sa * SD + (uint32_t)e * 512u + 2u * kk),
                DHI | (uint64_t)(a0 + (uint32_t)sa * SD + 1024u + (uint32_t)e * 320u + 2u * kk));
      wg_commit();
    }
    wg_wait<0>();
    fence_r(tacc);
  } else {
#pragma unroll
    for (int k = 0; k < T; ++k) {
      const int ia = KM + 2 * k + wg, ib = KM + 2 * k + (1 - wg);
      const int sa = ia % ST, sb = ib % ST;
      mbar_wait(&full[sa], (uint32_t)(ia / ST) & 1u);
      fence_r(tacc);
      wg_fence();
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma40(tacc, DHI | (uint64_t)(a0 + (uint32_t)sa * SD + (uint32_t)e * 512u + 2u * kk),
                DHI | (uint64_t)(a0 + (uint32_t)sa * SD + 1024u + (uint32_t)e * 320u + 2u * kk));
      wg_commit();
      wg_wait<0>();
      fence_r(tacc);
      if (lane == 0) mbar_arrive(&empty[sa]);
      mbar_wait(&full[sb], (uint32_t)(ib / ST) & 1u);
      if (lane == 0) mbar_arrive(&empty[sb]);
    }
    const uint32_t hlp = sbase + (uint32_t)L::HLP + (uint32_t)t * 16u;
    if (wg != wh) {
#pragma unroll
      for (int p = 0; p < 5; ++p) sts128(hlp + (uint32_t)(p * 2048), tacc[4 * p], tacc[4 * p + 1], tacc[4 * p + 2], tacc[4 * p + 3]);
    }
    bar_sync(1, 256);
    if (wg != wh) return;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
      const float4 q = lds128f(hlp + (uint32_t)(p * 2048));
      tacc[4 * p] += q.x; tacc[4 * p + 1] += q.y; tacc[4 * p + 2] += q.z; tacc[4 * p + 3] += q.w;
    }
  }
  // owned cells -> BF16 pairs: token 64 wh + 16 w4 + lane / 4 + 8 h, column tile * 80 + 40 ch + 8 i + 2 (lane % 4);
  // column groups [rphase_bnd(ph), rphase_bnd(ph + 1)) after rbar + ph, while the later phases land
  const int cb = tile * WR + 40 * ch;
#pragma unroll
  for (int ph = 0; ph < RPHASE_NPH; ++ph) {
    mbar_wait(rbar + ph, 0);
#pragma unroll
    for (int j = 0; j < CS - 1; ++j) {
      const int bf16x_b0 = rphase_bnd(ph);
      const int bf16x_nb = rphase_bnd(ph + 1) - bf16x_b0;
      const uint32_t bf16x_pa = rcv + (uint32_t)(j * RSRC) + 1024u * (uint32_t)bf16x_b0 + (uint32_t)(t * 8 * bf16x_nb);
      uint32_t bf16x_w[4];
      if (bf16x_nb == 2) {
        const uint4 v = bf16x_ld4(bf16x_pa);
        bf16x_w[0] = v.x; bf16x_w[1] = v.y; bf16x_w[2] = v.z; bf16x_w[3] = v.w;
      } else {
        const uint2 v = bf16x_ld2(bf16x_pa);
        bf16x_w[0] = v.x; bf16x_w[1] = v.y;
      }
#pragma unroll
      for (int i = 0; i < 2 * bf16x_nb; ++i) {
        tacc[4 * bf16x_b0 + 2 * i] += bf16x_lo(bf16x_w[i]);
        tacc[4 * bf16x_b0 + 2 * i + 1] += bf16x_hi(bf16x_w[i]);
      }
    }
#pragma unroll
    for (int c2 = 0; c2 < 2; ++c2) {
      if (c2 != ch) continue;
#pragma unroll
      for (int i = 4 * rphase_bnd(ph); i < 4 * rphase_bnd(ph + 1); ++i) tacc[i] += acc[20 * c2 + i];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = 64 * wh + 16 * w4 + (lane >> 2) + 8 * h;
      if (r < M) {
        __nv_bfloat16* orow = out + (size_t)r * N + cb + 2 * (lane & 3);
#pragma unroll
        for (int i = rphase_bnd(ph); i < rphase_bnd(ph + 1); ++i)
          if (cb + 8 * i < N) *reinterpret_cast<uint32_t*>(orow + 8 * i) = pack_bf2(tacc[4 * i + 2 * h], tacc[4 * i + 2 * h + 1]);
      }
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}

constexpr int K_ST = @ST@, K_T = @T@, K_OWN = @OWN@;
static int smem_bytes() { return Lay<K_ST, K_T>::TOTAL + 1024; }

static cudaLaunchConfig_t make_cfg(int nt, cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(nt * CS));
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = (size_t)smem_bytes();
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cfg;
}

static bool g_attr = false;
static int set_attr() {
  if (g_attr) return 0;
  if (cudaFuncSetAttribute(c4t<K_ST, K_T, K_OWN>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes()) != cudaSuccess)
    return -3;
  g_attr = true;
  return 0;
}

int launch(int64_t x, int64_t wpk, int64_t out, int M, int N, int K, int64_t stream) {
  if (get_encode()) return -1;
  if (N % 8 || K != CS * KBS * 64 || M < 65 || M > 128) return -4;
  const int nt = (N + WR - 1) / WR;
  if (nt * CS > 132) return -5;
  if (set_attr()) return -3;
  CUtensorMap map, map64;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)M};
  cuuint32_t box64[2] = {64u, 64u};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 1000 + (int)r;
  r = g_encode(&map64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box64, estr,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 2000 + (int)r;
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = make_cfg(nt, reinterpret_cast<cudaStream_t>(stream), at);
  cudaError_t e = cudaLaunchKernelEx(&cfg, c4t<K_ST, K_T, K_OWN>, map, map64, reinterpret_cast<const uint8_t*>(wpk),
                                     reinterpret_cast<__nv_bfloat16*>(out), M, N);
  return e == cudaSuccess ? 0 : (int)e;
}

int resident(int N) {   // co-resident clusters of 4 at the kernel's real smem and threads, and the clusters needed
  if (set_attr()) return -3;
  cudaLaunchAttribute at[1];
  const int nt = (N + WR - 1) / WR;
  cudaLaunchConfig_t cfg = make_cfg(nt, 0, at);
  int nc = 0;
  if (cudaOccupancyMaxActiveClusters(&nc, c4t<K_ST, K_T, K_OWN>, &cfg) != cudaSuccess) return -4;
  return nc * 1000 + nt;
}
}  // namespace qkv128c
'''

_QKV128C_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace qkv128c {
int launch(int64_t x, int64_t wpk, int64_t out, int M, int N, int K, int64_t stream);
int resident(int N);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &qkv128c::launch, "qkv128c: cluster-4 K split with tail redistribution");
  m.def("resident", &qkv128c::resident, "qkv128c: 1000 x co-resident clusters of 4 + clusters needed");
}
'''

# kernel configuration (ring stages, tail k-blocks per K range, owner-only tail)
_QKV128C_CFG = {"ST": 6, "T": 1, "OWN": 0}
# routing table: layer -> (m_lo, m_hi) that _qkv128c_run claims (narrow it with a one-line edit; the kernel serves
# 65 <= m <= 128 only)
_QKV128C_ROUTE = {"qkv_gate": (65, 128)}
_QKV128C_NK = {"qkv_gate": (2304, 8192)}
_qkv128c_EXT = None
_qkv128c_BUILD = {}


def _qkv128c_build(verbose=False):
    global _qkv128c_EXT
    if _qkv128c_EXT is None:
        import hashlib
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"]
        if verbose:
            flags.append("-Xptxas=-v")
        src = _QKV128C_CU
        for k, v in _QKV128C_CFG.items():
            src = src.replace("@" + k + "@", str(int(v)))
        name = "proj_qkv128c_" + hashlib.sha1(src.encode()).hexdigest()[:12]
        _qkv128c_EXT = load_inline(name=name, cpp_sources=[_QKV128C_CPP], cuda_sources=[src], extra_cuda_cflags=flags,
                                  extra_include_paths=[inc], no_implicit_headers=True, verbose=verbose)
        _qkv128c_BUILD["s"] = time.perf_counter() - t0
    return _qkv128c_EXT


def _qkv128c_pack(w):
    # w [N, K] bf16 -> [NT][K/64][80 rows][64] (N zero-padded to NT * 80 rows): every 128-B row's 16-B chunk c stored
    # at c ^ (r % 8), the 128B-swizzled smem image of one 80-row tile per (tile, k-block). A lossless permutation of
    # the values (the pad rows are never read), checked by unpacking; None if the check fails.
    n, k = w.shape
    nt, kb = (n + 79) // 80, k // 64
    wp = torch.zeros((nt * 80, k), dtype=w.dtype, device=w.device)
    wp[:n] = w
    v = wp.view(nt, 80, kb, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(80, device=w.device).view(80, 1)
    p = torch.arange(8, device=w.device).view(1, 8)
    idx = (p ^ (r % 8)).view(1, 1, 80, 8, 1).expand(nt, kb, 80, 8, 8)
    u = torch.gather(v, 3, idx).contiguous()
    del v, wp
    back = torch.empty_like(u)
    back.scatter_(3, idx, u)
    ok = torch.equal(back.permute(0, 2, 1, 3, 4).reshape(nt * 80, k)[:n], w)
    del back
    if not ok or kb % 4:
        return None
    # block order [tile][kb / 4 local k-blocks][4 K splits] (the kernel's _tune_wb), checked by inverting it
    g = u.view(nt, 4, kb // 4, 80, 8, 8).permute(0, 2, 1, 3, 4, 5).contiguous()
    ok = torch.equal(g.permute(0, 2, 1, 3, 4, 5).reshape(u.shape), u)
    del u
    return g.view(-1) if ok else None


def _qkv128c_prepare(st):
    # start the build in a thread (it overlaps the other blocks' builds) and repack qkv_gate (BF16, lossless permutation)
    b = {"plan": {}, "w": {}, "t0": time.perf_counter(), "err": []}
    st["qkv128c"] = b

    def _bld():
        try:
            _qkv128c_build()
        except Exception as e:   # noqa: BLE001
            b["err"].append(e)
    th = _qkv128c_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"] = th
    for layer in _QKV128C_ROUTE:
        n, k = _QKV128C_NK[layer]
        w = st.get(layer)
        u = None
        if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and tuple(w.shape) == (n, k) and w.is_cuda:
            try:
                u = _qkv128c_pack(w.contiguous())
            except Exception as e:   # noqa: BLE001
                print(f"[proj qkv128c] {layer}: pack failed ({type(e).__name__}): the other paths", flush=True)
        if u is not None:
            b["w"][layer] = u
    b["t_prep"] = time.perf_counter() - b["t0"]


def _qkv128c_launch(b, layer, x, out):
    n, k = _QKV128C_NK[layer]
    return b["ext"].launch(x.data_ptr(), b["w"][layer].data_ptr(), out.data_ptr(), x.shape[0], n, k,
                           torch.cuda.current_stream(x.device).cuda_stream)


def _qkv128c_finish(st):
    # join the build, check co-residency (29 clusters of 4 in one wave), warm up and check every routed (layer, m) once
    # against FP64 (random rows and one-nonzero probe rows, which must reproduce W's column exactly); route only the m
    # that pass
    b = st.get("qkv128c")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["plan"] = {}
    if b["err"] or _qkv128c_EXT is None:
        print(f"[proj qkv128c] build failed ({b['err'][:1]}): the other paths everywhere", flush=True)
        return
    b["ext"] = _qkv128c_EXT
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(4129)
    plan = {}
    for layer, (lo_m, hi_m) in _QKV128C_ROUTE.items():
        lo_m, hi_m = max(lo_m, 65), min(hi_m, 128)
        if layer not in b["w"] or lo_m > hi_m:
            continue
        n, k = _QKV128C_NK[layer]
        res = b["ext"].resident(n)
        if res < 0 or res // 1000 < res % 1000:
            print(f"[proj qkv128c] {layer}: the grid cannot be co-resident ({res}): the other paths", flush=True)
            continue
        w = st[layer]
        wd = w.double()
        ms = set()
        for m in range(lo_m, hi_m + 1):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            npr = min(m // 2, 32)
            cols = torch.randint(0, k, (npr,), generator=g, device=dev)
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _qkv128c_launch(b, layer, x, out)
            if rc != 0:
                print(f"[proj qkv128c] {layer} m {m}: launch failed ({rc}): the other paths", flush=True)
                break
            ref = x.double() @ wd.t()
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            pe = float((out[:npr].double() - wd.t()[cols]).abs().max())
            if err <= 4e-3 and pe == 0.0 and bool(torch.isfinite(out).all().item()):
                ms.add(m)
            else:
                print(f"[proj qkv128c] {layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the other paths",
                      flush=True)
        del wd
        if ms:
            plan[layer] = frozenset(ms)
    torch.cuda.synchronize()
    b["plan"] = plan
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj qkv128c] routed {[(l, len(p)) for l, p in sorted(plan.items())]}; build "
          f"{_qkv128c_BUILD.get('s', 0.0):.1f} s, prepare {b['t_prep']:.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _qkv128c_run(data, state):
    # qkv_gate at the m in _QKV128C_ROUTE that passed the prepare check: this kernel; None elsewhere (the other paths then
    # run). Branches on shapes, dtype / contiguity metadata and the routing set only.
    b = state.get("qkv128c") if isinstance(state, dict) else None
    if b is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    p = b["plan"].get(layer)
    r = _QKV128C_ROUTE.get(layer)
    if p is None or r is None:
        return None
    M, K = x.shape
    n, k = _QKV128C_NK[layer]
    if not (r[0] <= M <= r[1]) or M not in p or K != k or data["config"].get("n", n) != n:
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _qkv128c_launch(b, layer, x, out)
    if rc != 0:
        raise RuntimeError(f"block qkv128c kernel failed: {rc} ({layer}, m {M})")
    return out



# ============================================================================================================
# block tk16 (9 <= m <= 16: pooler, unpooler): block quad32's TMA-ring weight stream on its q9 quad code with a
# 16-token tile (TK16: RS-wgmma m64n16k16, x boxes of m rows; instances 7 / 8 of _QUAD32_INST, the same S, KBH and
# packed stage blocks as quad32's 32-token pooler / unpooler instances, so nothing new is packed). Its cells are checked
# in _quad32_finish like every quad32 cell; outside them (or when quad32 refused a matrix) the call falls through to
# block quad16 (bq). Every global name starts with _tk16_ / _TK16_.
_TK16_ROUTE = {"pooler": (16, 16), "unpooler": (9, 16), "qkv_gate": (9, 16)}   # per m: the pooler is faster at m 16 only
_TK16_PLAN16 = {"pooler": (7, 62), "unpooler": (8, 0), "qkv_gate": (9, 42)}   # layer -> (quad32 instance id, KBH): m <= 16


def _tk16_run(data, state):
    """Block quad32's kernel for a routed (layer, m) at m <= 16 (its TK16 instance), or None (block quad16 then runs).
    Branches on shapes and the routing set built in prepare only."""
    lo, hi = _TK16_ROUTE.get(data["config"]["layer"], (1, 0))
    if not lo <= data["x"].shape[0] <= hi:
        return None
    return _quad32_run(data, state)


# ============================================================================================================
# block q9var (block quad32's q9 stage chunks read per stage size; pooler / unpooler): the same lossless q9 quad code
# with R = 512 - E16 (E16: the smallest multiple of 4 that leaves every stage <= E16 escapes), packed in BASE's chunk
# shape [escape area 4 EA][main 11520] (EA = E16 rounded up to 32: 128-B aligned chunks). The area holds the static
# LUT words 512 - EA .. R - 1 (a whole-chunk BASE-mode read lands a complete LUT: the 64-token instances read it so), a
# zero pad, and stage s's e4 = max(4, 4 ceil(esc_s / 4)) escape words right-aligned, coded 512 - e4 + i. At m <= 32
# quad32's producer reads per stage the aligned main part and the area's last 4 e4 bytes (region A: 4 E16) with a
# per-CTA trim table (one byte per stage, after the 2048-B LUT); the consumer sees BASE's slot image for every
# referenced word. The packer re-decodes every stage from its bytes for both read modes and compares every bit of w;
# any failure or more than the cap's escapes -> BASE's q9 packer -> BASE's paths. The packer is quad32's
# _quad32_pack_q9(w, q9var=True) (in-place option; q9var=False is byte-identical to BASE). Names: _q9var_ / _Q9VAR_.
_Q9VAR_ROUTE = {"pooler": (9, 32), "unpooler": (9, 32)}   # q9v-packed layers; q9v reads at m in the band (m <= 32)
_Q9VAR_TRIM = {"pooler": (9, 32), "unpooler": (9, 32)}    # trimmed escape reads (else whole 4 E16 areas) at m in the band
_Q9VAR_TW = 64   # trim-table bytes per CTA (= Q9VAR_TW in quad32's source): stages 0..63 of a CTA


def _q9var_layer(w, layer, kid, kbh):
    """q9v-packed state of one layer for quad32 instance kid (S, its SM's stage order): u = the chunks in the kernel's
    stage order, lut = [2048-B LUT][per-CTA trim table]; None (BASE's q9 packer then runs) on refusal."""
    try:
        S, ST, PRO, SM = _QUAD32_INST[kid][:4]
        n, k = _QUAD32_NK[layer]
        if SM < 1 or tuple(w.shape) != (n, k):
            return None
        NT, KB = n // 64, k // 64
        KBH = kbh if S > 1 else KB
        pk = _quad32_pack_q9(w, q9var=True)
        if pk is None:
            return None
        dev = w.device
        G = SM if SM > 1 else 0   # grouped instances: the common stages of G consecutive CTAs together
        order = _quad32_stage_order(NT, KB, S, KBH, dev, G)
        if order is None:
            return None
        pk["u"] = pk.pop("blk")[order].contiguous().view(-1)
        e4 = pk.pop("e4")[order]
        ncta = NT * S
        ncom = (KBH if S > 1 else KB) // 2
        gl, tl = [], []
        for b in range(ncta):
            split, ntb = b % S, b // S
            nst = ((KB - split * KBH) if split == S - 1 else KBH) // 2
            if nst > _Q9VAR_TW:
                return None
            for i in range(nst):
                gl.append(((b // G * G * ncom + i * G + b % G) if G else i * ncta + b) if i < ncom
                          else ncom * ncta + (i - ncom) * NT + ntb)
                tl.append(b * _Q9VAR_TW + i)
        g = torch.tensor(gl, dtype=torch.int64, device=dev)
        if g.numel() != order.numel() or not torch.equal(torch.sort(g).values, torch.arange(order.numel(), device=dev)):
            return None
        tab = torch.zeros(ncta * _Q9VAR_TW, dtype=torch.uint8, device=dev)
        tab[torch.tensor(tl, dtype=torch.int64, device=dev)] = (e4[g] // 4).to(torch.uint8)
        pk["lut"] = torch.cat([pk["lut"], tab]).contiguous()
        pk["q9var"] = True
        pk["mean_b"] = float(11520 + 4 * e4.double().mean().item())
        return pk
    except Exception:  # noqa: BLE001 - any failure: BASE's q9 packer runs
        return None


def _q9var_esc4x(p, layer, m):
    """quad32's esc4 kernel argument. BASE-packed layer: esc4. q9v-packed layer: q9v reads at m in _Q9VAR_ROUTE's band
    (4 E16 | bit 16, | bit 17 = whole 4 E16 areas outside _Q9VAR_TRIM's band), else BASE-mode whole chunks (4 EA)."""
    if not p.get("q9var"):
        return p["esc4"]
    lo, hi = _Q9VAR_ROUTE.get(layer, (1, 0))
    if not lo <= m <= min(hi, 32):
        return p["area"]
    tlo, thi = _Q9VAR_TRIM.get(layer, (1, 0))
    return p["esc4"] | (1 << 16) | (0 if tlo <= m <= thi else 1 << 17)


# ============================================================================================================
# block qkvpair: qkv_gate at 129 <= m <= 256 (the verify-32 cell, m 256) on a 2-CTA-cluster K PAIR over 128-token
# x tiles: 32 W tiles (72 rows) x 2 token tiles (R = ceil(m / 2) rows) x 2 K halves (4096 each) = 128 CTAs as 64
# clusters of 2 (cluster rank = K half). Per CTA one producer warp issues each ring stage (one W box 72 x 64 k + one
# x box R x 64 k, TMA from the packed BF16 W (below) and the ORIGINAL row-major BF16 x, SWIZZLE_128B, NO L2 cache
# hint on either, so nothing
# is marked evict_last) from one elect.sync block with carried shared-window addresses, 8 stages (the first 3 from a short block right
# after the CTA barrier and the cluster arrive, the rest from its loop); two consumer
# warpgroups (warpgroup c = token rows 64 c .. 64 c + 63 of the x box) both read the SAME W stage, 4 SS-wgmma
# m64n72k16 per stage each, one rolled loop body with carried descriptors, FP32 accumulators; the last 6 k-blocks
# run as an unrolled staggered tail: the warpgroup that pushes runs its own alone first, issues its push and then
# releases the owner warpgroup (named barrier 1), which runs its own while the push lands (same wgmmas, k order and
# sums). Pair reduce-scatter:
# rank r owns token half r; its other warpgroup pushes its 36 FP32 partials per thread (18,432 B) into the partner's
# receive buffer (outside the ring, laid out [warp][piece][lane]: 4,608 B per warp) by st.async + remote mbarrier
# complete_tx as soon as its accumulators are final, columns 0..39 (10,240 B) on the partner's first receive barrier
# and columns 40..71 (8,192 B) on its second; both receive barriers are initialised and armed at entry and published
# by fence.mbarrier_init.release.cluster + barrier.cluster.arrive.relaxed (every thread); every push follows
# barrier.cluster.wait; each owner warp waits the first receive barrier, adds its columns 0..39, converts them once
# to BF16, stages them over its own already-read bytes of the receive buffer and stores them, then waits the second
# barrier (so no CTA exits before its partner's push has landed) and does the same for columns 40..71 (16-byte row
# stores of the rows < m; no cross-warp barrier). x rows past R in a box are stale smem that feed
# only token rows that are never stored. W is packed once in prepare into contiguous 72 x 64 boxes,
# [k-block][W tile][72 rows][64 k] (a lossless permutation, checked exactly), so a stage's W box is one contiguous
# 9,216-B read (row-major boxes, 72 rows at a 16 KB pitch, ran slower and less predictably); no workspace, counter
# or state between
# calls; one kernel per call. ORDER OF THE WORK: a cluster launch places the CTAs on the SMs in a different order
# from a launch without clusters, and in the natural work order it ran ~5 us slower than
# the same CTAs launched without clusters; prepare therefore launches a tiny probe kernel with the same resources
# with and without the cluster attribute, reads the SM of every CTA (%smid) and builds a 64-entry table cluster
# index -> (W tile, token tile) that gives each cluster the work the non-cluster launch would have placed on its SMs.
# The table is derived from the hardware placement only (never from any input), is checked to be a permutation of
# the 64 pairs, and only orders the work: every table computes the same result. Every routed m is checked in
# prepare against FP64 (random rows and one-nonzero probe rows that must reproduce W's column exactly). Every global
# name starts with _qkvpair_ (constants _QKVPAIR_); the extension is proj_qkvpair; C++ in namespace qkvpair;
# state in st["qkvpair"].
import threading as _qkvpair_threading

# routing table: layer -> (m_lo, m_hi) that _qkvpair_run claims (narrow it with a one-line edit)
_QKVPAIR_ROUTE = {"qkv_gate": (129, 256)}
_QKVPAIR_NK = {"qkv_gate": (2304, 8192)}
# the compiled instance: (ring stages, template bits; bit value 1 is not used)
_QKVPAIR_INST = (8, 0)
_qkvpair_EXT = None
_qkvpair_BUILD = {}

_QKVPAIR_CU = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace qkvpair {
#define KPD __device__ __forceinline__
constexpr int BN = 72, N_ = 2304, K_ = 8192, KBH = K_ / 128, NWT = N_ / BN, NPAIR = 2 * NWT;
constexpr int WB = BN * 128;          // W box: 72 rows x 64 k (9,216 B, 128B swizzle)
constexpr int XB = 128 * 128;         // x box: up to 128 token rows x 64 k (16,384 B)
constexpr int STAGE = WB + XB;        // 25,600 = 25 x 1024
constexpr int NA = BN / 2;            // 36 FP32 accumulators per thread
constexpr int RSPLIT_N0 = 40;              // columns 0..39 go to the partner's first receive barrier
constexpr int RSPLIT_A0 = RSPLIT_N0 / 2;   // = 20 accumulators = pieces 0..4
constexpr int PAIRTAIL_F = 3;   // ring stages warp 8 issues right after the CTA barrier; < ST
constexpr int PAIRTAIL_L = 6;   // tail k-blocks each warpgroup runs alone (the pushing one first); < ST
constexpr int RCV = 128 * NA * 4;     // receive buffer: [9 v4 pieces][128 threads] x 16 B = 18,432 B
constexpr int OS = BN * 2 + 16;       // staging row pitch (bytes); 64 rows = 10,240 B, inside the receive buffer
static_assert(STAGE % 1024 == 0, "stage alignment");
static_assert(64 * OS <= RCV, "staging fits in the receive buffer");

KPD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
KPD void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
KPD void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nKPW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra KPW_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
KPD void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
KPD void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
// one ring stage, issued by the whole producer warp: elect.sync picks the lane that issues the W box, the x box and
// the arrive.expect_tx of the stage's full barrier (no L2 cache hint on either box)
KPD void stage_issue(uint32_t dst, uint64_t mw, uint64_t mx, uint32_t bar, int k, int wrow, int xrow, uint32_t tx,
                     int wk) {
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n"
               "@P cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%9, %5}], [%3];\n"
               "@P cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%6], [%2, {%4, %7}], [%3];\n"
               "@P mbarrier.arrive.expect_tx.shared::cta.b64 _, [%3], %8;\n}\n"
               :: "r"(dst), "l"(mw), "l"(mx), "r"(bar), "r"(k), "r"(wrow), "r"(dst + (uint32_t)WB), "r"(xrow),
                  "r"(tx), "r"(wk) : "memory");
}
KPD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
KPD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> KPD void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
KPD void fence_acc(float (&a)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
KPD uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
KPD uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
KPD void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
KPD float4 lds128f(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
KPD void mma72(float (&d)[NA], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
               "%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "l"(a), "l"(b));
}

struct Perm { uint8_t p[NPAIR]; };   // cluster index -> pair index 2 * (W tile) + (token tile)

template <int ST>
struct Lay {
  static constexpr int RCVO = ST * STAGE;            // receive buffer (outside the ring), later the staging tile
  static constexpr int BAR = RCVO + RCV;             // full[ST], empty[ST], receive barrier
  static constexpr int TOTAL = BAR + (2 * ST + 2) * 8;   // + the second receive barrier
};

template <int ST, int V>
__global__ void __launch_bounds__(288, 1)
kp_main(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmxl,
        const __grid_constant__ CUtensorMap tmw, __nv_bfloat16* __restrict__ out, int M, int R,
        unsigned long long* __restrict__ unused, const __grid_constant__ Perm perm) {
  using L = Lay<ST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-aligned ring base computed on the shared-window offset (every derived address stays warp-uniform)
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = smem_u32(smem);
  const uint32_t rcv = sb + (uint32_t)L::RCVO;
  const uint32_t fullb = sb + (uint32_t)L::BAR, emptyb = fullb + 8u * ST, rbar = emptyb + 8u * ST;
  const int tid = threadIdx.x;
  const int kh = (int)(blockIdx.x & 1u);          // cluster rank (clusters of 2 along x) = K half = owned token half
  const int pq = (int)perm.p[blockIdx.x >> 1];
  const int wt = pq >> 1, tt = pq & 1;
  const int rows = tt ? M - R : R;                // valid token rows of this tile (>= 1)
  const CUtensorMap* xmap = tt ? &tmxl : &tmx;
  if (tid == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmw) : "memory");
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(fullb + 8u * s, 1); mbar_init(emptyb + 8u * s, 8); }
    mbar_init(rbar, 1);
    mbar_init(rbar + 8u, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(rbar, (uint32_t)(RSPLIT_A0 * 512));          // armed for the partner's columns 0..39 (10,240 B)
    mbar_expect_tx(rbar + 8u, (uint32_t)((NA - RSPLIT_A0) * 512));   // and its columns 40..71 (8,192 B)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // warp-uniform role split: warp 8 = producer, warps 0..7 = consumer warpgroups 0 / 1
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  static_assert(PAIRTAIL_F >= 1 && PAIRTAIL_F < ST && PAIRTAIL_F < KBH, "first fill");
  if (warp >= 8) {   // warp 8: the first PAIRTAIL_F ring stages (a first fill: no empty wait)
    const uint64_t mw = reinterpret_cast<uint64_t>(&tmw), mx = reinterpret_cast<uint64_t>(xmap);
    const int wrow = (kh * KBH * NWT + wt) * BN, xrow = tt * R, k0 = kh * (KBH * 64);   // packed W row of k-block 0
    const uint32_t tx = (uint32_t)WB + (uint32_t)rows * 128u;
#pragma unroll 1
    for (int it = 0; it < PAIRTAIL_F; ++it)
      stage_issue(sb + (uint32_t)(it * STAGE), mw, mx, fullb + 8u * (uint32_t)it, k0 + it * 64,
                  wrow + it * (NWT * BN), xrow, tx, 0);
  }
  if (warp == 8) {
    const uint64_t mw = reinterpret_cast<uint64_t>(&tmw), mx = reinterpret_cast<uint64_t>(xmap);
    const int wrow = (kh * KBH * NWT + wt) * BN, xrow = tt * R, k0 = kh * (KBH * 64);   // packed W row of k-block 0
    const uint32_t tx = (uint32_t)WB + (uint32_t)rows * 128u;
    uint32_t dst = sb + (uint32_t)(PAIRTAIL_F * STAGE), bar = fullb + 8u * PAIRTAIL_F,
             ebar = emptyb + 8u * PAIRTAIL_F, rpar = 0;   // the ring state after the first fill
    int s = PAIRTAIL_F;
#pragma unroll 1
    for (int it = PAIRTAIL_F; it < KBH; ++it) {
      if (it >= ST) mbar_wait(ebar, rpar ^ 1u);
      stage_issue(dst, mw, mx, bar, k0 + it * 64, wrow + it * (NWT * BN), xrow, tx, 0);
      if (++s == ST) { s = 0; dst = sb; bar = fullb; ebar = emptyb; rpar ^= 1u; }
      else { dst += (uint32_t)STAGE; bar += 8u; ebar += 8u; }
    }
    return;
  }
  const int c = warp >> 2, lane = tid & 31, w4 = warp & 3, t = tid & 127;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  {
    constexpr uint64_t DHI = (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62) | (uint64_t(1) << 16);
    const uint64_t da0 = DHI | (uint64_t)(((sb + (uint32_t)WB + (uint32_t)c * 8192u) & 0x3FFFFu) >> 4);  // A = x rows
    const uint64_t db0 = DHI | (uint64_t)((sb & 0x3FFFFu) >> 4);                                       // B = W box
    constexpr uint64_t SD = (uint64_t)(STAGE >> 4);
    uint64_t da = da0, db = db0;
    uint32_t s = 0, par = 0, prev = 0;
#pragma unroll 1
    for (int it = 0; it < KBH - PAIRTAIL_L; ++it) {
      mbar_wait(fullb + 8u * s, par);
      fence_acc(acc);
      wg_fence();
      mma72(acc, da, db);
      mma72(acc, da + 2, db + 2);
      mma72(acc, da + 4, db + 4);
      mma72(acc, da + 6, db + 6);
      wg_commit();
      wg_wait<1>();
      fence_acc(acc);
      // the previous stage's group is complete: release it (both warpgroups' 8 warps arrive), unless never refilled
      if (lane == 0 && it >= 1 && it - 1 + ST < KBH) mbar_arrive(emptyb + 8u * prev);
      prev = s;
      if (++s == (uint32_t)ST) { s = 0; par ^= 1u; da = da0; db = db0; } else { da += SD; db += SD; }
    }
    // tail, k-blocks KBH - PAIRTAIL_L .. KBH - 1: no stage is refilled after k-block KBH - ST and PAIRTAIL_L < ST,
    // so no empty arrival is due here and no stage is held longer. The pushing warpgroup (c != kh) runs its tail
    // first, while the owner warpgroup waits (named barrier 1); it releases the owner once its push is issued.
    static_assert(PAIRTAIL_L >= 1 && PAIRTAIL_L < ST, "tail");
    if (c == kh) asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int j = 0; j < PAIRTAIL_L; ++j) {
      const int it = KBH - PAIRTAIL_L + j;
      const uint32_t ts = (uint32_t)(it % ST), tp = (uint32_t)((it / ST) & 1);
      const uint64_t to = (uint64_t)ts * SD;
      mbar_wait(fullb + 8u * ts, tp);
      fence_acc(acc);
      wg_fence();
      mma72(acc, da0 + to, db0 + to);
      mma72(acc, da0 + to + 2, db0 + to + 2);
      mma72(acc, da0 + to + 4, db0 + to + 4);
      mma72(acc, da0 + to + 6, db0 + to + 6);
      wg_commit();
      if (c != kh) {   // the pushing warpgroup waits group by group; the owner queues its tail groups back to back
        wg_wait<1>();
        fence_acc(acc);
      }
    }
  }
  wg_wait<0>();
  fence_acc(acc);
  if (c != kh) {
    // these 64 tokens belong to the partner (rank c): push the partial as soon as it is final
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barrier is armed
    const uint32_t dst = mapa(rcv + (uint32_t)(t >> 5) * 4608u + (uint32_t)(t & 31) * 16u, (uint32_t)c);   // [warp][piece][lane]
    const uint32_t rbd = mapa(rbar, (uint32_t)c);
    const uint32_t rbd1 = mapa(rbar + 8u, (uint32_t)c);   // pieces 5..8 complete the partner's second receive barrier
#pragma unroll
    for (int p = 0; p < NA / 4; ++p)
      st_async4(dst + (uint32_t)(p * 512), acc[4 * p], acc[4 * p + 1], acc[4 * p + 2], acc[4 * p + 3],
                p < RSPLIT_A0 / 4 ? rbd : rbd1);
    asm volatile("bar.arrive 1, 256;" ::: "memory");   // the push is issued: release the owner
    return;
  }
  // owner: add the partner's partial (same fragment positions), one BF16 rounding, 16-byte row stores. The receive
  // buffer is [warp][piece][lane] x 16 B: each warp reads only its own 4,608 B, stages its own 16 rows (144-B pitch)
  // over the first 2,304 B of that region (bytes only this warp has read) and stores them: no cross-warp barrier.
  // The partner pushes columns 0..39 (pieces 0..4, rbar) before columns 40..71 (pieces 5..8, rbar + 8): columns
  // 0..39 are added, staged and stored while the rest lands (their staging bytes lie below piece 5).
  const uint32_t rw0 = rcv + (uint32_t)w4 * 4608u + (uint32_t)lane * 16u;
  const int rbase = 64 * kh + 16 * w4, col0 = wt * BN;
  uint8_t* OT = smem + L::RCVO + w4 * 4608;
  const int mi = lane >> 3, rr = lane & 7, hh = mi & 1;
  constexpr int P0 = RSPLIT_A0 / 4, P1 = BN / 8 - RSPLIT_A0 / 4;   // 16-byte chunks per row: 5 + 4
  mbar_wait(rbar, 0);
#pragma unroll
  for (int p = 0; p < P0; ++p) {
    const float4 q = lds128f(rw0 + (uint32_t)(p * 512));
    acc[4 * p] += q.x; acc[4 * p + 1] += q.y; acc[4 * p + 2] += q.z; acc[4 * p + 3] += q.w;
  }
  __syncwarp();   // every lane of this warp has read pieces 0..4: the staging below reuses their bytes
#pragma unroll
  for (int j = 0; j + 1 < P0; j += 2) {   // column groups 0..3
    const int jj = j + (mi >> 1);
    const uint32_t addr = smem_u32(OT + (8 * hh + rr) * (BN * 2) + jj * 16);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
  }
  {
    constexpr int j = P0 - 1;   // column group 4
    const uint32_t addr = smem_u32(OT + (8 * hh + rr) * (BN * 2) + j * 16);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};"
                 :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])) : "memory");
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < (16 * P0 + 31) / 32; ++i) {
    const int idx = i * 32 + lane;
    if (idx < 16 * P0) {
      const int rw = idx / P0, cc = idx - (idx / P0) * P0;
      if (rbase + rw < rows) {
        const uint4 v = *reinterpret_cast<const uint4*>(OT + rw * (BN * 2) + cc * 16);
        *reinterpret_cast<uint4*>(out + (size_t)(tt * R + rbase + rw) * N_ + col0 + cc * 8) = v;
      }
    }
  }
  mbar_wait(rbar + 8u, 0);
#pragma unroll
  for (int p = P0; p < NA / 4; ++p) {
    const float4 q = lds128f(rw0 + (uint32_t)(p * 512));
    acc[4 * p] += q.x; acc[4 * p + 1] += q.y; acc[4 * p + 2] += q.z; acc[4 * p + 3] += q.w;
  }
#pragma unroll
  for (int j = P0; j + 1 < BN / 8; j += 2) {   // column groups 5..8
    const int jj = j + (mi >> 1);
    const uint32_t addr = smem_u32(OT + (8 * hh + rr) * (BN * 2) + jj * 16);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < (16 * P1 + 31) / 32; ++i) {
    const int idx = i * 32 + lane;
    if (idx < 16 * P1) {
      const int rw = idx / P1, cc = P0 + idx - (idx / P1) * P1;
      if (rbase + rw < rows) {
        const uint4 v = *reinterpret_cast<const uint4*>(OT + rw * (BN * 2) + cc * 16);
        *reinterpret_cast<uint4*>(out + (size_t)(tt * R + rbase + rw) * N_ + col0 + cc * 8) = v;
      }
    }
  }
}

// placement probe (prepare only): the same block size and dynamic smem as kp_main; thread 0 records the CTA's SM
// and holds the SM for ~40k cycles so that every CTA of the grid is resident at the same time, as in kp_main
template <int ST>
__global__ void __launch_bounds__(288, 1) kp_where(int* __restrict__ sm) {
  if (threadIdx.x == 0) {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    sm[blockIdx.x] = (int)s;
    const long long c0 = clock64();
    while (clock64() - c0 < 40000) { }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static int get_encode() {
  if (g_encode) return 0;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) return -1;
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  return 0;
}
// row-major [rows, cols] BF16 -> 2D map with a {64, box_rows} box, 128B swizzle, L2 promotion 128B
static int make_map(CUtensorMap* map, const void* p, int rows, int cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2u};
  cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = g_encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, estr,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : 1000 + (int)r;
}
template <int ST>
static int smem_of() { return Lay<ST>::TOTAL + 1024; }
static cudaLaunchConfig_t make_cfg(int smem, bool cluster, cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(2 * NPAIR));
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = cluster ? 1 : 0;
  return cfg;
}
static uint8_t g_perm[NPAIR];
static bool g_perm_ok = false;
int set_perm(int64_t ptr) {   // ptr: host int32[64]; accepted only if it is a permutation of 0..63
  const int32_t* q = reinterpret_cast<const int32_t*>(ptr);
  bool seen[NPAIR] = {false};
  for (int i = 0; i < NPAIR; ++i) {
    if (q[i] < 0 || q[i] >= NPAIR || seen[q[i]]) return -1;
    seen[q[i]] = true;
  }
  for (int i = 0; i < NPAIR; ++i) g_perm[i] = (uint8_t)q[i];
  g_perm_ok = true;
  return 0;
}
template <int ST, int V>
static int set_attr() {
  static bool attr = false;
  if (attr) return 0;
  if (cudaFuncSetAttribute(kp_main<ST, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<ST>()) != cudaSuccess ||
      cudaFuncSetAttribute(kp_where<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<ST>()) != cudaSuccess) {
    cudaGetLastError();
    return -6;
  }
  attr = true;
  return 0;
}
template <int ST, int V>
static int launch_t(const void* x, const void* w, void* out, int M, cudaStream_t st, unsigned long long* unused) {
  if (M < 129 || M > 256) return -4;
  if ((reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(w) & 15) || (reinterpret_cast<uintptr_t>(out) & 15))
    return -5;
  if (!g_perm_ok) return -8;
  if (set_attr<ST, V>()) return -6;
  const int R = (M + 1) / 2, last = M - R;   // two token tiles of R and m - R rows; each box has exactly its rows
  CUtensorMap mx, mxl, mw;
  int rc = make_map(&mx, x, M, K_, R);
  if (rc) return rc;
  if (last != R) {
    rc = make_map(&mxl, x, M, K_, last);
    if (rc) return rc;
  } else {
    mxl = mx;
  }
  rc = make_map(&mw, w, 2 * KBH * NWT * BN, 64, BN);   // W packed [k-block][W tile][72][64]
  if (rc) return rc;
  Perm perm;
  for (int i = 0; i < NPAIR; ++i) perm.p[i] = g_perm[i];
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = make_cfg(smem_of<ST>(), true, st, at);
  cudaError_t e = cudaLaunchKernelEx(&cfg, kp_main<ST, V>, mx, mxl, mw, reinterpret_cast<__nv_bfloat16*>(out), M, R,
                                     unused, perm);
  return e == cudaSuccess ? 0 : (int)e;
}
template <int ST, int V>
static int where_t(int* sm, int cluster, cudaStream_t st) {
  if (set_attr<ST, V>()) return -6;
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = make_cfg(smem_of<ST>(), cluster != 0, st, at);
  cudaError_t e = cudaLaunchKernelEx(&cfg, kp_where<ST>, sm);
  return e == cudaSuccess ? 0 : (int)e;
}
template <int ST, int V>
static int resident_t() {   // co-resident 2-CTA clusters at kp_main's real smem and threads
  if (set_attr<ST, V>()) return -6;
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = make_cfg(smem_of<ST>(), true, 0, at);
  int nc = 0;
  if (cudaOccupancyMaxActiveClusters(&nc, kp_main<ST, V>, &cfg) != cudaSuccess) { cudaGetLastError(); return -4; }
  return nc;
}
@@LIST@@
int launch(int64_t x, int64_t w, int64_t out, int M, int ST, int V, int64_t stream, int64_t unused) {
  if (get_encode()) return -1;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  unsigned long long* d = reinterpret_cast<unsigned long long*>(unused);
#define QKVPAIR_CASE(st, v) if (ST == st && V == v) return launch_t<st, v>(reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(w), reinterpret_cast<void*>(out), M, s, d);
  QKVPAIR_LIST(QKVPAIR_CASE)
  return -2;
}
int where(int64_t sm, int cluster, int ST, int V, int64_t stream) {
#define QKVPAIR_WHERE(st, v) if (ST == st && V == v) return where_t<st, v>(reinterpret_cast<int*>(sm), cluster, reinterpret_cast<cudaStream_t>(stream));
  QKVPAIR_LIST(QKVPAIR_WHERE)
  return -2;
}
int resident(int ST, int V) {
#define QKVPAIR_RES(st, v) if (ST == st && V == v) return resident_t<st, v>();
  QKVPAIR_LIST(QKVPAIR_RES)
  return -2;
}
}  // namespace qkvpair
'''

_QKVPAIR_CPP = r'''
#include <pybind11/pybind11.h>
#include <cstdint>
namespace qkvpair {
int launch(int64_t x, int64_t w, int64_t out, int M, int ST, int V, int64_t stream, int64_t unused);
int where(int64_t sm, int cluster, int ST, int V, int64_t stream);
int set_perm(int64_t ptr);
int resident(int ST, int V);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &qkvpair::launch, "qkvpair: qkv_gate K-pair GEMM at 129 <= m <= 256");
  m.def("where", &qkvpair::where, "qkvpair: SM of every CTA of a launch with / without clusters (prepare only)");
  m.def("set_perm", &qkvpair::set_perm, "qkvpair: set the cluster -> (W tile, token tile) table (a permutation)");
  m.def("resident", &qkvpair::resident, "qkvpair: co-resident 2-CTA clusters");
}
'''


def _qkvpair_build():
    global _qkvpair_EXT
    if _qkvpair_EXT is None:
        from torch.utils.cpp_extension import CUDA_HOME
        t0 = time.perf_counter()
        inc = (CUDA_HOME or "/usr/local/cuda") + "/include"
        src = _QKVPAIR_CU.replace("@" + "@LIST@" + "@", "#define QKVPAIR_LIST(X) X(%d, %d)" % _QKVPAIR_INST)
        _qkvpair_EXT = load_inline(name="proj_qkvpair", cpp_sources=[_QKVPAIR_CPP], cuda_sources=[src],
                                   extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                                   extra_include_paths=[inc], no_implicit_headers=True, verbose=False)
        _qkvpair_BUILD["s"] = time.perf_counter() - t0
    return _qkvpair_EXT


def _qkvpair_launch(x, w, out):
    return _qkvpair_EXT.launch(x.data_ptr(), w.data_ptr(), out.data_ptr(), x.shape[0], _QKVPAIR_INST[0],
                               _QKVPAIR_INST[1], torch.cuda.current_stream(x.device).cuda_stream, 0)


def _qkvpair_table(dev):
    # the work order (prepare only, from the hardware placement, never from any input): the SM of every CTA of a
    # cluster launch and of a non-cluster launch with kp_main's resources; cluster i takes the (W tile, token tile)
    # pair that the non-cluster launch ran on one of its two SMs; pairs left over fill the rest in order. Returns a
    # permutation of the 64 pairs, or None.
    ext = _qkvpair_EXT
    sm = torch.full((2, 128), -1, dtype=torch.int32, device=dev)
    s = torch.cuda.current_stream(dev).cuda_stream
    for cl in (1, 0):
        if ext.where(sm[cl].data_ptr(), cl, _QKVPAIR_INST[0], _QKVPAIR_INST[1], s) != 0:
            return None
    torch.cuda.synchronize()
    smc, smn = sm[1].tolist(), sm[0].tolist()
    if min(smc) < 0 or min(smn) < 0:
        return None
    sm2p = {}
    for cta, sid in enumerate(smn):
        sm2p.setdefault(sid, cta >> 1)
    perm, used = [-1] * 64, set()
    for i in range(64):
        for sid in (smc[2 * i], smc[2 * i + 1]):
            p = sm2p.get(sid)
            if p is not None and p not in used:
                perm[i] = p
                used.add(p)
                break
    rest = [p for p in range(64) if p not in used]
    for i in range(64):
        if perm[i] < 0:
            perm[i] = rest.pop(0)
    return perm


def _qkvpair_prepare(st):
    # start the build in a thread (it overlaps the other blocks' builds); W is packed in finish
    b = {"sel": {}, "t0": time.perf_counter(), "err": []}
    st["qkvpair"] = b

    def _bld():
        try:
            _qkvpair_build()
        except Exception as e:   # noqa: BLE001
            b["err"].append(e)
    th = _qkvpair_threading.Thread(target=_bld, daemon=True)
    th.start()
    b["thread"] = th


def _qkvpair_finish(st):
    # join the build, check that all 64 clusters are co-resident, build the work order, then check every routed
    # (layer, m) once against FP64 (random rows and one-nonzero probe rows, which must reproduce W's column exactly);
    # route only the m that pass (everything else stays on the existing paths)
    b = st.get("qkvpair")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    b["thread"].join()
    b["sel"] = {}
    if b["err"] or _qkvpair_EXT is None:
        print(f"[proj qkvpair] build failed ({b['err'][:1]}): the existing paths everywhere", flush=True)
        return
    dev = st["router"].device
    nres = _qkvpair_EXT.resident(_QKVPAIR_INST[0], _QKVPAIR_INST[1])
    if nres < 64:
        print(f"[proj qkvpair] only {nres} co-resident 2-CTA clusters: the existing paths", flush=True)
        return
    perm = _qkvpair_table(dev)
    pt = torch.tensor(perm if perm is not None else [-1] * 64, dtype=torch.int32)
    if perm is None or _qkvpair_EXT.set_perm(pt.data_ptr()) != 0:
        print("[proj qkvpair] placement probe failed: the existing paths", flush=True)
        return
    g = torch.Generator(device=dev).manual_seed(4130)
    sel = {}
    for layer, (lo_m, hi_m) in _QKVPAIR_ROUTE.items():
        n, k = _QKVPAIR_NK[layer]
        w = st.get(layer)
        if not (isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and tuple(w.shape) == (n, k)
                and w.is_contiguous()):
            continue
        # W packed once into contiguous 72 x 64 boxes [k-block][W tile][72][64] (a permutation, checked exactly)
        wp = w.view(n // 72, 72, k // 64, 64).permute(2, 0, 1, 3).contiguous()
        if not torch.equal(wp.permute(1, 2, 0, 3).reshape(n, k), w):
            print(f"[proj qkvpair] {layer}: W pack check failed: the existing paths", flush=True)
            continue
        b.setdefault("wp", {})[layer] = wp
        lo_m, hi_m = max(lo_m, 129), min(hi_m, 256)
        wd = w.double()
        ms = set()
        for m in range(lo_m, hi_m + 1):
            x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
            # one-nonzero probe rows in every warpgroup's token rows of both token tiles
            rr = sorted({0, 1, 31, 63, 64, 100, (m + 1) // 2 - 1, (m + 1) // 2, (m + 1) // 2 + 64, m - 1} & set(range(m)))
            pr = torch.tensor(rr, device=dev)
            cols = torch.randint(0, k, (len(rr),), generator=g, device=dev)
            x[pr] = 0.0
            x[pr, cols] = 1.0
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rc = _qkvpair_launch(x, wp, out)
            if rc != 0:
                print(f"[proj qkvpair] {layer} m {m}: launch failed ({rc}): the existing paths", flush=True)
                break
            ref = x.double() @ wd.t()
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            pe = float((out[pr].double() - wd.t()[cols]).abs().max())
            if err <= 4e-3 and pe == 0.0 and bool(torch.isfinite(out).all().item()):
                ms.add(m)
            else:
                print(f"[proj qkvpair] {layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): the existing "
                      "paths", flush=True)
        del wd
        if ms:
            sel[layer] = frozenset(ms)
    torch.cuda.synchronize()
    b["sel"] = sel
    b["t_finish"] = time.perf_counter() - t0
    print(f"[proj qkvpair] routed {[(l, len(v)) for l, v in sorted(sel.items())]}; co-resident clusters {nres}; "
          f"build {_qkvpair_BUILD.get('s', 0.0):.1f} s, finish {b['t_finish']:.1f} s", flush=True)


def _qkvpair_run(data, state):
    # qkv_gate at the m in _QKVPAIR_ROUTE that passed the prepare check: this kernel; None elsewhere (the existing
    # paths then run). Branches on shapes, dtype / contiguity metadata and the routing set only.
    b = state.get("qkvpair") if isinstance(state, dict) else None
    if b is None or _qkvpair_EXT is None:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    ms = b["sel"].get(layer)
    r = _QKVPAIR_ROUTE.get(layer)
    if ms is None or r is None:
        return None
    M, K = x.shape
    n, k = _QKVPAIR_NK[layer]
    if not (r[0] <= M <= r[1]) or M not in ms or K != k or data["config"].get("n", n) != n:
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    w = (b.get("wp") or {}).get(layer)   # the packed W of this state
    if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or not w.is_contiguous() or w.data_ptr() % 16:
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _qkvpair_launch(x, w, out)
    if rc != 0:
        raise RuntimeError(f"block qkvpair kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block bq8 (m <= 8: the pooler; qkv_gate at m 8): a TMA ring (per stage one bulk copy of the packed W block, L2
# evict_first, + TMA boxes of x (64 k x m rows, 128-B swizzle, no L2 hint); two consumer warpgroups on alternate stages;
# mma.sync m16n8k16). qkv_gate: 64-row tiles x 128-k stages, the CTA's x range in smem, K split over clusters of 3
# whose helpers push FP32 partials into the owner by DSMEM. The pooler (the "S1" form): one CTA per 32-row tile and
# the whole K (no cluster), 32 x 256 stages whose slots also carry their x tiles, partials summed in smem. W is the
# lossless 11.25-bit quad code "bq" (block quad16's code) -- except the S1 form's LAST stage, which comes as raw BF16
# A fragments (16 KB per CTA, appended to the coded blocks) so the tail runs no decode: per
# weight its low byte and sign, per quad (4 weights of one A-fragment low-byte word) a 9-bit index into a table of
# quad words (byte i = E[7:1]): [0, G) the matrix's most frequent quads, [G, 512) the table's own. 16 tables per CTA
# (consumer warp x stage half), built in smem from 2 bulk copies; 11,520-B stage blocks; no exceptions. The packer
# re-decodes every bit; a table over the own cap or a failed FP64 check keeps the default path. Names _bq8_,
# extension projbq8, namespace bq8, state st["bq8"].
import threading as _bq8_threading

_BQ8_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace bq8 {
#define BQD __device__ __forceinline__
#define AV asm volatile

BQD uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
BQD void mbar_init(uint64_t* b, uint32_t c) { AV("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(b)), "r"(c)); }
BQD void mbar_tx(uint64_t* b, uint32_t n) {
  AV("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su(b)), "r"(n) : "memory");
}
BQD void mbar_arrive(uint64_t* b) { AV("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(b)) : "memory"); }
BQD void mbar_wait(uint64_t* b, uint32_t ph) {
  AV("{\n.reg .pred P1;\nBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra BW_%=;\n}\n"
     :: "r"(su(b)), "r"(ph), "r"(0x989680) : "memory");
}
BQD void bulk(void* d, const void* s, uint32_t n, uint64_t* b, uint64_t pol) {
  AV("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
     :: "r"(su(d)), "l"(s), "r"(n), "r"(su(b)), "l"(pol) : "memory");
}
BQD void bulk_nh(void* d, const void* s, uint32_t n, uint64_t* b) {
  AV("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
     :: "r"(su(d)), "l"(s), "r"(n), "r"(su(b)) : "memory");
}
BQD void tma_2d(void* d, const CUtensorMap* m, int c0, int c1, uint64_t* b) {
  AV("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
     :: "r"(su(d)), "l"(m), "r"(su(b)), "r"(c0), "r"(c1) : "memory");
}
BQD uint64_t pol_first() { uint64_t p; AV("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
BQD uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; AV("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
BQD void st_async4(uint32_t ra, float a, float b, float c, float d, uint32_t rb) {
  AV("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
     :: "r"(ra), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rb) : "memory");
}
BQD void bar_sync(int id, int n) { AV("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
BQD uint4 lds128(uint32_t a) {
  uint4 v;
  AV("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
BQD uint2 lds64(uint32_t a) { uint2 v; AV("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }
BQD uint32_t lds16(uint32_t a) { unsigned short v; AV("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory"); return v; }
BQD uint32_t lds32t(uint32_t a) { uint32_t v; asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }   // table
BQD void sts128(uint32_t a, uint4 v) {
  AV("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
BQD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
BQD void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  AV("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
BQD void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  AV("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int KS = 2, SLOT = 11520, WB = 2880, XT = 1024, NTAB = 16, TSB = 7808;
// SLOT = 64 rows x 128 k x 11.25 bits = [warp 4][WB: low bytes [4][lane][16 B], codes [lane][4 w], signs [lane][2 w],
// code tail [lane][u16]]; XT = x tile (8 rows x 64 k, 128-B swizzle); TSB = table staging (G + 16 own parts)
template <int S, int ST, int XKB>
struct Lay {   // from the 2048-B aligned base: tables (address = code * 4 | base), x tiles, slots, staging, partials
  static constexpr int TB = 0, XR = NTAB * 2048, SL = XR + XKB * XT, TS = SL + ST * SLOT, XCH = TS + TSB;
  static constexpr int GB = XCH + 2048, BAR = GB + (S > 1 ? S - 1 : 0) * 4096, TOTAL = BAR + (2 * ST + 2) * 8;
};

struct Words { uint4 l0, l1, l2, l3, cw; uint2 sg; uint32_t c4; };

BQD Words ldw(uint32_t sa, int lane) {   // the lane's words of the warp's 2,880-B part of a stage block
  Words w;
  w.l0 = lds128(sa + lane * 16);
  w.l1 = lds128(sa + 512 + lane * 16);
  w.l2 = lds128(sa + 1024 + lane * 16);
  w.l3 = lds128(sa + 1536 + lane * 16);
  w.cw = lds128(sa + 2048 + lane * 16);
  w.sg = lds64(sa + 2560 + lane * 8);
  w.c4 = lds16(sa + 2816 + lane * 2);
  return w;
}

template <int ST>
BQD Words loadq(int is, uint32_t sw, uint64_t* empty, int lane) {   // the lane's words, then the slot goes back
  const int s = is % ST;
  const Words w = ldw(sw + (uint32_t)(s * SLOT), lane);
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[s]);
  return w;
}

// quad n = (k16 step n / 2, half n % 2): code n at bit 9 n of the code words, signs at bits 8 i + 7 - n % 8 of sign
// word n / 8 -> the stage's 8 A fragments
BQD void decq(const Words& w, uint32_t lutoff, uint32_t (&a)[8][4]) {
  const uint32_t C[5] = {w.cw.x, w.cw.y, w.cw.z, w.cw.w, w.c4};
  const uint32_t SG[2] = {w.sg.x, w.sg.y};
  const uint32_t LW[16] = {w.l0.x, w.l0.y, w.l0.z, w.l0.w, w.l1.x, w.l1.y, w.l1.z, w.l1.w,
                           w.l2.x, w.l2.y, w.l2.z, w.l2.w, w.l3.x, w.l3.y, w.l3.z, w.l3.w};
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int p = 9 * n, k = p >> 5, sh = p & 31;
    uint32_t v;
    if (sh + 9 <= 32) v = sh >= 2 ? (C[k] >> (sh - 2)) : (C[k] << (2 - sh));
    else v = __funnelshift_r(C[k], C[k + 1], sh - 2);
    const uint32_t e = lds32t((v & 0x7FCu) | lutoff);
    const uint32_t hq = e | ((SG[n >> 3] << (n & 7)) & 0x80808080u);
    a[n >> 1][2 * (n & 1)] = prmt(LW[n], hq, 0x5140u);
    a[n >> 1][2 * (n & 1) + 1] = prmt(LW[n], hq, 0x7362u);
  }
}

// the warp's two tables (tb, tb + 2048) from the staging ts: [0, G) global, [G, G + LM) own (os, os + 4 LM)
BQD void tabs(uint64_t* tbar, uint32_t ts, uint32_t tb, uint32_t os, int G, int LM, int lane) {
  mbar_wait(tbar, 0);
  const int GQ = G >> 2, LQ = LM >> 2;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int u = lane + 32 * i;
      if (u < GQ) sts128(tb + h * 2048 + u * 16, lds128(ts + u * 16));
      else if (u - GQ < LQ) sts128(tb + h * 2048 + u * 16, lds128(os + (uint32_t)(h * LM * 4) + (u - GQ) * 16));
    }
  }
  __syncwarp();
}

// the stage's decode and 8 MMAs (B = x by ldmatrix from the swizzled tiles)
BQD void compq(const Words& w, int is, uint32_t sxr, uint32_t lutoff, float (&acc)[4], float (&acc2)[4], int lane) {
  uint32_t a[8][4];
  decq(w, lutoff, a);
  const uint32_t sxb = sxr + (uint32_t)(is * KS * XT);
  const int r = lane & 7, mi = lane >> 3;
  const uint32_t o0 = (uint32_t)(r * 128 + ((mi ^ r) << 4)), o1 = (uint32_t)(r * 128 + (((4 + mi) ^ r) << 4));
#pragma unroll
  for (int u = 0; u < KS; ++u) {
    uint32_t b[8];
    ldsm4(sxb + u * XT + o0, b[0], b[1], b[2], b[3]);
    ldsm4(sxb + u * XT + o1, b[4], b[5], b[6], b[7]);
    mma16816(acc, a[4 * u + 0], b[0], b[1]);
    mma16816(acc2, a[4 * u + 1], b[2], b[3]);
    mma16816(acc, a[4 * u + 2], b[4], b[5]);
    mma16816(acc2, a[4 * u + 3], b[6], b[7]);
  }
}

// grid NT * S (S > 1: clusters of a tile's K splits, rank S - 1 = owner, it also takes the k-blocks past (S - 1) KBH);
// 288 threads: warpgroups 0-1 consume alternate stages, warp 8 lane 0 produces. Stage blocks in grid stage-major
// order; gt = GR replicas of the G global quad words; ot = [NT * S][16][LM]; table (wg * 4 + w4) * 2 + (stage >= nst / 2).
// NPW: partials per helper CTA (1: warpgroup 1 hands over to warpgroup 0, which pushes).
template <int S, int ST, int XKB, int NPW>
__global__ void __launch_bounds__(288, 1)
wgq(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, const uint32_t* __restrict__ gt,
    const uint32_t* __restrict__ ot, __nv_bfloat16* __restrict__ out, int G, int LM, int GR, int M, int N, int K,
    int NT, int KB, int KBH) {
  static_assert(ST >= 4 && ST % 2 == 0, "an even ring of >= 4 stages (alternating warpgroups)");
  using L = Lay<S, ST, XKB>;
  constexpr bool CLU = S > 1;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((2048u - (su(smem_raw) & 2047u)) & 2047u);
  const uint32_t sbase = su(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* pbar = empty + ST;
  uint64_t* tbar = pbar + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = CLU ? (int)blockIdx.x % S : 0;
  const int nt = CLU ? (int)blockIdx.x / S : (int)blockIdx.x;
  const bool owner = split == S - 1;
  const int kb0 = split * KBH;
  const int nst = (owner ? KB - kb0 : KBH) / KS;
  const uint32_t STB = (uint32_t)(SLOT + KS * M * 128);
  const int ncom = (S > 1 ? KBH : KB) / KS;
  const uint32_t GBY = (uint32_t)G * 4u, OBY = (uint32_t)(NTAB * LM) * 4u;
  auto wsrc = [&](int is) -> const uint8_t* {
    if (is < ncom) return wpk + ((size_t)is * (NT * S) + blockIdx.x) * SLOT;
    return wpk + ((size_t)ncom * (NT * S) + (size_t)(is - ncom) * NT + nt) * SLOT;
  };
  if (tid == 256) {   // producer: table words and stage 0 right after their barriers' init, then the other barriers
    mbar_init(&full[0], 1);
    mbar_init(pbar, 1);
    mbar_init(tbar, 1);
    AV("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint64_t pw = pol_first();
    mbar_tx(tbar, GBY + OBY);
    bulk_nh(smem + L::TS, gt + (size_t)(blockIdx.x % GR) * G, GBY, tbar);
    bulk(smem + L::TS + GBY, ot + (size_t)blockIdx.x * (NTAB * LM), OBY, tbar, pw);
    mbar_tx(&full[0], STB);
    bulk(smem + L::SL, wsrc(0), SLOT, &full[0], pw);
#pragma unroll
    for (int u = 0; u < KS; ++u) tma_2d(smem + L::XR + u * XT, &tmx, (kb0 + u) * 64, 0, &full[0]);
#pragma unroll
    for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 4);
    if constexpr (CLU) {
      if (owner) mbar_tx(pbar, (uint32_t)((S - 1) * NPW * 2048));   // armed before the cluster barrier
    }
    AV("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (CLU) AV("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pw = pol_first();
#pragma unroll 1
      for (int is = 1; is < nst; ++is) {
        const int s = is % ST;
        if (is >= ST) mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
        mbar_tx(&full[s], STB);
        bulk(smem + L::SL + s * SLOT, wsrc(is), SLOT, &full[s], pw);
#pragma unroll
        for (int u = 0; u < KS; ++u) tma_2d(smem + L::XR + (is * KS + u) * XT, &tmx, (kb0 + is * KS + u) * 64, 0, &full[s]);
      }
    }
    return;
  }
  const int wg = tid >> 7, t = tid & 127, w4 = t >> 5;
  const int tab0 = (wg * 4 + w4) * 2;
  tabs(tbar, sbase + (uint32_t)L::TS, sbase + (uint32_t)(L::TB + tab0 * 2048),
       sbase + (uint32_t)L::TS + GBY + (uint32_t)(tab0 * LM) * 4u, G, LM, lane);
  const uint32_t sw = sbase + (uint32_t)(L::SL + w4 * WB);
  const uint32_t sxr = sbase + (uint32_t)L::XR;
  const uint32_t lut0 = sbase + (uint32_t)(L::TB + tab0 * 2048), lut1 = lut0 + 2048u;
  const int hs = nst >> 1;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int is = wg; is < nst; is += 2) {
    mbar_wait(&full[is % ST], (uint32_t)((is / ST) & 1));
    const Words w = loadq<ST>(is, sw, empty, lane);
    compq(w, is, sxr, is < hs ? lut0 : lut1, acc, acc2, lane);
  }
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = acc[i] + acc2[i];
  float4* XC = reinterpret_cast<float4*>(smem + L::XCH);   // warpgroup 1's partial -> warpgroup 0
  if (wg > 0) XC[t] = make_float4(v[0], v[1], v[2], v[3]);
  bar_sync(1, 256);
  if (wg > 0) return;
  const int g = lane >> 2, q = lane & 3;
  const int r0 = 16 * w4 + g;
  {
    const float4 p = XC[t];
    v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
  }
  if constexpr (CLU) {
    if (NPW == 1 && !owner) {   // helper: push the FP32 partial into the owner's slot `split`
      AV("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      const uint32_t la = su(smem + L::GB + split * 2048) + (uint32_t)t * 16u;
      st_async4(mapa(la, (uint32_t)(S - 1)), v[0], v[1], v[2], v[3], mapa(su(pbar), (uint32_t)(S - 1)));
      return;
    }
    mbar_wait(pbar, 0);   // every helper partial has landed
#pragma unroll
    for (int h = 0; h < (S - 1) * NPW; ++h) {
      const float4 p = reinterpret_cast<const float4*>(smem + L::GB + h * 2048)[t];
      v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
  }
  __nv_bfloat16* o = out + (size_t)nt * 64 + r0;   // BF16 from registers: rows r0 (+ 8), tokens 2 q, 2 q + 1 (< M)
  if (2 * q < M) {
    o[(size_t)(2 * q) * N] = __float2bfloat16_rn(v[0]);
    o[(size_t)(2 * q) * N + 8] = __float2bfloat16_rn(v[2]);
  }
  if (2 * q + 1 < M) {
    o[(size_t)(2 * q + 1) * N] = __float2bfloat16_rn(v[1]);
    o[(size_t)(2 * q + 1) * N + 8] = __float2bfloat16_rn(v[3]);
  }
}

// S1 form (no cluster): one CTA = one 32-row tile x the whole K; stage = 32 rows x 256 k (the same 11,520-B block,
// warp w4 = (rows 16 (w4 >> 1), k half w4 & 1)); each slot carries its 4 x tiles (4 KB) before the W block; the
// warps' FP32 partials are summed in shared memory (no DSMEM exchange).
constexpr int SLOT1 = 16384;
template <int ST>
struct Lay1 {
  static constexpr int TB = 0, SL = NTAB * 2048, TS = SL + ST * SLOT1, RD = TS + TSB, BAR = RD + 8 * 512;
  static constexpr int TOTAL = BAR + (2 * ST + 2) * 8;
};

template <int ST, int TM>
__global__ void __launch_bounds__(288, 1)
wgs1(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ wpk, const uint32_t* __restrict__ gt,
     const uint32_t* __restrict__ ot, __nv_bfloat16* __restrict__ out, int G, int LM, int GR, int M, int N, int K,
     int NT) {
  static_assert(ST >= 4 && ST % 2 == 0, "an even ring of >= 4 stages (alternating warpgroups)");
  using L = Lay1<ST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((2048u - (su(smem_raw) & 2047u)) & 2047u);
  const uint32_t sbase = su(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR);
  uint64_t* empty = full + ST;
  uint64_t* tbar = empty + ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nt = (int)blockIdx.x;
  const int nst = K / 256;
  const uint32_t STB = (uint32_t)(SLOT + 4 * M * 128);
  const uint32_t GBY = (uint32_t)G * 4u, OBY = (uint32_t)(NTAB * LM) * 4u;
  auto wsrc = [&](int is) -> const uint8_t* { return wpk + ((size_t)is * NT + nt) * SLOT; };
  constexpr bool TRAW = (TM & 2) != 0;   // the last stage as raw BF16 A fragments (block RWB + 16384 b)
  constexpr int RWO = (L::TOTAL + 127) & ~127;
  const size_t RWB = (size_t)NT * nst * SLOT;
  if (tid == 256) {
    mbar_init(&full[0], 1);
    mbar_init(tbar, 1);
    AV("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint64_t pw = pol_first();
    mbar_tx(tbar, GBY + OBY);
    bulk_nh(smem + L::TS, gt + (size_t)(blockIdx.x % GR) * G, GBY, tbar);
    bulk(smem + L::TS + GBY, ot + (size_t)blockIdx.x * (NTAB * LM), OBY, tbar, pw);
    mbar_tx(&full[0], STB);
    bulk(smem + L::SL + 4096, wsrc(0), SLOT, &full[0], pw);
#pragma unroll
    for (int u = 0; u < 4; ++u) tma_2d(smem + L::SL + u * XT, &tmx, u * 64, 0, &full[0]);
#pragma unroll
    for (int s = 1; s < ST; ++s) mbar_init(&full[s], 1);
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(&empty[s], 4);
    AV("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 256) {   // stage 1 (a free slot, no empty wait: issued right after the barrier)
    const uint64_t pw = pol_first();
    const int nfirst = nst < 2 ? nst : 2;
#pragma unroll 1
    for (int is = 1; is < nfirst; ++is) {
      if (TRAW && is == nst - 1) {
        mbar_tx(&full[is], STB + (16384u - SLOT));
        bulk(smem + RWO, wpk + RWB + (size_t)blockIdx.x * 16384u, 16384u, &full[is], pw);
      } else {
        mbar_tx(&full[is], STB);
        bulk(smem + L::SL + is * SLOT1 + 4096, wsrc(is), SLOT, &full[is], pw);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) tma_2d(smem + L::SL + is * SLOT1 + u * XT, &tmx, (is * 4 + u) * 64, 0, &full[is]);
    }
  }
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pw = pol_first();
#pragma unroll 1
      for (int is = 2; is < nst; ++is) {
        const int s = is % ST;
        if (is >= ST) mbar_wait(&empty[s], (uint32_t)(((is / ST) - 1) & 1));
        if (TRAW && is == nst - 1) {   // 16 KB of raw A fragments into their own buffer; the x tiles into the slot
          mbar_tx(&full[s], STB + (16384u - SLOT));
          bulk(smem + RWO, wpk + RWB + (size_t)blockIdx.x * 16384u, 16384u, &full[s], pw);
        } else {
          mbar_tx(&full[s], STB);
          bulk(smem + L::SL + s * SLOT1 + 4096, wsrc(is), SLOT, &full[s], pw);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) tma_2d(smem + L::SL + s * SLOT1 + u * XT, &tmx, (is * 4 + u) * 64, 0, &full[s]);
      }
    }
    return;
  }
  const int wg = tid >> 7, t = tid & 127, w4 = t >> 5, kh = w4 & 1;
  const int tab0 = (wg * 4 + w4) * 2;
  tabs(tbar, sbase + (uint32_t)L::TS, sbase + (uint32_t)(L::TB + tab0 * 2048),
       sbase + (uint32_t)L::TS + GBY + (uint32_t)(tab0 * LM) * 4u, G, LM, lane);
  const uint32_t lut0 = sbase + (uint32_t)(L::TB + tab0 * 2048), lut1 = lut0 + 2048u;
  const int hs = nst >> 1;
  const int r = lane & 7, mi = lane >> 3;
  const uint32_t o0 = (uint32_t)(r * 128 + ((mi ^ r) << 4)), o1 = (uint32_t)(r * 128 + (((4 + mi) ^ r) << 4));
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int is = wg; is < nst - (TRAW ? 1 : 0); is += 2) {
    const int s = is % ST;
    mbar_wait(&full[s], (uint32_t)((is / ST) & 1));
    const uint32_t sb = sbase + (uint32_t)(L::SL + s * SLOT1);
    const Words w = ldw(sb + 4096u + (uint32_t)(w4 * WB), lane);
    uint32_t b[2][8];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t xb = sb + (uint32_t)((2 * kh + u) * XT);
      ldsm4(xb + o0, b[u][0], b[u][1], b[u][2], b[u][3]);
      ldsm4(xb + o1, b[u][4], b[u][5], b[u][6], b[u][7]);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);   // words and x fragments are in registers: the slot goes back
    uint32_t a[8][4];
    decq(w, is < hs ? lut0 : lut1, a);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      mma16816(acc, a[4 * u + 0], b[u][0], b[u][1]);
      mma16816(acc2, a[4 * u + 1], b[u][2], b[u][3]);
      mma16816(acc, a[4 * u + 2], b[u][4], b[u][5]);
      mma16816(acc2, a[4 * u + 3], b[u][6], b[u][7]);
    }
  }
  if constexpr (TRAW) {   // the last stage: x fragments + raw A fragments [warp][k16 step][lane] -> 8 MMAs
    const int L = nst - 1, s = L % ST;
    if (wg == (L & 1)) {
      mbar_wait(&full[s], (uint32_t)((L / ST) & 1));
      const uint32_t sb = sbase + (uint32_t)(L::SL + s * SLOT1), ra = sbase + (uint32_t)(RWO + w4 * 4096);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t b[8];
        const uint32_t xb = sb + (uint32_t)((2 * kh + u) * XT);
        ldsm4(xb + o0, b[0], b[1], b[2], b[3]);
        ldsm4(xb + o1, b[4], b[5], b[6], b[7]);
        uint32_t a[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint4 v = lds128(ra + (uint32_t)(((4 * u + j) * 32 + lane) * 16));
          a[j][0] = v.x; a[j][1] = v.y; a[j][2] = v.z; a[j][3] = v.w;
        }
        mma16816(acc, a[0], b[0], b[1]);
        mma16816(acc2, a[1], b[2], b[3]);
        mma16816(acc, a[2], b[4], b[5]);
        mma16816(acc2, a[3], b[6], b[7]);
      }
    }
  }
  // the 8 warps' partials: warp (wg, w4) holds rows 16 (w4 >> 1) + g (+ 8), tokens 2 q (+ 1), k half w4 & 1
  float4* RDp = reinterpret_cast<float4*>(smem + L::RD);
  RDp[(wg * 4 + w4) * 32 + lane] = make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
  bar_sync(1, 256);
  if (wg > 0 || kh > 0) return;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int h = 0; h < 4; ++h) {   // (wg, kh) = (0, 0), (0, 1), (1, 0), (1, 1) for this row half
    const float4 p = RDp[((h >> 1) * 4 + (w4 & 2) + (h & 1)) * 32 + lane];
    v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
  }
  const int g = lane >> 2, q = lane & 3;
  __nv_bfloat16* o = out + (size_t)nt * 32 + 16 * (w4 >> 1) + g;
  if (2 * q < M) {
    o[(size_t)(2 * q) * N] = __float2bfloat16_rn(v[0]);
    o[(size_t)(2 * q) * N + 8] = __float2bfloat16_rn(v[2]);
  }
  if (2 * q + 1 < M) {
    o[(size_t)(2 * q + 1) * N] = __float2bfloat16_rn(v[1]);
    o[(size_t)(2 * q + 1) * N + 8] = __float2bfloat16_rn(v[3]);
  }
}

template <int ST, int TM>
static int run_s1(bool res, const CUtensorMap& map, const uint8_t* W, const uint32_t* GT, const uint32_t* OT,
                  __nv_bfloat16* O, int G, int LM, int GR, int M, int N, int K, cudaStream_t st) {
  const int smem = Lay1<ST>::TOTAL + 2048 + ((TM & 2) ? 16512 : 0), NT = N / 32;
  auto k = wgs1<ST, TM>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  if (res) {
    int nc = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nc, k, 288, smem) == cudaSuccess ? nc : -4;
  }
  if (M > 8 || G < 4 || G % 4 || LM % 4 || LM < 0 || G + LM > 512 || G * 4 + NTAB * LM * 4 > TSB || GR < 1) return -6;
  if (N % 32 || K % 256 || NT > 132 || ((TM & 2) && K < 512)) return -5;
  k<<<NT, 288, smem, st>>>(map, W, GT, OT, O, G, LM, GR, M, N, K, NT);
  return (int)cudaGetLastError();
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

template <int S, int ST, int XKB, int NPW>
static int run_t(bool res, const CUtensorMap& map, const uint8_t* W, const uint32_t* GT, const uint32_t* OT,
                 __nv_bfloat16* O, int G, int LM, int GR, int M, int N, int K, int KBH, cudaStream_t st) {
  // res: 1000 + co-resident clusters (S > 1) or CTAs per SM (S = 1) for an N-row grid; else launch
  const int smem = Lay<S, ST, XKB>::TOTAL + 2048, NT = N / 64, KB = K / 64;
  auto k = wgq<S, ST, XKB, NPW>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(NT * S));
  cfg.blockDim = dim3(288u);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  if (res) {
    int nc = 0;
    if (S > 1) return cudaOccupancyMaxActiveClusters(&nc, k, &cfg) == cudaSuccess ? 1000 + nc : -4;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nc, k, 288, smem) == cudaSuccess ? nc : -4;
  }
  if (M > 8 || G < 4 || G % 4 || LM % 4 || LM < 0 || G + LM > 512 || G * 4 + NTAB * LM * 4 > TSB || GR < 1) return -6;
  if (S == 1) KBH = KB;
  const int nown = KB - (S - 1) * KBH;
  if (KBH < 1 || nown < KBH || NT * S > 132 || KBH % KS || nown % KS || nown > XKB || KBH > XKB) return -5;
  cudaError_t e = cudaLaunchKernelEx(&cfg, k, map, W, GT, OT, O, G, LM, GR, M, N, K, NT, KB, KBH);
  return e == cudaSuccess ? 0 : (int)e;
}

template <int S, int ST, int XKB, int NPW, int TM>
static int run_any(bool res, const CUtensorMap& map, const uint8_t* W, const uint32_t* GT, const uint32_t* OT,
                   __nv_bfloat16* O, int G, int LM, int GR, int M, int N, int K, int KBH, cudaStream_t st) {
  static_assert(S == 0 || TM == 0, "tail modes: S1 form only");
  if constexpr (S == 0) return run_s1<ST, TM>(res, map, W, GT, OT, O, G, LM, GR, M, N, K, st);
  else return run_t<S, ST, XKB, NPW>(res, map, W, GT, OT, O, G, LM, GR, M, N, K, KBH, st);
}

#define BQ8_IDS(X) @IDS@

int launch(int id, int64_t x, int64_t wpk, int64_t gt, int64_t ot, int64_t out, int G, int LM, int GR, int M, int N,
           int K, int KBH, int64_t stream) {
  CUtensorMap map;
  const bool res = M == 0;   // M == 0: the co-residency query for an N-row grid
  if (!res) {
    if (!g_encode) {
      cudaDriverEntryPointQueryResult q;
      void* fn = nullptr;
      if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess
          || q != cudaDriverEntryPointSuccess || !fn) return -1;
      g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
    }
    if (N % 64 || K % 128 || M < 1 || M > 8) return -4;
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2u};
    cuuint32_t box[2] = {64u, (cuuint32_t)M};
    cuuint32_t estr[2] = {1u, 1u};
    CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box,
                          estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 1000 + (int)r;
  }
  switch (id) {
#define BQ8_CASE(ID, S, ST, XKB, NPW, TM) case ID: return run_any<S, ST, XKB, NPW, TM>(res, map, \
      reinterpret_cast<const uint8_t*>(wpk), reinterpret_cast<const uint32_t*>(gt), reinterpret_cast<const uint32_t*>(ot), \
      reinterpret_cast<__nv_bfloat16*>(out), G, LM, GR, M, N, K, KBH, reinterpret_cast<cudaStream_t>(stream));
    BQ8_IDS(BQ8_CASE)
#undef BQ8_CASE
    default: return -2;
  }
}
}  // namespace bq8
"""

_BQ8_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
namespace bq8 {
int launch(int id, int64_t x, int64_t wpk, int64_t gt, int64_t ot, int64_t out, int G, int LM, int GR, int M, int N,
           int K, int KBH, int64_t stream);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("launch", &bq8::launch, "block bq8 (M = 0: co-residency)"); }
"""

_BQ8_ROUTE = {"pooler": (1, 8), "qkv_gate": (8, 8)}   # layer -> (m_lo, m_hi), served only where finish checked it
_BQ8_INST = {1: (3, 6, 44, 1, 0), 2: (0, 8, 0, 1, 2)}  # id -> (S = cluster size (0: the S1 32-row form), ST, x k-blocks kept, NPW,
#                                                         TM: 2 = the S1 last stage as raw BF16 A fragments)
_BQ8_PLAN = {"qkv_gate": (1, 42), "pooler": (2, 0)}   # layer -> (instance id, KBH)
_BQ8_NK = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192)}
_BQ8_G, _BQ8_LCAP, _BQ8_GR = 416, 96, 16          # global quads, own quads per table (cap), global replicas
_bq8_EXT = None


def _bq8_build():
    global _bq8_EXT
    from torch.utils.cpp_extension import CUDA_HOME
    t0 = time.perf_counter()
    ids = " ".join(f"X({i}, {s}, {t}, {xk}, {p}, {tm})" for i, (s, t, xk, p, tm) in sorted(_BQ8_INST.items()))
    _bq8_EXT = load_inline(name="projbq8", cpp_sources=[_BQ8_CPP], cuda_sources=[_BQ8_CU.replace("@IDS@", ids)],
                             extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
                             extra_include_paths=[(CUDA_HOME or "/usr/local/cuda") + "/include"],
                             no_implicit_headers=True, verbose=False)
    return time.perf_counter() - t0


def _bq8_frag(t, s1=False):
    """[N, K] -> [N/64, K/128, 4 warps, 32 lanes, 8 k16 steps, 8 elements] (the kernel's A-fragment order); s1: [N/32,
    K/256, 4 warps (rows 16 (w4 >> 1), k half w4 & 1), ...]."""
    N, K = t.shape
    if s1:
        v = t.view(N // 32, 2, 2, 8, K // 256, 2, 8, 2, 4, 2)   # nt, rh, row half, g, stage, kh, s, k half, q, e
        return v.permute(0, 4, 1, 5, 3, 8, 6, 7, 2, 9).reshape(N // 32, K // 256, 4, 32, 8, 8)
    v = t.view(N // 64, 4, 2, 8, K // 128, 8, 2, 4, 2)   # nt, w4, row half, g, stage, s, k half, q, e
    return v.permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(N // 64, K // 128, 4, 32, 8, 8)


def _bq8_tabid(N, K, S, KBH, dev):
    """Table index [N/64, K/128, 4] (CTA * 16 + (wg * 4 + w4) * 2 + (local stage >= nst / 2)), block order, KBH."""
    if S == 0:   # S1 form: 32-row tiles x 256-k stages, stage-major blocks
        NT, KST = N // 32, K // 256
        gst = torch.arange(KST, device=dev)
        t = ((gst & 1)[None, :, None] * 4 + torch.arange(4, device=dev)[None, None, :]) * 2 + (gst >= KST // 2).long()[None, :, None]
        tab = torch.arange(NT, device=dev)[:, None, None] * 16 + t
        return tab, (torch.arange(NT, device=dev)[None, :] * KST + gst[:, None]).reshape(-1), 0
    NT, KST, KB = N // 64, K // 128, K // 64
    KBH = KB if S == 1 else KBH
    ncom = KBH // 2
    nown = KST - (S - 1) * ncom
    gst = torch.arange(KST, device=dev)
    split = torch.clamp(gst // ncom, max=S - 1)
    loc = gst - split * ncom
    hf = (loc >= torch.where(split == S - 1, nown, ncom) // 2).long()
    t = ((loc & 1)[None, :, None] * 4 + torch.arange(4, device=dev)[None, None, :]) * 2 + hf[None, :, None]
    tab = (torch.arange(NT, device=dev)[:, None] * S + split[None, :])[:, :, None] * 16 + t
    bb = torch.arange(NT * S, device=dev)
    idx = ((bb // S)[None, :] * KST + (bb % S)[None, :] * ncom + torch.arange(ncom, device=dev)[:, None]).reshape(-1)
    if nown > ncom:
        is2 = torch.arange(ncom, nown, device=dev)
        idx = torch.cat([idx, (torch.arange(NT, device=dev)[None, :] * KST + (S - 1) * ncom + is2[:, None]).reshape(-1)])
    return tab, idx, KBH


def _bq8_i32(v):
    return ((v & 0xFFFFFFFF) - ((v & 0x80000000) << 1)).to(torch.int32)


def _bq8_pack(w, S, KBH, G=None, lcap=None, gr=None):
    """w [N, K] bf16 -> (planes dict, "ok") or (None, reason); exact: the planes decoded as the kernel decodes them must
    equal W bit for bit."""
    G, lcap, gr = (_BQ8_G if G is None else G), (_BQ8_LCAP if lcap is None else lcap), (_BQ8_GR if gr is None else gr)
    N, K = w.shape
    if (w.dtype != torch.bfloat16 or N % (32 if S == 0 else 64) or K % (256 if S == 0 else 128) or G % 4 or G + lcap > 512 or G * 4 + 64 * lcap > 7808
            or (S > 1 and (KBH % 2 or K // 64 - (S - 1) * KBH < KBH))):
        return None, "shape"
    dev, NT, KST = w.device, N // (32 if S == 0 else 64), K // (256 if S == 0 else 128)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    F = _bq8_frag(bits, S == 0)                                           # [NT, KST, 4, 32, 8, 8]
    hi7 = ((F >> 8) & 0x7F).to(torch.int64).reshape(NT, KST, 4, 32, 16, 4)
    sg = ((F >> 15) & 1).to(torch.int64).reshape(NT, KST, 4, 32, 16, 4)
    flat = (hi7[..., 0] | (hi7[..., 1] << 8) | (hi7[..., 2] << 16) | (hi7[..., 3] << 24)).reshape(-1)
    tab, idx, KBH = _bq8_tabid(N, K, S, KBH, dev)
    ntab = NT * max(S, 1) * 16
    tq = tab[:, :, :, None, None].expand(NT, KST, 4, 32, 16).reshape(-1)
    uq, cnt = torch.unique(flat, return_counts=True)
    gsel = uq[torch.argsort(cnt, descending=True, stable=True)[:G]]
    gtab = torch.zeros(G, dtype=torch.int64, device=dev)
    gtab[:gsel.numel()] = gsel
    gs, gi = torch.sort(gsel)
    pos = torch.searchsorted(gs, flat).clamp(max=gs.numel() - 1)
    isg = gs[pos] == flat
    code = torch.where(isg, gi[pos], torch.zeros_like(pos)).to(torch.int64)
    ng = ~isg
    nloc_max, LM = 0, 4
    if bool(ng.any()):
        lu, linv = torch.unique((tq[ng] << 32) | (flat[ng] & 0xFFFFFFFF), return_inverse=True)
        lt_ = lu >> 32
        tcnt = torch.bincount(lt_, minlength=ntab)
        nloc_max = int(tcnt.max().item())
        if nloc_max > lcap:
            return None, f"own quads {nloc_max} > {lcap}"
        first = torch.zeros(ntab, dtype=torch.int64, device=dev)
        first[1:] = torch.cumsum(tcnt, 0)[:-1]
        rank = torch.arange(lu.numel(), device=dev) - first[lt_]
        code[ng] = G + rank[linv]
        LM = max(4, (nloc_max + 3) // 4 * 4)
    ot = torch.zeros((ntab, LM), dtype=torch.int64, device=dev)
    if bool(ng.any()):
        ot[lt_, rank] = lu & 0xFFFFFFFF
    code = code.view(NT, KST, 4, 32, 16)
    cw = torch.zeros((NT, KST, 4, 32, 5), dtype=torch.int64, device=dev)
    sw = torch.zeros((NT, KST, 4, 32, 2), dtype=torch.int64, device=dev)
    for n in range(16):
        k_, s_ = (9 * n) // 32, (9 * n) % 32
        cw[..., k_] |= (code[..., n] << s_) & 0xFFFFFFFF
        if s_ + 9 > 32:
            cw[..., k_ + 1] |= code[..., n] >> (32 - s_)
        for i in range(4):
            sw[..., n // 8] |= sg[..., n, i] << (8 * i + 7 - (n % 8))
    u8 = lambda v, nb: v.contiguous().view(torch.uint8).reshape(NT, KST, 4, nb)  # noqa: E731
    blk = torch.cat([u8((F & 0xFF).to(torch.uint8).reshape(NT, KST, 4, 32, 4, 16).permute(0, 1, 2, 4, 3, 5), 2048),
                     u8(_bq8_i32(cw[..., :4]), 512), u8(_bq8_i32(sw), 256),
                     u8(cw[..., 4].to(torch.int32).to(torch.int16), 64)], dim=3).contiguous().view(NT * KST, 11520)
    res = dict(u=blk[idx].contiguous().view(-1), gt=_bq8_i32(gtab).repeat(gr).contiguous(),
               ot=_bq8_i32(ot).contiguous().view(-1), G=G, LM=LM, GR=gr, n=N, k=K, kbh=KBH, S=S, nloc_max=nloc_max)
    d = _bq8_decode(res, tab, idx)
    if d is None or not torch.equal(d, bits.to(torch.int64)):
        return None, "exact check failed"
    lq = torch.nonzero(code.reshape(-1) >= G, as_tuple=False).flatten()[:4096]   # own-table quads: probe columns
    n_, lane_, gst_ = lq % 16, (lq // 16) % 32, (lq // 2048) % KST
    kbase = gst_ * 256 + ((lq // 512) % 2) * 128 if S == 0 else gst_ * 128
    res["ecols"] = torch.unique(kbase + (n_ // 2) * 16 + (n_ % 2) * 8 + 2 * (lane_ % 4))
    return res, "ok"


def _bq8raw_raw(p, w):
    """S1 pack p + each CTA's last 256-k stage as raw BF16 A fragments [warp][k16 step][lane][8] appended to the
    coded blocks (CTA b's at N / 32 * K / 256 * 11520 + 16384 b); the bytes are re-read into [N, 256] by an
    independent inverse and compared bit for bit. None: refused (the default path)."""
    N, K = w.shape
    NT = N // 32
    if N % 32 or K % 256 or K < 512 or p["u"].numel() != NT * (K // 256) * 11520:
        return None
    bits = w.contiguous().view(torch.int16)
    raw = _bq8_frag(bits, True)[:, K // 256 - 1].permute(0, 1, 3, 2, 4).contiguous()   # [NT, warp, step, lane, 8]
    t = raw.view(NT, 2, 2, 8, 8, 4, 2, 2, 2).permute(0, 1, 7, 4, 2, 3, 6, 5, 8).reshape(NT, 32, 256)
    if not torch.equal(t, bits.view(NT, 32, K)[:, :, K - 256:]):
        return None
    p["u"] = torch.cat([p["u"], raw.view(torch.uint8).reshape(-1)]).contiguous()
    return p


def _bq8_decode(res, tab, idx):
    """The packed planes decoded back to [N, K] BF16 bit patterns (int64), as the kernel decodes them."""
    N, K, S, G, LM, gr = res["n"], res["k"], res["S"], res["G"], res["LM"], res["GR"]
    NT, KST = N // (32 if S == 0 else 64), K // (256 if S == 0 else 128)
    blk = torch.empty((NT * KST, 11520), dtype=torch.uint8, device=res["u"].device)
    blk[idx] = res["u"].view(-1, 11520)
    blk = blk.view(NT, KST, 4, 2880)
    lo = blk[..., :2048].reshape(NT, KST, 4, 4, 32, 16).permute(0, 1, 2, 4, 3, 5).reshape(NT, KST, 4, 32, 8, 8)
    w32 = lambda a, b, nw: blk[..., a:b].contiguous().view(torch.int32).reshape(NT, KST, 4, 32, nw).to(torch.int64) & 0xFFFFFFFF  # noqa: E731
    s2 = w32(2560, 2816, 2)
    t16 = blk[..., 2816:2880].contiguous().view(torch.int16).reshape(NT, KST, 4, 32, 1).to(torch.int64) & 0xFFFF
    C = torch.cat([w32(2048, 2560, 4), t16, torch.zeros_like(t16)], dim=-1)
    lut = torch.cat([(res["gt"].view(gr, G).to(torch.int64) & 0xFFFFFFFF)[((tab // 16) % gr).reshape(-1)].view(NT, KST, 4, G),
                     (res["ot"].view(-1, LM).to(torch.int64) & 0xFFFFFFFF)[tab.reshape(-1)].view(NT, KST, 4, LM)], dim=-1)
    hi = torch.zeros((NT, KST, 4, 32, 16, 4), dtype=torch.int64, device=blk.device)
    for n in range(16):
        k_, s_ = (9 * n) // 32, (9 * n) % 32
        v = ((C[..., k_] | (C[..., k_ + 1] << 32)) >> s_) & 0x1FF
        if bool((v >= G + LM).any()):
            return None
        e = torch.gather(lut, 3, v)
        for i in range(4):
            hi[..., n, i] = ((e >> (8 * i)) & 0xFF) | (((s2[..., n // 8] >> (8 * i + 7 - (n % 8))) & 1) << 7)
    f = (hi.reshape(NT, KST, 4, 32, 8, 8) << 8) | lo.to(torch.int64)
    if S == 0:   # S1 form: [NT, KST, (rh, kh), (g, q), s, (c, a, e)]
        return f.reshape(NT, KST, 2, 2, 8, 4, 8, 2, 2, 2).permute(0, 2, 8, 4, 1, 3, 6, 7, 5, 9).reshape(N, K)
    return f.reshape(NT, KST, 4, 8, 4, 8, 2, 2, 2).permute(0, 2, 7, 3, 1, 5, 6, 4, 8).reshape(N, K)


def _bq8_launch(ext, p, kid, x, out, M=None):
    return ext.launch(kid, x.data_ptr(), p["u"].data_ptr(), p["gt"].data_ptr(), p["ot"].data_ptr(), out.data_ptr(),
                      p["G"], p["LM"], p["GR"], x.shape[0] if M is None else M, p["n"], p["k"], p["kbh"],
                      torch.cuda.current_stream(x.device).cuda_stream)


def _bq8_prepare(st):
    """Start the block's build in a thread and pack its weights on the GPU (state st["bq8"])."""
    b = {"pk": {}, "sel": set(), "notes": [], "t0": time.perf_counter(), "err": []}
    st["bq8"] = b

    def _bld():
        try:
            b["t_build"] = _bq8_build()
        except Exception as e:  # noqa: BLE001 - any build failure: route nothing
            b["err"].append(f"{type(e).__name__}: {e}")
    b["thread"] = _bq8_threading.Thread(target=_bld, name="bq8-build", daemon=True)
    b["thread"].start()
    for layer, (kid, kbh) in _BQ8_PLAN.items():
        try:
            n, k = _BQ8_NK[layer]
            w = st[layer][:n]
            if layer not in _BQ8_ROUTE or tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16:
                continue
            pk, why = _bq8_pack(w.contiguous(), _BQ8_INST[kid][0], kbh)
            if pk is not None and _BQ8_INST[kid][4] & 2:
                pk, why = _bq8raw_raw(pk, w), "raw last stage refused"
            if pk is None:
                b["notes"].append(f"{layer}: code refused ({why}): default path")
                continue
            pk["w"] = w.contiguous()
            b["pk"][layer] = pk
        except Exception as e:  # noqa: BLE001 - that layer keeps the default path
            b["notes"].append(f"{layer}: packing failed: {type(e).__name__}: {e}")
    b["t_prep"] = time.perf_counter() - b["t0"]


def _bq8_finish(st):
    """Join the build, check co-residency, launch every routed (layer, m) once and check it against FP64: dense rows
    (rel. L2 <= 4e-3) and one-nonzero probe rows on columns of own-table quads (within 2^-30). Failing cells keep the
    default path."""
    b = st.get("bq8")
    if not isinstance(b, dict):
        return
    t0 = time.perf_counter()
    th = b.pop("thread", None)
    if th is not None:
        th.join()
    if b["err"] or _bq8_EXT is None:
        print(f"[proj bq8] build failed ({b['err'][:1]}): routes nothing", flush=True)
        b["pk"], b["sel"] = {}, set()
        return
    b["ext"] = _bq8_EXT
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(8128)
    sel = set()
    for layer, p in b["pk"].items():
        kid = _BQ8_PLAN[layer][0]
        S = _BQ8_INST[kid][0]
        n, k = _BQ8_NK[layer]
        w = p["w"]
        res = _bq8_launch(b["ext"], p, kid, w, w, M=0)
        if (S > 1 and res - 1000 < n // 64) or (S <= 1 and (res < 1 or n // (32 if S == 0 else 64) > 132)):
            b["notes"].append(f"{layer}: grid cannot be co-resident ({res}): default path")
            continue
        lo, hi = _BQ8_ROUTE[layer]
        ec = p["ecols"]
        for m in range(max(lo, 1), min(hi, 8) + 1):
            try:
                x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
                npr = max(1, m // 2)
                cols = (ec[torch.randint(0, ec.numel(), (npr,), generator=g, device=dev)] if ec.numel()
                        else torch.randint(0, k, (npr,), generator=g, device=dev))
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = _bq8_launch(b["ext"], p, kid, x, out)
                if rc != 0:
                    raise RuntimeError(f"launch failed ({rc})")
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                pe = float((out[:npr].double() - w.t()[cols].double()).abs().max())
                ok = err <= 4e-3 and pe <= 2.0 ** -30 and bool(torch.isfinite(out).all())
            except Exception as e:  # noqa: BLE001
                ok, err, pe = False, float("nan"), float("nan")
                b["notes"].append(f"{layer} m {m}: {type(e).__name__}: {e}")
            if ok:
                sel.add((layer, m))
            else:
                b["notes"].append(f"{layer} m {m}: check failed (rel err {err:.2e}, probe {pe:.2e}): default path")
    torch.cuda.synchronize()
    b["sel"] = sel
    for nt_ in b["notes"]:
        print(f"[proj bq8] {nt_}", flush=True)
    print(f"[proj bq8] build {b.get('t_build', 0.0):.1f} s (thread), prepare {b['t_prep']:.1f} s, finish "
          f"{time.perf_counter() - t0:.1f} s; own max {({ly: (p['nloc_max'], p['LM']) for ly, p in b['pk'].items()})}; "
          f"{len(sel)} cells: {sorted(sel)}", flush=True)


def _bq8_run(data, state):
    """The block's kernel for a checked (layer, m) cell, else None (the default path). Branches on shapes, dtype /
    contiguity and the routing set built in prepare only."""
    b = state.get("bq8") if isinstance(state, dict) else None
    if not b or not b["sel"]:
        return None
    x = data["x"]
    layer = data["config"]["layer"]
    M = x.shape[0]
    if (layer, M) not in b["sel"]:
        return None
    n, k = _BQ8_NK[layer]
    if (x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16 or x.shape[1] != k
            or data["config"]["n"] != n):
        return None
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    rc = _bq8_launch(b["ext"], b["pk"][layer], _BQ8_PLAN[layer][0], x, out)
    if rc != 0:
        raise RuntimeError(f"block bq8 kernel failed: {rc} ({layer}, m {M})")
    return out


# ============================================================================================================
# block q32raw (block quad32's 16- / 32-token instances at 9 <= m <= 32: qkv_gate, pooler, unpooler): each CTA's LAST
# ring stage carries its W as the exact BF16 values instead of a quad-code block -- 64 rows x 128 k as two K-major
# 128B-swizzled 64 x 64 tiles, one 16 KB block per CTA in blockIdx order, appended after the layer's packed stage
# blocks -- and its consumer warpgroup runs it as 8 SS-wgmma on the same FP32 accumulators: no LUT, no decode and no
# A registers on the stage after the CTA's last landing. quad32's kernel template parameter XR selects it at compile
# time (bit 0: the K-split helpers' last stage, bit 1: the owner's; S = 1: every CTA); the raw instances are extra
# kernel ids 100 XR + kid (instance kid's tuple) in quad32's extension. Lossless: the blocks reproduce W bit for bit
# (checked); every routed (layer, m <= 32) cell is re-run on its raw instance against FP64 (dense rows + one-nonzero
# probe rows on the raw stages' and escaped quads' columns); a refusal, a failed check or a raw grid that cannot be
# co-resident keeps quad32's coded path for that layer. W blocks stream at L2 evict_first like the coded blocks; x
# boxes unhinted. Every global name starts with _q32raw_ / _Q32RAW_; state: st["quad32"]["pk"][layer]["q32raw"]
# (XR, 0 = off) and the layer's extended "u".
# layer -> (XR with grid stage-major stage blocks (instance SM 1), XR with grouped stage blocks (SM > 1)); o keeps
# quad32's coded path. The raw blocks sit after the coded ones: with grouped blocks a CTA whose last coded stage lies
# inside its group's region pays more for that distant 16 KB fetch than the decode it saves (the unpooler's every CTA,
# the pooler's helpers); the pooler's owners read their extra stages next to the raw blocks either way.
_Q32RAW_MODE = {"qkv_gate": (3, 3), "pooler": (2, 2), "unpooler": (3, 0)}
_Q32RAW_RB = 16384   # bytes per CTA (= Q32RAW_RB in quad32's source)


def _q32raw_mode(layer):
    """the layer's XR for its stage-block layout (its 32-token instance's SM: 1 grid stage-major, > 1 grouped)."""
    xr = _Q32RAW_MODE.get(layer)
    inst = _QUAD32_INST.get(_QUAD32_PLAN.get(layer, (0, 0))[0])
    if not xr or inst is None:
        return 0
    return xr[0] if inst[3] <= 1 else xr[1]


def _q32raw_xids():
    """quad32's @XIDS@ instance list: (100 XR + kid, instance kid's tuple, XR) for every 16- / 32-token instance that
    a layer of _Q32RAW_MODE routes."""
    raws = set()
    for layer in _Q32RAW_MODE:
        xr = _q32raw_mode(layer)
        if not xr:
            continue
        for plan in (_QUAD32_PLAN, _TK16_PLAN16):
            kid = plan.get(layer, (0, 0))[0]
            if kid in _QUAD32_INST and _QUAD32_INST[kid][4] in (16, 32) and _QUAD32_INST[kid][5] == 0:
                raws.add((kid, xr))
    return " ".join(f"X({100 * xr + kid}, {', '.join(str(v) for v in _QUAD32_INST[kid])}, {xr})"
                    for kid, xr in sorted(raws))


def _q32raw_kid(p, kid, m):
    """quad32's kernel id for a launch: the layer's raw instance at m <= 32 once _q32raw_finish enabled it, else kid."""
    xr = p.get("q32raw", 0)
    return 100 * xr + kid if xr and m <= 32 else kid


def _q32raw_blocks(w, S, KBH):
    """w [N, K] bf16 -> uint8 [N / 64 * S * 16384]: per CTA b (split b % S, row tile b / S) its last ring stage's W (rows
    64 nt .. + 63, k 64 kbl .. + 127; kbl = K / 64 - 2 for the owner, (split + 1) KBH - 2 for a helper) as two K-major
    128B-swizzled 64 x 64 BF16 tiles (16-B chunk c of row r at position c ^ (r & 7)); None unless the bytes decode back
    to every bit of those W elements."""
    N, K = w.shape
    NT, KB = N // 64, K // 64
    if S == 1:
        KBH = KB
    dev = w.device
    nct = NT * S
    b = torch.arange(nct, device=dev)
    split, nt = b % S, b // S
    kbl = torch.where(split == S - 1, torch.full_like(b, KB - 2), (split + 1) * KBH - 2)
    if int(kbl.min().item()) < 0 or int(kbl.max().item()) + 2 > KB:
        return None
    rows = (64 * nt).view(nct, 1, 1) + torch.arange(64, device=dev).view(1, 64, 1)
    cols = (64 * kbl).view(nct, 1, 1) + torch.arange(128, device=dev).view(1, 1, 128)
    t = w[rows, cols].view(nct, 64, 2, 8, 8).permute(0, 2, 1, 3, 4)          # [CTA, unit, row, chunk, element]
    r = torch.arange(64, device=dev).view(64, 1)
    pos = torch.arange(8, device=dev).view(1, 8)
    blk = t[:, :, r, pos ^ (r & 7), :].contiguous()                         # chunk at its swizzled position
    u8 = blk.view(torch.uint8).reshape(-1)
    # exact check from the bytes: read position c ^ (r & 7) back as chunk c and compare all bits with w
    back = u8.view(torch.bfloat16).view(nct, 2, 64, 8, 8)[:, :, r, pos ^ (r & 7), :]
    if not torch.equal(back.permute(0, 2, 1, 3, 4).reshape(nct, 64, 128).view(torch.int16),
                       w[rows, cols].view(torch.int16)):
        return None
    return u8


def _q32raw_finish(st):
    """After _quad32_finish: for each layer of _Q32RAW_MODE that quad32 routes at m <= 32, append the raw blocks to its
    packed stage blocks, enable its raw instances (XR) and check every routed (layer, m <= 32) cell on them against
    FP64; a refusal, a non-co-resident raw grid or any failed check sets XR 0 (quad32's coded path, its checked cells
    unchanged: the coded bytes keep their offsets)."""
    b = st.get("quad32")
    if not isinstance(b, dict) or not b.get("sel") or b.get("ext") is None:
        return
    t0 = time.perf_counter()
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(5033)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    done = {}
    for layer in _Q32RAW_MODE:
        xr = _q32raw_mode(layer)
        p = b["pk"].get(layer)
        cells = sorted(m for (l2, m) in b["sel"] if l2 == layer and m <= 32)
        if not xr or p is None or not cells or layer not in _QUAD32_PLAN:
            continue
        try:
            kid, kbh = _QUAD32_PLAN[layer]
            S = _QUAD32_INST[kid][0]
            n, k = _QUAD32_NK[layer]
            for kd in {kid, _TK16_PLAN16.get(layer, (kid, 0))[0]}:
                res = b["ext"].resident(100 * xr + kd)
                if (S > 1 and res - 1000 < n // 64) or (S == 1 and (res < 1 or n // 64 > nsm)):
                    raise RuntimeError(f"raw grid {100 * xr + kd} cannot be co-resident ({res})")
            if p["u"].numel() != (n // 64) * (k // 128) * p["swq"]:
                raise RuntimeError("unexpected packed size")
            rb = _q32raw_blocks(p["w"], S, kbh)
            if rb is None:
                raise RuntimeError("raw blocks refused")
            p["u"] = torch.cat([p["u"], rb]).contiguous()
            p["q32raw"] = xr
            KB = k // 64
            KBH = kbh if S > 1 else KB
            kl = torch.tensor([KB - 2] + [(h + 1) * KBH - 2 for h in range(S - 1)], device=dev)
            pool = (64 * kl.view(-1, 1) + torch.arange(128, device=dev).view(1, -1)).flatten()   # raw stages' columns
            ec = p.get("ecols")
            if ec is not None and ec.numel():
                pool = torch.cat([pool, ec.to(pool.dtype)])
            w = p["w"]
            for m in cells:
                x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
                npr = max(1, m // 2)
                cols = pool[torch.randint(0, pool.numel(), (npr,), generator=g, device=dev)]
                x[:npr].zero_()
                x[torch.arange(npr, device=dev), cols] = 1.0
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = _quad32_launch(b, layer, x, out)
                if rc != 0:
                    raise RuntimeError(f"m {m}: launch failed ({rc})")
                ref = x.double() @ w.double().t()
                err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                pe = float((out[:npr].double() - w.t()[cols].double()).abs().max())
                if not (err <= 4e-3 and pe <= 2.0 ** -30 and bool(torch.isfinite(out).all())):
                    raise RuntimeError(f"m {m}: check failed (rel err {err:.2e}, probe {pe:.2e})")
            done[layer] = (xr, cells)
        except Exception as e:  # noqa: BLE001 - any failure: quad32's coded path for this layer
            p["q32raw"] = 0
            print(f"[proj quad32] {layer}: raw last stage off ({type(e).__name__}: {e})", flush=True)
    torch.cuda.synchronize()
    print(f"[proj quad32] raw last stage {time.perf_counter() - t0:.1f} s: "
          f"{ {ly: (xr, min(ms), max(ms), len(ms)) for ly, (xr, ms) in done.items()} }", flush=True)



# ============================================================================================================
# CUDA sources that repeat most of an earlier unit's source are rebuilt here from it plus anchored edits (each
# anchor occurs exactly once at its step), and the result is checked against the original text's sha1: every
# load_inline input is byte-identical to the stand-alone source it replaces. They are read only when prepare()
# builds the extensions.
import hashlib as _derive_hashlib


def _derive_source(base, edits, sha1):
    s = base
    for old, new in edits:
        if s.count(old) != 1:
            raise RuntimeError("source derivation: an anchor is not unique")
        s = s.replace(old, new)
    if _derive_hashlib.sha1(s.encode()).hexdigest() != sha1:
        raise RuntimeError("source derivation: the derived source differs from the original")
    return s


_O256_KB_CU = _derive_source(_W256_CU, (
    (r"""namespace w256 {
""",
     r"""namespace o256kb {
"""),
    (r"""// kb_main pooler instance (S 1, EPI 1, TM 64, BN 128): the last PTAIL_TK k16 steps as two n64 column halves on
// FP32 partials; half 0 is stored while half 1's wgmmas run (ptail tail in kb_main)
#ifndef PTAIL_TK
#define PTAIL_TK 4
#endif
template <int BN, int S, int TM, int EPI>
__host__ __device__ constexpr bool ptail_on() { return S == 1 && EPI == 1 && TM == 64 && BN == 128; }
#define PTAIL_F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
DEVI void ptail_mma64(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
               : PTAIL_F4(0), PTAIL_F4(4), PTAIL_F4(8), PTAIL_F4(12), PTAIL_F4(16), PTAIL_F4(20),
                 PTAIL_F4(24), PTAIL_F4(28) : "l"(a), "l"(b));
}
#undef PTAIL_F4
""",
     r""""""),
    (r"""// stagger: per-warpgroup BF16 epilogue (block o256's epi_wg): the warpgroup's 64 token rows staged in its own smem
// region past the ring (rows of BN * 2 bytes, 16-B chunk c of row r at ((c ^ (r & 7)) << 4)), named barrier bid,
// 16-byte row stores; no CTA-wide barrier, so warpgroup 0 stores while warpgroup 1 still runs MMAs
template <int BN>
DEVI void stagger_epi_wg(float (&acc)[BN / 2], uint8_t* OT, __nv_bfloat16* __restrict__ out, int wl, int lane, int row0,
                        int M, int N, int col0, int bid) {
  constexpr int RB = BN * 2;
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int j = 0; j + 1 < BN / 8; j += 2) {
    const int jj = j + (mi >> 1), hh = mi & 1;
    const int r = 16 * wl + 8 * hh + rr;
    const uint32_t addr = smem_u32(OT + r * RB + ((jj ^ (r & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
  }
  asm volatile("bar.sync %0, 128;" :: "r"(bid) : "memory");
  constexpr int PR = BN / 8;
  const int tg = wl * 32 + lane;
#pragma unroll
  for (int i = 0; i < (64 * PR) / 128; ++i) {
    const int idx = i * 128 + tg;
    const int rw = idx / PR, c = idx % PR;
    const int row = row0 + rw;
    if (row < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(OT + rw * RB + ((c ^ (rw & 7)) << 4));
      *reinterpret_cast<uint4*>(out + (size_t)row * N + col0 + c * 8) = v;
    }
  }
}
""",
     r""""""),
    (r"""template <int BN, int G, int EPI, int RD = 1>
""",
     r"""template <int BN, int G, int EPI>
"""),
    (r"""      if (RD) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
""",
     r"""      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
"""),
    (r"""template <int BN, int ST, int S, int TM, int EPI, int N_, int K_, int XL = 0>
""",
     r"""
template <int BN>
DEVI void epi_wg(float (&acc)[BN / 2], uint8_t* OT, __nv_bfloat16* __restrict__ out, int wl, int lane, int row0, int M,
                 int N, int col0, int bid) {
  constexpr int RB = BN * 2;            // staged row bytes (no padding: chunk XOR swizzle)
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int j = 0; j + 1 < BN / 8; j += 2) {
    const int jj = j + (mi >> 1), hh = mi & 1;
    const int r = 16 * wl + 8 * hh + rr;
    const uint32_t addr = smem_u32(OT + r * RB + ((jj ^ (r & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(pack_bf2(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf2(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(pack_bf2(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf2(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
  }
  asm volatile("bar.sync %0, 128;" :: "r"(bid) : "memory");
  constexpr int PR = BN / 8;
  const int tg = wl * 32 + lane;
#pragma unroll
  for (int i = 0; i < (64 * PR) / 128; ++i) {
    const int idx = i * 128 + tg;
    const int rw = idx / PR, c = idx % PR;
    const int row = row0 + rw;
    if (row < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(OT + rw * RB + ((c ^ (rw & 7)) << 4));
      *reinterpret_cast<uint4*>(out + (size_t)row * N + col0 + c * 8) = v;
    }
  }
}

template <int BN, int ST, int S, int TM, int EPI, int N_, int K_>
"""),
    (r"""        const uint8_t* __restrict__ wpk, const __grid_constant__ CUtensorMap tmxl) {
""",
     r"""        const uint8_t* __restrict__ wpk) {
"""),
    (r"""    if constexpr (XL) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmxl) : "memory");
""",
     r""""""),
    (r"""  // W's blocks stored [tiles / G][k-blocks][G], G = 1 << wtg_lg (_w256_pack's g): the v32 pooler instance G 16;
  // every other instance tile-major. Block (wt, kb) at wpk + (wtg_w0 + (kb << wtg_lg)) * WB.
  constexpr int wtg_lg = (N_ == 4096 && K_ == 8192 && TM == 64) ? 4 : 0;
  const size_t wtg_w0 = (((size_t)(wt >> wtg_lg) * KBr) << wtg_lg) + (size_t)(wt & ((1 << wtg_lg) - 1));
  // XL: the last token tile loads only its in-bounds rows (tensor map tmxl, box rows M - tt TM)
  const bool xlast = XL && tt == NTTr - 1;
  const CUtensorMap* xmap = xlast ? &tmxl : &tmx;
  const uint32_t xbytes = xlast ? (uint32_t)(M - tt * TM) * 128u : (uint32_t)XB;
""",
     r""""""),
    (r"""  const int nfirst = nkb < ST ? nkb : ST;
  if (tid == 256) {
""",
     r"""  const int nfirst = nkb < ST ? nkb : ST;
  long long pc0 = 0;
  if (tid == 256) {
"""),
    (r"""    for (int it = 0; it < nfirst; ++it) {
      uint8_t* st = smem + it * STAGE;
      mbar_expect_tx(&full[it], xbytes + WB);
      bulk_g2s(st + XB, wpk + (wtg_w0 + ((size_t)(kb0 + it) << wtg_lg)) * WB, WB, &full[it]);
      tma_2d(st, xmap, (kb0 + it) * 64, tt * TM, &full[it]);
    }
""",
     r"""    for (int it = 0; it < (nfirst < 1 ? nfirst : 1); ++it) {
      uint8_t* st = smem + it * STAGE;
      mbar_expect_tx(&full[it], XB + WB);
      bulk_g2s(st + XB, wpk + (((size_t)(wt >> 5) * KBr + kb0 + it) * 32 + (size_t)(wt & 31)) * WB, WB, &full[it]);
      tma_2d(st, &tmx, (kb0 + it) * 64, tt * TM, &full[it]);
    }
    pc0 = clock64();
"""),
    (r"""      for (int it = ST; it < nkb; ++it) {
""",
     r"""      for (int it = 1; it < nfirst; ++it) {
        while (clock64() - pc0 < (long long)250 * (it - 1 + 1)) { }   // issue pacing (spreads the first ring's requests over time), not a measurement
        uint8_t* st = smem + it * STAGE;
        mbar_expect_tx(&full[it], XB + WB);
        bulk_g2s(st + XB, wpk + (((size_t)(wt >> 5) * KBr + kb0 + it) * 32 + (size_t)(wt & 31)) * WB, WB, &full[it]);
        tma_2d(st, &tmx, (kb0 + it) * 64, tt * TM, &full[it]);
      }
      for (int it = ST; it < nkb; ++it) {
"""),
    (r"""        mbar_expect_tx(&full[s], xbytes + WB);
        bulk_g2s(st + XB, wpk + (wtg_w0 + ((size_t)(kb0 + it) << wtg_lg)) * WB, WB, &full[s]);
        tma_2d(st, xmap, (kb0 + it) * 64, tt * TM, &full[s]);
""",
     r"""        mbar_expect_tx(&full[s], XB + WB);
        bulk_g2s(st + XB, wpk + (((size_t)(wt >> 5) * KBr + kb0 + it) * 32 + (size_t)(wt & 31)) * WB, WB, &full[s]);
        tma_2d(st, &tmx, (kb0 + it) * 64, tt * TM, &full[s]);
"""),
    (r"""    const int nmain = STAGGER_FT ? nkb - STAGGER_L : nkb - (ptail_on<BN, S, TM, EPI>() ? 1 : 0);   // stagger: the last STAGGER_L k-blocks run in the tail; ptail: the last k-block runs in its tail
""",
     r"""    const int nmain = STAGGER_FT ? nkb - STAGGER_L : nkb;   // stagger: the last STAGGER_L k-blocks run in the tail
"""),
    (r"""    if constexpr (ptail_on<BN, S, TM, EPI>()) {
      // ptail tail: the last k-block's k16 steps 0 .. 3 - TK (n128 on acc) + half 0's last TK (n64 on t0) in one
      // group, half 1's (n64 on t1) in a second group; half 0 stored (no wait) while half 1's group runs
      constexpr int TK = PTAIL_TK;
      static_assert(TK >= 1 && TK <= 4 && K_ / 64 > ST && (K_ / 64 - 1) % ST != 0, "ptail tail");
      float t0[32], t1[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) { t0[i] = 0.f; t1[i] = 0.f; }
      const int s = (nkb - 1) % ST;
      mbar_wait(&full[s], (uint32_t)((nkb - 1) / ST) & 1u);
      fence_acc(acc);
      fence_acc(t0);
      fence_acc(t1);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t ad = DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk));
        const uint64_t bd = DHI | (uint64_t)(blo + (uint32_t)(s * (STAGE >> 4) + 2 * kk));
        if (kk < 4 - TK) Mma<BN>::run(acc, ad, bd);
        else ptail_mma64(t0, ad, bd);
      }
      wg_commit();
#pragma unroll
      for (int kk = 4 - TK; kk < 4; ++kk)
        ptail_mma64(t1, DHI | (uint64_t)(alo + (uint32_t)(s * (STAGE >> 4) + 2 * kk)),
                       DHI | (uint64_t)(blo + 512u + (uint32_t)(s * (STAGE >> 4) + 2 * kk)));
      wg_commit();
      wg_wait<1>();
      fence_acc(acc);
      fence_acc(t0);
#pragma unroll
      for (int i = 0; i < 32; ++i) t0[i] = acc[i] + t0[i];
      epilogue<64, 4, 1, 0>(t0, smem, out, &tmo, gw, lane, tt * TM, M, N, wt * BN);
      wg_wait<0>();
      fence_acc(t1);
#pragma unroll
      for (int i = 0; i < 32; ++i) t1[i] = acc[32 + i] + t1[i];
      epilogue<64, 4, 1, 1>(t1, smem + 8192, out, &tmo, gw, lane, tt * TM, M, N, wt * BN + 64);
      return;
    }
""",
     r""""""),
    (r"""  } else if constexpr (!STAGGER_FT) {
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NW) : "memory");   // every wgmma read of the ring is complete
  }
  if constexpr (STAGGER_FT) {
    stagger_epi_wg<BN>(acc, smem + ST * STAGE + PB + 1024 + wgu * (64 * BN * 2), out, gw & 3, lane, tt * TM + 64 * wgu,
                      M, N, wt * BN, 1 + wgu);
""",
     r"""  } else if constexpr (!(S == 1 && EPI == 0 && TM == 128)) {
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NW) : "memory");   // every wgmma read of the ring is complete
  }
  if constexpr (S == 1 && EPI == 0 && TM == 128) {
    epi_wg<BN>(acc, smem + ST * STAGE + PB + 1024 + wgu * (64 * BN * 2), out, gw & 3, lane, tt * TM + 64 * wgu, M, N,
               wt * BN, 1 + wgu);
"""),
    (r"""         + ((S == 1 && EPI == 0 && TM == 128 && BN == 128) ? 1024 + 2 * 64 * BN * 2 : 0);   // stagger staging
""",
     r"""         + ((S == 1 && EPI == 0 && TM == 128) ? 1024 + 2 * 64 * BN * 2 : 0);
"""),
    (r"""  if constexpr (S == 1) {
    if (M % TM) {   // XL 1: the last token tile's x box holds only its in-bounds rows
      CUtensorMap mxl;
      rc = make_map(&mxl, x, M, K, 64, M - (NTT - 1) * TM);
      if (rc) return rc;
      auto kl = kb_main<BN, ST, S, TM, EPI, N_, K_, 1>;
      static bool attrl = false;
      if (!attrl) {
        if (cudaFuncSetAttribute(kl, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
          cudaGetLastError();
          return -6;
        }
        attrl = true;
      }
      kl<<<grid, 384, smem, st>>>(mx, mo, o, p, flg, M, N, NTT, KBS, KB, unused, reinterpret_cast<const uint8_t*>(w), mxl);
      return (int)cudaGetLastError();
    }
  }
  {
    k<<<grid, 384, smem, st>>>(mx, mo, o, p, flg, M, N, NTT, KBS, KB, unused, reinterpret_cast<const uint8_t*>(w), mx);
""",
     r"""  {
    k<<<grid, 384, smem, st>>>(mx, mo, o, p, flg, M, N, NTT, KBS, KB, unused, reinterpret_cast<const uint8_t*>(w));
"""),
    (r"""                                     reinterpret_cast<const uint8_t*>(w), mx);
""",
     r"""                                     reinterpret_cast<const uint8_t*>(w));
"""),
    (r"""#define KB_LIST(X) X(128, 6, 1, 128, 0, 8192, 4096) X(128, 8, 1, 64, 1, 4096, 8192) X(128, 6, 1, 128, 0, 8192, 1024)
""",
     r"""#define KB_LIST(X) X(128, 6, 1, 128, 0, 8192, 1024)
"""),
    (r"""}  // namespace w256
""",
     r"""}  // namespace o256kb"""),
), "13a377e4abde970f84b6b71308246d8ff7d6b0b9")

_SMALL32_CU = _derive_source(_m32b_CU, (
    (r"""namespace m32b {
""",
     r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace small32 {
"""),
    (r"""#define M32B_IDS(X) @IDS@
""",
     r"""#define M32B_IDS(X) X(1, 2, 8, 0, 1)
"""),
    (r"""}  // namespace m32b
""",
     r"""}  // namespace small32


namespace small32_s {
__device__ __forceinline__ uint4 ldg_nc4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// bf1: BF16 W, 16-row CTAs (grid N / 16), WK streaming warps (warp w owns k blocks [w KBW, (w + 1) KBW)), 8-token x
// tile. W: 1024-B blocks (mma A fragments of a 16 x 32 tile in lane order: lane l reads uint4 l and 32 + l), block
// (step j, cta c, warp w) at (j * gridDim.x + c) * WK + w (grid step-major).
template <int WK, int KBW, int D, int DX, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
bf1_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int M,
           int ldx, int ldo) {
  constexpr int DD = D < KBW ? D : KBW;
  constexpr int DXX = DX < KBW ? DX : KBW;
  constexpr int EPW = 128;
  extern __shared__ __align__(16) float smem_m16b[];
  float* red = smem_m16b;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x;
  const int blk0 = warp * KBW;
  const long long sj = (long long)gridDim.x * WK * 64;
  const uint4* wa = W + ((long long)rg * WK + warp) * 64 + lane;
  const bool xok = g < M;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)(xok ? g : 0) * ldx + (size_t)blk0 * 32 + t * 8);
  uint4 wr[DD][2];
  uint4 xq[DXX];
#pragma unroll
  for (int j = 0; j < DD; ++j) {
    wr[j][0] = ldg_nc4(wa + j * sj);
    wr[j][1] = ldg_nc4(wa + j * sj + 32);
  }
#pragma unroll
  for (int j = 0; j < DXX; ++j) xq[j] = xok ? __ldg(xr + j * 4) : make_uint4(0u, 0u, 0u, 0u);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < KBW; ++j) {
    const int s = j % DD, sx = j % DXX;
    mma16816(acc, wr[s][0].x, wr[s][0].y, wr[s][0].z, wr[s][0].w, xq[sx].x, xq[sx].y);
    mma16816(acc, wr[s][1].x, wr[s][1].y, wr[s][1].z, wr[s][1].w, xq[sx].z, xq[sx].w);
    if (j + DXX < KBW) xq[sx] = xok ? __ldg(xr + (j + DXX) * 4) : make_uint4(0u, 0u, 0u, 0u);
    if (j + DD < KBW) {
      wr[s][0] = ldg_nc4(wa + (j + DD) * sj);
      wr[s][1] = ldg_nc4(wa + (j + DD) * sj + 32);
    }
  }
  reinterpret_cast<float4*>(red + (size_t)warp * EPW)[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (warp == 0) {
    float4 sacc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WK; ++w) {
      const float4 v = reinterpret_cast<const float4*>(red + (size_t)w * EPW)[lane];
      sacc.x += v.x; sacc.y += v.y; sacc.z += v.z; sacc.w += v.w;
    }
    const int gg = lane >> 2, tok0 = 2 * (lane & 3);
    const bool ev = (gg & 1) == 0;
    const float sa = ev ? sacc.z : sacc.x, sb = ev ? sacc.w : sacc.y;
    const float ra = __shfl_xor_sync(0xffffffffu, sa, 4), rb = __shfl_xor_sync(0xffffffffu, sb, 4);
    const int row = rg * 16 + (ev ? gg : gg + 7);
    const float v00 = ev ? sacc.x : ra, v01 = ev ? ra : sacc.z;
    const float v10 = ev ? sacc.y : rb, v11 = ev ? rb : sacc.w;
    if (tok0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok0 * ldo + row) = __floats2bfloat162_rn(v00, v01);
    if (tok0 + 1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(tok0 + 1) * ldo + row) = __floats2bfloat162_rn(v10, v11);
  }
}


// launcher (raw pointers): the unpooler slice on block m16's bf1 instance (16, 8, 8, 2, 1) = 64 CTAs x 16 warps
int bf1(int64_t w, int64_t x, int64_t out, int M, int N, int K, int ldx, int ldo, int64_t stream) {
  constexpr int WK = 16, KBW = 8, D = 8, DX = 2, MINB = 1;
  if (N % 16 || K != 32 * WK * KBW || M > 8 || M < 1) return -1;
  const int smem = WK * 128 * 4;
  auto k = bf1_kernel<WK, KBW, D, DX, MINB>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -3;
    init = true;
  }
  k<<<(unsigned)(N / 16), WK * 32, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint4*>(w), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), M, ldx, ldo);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
}  // namespace small32_s

"""),
), "0d48d98ec291d9f2dc7b170cf05282767585cf2f")



# ============================================================================================================
# prepare()'s build schedule: blocks bigm, m32 and m8 compile in threads started at the top of prepare(), alongside
# the blocks that build in their own threads; prepare() joins each right before that block's prepare, whose build call
# then finds the extension compiled (a failed build leaves it unset, and the block's own call builds and raises).
def _prebuild_threads():
    import threading

    def _bg(f):
        def run():
            try:
                f()
            except Exception:   # noqa: BLE001 - the block's own build call retries and reports
                pass
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t
    return {"m32": _bg(_m32_build), "m8": _bg(_m8_build), "bigm": _bg(_bigm_build)}


def prepare(weights: Weights):
    """Called once, untimed: build the CUDA extensions (the blocks build theirs in threads, joined here), repack the
    weights losslessly (permutations, swizzles, zero padding, the 12-bit code with exact per-element records for the
    out-of-window values, checked bit for bit; the router's FP32 weights also as the allowed BF16 hi + lo pair),
    allocate the split-K workspaces and ticket counters (zeroed here; every call leaves the workspaces zeroed, and the
    counters only ever hold monotonic per-call values; block bigm's scratch buffers aside), and run every routed (layer,
    m) once, checked against FP64 before routing it except the warm-up-only cells the module docstring names."""
    global _S_NSM
    _build_threads = _prebuild_threads()
    _build()
    # SGLang's baseline state (baseline.py's prepare: the weights, contiguous), also the fallbacks' weights
    st = {name: w.contiguous() for name, w in weights.items()}
    _bq8_prepare(st)
    _qkvpair_prepare(st)
    _qkv128c_prepare(st)
    _qkv256_prepare(st)
    _rsmall_prepare(st)
    _quad16_prepare(st)
    _quad32_prepare(st)
    _o256_prepare(st)
    _qkv128t_prepare(st)
    _small32_prepare(st)
    _stream128_prepare(st)
    _wide128_prepare(st)
    _router_b_prepare(st)
    _o128_prepare(st)
    _w256_prepare(st)
    _router_a_prepare(st)
    _m16_prepare(st)
    _m32b_prepare(st)
    _build_threads["bigm"].join()
    _bigm_prepare(st)
    _build_threads["m32"].join()
    _m32_prepare(st)
    _build_threads["m8"].join()
    _m8_prepare(st)
    _m32small_prepare(st)  # m <= 8 cells on block m32's kernels
    _bq8_finish(st)
    _qkvpair_finish(st)
    _qkv128c_finish(st)
    _qkv256_finish(st)
    _rsmall_finish(st)
    _quad16_finish(st)
    _quad32_finish(st)
    _q32raw_finish(st)
    _o256_finish(st)
    _qkv128t_finish(st)
    _small32_finish(st)
    _stream128_finish(st)
    _wide128_finish(st)
    _router_b_finish(st)
    _o128_finish(st)
    _w256_finish(st)
    _router_a_finish(st)
    _m16_finish(st)
    _m32b_finish(st)
    dev = st["router"].device
    # zeolite (_state): BF16 weights of LAYER 0, 2, 3 packed [K/BK][N/BN][BN][BK]; fp32 split-K workspace and
    # per-tile arrival counters, zero at every call's start and end
    st["z_packed"] = {L: _z_pack(st[_LAYERS[L]]) for L in (0, 2, 3)}
    st["z_ws"] = torch.zeros(4 * 1024 * 1024, dtype=torch.float32, device=dev)   # 16 MiB
    st["z_cnt"] = torch.zeros(65536, dtype=torch.int32, device=dev)
    # serpentine (_prepare, _packed): the router's FP32 weights as BF16 hi + lo planes, packed for the kernel
    # (bn 64: R = WG = 1), and stacked [hi; lo] for the cuBLAS path above 160 tokens
    w_router = st["router"]
    hi = w_router.to(torch.bfloat16)
    lo = (w_router - hi.float()).to(torch.bfloat16)
    st["s_router_stacked"] = torch.cat([hi, lo], 0).contiguous()   # [512, K]
    st["s_hi"], st["s_lo"] = hi, lo
    st["s_packed"] = {}
    for i in (4, 5):
        _s_packed(st, i, 64)
    st["s_ws"] = torch.zeros(256 * 8192, dtype=torch.float32, device=dev)   # unused by the router's direct path
    st["s_cnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    _S_NSM = torch.cuda.get_device_properties(dev).multi_processor_count
    torch.cuda.synchronize()
    return st


# ============================================================================================================
# m <= 8 cells on the m32 block's MT2 kernels (16-token tiles, tokens >= m masked) also serve these m <= 8 cells,
# where they run faster than the m8 block's kernels: qkv_gate m 4..8, o m 1..8, router m 3..8 (hi + lo pair, FP32 accumulation and out). Each
# (layer, m) is checked once in prepare against FP64 (dense rows, and one-nonzero probe rows on columns that hold
# 12-bit exceptions, which must reproduce W's column bit for bit); a failing cell keeps the m8 block's kernel.
_M32_SMALL = {"qkv_gate": (4, 8), "o": (1, 8), "router": (3, 8)}


def _m32small_prepare(st):
    sel = set()
    st["m32_small"] = sel
    m32 = st.get("m32")
    if not isinstance(m32, dict):
        return
    dev = st["router"].device
    g = torch.Generator(device=dev).manual_seed(31)
    for layer, (m_lo, m_hi) in _M32_SMALL.items():
        w = st[layer]
        N, K = w.shape
        cols = None
        z = (m32.get("z12") or {}).get(layer)
        if z is not None and layer != "router":   # probe the columns that carry 12-bit exceptions
            hi7 = (w.contiguous().view(torch.int16).to(torch.int32) >> 8) & 0x7F
            exc = ((hi7 - z["base"]) < 0) | ((hi7 - z["base"]) > 7)
            ks = torch.nonzero(exc.any(0)).flatten()
            if ks.numel():
                cols = ks[torch.randint(0, ks.numel(), (8,), generator=g, device=dev)]
        if cols is None:
            cols = torch.randint(0, K, (8,), generator=g, device=dev)
        for m in range(m_lo, m_hi + 1):
            x = torch.randn((m, K), generator=g, device=dev).to(torch.bfloat16)
            npr = max(1, m // 2)
            x[:npr].zero_()
            x[torch.arange(npr, device=dev), cols[:npr]] = 1.0
            out = _m32_run({"x": x, "config": {"m": m, "n": N, "k": K, "layer": layer}}, st)
            if out is None:
                continue
            ref = x.double() @ w.double().t()
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            wc = w.t()[cols[:npr]]
            if layer == "router":
                pe = float(((out[:npr].double() - wc.double()).norm(dim=-1)
                            / wc.double().norm(dim=-1).clamp(min=1e-30)).max())
                ok = err <= 2e-5 and pe <= 2e-5
            else:
                # probe rows: W's column within 2^-30 absolute (bit for bit except where an element's two exact
                # records -dec, w round in FP32, |w| < ~2^-35), as _m8_prepare checks
                ok = err <= 4e-3 and bool((out[:npr].double() - wc.double()).abs().max().item() <= 2.0 ** -30)
            if ok:
                sel.add((layer, m))
            else:
                print(f"[proj small] {layer} m {m}: m32 kernel check failed (rel err {err:.2e}): m8 path",
                      flush=True)
    torch.cuda.synchronize()
    print(f"[proj small] m32 kernels at m <= 8: {sorted(sel)}", flush=True)


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    """x @ W[:n].T for config["layer"]: bfloat16 [m, n], float32 for the router. The blocks are tried in the order
    below (see the module docstring); each returns None outside the (layer, m) cells it routes."""
    x, layer = data["x"], data["config"]["layer"]
    if layer != "router" and x.shape[0] <= 8:  # block bq8
        _r = _bq8_run(data, state)
        if _r is not None:
            return _r
    if layer == "qkv_gate" and 129 <= x.shape[0] <= 256:  # block qkvpair
        _r = _qkvpair_run(data, state)
        if _r is not None:
            return _r
    if layer in _TK16_ROUTE and 9 <= x.shape[0] <= 16:  # block tk16
        _r = _tk16_run(data, state)
        if _r is not None:
            return _r
    if layer == "qkv_gate" and 65 <= x.shape[0] <= 256:  # block qkv128c
        _r = _qkv128c_run(data, state)
        if _r is not None:
            return _r
    if layer == "qkv_gate" and 129 <= x.shape[0] <= 256:  # block qkv256
        _r = _qkv256_run(data, state)
        if _r is not None:
            return _r
    if layer == "router":  # block router-small
        _r = _rsmall_run(data, state)
        if _r is not None:
            return _r
    if layer != "router" and 9 <= x.shape[0] <= 16:  # block quad16
        _r = _quad16_run(data, state)
        if _r is not None:
            return _r
    if layer != "router" and (17 <= x.shape[0] <= 32 or (layer in _QUAD32_Q16FB and 9 <= x.shape[0] <= 16)):  # block quad32
        _r = _quad32_run(data, state)
        if _r is not None:
            return _r
    if layer == "o" and x.shape[0] <= 256:  # block o256
        _r = _o256_run(data, state)
        if _r is not None:
            return _r
    if layer == "qkv_gate" and 9 <= x.shape[0] <= 256:  # block qkv128t
        _r = _qkv128t_run(data, state)
        if _r is not None:
            return _r
    if layer in ("pooler", "unpooler") and x.shape[0] <= 32:  # block small32
        _r = _small32_run(data, state)
        if _r is not None:
            return _r
    if 64 < x.shape[0] <= 128 and layer == "unpooler":  # block wide128
        _r = _wide128_run(data, state)
        if _r is not None:
            return _r
    if 64 < x.shape[0] <= 128 and layer in ("pooler", "unpooler"):  # block stream128
        _r = _stream128_run(data, state)
        if _r is not None:
            return _r
    if layer == "router" and 9 <= x.shape[0] <= 256:  # block router-b
        _r = _router_b_run(data, state)
        if _r is not None:
            return _r
    if 64 < x.shape[0] <= 128 and layer != "router":  # block o128
        _r = _o128_run(data, state)
        if _r is not None:
            return _r
    if 128 < x.shape[0] <= 256 and layer != "router":  # block w256
        _r = _w256_run(data, state)
        if _r is not None:
            return _r
    if layer == "router" and 9 <= x.shape[0] <= 256:  # block router-a
        _r = _router_a_run(data, state)
        if _r is not None:
            return _r
    if x.shape[0] <= 16:  # block m16
        _r = _m16_run(data, state)
        if _r is not None:
            return _r
    if 16 < x.shape[0] <= 32:  # block m32b
        _r = _m32b_run(data, state)
        if _r is not None:
            return _r
    if x.shape[0] > 32:  # block bigm
        _r = _bigm_run(data, state)
        if _r is not None:
            return _r
    if 8 < x.shape[0] <= 32 or (layer, x.shape[0]) in state.get("m32_small", ()):  # block m32 (+ its m <= 8 cells)
        _r = _m32_run(data, state)
        if _r is not None:
            return _r
    if x.shape[0] <= 8:  # block m8
        _r = _m8_run(data, state)
        if _r is not None:
            return _r
    L = _LAYERS.index(layer)
    if L == 4:                    # rule 1: LAYER=4 -> serpentine
        return _serpentine_run(x, state)
    if L in (0, 2, 3):            # rule 2: LAYER=0|2|3|4 -> zeolite (its LAYER 4 is shadowed by rule 1)
        return _zeolite_run(x, L, state)
    # default -> SGLang's baseline: baseline.py's kernel_fn for a layer other than the router
    return _bf16_gemm_dispatch_impl(x, state[layer][: data["config"]["n"]], None)
