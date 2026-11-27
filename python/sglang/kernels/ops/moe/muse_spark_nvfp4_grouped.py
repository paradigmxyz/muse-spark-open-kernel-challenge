# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# The Gluon/Triton kernels, the NVFP4 packing helpers and the kernel dispatch in
# this file are adapted from the Open Kernel Challenge muse_moe_w4a16 solution by
# team bigboateng (https://github.com/operatorstack/open-kernel-challenge-solutions),
# used under the MIT License below. _wsum_ks reproduces SGLang's post-expert norm
# kernel (Apache-2.0). The single-layout state, the torch routing for large row
# counts and the SGLang integration are new here.
#
# MIT License
#
# Copyright (c) 2026 bigboateng
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Routed NVFP4 (W4A16) MoE experts for one EP8 rank, on grouped Gluon kernels. From 128 tokens (verify) both GEMMs
run on the register path with a per-item token tile: W13 on work items of up to 32 rows (one weight decode for up to
32 token rows, 8/16/32-row tile per item) and W2 on items of up to 16 rows (8/16-row tile per item).

Pipeline (4 launches; 3 at decode 1, where each top-k slot is one item and the routing pass is skipped):
  1. _route (Triton, one CTA): maps global expert ids to this rank's experts, groups the (token, slot) pairs by expert
     (sorted, so pair order within an expert is deterministic) and writes a work list of (expert, first row, end row)
     items of at most BM rows.
  2. _w13_silu (Gluon): for each work item and 64-row N tile, streams the expert's gate and up weight rows once,
     multiplies them with the item's token rows and writes silu(gate) * up (BF16) per pair.
  3. _w2 (Gluon): the same for W2 on the intermediate rows, writing BF16 expert outputs per pair.
  4. SGLang's fused post-expert-norm weighted-sum Triton kernel: RMSNorm with kernel-ready weight, gate weight, sum over slots.

GEMM data path (per CTA: 4 warps, 64 weight rows, K in blocks of 256):
- Weights stay NVFP4. Repacking only permutes the bits inside each 32-bit word of packed E2M1 codes (lossless), so
  that one rotate and one mask place a pair of codes in BF16 bit positions (value * 2^-126); a bf16x2 multiply by
  the E4M3 block scale (times 2^119, exact) completes the decode. The remaining 2^7 and the FP32 global scale are
  applied to the FP32 accumulator.
- Weight words are loaded from global memory straight into the registers of the mma_v2 A operand
  (k_width-2 operand layout; logical K k' = 32 w + 16 b3 + 8 b2 + 2 q + b0 maps to physical K 64 q + 8 w + 4 b3 +
  2 b2 + b0, so each thread's K values are 32 contiguous bytes); the decode happens in those registers, with no
  shared memory for weights.
- Activations are the B operand, loaded once per CTA at every token count. They go through an XOR-swizzled shared
  buffer read by each warp in the B-operand layout (mma_v2), at every token count (VERIFY_SMB = False). With
  VERIFY_SMB, from SMB_MIN_M tokens (verify 16/32) each K block is instead stored as a 128-byte-swizzled [BM, BK]
  tile in the logical K order; on sm_90 (H200) the GEMMs multiply it with warpgroup_mma (wgmma), decoding the
  weights in K chunks of 64 just before each chunk's wgmma (register A operand); elsewhere mma_v2 reads the tile.
- Token tiles: 8 rows for M <= 32 tokens, 16 rows otherwise (shape-based choice).
- W13's register allocation is capped at 96 from SMB_MIN_M tokens so more CTAs fit per SM (H200 measurement).
- At M <= PF_MAX_M tokens (decode 1) each GEMM double-buffers its weight and scale loads in registers: the next K
  block is requested before the current one is decoded, so a CTA has two blocks in flight.
BF16 roundings follow SGLang's path: h rounded to BF16 before SiLU, the SiLU result and the product rounded to BF16,
W2 outputs in BF16.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma

from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    _post_expert_norm_weighted_sum_kernel,
)


TOP_K = 8
SCALE_BIAS = gl.constexpr(2.0 ** 119)
ACC_BIAS = gl.constexpr(2.0 ** 7)
BM = 16
BN = 64
BK = 256
NUM_WARPS = 4
XS_MIN_M = 1
W13_MAXNREG = {}  # W13 register cap by token count (occupancy, measured on the H200); M >= SMB_MIN_M uses W13_MAXNREG_BIG
W13_MAXNREG_BIG = 96
D1_W13_SPLIT = 2  # K split of the decode-1 W13 (partials reduced by _d1_reduce)
D1_W2_KS = 4  # K split of the decode-1 W2
PF_MAX_M = 1  # weight prefetch (register double buffer) at decode 1 only
SMB_MIN_M = 128  # shared-B path (wgmma on sm_90, mma_v2 elsewhere, which checks its data path) from this many tokens
# The shared-B path is off. From SMB_MIN_M tokens both GEMMs run the register path (shared X
# tile, mma_v2), W13 still capped at 96 registers: on the H200 that is 7-8% faster per
# verify call than shared-B + wgmma, bit-exact. Set True to restore the shared-B verify path.
VERIFY_SMB = False
MIX_MIN_M = 128  # from this many tokens the GEMMs are _w13_mix/_w2_mix (token tile chosen per work item)
# True keeps W2 at verify on the shared-B path (shared-B + wgmma, _w2) and changes only W13. False (used) runs
# W2 on the register path with the per-item tile as well.
W2_VERIFY_C175 = False
# From MIX_MIN_M tokens W13 runs on its own work list of items of up to BM_W13 rows (one weight decode for up
# to 32 token rows; 8/16/32-row tile per item) while W2 keeps the 16-row list; both lists come from one routing pass.
BM_W13 = 32
W13_MAXNREG_MIX = 128  # the 32-row tile needs 128 registers to run without spills


@triton.jit
def _route(ids_ptr, local_ptr, sorted_ptr, work_ptr, nwork_ptr, P, local_start,
           LOCAL: tl.constexpr, BM: tl.constexpr, P_BLOCK: tl.constexpr, W_MAX: tl.constexpr):
    offs = tl.arange(0, P_BLOCK)
    pm = offs < P
    gid = tl.load(ids_ptr + offs, mask=pm, other=-1)
    lid = gid - local_start
    live = pm & (lid >= 0) & (lid < LOCAL)
    lid = tl.where(live, lid, -1)
    tl.store(local_ptr + offs, lid, mask=pm)
    # Pairs grouped by local expert, in pair order within an expert (deterministic); non-local pairs last.
    key = tl.where(live, lid * P_BLOCK + offs, LOCAL * P_BLOCK + offs)
    skey = tl.sort(key)
    tl.store(sorted_ptr + offs, skey % P_BLOCK, mask=pm)
    counts = tl.histogram(tl.maximum(lid, 0), LOCAL, mask=live)
    starts = tl.cumsum(counts, 0) - counts
    chunks = (counts + BM - 1) // BM
    coff = tl.cumsum(chunks, 0) - chunks
    total = tl.sum(chunks, 0)
    e_ar = tl.arange(0, LOCAL)
    w = tl.arange(0, W_MAX)
    sel = (coff[None, :] <= w[:, None]) & ((coff + chunks)[None, :] > w[:, None])
    owner = tl.sum(tl.where(sel, e_ar[None, :], 0), 1)
    c_first = tl.sum(tl.where(sel, coff[None, :], 0), 1)
    e_start = tl.sum(tl.where(sel, starts[None, :], 0), 1)
    e_cnt = tl.sum(tl.where(sel, counts[None, :], 0), 1)
    r0 = e_start + (w - c_first) * BM
    r1 = tl.minimum(r0 + BM, e_start + e_cnt)
    wm = w < total
    tl.store(work_ptr + w * 3 + 0, owner, mask=wm)
    tl.store(work_ptr + w * 3 + 1, r0, mask=wm)
    tl.store(work_ptr + w * 3 + 2, r1, mask=wm)
    tl.store(nwork_ptr, total)


@triton.jit
def _route2(ids_ptr, local_ptr, sorted_ptr, work_ptr, nwork_ptr, work2_ptr, nwork2_ptr, P, local_start,
            LOCAL: tl.constexpr, BM: tl.constexpr, BM2: tl.constexpr, P_BLOCK: tl.constexpr, W_MAX: tl.constexpr,
            W_MAX2: tl.constexpr):
    """_route, plus a second work list over the same sorted pairs with items of at most BM2 rows (W13's)."""
    offs = tl.arange(0, P_BLOCK)
    pm = offs < P
    gid = tl.load(ids_ptr + offs, mask=pm, other=-1)
    lid = gid - local_start
    live = pm & (lid >= 0) & (lid < LOCAL)
    lid = tl.where(live, lid, -1)
    tl.store(local_ptr + offs, lid, mask=pm)
    key = tl.where(live, lid * P_BLOCK + offs, LOCAL * P_BLOCK + offs)
    skey = tl.sort(key)
    tl.store(sorted_ptr + offs, skey % P_BLOCK, mask=pm)
    counts = tl.histogram(tl.maximum(lid, 0), LOCAL, mask=live)
    starts = tl.cumsum(counts, 0) - counts
    e_ar = tl.arange(0, LOCAL)
    chunks = (counts + BM - 1) // BM
    coff = tl.cumsum(chunks, 0) - chunks
    total = tl.sum(chunks, 0)
    w = tl.arange(0, W_MAX)
    sel = (coff[None, :] <= w[:, None]) & ((coff + chunks)[None, :] > w[:, None])
    owner = tl.sum(tl.where(sel, e_ar[None, :], 0), 1)
    c_first = tl.sum(tl.where(sel, coff[None, :], 0), 1)
    e_start = tl.sum(tl.where(sel, starts[None, :], 0), 1)
    e_cnt = tl.sum(tl.where(sel, counts[None, :], 0), 1)
    r0 = e_start + (w - c_first) * BM
    r1 = tl.minimum(r0 + BM, e_start + e_cnt)
    wm = w < total
    tl.store(work_ptr + w * 3 + 0, owner, mask=wm)
    tl.store(work_ptr + w * 3 + 1, r0, mask=wm)
    tl.store(work_ptr + w * 3 + 2, r1, mask=wm)
    tl.store(nwork_ptr, total)
    chunks2 = (counts + BM2 - 1) // BM2
    coff2 = tl.cumsum(chunks2, 0) - chunks2
    total2 = tl.sum(chunks2, 0)
    w2 = tl.arange(0, W_MAX2)
    sel2 = (coff2[None, :] <= w2[:, None]) & ((coff2 + chunks2)[None, :] > w2[:, None])
    owner2 = tl.sum(tl.where(sel2, e_ar[None, :], 0), 1)
    c_first2 = tl.sum(tl.where(sel2, coff2[None, :], 0), 1)
    e_start2 = tl.sum(tl.where(sel2, starts[None, :], 0), 1)
    e_cnt2 = tl.sum(tl.where(sel2, counts[None, :], 0), 1)
    q0 = e_start2 + (w2 - c_first2) * BM2
    q1 = tl.minimum(q0 + BM2, e_start2 + e_cnt2)
    wm2 = w2 < total2
    tl.store(work2_ptr + w2 * 3 + 0, owner2, mask=wm2)
    tl.store(work2_ptr + w2 * 3 + 1, q0, mask=wm2)
    tl.store(work2_ptr + w2 * 3 + 2, q1, mask=wm2)
    tl.store(nwork2_ptr, total2)


_DECODE_ASM = gl.constexpr("""
{
.reg .b32 t, u;
and.b32 t, $4, 0x81C081C0;
mul.rn.bf16x2 $0, t, $6;
shf.l.wrap.b32 t, $4, $4, 4;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 $1, t, $6;
shf.l.wrap.b32 t, $4, $4, 10;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 $2, t, $6;
shf.l.wrap.b32 t, $4, $4, 6;
shf.l.wrap.b32 u, $4, $4, 14;
and.b32 t, t, 0x80C080C0;
and.b32 u, u, 0x01000100;
or.b32 t, t, u;
mul.rn.bf16x2 $3, t, $6;
}
""")
_DECODE_ASM16 = gl.constexpr("""
{
.reg .b32 t, u;
and.b32 t, $8, 0x81C081C0;
mul.rn.bf16x2 $0, t, $24;
and.b32 t, $10, 0x81C081C0;
mul.rn.bf16x2 $1, t, $25;
shf.l.wrap.b32 t, $8, $8, 4;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 $2, t, $24;
shf.l.wrap.b32 t, $10, $10, 4;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 $3, t, $25;
shf.l.wrap.b32 t, $8, $8, 10;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 $4, t, $24;
shf.l.wrap.b32 t, $10, $10, 10;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 $5, t, $25;
shf.l.wrap.b32 t, $8, $8, 6;
shf.l.wrap.b32 u, $8, $8, 14;
and.b32 t, t, 0x80C080C0;
and.b32 u, u, 0x01000100;
or.b32 t, t, u;
mul.rn.bf16x2 $6, t, $24;
shf.l.wrap.b32 t, $10, $10, 6;
shf.l.wrap.b32 u, $10, $10, 14;
and.b32 t, t, 0x80C080C0;
and.b32 u, u, 0x01000100;
or.b32 t, t, u;
mul.rn.bf16x2 $7, t, $25;
}
""")


# Layouts (CTA of 4 warps, BN = 64 weight rows, BM = 16 token rows, BK = 256).
MMA_L = gl.constexpr(gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]))
A_L = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=MMA_L.value, k_width=2))
B_L = gl.constexpr(gl.DotOperandLayout(operand_index=1, parent=MMA_L.value, k_width=2))
# packed words [BN rows, 4 (q), 8 (j)]: j in registers (contiguous 32 bytes), q in lanes
L3 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [8, 0, 0]],
    lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[16, 0, 0], [32, 0, 0]], block_bases=[], shape=[64, 4, 8]))
# Decode input/output [BN rows, 4 (q), 8 (word), 2 (b0), 2 (b2), 2 (b3)]: the 16 elements of one asm call are, in
# register order, (b0, row + 8, b2, b3): the MMA A quads of two k16 steps for rows r and r + 8.
LW16 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 0, 1, 0, 0], [8, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1],
               [0, 0, 1, 0, 0, 0], [0, 0, 2, 0, 0, 0], [0, 0, 4, 0, 0, 0]],
    lane_bases=[[0, 1, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0]],
    warp_bases=[[16, 0, 0, 0, 0, 0], [32, 0, 0, 0, 0, 0]], block_bases=[], shape=[64, 4, 8, 2, 2, 2]))
# The same decode for one K chunk of 64: words [BN, 4 (q), 2 (word)], so a chunk's decoded A operand is 16
# registers per thread instead of 64.
LW16C = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 0, 1, 0, 0], [8, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0]],
    lane_bases=[[0, 1, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0]],
    warp_bases=[[16, 0, 0, 0, 0, 0], [32, 0, 0, 0, 0, 0]], block_bases=[], shape=[64, 4, 2, 2, 2, 2]))
# block-scale bytes [BN, 4 (q), 4 (g)]
LS = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [8, 0, 0]],
    lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[16, 0, 0], [32, 0, 0]], block_bases=[], shape=[64, 4, 4]))
# activations [BM token rows, 4 (q), 64 (8j + i)]
LX = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [8, 0, 0]],
    lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[0, 0, 0], [0, 0, 0]], block_bases=[], shape=[16, 4, 64]))
# The same activation tile viewed as [64 rows (4n + q), 64]: per-warp read layout from shared memory ...
LX2 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [32, 0]],
    lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]],
    warp_bases=[[0, 0], [0, 0]], block_bases=[], shape=[64, 64]))
LX32 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [8, 0, 0], [16, 0, 0]],
    lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[0, 0, 0], [0, 0, 0]], block_bases=[], shape=[32, 4, 64]))
LX2_32 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [32, 0], [64, 0]],
    lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]],
    warp_bases=[[0, 0], [0, 0]], block_bases=[], shape=[128, 64]))
LX8 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32]],
    lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[0, 0, 0], [0, 0, 0]], block_bases=[], shape=[8, 4, 64]))
LX2_8 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
    lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]],
    warp_bases=[[0, 0], [0, 0]], block_bases=[], shape=[32, 64]))
# ... cooperative global load layout (each thread 16 contiguous bytes) ...
LXG = gl.constexpr(gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[4, 1], order=[1, 0]))
# ... and the shared buffer, 16-byte chunks XOR-swizzled by row so a quarter warp's rows hit distinct banks.
X_SMEM = gl.constexpr(gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0]))
# Shared-B mode: each K block of activations is stored once as [BM, BK] in the MMA's logical K order, 128-byte
# swizzled. On sm_90 (H200) the GEMMs read it with wgmma, the decoded weights being wgmma's register A operand (the
# k_width-2 operand layout below is the same register fragment); elsewhere mma_v2 reads it.
XB_SMEM = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2))
MMA3_8 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16]))
MMA3_16 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 16]))
A3_8 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=MMA3_8.value, k_width=2))
A3_16 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=MMA3_16.value, k_width=2))


@gluon.jit
def _idx3(D0: gl.constexpr, D1: gl.constexpr, D2: gl.constexpr, L: gl.constexpr):
    a = gl.arange(0, D0, layout=gl.SliceLayout(1, gl.SliceLayout(2, L)))
    b = gl.arange(0, D1, layout=gl.SliceLayout(0, gl.SliceLayout(2, L)))
    c = gl.arange(0, D2, layout=gl.SliceLayout(0, gl.SliceLayout(1, L)))
    return (gl.expand_dims(gl.expand_dims(a, 1), 2), gl.expand_dims(gl.expand_dims(b, 0), 2),
            gl.expand_dims(gl.expand_dims(c, 0), 1))


@gluon.jit
def _x8(v):
    v2 = gl.join(v, v)
    v4 = gl.join(v2, v2)
    return gl.join(v4, v4)


@gluon.jit
def _decode_tile(w3, sb, BN: gl.constexpr, BK: gl.constexpr, L3: gl.constexpr, A_L: gl.constexpr):
    """Packed words [BN, 4, 8] + scale bytes [BN, 4, 4] -> decoded A operand [BN, BK] (logical K
    k' = 32 w + 16 b3 + 8 b2 + 2 q + b0 <-> physical K 64 q + 8 w + 4 b3 + 2 b2 + b0)."""
    s = (sb.to(gl.float8e4nv, bitcast=True).to(gl.float32) * SCALE_BIAS).to(gl.bfloat16)
    s8 = gl.reshape(gl.join(s, s), [BN, 4, 8])
    w16 = gl.convert_layout(_x8(w3), LW16)
    s16 = gl.convert_layout(_x8(s8), LW16)
    t = gl.inline_asm_elementwise(_DECODE_ASM16, "=r,=r,=r,=r,=r,=r,=r,=r," + ",".join(["r"] * 24), [w16, s16],
                                  dtype=gl.bfloat16, is_pure=True, pack=16)
    t = gl.reshape(gl.permute(t, (0, 2, 5, 4, 1, 3)), [BN, BK])
    return gl.convert_layout(t, A_L, assert_trivial=True)


@gluon.jit
def _wsplit4(w3, BN: gl.constexpr):
    """Packed words [BN, 4, 8] (word w = 4 c1 + 2 c0 + wl) -> the four K chunks c = 2 c1 + c0, each [BN, 4, 2]."""
    lo, hi = gl.split(gl.permute(gl.reshape(w3, [BN, 4, 2, 2, 2]), (0, 1, 4, 2, 3)))
    c0, c2 = gl.split(lo)
    c1, c3 = gl.split(hi)
    return c0, c1, c2, c3


@gluon.jit
def _ssplit4(sb, BN: gl.constexpr):
    """Scale bytes [BN, 4, 4] (group g = chunk c = 2 c1 + c0) -> four [BN, 4, 1]."""
    lo, hi = gl.split(gl.reshape(sb, [BN, 4, 2, 2]))
    c0, c2 = gl.split(lo)
    c1, c3 = gl.split(hi)
    return gl.expand_dims(c0, 2), gl.expand_dims(c1, 2), gl.expand_dims(c2, 2), gl.expand_dims(c3, 2)


@gluon.jit
def _mma_chunk(wc, sc, xb_s, C: gl.constexpr, acc, BN: gl.constexpr, a_l: gl.constexpr, HOP: gl.constexpr):
    """Decode K chunk C (64 logical K) and multiply it with the matching 64 columns of the shared activation tile."""
    s = (sc.to(gl.float8e4nv, bitcast=True).to(gl.float32) * SCALE_BIAS).to(gl.bfloat16)
    s2 = gl.reshape(gl.join(s, s), [BN, 4, 2])
    w16 = gl.convert_layout(_x8(wc), LW16C)
    s16 = gl.convert_layout(_x8(s2), LW16C)
    t = gl.inline_asm_elementwise(_DECODE_ASM16, "=r,=r,=r,=r,=r,=r,=r,=r," + ",".join(["r"] * 24), [w16, s16],
                                  dtype=gl.bfloat16, is_pure=True, pack=16)
    a = gl.convert_layout(gl.reshape(gl.permute(t, (0, 2, 5, 4, 1, 3)), [BN, 64]), a_l)
    bv = xb_s.slice(64 * C, 64, dim=1).permute((1, 0))
    if HOP:
        acc = warpgroup_mma(a, bv, acc)
    else:
        acc = mma_v2(a, bv.load(B_L), acc)
    return acc


@gluon.jit
def _xg_offsets(sorted_ptr, r0, r1, K: gl.constexpr, BY_TOKEN: gl.constexpr, BM: gl.constexpr):
    """Offsets/mask [4 BM, 64] in LXG for the cooperative load: row 4n + q, column c -> x[row_n, 64q + c]."""
    rr = gl.arange(0, 4 * BM, layout=gl.SliceLayout(1, LXG))
    cc = gl.arange(0, 64, layout=gl.SliceLayout(0, LXG))
    rv = r0 + rr // 4
    pair = gl.load(sorted_ptr + rv, mask=rv < r1, other=0)
    row = pair // 8 if BY_TOKEN else pair
    off = gl.expand_dims(row * K + (rr % 4) * 64, 1) + gl.expand_dims(cc, 0)
    msk = gl.expand_dims(rv < r1, 1) & gl.expand_dims(cc >= 0, 0)
    return off, msk


@gluon.jit
def _x_shared(x_ptr, off, msk, k0, x_s, BM: gl.constexpr, BK: gl.constexpr):
    xg = gl.load(x_ptr + off + k0, mask=msk, other=0.0)
    gl.barrier()
    x_s.store(xg)
    gl.barrier()
    if BM == 8:
        xv = gl.reshape(x_s.load(LX2_8), [BM, 4, 64])
    elif BM == 32:
        xv = gl.reshape(x_s.load(LX2_32), [BM, 4, 64])
    else:
        xv = gl.reshape(x_s.load(LX2), [BM, 4, 64])
    return _x_tile(xv, BM, BK, B_L)


@gluon.jit
def _xb_store(x_ptr, off, msk, k0, xb_s, BM: gl.constexpr, BK: gl.constexpr):
    """Cooperative load of one K block of activations, stored to xb_s as [n, k' = 32 w + 16 b3 + 8 b2 + 2 q + b0]."""
    xg = gl.load(x_ptr + off + k0, mask=msk, other=0.0)  # [4 BM, 64]: row 4 n + q, column 8 w + 4 b3 + 2 b2 + b0
    xl = gl.reshape(gl.permute(gl.reshape(xg, [BM, 4, 8, 2, 2, 2]), (0, 2, 3, 4, 1, 5)), [BM, BK])
    gl.barrier()
    xb_s.store(xl)
    fence_async_shared()
    gl.barrier()


@gluon.jit
def _x_tile(xv, BM: gl.constexpr, BK: gl.constexpr, B_L: gl.constexpr):
    # [n, q, 64 physical = 8 w + 4 b3 + 2 b2 + b0] -> [k' = 32 w + 16 b3 + 8 b2 + 2 q + b0, n]
    xb = gl.reshape(gl.permute(gl.reshape(xv, [BM, 4, 8, 2, 2, 2]), (2, 3, 4, 1, 5, 0)), [BK, BM])
    return gl.convert_layout(xb, B_L, assert_trivial=BM != 32)


@gluon.jit
def _w13_silu(x_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, work_ptr, nwork_ptr, out_ptr,
              K: gl.constexpr, I: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, BM: gl.constexpr,
              XS: gl.constexpr, SMB: gl.constexpr = False, HOP: gl.constexpr = False,
              CHK: gl.constexpr = False, PF: gl.constexpr = False,
              DIRECT: gl.constexpr = False, NLOC: gl.constexpr = 32, IL: gl.constexpr = False,
              SPLIT: gl.constexpr = 1):
    mma: gl.constexpr = (MMA3_8 if BM == 8 else MMA3_16) if HOP else MMA_L
    a_l: gl.constexpr = (A3_8 if BM == 8 else A3_16) if HOP else A_L
    pid_n = gl.program_id(0)
    pid_w = gl.program_id(1)
    KS: gl.constexpr = K // SPLIT  # with SPLIT > 1 (M = 1 only) program (., ., k) covers K part k and stores
    pid_k = gl.program_id(2) if SPLIT > 1 else 0  # fp32 gate/up partial sums; _d1_reduce adds them
    kb = pid_k * KS
    if DIRECT:  # M = 1: slot pid_w of the only token is one item of one row; no routing pass
        e = gl.load(work_ptr + pid_w) - gl.load(nwork_ptr)
        active = (e >= 0) & (e < NLOC)
        e = e * active.to(gl.int32)
        r0 = pid_w
        r1 = pid_w + active.to(gl.int32)
        if pid_n + pid_k == 0:  # this slot's local expert id, or -1, for the post-expert norm
            gl.store(nwork_ptr + 1 + pid_w, e + active.to(gl.int32) - 1)
    else:
        active = pid_w < gl.load(nwork_ptr)
        e = gl.load(work_ptr + pid_w * 3 + 0)
        r0 = gl.load(work_ptr + pid_w * 3 + 1)
        r1 = gl.load(work_ptr + pid_w * 3 + 2)
    if active:
        n0 = pid_n * BN
        rw, qw, jw = _idx3(BN, 4, 8, L3)
        KB: gl.constexpr = K // BK  # tile-major weights, see _tile_major
        BLKW: gl.constexpr = BN * 36 if IL else BN * 32  # IL: codes then scales per 9216 B block
        BLKB: gl.constexpr = BN * 144 if IL else BN * 16
        S0: gl.constexpr = BN * 128 if IL else 0
        w_off = (e * (2 * I // BN) + pid_n) * KB * BLKW + rw * 32 + qw * 8 + jw
        rs, qs, gs_ = _idx3(BN, 4, 4, LS)
        s_off = (e * (2 * I // BN) + pid_n) * KB * BLKB + S0 + rs * 16 + qs * 4 + gs_
        mx, qx, cx = _idx3(BM, 4, 64, LX8 if BM == 8 else (LX32 if BM == 32 else LX))
        rv = r0 + mx
        pair = gl.load(sorted_ptr + rv, mask=rv < r1, other=0)
        x_off = (pair // 8) * K + qx * 64 + cx
        x_mask = (rv < r1) & (cx >= 0)
        xoff, xmsk = _xg_offsets(sorted_ptr, r0, r1, K, True, BM)
        x_s = gl.allocate_shared_memory(gl.bfloat16, [4 * BM, 64], X_SMEM)
        xb_s = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], XB_SMEM)
        wp = w_ptr.to(gl.pointer_type(gl.int32))
        acc_g = gl.zeros([BN, BM], gl.float32, layout=mma)
        acc_u = gl.zeros([BN, BM], gl.float32, layout=mma)
        if PF:  # register double buffer: block k0 + BK is requested before block k0 is decoded
            wg_n = gl.load(wp + w_off + (kb // BK) * BLKW)
            sg_n = gl.load(sf_ptr + s_off + (kb // BK) * BLKB)
            wu_n = gl.load(wp + w_off + (I // BN) * KB * BLKW + (kb // BK) * BLKW)
            su_n = gl.load(sf_ptr + s_off + (I // BN) * KB * BLKB + (kb // BK) * BLKB)
        for k0 in range(kb, kb + KS, BK):
            if PF:
                wg = wg_n
                sg = sg_n
                wu = wu_n
                su = su_n
                kn = k0 + BK
                wm = (rw >= 0) & (kn < kb + KS)
                sm = (rs >= 0) & (kn < kb + KS)
                wg_n = gl.load(wp + w_off + (kn // BK) * BLKW, mask=wm, other=0)
                sg_n = gl.load(sf_ptr + s_off + (kn // BK) * BLKB, mask=sm)
                wu_n = gl.load(wp + w_off + (I // BN) * KB * BLKW + (kn // BK) * BLKW, mask=wm, other=0)
                su_n = gl.load(sf_ptr + s_off + (I // BN) * KB * BLKB + (kn // BK) * BLKB, mask=sm)
            else:
                wg = gl.load(wp + w_off + (k0 // BK) * BLKW)
                sg = gl.load(sf_ptr + s_off + (k0 // BK) * BLKB)
                wu = gl.load(wp + w_off + (I // BN) * KB * BLKW + (k0 // BK) * BLKW)
                su = gl.load(sf_ptr + s_off + (I // BN) * KB * BLKB + (k0 // BK) * BLKB)
            if SMB:
                _xb_store(x_ptr, xoff, xmsk, k0, xb_s, BM, BK)
                if CHK:
                    g0, g1, g2, g3 = _wsplit4(wg, BN)
                    h0, h1, h2, h3 = _ssplit4(sg, BN)
                    acc_g = _mma_chunk(g0, h0, xb_s, 0, acc_g, BN, a_l, HOP)
                    acc_g = _mma_chunk(g1, h1, xb_s, 1, acc_g, BN, a_l, HOP)
                    acc_g = _mma_chunk(g2, h2, xb_s, 2, acc_g, BN, a_l, HOP)
                    acc_g = _mma_chunk(g3, h3, xb_s, 3, acc_g, BN, a_l, HOP)
                    u0, u1, u2, u3 = _wsplit4(wu, BN)
                    v0, v1, v2, v3 = _ssplit4(su, BN)
                    acc_u = _mma_chunk(u0, v0, xb_s, 0, acc_u, BN, a_l, HOP)
                    acc_u = _mma_chunk(u1, v1, xb_s, 1, acc_u, BN, a_l, HOP)
                    acc_u = _mma_chunk(u2, v2, xb_s, 2, acc_u, BN, a_l, HOP)
                    acc_u = _mma_chunk(u3, v3, xb_s, 3, acc_u, BN, a_l, HOP)
                elif HOP:
                    acc_g = warpgroup_mma(_decode_tile(wg, sg, BN, BK, L3, a_l), xb_s.permute((1, 0)), acc_g)
                    acc_u = warpgroup_mma(_decode_tile(wu, su, BN, BK, L3, a_l), xb_s.permute((1, 0)), acc_u)
                else:
                    xb = xb_s.permute((1, 0)).load(B_L)
                    acc_g = mma_v2(_decode_tile(wg, sg, BN, BK, L3, A_L), xb, acc_g)
                    acc_u = mma_v2(_decode_tile(wu, su, BN, BK, L3, A_L), xb, acc_u)
            else:
                if XS:
                    xb = _x_shared(x_ptr, xoff, xmsk, k0, x_s, BM, BK)
                else:
                    xb = _x_tile(gl.load(x_ptr + x_off + k0, mask=x_mask, other=0.0), BM, BK, B_L)
                acc_g = mma_v2(_decode_tile(wg, sg, BN, BK, L3, A_L), xb, acc_g)
                acc_u = mma_v2(_decode_tile(wu, su, BN, BK, L3, A_L), xb, acc_u)
        n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
        m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
        ro = r0 + m_o
        pair_o = gl.load(sorted_ptr + ro, mask=ro < r1, other=0)
        omask = gl.expand_dims(ro < r1, 0) & gl.expand_dims(n_o >= 0, 1)
        if SPLIT > 1:  # fp32 partials [SPLIT, TOP_K, 2 I], gate columns then up columns
            pptr = out_ptr + pid_k * (8 * 2 * I) + gl.expand_dims(pair_o, 0) * (2 * I) + gl.expand_dims(n0 + n_o, 1)
            gl.store(pptr, acc_g, mask=omask)
            gl.store(pptr + I, acc_u, mask=omask)
        else:
            g = gl.load(gs_ptr + e) * ACC_BIAS
            hg = (acc_g * g).to(gl.bfloat16).to(gl.float32)
            hu = (acc_u * g).to(gl.bfloat16).to(gl.float32)
            inter = (hg / (1.0 + gl.exp(-hg))).to(gl.bfloat16).to(gl.float32) * hu
            optr = out_ptr + gl.expand_dims(pair_o, 0) * I + gl.expand_dims(n0 + n_o, 1)
            gl.store(optr, inter.to(gl.bfloat16), mask=omask)


@gluon.jit
def _gu_split(t, BN: gl.constexpr, BM: gl.constexpr):
    """[BN, BM] with rows 16 s + 8 g + i -> (g = 0 part, g = 1 part), each [BN / 16, 8, BM] (row 8 apart: one thread)."""
    return gl.split(gl.permute(gl.reshape(t, [BN // 16, 2, 8, BM]), (0, 2, 3, 1)))


@gluon.jit
def _w2(a_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, work_ptr, nwork_ptr, out_ptr,
        K: gl.constexpr, N: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, BM: gl.constexpr, XS: gl.constexpr,
        SMB: gl.constexpr = False, HOP: gl.constexpr = False,
              CHK: gl.constexpr = False, PF: gl.constexpr = False,
              DIRECT: gl.constexpr = False, NLOC: gl.constexpr = 32, GU: gl.constexpr = False,
        IL: gl.constexpr = False):
    mma: gl.constexpr = (MMA3_8 if BM == 8 else MMA3_16) if HOP else MMA_L
    a_l: gl.constexpr = (A3_8 if BM == 8 else A3_16) if HOP else A_L
    pid_n = gl.program_id(0)
    pid_w = gl.program_id(1)
    if DIRECT:  # M = 1: slot pid_w of the only token is one item of one row; no routing pass
        e = gl.load(work_ptr + pid_w) - gl.load(nwork_ptr)
        active = (e >= 0) & (e < NLOC)
        e = e * active.to(gl.int32)
        r0 = pid_w
        r1 = pid_w + active.to(gl.int32)
        if GU:
            if pid_n == 0:  # this slot's local expert id, or -1, for the post-expert norm
                gl.store(nwork_ptr + 1 + pid_w, e + active.to(gl.int32) - 1)
    else:
        active = pid_w < gl.load(nwork_ptr)
        e = gl.load(work_ptr + pid_w * 3 + 0)
        r0 = gl.load(work_ptr + pid_w * 3 + 1)
        r1 = gl.load(work_ptr + pid_w * 3 + 2)
    if active:
        n0 = pid_n * BN
        rw, qw, jw = _idx3(BN, 4, 8, L3)
        KB: gl.constexpr = K // BK  # tile-major weights
        BLKW: gl.constexpr = BN * 36 if IL else BN * 32
        BLKB: gl.constexpr = BN * 144 if IL else BN * 16
        S0: gl.constexpr = BN * 128 if IL else 0
        w_off = (e * (N // BN) + pid_n) * KB * BLKW + rw * 32 + qw * 8 + jw
        rs, qs, gs_ = _idx3(BN, 4, 4, LS)
        s_off = (e * (N // BN) + pid_n) * KB * BLKB + S0 + rs * 16 + qs * 4 + gs_
        mx, qx, cx = _idx3(BM, 4, 64, LX8 if BM == 8 else (LX32 if BM == 32 else LX))
        rv = r0 + mx
        pair = gl.load(sorted_ptr + rv, mask=rv < r1, other=0)
        x_off = (pair // 8 if GU else pair) * K + qx * 64 + cx
        x_mask = (rv < r1) & (cx >= 0)
        xoff, xmsk = _xg_offsets(sorted_ptr, r0, r1, K, GU, BM)
        x_s = gl.allocate_shared_memory(gl.bfloat16, [4 * BM, 64], X_SMEM)
        xb_s = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], XB_SMEM)
        wp = w_ptr.to(gl.pointer_type(gl.int32))
        acc = gl.zeros([BN, BM], gl.float32, layout=mma)
        if PF:
            wq_n = gl.load(wp + w_off)
            sq_n = gl.load(sf_ptr + s_off)
        for k0 in range(0, K, BK):
            if PF:
                wq = wq_n
                sq = sq_n
                kn = k0 + BK
                wq_n = gl.load(wp + w_off + (kn // BK) * BLKW, mask=(rw >= 0) & (kn < K), other=0)
                sq_n = gl.load(sf_ptr + s_off + (kn // BK) * BLKB, mask=(rs >= 0) & (kn < K))
            else:
                wq = gl.load(wp + w_off + (k0 // BK) * BLKW)
                sq = gl.load(sf_ptr + s_off + (k0 // BK) * BLKB)
            if SMB:
                _xb_store(a_ptr, xoff, xmsk, k0, xb_s, BM, BK)
                if CHK:
                    q0, q1, q2, q3 = _wsplit4(wq, BN)
                    p0, p1, p2, p3 = _ssplit4(sq, BN)
                    acc = _mma_chunk(q0, p0, xb_s, 0, acc, BN, a_l, HOP)
                    acc = _mma_chunk(q1, p1, xb_s, 1, acc, BN, a_l, HOP)
                    acc = _mma_chunk(q2, p2, xb_s, 2, acc, BN, a_l, HOP)
                    acc = _mma_chunk(q3, p3, xb_s, 3, acc, BN, a_l, HOP)
                elif HOP:
                    acc = warpgroup_mma(_decode_tile(wq, sq, BN, BK, L3, a_l), xb_s.permute((1, 0)), acc)
                else:
                    acc = mma_v2(_decode_tile(wq, sq, BN, BK, L3, A_L), xb_s.permute((1, 0)).load(B_L), acc)
            else:
                if XS:
                    xb = _x_shared(a_ptr, xoff, xmsk, k0, x_s, BM, BK)
                else:
                    xb = _x_tile(gl.load(a_ptr + x_off + k0, mask=x_mask, other=0.0), BM, BK, B_L)
                acc = mma_v2(_decode_tile(wq, sq, BN, BK, L3, A_L), xb, acc)
        y = acc * (gl.load(gs_ptr + e) * ACC_BIAS)
        n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
        m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
        ro = r0 + m_o
        pair_o = gl.load(sorted_ptr + ro, mask=ro < r1, other=0)
        if GU:  # rows 16 s + i are gate column 8 s + i of this tile's 32, rows 16 s + 8 + i its up rows
            rows2 = gl.expand_dims(n_o, 1) + gl.expand_dims(m_o * 0, 0)
            pair2 = gl.expand_dims(pair_o, 0) + gl.expand_dims(n_o * 0, 1)
            msk2 = gl.expand_dims(ro < r1, 0) & gl.expand_dims(n_o >= 0, 1)
            hg, hu = _gu_split(y, BN, BM)
            rg, _ru = _gu_split(rows2, BN, BM)
            pg, _pu = _gu_split(pair2, BN, BM)
            mg, _mu = _gu_split(msk2.to(gl.int32), BN, BM)
            hg = hg.to(gl.bfloat16).to(gl.float32)
            hu = hu.to(gl.bfloat16).to(gl.float32)
            v = (hg / (1.0 + gl.exp(-hg))).to(gl.bfloat16).to(gl.float32) * hu
            col = pid_n * (BN // 2) + (rg // 16) * 8 + rg % 8
            gl.store(out_ptr + pg * (N // 2) + col, v.to(gl.bfloat16), mask=mg != 0)
        else:
            optr = out_ptr + gl.expand_dims(pair_o, 0) * N + gl.expand_dims(n0 + n_o, 1)
            gl.store(optr, y.to(gl.bfloat16), mask=gl.expand_dims(ro < r1, 0) & gl.expand_dims(n_o >= 0, 1))
    if DIRECT and not GU:
        if r1 == r0:  # non-local slot: zero output row, which the post-expert norm maps to zero
            zl: gl.constexpr = gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[4], order=[0])
            zo = gl.arange(0, BN, layout=zl)
            gl.store(out_ptr + pid_w * N + pid_n * BN + zo, gl.zeros([BN], gl.bfloat16, layout=zl))


# ---- split-K W2 at decode 1 ----
# _w2_ks splits decode-1 W2 over K into KS CTAs writing fp32 partials; _wsum_ks is SGLang's post-expert norm weighted
# sum (same math, order and rsqrt) that first adds the KS partials and rounds once to BF16.
@gluon.jit
def _w2_ks(a_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, work_ptr, nwork_ptr, out_ptr,
           K: gl.constexpr, N: gl.constexpr, BK: gl.constexpr, BM: gl.constexpr, KS: gl.constexpr,
           PF: gl.constexpr, NLOC: gl.constexpr = 32):
    BN: gl.constexpr = 64
    pid_n = gl.program_id(0)
    pid_w = gl.program_id(1)
    pid_k = gl.program_id(2)
    e = gl.load(work_ptr + pid_w) - gl.load(nwork_ptr)
    active = (e >= 0) & (e < NLOC)
    e = e * active.to(gl.int32)
    r0 = pid_w
    r1 = pid_w + active.to(gl.int32)
    if active:
        KB: gl.constexpr = K // BK
        KSB: gl.constexpr = KB // KS  # K blocks per split
        kb0 = pid_k * KSB
        rw, qw, jw = _idx3(BN, 4, 8, L3)
        w_off = (e * (N // BN) + pid_n) * KB * (BN * 32) + rw * 32 + qw * 8 + jw
        rs, qs, gs_ = _idx3(BN, 4, 4, LS)
        s_off = (e * (N // BN) + pid_n) * KB * (BN * 16) + rs * 16 + qs * 4 + gs_
        xoff, xmsk = _xg_offsets(sorted_ptr, r0, r1, K, False, BM)
        x_s = gl.allocate_shared_memory(gl.bfloat16, [4 * BM, 64], X_SMEM)
        wp = w_ptr.to(gl.pointer_type(gl.int32))
        acc = gl.zeros([BN, BM], gl.float32, layout=MMA_L)
        if PF:
            wq_n = gl.load(wp + w_off + kb0 * (BN * 32))
            sq_n = gl.load(sf_ptr + s_off + kb0 * (BN * 16))
        for j in range(0, KSB):
            kb = kb0 + j
            if PF:
                wq = wq_n
                sq = sq_n
                more = j + 1 < KSB
                wq_n = gl.load(wp + w_off + (kb + 1) * (BN * 32), mask=(rw >= 0) & more, other=0)
                sq_n = gl.load(sf_ptr + s_off + (kb + 1) * (BN * 16), mask=(rs >= 0) & more)
            else:
                wq = gl.load(wp + w_off + kb * (BN * 32))
                sq = gl.load(sf_ptr + s_off + kb * (BN * 16))
            xb = _x_shared(a_ptr, xoff, xmsk, kb * BK, x_s, BM, BK)
            acc = mma_v2(_decode_tile(wq, sq, BN, BK, L3, A_L), xb, acc)
        y = acc * (gl.load(gs_ptr + e) * ACC_BIAS)
        n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, MMA_L))
        m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, MMA_L))
        ro = r0 + m_o
        pair_o = gl.load(sorted_ptr + ro, mask=ro < r1, other=0)
        optr = out_ptr + pid_k * (8 * N) + gl.expand_dims(pair_o, 0) * N + gl.expand_dims(pid_n * BN + n_o, 1)
        gl.store(optr, y, mask=gl.expand_dims(ro < r1, 0) & gl.expand_dims(n_o >= 0, 1))


@triton.jit
def _wsum_ks(Y, NW, TW, OUT, IDS, eps, H: tl.constexpr, KS: tl.constexpr, TOPK: tl.constexpr, FP32: tl.constexpr, WEIGHT_FIRST: tl.constexpr, BLOCK_H: tl.constexpr):
    """SGLang's _post_expert_norm_weighted_sum_kernel (APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, HAS_IDS; same math,
    order and rsqrt), with one change: FP32 means Y holds KS fp32 partial rows per slot, summed and rounded to BF16
    (as W2's BF16 output is) before the unchanged norm."""
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    w = tl.load(NW + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        live = tl.load(IDS + t * TOPK + k) >= 0
        if live:
            if FP32:
                x = tl.zeros([BLOCK_H], tl.float32)
                for s in tl.static_range(KS):
                    x += tl.load(Y + s * (TOPK * H) + (t * TOPK + k) * H + offs, mask=mask, other=0.0)
                x = x.to(tl.bfloat16).to(tl.float32)
            else:
                x = tl.load(Y + (t * TOPK + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            if WEIGHT_FIRST:
                y = x * w
                var = tl.sum(y * y, axis=0) / H
                y = y * tl.rsqrt(var + eps)
            else:
                var = tl.sum(x * x, axis=0) / H
                y = x * tl.rsqrt(var + eps) * w
            acc += y * tl.load(TW + t * TOPK + k).to(tl.float32)
    tl.store(OUT + t * H + offs, acc.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _d1_reduce(P, GS, IDS, INTER, I: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr, NLOC: tl.constexpr):
    """M = 1: inter[slot] = SiLU(gate) * up from W13's S fp32 partials [S, 8, 2I] of each local slot, with
    W13's own scale and roundings. Program (slot, column block); non-local slots return."""
    slot = tl.program_id(0)
    lid = tl.load(IDS + slot)
    if (lid >= 0) & (lid < NLOC):
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        ga = tl.zeros([BLOCK], tl.float32)
        ua = tl.zeros([BLOCK], tl.float32)
        for s in tl.static_range(S):
            ga += tl.load(P + s * (8 * 2 * I) + slot * (2 * I) + c)
            ua += tl.load(P + s * (8 * 2 * I) + slot * (2 * I) + I + c)
        g = tl.load(GS + lid) * 128.0  # ACC_BIAS
        hg = (ga * g).to(tl.bfloat16).to(tl.float32)
        hu = (ua * g).to(tl.bfloat16).to(tl.float32)
        v = (hg / (1.0 + tl.exp(-hg))).to(tl.bfloat16).to(tl.float32) * hu
        tl.store(INTER + slot * I + c, v.to(tl.bfloat16))


# Verify-path kernels whose CTAs pick their token tile per work item. An item of at most 8 rows
# (most experts' last item at verify) runs the 8-row tile: half the MMAs, X staging and epilogue of a 16-row tile,
# with the same weight stream and decode. The bodies are _w13_silu's and _w2's non-DIRECT bodies.
@gluon.jit
def _w13_item(x_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
              K: gl.constexpr, I: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, BM: gl.constexpr,
              XS: gl.constexpr, SMB: gl.constexpr, HOP: gl.constexpr, CHK: gl.constexpr, PF: gl.constexpr):
    mma: gl.constexpr = (MMA3_8 if BM == 8 else MMA3_16) if HOP else MMA_L
    a_l: gl.constexpr = (A3_8 if BM == 8 else A3_16) if HOP else A_L
    n0 = pid_n * BN
    rw, qw, jw = _idx3(BN, 4, 8, L3)
    KB: gl.constexpr = K // BK  # tile-major weights, see _tile_major
    w_off = (e * (2 * I // BN) + pid_n) * KB * (BN * 32) + rw * 32 + qw * 8 + jw
    rs, qs, gs_ = _idx3(BN, 4, 4, LS)
    s_off = (e * (2 * I // BN) + pid_n) * KB * (BN * 16) + rs * 16 + qs * 4 + gs_
    mx, qx, cx = _idx3(BM, 4, 64, LX8 if BM == 8 else (LX32 if BM == 32 else LX))
    rv = r0 + mx
    pair = gl.load(sorted_ptr + rv, mask=rv < r1, other=0)
    x_off = (pair // 8) * K + qx * 64 + cx
    x_mask = (rv < r1) & (cx >= 0)
    xoff, xmsk = _xg_offsets(sorted_ptr, r0, r1, K, True, BM)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [4 * BM, 64], X_SMEM)
    xb_s = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], XB_SMEM)
    wp = w_ptr.to(gl.pointer_type(gl.int32))
    acc_g = gl.zeros([BN, BM], gl.float32, layout=mma)
    acc_u = gl.zeros([BN, BM], gl.float32, layout=mma)
    if PF:  # register double buffer: block k0 + BK is requested before block k0 is decoded
        wg_n = gl.load(wp + w_off)
        sg_n = gl.load(sf_ptr + s_off)
        wu_n = gl.load(wp + w_off + I * (K // 8))
        su_n = gl.load(sf_ptr + s_off + I * (K // 16))
    for k0 in range(0, K, BK):
        if PF:
            wg = wg_n
            sg = sg_n
            wu = wu_n
            su = su_n
            kn = k0 + BK
            wm = (rw >= 0) & (kn < K)
            sm = (rs >= 0) & (kn < K)
            wg_n = gl.load(wp + w_off + (kn // BK) * (BN * 32), mask=wm, other=0)
            sg_n = gl.load(sf_ptr + s_off + (kn // BK) * (BN * 16), mask=sm)
            wu_n = gl.load(wp + w_off + I * (K // 8) + (kn // BK) * (BN * 32), mask=wm, other=0)
            su_n = gl.load(sf_ptr + s_off + I * (K // 16) + (kn // BK) * (BN * 16), mask=sm)
        else:
            wg = gl.load(wp + w_off + (k0 // BK) * (BN * 32))
            sg = gl.load(sf_ptr + s_off + (k0 // BK) * (BN * 16))
            wu = gl.load(wp + w_off + I * (K // 8) + (k0 // BK) * (BN * 32))
            su = gl.load(sf_ptr + s_off + I * (K // 16) + (k0 // BK) * (BN * 16))
        if SMB:
            _xb_store(x_ptr, xoff, xmsk, k0, xb_s, BM, BK)
            if CHK:
                g0, g1, g2, g3 = _wsplit4(wg, BN)
                h0, h1, h2, h3 = _ssplit4(sg, BN)
                acc_g = _mma_chunk(g0, h0, xb_s, 0, acc_g, BN, a_l, HOP)
                acc_g = _mma_chunk(g1, h1, xb_s, 1, acc_g, BN, a_l, HOP)
                acc_g = _mma_chunk(g2, h2, xb_s, 2, acc_g, BN, a_l, HOP)
                acc_g = _mma_chunk(g3, h3, xb_s, 3, acc_g, BN, a_l, HOP)
                u0, u1, u2, u3 = _wsplit4(wu, BN)
                v0, v1, v2, v3 = _ssplit4(su, BN)
                acc_u = _mma_chunk(u0, v0, xb_s, 0, acc_u, BN, a_l, HOP)
                acc_u = _mma_chunk(u1, v1, xb_s, 1, acc_u, BN, a_l, HOP)
                acc_u = _mma_chunk(u2, v2, xb_s, 2, acc_u, BN, a_l, HOP)
                acc_u = _mma_chunk(u3, v3, xb_s, 3, acc_u, BN, a_l, HOP)
            elif HOP:
                acc_g = warpgroup_mma(_decode_tile(wg, sg, BN, BK, L3, a_l), xb_s.permute((1, 0)), acc_g)
                acc_u = warpgroup_mma(_decode_tile(wu, su, BN, BK, L3, a_l), xb_s.permute((1, 0)), acc_u)
            else:
                xb = xb_s.permute((1, 0)).load(B_L)
                acc_g = mma_v2(_decode_tile(wg, sg, BN, BK, L3, A_L), xb, acc_g)
                acc_u = mma_v2(_decode_tile(wu, su, BN, BK, L3, A_L), xb, acc_u)
        else:
            if XS:
                xb = _x_shared(x_ptr, xoff, xmsk, k0, x_s, BM, BK)
            else:
                xb = _x_tile(gl.load(x_ptr + x_off + k0, mask=x_mask, other=0.0), BM, BK, B_L)
            acc_g = mma_v2(_decode_tile(wg, sg, BN, BK, L3, A_L), xb, acc_g)
            acc_u = mma_v2(_decode_tile(wu, su, BN, BK, L3, A_L), xb, acc_u)
    g = gl.load(gs_ptr + e) * ACC_BIAS
    hg = (acc_g * g).to(gl.bfloat16).to(gl.float32)
    hu = (acc_u * g).to(gl.bfloat16).to(gl.float32)
    inter = (hg / (1.0 + gl.exp(-hg))).to(gl.bfloat16).to(gl.float32) * hu
    n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
    m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
    ro = r0 + m_o
    pair_o = gl.load(sorted_ptr + ro, mask=ro < r1, other=0)
    optr = out_ptr + gl.expand_dims(pair_o, 0) * I + gl.expand_dims(n0 + n_o, 1)
    gl.store(optr, inter.to(gl.bfloat16), mask=gl.expand_dims(ro < r1, 0) & gl.expand_dims(n_o >= 0, 1))


@gluon.jit
def _w13_mix(x_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, work_ptr, nwork_ptr, out_ptr,
             K: gl.constexpr, I: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, BM: gl.constexpr,
             XS: gl.constexpr, SMB: gl.constexpr = False, HOP: gl.constexpr = False,
             CHK: gl.constexpr = False, PF: gl.constexpr = False):
    pid_n = gl.program_id(0)
    pid_w = gl.program_id(1)
    active = pid_w < gl.load(nwork_ptr)
    e = gl.load(work_ptr + pid_w * 3 + 0)
    r0 = gl.load(work_ptr + pid_w * 3 + 1)
    r1 = gl.load(work_ptr + pid_w * 3 + 2)
    if active:
        if r1 - r0 <= 8:
            _w13_item(x_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
                      K=K, I=I, BN=BN, BK=BK, BM=8, XS=XS, SMB=SMB, HOP=HOP, CHK=CHK, PF=PF)
        elif BM == 32:
            if r1 - r0 <= 16:
                _w13_item(x_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
                          K=K, I=I, BN=BN, BK=BK, BM=16, XS=XS, SMB=SMB, HOP=HOP, CHK=CHK, PF=PF)
            else:
                _w13_item(x_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
                          K=K, I=I, BN=BN, BK=BK, BM=32, XS=XS, SMB=SMB, HOP=HOP, CHK=CHK, PF=PF)
        else:
            _w13_item(x_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
                      K=K, I=I, BN=BN, BK=BK, BM=BM, XS=XS, SMB=SMB, HOP=HOP, CHK=CHK, PF=PF)


@gluon.jit
def _w2_item(a_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
             K: gl.constexpr, N: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, BM: gl.constexpr,
             XS: gl.constexpr, SMB: gl.constexpr, HOP: gl.constexpr, CHK: gl.constexpr, PF: gl.constexpr):
    mma: gl.constexpr = (MMA3_8 if BM == 8 else MMA3_16) if HOP else MMA_L
    a_l: gl.constexpr = (A3_8 if BM == 8 else A3_16) if HOP else A_L
    n0 = pid_n * BN
    rw, qw, jw = _idx3(BN, 4, 8, L3)
    KB: gl.constexpr = K // BK  # tile-major weights
    w_off = (e * (N // BN) + pid_n) * KB * (BN * 32) + rw * 32 + qw * 8 + jw
    rs, qs, gs_ = _idx3(BN, 4, 4, LS)
    s_off = (e * (N // BN) + pid_n) * KB * (BN * 16) + rs * 16 + qs * 4 + gs_
    mx, qx, cx = _idx3(BM, 4, 64, LX8 if BM == 8 else (LX32 if BM == 32 else LX))
    rv = r0 + mx
    pair = gl.load(sorted_ptr + rv, mask=rv < r1, other=0)
    x_off = pair * K + qx * 64 + cx
    x_mask = (rv < r1) & (cx >= 0)
    xoff, xmsk = _xg_offsets(sorted_ptr, r0, r1, K, False, BM)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [4 * BM, 64], X_SMEM)
    xb_s = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], XB_SMEM)
    wp = w_ptr.to(gl.pointer_type(gl.int32))
    acc = gl.zeros([BN, BM], gl.float32, layout=mma)
    if PF:
        wq_n = gl.load(wp + w_off)
        sq_n = gl.load(sf_ptr + s_off)
    for k0 in range(0, K, BK):
        if PF:
            wq = wq_n
            sq = sq_n
            kn = k0 + BK
            wq_n = gl.load(wp + w_off + (kn // BK) * (BN * 32), mask=(rw >= 0) & (kn < K), other=0)
            sq_n = gl.load(sf_ptr + s_off + (kn // BK) * (BN * 16), mask=(rs >= 0) & (kn < K))
        else:
            wq = gl.load(wp + w_off + (k0 // BK) * (BN * 32))
            sq = gl.load(sf_ptr + s_off + (k0 // BK) * (BN * 16))
        if SMB:
            _xb_store(a_ptr, xoff, xmsk, k0, xb_s, BM, BK)
            if CHK:
                q0, q1, q2, q3 = _wsplit4(wq, BN)
                p0, p1, p2, p3 = _ssplit4(sq, BN)
                acc = _mma_chunk(q0, p0, xb_s, 0, acc, BN, a_l, HOP)
                acc = _mma_chunk(q1, p1, xb_s, 1, acc, BN, a_l, HOP)
                acc = _mma_chunk(q2, p2, xb_s, 2, acc, BN, a_l, HOP)
                acc = _mma_chunk(q3, p3, xb_s, 3, acc, BN, a_l, HOP)
            elif HOP:
                acc = warpgroup_mma(_decode_tile(wq, sq, BN, BK, L3, a_l), xb_s.permute((1, 0)), acc)
            else:
                acc = mma_v2(_decode_tile(wq, sq, BN, BK, L3, A_L), xb_s.permute((1, 0)).load(B_L), acc)
        else:
            if XS:
                xb = _x_shared(a_ptr, xoff, xmsk, k0, x_s, BM, BK)
            else:
                xb = _x_tile(gl.load(a_ptr + x_off + k0, mask=x_mask, other=0.0), BM, BK, B_L)
            acc = mma_v2(_decode_tile(wq, sq, BN, BK, L3, A_L), xb, acc)
    y = acc * (gl.load(gs_ptr + e) * ACC_BIAS)
    n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
    m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
    ro = r0 + m_o
    pair_o = gl.load(sorted_ptr + ro, mask=ro < r1, other=0)
    optr = out_ptr + gl.expand_dims(pair_o, 0) * N + gl.expand_dims(n0 + n_o, 1)
    gl.store(optr, y.to(gl.bfloat16), mask=gl.expand_dims(ro < r1, 0) & gl.expand_dims(n_o >= 0, 1))


@gluon.jit
def _w2_mix(a_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, work_ptr, nwork_ptr, out_ptr,
            K: gl.constexpr, N: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, BM: gl.constexpr, XS: gl.constexpr,
            SMB: gl.constexpr = False, HOP: gl.constexpr = False,
            CHK: gl.constexpr = False, PF: gl.constexpr = False):
    pid_n = gl.program_id(0)
    pid_w = gl.program_id(1)
    active = pid_w < gl.load(nwork_ptr)
    e = gl.load(work_ptr + pid_w * 3 + 0)
    r0 = gl.load(work_ptr + pid_w * 3 + 1)
    r1 = gl.load(work_ptr + pid_w * 3 + 2)
    if active:
        if r1 - r0 <= 8:
            _w2_item(a_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
                     K=K, N=N, BN=BN, BK=BK, BM=8, XS=XS, SMB=SMB, HOP=HOP, CHK=CHK, PF=PF)
        else:
            _w2_item(a_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, out_ptr, e, r0, r1, pid_n,
                     K=K, N=N, BN=BN, BK=BK, BM=BM, XS=XS, SMB=SMB, HOP=HOP, CHK=CHK, PF=PF)



# ---- large batches: dense-tile path (plain Triton) ----
# A prefill chunk routes hundreds of rows to each expert. The kernels above decode an
# expert's weights once per 16 or 32 routed rows; this one decodes a 64-wide K step of WN
# weight rows once per work item of up to BM rows and multiplies with tl.dot (wgmma on
# SM90), so each decode feeds a full token tile and each activation load WN weight rows.
# Tilings are (WN, BM, warps, PACKED), 128 FP32 accumulators per thread each; PACKED scales
# the codes with SM90's two-at-a-time BF16 multiply. Which is fastest depends on the
# device, so the caller times them on a chunk.
DENSE_TILINGS = ((64, 256, 4, False), (128, 256, 8, False), (64, 256, 4, True), (128, 256, 8, True))
# Rows from which an expert's work items are mostly full: about 256 rows on each of the
# rank's experts when the routes spread evenly (rows * TOP_K / 256 experts).
DENSE_MIN_ROWS = 8192
# _dense_tile epilogues: BF16 product; BF16 gate pre-activation; silu(gate) * up, in place.
DENSE_DOWN = 0
DENSE_GATE = 1
DENSE_UP = 2


@triton.jit
def _dense_code(t):
    """FP32 value * 2^-126 of the E2M1 code whose bits sit in BF16 positions of the low half of t:
    mantissa 6, exponent 7-8, sign 15. The masked half is that value's BF16 pattern, exponent
    0 being BF16's subnormal encoding of 0 and 0.5."""
    return (t & 0x81C0).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def _dense_weights(wp, sp, w_row, s_row, q, WN: tl.constexpr):
    """K step q (64 wide) of WN weight rows as BF16 [WN, 64] in natural K order: E2M1 code value
    times E4M3 block scale times 2^-7, as the Gluon decode produces it. w_row and s_row are each
    row's word and scale offsets of the 256-wide K block. The product has at most 6 significant
    bits, so BF16 holds it exactly; 2^7 and the global scale go on the FP32 accumulator."""
    w = tl.load(wp + w_row[:, None] + q * 8 + tl.arange(0, 8)[None, :])
    # _permute_bits stores natural code c = 2 j + h of a word so that rotation j leaves it in
    # the BF16 positions of half h; codes 6 and 7 take their high exponent bit from a
    # second rotation.
    r1 = (w << 4) | (w >> 28)
    r2 = (w << 10) | (w >> 22)
    r3 = (w << 6) | (w >> 26)
    r3x = (w << 14) | (w >> 18)
    t3 = (r3 & 0x80C0) | (r3x & 0x0100)
    t3h = ((r3 >> 16) & 0x80C0) | ((r3x >> 16) & 0x0100)
    # tl.join appends a minor dimension: joined in bit-reversed order the three new
    # dimensions (a, b, d) index code 4 a + 2 b + d, so the reshape is natural K order.
    even = tl.join(tl.join(_dense_code(w), _dense_code(r2)), tl.join(_dense_code(r1), _dense_code(t3)))
    odd = tl.join(tl.join(_dense_code(w >> 16), _dense_code(r2 >> 16)), tl.join(_dense_code(r1 >> 16), _dense_code(t3h)))
    values = tl.reshape(tl.join(even, odd), (WN, 64))
    sb = tl.load(sp + s_row[:, None] + q * 4 + tl.arange(0, 4)[None, :]).to(tl.int32)
    exponent = (sb >> 3) & 15
    mantissa = sb & 7
    # E4M3: (1 + m / 8) * 2^(e - 7), or m / 8 * 2^-6 when e is 0; both times 2^10 are integers.
    # 2^-10 * 2^119 pairs with the codes' 2^-126 to leave the 2^-7 above.
    scaled = tl.where(exponent > 0, (8 + mantissa) << exponent, 2 * mantissa)
    magnitude = scaled.to(tl.float32) * 6.490371073168535e32
    scale = tl.where(((sb >> 7) & 1) == 1, -magnitude, magnitude)
    s2 = tl.join(scale, scale)
    s4 = tl.join(s2, s2)
    s8 = tl.join(s4, s4)
    scales = tl.reshape(tl.join(s8, s8), (WN, 64))  # each of the 4 block scales, 16 times
    return (values * scales).to(tl.bfloat16)


@triton.jit
def _dense_weights_packed(wp, sp, w_row, s_row, q, WN: tl.constexpr):
    """_dense_weights with the packed BF16 multiply the Gluon decode uses (_DECODE_ASM):
    a rotation of a stored word holds two codes as BF16 patterns, and one mul.rn.bf16x2
    scales both. The E4M3 block scale times 2^119 is exact in BF16."""
    w = tl.load(wp + w_row[:, None] + q * 8 + tl.arange(0, 8)[None, :])
    r1 = (w << 4) | (w >> 28)
    r2 = (w << 10) | (w >> 22)
    r3 = (w << 6) | (w >> 26)
    r3x = (w << 14) | (w >> 18)
    p3 = (r3 & 0x80C080C0) | (r3x & 0x01000100)
    # [WN, 8 words, 4 rotations]: rotation j holds codes 2 j (low half) and 2 j + 1.
    pairs = tl.reshape(tl.join(tl.join(w & 0x81C081C0, r2 & 0x81C081C0), tl.join(r1 & 0x81C081C0, p3)), (WN, 32))
    sb = tl.load(sp + s_row[:, None] + q * 4 + tl.arange(0, 4)[None, :])
    s = (sb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * 6.646139978924579e35).to(tl.bfloat16)
    s2 = tl.join(s, s)
    s4 = tl.join(s2, s2)
    scales = tl.reshape(tl.join(s4, s4), (WN, 32))  # each of the 4 block scales, for its 8 pairs
    # One invocation takes the two copies of a pair and its two scales, and returns the
    # pair's two products.
    products = tl.inline_asm_elementwise("mul.rn.bf16x2 $0, $1, $3;", "=r,r,r,r",
                                         [tl.join(pairs, pairs), tl.join(scales, scales)],
                                         dtype=tl.bfloat16, is_pure=True, pack=2)
    return tl.reshape(products, (WN, 64))


@triton.jit
def _dense_tile(a_ptr, w_ptr, sf_ptr, gs_ptr, sorted_ptr, work_ptr, nwork_ptr, out_ptr,
                K: tl.constexpr, TILES: tl.constexpr, TILE0: tl.constexpr, OUT_W: tl.constexpr,
                BY_TOKEN: tl.constexpr, MODE: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                WN: tl.constexpr, PACKED: tl.constexpr):
    """One work item of up to BM sorted rows times WN weight rows of a projection.

    Program (n, w) multiplies rows [r0, r1) of work item w by weight rows [WN n, WN n + WN)
    of the item's expert, which are the WN / BN stored tiles from TILE0 + n WN / BN (TILES
    tiles per expert), and writes columns WN n.. of out[pair]. Activation rows are token rows
    (pair // 8) or pair rows.
    """
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)
    if pid_w < tl.load(nwork_ptr):
        e = tl.load(work_ptr + pid_w * 3)
        r0 = tl.load(work_ptr + pid_w * 3 + 1)
        r1 = tl.load(work_ptr + pid_w * 3 + 2)
        rv = r0 + tl.arange(0, BM)
        valid = rv < r1
        pair = tl.load(sorted_ptr + rv, mask=valid, other=0).to(tl.int64)
        row = pair // 8 if BY_TOKEN else pair
        kk = tl.arange(0, 64)
        a_row = a_ptr + row[:, None] * K + kk[None, :]
        a_mask = valid[:, None] & (kk[None, :] >= 0)
        wp = w_ptr.to(tl.pointer_type(tl.uint32))
        sp = sf_ptr.to(tl.pointer_type(tl.uint8))
        KB: tl.constexpr = K // BK
        n = tl.arange(0, WN)
        tile = (e * TILES + TILE0 + pid_n * (WN // BN) + n // BN) * KB
        tile_row = n % BN
        acc = tl.zeros((WN, BM), dtype=tl.float32)
        for step in range(0, K // 64):
            block = tile + step // 4
            a = tl.load(a_row + step * 64, mask=a_mask, other=0.0)
            w_row = block * (BN * 32) + tile_row * 32
            s_row = block * (BN * 16) + tile_row * 16
            if PACKED:
                w = _dense_weights_packed(wp, sp, w_row, s_row, step % 4, WN)
            else:
                w = _dense_weights(wp, sp, w_row, s_row, step % 4, WN)
            acc = tl.dot(w, tl.trans(a), acc)
        h = (acc * (tl.load(gs_ptr + e) * 128.0)).to(tl.bfloat16)
        o_ptr = out_ptr + pair[None, :] * OUT_W + pid_n * WN + n[:, None]
        o_mask = valid[None, :] & (n[:, None] >= 0)
        if MODE == 2:  # out holds the gate pre-activation of the same columns
            hg = tl.load(o_ptr, mask=o_mask, other=0.0).to(tl.float32)
            h = ((hg / (1.0 + tl.exp(-hg))).to(tl.bfloat16).to(tl.float32) * h.to(tl.float32)).to(tl.bfloat16)
        tl.store(o_ptr, h, mask=o_mask)


def _src_bit(j, t):
    """Source bit in the stored word of target bit t of decoded output j (see _DECODE_ASM)."""
    if j == 0:
        return t
    if j == 1:
        return (t - 4) % 32
    if j == 2:
        return (t - 10) % 32
    return (t - 6) % 32 if (0x80C080C0 >> t) & 1 else (t - 14) % 32


def _permute_bits(packed):
    """uint8 [..., K/2] (two E2M1 codes per byte, low nibble first) -> the same codes with each 32-bit word's bits
    permuted (lossless): natural code c of the word goes to decoded output c // 2, half c % 2."""
    words = packed.contiguous().view(torch.int32)
    out = torch.zeros_like(words)
    for c in range(8):
        j, h = c // 2, c % 2
        for bit, tgt in enumerate((6, 7, 8, 15)):
            out |= ((words >> (4 * c + bit)) & 1) << _src_bit(j, tgt + 16 * h)
    return out.view(torch.uint8).view(packed.shape)


def _tile_major(codes, sf):
    """Codes uint8 [L, rows, K/2] and fp8 scales [L, rows, K/16] -> the same bytes ordered tile-major, so that
    each (expert, BN-row tile, BK block) is one contiguous BN x 128 B run of codes and one BN x 16 B run of scales
    (a lossless permutation of bytes; contiguous blocks stream from DRAM better than BN rows 2 KB apart)."""
    n_l, rows, half_k = codes.shape
    kb = 2 * half_k // BK
    c = codes.view(n_l, rows // BN, BN, kb, BK // 2).permute(0, 1, 3, 2, 4).contiguous()
    s = sf.contiguous().view(n_l, rows // BN, BN, kb, BK // 16).permute(0, 1, 3, 2, 4).contiguous()
    return c, s


# Largest row count routed in-kernel: _route / _route2 sort every (token, slot) pair
# inside one CTA. Larger batches (prefill) are routed with torch ops instead.
KERNEL_ROUTE_MAX_ROWS = 256


def grouped_shapes_supported(top_k: int, d_hidden: int, d_expert: int) -> bool:
    """Shapes the kernels' fixed tilings cover: TOP_K routes per token, BN-row output
    tiles and BK-wide K blocks for both GEMMs, and the one-token path's splits
    (1024-wide reduce blocks, D1_W13_SPLIT / D1_W2_KS equal K groups)."""
    return (
        top_k == TOP_K
        and d_hidden % BK == 0
        and d_expert % BK == 0
        and d_expert % 1024 == 0
        and (d_hidden // BK) % D1_W13_SPLIT == 0
        and (d_expert // BK) % D1_W2_KS == 0
    )


def build_grouped_state(w13_codes, w13_sf, w13_gs, w2_codes, w2_sf, w2_gs) -> dict:
    """Repack one rank's NVFP4 experts for the grouped kernels.

    Inputs are what the Marlin preparation reads: packed E2M1 codes uint8
    [L, 2I, H/2] (gate rows, then up rows) and [L, H, I/2], an FP8 E4M3 scale per
    16 values, and one global scale per expert. Codes are bit-permuted within
    32-bit words and bytes ordered tile-major; both are lossless permutations,
    so the state is the size of the weights it replaces.
    """
    n_local, two_i, half_h = w13_codes.shape
    d_expert, d_hidden = two_i // 2, 2 * half_h
    expected = (
        ("w13 codes", w13_codes, torch.uint8, (n_local, 2 * d_expert, d_hidden // 2)),
        ("w13 scales", w13_sf, torch.float8_e4m3fn, (n_local, 2 * d_expert, d_hidden // 16)),
        ("w2 codes", w2_codes, torch.uint8, (n_local, d_hidden, d_expert // 2)),
        ("w2 scales", w2_sf, torch.float8_e4m3fn, (n_local, d_hidden, d_expert // 16)),
    )
    for name, tensor, dtype, shape in expected:
        if tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(
                f"grouped NVFP4 experts: {name} is {tensor.dtype} {tuple(tensor.shape)}, expected {dtype} {shape}"
            )
    if w13_gs.numel() != n_local or w2_gs.numel() != n_local:
        raise ValueError("grouped NVFP4 experts need one global scale per expert")
    device = w13_codes.device
    w13, w13_sf = _tile_major(torch.stack([_permute_bits(w13_codes[e]) for e in range(n_local)]), w13_sf)
    w2, w2_sf = _tile_major(torch.stack([_permute_bits(w2_codes[e]) for e in range(n_local)]), w2_sf)
    return {
        "w13": w13, "w13_sf": w13_sf, "w13_gs": w13_gs.reshape(n_local).float().contiguous(),
        "w2": w2, "w2_sf": w2_sf, "w2_gs": w2_gs.reshape(n_local).float().contiguous(),
        "norm_w": None,
        "d_expert": d_expert,
        "num_local": n_local,
        "hopper": torch.cuda.get_device_capability(device)[0] == 9,
        "large_batch_dense": None,
        "iota8": torch.arange(TOP_K, dtype=torch.int32, device=device),
    }


def set_norm_weight(state, norm_w_bf16) -> None:
    """Bind the post-expert norm's effective BF16 weight (the caller applies any offset)."""
    state["norm_w"] = norm_w_bf16.contiguous()


def _work_list(counts, starts, block_rows, capacity):
    """(expert, first row, end row) items of at most block_rows sorted rows, expert by expert, and their count."""
    chunks = (counts + block_rows - 1) // block_rows
    ends = torch.cumsum(chunks, 0)
    first = ends - chunks
    w = torch.arange(capacity, device=counts.device)
    owner = torch.searchsorted(ends, w, right=True).clamp_(max=counts.numel() - 1)
    r0 = starts[owner] + (w - first[owner]) * block_rows
    r1 = torch.minimum(r0 + block_rows, starts[owner] + counts[owner])
    return torch.stack((owner, r0, r1), dim=1).to(torch.int32), ends[-1:].to(torch.int32)


def _host_route(ids, local_start, num_local, block_rows, block_rows13):
    """_route2's outputs computed with torch ops, for row counts past KERNEL_ROUTE_MAX_ROWS.

    Same contract: local ids (-1 when another rank owns the expert), the pairs grouped by
    local expert in pair order with non-local pairs last, and the two work lists. Entries of
    a work list past its count are not read.
    """
    flat = ids.reshape(-1).to(torch.int64)
    num_pairs = flat.numel()
    lid = flat - local_start
    live = (lid >= 0) & (lid < num_local)
    bucket = torch.where(live, lid, num_local)
    pair = torch.arange(num_pairs, device=ids.device)
    sorted_pairs = (torch.sort(bucket * num_pairs + pair).values % num_pairs).to(torch.int32)
    counts = torch.zeros(num_local + 1, dtype=torch.int64, device=ids.device)
    counts.scatter_add_(0, bucket, torch.ones_like(bucket))
    counts = counts[:num_local]
    starts = torch.cumsum(counts, 0) - counts
    capacity = triton.cdiv(num_pairs, block_rows) + num_local
    capacity13 = triton.cdiv(num_pairs, block_rows13) + num_local
    work, nwork = _work_list(counts, starts, block_rows, capacity)
    work13, nwork13 = _work_list(counts, starts, block_rows13, capacity13)
    local = torch.where(live, lid, -1).to(torch.int32).view(ids.shape)
    return local, sorted_pairs, work, nwork, capacity, work13, nwork13, capacity13


def _decode1_direct(x, ids, tw, state, H, I, L, local_start, eps, weight_first):
    """M = 1: W13 split over K with its reduce, W2 split over K, and the post-expert norm; each top-k slot is one
    item, so no routing pass runs."""
    dev = x.device
    inter = torch.empty((TOP_K, I), dtype=torch.bfloat16, device=dev)
    # Entry 0: global id of local expert 0; entries 1..8: per-slot local ids, written by the W13 launch.
    local_start_t = torch.full((1 + TOP_K,), local_start, dtype=torch.int32, device=dev)
    S = D1_W13_SPLIT
    part = torch.empty((S, TOP_K, 2 * I), dtype=torch.float32, device=dev)
    _w13_silu[(I // BN, TOP_K, S)](x, state["w13"], state["w13_sf"], state["w13_gs"], state["iota8"], ids,
                                   local_start_t, part, K=H, I=I, BN=BN, BK=BK, BM=8, XS=True, SMB=False,
                                   HOP=False, CHK=False, PF=True, DIRECT=True, NLOC=L, SPLIT=S,
                                   num_warps=NUM_WARPS)
    _d1_reduce[(TOP_K, I // 1024)](part, state["w13_gs"], local_start_t[1:], inter, I=I, S=S,
                                   BLOCK=1024, NLOC=L, num_warps=4)
    ks = D1_W2_KS  # fp32 partials, summed inside the weighted sum
    yp = torch.empty((ks, TOP_K, H), dtype=torch.float32, device=dev)
    _w2_ks[(H // BN, TOP_K, ks)](inter, state["w2"], state["w2_sf"], state["w2_gs"], state["iota8"], ids,
                                 local_start_t, yp, K=I, N=H, BK=BK, BM=8, KS=ks, PF=True, NLOC=L,
                                 num_warps=NUM_WARPS)
    out = torch.empty((1, H), dtype=torch.bfloat16, device=dev)
    _wsum_ks[(1,)](yp, state["norm_w"], tw, out, local_start_t[1:], eps, H=H, KS=ks, TOPK=TOP_K,
                   FP32=True, WEIGHT_FIRST=weight_first, BLOCK_H=triton.next_power_of_2(H), num_warps=8)
    return out


def _w13_regcap(M):
    n = (W13_MAXNREG_MIX if M >= MIX_MIN_M else W13_MAXNREG_BIG) if M >= SMB_MIN_M else W13_MAXNREG.get(M)
    return {"maxnreg": n} if n else {}


def dense_tilings(d_hidden: int, d_expert: int) -> tuple:
    """The DENSE_TILINGS whose weight tiles divide both projections' widths."""
    return tuple(t for t in DENSE_TILINGS if d_hidden % t[0] == 0 and d_expert % t[0] == 0)


def dense_tiling_name(tiling) -> str:
    """Weight rows x item rows / warps, then p for the packed multiply."""
    wn, bm, warps, packed = tiling
    return f"{wn}x{bm}/{warps}" + ("p" if packed else "")


def set_large_batch_dense(state, tiling) -> None:
    """Run batches of DENSE_MIN_ROWS rows or more (prefill chunks) on the dense-tile path
    with this tiling, or on the verify path when tiling is None: work items of 16 or 32
    rows, one weight decode each."""
    state["large_batch_dense"] = tiling


def _dense_expert_gemms(x, ids, state, H, I, L, local_start):
    """Both expert GEMMs on dense-tile work items: (local ids [M, TOP_K], BF16 outputs per pair [P, H])."""
    wn, bm, warps, packed = state["large_batch_dense"]
    local, sorted_pairs, work, nwork, w_max, _, _, _ = _host_route(ids, local_start, L, bm, bm)
    num_pairs = ids.numel()
    routed = (sorted_pairs, work, nwork)
    tiling = dict(BN=BN, BK=BK, BM=bm, WN=wn, PACKED=packed, num_warps=warps)
    inter = torch.empty((num_pairs, I), dtype=torch.bfloat16, device=x.device)
    w13 = (x, state["w13"], state["w13_sf"], state["w13_gs"], *routed, inter)
    # The up pass finds the gate pre-activation of its columns in inter and replaces it.
    _dense_tile[(I // wn, w_max)](*w13, K=H, TILES=2 * I // BN, TILE0=0, OUT_W=I, BY_TOKEN=True, MODE=DENSE_GATE, **tiling)
    _dense_tile[(I // wn, w_max)](*w13, K=H, TILES=2 * I // BN, TILE0=I // BN, OUT_W=I, BY_TOKEN=True, MODE=DENSE_UP,
                                  **tiling)
    y = torch.empty((num_pairs, H), dtype=torch.bfloat16, device=x.device)
    _dense_tile[(H // wn, w_max)](inter, state["w2"], state["w2_sf"], state["w2_gs"], *routed, y, K=I, TILES=H // BN,
                                  TILE0=0, OUT_W=H, BY_TOKEN=False, MODE=DENSE_DOWN, **tiling)
    return local, y


def dense_stage_runs(x, topk_ids, local_start, state) -> tuple:
    """Two callables on these inputs under the selected tiling, for timing the stages of
    the dense-tile path: its routing alone, and its routing with the expert GEMMs."""
    x = x.contiguous()
    ids = topk_ids.to(dtype=torch.int32).contiguous()
    H, I, L = x.shape[1], state["d_expert"], state["num_local"]
    bm = state["large_batch_dense"][1]
    return (
        lambda: _host_route(ids, local_start, L, bm, bm),
        lambda: _dense_expert_gemms(x, ids, state, H, I, L, local_start),
    )


def _weighted_sum(y, local, tw, state, M, H, eps, weight_first):
    """Post-expert norm and weighted sum over each token's local routes: BF16 [M, H]."""
    out = torch.empty((M, H), dtype=torch.bfloat16, device=y.device)
    block_h = triton.next_power_of_2(H)
    _post_expert_norm_weighted_sum_kernel[(M,)](
        y, state["norm_w"], tw, out, local, TOPK=TOP_K, H=H, eps=eps,
        APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=weight_first, HAS_IDS=True,
        ROUND_PRODUCT=False, BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4, num_stages=2)
    return out


def grouped_expert_forward(x, topk_ids, topk_weights, local_start, state, eps, weight_first=True) -> torch.Tensor:
    """Routed NVFP4 experts with the post-expert norm and weighted sum: BF16 [M, H].

    x is BF16 [M, H]; topk_ids holds global expert ids [M, TOP_K]; routes owned by other
    ranks contribute nothing. local_start is the global id of this rank's first expert.
    """
    x = x.contiguous()
    M, H = x.shape
    I = state["d_expert"]
    L = state["num_local"]
    ls = local_start
    dev = x.device
    if M == 0:
        return torch.empty((0, H), dtype=torch.bfloat16, device=dev)
    P = M * TOP_K
    ids = topk_ids.to(dtype=torch.int32).contiguous()
    tw = topk_weights.contiguous()
    if M == 1:
        return _decode1_direct(x, ids, tw, state, H, I, L, ls, eps, weight_first)
    if M >= DENSE_MIN_ROWS and state["large_batch_dense"] is not None:
        local, y = _dense_expert_gemms(x, ids, state, H, I, L, ls)
        return _weighted_sum(y, local, tw, state, M, H, eps, weight_first)
    bm = 8 if M <= 32 else BM
    mix = M >= MIX_MIN_M  # W13 on its own work list of up to BM_W13 rows; W2 keeps the bm-row list
    work13 = nwork13 = w_max13 = None
    if M > KERNEL_ROUTE_MAX_ROWS:
        local, sorted_pairs, work, nwork, w_max, work13, nwork13, w_max13 = _host_route(ids, ls, L, bm, BM_W13)
    else:
        p_block = triton.next_power_of_2(P)
        w_max = triton.next_power_of_2(triton.cdiv(P, bm) + L)
        local = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
        sorted_pairs = torch.empty((P,), dtype=torch.int32, device=dev)
        work = torch.empty((w_max, 3), dtype=torch.int32, device=dev)
        nwork = torch.empty((1,), dtype=torch.int32, device=dev)
        route_warps = 16 if p_block >= 1024 else 4
        if mix:  # one routing pass, two work lists
            w_max13 = triton.next_power_of_2(triton.cdiv(P, BM_W13) + L)
            work13 = torch.empty((w_max13, 3), dtype=torch.int32, device=dev)
            nwork13 = torch.empty((1,), dtype=torch.int32, device=dev)
            _route2[(1,)](ids, local, sorted_pairs, work, nwork, work13, nwork13, P, ls, LOCAL=L, BM=bm,
                          BM2=BM_W13, P_BLOCK=p_block, W_MAX=w_max, W_MAX2=w_max13, num_warps=route_warps)
        else:
            _route[(1,)](ids, local, sorted_pairs, work, nwork, P, ls, LOCAL=L, BM=bm, P_BLOCK=p_block,
                         W_MAX=w_max, num_warps=route_warps)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    if mix:  # per-item tile, register path
        smb = VERIFY_SMB and M >= SMB_MIN_M
        _w13_mix[(I // BN, w_max13)](x, state["w13"], state["w13_sf"], state["w13_gs"], sorted_pairs, work13, nwork13,
                                     inter, K=H, I=I, BN=BN, BK=BK, BM=BM_W13, XS=M >= XS_MIN_M, SMB=smb,
                                     HOP=state["hopper"] and smb, CHK=True, PF=M <= PF_MAX_M,
                                     num_warps=NUM_WARPS, **_w13_regcap(M))
    else:
        _w13_silu[(I // BN, w_max)](x, state["w13"], state["w13_sf"], state["w13_gs"], sorted_pairs, work, nwork,
                                    inter, K=H, I=I, BN=BN, BK=BK, BM=bm, XS=M >= XS_MIN_M, SMB=M >= SMB_MIN_M,
                                    HOP=state["hopper"] and M >= SMB_MIN_M, CHK=True, PF=M <= PF_MAX_M,
                                    IL=False, num_warps=NUM_WARPS, **_w13_regcap(M))
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    if mix and not W2_VERIFY_C175:
        smb2 = VERIFY_SMB and M >= SMB_MIN_M
        _w2_mix[(H // BN, w_max)](inter, state["w2"], state["w2_sf"], state["w2_gs"], sorted_pairs, work, nwork, y,
                                  K=I, N=H, BN=BN, BK=BK, BM=bm, XS=M >= XS_MIN_M, SMB=smb2,
                                  HOP=state["hopper"] and smb2, CHK=True, PF=M <= PF_MAX_M, num_warps=NUM_WARPS)
    else:
        _w2[(H // BN, w_max)](inter, state["w2"], state["w2_sf"], state["w2_gs"], sorted_pairs, work, nwork, y,
                              K=I, N=H, BN=BN, BK=BK, BM=bm, XS=M >= XS_MIN_M, SMB=M >= SMB_MIN_M,
                              HOP=state["hopper"] and M >= SMB_MIN_M, CHK=True, PF=M <= PF_MAX_M,
                              IL=False, num_warps=NUM_WARPS)
    return _weighted_sum(y, local, tw, state, M, H, eps, weight_first)


