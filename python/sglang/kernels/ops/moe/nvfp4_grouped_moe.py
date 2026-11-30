"""Grouped NVFP4 W4A16 MoE for small and medium batches (Gluon).

Marlin's MoE GEMM pads every expert's routes to a fixed ``moe_block_size``
and, under expert parallelism, also walks the blocks of routes owned by other
ranks. With a few routes per expert (speculative verify, short extends) most
of its tensor-core work is padding. This path instead swaps the operands:
the expert weights are the MMA's M side (64 or 128 rows per CTA tile) and an
expert's routes are the N side in chunks of ``BLOCK_N`` = 8 .. 64 tokens, so
a chunk costs about what its weights cost to stream.

Kernels of one call (all launched with shape-only arguments, so the call can
be captured in a CUDA graph):

1. ``_route_kernel`` (Triton): sorts the local routes by expert (stable),
   writes the chunk table (expert, first sorted row, rows) and, for each chunk
   row, its token and its route; the other programs copy the activations into
   the K order the GEMMs use.
2. ``_grouped_gemm_kernel`` for w13 (Gluon): a persistent grid walks the
   (row tile, chunk) items. Weight tiles and activations stream through a
   cp.async ring; the 4-bit codes are decoded in registers straight into the
   A operand of ``wgmma`` (Hopper) or ``mma.sync`` (other GPUs, and small
   chunks on Hopper). The epilogue applies the global scale and SiLU-and-mul.
3. ``_grouped_gemm_kernel`` for w2: the same kernel over the intermediate.
   Its epilogue stores each chunk row straight to its route's row of the
   ``[T * top_k, hidden]`` layout of the Marlin path.

With ``scatter_output=False`` GEMM2 writes the rows in sorted order instead
and ``_gather_kernel`` (Triton) copies each route's row to its place. On
Hopper the GEMMs are launched as programmatic dependent launches: each GEMM
grid starts while the kernel before it finishes and waits
(``griddepcontrol.wait``) before its first memory access.

Numerics are those of the Marlin path (``moe_wna16_marlin_gemm`` with
``use_fp32_reduce=True``, then ``silu_and_mul``): the weights are Marlin's
effective operands (nvfp4_grouped_layout.py), activations stay BF16,
accumulation is FP32 and there is no split-K, and each epilogue rounds as
Marlin's does: ``bf16(bf16(acc) * global_scale)``, then for w13
``silu(gate) * up`` in FP32 rounded once to BF16. Results differ from Marlin
only by the FP32 summation order inside each dot product.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import ampere, hopper

from sglang.kernels.ops.moe.nvfp4_grouped_layout import DECODE_LUT, K_STEP

# Marlin's processed global scale is g * 2**119; the decoded weights carry
# 2**-16 (see _decode). Both are undone by one exact power-of-two factor.
_GLOBAL_SCALE_FACTOR = 2.0 ** (16 - 119)
_RING_STAGES = 4
_ROUTE_BLOCK = 128
_ROUTE_SCAN = 1024
_CHUNK_TABLE_BLOCK = 32
_COPY_ROWS_PER_PROGRAM = 16
_GATHER_ROWS = 16
_GATHER_COLS = 256


@dataclass(frozen=True)
class _TileConfig:
    block_n: int  # tokens per chunk (MMA N)
    num_warps: int  # 16 weight rows per warp
    use_wgmma: bool  # wgmma on Hopper; mma.sync otherwise
    ctas_per_sm: int


# Chosen by the mean routes per expert, num_tokens * top_k / num_experts.
# Measured on H200 inside CUDA graphs for MoE layers with N = K = 4096, 32 of
# 256 experts per rank and top-8, uniform and skewed routing, every config at
# the same token counts: up to 6 routes per expert 8-token mma.sync chunks
# were fastest (by 14-49 us per layer at 2.25-6 routes), at 8 to 12 routes
# 16-token wgmma chunks (by 49-92 us over 32-token chunks at 8-9 routes and
# 56 us at 12), at 16 to 32 routes 32-token chunks (by 24 us over 64-token
# chunks at 32), and from 47 routes on 128-row tiles with 64-token chunks.
_TILE_CONFIGS = (
    (6.0, _TileConfig(block_n=8, num_warps=4, use_wgmma=False, ctas_per_sm=4)),
    (12.0, _TileConfig(block_n=16, num_warps=4, use_wgmma=True, ctas_per_sm=3)),
    (32.0, _TileConfig(block_n=32, num_warps=4, use_wgmma=True, ctas_per_sm=2)),
    (float("inf"), _TileConfig(block_n=64, num_warps=8, use_wgmma=True, ctas_per_sm=1)),
)

# Programmatic dependent launches pay off only for small batches. Measured on
# H200 in 16-layer CUDA graphs (same layers as above): 1.2-3.2 us per layer
# faster at 8 and 32 tokens, but 5.6-9.0 us slower at 128-256 tokens.
_PDL_MAX_TOKENS = 32


# --------------------------------------------------------------------------
# Gluon layouts. A CTA of NW warps owns 16 * NW weight rows; warp w holds rows
# 16 w .. 16 w + 15, lane l rows 16 w + (l >> 2) + {0, 8}, as the MMA A operand.
# --------------------------------------------------------------------------


@gluon.constexpr_function
def _warp_row_bases(num_warps, ndim):
    bases = []
    rows = 16
    n = num_warps
    while n > 1:
        b = [0] * ndim
        b[0] = rows
        bases.append(b)
        rows *= 2
        n //= 2
    return bases


@gluon.constexpr_function
def _code_layout(num_warps):
    # [16 NW, 128] code bytes of one (tile, K step): lane l holds bytes
    # 32 * (l & 3) .. + 31, i.e. words 8 c .. 8 c + 7 with c = l & 3.
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [8, 0]],
        lane_bases=[[0, 32], [0, 64], [1, 0], [2, 0], [4, 0]],
        warp_bases=_warp_row_bases(num_warps, 2),
        block_bases=[],
        shape=[16 * num_warps, 128],
    )


@gluon.constexpr_function
def _scale_layout(num_warps):
    # [16 NW, 16, 8]: (row, 16-weight block, code byte of that block); the
    # same thread holds a block's scale and its 8 code bytes.
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 1, 0], [0, 2, 0], [8, 0, 0]],
        lane_bases=[[0, 4, 0], [0, 8, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
        warp_bases=_warp_row_bases(num_warps, 3),
        block_bases=[],
        shape=[16 * num_warps, 16, 8],
    )


@gluon.constexpr_function
def _mma_layout(block_n, use_wgmma, num_warps):
    if use_wgmma:
        return gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, block_n, 16]
        )
    return gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 8]
    )


@gluon.constexpr_function
def _act_copy_layout(num_warps):
    # [256, BLOCK_N] activations of one K step, K contiguous (8 per thread).
    return gl.BlockedLayout(
        size_per_thread=[8, 1],
        threads_per_warp=[32, 1],
        warps_per_cta=[1, num_warps],
        order=[0, 1],
    )


# --------------------------------------------------------------------------
# Decode
# --------------------------------------------------------------------------


@gluon.jit
def _proxy_fence():
    # cp.async writes to shared memory (generic proxy) must be fenced before
    # wgmma reads them (async proxy).
    gl.inline_asm_elementwise(
        "fence.proxy.async.shared::cta; // $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _wait_prior_grid():
    # Programmatic dependent launch: block until the kernel this grid depends
    # on has finished and its writes are visible.
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _launch_dependents():
    # Let the next programmatic dependent launch start (it waits for this
    # grid to finish before it touches memory).
    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _decode_words(codes, scale_pairs, lut):
    """uint8 [R, C] codes (4 bytes = one word), int32 [R, C] scale pairs and
    lookup word -> two BF16 [R, C] tensors: e2m1 * scale * 2**-16.

    Per word: two LOP3 split the code pairs into PRMT selectors, four PRMT
    build e2m1 * 2**-126 (BF16), four HFMA2 multiply by the block scale held
    as BF16 scale * 2**110. Every product is exact in BF16."""
    r0, r1 = gl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 s0, s1, t, z;
        mov.b32 z, 0x80008000;
        lop3.b32 s0, $4, 0x33333333, 0x04040404, 0xea;
        shr.u32 t, $4, 2;
        lop3.b32 s1, t, 0x33333333, 0x04040404, 0xea;
        prmt.b32 $0, $9, 0xC0804000, s0;
        prmt.b32 $1, $9, 0xC0804000, s1;
        shr.u32 s0, s0, 16;
        shr.u32 s1, s1, 16;
        prmt.b32 $2, $9, 0xC0804000, s0;
        prmt.b32 $3, $9, 0xC0804000, s1;
        fma.rn.bf16x2 $0, $0, $5, z;
        fma.rn.bf16x2 $1, $1, $5, z;
        fma.rn.bf16x2 $2, $2, $5, z;
        fma.rn.bf16x2 $3, $3, $5, z;
        }
        """,
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r",
        args=[codes, scale_pairs, lut],
        dtype=(gl.bfloat16, gl.bfloat16),
        is_pure=True,
        pack=4,
    )
    return r0, r1


@gluon.jit
def _decode_step(codes, scale_pairs, lut):
    """[R, 128] code bytes of one K step -> BF16 [R, 256] in dot order k',
    k' = i0 + 2 c + 8 h + 16 i1 + 32 u for weight 8 (4 c + u) + 4 i1 + 2 h + i0."""
    R: gl.constexpr = codes.shape[0]
    r0, r1 = _decode_words(codes, scale_pairs, lut)
    x = gl.join(r0, r1)  # (row, byte = 32 c + 4 u + 2 i1 + i0, h)
    x = gl.reshape(x, [R, 4, 8, 2, 2, 2])  # (row, c, u, i1, i0, h)
    x = gl.permute(x, [0, 2, 3, 5, 1, 4])  # (row, u, i1, h, c, i0)
    return gl.reshape(x, [R, 256])


@gluon.jit
def _scale_pairs(scale_bytes, sixteen):
    """uint8 [R, 16] effective scale bytes (zero or a positive normal E4M3) ->
    int32 [R, 16] holding BF16 (scale * 2**110) in both halves. One PRMT copies
    the byte into both halves, one multiply-add moves it into the BF16
    exponent. A zero byte gives a nonzero factor; those blocks have zero codes."""
    return gl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 t;
        prmt.b32 t, $4, 0, 0x4040;
        mad.lo.u32 $0, t, $5, 0x73007300;
        prmt.b32 t, $4, 0, 0x4141;
        mad.lo.u32 $1, t, $5, 0x73007300;
        prmt.b32 t, $4, 0, 0x4242;
        mad.lo.u32 $2, t, $5, 0x73007300;
        prmt.b32 t, $4, 0, 0x4343;
        mad.lo.u32 $3, t, $5, 0x73007300;
        }
        """,
        constraints="=r,=r,=r,=r,r,r,r,r,r",
        args=[scale_bytes, sixteen],
        dtype=gl.int32,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _dot_order(k):
    # Position k' of original index k inside a 256-wide K step.
    return (
        (k & 1)
        + 2 * (k >> 6)
        + 8 * ((k >> 1) & 1)
        + 16 * ((k >> 2) & 1)
        + 32 * ((k >> 3) & 7)
    )


# --------------------------------------------------------------------------
# Grouped GEMM
# --------------------------------------------------------------------------


@gluon.jit
def _item_info(
    item, num_chunks, num_items, ctok_ptr, chunk_ptr, max_chunks,
    ROW_TILES: gl.constexpr, K_STEPS: gl.constexpr, BLOCK_N: gl.constexpr,
    GEMM1: gl.constexpr, NUM_WARPS: gl.constexpr,
):
    """Work item = (row tile, chunk) -> (first weight tile-step index, activation
    row offsets [BLOCK_N], rows in the chunk). Items past the end have 0 rows."""
    valid = item < num_items
    chunks = gl.maximum(num_chunks, 1)
    row_tile = item // chunks
    c = gl.where(valid, item % chunks, 0)
    expert = gl.load(chunk_ptr + c, mask=valid, other=0)
    start = gl.load(chunk_ptr + max_chunks + c, mask=valid, other=0)
    n = gl.load(chunk_ptr + 2 * max_chunks + c, mask=valid, other=0)
    TILES_PER_ROW_TILE: gl.constexpr = NUM_WARPS // 4
    first_tile = (expert * ROW_TILES + row_tile) * TILES_PER_ROW_TILE
    tile = first_tile.to(gl.int64) * K_STEPS
    K: gl.constexpr = K_STEPS * 256
    cols = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, _act_copy_layout(NUM_WARPS)))
    if GEMM1:
        token = gl.load(ctok_ptr + c * BLOCK_N + cols, mask=cols < n, other=0)
        act_row = token.to(gl.int64) * K
    else:
        act_row = (start + cols).to(gl.int64) * K
    return tile, act_row, n


@gluon.jit
def _issue_weights(
    slot, tile, k_step, w_ptr, s_ptr, w_smem, s_smem,
    K_STEPS: gl.constexpr, NUM_WARPS: gl.constexpr,
):
    # cp.async the codes (16 NW x 128 B) and scales (16 NW x 16 B) of one step.
    R: gl.constexpr = 16 * NUM_WARPS
    WCL: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [NUM_WARPS, 1], [1, 0])
    wr = gl.arange(0, R, layout=gl.SliceLayout(1, WCL))
    wc = gl.arange(0, 128, layout=gl.SliceLayout(0, WCL))
    w_off = ((wr // 64) * (K_STEPS * 8192) + (wr % 64) * 128)[:, None] + wc[None, :]
    w_base = w_ptr + (tile + k_step) * 8192
    ampere.async_copy.async_load(w_smem.index(slot), w_base + w_off)
    SCL: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NUM_WARPS, 1], [1, 0])
    sr = gl.arange(0, R, layout=gl.SliceLayout(1, SCL))
    sc = gl.arange(0, 16, layout=gl.SliceLayout(0, SCL))
    s_off = ((sr // 64) * (K_STEPS * 1024) + (sr % 64) * 16)[:, None] + sc[None, :]
    s_base = s_ptr + (tile + k_step) * 1024
    ampere.async_copy.async_load(s_smem.index(slot), s_base + s_off)


@gluon.jit
def _issue_acts(slot, k_step, act_row, n, act_ptr, a_smem, BLOCK_N: gl.constexpr,
                NUM_WARPS: gl.constexpr):
    # cp.async the activations [256 (k'), BLOCK_N] of one step; columns >= n are zero.
    layout: gl.constexpr = _act_copy_layout(NUM_WARPS)
    kk = gl.arange(0, 256, layout=gl.SliceLayout(1, layout))
    cols = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))
    ptrs = (act_ptr + k_step * 256) + (act_row[None, :] + kk[:, None])
    ampere.async_copy.async_load(a_smem.index(slot), ptrs, mask=(cols < n)[None, :])


@gluon.jit
def _mma_step(w_buf, s_buf, a_buf, acc, lut, sixteen, BLOCK_N: gl.constexpr,
              USE_WGMMA: gl.constexpr, NUM_WARPS: gl.constexpr):
    """acc += decode(weights of one K step) x activations of that step."""
    R: gl.constexpr = 16 * NUM_WARPS
    CODE: gl.constexpr = _code_layout(NUM_WARPS)
    SCALE3: gl.constexpr = _scale_layout(NUM_WARPS)
    SCALE: gl.constexpr = gl.SliceLayout(2, SCALE3)
    MMA: gl.constexpr = _mma_layout(BLOCK_N, USE_WGMMA, NUM_WARPS)
    A: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    codes = w_buf.load(CODE)
    pairs = _scale_pairs(s_buf.load(SCALE), sixteen)
    # Broadcast each block scale to the 8 code bytes of its block (register only).
    zeros = gl.full([R, 16, 8], 0, gl.int32, layout=SCALE3)
    pairs = gl.broadcast(gl.expand_dims(pairs, 2), zeros)[0]
    pairs = gl.convert_layout(gl.reshape(pairs, [R, 128]), CODE, assert_trivial=True)
    a = gl.convert_layout(_decode_step(codes, pairs, lut), A, assert_trivial=True)
    if USE_WGMMA:
        acc = hopper.warpgroup_mma(a, a_buf, acc)
    else:
        B: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
        acc = ampere.mma_v2(a, a_buf.load(B), acc)
    return acc


@gluon.jit
def _epilogue(acc, item, num_chunks, gscale_ptr, out_ptr, cpair_ptr, chunk_ptr,
              max_chunks, ROW_TILES: gl.constexpr, BLOCK_N: gl.constexpr,
              GEMM1: gl.constexpr, SCATTER: gl.constexpr, USE_WGMMA: gl.constexpr,
              NUM_WARPS: gl.constexpr):
    """Store one finished (row tile, chunk) item, rounding as Marlin does.

    GEMM1: silu(gate) * up -> intermediate (BF16, in GEMM2's K order k').
    GEMM2: the expert output rows (BF16, natural hidden order), with SCATTER
    at their routes' rows, else at their sorted rows."""
    R: gl.constexpr = 16 * NUM_WARPS
    MMA: gl.constexpr = _mma_layout(BLOCK_N, USE_WGMMA, NUM_WARPS)
    row_tile = item // num_chunks
    c = item % num_chunks
    expert = gl.load(chunk_ptr + c)
    start = gl.load(chunk_ptr + max_chunks + c)
    n = gl.load(chunk_ptr + 2 * max_chunks + c)
    gscale = gl.load(gscale_ptr + expert)
    rr = gl.arange(0, R, layout=gl.SliceLayout(1, MMA))
    cols = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, MMA))
    col_of = gl.broadcast(cols[None, :], rr[:, None])[0]
    # Marlin: bf16(bf16(acc) * g). The decode's 2**-16 and Marlin's 2**119 are
    # folded into gscale, an exact power-of-two rescaling.
    y = (acc.to(gl.bfloat16).to(gl.float32) * gscale).to(gl.bfloat16).to(gl.float32)
    if GEMM1:
        INTER: gl.constexpr = ROW_TILES * R // 2
        # rows 16 a + r (gate) and 16 a + 8 + r (up) are channel 8 a + r
        channel = (R // 2) * row_tile + (rr // 16) * 8 + (rr % 8)
        channel = (channel // 256) * 256 + _dot_order(channel % 256)
        off = (start + cols)[None, :].to(gl.int64) * INTER + channel[:, None]
        y4 = gl.permute(gl.reshape(y, [R // 16, 2, 8, BLOCK_N]), [0, 2, 3, 1])
        off4 = gl.permute(gl.reshape(off, [R // 16, 2, 8, BLOCK_N]), [0, 2, 3, 1])
        col4 = gl.permute(gl.reshape(col_of, [R // 16, 2, 8, BLOCK_N]), [0, 2, 3, 1])
        gate, up = gl.split(y4)
        off_gate, _ = gl.split(off4)
        col_gate, _ = gl.split(col4)
        # silu_and_mul's formula, in FP32, rounded once
        act = gate / (1.0 + gl.exp(-gate)) * up
        gl.store(out_ptr + off_gate, act.to(gl.bfloat16), mask=col_gate < n)
    else:
        HIDDEN: gl.constexpr = ROW_TILES * R
        row = R * row_tile + rr
        if SCATTER:
            dest = gl.load(cpair_ptr + c * BLOCK_N + cols, mask=cols < n, other=0)
        else:
            dest = start + cols
        off = dest[None, :].to(gl.int64) * HIDDEN + row[:, None]
        gl.store(out_ptr + off, y.to(gl.bfloat16), mask=col_of < n)


@gluon.jit
def _prefetch(
    g, total, slot, w_smem, s_smem, a_smem,
    p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n,
    w_ptr, s_ptr, act_ptr, ctok_ptr, chunk_ptr, max_chunks, num_chunks, num_items, G,
    ROW_TILES: gl.constexpr, K_STEPS: gl.constexpr, BLOCK_N: gl.constexpr,
    STAGES: gl.constexpr, GEMM1: gl.constexpr, NUM_WARPS: gl.constexpr,
):
    """Issue step g + STAGES - 1 into `slot` and advance the load cursor. The
    next item's table entries are read one item ahead of their use."""
    if g + (STAGES - 1) < total:
        _issue_weights(
            slot, p_tile, p_k, w_ptr, s_ptr, w_smem, s_smem, K_STEPS, NUM_WARPS
        )
        _issue_acts(slot, p_k, p_row, p_n, act_ptr, a_smem, BLOCK_N, NUM_WARPS)
    ampere.async_copy.commit_group()
    p_k += 1
    if p_k == K_STEPS:
        p_k = 0
        p_item += G
        p_tile = n_tile
        p_row = n_row
        p_n = n_n
        n_tile, n_row, n_n = _item_info(
            p_item + G, num_chunks, num_items, ctok_ptr, chunk_ptr, max_chunks,
            ROW_TILES, K_STEPS, BLOCK_N, GEMM1, NUM_WARPS,
        )
    return p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n


@gluon.jit
def _step(
    g, total, read_slot, w_r, s_r, a_r, write_slot, w_w, s_w, a_w, acc,
    p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n, lut, sixteen,
    w_ptr, s_ptr, gscale_ptr, act_ptr, out_ptr, ctok_ptr, cpair_ptr, chunk_ptr,
    max_chunks, num_chunks, num_items, pid, G,
    ROW_TILES: gl.constexpr, K_STEPS: gl.constexpr, BLOCK_N: gl.constexpr,
    STAGES: gl.constexpr, GEMM1: gl.constexpr, SCATTER: gl.constexpr,
    USE_WGMMA: gl.constexpr, NUM_WARPS: gl.constexpr,
):
    """Pipeline step g: wait for its slot, refill the ring with step
    g + STAGES - 1, multiply, and run the epilogue after an item's last step."""
    ampere.async_copy.wait_group(STAGES - 2)
    if USE_WGMMA:
        _proxy_fence()
    p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n = _prefetch(
        g, total, write_slot, w_w, s_w, a_w,
        p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n,
        w_ptr, s_ptr, act_ptr, ctok_ptr, chunk_ptr, max_chunks, num_chunks, num_items,
        G, ROW_TILES, K_STEPS, BLOCK_N, STAGES, GEMM1, NUM_WARPS,
    )
    acc = _mma_step(
        w_r.index(read_slot), s_r.index(read_slot), a_r.index(read_slot), acc,
        lut, sixteen, BLOCK_N, USE_WGMMA, NUM_WARPS,
    )
    if g % K_STEPS == K_STEPS - 1:
        _epilogue(
            acc, pid + (g // K_STEPS) * G, num_chunks, gscale_ptr, out_ptr, cpair_ptr,
            chunk_ptr, max_chunks, ROW_TILES, BLOCK_N, GEMM1, SCATTER, USE_WGMMA,
            NUM_WARPS,
        )
        acc = gl.zeros_like(acc)
    return acc, p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n


@gluon.jit
def _grouped_gemm_kernel(
    w_ptr, s_ptr, gscale_ptr, act_ptr, out_ptr, ctok_ptr, cpair_ptr, chunk_ptr,
    meta_ptr, lut_ptr, max_chunks,
    ROW_TILES: gl.constexpr, K_STEPS: gl.constexpr, BLOCK_N: gl.constexpr,
    STAGES: gl.constexpr, GEMM1: gl.constexpr, SCATTER: gl.constexpr,
    USE_WGMMA: gl.constexpr, PDL: gl.constexpr, LAUNCH_NEXT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """GEMM1: weights w13 (gate/up interleaved per 8 rows), activations the
    token rows in K order k', output the intermediate in GEMM2's K order.
    GEMM2: weights w2, activations the intermediate, output the expert rows.

    CTA p takes items p, p + G, ... (item = row tile * chunks + chunk). Its
    steps (K_STEPS per item) stream through a ring of STAGES slots split into
    two separately allocated halves for even and odd steps, so the slot being
    refilled is never the one being read and each step needs one barrier.

    With PDL the grid is a programmatic dependent launch of the previous
    kernel (the routing kernel or GEMM1) and waits for it before any memory
    access; with LAUNCH_NEXT it then lets the next kernel's grid launch (for
    GEMM1, GEMM2; for GEMM2, the caller's finalize)."""
    if PDL:
        _wait_prior_grid()
        if LAUNCH_NEXT:
            _launch_dependents()
    R: gl.constexpr = 16 * NUM_WARPS
    CODE: gl.constexpr = _code_layout(NUM_WARPS)
    SCALE: gl.constexpr = gl.SliceLayout(2, _scale_layout(NUM_WARPS))
    MMA: gl.constexpr = _mma_layout(BLOCK_N, USE_WGMMA, NUM_WARPS)
    W_SMEM: gl.constexpr = gl.SwizzledSharedLayout(
        vec=16, per_phase=1, max_phase=8, order=[1, 0]
    )
    S_SMEM: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )
    A_SMEM: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=16, rank=2, transposed=True
    )

    pid = gl.program_id(0)
    G = gl.num_programs(0)
    num_chunks = gl.load(meta_ptr)
    num_items = num_chunks * ROW_TILES
    total = ((num_items - pid + G - 1) // G) * K_STEPS
    p_item = pid
    p_k = 0
    # Decode constants, loaded so they stay in ordinary registers.
    lut = gl.full([R, 128], 0, gl.int32, layout=CODE) + gl.load(lut_ptr)
    sixteen = gl.full([R, 16], 0, gl.int32, layout=SCALE) + gl.load(lut_ptr + 1)

    HALF: gl.constexpr = STAGES // 2
    w_even = gl.allocate_shared_memory(gl.uint8, [HALF, R, 128], W_SMEM)
    s_even = gl.allocate_shared_memory(gl.uint8, [HALF, R, 16], S_SMEM)
    a_even = gl.allocate_shared_memory(gl.bfloat16, [HALF, 256, BLOCK_N], A_SMEM)
    w_odd = gl.allocate_shared_memory(gl.uint8, [HALF, R, 128], W_SMEM)
    s_odd = gl.allocate_shared_memory(gl.uint8, [HALF, R, 16], S_SMEM)
    a_odd = gl.allocate_shared_memory(gl.bfloat16, [HALF, 256, BLOCK_N], A_SMEM)

    # Prologue: steps 0 .. STAGES - 2, step s in slot s // 2 of its parity's ring.
    p_tile, p_row, p_n = _item_info(
        p_item, num_chunks, num_items, ctok_ptr, chunk_ptr, max_chunks,
        ROW_TILES, K_STEPS, BLOCK_N, GEMM1, NUM_WARPS,
    )
    for s in gl.static_range(STAGES - 1):
        if s < total:
            if s % 2 == 1:
                _issue_weights(
                    s // 2, p_tile, p_k, w_ptr, s_ptr, w_odd, s_odd, K_STEPS, NUM_WARPS
                )
                _issue_acts(
                    s // 2, p_k, p_row, p_n, act_ptr, a_odd, BLOCK_N, NUM_WARPS
                )
            else:
                _issue_weights(
                    s // 2, p_tile, p_k, w_ptr, s_ptr, w_even, s_even, K_STEPS,
                    NUM_WARPS,
                )
                _issue_acts(
                    s // 2, p_k, p_row, p_n, act_ptr, a_even, BLOCK_N, NUM_WARPS
                )
        ampere.async_copy.commit_group()
        p_k += 1
        if p_k == K_STEPS:
            p_k = 0
            p_item += G
            p_tile, p_row, p_n = _item_info(
                p_item, num_chunks, num_items, ctok_ptr, chunk_ptr, max_chunks,
                ROW_TILES, K_STEPS, BLOCK_N, GEMM1, NUM_WARPS,
            )
    n_tile, n_row, n_n = _item_info(
        p_item + G, num_chunks, num_items, ctok_ptr, chunk_ptr, max_chunks,
        ROW_TILES, K_STEPS, BLOCK_N, GEMM1, NUM_WARPS,
    )

    acc = gl.full([R, BLOCK_N], 0.0, gl.float32, layout=MMA)
    for g in range(0, total, 2):
        # even step: read the even ring, refill the odd one (g + STAGES - 1 is odd)
        acc, p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n = _step(
            g, total, (g // 2) % HALF, w_even, s_even, a_even,
            ((g + STAGES - 1) // 2) % HALF, w_odd, s_odd, a_odd, acc,
            p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n, lut, sixteen,
            w_ptr, s_ptr, gscale_ptr, act_ptr, out_ptr, ctok_ptr, cpair_ptr, chunk_ptr,
            max_chunks, num_chunks, num_items, pid, G,
            ROW_TILES, K_STEPS, BLOCK_N, STAGES, GEMM1, SCATTER, USE_WGMMA, NUM_WARPS)
        if g + 1 < total:
            # odd step: read the odd ring, refill the even one
            acc, p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n = _step(
                g + 1, total, ((g + 1) // 2) % HALF, w_odd, s_odd, a_odd,
                ((g + STAGES) // 2) % HALF, w_even, s_even, a_even, acc,
                p_item, p_k, p_tile, p_row, p_n, n_tile, n_row, n_n, lut, sixteen,
                w_ptr, s_ptr, gscale_ptr, act_ptr, out_ptr, ctok_ptr, cpair_ptr,
                chunk_ptr, max_chunks, num_chunks, num_items, pid, G,
                ROW_TILES, K_STEPS, BLOCK_N, STAGES, GEMM1, SCATTER, USE_WGMMA,
                NUM_WARPS)
    ampere.async_copy.wait_group(0)


# --------------------------------------------------------------------------
# Routing, activation copy and output gather (Triton)
# --------------------------------------------------------------------------


@triton.jit
def _orig_of_dot(kp):
    # Inverse of _dot_order: the original index inside a K step of position k'.
    return (
        64 * ((kp >> 1) & 3)
        + 8 * (kp >> 5)
        + 4 * ((kp >> 4) & 1)
        + 2 * ((kp >> 3) & 1)
        + (kp & 1)
    )


@triton.jit
def _local_expert(ids_ptr, map_ptr, p, valid, num_global, MAP_IDS: tl.constexpr):
    # The expert id of pair p on this rank: ids[p] itself, or with MAP_IDS the
    # global id mapped through map_ptr (-1 for experts of other ranks).
    e = tl.load(ids_ptr + p, mask=valid, other=-1).to(tl.int32)
    if MAP_IDS:
        known = valid & (e >= 0) & (e < num_global)
        e = tl.load(map_ptr + e, mask=known, other=-1)
    return e


@triton.jit(
    do_not_specialize=[
        "num_pairs", "num_tokens", "max_chunks", "route_programs", "copy_rows",
        "num_global",
    ]
)
def _route_kernel(
    ids_ptr, pos_ptr, ctok_ptr, cpair_ptr, chunk_ptr, meta_ptr, x_ptr, xp_ptr,
    map_ptr, local_ids_ptr, norm_w_ptr, eps,
    num_pairs, num_tokens, max_chunks, route_programs, copy_rows, num_global,
    E: tl.constexpr, EB: tl.constexpr, BLOCK: tl.constexpr, SCAN: tl.constexpr,
    BLOCK_N: tl.constexpr, TABLE_BLOCK: tl.constexpr, H: tl.constexpr,
    HB: tl.constexpr, TOPK: tl.constexpr,
    ONE_ROUTE_PROGRAM: tl.constexpr, MAP_IDS: tl.constexpr,
    WRITE_IDS: tl.constexpr, NORM: tl.constexpr, SCATTER: tl.constexpr,
    PDL: tl.constexpr,
):
    """Programs [0, route_programs) sort pairs [BLOCK * pid, BLOCK * (pid + 1)).

    Pair p = token * TOPK + slot has local expert id ids[p] (outside [0, E):
    not on this rank); with MAP_IDS, ids holds global ids and map_ptr their
    local ids. Every program counts all pairs per expert and the pairs
    before its own block, so the sorted position of a local pair is
    offset[e] + (local pairs of e before it): stable and deterministic, with
    no inter-program synchronization. Non-local pairs get position -1.
    With SCATTER, the pair itself is stored at its chunk row (cpair) instead.
    Expert e's chunk j covers sorted rows offset[e] + BLOCK_N * j onwards;
    program 0 writes the chunk table and meta[0] = number of chunks. With
    WRITE_IDS each program also stores its pairs' local ids (-1 if remote).
    The remaining programs copy copy_rows rows each of x into xp in K order
    k'; with NORM they write the RMSNorm of the row instead (FP32 statistics,
    ``w * (x * rstd)`` rounded once, as torch's rms_norm). With PDL the
    programmatic dependent GEMM1 grid may launch at once; it waits for this
    kernel to finish before it reads anything."""
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    if pid >= route_programs:
        step = tl.arange(0, HB)
        kk = tl.arange(0, 256)
        dst = step[:, None] * 256 + kk[None, :]
        src = step[:, None] * 256 + _orig_of_dot(kk)[None, :]
        inside = dst < H
        if NORM:
            w = tl.load(norm_w_ptr + src, mask=inside, other=0.0).to(tl.float32)
        r0 = (pid - route_programs) * copy_rows
        for r in range(r0, tl.minimum(r0 + copy_rows, num_tokens)):
            v = tl.load(x_ptr + r.to(tl.int64) * H + src, mask=inside, other=0.0)
            if NORM:
                f = v.to(tl.float32)
                mean_sq = tl.sum(tl.sum(f * f, axis=1), axis=0) / H
                rstd = tl.math.rsqrt(mean_sq + eps)
                v = (w * (f * rstd)).to(xp_ptr.dtype.element_ty)
            tl.store(xp_ptr + r.to(tl.int64) * H + dst, v, mask=inside)
        return
    first = pid * BLOCK
    experts = tl.arange(0, EB)
    total = tl.zeros([EB], tl.int32)
    before = tl.zeros([EB], tl.int32)
    for p0 in range(0, num_pairs, SCAN):
        p = p0 + tl.arange(0, SCAN)
        e = _local_expert(ids_ptr, map_ptr, p, p < num_pairs, num_global, MAP_IDS)
        local = (p < num_pairs) & (e >= 0) & (e < E)
        bucket = tl.where(local, e, E)
        total += tl.histogram(bucket, EB)
        if not ONE_ROUTE_PROGRAM:
            before += tl.histogram(tl.where(p < first, bucket, E), EB)
    counts = tl.where(experts < E, total, 0)
    before = tl.where(experts < E, before, 0)
    offsets = tl.cumsum(counts, axis=0) - counts
    expert_chunks = (counts + BLOCK_N - 1) // BLOCK_N
    chunk_end = tl.cumsum(expert_chunks, axis=0)
    chunk_begin = chunk_end - expert_chunks

    q = first + tl.arange(0, BLOCK)
    e = _local_expert(ids_ptr, map_ptr, q, q < num_pairs, num_global, MAP_IDS)
    local = (q < num_pairs) & (e >= 0) & (e < E)
    if WRITE_IDS:
        tl.store(local_ids_ptr + q, tl.where(local, e, -1), mask=q < num_pairs)
    bucket = tl.where(local, e, E)
    qi = tl.arange(0, BLOCK)
    same = bucket[:, None] == bucket[None, :]
    earlier = same & local[None, :] & (qi[None, :] < qi[:, None])
    rank = tl.gather(before, bucket, 0) + tl.sum(earlier.to(tl.int32), axis=1)
    if not SCATTER:
        tl.store(
            pos_ptr + q, tl.where(local, tl.gather(offsets, bucket, 0) + rank, -1),
            mask=q < num_pairs,
        )
    c = tl.gather(chunk_begin, bucket, 0) + rank // BLOCK_N
    tl.store(ctok_ptr + c * BLOCK_N + rank % BLOCK_N, q // TOPK, mask=local)
    if SCATTER:
        tl.store(cpair_ptr + c * BLOCK_N + rank % BLOCK_N, q, mask=local)

    if pid == 0:
        tl.store(meta_ptr, tl.sum(expert_chunks, axis=0))
        for j0 in range(0, tl.max(expert_chunks, axis=0), TABLE_BLOCK):
            jj = j0 + tl.arange(0, TABLE_BLOCK)
            m = (experts[:, None] < E) & (jj[None, :] < expert_chunks[:, None])
            cc = chunk_begin[:, None] + jj[None, :]
            tl.store(chunk_ptr + cc, experts[:, None] + 0 * jj[None, :], mask=m)
            first_row = offsets[:, None] + jj[None, :] * BLOCK_N
            rows = tl.minimum(counts[:, None] - jj[None, :] * BLOCK_N, BLOCK_N)
            tl.store(chunk_ptr + max_chunks + cc, first_row, mask=m)
            tl.store(chunk_ptr + 2 * max_chunks + cc, rows, mask=m)


@triton.jit(do_not_specialize=["num_pairs"])
def _gather_kernel(
    y_ptr, pos_ptr, out_ptr, num_pairs,
    H: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # out[p] = y[pos[p]] for local pairs; rows of other ranks' pairs are not
    # written (the finalize skips them, as on the Marlin path).
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    src = tl.load(pos_ptr + r, mask=r < num_pairs, other=-1)
    ok = src >= 0
    col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    v = tl.load(y_ptr + src.to(tl.int64)[:, None] * H + col[None, :], mask=ok[:, None])
    tl.store(out_ptr + r.to(tl.int64)[:, None] * H + col[None, :], v, mask=ok[:, None])


# --------------------------------------------------------------------------
# Host side
# --------------------------------------------------------------------------


class NvFp4GroupedExperts:
    """The repacked experts of one MoE layer and their per-expert scales.

    ``w13_scale_2`` / ``w2_scale_2`` are the global scales exactly as the Marlin
    path holds them (``nvfp4_marlin_process_global_scale``, BF16 ``[E]``); only
    their exact FP32 rescaling for the epilogue is kept here.
    ``scatter_output``: GEMM2 stores each route's row in place (no gather
    kernel). ``use_pdl``: on Hopper, launch the GEMMs as programmatic dependent
    launches. Neither changes a result bit."""

    def __init__(
        self,
        w13,
        w13_scale,
        w2,
        w2_scale,
        w13_scale_2,
        w2_scale_2,
        scatter_output: bool = True,
        use_pdl: bool = True,
    ):
        self.w13, self.w13_scale, self.w2, self.w2_scale = w13, w13_scale, w2, w2_scale
        self.scatter_output = scatter_output
        self.use_pdl = use_pdl
        self.num_experts = w13.shape[0]
        self.hidden = w13.shape[2] * K_STEP
        self.inter = w2.shape[2] * K_STEP
        self.g13 = (w13_scale_2.float() * _GLOBAL_SCALE_FACTOR).contiguous()
        self.g2 = (w2_scale_2.float() * _GLOBAL_SCALE_FACTOR).contiguous()
        self.lut = torch.tensor(
            [DECODE_LUT - (1 << 32), 16], dtype=torch.int32, device=w13.device
        )



_DEVICE_INFO: Dict[int, dict] = {}
_REGISTERS: Dict[tuple, int] = {}


def _device_info(device: torch.device) -> dict:
    index = device.index if device.index is not None else torch.cuda.current_device()
    info = _DEVICE_INFO.get(index)
    if info is None:
        props = torch.cuda.get_device_properties(index)
        info = dict(
            num_sms=props.multi_processor_count,
            smem_per_sm=props.shared_memory_per_multiprocessor,
            smem_per_block=props.shared_memory_per_block_optin,
            regs_per_sm=getattr(props, "regs_per_multiprocessor", 65536),
            hopper=torch.cuda.get_device_capability(index)[0] == 9,
        )
        _DEVICE_INFO[index] = info
    return info


def _smem_bytes(block_n: int, num_warps: int, stages: int) -> int:
    rows = 16 * num_warps
    return stages * (rows * 128 + rows * 16 + K_STEP * block_n * 2) + 2048


def _select_config(mean_routes: float, info: dict) -> Tuple[_TileConfig, int]:
    """The tile config for this load and the ring depth that fits the GPU."""
    fitting = []
    for max_mean, cfg in _TILE_CONFIGS:
        for stages in (_RING_STAGES, 2):
            smem = _smem_bytes(cfg.block_n, cfg.num_warps, stages)
            if smem <= info["smem_per_block"]:
                fitting.append((max_mean, cfg, stages))
                break
    if not fitting:
        raise ValueError(
            "no grouped NVFP4 MoE tile config fits in "
            f"{info['smem_per_block']} bytes of shared memory per block"
        )
    for max_mean, cfg, stages in fitting:
        if mean_routes <= max_mean:
            return cfg, stages
    _, cfg, stages = fitting[-1]
    return cfg, stages


def _launch_gemm(gemm1, cfg, stages, use_wgmma, info, args, row_tiles, k_steps,
                 max_items, scatter=False, pdl=False, launch_next=False):
    kwargs = dict(
        ROW_TILES=row_tiles,
        K_STEPS=k_steps,
        BLOCK_N=cfg.block_n,
        STAGES=stages,
        GEMM1=gemm1,
        SCATTER=scatter,
        USE_WGMMA=use_wgmma,
        PDL=pdl,
        LAUNCH_NEXT=pdl and launch_next,
        NUM_WARPS=cfg.num_warps,
        num_warps=cfg.num_warps,
        launch_pdl=pdl,
    )
    key = (gemm1, cfg, stages, use_wgmma, row_tiles, k_steps, scatter, pdl,
           kwargs["LAUNCH_NEXT"])
    regs = _REGISTERS.get(key)
    if regs is None:
        compiled = _grouped_gemm_kernel.warmup(*args, grid=(1,), **kwargs)
        compiled._init_handles()
        regs = _REGISTERS[key] = max(int(compiled.n_regs), 1)
    smem = _smem_bytes(cfg.block_n, cfg.num_warps, stages)
    per_sm = min(cfg.ctas_per_sm, info["smem_per_sm"] // smem,
                 info["regs_per_sm"] // (((regs + 7) // 8 * 8) * 32 * cfg.num_warps))
    grid = max(1, min(max_items, info["num_sms"] * max(per_sm, 1)))
    _grouped_gemm_kernel[(grid,)](*args, **kwargs)


def nvfp4_grouped_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    experts: NvFp4GroupedExperts,
    global_num_experts: int,
) -> torch.Tensor:
    """Un-combined SwiGLU expert outputs, ``[T * top_k, hidden]`` BF16.

    ``topk_ids`` holds local expert ids (``-1`` for routes to other ranks);
    rows of those routes are left unwritten, as on the Marlin path.
    ``global_num_experts`` picks the tile config from the mean routes per
    expert. Every buffer size depends only on the shapes, and nothing
    synchronizes with the host, so the call can be captured in a CUDA graph.
    """
    ids = topk_ids.to(torch.int32)
    return _grouped_moe(hidden_states, ids, experts, global_num_experts)[0]


def nvfp4_grouped_moe_routed(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    experts: NvFp4GroupedExperts,
    global_num_experts: int,
    expert_map: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``nvfp4_grouped_moe`` with its input steps done in the routing kernel.

    ``topk_ids`` holds global expert ids; ``expert_map`` (int32 ``[global]``,
    ``-1`` for other ranks' experts) maps them to local ids, or the ids are
    already local when it is None. With ``norm_weight`` the experts see
    ``rms_norm(hidden_states, norm_weight, norm_eps)``, computed while the
    activations are copied (as torch: FP32 statistics, one rounding).
    Returns the expert outputs and the local ids ``[T, top_k]`` (int32,
    ``-1`` for routes to other ranks) that the finalize reads, so the caller
    launches neither the id remap nor the norm.
    """
    out, local_ids, _ = _grouped_moe_routed(
        hidden_states, topk_ids, experts, global_num_experts, expert_map,
        norm_weight, norm_eps, False,
    )
    return out, local_ids


def nvfp4_grouped_moe_routed_pdl(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    experts: NvFp4GroupedExperts,
    global_num_experts: int,
    expert_map: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """``nvfp4_grouped_moe_routed`` for a caller whose next kernel on the
    stream reads the expert outputs and can be a programmatic dependent launch.

    Also returns whether it must be one: True when the GEMMs ran as PDL
    launches and GEMM2, the last kernel of the call (``scatter_output``),
    lets the next grid launch. The caller then launches its kernel at once,
    with nothing in between, with ``launch_pdl=True`` and
    ``griddepcontrol.wait`` before its first memory access. Results are the
    same either way.
    """
    return _grouped_moe_routed(
        hidden_states, topk_ids, experts, global_num_experts, expert_map,
        norm_weight, norm_eps, True,
    )


def _grouped_moe_routed(
    hidden_states, topk_ids, experts, global_num_experts, expert_map,
    norm_weight, norm_eps, pdl_next,
):
    num_tokens, topk = topk_ids.shape
    local_ids = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device=hidden_states.device
    )
    if norm_weight is not None:
        assert norm_weight.shape == (experts.hidden,)
        assert norm_weight.dtype == hidden_states.dtype
    if expert_map is not None:
        assert expert_map.dtype == torch.int32 and expert_map.is_contiguous()
    out, launched_next = _grouped_moe(
        hidden_states,
        topk_ids,
        experts,
        global_num_experts,
        expert_map=expert_map,
        local_ids=local_ids,
        norm_weight=None if norm_weight is None else norm_weight.contiguous(),
        norm_eps=norm_eps,
        pdl_next=pdl_next,
    )
    return out, local_ids, launched_next


def _grouped_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    experts: NvFp4GroupedExperts,
    global_num_experts: int,
    expert_map: Optional[torch.Tensor] = None,
    local_ids: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 0.0,
    pdl_next: bool = False,
) -> Tuple[torch.Tensor, bool]:
    """The expert outputs and whether GEMM2 lets the caller's next kernel
    launch as its programmatic dependent (asked for with ``pdl_next``)."""
    x = hidden_states.contiguous()
    num_tokens, hidden = x.shape
    topk = topk_ids.shape[1]
    assert hidden == experts.hidden and x.dtype == torch.bfloat16
    num_experts, inter = experts.num_experts, experts.inter
    device = x.device
    num_pairs = num_tokens * topk
    if num_pairs == 0:
        return x.new_empty((0, hidden)), False
    ids = topk_ids.reshape(-1).contiguous()

    info = _device_info(device)
    cfg, stages = _select_config(num_pairs / global_num_experts, info)
    use_wgmma = cfg.use_wgmma and info["hopper"]
    scatter = experts.scatter_output
    pdl = experts.use_pdl and info["hopper"] and num_tokens <= _PDL_MAX_TOKENS
    # Without scatter the gather kernel, not the caller's, follows GEMM2.
    pdl_next = pdl_next and pdl and scatter
    block_n = cfg.block_n
    rows = 16 * cfg.num_warps
    # chunks <= pairs / BLOCK_N + one partial chunk per expert; a multiple of
    # 16 keeps the GEMMs on one integer specialization
    max_chunks = triton.cdiv(triton.cdiv(num_pairs, block_n) + num_experts, 16) * 16

    ctok = torch.empty((max_chunks * block_n,), dtype=torch.int32, device=device)
    chunks = torch.empty((3 * max_chunks,), dtype=torch.int32, device=device)
    meta = torch.empty((1,), dtype=torch.int32, device=device)
    xp = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    if scatter:
        # the route of each chunk row; GEMM2 writes the output rows in place
        cpair = torch.empty_like(ctok)
        pos = cpair  # not used
        intermediate = torch.empty(
            (num_pairs, inter), dtype=torch.bfloat16, device=device
        )
    else:
        cpair = ctok  # not used
        pos = torch.empty((num_pairs,), dtype=torch.int32, device=device)
        # holds the intermediate, then (after GEMM2 read it) the gathered output
        shared = torch.empty(
            (num_pairs * max(inter, hidden),), dtype=torch.bfloat16, device=device
        )
        intermediate = shared[: num_pairs * inter].view(num_pairs, inter)
    y = torch.empty((num_pairs, hidden), dtype=torch.bfloat16, device=device)

    route_programs = triton.cdiv(num_pairs, _ROUTE_BLOCK)
    # Spread the rows over the SMs; each copy program moves whole rows.
    copy_rows = min(_COPY_ROWS_PER_PROGRAM, triton.cdiv(num_tokens, info["num_sms"]))
    copy_programs = triton.cdiv(num_tokens, copy_rows)
    _route_kernel[(route_programs + copy_programs,)](
        ids, pos, ctok, cpair, chunks, meta, x, xp,
        ids if expert_map is None else expert_map,
        ids if local_ids is None else local_ids,
        x if norm_weight is None else norm_weight,
        norm_eps,
        num_pairs, num_tokens, max_chunks, route_programs, copy_rows,
        global_num_experts,
        E=num_experts, EB=triton.next_power_of_2(num_experts + 1), BLOCK=_ROUTE_BLOCK,
        SCAN=_ROUTE_SCAN, BLOCK_N=block_n, TABLE_BLOCK=_CHUNK_TABLE_BLOCK, H=hidden,
        HB=triton.next_power_of_2(hidden // 256), TOPK=topk,
        ONE_ROUTE_PROGRAM=route_programs == 1, MAP_IDS=expert_map is not None,
        WRITE_IDS=local_ids is not None, NORM=norm_weight is not None,
        SCATTER=scatter, PDL=pdl, num_warps=4,
    )
    tables = (ctok, cpair, chunks, meta, experts.lut, max_chunks)
    _launch_gemm(
        True, cfg, stages, use_wgmma, info,
        (experts.w13, experts.w13_scale, experts.g13, xp, intermediate) + tables,
        2 * inter // rows, hidden // K_STEP, (2 * inter // rows) * max_chunks,
        pdl=pdl, launch_next=True,
    )
    _launch_gemm(
        False, cfg, stages, use_wgmma, info,
        (experts.w2, experts.w2_scale, experts.g2, intermediate, y) + tables,
        hidden // rows, inter // K_STEP, (hidden // rows) * max_chunks,
        scatter=scatter, pdl=pdl, launch_next=pdl_next,
    )
    if scatter:
        return y, pdl_next
    out = shared[: num_pairs * hidden].view(num_pairs, hidden)
    _gather_kernel[(triton.cdiv(num_pairs, _GATHER_ROWS), hidden // _GATHER_COLS)](
        y, pos, out, num_pairs, H=hidden, BLOCK_R=_GATHER_ROWS, BLOCK_C=_GATHER_COLS,
        num_warps=4,
    )
    return out, False


def warmup_token_counts(top_k: int, global_num_experts: int) -> Tuple[int, ...]:
    """One token count per tile config (and one that uses a single routing
    program), so compiling them covers every kernel variant a call can use."""
    counts = {max(1, _ROUTE_BLOCK // top_k)}
    for max_mean, _ in _TILE_CONFIGS:
        mean = 2 * _TILE_CONFIGS[-2][0] if max_mean == float("inf") else max_mean
        counts.add(max(1, int(mean * global_num_experts // top_k)))
    return tuple(sorted(counts))
