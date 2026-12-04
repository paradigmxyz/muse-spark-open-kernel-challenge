"""W4A16 grouped GEMM for NVFP4 MoE weights in Marlin's packed layout (Gluon, SM90).

It reads the tensors ``prepare_moe_nvfp4_layer_for_marlin`` registers, in place:
``w*_weight`` [E, K/16, 2N] int32, ``w*_weight_scale`` [E, K/16, N] fp8 bytes and
``w*_weight_scale_2`` [E] BF16. Marlin packs each 16 x 64 tile so that a lane's
int32 word is exactly its m16n8k16 A fragment of 16 output columns, which is
also the per-warp register layout of a Hopper wgmma A operand. So each thread
loads one word per 16-deep k slice, decodes it with Marlin's own bit operations
(fp4 * e4m3 scale * 2**-119, exact in BF16; subnormal block scales give zero),
and feeds it to wgmma from registers, with the tokens as the wgmma N side
(swap-AB). The epilogue rounds as Marlin's does: bf16(bf16(acc) * global_scale).
Only the FP32 summation order differs from Marlin.

The kernel is persistent and warp-specialized: a producer warpgroup streams each
k step's activations, weight words and scale words into a shared-memory ring
with cp.async, and two consumer warpgroups decode and run the wgmmas, handing
ring slots back and forth through mbarriers. Programs claim tiles from a shared
counter, and a tile whose routes are mostly padding runs narrower wgmmas.

``nvfp4_marlin_grouped_gemm_decode`` serves decode and verify batches, a few
routes per expert, with the same operand and epilogue on mma.sync (see below).
"""

from __future__ import annotations

from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    warpgroup_mma,
    warpgroup_mma_wait,
)

# One Marlin word -> the four bf16x2 registers of its A fragment, rows (g, g + 8)
# by k (2t, 2t + 1, 2t + 8, 2t + 9). Nibble i of the word holds row 8 * ((i >> 1) & 1)
# + g at k 2t + 8 * (i & 1) + (i >> 2) (gptq_marlin_repack.cuh). As in Marlin's
# dequant (marlin/dequant.h), shifting nibble pair (i, i + 4) to bits 12..15 and
# 28..31 and keeping sign -> bit 15 and magnitude -> bits 6..8 gives the BF16
# code * 2**-126, and a scale byte in bits 8..15 becomes BF16 e4m3 * 2**7.
# $0..$3: fragment registers; $4: the word; $12: a scale word holding the block
# scales of rows g and g + 8 in bits 8..15 and 24..31.
_DECODE_ASM = gl.constexpr("""
{
.reg .b32 x, y, s, s0, s1;
and.b32 s, $12, 0x7F007F00;
shr.u32 s, s, 4;
and.b32 y, $12, 0x80008000;
shr.u32 y, y, 1;
or.b32 s, s, y;
prmt.b32 s0, s, s, 0x1010;
prmt.b32 s1, s, s, 0x3232;
shl.b32 x, $4, 12;
and.b32 y, x, 0x70007000;
shr.u32 y, y, 6;
and.b32 x, x, 0x80008000;
or.b32 x, x, y;
mul.rn.bf16x2 $0, x, s0;
shl.b32 x, $4, 4;
and.b32 y, x, 0x70007000;
shr.u32 y, y, 6;
and.b32 x, x, 0x80008000;
or.b32 x, x, y;
mul.rn.bf16x2 $1, x, s1;
shl.b32 x, $4, 8;
and.b32 y, x, 0x70007000;
shr.u32 y, y, 6;
and.b32 x, x, 0x80008000;
or.b32 x, x, y;
mul.rn.bf16x2 $2, x, s0;
and.b32 y, $4, 0x70007000;
shr.u32 y, y, 6;
and.b32 x, $4, 0x80008000;
or.b32 x, x, y;
mul.rn.bf16x2 $3, x, s1;
}
""")


# SiLU exactly as the fast-math silu_and_mul it replaces computes it (the same
# contract as FUSE_SWIGLU in fused_moe_triton_kernels.py):
# __fdividef(x, 1 + __expf(-x)), with __expf(-x) == ex2.approx(x * -log2(e)).
_EXP_NEG_ASM = gl.constexpr(
    "{ mul.ftz.f32 $0, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 $0, $0; }"
)
_DIV_APPROX_ASM = gl.constexpr("div.approx.ftz.f32 $0, $1, $2;")


@gluon.jit
def _silu_and_mul(gate, up):
    gate = gate.to(gl.float32)
    exp_neg = gl.inline_asm_elementwise(
        _EXP_NEG_ASM, "=f,f", [gate], dtype=gl.float32, is_pure=True, pack=1
    )
    silu = gl.inline_asm_elementwise(
        _DIV_APPROX_ASM,
        "=f,f,f",
        [gate, 1.0 + exp_neg],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    return (silu * up.to(gl.float32)).to(gl.bfloat16)


@gluon.jit
def _to_fragments(x, ROWS: gl.constexpr, BLOCK_K: gl.constexpr, a_layout: gl.constexpr):
    """[ROWS // 2, BLOCK_K // 4] per-word values -> [ROWS, BLOCK_K] in the A layout,
    each word's value repeated over the 8 elements it encodes (no data movement)."""
    x = gl.join(x, x)  # k_hi
    x = gl.join(x, x)  # n_hi
    x = gl.join(x, x)  # k_lo
    x = x.reshape(ROWS // 64, 4, 8, BLOCK_K // 16, 4, 2, 2, 2)
    x = x.permute(0, 1, 6, 2, 3, 5, 4, 7)
    x = x.reshape(ROWS, BLOCK_K)
    return gl.convert_layout(x, a_layout, assert_trivial=True)


@gluon.jit
def _decode_stage(
    w_stage,
    s_stage,
    scale_shift,
    word_layout: gl.constexpr,
    scale_layout: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_K: gl.constexpr,
    a_layout: gl.constexpr,
):
    """One k step's staged weight words [q, c] and scale words [q, kt] -> BF16 A fragments."""
    words = w_stage.load(word_layout)
    # Each k slice's scale word serves the 4 lanes t of a row; broadcast it over t.
    scales = s_stage.load(gl.SliceLayout(2, scale_layout))
    scales = (
        gl.expand_dims(scales, 2)
        .broadcast_to([ROWS // 2, BLOCK_K // 16, 4])
        .reshape([ROWS // 2, BLOCK_K // 4])
    )
    scales = gl.convert_layout(scales, word_layout, assert_trivial=True) << scale_shift
    return gl.inline_asm_elementwise(
        _DECODE_ASM,
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        [
            _to_fragments(words, ROWS, BLOCK_K, a_layout),
            _to_fragments(scales, ROWS, BLOCK_K, a_layout),
        ],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=8,
    )


@gluon.jit
def _tile_coords(tile, num_pid_t, num_pid_n, GROUP_T: gl.constexpr):
    """(route block, n block) of a persistent tile index, GROUP_T route blocks at a time."""
    num_pid_in_group = GROUP_T * num_pid_n
    first_pid_t = (tile // num_pid_in_group) * GROUP_T
    group_size_t = min(num_pid_t - first_pid_t, GROUP_T)
    pid_t = first_pid_t + (tile % num_pid_in_group) % group_size_t
    pid_n = (tile % num_pid_in_group) // group_size_t
    return pid_t, pid_n


@gluon.jit
def _marlin_n_tile(nt, N, BLOCK_N: gl.constexpr, SWIGLU: gl.constexpr):
    """Marlin n-tile (64 columns) holding a CTA's local n-tile nt, from its first.

    With SWIGLU the first half of the CTA's rows are gate columns and the second
    half the matching up columns N / 2 later (w13 holds all gate rows, then up).
    """
    if SWIGLU:
        return nt % (BLOCK_N // 128) + (nt // (BLOCK_N // 128)) * (N // 128)
    else:
        return nt


@gluon.jit
def _word_offsets(
    N,
    layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SWIGLU: gl.constexpr,
):
    """Int32 offsets of one k step's weight words, staged as [q, c] with
    q = 32 nt + 8 j + g and c = 4 kt + t: word 16 g + 4 t + j of the 16 x 64
    tile (kt, nt) is lane 4 g + t's A fragment for columns 16 j + g (+ 8)."""
    q = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(1, layout))[:, None]
    c = gl.arange(0, BLOCK_K // 4, gl.SliceLayout(0, layout))[None, :]
    n_tile = _marlin_n_tile(q // 32, N, BLOCK_N, SWIGLU)
    return (c // 4) * (2 * N) + n_tile * 128 + 16 * (q % 8) + 4 * (c % 4) + (q // 8) % 4


@gluon.jit
def _scale_offsets(
    N,
    layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SWIGLU: gl.constexpr,
):
    """Int32 offsets of one k step's scale words, staged as [q, kt]. The scale
    bytes of rows g and g + 8 of block j sit at 8 g + 4 (j >> 1) + (j & 1) and
    2 bytes later in the n-tile's 64; this is the aligned word holding them."""
    q = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(1, layout))[:, None]
    kt = gl.arange(0, BLOCK_K // 16, gl.SliceLayout(0, layout))[None, :]
    n_tile = _marlin_n_tile(q // 32, N, BLOCK_N, SWIGLU)
    return (kt * N + n_tile * 64 + 8 * (q % 8) + 4 * ((q // 8) % 4 // 2)) // 4


@gluon.jit
def _num_tiles(num_padded_routes_ptr, N, BLOCK_T: gl.constexpr, BLOCK_N: gl.constexpr):
    num_pid_t = gl.cdiv(gl.load(num_padded_routes_ptr), BLOCK_T)
    num_pid_n = N // BLOCK_N
    return num_pid_t, num_pid_n, num_pid_t * num_pid_n


@gluon.jit
def _load_partition(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    sorted_route_ids_ptr,
    block_expert_ids_ptr,
    num_padded_routes_ptr,
    tile_counter_ptr,
    N,
    K,
    num_routes,
    stride_am,
    x_smem,
    w_smem,
    s_smem,
    tile_smem,
    ready_bars,
    empty_bars,
    ROUTES_PER_A_ROW: gl.constexpr,
    BLOCK_T: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    GROUP_T: gl.constexpr,
    SWIGLU: gl.constexpr,
):
    """Producer warps: claim tiles and cp.async each k step's activations, weight
    words and scale words into the ring; every producer thread arrives on the
    slot's ready barrier once its own copies have landed."""
    x_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [4, 8], [gl.num_warps(), 1], [1, 0]
    )
    w_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [8, 4], [gl.num_warps(), 1], [1, 0]
    )
    word_offs = _word_offsets(N, w_layout, BLOCK_N, BLOCK_K, SWIGLU)
    scale_offs = _scale_offsets(N, w_layout, BLOCK_N, BLOCK_K, SWIGLU)
    cta_tiles: gl.constexpr = BLOCK_N // 128 if SWIGLU else BLOCK_N // 64
    words_per_step = (BLOCK_K // 16) * 2 * N
    scale_words_per_step = (BLOCK_K // 16) * N // 4
    offs_t = gl.arange(0, BLOCK_T, gl.SliceLayout(1, x_layout))
    offs_k = gl.arange(0, BLOCK_K, gl.SliceLayout(0, x_layout))

    num_pid_t, num_pid_n, num_tiles = _num_tiles(
        num_padded_routes_ptr, N, BLOCK_T, BLOCK_N
    )
    num_k_steps = K // BLOCK_K
    step = 0
    # Tiles are claimed from a counter shared by all programs, not dealt out by a
    # fixed stride: a tile costs less the narrower the consumers can run it, and
    # a program that drew cheap tiles moves on to the next unclaimed one. Which
    # program runs a tile does not change what the tile writes.
    tile = gl.atomic_add(tile_counter_ptr, 1)
    while tile < num_tiles:
        pid_t, pid_n = _tile_coords(tile, num_pid_t, num_pid_n, GROUP_T)
        expert = gl.load(block_expert_ids_ptr + pid_t).to(gl.int64)
        block_routes_ptr = sorted_route_ids_ptr + pid_t * BLOCK_T
        routes = gl.load(block_routes_ptr + offs_t)
        # A block's live routes come first and its padding (ids >= num_routes)
        # last, so one probe per width tells whether the rest is padding.
        width = gl.where(
            gl.load(block_routes_ptr + BLOCK_T // 4) >= num_routes,
            BLOCK_T // 4,
            gl.where(
                gl.load(block_routes_ptr + BLOCK_T // 2) >= num_routes,
                BLOCK_T // 2,
                BLOCK_T,
            ),
        )
        # 32-bit offsets from per-tile base pointers keep the producer's few
        # registers free: activation rows stay below 2**31 elements.
        x_offs = (routes // ROUTES_PER_A_ROW)[:, None] * stride_am + offs_k[None, :]
        x_mask = (routes < num_routes)[:, None]
        w_base = b_ptr + expert * (K // 16) * (2 * N) + pid_n * cta_tiles * 128
        s_base = (b_scale_ptr + expert * (K // 16) * N + pid_n * cta_tiles * 64).to(
            gl.pointer_type(gl.int32), bitcast=True
        )
        # The consumers read the tile with the slot of its first k step. That
        # slot is free once they have read the last tile passed with it, and
        # the k loop's own wait on it then returns at once.
        slot = step % STAGES
        mbarrier.wait(empty_bars.index(slot), ((step // STAGES) & 1) ^ 1)
        _pass_tile(tile_smem.index(slot), tile, width)
        next_tile = tile
        for ks in range(num_k_steps):
            slot = step % STAGES
            mbarrier.wait(empty_bars.index(slot), ((step // STAGES) & 1) ^ 1)
            if ks == num_k_steps // 2:
                # The next tile has to be known by the end of this one. It is
                # claimed mid-tile, not in front of a tile's first copies.
                next_tile = gl.atomic_add(tile_counter_ptr, 1)
            async_copy.async_load(
                x_smem.index(slot), a_ptr + ks * BLOCK_K + x_offs, mask=x_mask
            )
            async_copy.async_load(
                w_smem.index(slot), w_base + ks * words_per_step + word_offs
            )
            async_copy.async_load(
                s_smem.index(slot), s_base + ks * scale_words_per_step + scale_offs
            )
            async_copy.mbarrier_arrive(ready_bars.index(slot), increment_count=False)
            step += 1
        tile = next_tile
    # No tile is left: passing that count with the next slot stops the consumers.
    slot = step % STAGES
    mbarrier.wait(empty_bars.index(slot), ((step // STAGES) & 1) ^ 1)
    _pass_tile(tile_smem.index(slot), tile, BLOCK_T)
    async_copy.mbarrier_arrive(ready_bars.index(slot), increment_count=False)


@gluon.jit
def _pass_tile(slot_smem, tile, width):
    """Producer: store a tile and its wgmma width for the consumers, before
    arriving on the barrier of the ring slot that holds the tile's first k step."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    slot_smem.slice(0, 1).store(gl.full([1], tile, gl.int32, layout))
    slot_smem.slice(1, 1).store(gl.full([1], width, gl.int32, layout))


@gluon.jit
def _take_tile(tile_smem, ready_bars, step, STAGES: gl.constexpr):
    """Consumers: wait for the ring slot of k step `step`, the first of a tile,
    and read the tile and width the producer passed with it."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    slot = step % STAGES
    mbarrier.wait(ready_bars.index(slot), (step // STAGES) & 1)
    slot_smem = tile_smem.index(slot)
    # Reducing a one-element load gives its value as a scalar.
    tile = gl.max(slot_smem.slice(0, 1).load(layout), axis=0)
    width = gl.max(slot_smem.slice(1, 1).load(layout), axis=0)
    return tile, width


@gluon.jit
def _mma_tile(
    c_ptr,
    global_scale_ptr,
    sorted_route_ids_ptr,
    expert,
    pid_t,
    pid_n,
    step,
    K,
    num_routes,
    stride_cm,
    x_smem,
    w_smem,
    s_smem,
    ready_bars,
    empty_bars,
    WIDTH: gl.constexpr,
    BLOCK_T: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    SWIGLU: gl.constexpr,
):
    """One tile whose live routes are its first WIDTH: decode the staged words
    into wgmma A fragments, run wgmmas WIDTH routes wide, and write the epilogue.
    The tile's first ring slot is ready on entry; returns the k step after the
    tile. Each output's k order does not depend on WIDTH."""
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[gl.num_warps(), 1], instr_shape=[16, WIDTH, 16]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=2
    )
    # One word per thread per 16-deep k slice: warp w takes the 16 columns of
    # Marlin block j = w % 4 of n-tile w // 4 (plus num_warps // 4 per repeat),
    # lane 4 g + t takes word 16 g + 4 t + j.
    word_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [8, 4], [gl.num_warps(), 1], [1, 0]
    )
    scale_layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_K // 16, 1], [8, 1, 4], [gl.num_warps(), 1, 1], [2, 1, 0]
    )
    out_layout: gl.constexpr = gl.BlockedLayout(
        [8, 1], [16, 2], [1, gl.num_warps()], [0, 1]
    )
    act_layout: gl.constexpr = gl.BlockedLayout(
        [8, 1], [8, 4], [1, gl.num_warps()], [0, 1]
    )
    swiglu_layout: gl.constexpr = gl.BlockedLayout(
        [8, 1, 2], [8, 4, 1], [1, gl.num_warps(), 1], [2, 0, 1]
    )
    # Shifting a scale word left by 8 for even j puts its two bytes in bits 8..15
    # and 24..31, where the decode reads them.
    q = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(1, word_layout))[:, None]
    scale_shift = 8 - 8 * ((q // 8) % 4 % 2)
    offs_on = gl.arange(0, BLOCK_N, gl.SliceLayout(1, out_layout))
    offs_ot = gl.arange(0, WIDTH, gl.SliceLayout(0, out_layout))
    offs_an = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(1, act_layout))
    offs_at = gl.arange(0, WIDTH, gl.SliceLayout(0, act_layout))
    num_k_steps = K // BLOCK_K

    # Step ks + 1 is decoded while step ks's wgmma runs; each step's fragments
    # stay live until its wgmma has completed, and only then is its slot
    # released to the producer.
    acc = gl.zeros([BLOCK_N, WIDTH], gl.float32, mma_layout)
    slot = step % STAGES
    frag = _decode_stage(
        w_smem.index(slot),
        s_smem.index(slot),
        scale_shift,
        word_layout,
        scale_layout,
        BLOCK_N,
        BLOCK_K,
        a_layout,
    )
    for ks in range(num_k_steps):
        # Order the producer's cp.async writes before the async-proxy reads.
        fence_async_shared()
        x_tile = x_smem.index(slot).slice(0, WIDTH, dim=0).permute((1, 0))
        acc = warpgroup_mma(frag, x_tile, acc, is_async=True)
        next_slot = (step + 1) % STAGES
        if ks + 1 < num_k_steps:
            mbarrier.wait(ready_bars.index(next_slot), ((step + 1) // STAGES) & 1)
            frag_next = _decode_stage(
                w_smem.index(next_slot),
                s_smem.index(next_slot),
                scale_shift,
                word_layout,
                scale_layout,
                BLOCK_N,
                BLOCK_K,
                a_layout,
            )
        else:
            frag_next = frag
        acc, frag, x_tile = warpgroup_mma_wait(
            num_outstanding=0, deps=[acc, frag, x_tile]
        )
        # Every consumer thread arrives (the barrier counts all of them), so
        # the slot is released only after both warpgroups' wgmmas are done.
        async_copy.mbarrier_arrive(empty_bars.index(slot), increment_count=False)
        frag = frag_next
        slot = next_slot
        step += 1

    # Marlin's epilogue: round the FP32 sum to BF16, then a BF16 multiply by
    # the expert's global scale (which carries the 2**119 the operand lacks).
    global_scale = gl.load(global_scale_ptr + expert)
    out = acc.to(gl.bfloat16) * global_scale
    if SWIGLU:
        # Gate and up of one column meet in a thread; only the activation is stored.
        halves = out.reshape([2, BLOCK_N // 2, WIDTH]).permute((1, 2, 0))
        gate, up = gl.split(gl.convert_layout(halves, swiglu_layout))
        act = gl.convert_layout(_silu_and_mul(gate, up), act_layout)
        act_routes = gl.load(sorted_route_ids_ptr + pid_t * BLOCK_T + offs_at)
        c_ptrs = (
            c_ptr
            + act_routes.to(gl.int64)[None, :] * stride_cm
            + (pid_n * (BLOCK_N // 2) + offs_an)[:, None]
        )
        gl.store(c_ptrs, act, mask=(act_routes < num_routes)[None, :])
    else:
        out_routes = gl.load(sorted_route_ids_ptr + pid_t * BLOCK_T + offs_ot)
        c_ptrs = (
            c_ptr
            + out_routes.to(gl.int64)[None, :] * stride_cm
            + (pid_n * BLOCK_N + offs_on)[:, None]
        )
        gl.store(
            c_ptrs,
            gl.convert_layout(out, out_layout),
            mask=(out_routes < num_routes)[None, :],
        )
    return step


@gluon.jit
def _mma_partition(
    c_ptr,
    global_scale_ptr,
    sorted_route_ids_ptr,
    block_expert_ids_ptr,
    num_padded_routes_ptr,
    N,
    K,
    num_routes,
    stride_cm,
    x_smem,
    w_smem,
    s_smem,
    tile_smem,
    ready_bars,
    empty_bars,
    BLOCK_T: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    GROUP_T: gl.constexpr,
    SWIGLU: gl.constexpr,
):
    """Consumer warpgroups: take the tiles the producer passes and run each with
    wgmmas of the width that came with it."""
    num_pid_t, num_pid_n, num_tiles = _num_tiles(
        num_padded_routes_ptr, N, BLOCK_T, BLOCK_N
    )
    step = 0
    tile, width = _take_tile(tile_smem, ready_bars, step, STAGES)
    while tile < num_tiles:
        pid_t, pid_n = _tile_coords(tile, num_pid_t, num_pid_n, GROUP_T)
        expert = gl.load(block_expert_ids_ptr + pid_t).to(gl.int64)
        tile_args = (
            c_ptr,
            global_scale_ptr,
            sorted_route_ids_ptr,
            expert,
            pid_t,
            pid_n,
            step,
            K,
            num_routes,
            stride_cm,
            x_smem,
            w_smem,
            s_smem,
            ready_bars,
            empty_bars,
        )
        if width == BLOCK_T // 4:
            step = _mma_tile(
                *tile_args, BLOCK_T // 4, BLOCK_T, BLOCK_N, BLOCK_K, STAGES, SWIGLU
            )
        elif width == BLOCK_T // 2:
            step = _mma_tile(
                *tile_args, BLOCK_T // 2, BLOCK_T, BLOCK_N, BLOCK_K, STAGES, SWIGLU
            )
        else:
            step = _mma_tile(
                *tile_args, BLOCK_T, BLOCK_T, BLOCK_N, BLOCK_K, STAGES, SWIGLU
            )
        tile, width = _take_tile(tile_smem, ready_bars, step, STAGES)


# The route count (8 T) only bounds masks; specializing it on divisibility by 16
# would compile a second variant for odd T in the middle of serving.
@gluon.jit(do_not_specialize=["num_routes"])
def _nvfp4_marlin_moe_gemm_kernel(
    a_ptr,
    c_ptr,
    b_ptr,
    b_scale_ptr,
    global_scale_ptr,
    sorted_route_ids_ptr,
    block_expert_ids_ptr,
    num_padded_routes_ptr,
    tile_counter_ptr,
    N,
    K,
    num_routes,
    stride_am,
    stride_cm,
    ROUTES_PER_A_ROW: gl.constexpr,
    BLOCK_T: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    GROUP_T: gl.constexpr,
    SWIGLU: gl.constexpr,
    PRODUCER_WARPS: gl.constexpr,
    PRODUCER_REGS: gl.constexpr,
):
    gl.static_assert(BLOCK_N % (16 * gl.num_warps()) == 0)
    gl.static_assert(not SWIGLU or BLOCK_N % 128 == 0)
    # A quarter of a tile is a wgmma width.
    gl.static_assert(BLOCK_T % 32 == 0)
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [STAGES, BLOCK_T, BLOCK_K],
        gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
    )
    # Words are staged as [q, c]; swizzling 4-word groups by (q // 2) % 4 makes
    # each warp's reads of one k slice hit 32 distinct banks.
    w_smem = gl.allocate_shared_memory(
        gl.int32,
        [STAGES, BLOCK_N // 2, BLOCK_K // 4],
        gl.SwizzledSharedLayout(vec=4, per_phase=2, max_phase=4, order=[1, 0]),
    )
    # Scale words are staged once per (q, kt) and read as one 16 B vector per row.
    s_smem = gl.allocate_shared_memory(
        gl.int32,
        [STAGES, BLOCK_N // 2, BLOCK_K // 16],
        gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0]),
    )
    # Per ring slot, the tile whose first k step the slot holds and its width.
    tile_smem = gl.allocate_shared_memory(
        gl.int32,
        [STAGES, 2],
        gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
    )
    ready_bars = gl.allocate_shared_memory(
        gl.int64, [STAGES, 1], mbarrier.MBarrierLayout()
    )
    empty_bars = gl.allocate_shared_memory(
        gl.int64, [STAGES, 1], mbarrier.MBarrierLayout()
    )
    for i in gl.static_range(STAGES):
        # One arrival per thread of the producing / consuming partition.
        mbarrier.init(ready_bars.index(i), count=32 * PRODUCER_WARPS)
        mbarrier.init(empty_bars.index(i), count=32 * gl.num_warps())

    gl.warp_specialize(
        [
            (
                _mma_partition,
                (
                    c_ptr,
                    global_scale_ptr,
                    sorted_route_ids_ptr,
                    block_expert_ids_ptr,
                    num_padded_routes_ptr,
                    N,
                    K,
                    num_routes,
                    stride_cm,
                    x_smem,
                    w_smem,
                    s_smem,
                    tile_smem,
                    ready_bars,
                    empty_bars,
                    BLOCK_T,
                    BLOCK_N,
                    BLOCK_K,
                    STAGES,
                    GROUP_T,
                    SWIGLU,
                ),
            ),
            (
                _load_partition,
                (
                    a_ptr,
                    b_ptr,
                    b_scale_ptr,
                    sorted_route_ids_ptr,
                    block_expert_ids_ptr,
                    num_padded_routes_ptr,
                    tile_counter_ptr,
                    N,
                    K,
                    num_routes,
                    stride_am,
                    x_smem,
                    w_smem,
                    s_smem,
                    tile_smem,
                    ready_bars,
                    empty_bars,
                    ROUTES_PER_A_ROW,
                    BLOCK_T,
                    BLOCK_N,
                    BLOCK_K,
                    STAGES,
                    GROUP_T,
                    SWIGLU,
                ),
            ),
        ],
        [PRODUCER_WARPS],
        [PRODUCER_REGS],
    )


def nvfp4_marlin_grouped_gemm(
    a: torch.Tensor,
    out: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_route_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded_routes: torch.Tensor,
    *,
    routes_per_a_row: int,
    num_routes: int,
    block_t: int,
    block_k: int = 64,
    stages: int = 4,
    group_t: int = 8,
    swiglu: bool = False,
) -> torch.Tensor:
    """out[route] = bf16(bf16(a[route // routes_per_a_row] @ W[e]) * global_scale[e])
    for every route in the aligned blocks, e being the block's expert.

    The tables have the layout of ``moe_align_block_size(..., block_size=block_t,
    ignore_invalid_expert=True)``: every block below ``num_padded_routes[0]``
    is one local expert's, its live routes first and its padding (ids >=
    ``num_routes``) last. The kernel relies on that order: a tile's width is
    picked from where its padding starts, and a route behind padding would not
    be computed. ``a`` is [rows, K] and ``out`` [num_routes, N] BF16; rows of
    ``out`` outside the blocks are left untouched. With ``swiglu``, W is
    w13 (gate rows, then up rows) and ``out`` is [num_routes, N / 2] holding
    silu(gate) * up, rounded as ``silu_and_mul`` rounds it. The grid is one
    persistent program per SM; the programs read the tile count on the device
    and claim tiles from a counter there, so the launch is CUDA-graph capturable.
    """
    # Two consumer warpgroups of 64 weight rows each, one producer warpgroup
    # whose 72 registers hold its addressing without spills.
    block_n, num_warps, producer_warps, producer_regs = 128, 8, 4, 72
    size_k = a.shape[1]
    size_n = b_q_weight.shape[2] // 2
    assert a.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert a.stride(1) == 1 and out.stride(1) == 1
    assert b_q_weight.shape[1] == size_k // 16
    assert out.shape[1] == (size_n // 2 if swiglu else size_n)
    assert size_n % block_n == 0 and size_k % block_k == 0
    # A tile's k loop is where the producer claims its next tile.
    assert size_k > 0
    num_programs = torch.cuda.get_device_properties(a.device).multi_processor_count
    # The next unclaimed tile; the programs advance it on the device.
    tile_counter = torch.zeros(1, dtype=torch.int32, device=a.device)
    _nvfp4_marlin_moe_gemm_kernel[(num_programs,)](
        a,
        out,
        b_q_weight,
        b_scales.view(torch.uint8),
        global_scale,
        sorted_route_ids,
        block_expert_ids,
        num_padded_routes,
        tile_counter,
        size_n,
        size_k,
        num_routes,
        a.stride(0),
        out.stride(0),
        ROUTES_PER_A_ROW=routes_per_a_row,
        BLOCK_T=block_t,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        STAGES=stages,
        GROUP_T=group_t,
        SWIGLU=swiglu,
        PRODUCER_WARPS=producer_warps,
        PRODUCER_REGS=producer_regs,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# Decode and verify sizes: a few routes per expert.
#
# At a few routes per expert the GEMMs stream the touched experts' weights once
# and are bound by the operand decode and by HBM, not by the MMAs. Each warp
# owns one Marlin n-tile over a slice of K: lane 4 g + t loads its four words
# of a 16 x 64 tile, contiguous in Marlin's layout, as one vector and its
# block-scale bytes as another, decodes them with the same bit operations as
# above and runs mma.sync m16n8k16 with the routes as the n side. The warps of
# a CTA split K; their FP32 partials are summed in a fixed order through shared
# memory before the same epilogue: deterministic, and no atomics touch values.
# ---------------------------------------------------------------------------

# The block-scale decode of _DECODE_ASM for both byte pairs of a scale word:
# $1 for odd j (bytes 1 and 3), $0 for even j (bytes 0 and 2, i.e. the word
# shifted left by 8 first). Each result holds rows g and g + 8 in its halves.
_SCALE_PAIR_ASM = gl.constexpr("""
{
.reg .b32 x, y;
and.b32 x, $2, 0x7F007F00;
shr.u32 x, x, 4;
and.b32 y, $2, 0x80008000;
shr.u32 y, y, 1;
or.b32 $1, x, y;
shl.b32 x, $2, 4;
and.b32 x, x, 0x07F007F0;
shl.b32 y, $2, 7;
and.b32 y, y, 0x40004000;
or.b32 $0, x, y;
}
""")


def _decode_mma_asm(route_tiles: int) -> str:
    """PTX that decodes two words (k slices 0 and 1 of a step) of one j and runs
    their m16n8k16 MMAs over route_tiles tiles of 8 routes.

    Operands, p = 4 * route_tiles elements each: $0.. the accumulators (route
    tile i at 4 i); the words at $p and $p + p / 2; their prepared scales at $2p
    and $2p + p / 2; the B registers of route tile i, slice k, half h at
    $3p + 4 i + 2 k + h; the incoming accumulators at $4p.

    Fragment register r holds nibble (0, 2, 1, 3)[r] of each 16-bit half with
    its sign in bit 15 and its magnitude in bits 6..8, as _DECODE_ASM builds it.
    Here a nibble isolated in bits 4m..4m+3 is copied to both places by one
    multiply by 2**(12 - 4m) + 2**(6 - 4m) and the two fields are kept by one
    mask: the same bits in fewer instructions. The scale halves are broadcast
    with half-word moves, which become operand selectors of the multiply.
    """
    p = 4 * route_tiles
    lines = ["{", ".reg .b32 x, y, s0, s1, a0, a1, a2, a3;", ".reg .b16 lo, hi;"]
    for k in range(2):
        w = f"${p + k * p // 2}"
        s = f"${2 * p + k * p // 2}"
        lines += [
            f"mov.b32 {{lo, hi}}, {s};",
            "mov.b32 s0, {lo, lo};",
            "mov.b32 s1, {hi, hi};",
            f"and.b32 x, {w}, 0x000F000F;",
            "mul.lo.u32 x, x, 0x1040;",
            "and.b32 x, x, 0x81C081C0;",
            "mul.rn.bf16x2 a0, x, s0;",
            f"shr.u32 x, {w}, 8;",
            "and.b32 x, x, 0x000F000F;",
            "mul.lo.u32 x, x, 0x1040;",
            "and.b32 x, x, 0x81C081C0;",
            "mul.rn.bf16x2 a1, x, s1;",
            f"and.b32 x, {w}, 0x00F000F0;",
            "mul.lo.u32 x, x, 0x104;",
            "and.b32 x, x, 0x81C081C0;",
            "mul.rn.bf16x2 a2, x, s0;",
            f"and.b32 y, {w}, 0x70007000;",
            "shr.u32 y, y, 6;",
            f"and.b32 x, {w}, 0x80008000;",
            "or.b32 x, x, y;",
            "mul.rn.bf16x2 a3, x, s1;",
        ]
        for i in range(route_tiles):
            d = ", ".join(f"${4 * i + r}" for r in range(4))
            c = d if k else ", ".join(f"${4 * p + 4 * i + r}" for r in range(4))
            b = f"${3 * p + 4 * i + 2 * k}, ${3 * p + 4 * i + 2 * k + 1}"
            lines.append(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                f"{{{d}}}, {{a0, a1, a2, a3}}, {{{b}}}, {{{c}}};"
            )
    lines.append("}")
    return "\n".join(lines)


_DECODE_MMA_ASM_8 = gl.constexpr(_decode_mma_asm(1))
_DECODE_MMA_ASM_16 = gl.constexpr(_decode_mma_asm(2))
_DECODE_MMA_CONSTRAINTS_8 = gl.constexpr(",".join(["=f"] * 4 + ["r"] * 12 + ["f"] * 4))
_DECODE_MMA_CONSTRAINTS_16 = gl.constexpr(",".join(["=f"] * 8 + ["r"] * 24 + ["f"] * 8))


@gluon.jit
def _pdl_wait():
    """Wait for the previous kernel in the stream (programmatic dependent launch)."""
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1
    )


@gluon.jit
def _pdl_launch_dependents():
    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _wait_flag(ptr, target):
    """Spin until the counter at ptr reaches target (acquire)."""
    while gl.atomic_add(ptr, 0, sem="acquire", scope="gpu") < target:
        pass


# The decode GEMMs' routing tables and zeroed block flags in one launch, where a
# fill and moe_align_block_size take two or three: a counting sort of the routes
# by local expert through shared memory, each expert padded to whole blocks.
@gluon.jit(do_not_specialize=["topk_ids_ptr", "num_routes", "num_experts", "num_flags"])
def _nvfp4_marlin_moe_decode_align_kernel(
    topk_ids_ptr,
    sorted_route_ids_ptr,
    block_expert_ids_ptr,
    num_padded_routes_ptr,
    flags_ptr,
    num_routes,
    num_experts,
    num_flags,
    BLOCK_T: gl.constexpr,
    EXPERT_BINS: gl.constexpr,
):
    NT: gl.constexpr = 32 * gl.num_warps()
    # Routes a thread takes per pass over the ids; arbitrary, not tuned.
    VEC: gl.constexpr = 4
    gl.static_assert(EXPERT_BINS <= NT)
    # Thread e keeps expert e's slots and reads every expert's count to place them.
    bins_layout: gl.constexpr = gl.BlockedLayout(
        [EXPERT_BINS, 1], [1, 32], [1, gl.num_warps()], [0, 1]
    )
    all_layout: gl.constexpr = gl.SliceLayout(1, bins_layout)
    own_layout: gl.constexpr = gl.SliceLayout(0, bins_layout)
    route_layout: gl.constexpr = gl.BlockedLayout([VEC], [32], [gl.num_warps()], [0])
    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[0]
    )

    # The first GEMM waits for this kernel before it reads a table or counts
    # into a flag, so its CTAs can become resident while the tables are built.
    _pdl_launch_dependents()

    offs = gl.arange(0, NT * VEC, route_layout)
    for i in range(0, num_flags, NT * VEC):
        gl.store(
            flags_ptr + i + offs,
            gl.zeros([NT * VEC], gl.int32, route_layout),
            mask=i + offs < num_flags,
        )

    counts = gl.allocate_shared_memory(gl.int32, [NT], smem_layout)
    cursors = gl.allocate_shared_memory(gl.int32, [NT], smem_layout)
    counts.store(gl.zeros([NT], gl.int32, own_layout))
    # The scatter atomics are relaxed; barriers order them against the plain
    # shared-memory stores before them and loads after them.
    gl.barrier()
    one = gl.full([NT * VEC], 1, gl.int32, route_layout)
    for i in range(0, num_routes, NT * VEC):
        routes = i + offs
        ids = gl.load(topk_ids_ptr + routes, mask=routes < num_routes, other=-1)
        # Routes to other ranks' experts (negative ids) get no slot.
        counts.atomic_scatter_add(one, ids, 0, mask=(ids >= 0) & (ids < num_experts))
    gl.barrier()

    expert = gl.arange(0, NT, own_layout)
    count = counts.load(own_layout)
    padded = (count + (BLOCK_T - 1)) // BLOCK_T * BLOCK_T
    all_padded = counts.slice(0, EXPERT_BINS).load(all_layout)
    all_padded = (all_padded + (BLOCK_T - 1)) // BLOCK_T * BLOCK_T
    all_experts = gl.arange(0, EXPERT_BINS, all_layout)
    start = gl.sum(
        gl.where(all_experts[:, None] < expert[None, :], all_padded[:, None], 0),
        axis=0,
    )
    gl.store(num_padded_routes_ptr, gl.sum(all_padded, axis=0))
    cursors.store(start)
    gl.barrier()

    for i in range(0, num_routes, NT * VEC):
        routes = i + offs
        ids = gl.load(topk_ids_ptr + routes, mask=routes < num_routes, other=-1)
        local = (ids >= 0) & (ids < num_experts)
        slot = cursors.atomic_scatter_add(one, ids, 0, mask=local)
        gl.store(sorted_route_ids_ptr + slot, routes, mask=local)
        # An expert's slots fill from its first, so every block's first slot
        # takes a route, and that route names the block's expert.
        gl.store(
            block_expert_ids_ptr + slot // BLOCK_T,
            ids,
            mask=local & (slot % BLOCK_T == 0),
        )
    # Padding slots hold num_routes, which the GEMMs mask out.
    sentinel = gl.full([NT], num_routes, gl.int32, own_layout)
    for j in gl.static_range(1, BLOCK_T):
        slot = start + padded - j
        gl.store(sorted_route_ids_ptr + slot, sentinel, mask=slot >= start + count)


_DECODE_ALIGN_NUM_WARPS = 8
# The alignment kernel gives each local expert a thread of its one CTA.
_DECODE_ALIGN_MAX_EXPERTS = 32 * _DECODE_ALIGN_NUM_WARPS
# That CTA sorts every route; moe_align_block_size's sort kernel has one per 256.
# Measured on H200 against a fill and moe_align_block_size (CUDA-graph replay, 32
# to 256 experts, all or an eighth of the routes local): faster up to experts *
# routes = 2**17, and about even at 2**18 when every route is local.
_DECODE_ALIGN_MAX_EXPERT_ROUTES = 1 << 17
# Gluon gained the shared-memory scatter atomics the kernel sorts with in Triton 3.8.
_HAS_SHARED_SCATTER_ADD = hasattr(gl.shared_memory_descriptor, "atomic_scatter_add")


def nvfp4_marlin_grouped_gemm_decode_align_supported(
    num_experts: int, num_routes: int
) -> bool:
    """Whether ``nvfp4_marlin_grouped_gemm_decode_align`` should build a decode
    call's tables: its kernel compiles on this Triton, and the call is within the
    sizes at which it is faster than ``moe_align_block_size``."""
    return (
        _HAS_SHARED_SCATTER_ADD
        and num_experts <= _DECODE_ALIGN_MAX_EXPERTS
        # Fewer experts than the 32 measured keep the 32-expert route bound.
        and max(num_experts, 32) * num_routes <= _DECODE_ALIGN_MAX_EXPERT_ROUTES
    )


def nvfp4_marlin_grouped_gemm_decode_align(
    local_topk_ids: torch.Tensor, num_experts: int, block_t: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Routing tables and zeroed block flags for the two chained calls of
    ``nvfp4_marlin_grouped_gemm_decode``, in one launch.

    ``local_topk_ids`` holds int32 local expert ids in [0, num_experts); routes
    with any other id (negative: an expert of another rank) are dropped.
    Returns ``(sorted_route_ids, block_expert_ids, num_padded_routes,
    block_flags)`` with the layout of ``moe_align_block_size(...,
    ignore_invalid_expert=True)``: the experts in ascending order, each one's
    routes padded with ``num_routes`` to a multiple of ``block_t``. The order
    of an expert's routes is unspecified, and entries past
    ``num_padded_routes[0]`` are left unwritten.

    The kernel triggers its dependent launch on entry, so that the SwiGLU GEMM
    given these flags, when it is the next launch on the stream, can launch
    while the tables are built. A kernel chained to this one by programmatic
    dependent launch has to wait for it before reading them, as that GEMM does.
    """
    assert local_topk_ids.dtype == torch.int32 and local_topk_ids.is_contiguous()
    assert block_t in (8, 16)
    assert num_experts <= _DECODE_ALIGN_MAX_EXPERTS
    num_routes = local_topk_ids.numel()
    # Every block holds a route, and each expert has at most one partial block.
    max_blocks = num_routes // block_t + num_experts
    device = local_topk_ids.device
    sorted_route_ids = torch.empty(
        max_blocks * block_t, dtype=torch.int32, device=device
    )
    block_expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
    num_padded_routes = torch.empty(1, dtype=torch.int32, device=device)
    block_flags = torch.empty(max_blocks, dtype=torch.int32, device=device)
    _nvfp4_marlin_moe_decode_align_kernel[(1,)](
        local_topk_ids,
        sorted_route_ids,
        block_expert_ids,
        num_padded_routes,
        block_flags,
        num_routes,
        num_experts,
        max_blocks,
        BLOCK_T=block_t,
        # Gluon tensor extents are powers of two.
        EXPERT_BINS=1 << max(num_experts - 1, 0).bit_length(),
        num_warps=_DECODE_ALIGN_NUM_WARPS,
    )
    return sorted_route_ids, block_expert_ids, num_padded_routes, block_flags


@gluon.jit
def _spread_words(x, NW: gl.constexpr, P: gl.constexpr, layout: gl.constexpr):
    """[NW, 32, 2 (k slice), 4 (j)] per-word values -> [NW, 32, 4, P], slice k
    at element k * P / 2 of each j (no data movement)."""
    x = x.permute((0, 1, 3, 2))
    x = gl.join(x, x).reshape([NW, 32, 4, 4])
    if P == 8:
        x = gl.join(x, x).reshape([NW, 32, 4, 8])
    return gl.convert_layout(x, layout)


@gluon.jit
def _decode_mma_step(
    words,
    scale_words,
    acts,
    acc,
    NW: gl.constexpr,
    P: gl.constexpr,
    layout: gl.constexpr,
):
    """One k step (two 16-deep slices) of a warp's words, scale words and B
    registers into its [NW, 32, 4, P] accumulators."""
    s_even, s_odd = gl.inline_asm_elementwise(
        _SCALE_PAIR_ASM,
        "=r,=r,r",
        [scale_words],
        dtype=(gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    # Scale word i serves j = 2 i (even) and 2 i + 1 (odd).
    scales = gl.join(s_even, s_odd).reshape([NW, 32, 2, 4])
    b = gl.convert_layout(acts.reshape([NW, 32, P]), gl.SliceLayout(2, layout))
    b = gl.expand_dims(b, 2).broadcast_to([NW, 32, 4, P])
    args = [
        _spread_words(words, NW, P, layout),
        _spread_words(scales, NW, P, layout),
        b,
        acc,
    ]
    if P == 4:
        return gl.inline_asm_elementwise(
            _DECODE_MMA_ASM_8,
            _DECODE_MMA_CONSTRAINTS_8,
            args,
            dtype=gl.float32,
            is_pure=True,
            pack=P,
        )
    else:
        return gl.inline_asm_elementwise(
            _DECODE_MMA_ASM_16,
            _DECODE_MMA_CONSTRAINTS_16,
            args,
            dtype=gl.float32,
            is_pure=True,
            pack=P,
        )


@gluon.jit
def _decode_tile(
    tile,
    a_ptr,
    b_ptr,
    s_ptr,
    global_scale_ptr,
    sorted_route_ids_ptr,
    block_expert_ids_ptr,
    num_routes,
    stride_am,
    route_idx,
    out_idx,
    N: gl.constexpr,
    K: gl.constexpr,
    ROUTES_PER_A_ROW: gl.constexpr,
    BLOCK_T: gl.constexpr,
    NUM_PID_N: gl.constexpr,
):
    """Everything a tile (route block pid_t, n-tile pid_n) needs from the
    routing tables, loaded a tile ahead: base pointers, B rows, the global
    scale and the epilogue's routes."""
    pid_t = tile // NUM_PID_N
    pid_n = tile % NUM_PID_N
    expert = gl.load(block_expert_ids_ptr + pid_t)
    w_base = b_ptr + expert.to(gl.int64) * (K // 16 * 2 * N) + pid_n * 128
    s_base = s_ptr + expert.to(gl.int64) * (K // 16 * N // 4) + pid_n * 16
    routes = gl.load(sorted_route_ids_ptr + pid_t * BLOCK_T + route_idx)
    a_rows = a_ptr + (routes // ROUTES_PER_A_ROW).to(gl.int64) * (stride_am // 2)
    a_mask = (routes < num_routes) & (routes >= 0)
    global_scale = gl.load(global_scale_ptr + expert)
    out_routes = gl.load(sorted_route_ids_ptr + pid_t * BLOCK_T + out_idx)
    return w_base, s_base, a_rows, a_mask, global_scale, out_routes


@gluon.jit
def _decode_load_weights(
    w_base, s_base, step, w_offs, s_offs, KT: gl.constexpr, N: gl.constexpr
):
    words = gl.load(w_base + step * (KT * 2 * N) + w_offs)
    scale_words = gl.load(s_base + step * (KT * N // 4) + s_offs)
    return words, scale_words


@gluon.jit
def _decode_load_acts(a_rows, a_mask, step, a_offs, KT: gl.constexpr):
    return gl.load(a_rows + step * (KT * 8) + a_offs, mask=a_mask, other=0)


@gluon.jit
def _decode_epilogue(
    acc,
    red,
    c_ptr,
    global_scale,
    out_routes,
    pid_n,
    num_routes,
    stride_cm,
    BLOCK_T: gl.constexpr,
    KSPLIT: gl.constexpr,
    SWIGLU: gl.constexpr,
    NW: gl.constexpr,
    out_layout: gl.constexpr,
):
    # acc element (warp, lane 4 g + t, j, 4 i + 2 rh + rl) is row 16 j + 8 rh + g
    # of the warp's n-tile and route 8 i + 2 t + rl of the block.
    x = acc.reshape([NW, 8, 4, 4, BLOCK_T // 8, 2, 2])
    x = x.permute((0, 4, 2, 6, 3, 5, 1)).reshape([NW, BLOCK_T, 64])
    red.store(x)
    gl.barrier()
    # Each thread reads every K part's partial of its outputs and sums them in
    # order.
    part_layout: gl.constexpr = gl.BlockedLayout(
        [KSPLIT, 1, 1], [1, 1, 32], [1, NW // 2, 2], [2, 1, 0]
    )
    offs_r = gl.arange(0, 64, gl.SliceLayout(0, out_layout))
    mask = ((out_routes < num_routes) & (out_routes >= 0))[:, None]
    c_ptrs = (
        c_ptr
        + out_routes.to(gl.int64)[:, None] * stride_cm
        + (pid_n * 64 + offs_r)[None, :]
    )
    out = gl.sum(red.slice(0, KSPLIT).load(part_layout), axis=0)
    out = out.to(gl.bfloat16) * global_scale
    if SWIGLU:
        up = gl.sum(red.slice(KSPLIT, KSPLIT).load(part_layout), axis=0)
        out = _silu_and_mul(out, up.to(gl.bfloat16) * global_scale)
    gl.store(c_ptrs, out, mask=mask)
    # The next tile's partials reuse the buffer.
    gl.barrier()


@gluon.jit(do_not_specialize=["num_routes"])
def _nvfp4_marlin_moe_decode_kernel(
    a_ptr,
    c_ptr,
    b_ptr,
    b_scale_ptr,
    global_scale_ptr,
    sorted_route_ids_ptr,
    block_expert_ids_ptr,
    num_padded_routes_ptr,
    flags_ptr,
    num_routes,
    stride_am,
    stride_cm,
    N: gl.constexpr,
    K: gl.constexpr,
    ROUTES_PER_A_ROW: gl.constexpr,
    BLOCK_T: gl.constexpr,
    NUM_PROGRAMS: gl.constexpr,
    SWIGLU: gl.constexpr,
    PDL: gl.constexpr,
):
    NW: gl.constexpr = gl.num_warps()
    P: gl.constexpr = BLOCK_T // 2
    KT: gl.constexpr = 2
    # With SWIGLU, half the warps take a gate n-tile and half its up n-tile
    # N / 2 columns later, so the epilogue finds both in the CTA.
    N_TILES: gl.constexpr = 2 if SWIGLU else 1
    KSPLIT: gl.constexpr = NW // N_TILES
    STEPS: gl.constexpr = K // 16 // KSPLIT // KT
    gl.static_assert(STEPS % 4 == 0 and STEPS >= 8)
    NUM_PID_N: gl.constexpr = N // 2 // 64 if SWIGLU else N // 64

    w_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, KT, 4], [1, 32, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    s_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, KT, 2], [1, 32, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    a_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, BLOCK_T // 8, KT, 2], [1, 32, 1, 1, 1], [NW, 1, 1, 1, 1], [4, 3, 2, 1, 0]
    )
    acc_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4, P], [1, 32, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    out_layout: gl.constexpr = gl.SliceLayout(
        0, gl.BlockedLayout([KSPLIT, 1, 1], [1, 1, 32], [1, NW // 2, 2], [2, 1, 0])
    )

    # Warp w takes K part w % KSPLIT of n-tile w // KSPLIT (gate or up);
    # lane 4 g + t takes words 16 g + 4 t + j of each 16 x 64 tile and the
    # scale words holding its rows' bytes.
    w_l3: gl.constexpr = gl.SliceLayout(3, w_layout)
    w_w = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, w_l3)))
    w_w = w_w[:, None, None, None]
    w_l = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, w_l3)))
    w_l = w_l[None, :, None, None]
    w_k = gl.arange(0, KT, gl.SliceLayout(0, gl.SliceLayout(1, w_l3)))
    w_k = w_k[None, None, :, None]
    w_j = gl.arange(
        0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, w_layout)))
    )
    w_j = w_j[None, None, None, :]
    w_offs = (
        ((w_w % KSPLIT) * (STEPS * KT) + w_k) * (2 * N)
        + (w_w // KSPLIT) * (N // 2 // 64 * 128)
        + 16 * (w_l // 4)
        + 4 * (w_l % 4)
        + w_j
    )
    s_l3: gl.constexpr = gl.SliceLayout(3, s_layout)
    s_w = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, s_l3)))
    s_w = s_w[:, None, None, None]
    s_l = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, s_l3)))
    s_l = s_l[None, :, None, None]
    s_k = gl.arange(0, KT, gl.SliceLayout(0, gl.SliceLayout(1, s_l3)))
    s_k = s_k[None, None, :, None]
    s_i = gl.arange(
        0, 2, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, s_layout)))
    )
    s_i = s_i[None, None, None, :]
    s_offs = (
        ((s_w % KSPLIT) * (STEPS * KT) + s_k) * (N // 4)
        + (s_w // KSPLIT) * (N // 2 // 64 * 16)
        + 2 * (s_l // 4)
        + s_i
    )
    # B registers, as BF16 pairs: route 8 i + g of the block, k = 16 kt + 8 h +
    # 2 t (+1) of the warp's K part.
    a_l4: gl.constexpr = gl.SliceLayout(4, a_layout)
    a_l3: gl.constexpr = gl.SliceLayout(3, a_l4)
    a_w = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, a_l3)))
    a_w = a_w[:, None, None, None, None]
    a_l = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, a_l3)))
    a_l = a_l[None, :, None, None, None]
    a_i = gl.arange(0, BLOCK_T // 8, gl.SliceLayout(0, gl.SliceLayout(1, a_l3)))
    a_i = a_i[None, None, :, None, None]
    a_k = gl.arange(
        0, KT, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, a_l4)))
    )
    a_k = a_k[None, None, None, :, None]
    a_h = gl.arange(
        0,
        2,
        gl.SliceLayout(
            0, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, a_layout)))
        ),
    )
    a_h = a_h[None, None, None, None, :]
    a_offs = ((a_w % KSPLIT) * (STEPS * KT) + a_k) * 8 + 4 * a_h + (a_l % 4)
    route_idx = 8 * a_i + a_l // 4
    out_idx = gl.arange(0, BLOCK_T, gl.SliceLayout(1, out_layout))

    a32_ptr = a_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
    s32_ptr = b_scale_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
    # The swizzle keeps both the fragment-order stores and the row reads free of
    # bank conflicts.
    red = gl.allocate_shared_memory(
        gl.float32,
        [NW, BLOCK_T, 64],
        gl.SwizzledSharedLayout(vec=8, per_phase=2, max_phase=4, order=[2, 1, 0]),
    )

    if PDL == 1:
        # The routing tables come from the previous kernel. Every CTA waits for
        # it before letting the next kernel launch onto the SMs this one frees.
        # The second GEMM reads the tables (and num_padded_routes) without a
        # wait of its own: that is safe only because no CTA here triggers its
        # dependents before this wait has returned.
        _pdl_wait()
        _pdl_launch_dependents()
    num_tiles = gl.cdiv(gl.load(num_padded_routes_ptr), BLOCK_T) * NUM_PID_N
    pid = gl.program_id(0)
    my_tiles = (num_tiles - pid + NUM_PROGRAMS - 1) // NUM_PROGRAMS
    if my_tiles > 0:
        w_base, s_base, a_rows, a_mask, global_scale, out_routes = _decode_tile(
            pid,
            a32_ptr,
            b_ptr,
            s32_ptr,
            global_scale_ptr,
            sorted_route_ids_ptr,
            block_expert_ids_ptr,
            num_routes,
            stride_am,
            route_idx,
            out_idx,
            N,
            K,
            ROUTES_PER_A_ROW,
            BLOCK_T,
            NUM_PID_N,
        )
        w0, s0 = _decode_load_weights(w_base, s_base, 0, w_offs, s_offs, KT, N)
        w1, s1 = _decode_load_weights(w_base, s_base, 1, w_offs, s_offs, KT, N)
        w2, s2 = _decode_load_weights(w_base, s_base, 2, w_offs, s_offs, KT, N)
        w3, s3 = _decode_load_weights(w_base, s_base, 3, w_offs, s_offs, KT, N)
        if PDL == 2:
            # Weights never depend on the first GEMM; its outputs for this
            # route block do. The first GEMM, whose N / 2 is this GEMM's K, runs
            # K / 64 tiles per route block.
            _wait_flag(flags_ptr + pid // NUM_PID_N, K // 64)
        b0 = _decode_load_acts(a_rows, a_mask, 0, a_offs, KT)
        b1 = _decode_load_acts(a_rows, a_mask, 1, a_offs, KT)
        for ti in range(my_tiles):
            tile = pid + ti * NUM_PROGRAMS
            next_tile = gl.minimum(tile + NUM_PROGRAMS, num_tiles - 1)
            nw_base, ns_base, na_rows, na_mask, n_global_scale, n_out_routes = (
                _decode_tile(
                    next_tile,
                    a32_ptr,
                    b_ptr,
                    s32_ptr,
                    global_scale_ptr,
                    sorted_route_ids_ptr,
                    block_expert_ids_ptr,
                    num_routes,
                    stride_am,
                    route_idx,
                    out_idx,
                    N,
                    K,
                    ROUTES_PER_A_ROW,
                    BLOCK_T,
                    NUM_PID_N,
                )
            )
            # A clamped next tile is never computed: do not load its rows, which
            # in the second GEMM the first may still be writing.
            na_mask = na_mask & (tile + NUM_PROGRAMS < num_tiles)
            acc = gl.zeros([NW, 32, 4, P], gl.float32, acc_layout)
            # Four weight and two activation register buffers, each refilled
            # right after it is consumed: weights stream three steps ahead from
            # HBM, activations one step ahead from L2. The last four steps
            # prefetch the next tile's first.
            for s in range(0, STEPS - 4, 4):
                acc = _decode_mma_step(w0, s0, b0, acc, NW, P, acc_layout)
                w0, s0 = _decode_load_weights(
                    w_base, s_base, s + 4, w_offs, s_offs, KT, N
                )
                b0 = _decode_load_acts(a_rows, a_mask, s + 2, a_offs, KT)
                acc = _decode_mma_step(w1, s1, b1, acc, NW, P, acc_layout)
                w1, s1 = _decode_load_weights(
                    w_base, s_base, s + 5, w_offs, s_offs, KT, N
                )
                b1 = _decode_load_acts(a_rows, a_mask, s + 3, a_offs, KT)
                acc = _decode_mma_step(w2, s2, b0, acc, NW, P, acc_layout)
                w2, s2 = _decode_load_weights(
                    w_base, s_base, s + 6, w_offs, s_offs, KT, N
                )
                b0 = _decode_load_acts(a_rows, a_mask, s + 4, a_offs, KT)
                acc = _decode_mma_step(w3, s3, b1, acc, NW, P, acc_layout)
                w3, s3 = _decode_load_weights(
                    w_base, s_base, s + 7, w_offs, s_offs, KT, N
                )
                b1 = _decode_load_acts(a_rows, a_mask, s + 5, a_offs, KT)
            acc = _decode_mma_step(w0, s0, b0, acc, NW, P, acc_layout)
            w0, s0 = _decode_load_weights(nw_base, ns_base, 0, w_offs, s_offs, KT, N)
            b0 = _decode_load_acts(a_rows, a_mask, STEPS - 2, a_offs, KT)
            acc = _decode_mma_step(w1, s1, b1, acc, NW, P, acc_layout)
            w1, s1 = _decode_load_weights(nw_base, ns_base, 1, w_offs, s_offs, KT, N)
            b1 = _decode_load_acts(a_rows, a_mask, STEPS - 1, a_offs, KT)
            acc = _decode_mma_step(w2, s2, b0, acc, NW, P, acc_layout)
            w2, s2 = _decode_load_weights(nw_base, ns_base, 2, w_offs, s_offs, KT, N)
            if PDL == 2:
                # A clamped next tile loads no rows (see na_mask): nothing to wait for.
                _wait_flag(
                    flags_ptr + next_tile // NUM_PID_N,
                    gl.where(tile + NUM_PROGRAMS < num_tiles, K // 64, 0),
                )
            b0 = _decode_load_acts(na_rows, na_mask, 0, a_offs, KT)
            acc = _decode_mma_step(w3, s3, b1, acc, NW, P, acc_layout)
            w3, s3 = _decode_load_weights(nw_base, ns_base, 3, w_offs, s_offs, KT, N)
            b1 = _decode_load_acts(na_rows, na_mask, 1, a_offs, KT)
            _decode_epilogue(
                acc,
                red,
                c_ptr,
                global_scale,
                out_routes,
                tile % NUM_PID_N,
                num_routes,
                stride_cm,
                BLOCK_T,
                KSPLIT,
                SWIGLU,
                NW,
                out_layout,
            )
            if PDL == 1:
                # The epilogue's barrier ordered every thread's stores first.
                gl.atomic_add(
                    flags_ptr + tile // NUM_PID_N, 1, sem="release", scope="gpu"
                )
            w_base, s_base, a_rows, a_mask = nw_base, ns_base, na_rows, na_mask
            global_scale, out_routes = n_global_scale, n_out_routes
    if PDL == 2:
        # Complete only after the first GEMM has.
        _pdl_wait()


def nvfp4_marlin_grouped_gemm_decode(
    a: torch.Tensor,
    out: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_route_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded_routes: torch.Tensor,
    *,
    routes_per_a_row: int,
    num_routes: int,
    block_t: int,
    swiglu: bool = False,
    block_flags: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``nvfp4_marlin_grouped_gemm`` for decode and verify batches.

    Same contract, operand and rounding, with ``block_t`` 8 or 16 routes.

    ``block_flags`` (int32 zeros, one per route block) passed to the SwiGLU GEMM
    and then to the second GEMM of the same expert pass chains them with
    programmatic dependent launches: the first waits for the previous kernel
    before reading the routing tables and counts its finished tiles per route
    block; the second launches onto the SMs the first frees and starts each tile
    as soon as its route block's activations are complete.

    The second GEMM's call must directly follow the SwiGLU call on the same
    stream, with the same flags (zeroed before that call), routing tables and
    ``block_t``, and with ``a`` that call's ``out``: it waits for the counts
    the first call leaves, K / 64 per route block (the first GEMM's N / 2 is
    this K), and would spin forever without them.
    """
    num_warps = 8
    size_k = a.shape[1]
    size_n = b_q_weight.shape[2] // 2
    assert a.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert a.stride(1) == 1 and out.stride(1) == 1 and a.stride(0) % 2 == 0
    assert b_q_weight.shape[1] == size_k // 16
    assert out.shape[1] == (size_n // 2 if swiglu else size_n)
    assert block_t in (8, 16)
    assert nvfp4_marlin_grouped_gemm_decode_supported(size_n, size_k)
    if block_flags is not None:
        assert block_flags.dtype == torch.int32
        assert block_flags.numel() >= block_expert_ids.numel()
        # The second GEMM reads the first's [num_routes, K] activations.
        assert swiglu or (a.shape[0] == num_routes and routes_per_a_row == 1)
    # Two CTAs of eight warps per SM; 128 registers hold the prefetch buffers.
    num_programs = 2 * torch.cuda.get_device_properties(a.device).multi_processor_count
    _nvfp4_marlin_moe_decode_kernel[(num_programs,)](
        a,
        out,
        b_q_weight,
        b_scales.view(torch.uint8),
        global_scale,
        sorted_route_ids,
        block_expert_ids,
        num_padded_routes,
        block_flags if block_flags is not None else num_padded_routes,
        num_routes,
        a.stride(0),
        out.stride(0),
        N=size_n,
        K=size_k,
        ROUTES_PER_A_ROW=routes_per_a_row,
        BLOCK_T=block_t,
        NUM_PROGRAMS=num_programs,
        SWIGLU=swiglu,
        PDL=0 if block_flags is None else 1 if swiglu else 2,
        num_warps=num_warps,
        maxnreg=128,
        launch_pdl=block_flags is not None,
    )
    return out


def nvfp4_marlin_grouped_gemm_decode_supported(size_n: int, size_k: int) -> bool:
    """Whether the decode kernel tiles an [size_k, size_n] expert GEMM: up to
    eight warps split K, each into at least eight steps of 32, in fours."""
    return size_n % 128 == 0 and size_k % 1024 == 0 and size_k >= 2048
