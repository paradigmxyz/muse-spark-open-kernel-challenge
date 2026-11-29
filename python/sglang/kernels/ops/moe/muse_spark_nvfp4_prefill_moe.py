"""Prefill-sized NVFP4 Marlin experts on Hopper as large-tile BF16 GEMMs.

Marlin decodes every NVFP4 weight inside a 64-row mma.sync loop, which leaves a
16K-token prefill chunk compute-bound at a fraction of Hopper's BF16 rate. Here
one slab of the local experts' weights is expanded to the exact BF16 operand
values Marlin multiplies (E2M1 * group scale, with Marlin's 2^-119 bias), and
128x256 tiles of a grouped BF16 GEMM run over SGLang's ``moe_align_block_size``
layout. Each output keeps Marlin's ``write_result`` rounding: the FP32 dot is
rounded to BF16 (cvt.rn), then multiplied by the prepared global scale with
mul.rn.bf16x2. Route rows, the gated SiLU, and finalization are the stock ones;
only the FP32 accumulation order inside each dot product differs from Marlin.

In eager mode the gate/up, activation and down buffers hold one row per slot of the
aligner's local blocks (padding included), not one per token x top-k route: under EP
each rank owns about 1/8 of the routes, so these buffers shrink by about 8x and larger
prefill chunks fit in memory. Finalization reads each route through its row index.
Sizing them needs the routing counts on the host, so under CUDA-graph capture the
buffers keep one row per route and nothing is read back.

The checkpoint's BF16 experts (layers 0 and 61) run the same grouped GEMMs straight from
their weights (``prefill_bf16_expert_outputs``) instead of stock's Triton fused MoE.

Packed-unit W13 slabs interleave gate/up columns. Their GEMM epilogue keeps both BF16
roundings above, then evaluates stock's fast-math SiLU/product directly into the BF16
intermediate. This avoids materializing gate/up rows; Marlin and BF16 layouts are unchanged.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

# Below this many tokens the per-layer weight expansion outweighs the faster GEMMs
# (H100 crossover near 7.5K tokens with uniform routing; skewed routing gains sooner).
MIN_TOKENS = 8192
# BF16 experts expand nothing: on an H100 their grouped GEMMs took under half of stock
# Triton's time from 2,048 tokens up, with bitwise-equal outputs.
MIN_BF16_TOKENS = 2048

_BLOCK_M = 128
_BLOCK_N = 256
_BLOCK_K = 64
# The kernel-autoresearch trial of Nov 14 (serving/results/kar-prefill-report-nov14.md) found the
# weight tiles faster through TMA with a four-stage K pipeline: 1.088x on the whole expert sublayer.
_STAGES = 4
_W13_SLABS = 4
_W2_SLABS = 2
_DEQUANT_BLOCK_K = 128
_DEQUANT_BLOCK_N = 64


def supports(hidden_size: int, intermediate_size: int) -> bool:
    """Whether every slab, tile and decode block divides the expert shapes."""
    return (
        hidden_size % _DEQUANT_BLOCK_K == 0
        and intermediate_size % _DEQUANT_BLOCK_K == 0
        and (2 * intermediate_size) % (_W13_SLABS * _BLOCK_N) == 0
        and hidden_size % (_W2_SLABS * _BLOCK_N) == 0
    )


@triton.jit
def _logical_cols(c):
    # Operand column c = 64nt + 8n0 + 2n4 + n3 holds logical column 64nt + 16n4 + 8n3 + n0.
    return (c // 64) * 64 + ((c // 2) % 4) * 16 + (c % 2) * 8 + (c // 8) % 8


@triton.jit
def _nvfp4_operand(
    w_ptr, s_ptr, kt0, n_start, N: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    """Marlin's BF16 operand for K groups kt0..kt0+BK/16 and operand columns n_start..+BN.

    For logical (k, n) of one expert with output width N, k = 16kt + 8k3 + 2k2 + k0 and
    n = 64nt + 16n4 + 8n3 + n0: the int32 word sits at kt*2N + nt*128 + n0*16 + k2*4 + n4,
    nibble 4k0 + 2n3 + k3, and the scale byte at kt*N + 64nt + 8n0 + 4(n4 >> 1) + 2n3 +
    (n4 & 1). Each nibble becomes Marlin's ``sign<<15 | mag<<6`` and is multiplied by the
    decoded scale bits ``(b&128)<<7 | (b&127)<<4`` with mul.rn.bf16x2, Marlin's __hmul2.
    """
    KT: tl.constexpr = BK // 16
    NW: tl.constexpr = BN // 2
    kt = tl.arange(0, KT)
    k2 = tl.arange(0, 4)
    cw = tl.arange(0, NW)
    wcol = tl.max_contiguous(tl.multiple_of(2 * n_start + (cw // 4) * 16 + cw % 4, 4), 4)
    words = tl.load(
        w_ptr
        + ((kt0 + kt) * (2 * N))[:, None, None]
        + (k2 * 4)[None, :, None]
        + wcol[None, None, :]
    )
    sb = tl.load(s_ptr + ((kt0 + kt) * N)[:, None] + (n_start + tl.arange(0, BN))[None, :])
    sb = sb.to(tl.int32)
    sbits = (((sb & 128) << 7) | ((sb & 127) << 4)).to(tl.int16)
    sbits = tl.reshape(sbits, (KT, BN // 64, 8, 2, 2, 2))
    sbits = tl.permute(sbits, (0, 1, 2, 3, 5, 4))
    s0, s1 = tl.split(tl.reshape(sbits, (KT, NW, 2)))
    q0, q1, q2, q3 = tl.inline_asm_elementwise(
        """
        {
        .reg .b32 dq, dq8, d0, d1, d2, d3;
        prmt.b32 dq, $4, $5, 0x5410;
        shr.u32 dq8, dq, 8;
        and.b32 d0, dq, 0x000F000F;
        and.b32 d1, dq, 0x00F000F0;
        and.b32 d2, dq8, 0x000F000F;
        and.b32 d3, dq8, 0x00F000F0;
        mul.lo.u32 d0, d0, 0x1040;
        mul.lo.u32 d1, d1, 0x104;
        mul.lo.u32 d2, d2, 0x1040;
        mul.lo.u32 d3, d3, 0x104;
        and.b32 d0, d0, 0x81C081C0;
        and.b32 d1, d1, 0x81C081C0;
        and.b32 d2, d2, 0x81C081C0;
        and.b32 d3, d3, 0x81C081C0;
        mul.rn.bf16x2 $0, d0, $6;
        mul.rn.bf16x2 $1, d1, $6;
        mul.rn.bf16x2 $2, d2, $7;
        mul.rn.bf16x2 $3, d3, $7;
        }
        """,
        "=r,=r,=r,=r,r,r,r,r",
        [
            tl.join(words, words >> 16),
            tl.broadcast_to(s0[:, None, :, None], (KT, 4, NW, 2)),
            tl.broadcast_to(s1[:, None, :, None], (KT, 4, NW, 2)),
        ],
        dtype=(tl.int16, tl.int16, tl.int16, tl.int16),
        is_pure=True,
        pack=2,
    )
    q0 = q0.to(tl.bfloat16, bitcast=True)
    q1 = q1.to(tl.bfloat16, bitcast=True)
    q2 = q2.to(tl.bfloat16, bitcast=True)
    q3 = q3.to(tl.bfloat16, bitcast=True)
    b = tl.join(tl.join(q0, q1), tl.join(q2, q3))
    b = tl.permute(b, (0, 4, 1, 3, 2, 5))
    return tl.reshape(b, (BK, BN))


@triton.jit
def _expand_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    n_lo,
    N: tl.constexpr,
    K: tl.constexpr,
    SLAB: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    """out[e, n - n_lo, k]: operand of logical (k, n) for the 64-aligned slab at n_lo."""
    kb = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.program_id(2).to(tl.int64)
    b = _nvfp4_operand(
        w_ptr + e * (K // 16 * 2 * N),
        s_ptr + e * (K // 16 * N),
        kb * (BK // 16),
        n_lo + nb * BN,
        N,
        BK,
        BN,
    )
    cols = (nb * BN + _logical_cols(tl.arange(0, BN))).to(tl.int64)
    ks = kb * BK + tl.arange(0, BK)
    tl.store(out_ptr + e * (SLAB * K) + cols[:, None] * K + ks[None, :], tl.trans(b))


@triton.jit
def _marlin_rounded(acc, gs):
    # Marlin write_result: cvt.rn of the FP32 dot to BF16, then mul.rn.bf16x2 by the scale.
    y = tl.inline_asm_elementwise(
        "{ .reg .b32 pk; cvt.rn.bf16x2.f32 pk, $2, $1; mul.rn.bf16x2 $0, pk, $3; }",
        "=r,f,f,r",
        [acc, tl.broadcast_to(gs, acc.shape)],
        dtype=tl.int16,
        is_pure=True,
        pack=2,
    )
    return y.to(tl.bfloat16, bitcast=True)


@triton.jit
def _silu_mul(gate, up):
    # activation.cuh, built with --use_fast_math: __expf, __fdividef, then the product.
    # In particular do not replace division by gate * sigmoid or use tanh.approx.
    return tl.inline_asm_elementwise(
        "{ .reg .f32 e, d, s; "
        "mul.ftz.f32 e, $1, 0fBFB8AA3B; "
        "ex2.approx.ftz.f32 e, e; "
        "add.ftz.f32 d, 0f3F800000, e; "
        "div.approx.ftz.f32 s, $1, d; "
        "mul.ftz.f32 $0, s, $2; }",
        constraints="=f,f,f",
        args=[gate.to(tl.float32), up.to(tl.float32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _grouped_gemm_kernel(
    a_ptr,
    w_ptr,
    w_desc,
    gs_ptr,
    sorted_ptr,
    block_expert_ptr,
    counts_ptr,
    out_ptr,
    numel,
    num_programs,
    n_lo,
    K: tl.constexpr,
    SLAB: tl.constexpr,
    OUT_N: tl.constexpr,
    A_BY_TOKEN: tl.constexpr,
    COMPACT: tl.constexpr,
    TOPK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    USE_TMA: tl.constexpr,
    SPLIT: tl.constexpr,
    JUMP: tl.constexpr,
    FUSED_SILU: tl.constexpr,
):
    """One aligned route block x one N tile of the slab per unit.

    A rows come from x[token] (W13) or the activation rows (W2). Weight tiles come through
    ``w_desc``, a TMA descriptor over the slab as ``[experts * SLAB, K]`` (USE_TMA), or straight
    from ``w_ptr``. Output rows are the routes' slots among the local blocks (COMPACT) or the
    routes themselves; slab column c lands at output column n_lo + c, plus JUMP from slab column
    SPLIT on (a slab of gate rows then up rows). N tiles vary fastest, so concurrent programs
    share one block's A rows and one expert's slab through L2. Blocks before the aligner's
    inactive prefix count hold non-local routes and are never visited.
    """
    N_TILES: tl.constexpr = SLAB // BN
    first = tl.load(counts_ptr + 1)
    n_blocks = tl.load(counts_ptr) // BM - first
    rows = tl.arange(0, BM)
    ks = tl.arange(0, BK)
    cols = tl.arange(0, BN)
    for unit in range(tl.program_id(0), n_blocks * N_TILES, num_programs):
        block = first + unit // N_TILES
        n_tile = (unit % N_TILES) * BN
        expert = tl.load(block_expert_ptr + block).to(tl.int64)
        route = tl.load(sorted_ptr + block * BM + rows)
        live = route < numel
        if COMPACT:
            row = (block - first).to(tl.int64) * BM + rows
        else:
            row = route.to(tl.int64)
        if A_BY_TOKEN:
            a_row = tl.where(live, route // TOPK, 0).to(tl.int64)
        else:
            a_row = tl.where(live, row, 0)
        a_ptrs = a_ptr + a_row[:, None] * K + ks[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        if USE_TMA:
            b_row = expert.to(tl.int32) * SLAB + n_tile
            for k in tl.range(0, K, BK, num_stages=STAGES):
                a = tl.load(a_ptrs + k, mask=live[:, None], other=0.0)
                acc = tl.dot(a, w_desc.load([b_row, k]).T, acc)
        else:
            b_ptrs = (
                w_ptr
                + expert * (SLAB * K)
                + (n_tile + cols).to(tl.int64)[None, :] * K
                + ks[:, None]
            )
            for k in range(0, K, BK):
                a = tl.load(a_ptrs + k, mask=live[:, None], other=0.0)
                acc = tl.dot(a, tl.load(b_ptrs + k), acc)
        gs = tl.load(gs_ptr + expert).to(tl.int16, bitcast=True)
        rounded = _marlin_rounded(acc, gs)
        if FUSED_SILU:
            gate, up = tl.split(tl.reshape(rounded, (BM, BN // 2, 2)))
            out_col = n_lo + n_tile // 2 + tl.arange(0, BN // 2)
            dst = out_ptr + row[:, None] * OUT_N + out_col[None, :]
            tl.store(dst, _silu_mul(gate, up), mask=live[:, None])
        else:
            out_col = n_lo + n_tile + tl.where(n_tile >= SPLIT, JUMP, 0)
            dst = out_ptr + row[:, None] * OUT_N + (out_col + cols)[None, :]
            tl.store(dst, rounded, mask=live[:, None])


@functools.lru_cache(maxsize=None)
def _num_programs(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _pinned_counts(device_index: int) -> torch.Tensor:
    # One host landing buffer per device; each call reads it back before returning.
    return torch.empty((2,), dtype=torch.int32, pin_memory=True)


def _route_rows(sorted_ids: torch.Tensor, counts: torch.Tensor, numel: int) -> torch.Tensor:
    """Row of each route among the local block slots, -1 for inactive routes (device only)."""
    positions = torch.arange(sorted_ids.numel(), dtype=torch.int32, device=sorted_ids.device)
    first_slot = counts[1:2] * _BLOCK_M
    valid = (
        (positions >= first_slot)
        & (positions < counts[0:1])
        & (sorted_ids >= 0)
        & (sorted_ids < numel)
    )
    rows = torch.full((numel + 1,), -1, dtype=torch.int32, device=sorted_ids.device)
    rows.scatter_(
        0,
        torch.where(valid, sorted_ids, numel).long(),
        torch.where(valid, positions - first_slot, -1).to(torch.int32),
    )
    return rows[:numel]


def _expand(w, scales, n, k, n_lo, slab, out):
    _expand_kernel[(k // _DEQUANT_BLOCK_K, slab // _DEQUANT_BLOCK_N, w.shape[0])](
        w,
        scales,
        out,
        n_lo,
        N=n,
        K=k,
        SLAB=slab,
        BK=_DEQUANT_BLOCK_K,
        BN=_DEQUANT_BLOCK_N,
        num_warps=4,
    )


def _grouped_gemm(a, w_slab, gs, sorted_ids, block_experts, counts, out, n_lo, a_by_token, topk, numel,
                  compact, tma, split=None, jump=0, fused_silu=False):
    """``tma``: weight tiles through a TMA descriptor with a 4-stage K pipeline (faster on the
    expanded NVFP4 slabs); otherwise plain loads with 3 stages (faster on whole BF16 weights).
    Slab columns from ``split`` on land ``jump`` output columns further. ``fused_silu`` instead
    consumes adjacent gate/up columns and writes half as many BF16 activation columns."""
    programs = _num_programs(a.device.index)
    experts, slab, k = w_slab.shape
    w_desc = w_slab
    if tma:
        w_desc = TensorDescriptor(
            w_slab.view(experts * slab, k), shape=[experts * slab, k], strides=[k, 1],
            block_shape=[_BLOCK_N, _BLOCK_K],
        )
    _grouped_gemm_kernel[(programs,)](
        a,
        w_slab,
        w_desc,
        gs,
        sorted_ids,
        block_experts,
        counts,
        out,
        numel,
        programs,
        n_lo,
        K=k,
        SLAB=slab,
        OUT_N=out.shape[1],
        A_BY_TOKEN=a_by_token,
        COMPACT=compact,
        TOPK=topk,
        BM=_BLOCK_M,
        BN=_BLOCK_N,
        BK=_BLOCK_K,
        STAGES=_STAGES,
        USE_TMA=tma,
        SPLIT=slab if split is None else split,
        JUMP=jump,
        FUSED_SILU=fused_silu,
        num_warps=8,
        num_stages=_STAGES if tma else 3,
    )


def prefill_expert_outputs(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    local_topk_ids: torch.Tensor,
    *,
    compact: bool,
    unit_layout: bool = False,
    window_layout=None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Projections of local routes from Marlin-prepared NVFP4 weights, or from the decode kernel's
    unit copies (``unit_layout``: scales inside ``w13`` / ``w2``, see muse_spark_nvfp4_decode_moe),
    whose paired W13 slabs cover a quarter of the inter columns. Expansion and GEMM preserve the
    same BF16 operands and output roundings; the unit layout fuses stock SiLU into that epilogue.

    ``compact`` (eager only): returns ``(rows, route_rows)``, where
    ``rows[route_rows[t * topk + k]]`` is the projection of token t's k-th route and
    inactive (-1) slots map to -1. The buffers are sized from the aligner's counts, read on
    the host while the GPU expands the first weight slab.

    Otherwise (graph-capturable): returns ``([tokens, topk, hidden], None)`` with one row
    per route, as Marlin does; inactive slots are left undefined for finalization to skip.
    """
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    num_tokens, hidden = hidden_states.shape
    topk = local_topk_ids.shape[1]
    experts = w13.shape[0]
    inter = hidden if unit_layout else w2.shape[1] * 16
    numel = num_tokens * topk
    if window_layout is None:
        sorted_ids, block_experts, counts = moe_align_block_size(
            local_topk_ids, _BLOCK_M, experts, return_inactive_prefix_count=True
        )
        bounds = None
    else:
        sorted_ids, block_experts, counts, route_rows, rows, bounds = window_layout
        compact = True
    if window_layout is None and compact:
        counts_host = _pinned_counts(hidden_states.device.index)
        counts_host.copy_(counts, non_blocking=True)
        counts_ready = torch.cuda.Event()
        counts_ready.record()
    slab1 = 2 * inter // _W13_SLABS
    slab2 = hidden // _W2_SLABS
    workspace = hidden_states.new_empty((experts * max(slab1 * hidden, slab2 * inter),))
    w13_slab = workspace[: experts * slab1 * hidden].view(experts, slab1, hidden)
    if unit_layout:
        from sglang.kernels.ops.moe import muse_spark_nvfp4_decode_moe as unit_moe

        def expand13(i):
            unit_moe.expand_slab(w13, True, i, w13_slab, paired=True, bounds=bounds)

        def expand2(i):
            unit_moe.expand_slab(w2, False, i, w2_slab, bounds=bounds)

        # Adjacent gate/up columns map to one activation column in the GEMM epilogue.
        w13_cols = dict(fused_silu=True)
        w13_lo = slab1 // 2
    else:
        s13, s2 = w13_scale.view(torch.uint8), w2_scale.view(torch.uint8)

        def expand13(i):
            _expand(w13, s13, 2 * inter, hidden, i * slab1, slab1, w13_slab)

        def expand2(i):
            _expand(w2, s2, hidden, inter, i * slab2, slab2, w2_slab)

        w13_cols = {}
        w13_lo = slab1
    # The first slab needs no routing, so the GPU expands it while the host waits for the counts.
    expand13(0)
    if window_layout is None and compact:
        route_rows = _route_rows(sorted_ids, counts, numel)
        counts_ready.synchronize()
        padded, inactive_blocks = counts_host.tolist()
        rows = padded - inactive_blocks * _BLOCK_M
        if rows == 0:
            return hidden_states.new_empty((0, hidden)), route_rows
    elif window_layout is None:
        route_rows = None
        rows = numel
    if unit_layout:
        cache3 = hidden_states.new_empty((rows, hidden))
    else:
        # Unpaired gate/up rows, then the down rows reuse their storage.
        cache13 = hidden_states.new_empty((rows * max(2 * inter, hidden),))
        cache1 = cache13[: rows * 2 * inter].view(rows, 2 * inter)
        cache3 = cache13[: rows * hidden].view(rows, hidden)
    cache2 = hidden_states.new_empty((rows, inter))
    for i in range(_W13_SLABS):
        if i:
            expand13(i)
        _grouped_gemm(
            hidden_states, w13_slab, w13_global_scale, sorted_ids, block_experts, counts,
            cache2 if unit_layout else cache1, i * w13_lo, True, topk, numel, compact, True, **w13_cols,
        )
    if not unit_layout:
        if compact:
            # Padding slots are undefined; the down GEMM masks them out of its A loads.
            silu_and_mul(cache1, cache2)
        else:
            silu_and_mul(cache1, cache2, expert_ids=local_topk_ids.view(-1), expert_step=1)
    w2_slab = workspace[: experts * slab2 * inter].view(experts, slab2, inter)
    for i in range(_W2_SLABS):
        expand2(i)
        _grouped_gemm(
            cache2, w2_slab, w2_global_scale, sorted_ids, block_experts, counts,
            cache3, i * slab2, False, topk, numel, compact, True,
        )
    if compact:
        return cache3, route_rows
    return cache3.view(num_tokens, topk, hidden), None


@functools.lru_cache(maxsize=None)
def _unit_scales(experts: int, device_index: int) -> torch.Tensor:
    # The shared epilogue multiplies each output by a per-expert BF16 scale; 1.0 is exact.
    return torch.ones((experts,), dtype=torch.bfloat16, device=torch.device("cuda", device_index))


def prefill_bf16_expert_outputs(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    local_topk_ids: torch.Tensor,
    *,
    compact: bool,
    window_layout=None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Projections of local routes from BF16 experts, returned as ``prefill_expert_outputs`` does.

    ``w13`` is ``[experts, 2 * inter, hidden]`` (gate rows, then up rows) and ``w2`` is
    ``[experts, hidden, inter]``: already the logical operand layout, so each is one slab and
    nothing is expanded. The epilogue's scale is an exact 1.0, so every output is its FP32 dot
    rounded to BF16, as in stock's Triton experts; only the FP32 accumulation order differs.
    """
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    num_tokens, hidden = hidden_states.shape
    topk = local_topk_ids.shape[1]
    experts, gate_up, _ = w13.shape
    inter = gate_up // 2
    numel = num_tokens * topk
    if window_layout is None:
        sorted_ids, block_experts, counts = moe_align_block_size(
            local_topk_ids, _BLOCK_M, experts, return_inactive_prefix_count=True
        )
        bounds = None
    else:
        sorted_ids, block_experts, counts, route_rows, rows, bounds = window_layout
        compact = True
    if window_layout is None and compact:
        counts_host = _pinned_counts(hidden_states.device.index)
        counts_host.copy_(counts, non_blocking=True)
        counts_ready = torch.cuda.Event()
        counts_ready.record()
        route_rows = _route_rows(sorted_ids, counts, numel)
        counts_ready.synchronize()
        padded, inactive_blocks = counts_host.tolist()
        rows = padded - inactive_blocks * _BLOCK_M
        if rows == 0:
            return hidden_states.new_empty((0, hidden)), route_rows
    elif window_layout is None:
        route_rows = None
        rows = numel
    scales = _unit_scales(experts, hidden_states.device.index)
    # Gate/up rows, then the down rows reuse their storage.
    cache13 = hidden_states.new_empty((rows * max(2 * inter, hidden),))
    cache1 = cache13[: rows * 2 * inter].view(rows, 2 * inter)
    cache3 = cache13[: rows * hidden].view(rows, hidden)
    cache2 = hidden_states.new_empty((rows, inter))
    _grouped_gemm(
        hidden_states, w13, scales, sorted_ids, block_experts, counts,
        cache1, 0, True, topk, numel, compact, False,
    )
    if window_layout is not None:
        programs = 4 * _num_programs(hidden_states.device.index)
        _window_silu[(programs,)](cache1, cache2, counts, inter, _BLOCK_M, programs, 512)
    elif compact:
        silu_and_mul(cache1, cache2)
    else:
        silu_and_mul(cache1, cache2, expert_ids=local_topk_ids.view(-1), expert_step=1)
    _grouped_gemm(
        cache2, w2, scales, sorted_ids, block_experts, counts,
        cache3, 0, False, topk, numel, compact, False,
    )
    if compact:
        return cache3, route_rows
    return cache3.view(num_tokens, topk, hidden), None


@triton.jit
def _window_silu(
    gate_up,
    activation,
    counts,
    INTER: tl.constexpr,
    BM: tl.constexpr,
    PROGRAMS: tl.constexpr,
    B: tl.constexpr,
):
    active = tl.load(counts) - BM * tl.load(counts + 1)
    elements = active.to(tl.int64) * INTER
    for tile in range(tl.program_id(0), tl.cdiv(elements, B), PROGRAMS):
        pos = tile.to(tl.int64) * B + tl.arange(0, B)
        row, col = pos // INTER, pos % INTER
        gate = tl.load(gate_up + row * (2 * INTER) + col, pos < elements, 0)
        up = tl.load(gate_up + row * (2 * INTER) + INTER + col, pos < elements, 0)
        tl.store(activation + pos, _silu_mul(gate, up), pos < elements)


def use_captured_route_windows(hidden, ids, local_experts, global_experts):
    from sglang.srt.runtime_context import get_flags

    # The runner sets this flag for its per-shape warmup and graph capture.
    return (
        hidden.shape[0] >= 16384
        and hidden.shape[1] == 4096
        and ids.shape[1] == 8
        and local_experts * 8 == global_experts
        and hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and (get_flags().dp.capturing_prefill_graph or torch.cuda.is_current_stream_capturing())
        and torch.cuda.get_device_capability(hidden.device)[0] == 9
    )
