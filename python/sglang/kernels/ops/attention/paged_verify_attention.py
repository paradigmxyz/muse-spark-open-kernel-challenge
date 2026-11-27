"""Split-KV attention for short query blocks over a paged FP8 E4M3 KV cache (SM90).

Speculative verification attends a few query tokens per request (8 under
DFLASH) to a long cached context. FA3 pads such a block per KV head to a
128-192-row M tile; here a CTA holds exactly the ``q_len x group`` rows of one
KV head of one request (one 64-row wgmma tile), and the keys of all requests are
split evenly over the grid on the device, so one launch fits every length, as
CUDA graphs need. A request covered by one CTA is written directly; otherwise a
second kernel merges its split partials in a fixed order. Both kernels use
programmatic dependent launch (each waits for the previous kernel before reading).

Numerics follow FA3's FP8 forward pass (``hopper/softmax.h``): E4M3 ``Q K^T``
with FP32 accumulation; an FP32 base-2 online softmax with FA3's 2^8 offset, so
that ``P`` fills the E4M3 range; row sums of the FP32 ``P``; ``P V`` on the E4M3
values of ``P`` and ``V`` (exact in FP16, whose tensor core path takes a
non-K-major B) with FP32 accumulation; FP32 split partials and merge; one
rounding to BF16. Not bitwise equal to FA3 (which varies with its split count),
but nothing is rounded earlier than in FA3, and the result is deterministic.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
)

BLOCK_M = 64  # query rows per CTA: one wgmma tile
BLOCK_N = 64
NUM_STAGES = 3
MAX_SPLITS = 128  # per (request, KV head)
COMBINE_CHUNK = 16  # combine lanes, each summing its splits in order
# Each split has at least this many key blocks, so its 16 KiB FP32 partial stays small beside its K/V.
MIN_BLOCKS_PER_SPLIT = 2


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _gdc(ASM: gl.constexpr):
    """A griddepcontrol instruction (programmatic dependent launch)."""
    gl.inline_asm_elementwise(ASM, "=r", [], gl.int32, False, 1)


@gluon.jit
def _load_pages(
    page_row, blk, blk_hi, seq_len, BLOCK_N: gl.constexpr, PAGE_SIZE: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """Physical page of each key of block ``blk``; nothing past the split's last block. Keys past
    the request's last are clamped to it: every copy reads a real, finite row (probability 0)."""
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(1, LAYOUT))
    kv_pos = gl.minimum(blk * BLOCK_N + offs_n, seq_len - 1)
    return gl.load(page_row + kv_pos // PAGE_SIZE, mask=(offs_n >= 0) & (blk < blk_hi), other=0)


@gluon.jit
def _issue_kv(
    k_smem, v_smem, K_CACHE, V_CACHE, pages, blk, blk_hi, seq_len, stage, kv_head, stride_kp,
    stride_ks, stride_kh, stride_vp, stride_vs, stride_vh, BLOCK_N: gl.constexpr, D: gl.constexpr,
    PAGE_SIZE: gl.constexpr, LAYOUT: gl.constexpr,
):
    """cp.async block ``blk``'s keys and values into ring stage ``stage``."""
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(1, LAYOUT))
    offs_d = gl.arange(0, D, gl.SliceLayout(0, LAYOUT))
    kv_pos = gl.minimum(blk * BLOCK_N + offs_n, seq_len - 1)
    slot = kv_pos % PAGE_SIZE
    page = pages.to(gl.int64)
    k_row = page * stride_kp + slot * stride_ks + kv_head * stride_kh
    v_row = page * stride_vp + slot * stride_vs + kv_head * stride_vh
    live = gl.full([BLOCK_N, D], 1, gl.int1, LAYOUT) & (blk < blk_hi)
    async_copy.async_load(k_smem.index(stage), K_CACHE + k_row[:, None] + offs_d[None, :], mask=live)
    async_copy.async_load(v_smem.index(stage), V_CACHE + v_row[:, None] + offs_d[None, :], mask=live)
    async_copy.commit_group()


@gluon.jit
def _attend_block(
    q_smem, k_s, v_s, v16_smem, m_i, l_i, acc, q_pos, kv_pos, window_left, sm_scale_log2,
    MASKED: gl.constexpr, HAS_WINDOW: gl.constexpr, S_LAYOUT: gl.constexpr,
    P_LAYOUT: gl.constexpr, V_LAYOUT: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
):
    """One key block of FA3's FP8 online softmax, up to its P V."""
    s = warpgroup_mma(q_smem, k_s.permute((1, 0)),
                      gl.zeros([BLOCK_M, BLOCK_N], gl.float32, S_LAYOUT), use_acc=False)
    if MASKED:
        valid = kv_pos[None, :] <= q_pos[:, None]
        if HAS_WINDOW:
            valid = valid & (kv_pos[None, :] >= q_pos[:, None] - window_left)
        s = gl.where(valid, s, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(s, 1))
    # FA3's Check_inf: a row without a key so far uses a zero max.
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2((m_i - m_safe) * sm_scale_log2)
    p = gl.exp2(s * sm_scale_log2 - (m_safe * sm_scale_log2 - 8.0)[:, None])
    l_i = l_i * alpha + gl.sum(p, 1)
    v16_smem.store(v_s.load(V_LAYOUT).to(gl.float16))
    gl.barrier()
    fence_async_shared()
    p16 = gl.convert_layout(p.to(gl.float8e4nv).to(gl.float16), P_LAYOUT)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, P_LAYOUT.parent))[:, None]
    return m_new, l_i, acc, p16


@gluon.jit
def _attend_range(
    lo, hi, blk_lo, blk_hi, m_i, l_i, acc, pages_ahead, q_smem, k_smem, v_smem, v16_smem, K_CACHE,
    V_CACHE, page_row, seq_len, kv_head, q_pos, cols, window_left, sm_scale_log2, stride_kp,
    stride_ks, stride_kh, stride_vp, stride_vs, stride_vh, MASKED: gl.constexpr,
    HAS_WINDOW: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, D: gl.constexpr,
    PAGE_SIZE: gl.constexpr, NUM_STAGES: gl.constexpr, S_LAYOUT: gl.constexpr,
    P_LAYOUT: gl.constexpr, KV_LAYOUT: gl.constexpr,
):
    """Blocks [lo, hi) of the split [blk_lo, blk_hi): copies run NUM_STAGES - 1
    blocks ahead of the math, and page indices one block further."""
    for blk in range(lo, hi):
        i = blk - blk_lo
        async_copy.wait_group(NUM_STAGES - 2)
        # Every thread's copies of this stage have landed.
        gl.barrier()
        pages = pages_ahead
        pages_ahead = _load_pages(
            page_row, blk + NUM_STAGES, blk_hi, seq_len, BLOCK_N, PAGE_SIZE, KV_LAYOUT)
        stage = i % NUM_STAGES
        m_i, l_i, acc, p16 = _attend_block(
            q_smem, k_smem.index(stage), v_smem.index(stage), v16_smem, m_i, l_i, acc, q_pos,
            blk * BLOCK_N + cols, window_left, sm_scale_log2, MASKED, HAS_WINDOW, S_LAYOUT,
            P_LAYOUT, KV_LAYOUT, BLOCK_M, BLOCK_N)
        # The refilled stage was last read before _attend_block's barrier.
        _issue_kv(
            k_smem, v_smem, K_CACHE, V_CACHE, pages, blk + NUM_STAGES - 1, blk_hi, seq_len,
            (i + NUM_STAGES - 1) % NUM_STAGES, kv_head, stride_kp, stride_ks, stride_kh, stride_vp,
            stride_vs, stride_vh, BLOCK_N, D, PAGE_SIZE, KV_LAYOUT)
        acc = warpgroup_mma(p16, v16_smem, acc)
    return m_i, l_i, acc, pages_ahead


@gluon.jit
def _store_partial(
    WS_O, WS_ML, slot, m_i, l_i, acc, BLOCK_M: gl.constexpr, D: gl.constexpr,
    O_LAYOUT: gl.constexpr,
):
    ROW: gl.constexpr = gl.SliceLayout(1, O_LAYOUT)
    rows = gl.arange(0, BLOCK_M, ROW)
    offs_d = gl.arange(0, D, gl.SliceLayout(0, O_LAYOUT))
    slot = slot.to(gl.int64)
    gl.store(WS_O + slot * (BLOCK_M * D) + rows[:, None] * D + offs_d[None, :], acc)
    gl.store(WS_ML + slot * (2 * BLOCK_M) + rows, gl.convert_layout(m_i, ROW))
    gl.store(WS_ML + slot * (2 * BLOCK_M) + BLOCK_M + rows, gl.convert_layout(l_i, ROW))


@gluon.jit
def _normalize(l_i, acc):
    # FA3 writes zeros for a row without keys.
    inv = gl.where((l_i == 0.0) | (l_i != l_i), 0.0, 1.0 / l_i)
    return acc * inv[:, None]


@gluon.jit
def _store_output(
    O, q_start, q_len, kv_head, stride_ot, stride_oh, l_i, acc, GROUP: gl.constexpr,
    BLOCK_M: gl.constexpr, D: gl.constexpr, O_LAYOUT: gl.constexpr,
):
    """The single-split output, from the MMA accumulator."""
    rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, O_LAYOUT))
    cols = gl.arange(0, D, gl.SliceLayout(0, O_LAYOUT))
    tok = rows // GROUP
    o_ptr = O + ((q_start + tok).to(gl.int64) * stride_ot
                 + (kv_head * GROUP + rows % GROUP) * stride_oh)[:, None] + cols[None, :]
    o = _normalize(gl.convert_layout(l_i, gl.SliceLayout(1, O_LAYOUT)), acc)
    gl.store(o_ptr, o.to(O.dtype.element_ty), mask=(tok < q_len)[:, None])


@gluon.jit
def _split_plan(
    CACHE_SEQLENS, CU_SEQLENS_Q, batch, num_ctas, window_left, MAX_BATCH: gl.constexpr,
    HAS_WINDOW: gl.constexpr, BLOCK_N: gl.constexpr, MIN_BLOCKS_PER_SPLIT: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
):
    """The key blocks of all requests in at most ``num_ctas`` equal splits per KV head (each
    request's last may be shorter), 1..MAX_SPLITS per request, from the device-side lengths."""
    # Every warp holds the whole batch, so the reductions below stay in-warp.
    B_LAYOUT: gl.constexpr = gl.BlockedLayout([MAX_BATCH // 32], [32], [4], [0])
    offs_b = gl.arange(0, MAX_BATCH, B_LAYOUT)
    in_batch = offs_b < batch
    lens = gl.load(CACHE_SEQLENS + offs_b, mask=in_batch, other=0)
    q_start_all = gl.load(CU_SEQLENS_Q + offs_b, mask=in_batch, other=0)
    q_len_all = gl.load(CU_SEQLENS_Q + offs_b + 1, mask=in_batch, other=0) - q_start_all
    if HAS_WINDOW:
        # The first query's window reaches window_left keys back.
        lo_all = gl.maximum(lens - q_len_all - window_left, 0)
    else:
        lo_all = gl.zeros([MAX_BATCH], gl.int32, B_LAYOUT)
    first_blk_all = lo_all // BLOCK_N
    num_blks_all = gl.maximum(gl.cdiv(lens, BLOCK_N) - first_blk_all, 0)
    # Rounding up adds at most one split per request: dividing by num_ctas - batch keeps the
    # total within num_ctas, one wave when num_ctas CTAs per KV head are resident.
    blks_per_split = gl.maximum(
        gl.maximum(gl.cdiv(gl.sum(num_blks_all, 0), gl.maximum(num_ctas - batch, 1)),
                   MIN_BLOCKS_PER_SPLIT),
        gl.cdiv(gl.max(num_blks_all, 0), MAX_SPLITS))
    splits_all = gl.where(in_batch, gl.maximum(gl.cdiv(num_blks_all, blks_per_split), 1), 0)
    splits_end_all = gl.associative_scan(splits_all, 0, _add)
    return (offs_b, lens, q_start_all, q_len_all, first_blk_all, num_blks_all, blks_per_split,
            splits_all, splits_end_all)


@gluon.jit
def _pick(values, offs_b, req):
    return gl.sum(gl.where(offs_b == req, values, 0), 0)


@gluon.jit
def _paged_verify_attn_kernel(
    Q,  # [tokens, num_q_heads, D] E4M3
    K_CACHE,  # [pages, page_size, num_kv_heads, D] E4M3, last two dims dense
    V_CACHE,
    O,  # [tokens, num_q_heads, D] BF16
    PAGE_TABLE,  # [batch, max_pages] int32
    CACHE_SEQLENS,  # [batch] int32: cached keys, the block's own included
    CU_SEQLENS_Q,  # [batch + 1] int32
    WS_O,  # [slots, BLOCK_M, D] fp32 partial accumulators
    WS_ML,  # [slots, 2, BLOCK_M] fp32 partial row max and row sum
    SPLIT_INFO,  # [batch * num_kv_heads, 2] int32, for the combine
    batch,
    num_ctas,
    sm_scale_log2,
    window_left,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_pt,
    GROUP: gl.constexpr,
    D: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    MAX_BATCH: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    MIN_BLOCKS_PER_SPLIT: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
):
    _gdc("griddepcontrol.wait; // $0")
    _gdc("griddepcontrol.launch_dependents; // $0")
    S_LAYOUT: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BLOCK_N, 32])
    O_LAYOUT: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 16])
    P_LAYOUT: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=O_LAYOUT, k_width=2)
    # 16-byte vectors along each cache row.
    KV_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (D // 16), D // 16], [4, 1], [1, 0])
    KV_SMEM: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, D], gl.float8e4nv)
    Q_SMEM: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, D], gl.float8e4nv)
    V16_SMEM: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, D], gl.float16)

    # A split's KV heads are adjacent CTAs, reading the same cache rows together.
    split_id = gl.program_id(1)
    kv_head = gl.program_id(0)
    num_kv_heads = gl.num_programs(0)

    (offs_b, lens, q_start_all, q_len_all, first_blk_all, num_blks_all, blks_per_split,
     splits_all, splits_end_all) = _split_plan(
        CACHE_SEQLENS, CU_SEQLENS_Q, batch, num_ctas, window_left, MAX_BATCH, HAS_WINDOW,
        BLOCK_N, MIN_BLOCKS_PER_SPLIT, MAX_SPLITS)
    if split_id >= gl.sum(splits_all, 0):
        return
    req = gl.sum((splits_end_all <= split_id).to(gl.int32), 0)
    num_splits = _pick(splits_all, offs_b, req)
    split = split_id - (_pick(splits_end_all, offs_b, req) - num_splits)
    seq_len = _pick(lens, offs_b, req)
    q_start = _pick(q_start_all, offs_b, req)
    q_len = _pick(q_len_all, offs_b, req)
    blk_lo = _pick(first_blk_all, offs_b, req) + split * blks_per_split
    blk_hi = gl.minimum(blk_lo + blks_per_split,
                        _pick(first_blk_all + num_blks_all, offs_b, req))
    if split == 0:
        info = SPLIT_INFO + (req * num_kv_heads + kv_head) * 2
        gl.store(info, split_id)
        gl.store(info + 1, num_splits)

    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [BLOCK_M, D], Q_SMEM)
    k_smem = gl.allocate_shared_memory(gl.float8e4nv, [NUM_STAGES, BLOCK_N, D], KV_SMEM)
    v_smem = gl.allocate_shared_memory(gl.float8e4nv, [NUM_STAGES, BLOCK_N, D], KV_SMEM)
    v16_smem = gl.allocate_shared_memory(gl.float16, [BLOCK_N, D], V16_SMEM)

    page_row = PAGE_TABLE + req.to(gl.int64) * stride_pt
    for st in gl.static_range(NUM_STAGES - 1):
        pages = _load_pages(page_row, blk_lo + st, blk_hi, seq_len, BLOCK_N, PAGE_SIZE, KV_LAYOUT)
        _issue_kv(
            k_smem, v_smem, K_CACHE, V_CACHE, pages, blk_lo + st, blk_hi, seq_len, st, kv_head,
            stride_kp, stride_ks, stride_kh, stride_vp, stride_vs, stride_vh, BLOCK_N, D, PAGE_SIZE,
            KV_LAYOUT)
    pages_ahead = _load_pages(
        page_row, blk_lo + NUM_STAGES - 1, blk_hi, seq_len, BLOCK_N, PAGE_SIZE, KV_LAYOUT)

    # Query rows: token-major, then the KV head's group of query heads.
    offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, KV_LAYOUT))
    offs_dq = gl.arange(0, D, gl.SliceLayout(0, KV_LAYOUT))
    tok_q = offs_m // GROUP
    q_ptr = Q + ((q_start + tok_q).to(gl.int64) * stride_qt
                 + (kv_head * GROUP + offs_m % GROUP) * stride_qh)[:, None] + offs_dq[None, :]
    q_smem.store(gl.load(q_ptr, mask=(tok_q < q_len)[:, None], other=0.0))
    gl.barrier()
    fence_async_shared()

    ROW_S: gl.constexpr = gl.SliceLayout(1, S_LAYOUT)
    q_pos = seq_len - q_len + gl.arange(0, BLOCK_M, ROW_S) // GROUP
    cols = gl.arange(0, BLOCK_N, gl.SliceLayout(0, S_LAYOUT))
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, ROW_S)
    l_i = gl.zeros([BLOCK_M], gl.float32, ROW_S)
    acc = gl.zeros([BLOCK_M, D], gl.float32, O_LAYOUT)

    # Masks only on [blk_lo, a) at the window's start and [b, blk_hi) at the causal edge.
    if HAS_WINDOW:
        first_full = gl.cdiv(gl.maximum(seq_len - 1 - window_left, 0), BLOCK_N)
    else:
        first_full = 0
    first_edge = (seq_len - q_len) // BLOCK_N
    a = gl.minimum(gl.maximum(first_full, blk_lo), blk_hi)
    b = gl.minimum(gl.maximum(first_edge, a), blk_hi)
    bounds = (blk_lo, a, b, blk_hi)
    for r in gl.static_range(3):
        m_i, l_i, acc, pages_ahead = _attend_range(
            bounds[r], bounds[r + 1], blk_lo, blk_hi, m_i, l_i, acc, pages_ahead, q_smem, k_smem,
            v_smem, v16_smem, K_CACHE, V_CACHE, page_row, seq_len, kv_head, q_pos, cols,
            window_left, sm_scale_log2, stride_kp, stride_ks, stride_kh, stride_vp, stride_vs,
            stride_vh, r != 1, HAS_WINDOW, BLOCK_M, BLOCK_N, D, PAGE_SIZE, NUM_STAGES, S_LAYOUT,
            P_LAYOUT, KV_LAYOUT)
    async_copy.wait_group(0)

    if num_splits == 1:
        _store_output(
            O, q_start, q_len, kv_head, stride_ot, stride_oh, l_i, acc, GROUP, BLOCK_M, D, O_LAYOUT)
        return

    _store_partial(
        WS_O, WS_ML, split_id * num_kv_heads + kv_head, m_i, l_i, acc, BLOCK_M, D, O_LAYOUT)


@gluon.jit
def _combine_load(
    WS_O, WS_ML, first_split_id, num_splits, num_kv_heads, kv_head, row, c0, cols,
    ROW_L: gl.constexpr, BLOCK_M: gl.constexpr, D: gl.constexpr, CHUNK: gl.constexpr,
    UNROLL: gl.constexpr,
):
    """Row maxima, sums and accumulators of splits [c0, c0 + UNROLL * CHUNK)."""
    ms = ()
    ls = ()
    os = ()
    for u in gl.static_range(UNROLL):
        j = c0 + u * CHUNK + gl.arange(0, CHUNK, ROW_L)
        live = j < num_splits
        slot = ((first_split_id + j) * num_kv_heads + kv_head).to(gl.int64)
        ml = WS_ML + slot * (2 * BLOCK_M) + row
        ms = ms + (gl.load(ml, mask=live, other=float("-inf")),)
        ls = ls + (gl.load(ml + BLOCK_M, mask=live, other=0.0),)
        os = os + (gl.load(WS_O + slot[:, None] * (BLOCK_M * D) + row * D + cols[None, :],
                           mask=live[:, None], other=0.0),)
    return ms, ls, os


@gluon.jit
def _combine_add(ms, ls, os, m_safe, sm_scale_log2, l_sum, o_sum, UNROLL: gl.constexpr):
    # Splits past the last one add exact zeros.
    for u in gl.static_range(UNROLL):
        w = gl.exp2((ms[u] - m_safe) * sm_scale_log2)
        l_sum += ls[u] * w
        o_sum += os[u] * w[:, None]
    return l_sum, o_sum


@gluon.jit
def _paged_verify_combine_kernel(
    O,
    WS_O,
    WS_ML,
    SPLIT_INFO,  # [batch * num_kv_heads, 2] int32: first split, number of splits
    CU_SEQLENS_Q,
    sm_scale_log2,
    stride_ot,
    stride_oh,
    GROUP: gl.constexpr,
    D: gl.constexpr,
    BLOCK_M: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    CHUNK: gl.constexpr,
    UNROLL: gl.constexpr,
):
    """One query row of one (request, KV head): the FP32 merge of its split partials, each of
    CHUNK lanes summing its splits in order, then a fixed-shape reduction (independent of
    scheduling and UNROLL)."""
    req = gl.program_id(0)
    kv_head = gl.program_id(1)
    row = gl.program_id(2)
    num_kv_heads = gl.num_programs(1)
    q_start = gl.load(CU_SEQLENS_Q + req)
    q_len = gl.load(CU_SEQLENS_Q + req + 1) - q_start
    _gdc("griddepcontrol.wait; // $0")
    info = SPLIT_INFO + (req * num_kv_heads + kv_head) * 2
    first_split_id = gl.load(info)
    num_splits = gl.load(info + 1)
    tok = row // GROUP
    # A single split wrote its rows itself.
    if (num_splits == 1) | (tok >= q_len):
        return

    LAYOUT: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
    ROW_L: gl.constexpr = gl.SliceLayout(1, LAYOUT)
    j_all = gl.arange(0, MAX_SPLITS, gl.BlockedLayout([max(MAX_SPLITS // 128, 1)], [32], [4], [0]))
    slot_all = ((first_split_id + j_all) * num_kv_heads + kv_head).to(gl.int64)
    cols = gl.arange(0, D, gl.SliceLayout(0, LAYOUT))
    # The first loads are all in flight before any is used.
    m_all = gl.load(WS_ML + slot_all * (2 * BLOCK_M) + row, mask=j_all < num_splits, other=float("-inf"))
    ms, ls, os = _combine_load(
        WS_O, WS_ML, first_split_id, num_splits, num_kv_heads, kv_head, row, 0, cols, ROW_L,
        BLOCK_M, D, CHUNK, UNROLL)
    m_max = gl.max(m_all, 0)
    m_safe = gl.where(m_max == float("-inf"), 0.0, m_max)
    l_sum, o_sum = _combine_add(
        ms, ls, os, m_safe, sm_scale_log2, gl.zeros([CHUNK], gl.float32, ROW_L),
        gl.zeros([CHUNK, D], gl.float32, LAYOUT), UNROLL)
    for c0 in range(UNROLL * CHUNK, num_splits, UNROLL * CHUNK):
        ms, ls, os = _combine_load(
            WS_O, WS_ML, first_split_id, num_splits, num_kv_heads, kv_head, row, c0, cols, ROW_L,
            BLOCK_M, D, CHUNK, UNROLL)
        l_sum, o_sum = _combine_add(ms, ls, os, m_safe, sm_scale_log2, l_sum, o_sum, UNROLL)
    l_tot = gl.sum(l_sum, 0)
    o = gl.sum(o_sum, 0)
    # FA3 writes zeros for a row without keys.
    inv = gl.where((l_tot == 0.0) | (l_tot != l_tot), 0.0, 1.0 / l_tot)
    o_ptr = O + (q_start + tok).to(gl.int64) * stride_ot + (kv_head * GROUP + row % GROUP) * stride_oh
    gl.store(o_ptr + cols, (o * inv).to(O.dtype.element_ty))


class PagedVerifyAttentionWorkspace:
    """FP32 split partials for :func:`paged_verify_attention`, for up to
    ``max_batch`` requests. Launches on one stream may share it."""

    def __init__(self, device, num_kv_heads: int, head_dim: int, max_batch: int):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.num_kv_heads = num_kv_heads
        self.max_batch = max_batch
        # Splits per KV head: one wave of the four CTAs an SM holds, and at
        # least one more than the requests (each gets a split of its own).
        self.num_ctas = max(1, 4 * sms // num_kv_heads)
        slots = max(self.num_ctas, max_batch + 1) * num_kv_heads
        self.partial_o = torch.empty((slots, BLOCK_M, head_dim), dtype=torch.float32, device=device)
        self.partial_ml = torch.empty((slots, 2, BLOCK_M), dtype=torch.float32, device=device)
        self.split_info = torch.empty((max_batch * num_kv_heads, 2), dtype=torch.int32, device=device)


def paged_verify_attention_supported(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, max_seqlen_q: int,
) -> bool:
    """Shapes, dtypes and devices the kernel handles; callers fall back otherwise."""
    if not (q.is_cuda and torch.cuda.get_device_capability(q.device) == (9, 0)):
        return False
    fp8 = torch.float8_e4m3fn
    if q.dtype != fp8 or k_cache.dtype != fp8 or v_cache.dtype != fp8:
        return False
    if q.dim() != 3 or k_cache.dim() != 4 or v_cache.shape != k_cache.shape:
        return False
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = k_cache.shape[2]
    if head_dim not in (64, 128) or k_cache.shape[3] != head_dim or num_q_heads % num_kv_heads:
        return False
    # A request's query rows (tokens x the KV head's query heads) fill one tile.
    if not 1 <= max_seqlen_q * (num_q_heads // num_kv_heads) <= BLOCK_M:
        return False
    return (q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
            and k_cache.stride(-2) == head_dim and v_cache.stride(-2) == head_dim)


def paged_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window_left: int,
    workspace: PagedVerifyAttentionWorkspace,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal attention of each request's ``cu_seqlens_q`` query block to its first
    ``cache_seqlens`` cached keys (its own last), as ``flash_attn_with_kvcache(...,
    causal=True, window_size=(window_left, 0))`` computes it with E4M3 queries and cache and
    unit descales. ``window_left < 0``: no window."""
    tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    batch = cache_seqlens.shape[0]
    num_ctas = max(workspace.num_ctas, batch + 1)
    if batch > workspace.max_batch or num_kv_heads != workspace.num_kv_heads:
        raise ValueError("paged_verify_attention: workspace too small for this batch")
    if out is None:
        out = torch.empty((tokens, num_q_heads, head_dim), dtype=torch.bfloat16, device=q.device)
    sm_scale_log2 = softmax_scale * math.log2(math.e)
    _paged_verify_attn_kernel[(num_kv_heads, num_ctas)](
        q, k_cache, v_cache, out, page_table, cache_seqlens, cu_seqlens_q,
        workspace.partial_o, workspace.partial_ml, workspace.split_info,
        batch, num_ctas, sm_scale_log2, window_left,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        out.stride(0), out.stride(1), page_table.stride(0),
        GROUP=num_q_heads // num_kv_heads,
        D=head_dim,
        PAGE_SIZE=k_cache.shape[1],
        MAX_BATCH=max(triton.next_power_of_2(batch), 32),
        HAS_WINDOW=window_left >= 0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NUM_STAGES=NUM_STAGES,
        MIN_BLOCKS_PER_SPLIT=MIN_BLOCKS_PER_SPLIT,
        MAX_SPLITS=MAX_SPLITS,
        num_warps=4,
        maxnreg=128,
        launch_pdl=True,
    )
    # Chunks loaded at a time: about as many as one request's splits.
    unroll = 1 << max(min(num_ctas // batch, MAX_SPLITS) // COMBINE_CHUNK, 1).bit_length() - 1
    _paged_verify_combine_kernel[(batch, num_kv_heads, BLOCK_M)](
        out, workspace.partial_o, workspace.partial_ml, workspace.split_info, cu_seqlens_q,
        sm_scale_log2, out.stride(0), out.stride(1),
        GROUP=num_q_heads // num_kv_heads,
        D=head_dim,
        BLOCK_M=BLOCK_M,
        MAX_SPLITS=MAX_SPLITS,
        CHUNK=COMBINE_CHUNK,
        UNROLL=unroll,
        num_warps=4,
        launch_pdl=True,
    )
    return out
