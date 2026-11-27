import logging
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.prompt_lookup import (
    _LOOKUP_MAX_AGREEMENT,
    PROMPT_LOOKUP_SCAN_BLOCK,
)

logger = logging.getLogger(__name__)
_LOOKUP_MIN_AGREEMENT = 8
_FILL_KEEP_PROB = 0.5
_FILL_MIN_AGREEMENT = 4
PROMPT_LOOKUP_POOL_ENTRIES = 1024


def log_prompt_lookup_graft_policy(*, far_distance: Optional[int], block_size: int):
    """The startup line."""
    logger.info(
        "DFLASH prompt lookup graft: agreement at least %d, far distance %s (the "
        "drafter's context window), first block %d rows, greedy tail steps only; "
        "then, where the drafter gives path scores and neither the graft nor a "
        "copy unit took the row, the unsure-slot fill: theta %g (slots after the "
        "path's P(slots 1..k all pass) falls under it) from the request's own "
        "text at floor %d, else chained from the request's own pool of the "
        "target's argmax at its earlier verify rows (%d entries); inputs the "
        "request's own history, drafter scores and verify rows only, no batch "
        "size, running count or queue",
        _LOOKUP_MIN_AGREEMENT,
        "none" if far_distance is None else far_distance,
        block_size,
        _FILL_KEEP_PROB,
        _FILL_MIN_AGREEMENT,
        PROMPT_LOOKUP_POOL_ENTRIES,
    )


@triton.jit
def _graft_kernel(
    table_ptr,
    table_stride,
    rows_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    draft_stride,
    scratch_ptr,
    scratch_stride,
    n_blocks,
    far_distance,
    vocab_size,
    grafted_ptr,
    MIN_AGREEMENT: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOTS_PO2: tl.constexpr,
    BLOCKS_PO2: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.load(seq_lens_ptr + b).to(tl.int64) + 1
    row_ptr = table_ptr + tl.load(rows_ptr + b).to(tl.int64) * table_stride
    draft_row = draft_tokens_ptr + b * draft_stride
    bonus = tl.load(draft_row)
    blocks = tl.arange(0, BLOCKS_PO2)
    score = tl.max(
        tl.load(
            scratch_ptr + b * scratch_stride + blocks, mask=blocks < n_blocks, other=0
        ),
        axis=0,
    )
    agreement = score >> 32
    end = score & 0xFFFFFFFF
    slots = tl.arange(0, SLOTS_PO2)
    pos = end + slots
    look = tl.load(row_ptr + pos, mask=pos < h - 1, other=0).to(tl.int64)
    look = tl.where(pos == h - 1, bonus, look)
    bad = (slots < NUM_SLOTS) & (pos < h) & ((look < 0) | (look >= vocab_size))
    k = tl.minimum(
        tl.minimum(h - end, NUM_SLOTS), tl.min(tl.where(bad, slots, NUM_SLOTS))
    )
    d1 = tl.load(draft_row + 1)
    l1 = tl.sum(tl.where(slots == 0, look, 0))
    first_agrees = l1 == d1
    far = h - end > far_distance
    graft = (agreement >= MIN_AGREEMENT) & (first_agrees | far)
    tl.store(draft_row + 1 + slots, look, mask=graft & (slots < k))
    tl.store(grafted_ptr + b, tl.where(graft, k, 0).to(tl.int32))


def prompt_lookup_graft(
    table: torch.Tensor,
    rows: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    scratch: torch.Tensor,
    *,
    far_distance: int,
    vocab_size: int,
) -> torch.Tensor:
    """Graft lookup tokens from the scan's `scratch` into draft_tokens[:, 1:] in place;
    returns (bs,) int32 slots grafted per row, 0 where none. draft_tokens[b, 0] is the
    bonus at seq_lens[b], after the table's committed tokens."""
    bs, block_size = draft_tokens.shape
    n_blocks = scratch.shape[1]
    grafted = torch.empty((bs,), dtype=torch.int32, device=draft_tokens.device)
    _graft_kernel[(bs,)](
        table,
        table.stride(0),
        rows,
        seq_lens,
        draft_tokens,
        draft_tokens.stride(0),
        scratch,
        scratch.stride(0),
        n_blocks,
        far_distance,
        vocab_size,
        grafted,
        MIN_AGREEMENT=_LOOKUP_MIN_AGREEMENT,
        NUM_SLOTS=block_size - 1,
        SLOTS_PO2=triton.next_power_of_2(block_size - 1),
        BLOCKS_PO2=triton.next_power_of_2(n_blocks),
    )
    return grafted


@triton.jit
def _kept_slots(
    path_scores_ptr,
    b,
    LOG_KEEP: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOTS_PO2: tl.constexpr,
):
    slots = tl.arange(0, SLOTS_PO2)
    c = tl.load(
        path_scores_ptr + b * NUM_SLOTS + slots, mask=slots < NUM_SLOTS, other=0.0
    )
    keep = (slots < NUM_SLOTS) & (c >= LOG_KEEP)
    return tl.sum(keep.to(tl.int32), axis=0)


@triton.jit
def _fill_scan_kernel(
    table_ptr,
    table_stride,
    rows_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    draft_stride,
    path_scores_ptr,
    grafted_ptr,
    granted_ptr,
    scratch_ptr,
    scratch_stride,
    LOG_KEEP: tl.constexpr,
    MIN_AGREEMENT: tl.constexpr,
    MAX_AGREEMENT: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOTS_PO2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    out_ptr = scratch_ptr + b * scratch_stride + blk
    h = tl.load(seq_lens_ptr + b).to(tl.int64) + 1
    kept = _kept_slots(path_scores_ptr, b, LOG_KEEP, NUM_SLOTS, SLOTS_PO2)
    skip = (
        (tl.load(grafted_ptr + b) != 0)
        | (tl.load(granted_ptr + b) != 0)
        | (kept == NUM_SLOTS)
    )
    if skip | (blk * BLOCK >= h - 1):
        tl.store(out_ptr, tl.zeros((), tl.int64))
        return
    row_ptr = table_ptr + tl.load(rows_ptr + b).to(tl.int64) * table_stride
    draft_row = draft_tokens_ptr + b * draft_stride
    bonus = tl.load(draft_row)
    ends = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = ends < h - 1
    agreement = tl.zeros((BLOCK,), tl.int64)
    for i in tl.static_range(MAX_AGREEMENT):
        drafted = tl.load(draft_row + kept - i, mask=kept > i, other=0)
        pos = h + kept - 1 - i
        held = tl.load(row_ptr + pos, mask=(kept < i) & (pos >= 0), other=-1)
        want = tl.where(kept > i, drafted, tl.where(kept == i, bonus, held))
        live = live & (ends - i >= 0)
        tok = tl.load(row_ptr + ends - i, mask=live, other=0)
        live = live & (tok == want)
        agreement += live.to(tl.int64)
    score = tl.where(agreement >= MIN_AGREEMENT, (agreement << 32) | ends, 0)
    tl.store(out_ptr, tl.max(score, axis=0))


@triton.jit
def _pool_entry(prev, cur, POOL_ENTRIES: tl.constexpr):
    key = prev.to(tl.int64) * 1000003 + cur.to(tl.int64)
    return (key ^ (key >> 10) ^ (key >> 20)) & (POOL_ENTRIES - 1)


@triton.jit
def _fill_kernel(
    table_ptr,
    table_stride,
    rows_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    draft_stride,
    path_scores_ptr,
    scratch_ptr,
    scratch_stride,
    grafted_ptr,
    granted_ptr,
    filled_through_ptr,
    pool_ptr,
    n_blocks,
    vocab_size,
    LOG_KEEP: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOTS_PO2: tl.constexpr,
    BLOCKS_PO2: tl.constexpr,
    POOL_ENTRIES: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.load(seq_lens_ptr + b).to(tl.int64) + 1
    row_ptr = table_ptr + tl.load(rows_ptr + b).to(tl.int64) * table_stride
    draft_row = draft_tokens_ptr + b * draft_stride
    bonus = tl.load(draft_row)
    kept = _kept_slots(path_scores_ptr, b, LOG_KEEP, NUM_SLOTS, SLOTS_PO2)
    blocks = tl.arange(0, BLOCKS_PO2)
    score = tl.max(
        tl.load(
            scratch_ptr + b * scratch_stride + blocks, mask=blocks < n_blocks, other=0
        ),
        axis=0,
    )
    start = (score & 0xFFFFFFFF) + 1
    slots = tl.arange(0, SLOTS_PO2)
    pos = start + slots
    look = tl.load(row_ptr + pos, mask=pos < h - 1, other=0).to(tl.int64)
    look = tl.where(pos == h - 1, bonus, look)
    drafted = tl.load(
        draft_row + 1 + pos - h, mask=(pos >= h) & (pos < h + kept), other=0
    )
    look = tl.where(pos >= h, drafted, look)
    room = NUM_SLOTS - kept
    bad = (slots < room) & (pos < h + kept) & ((look < 0) | (look >= vocab_size))
    n = tl.minimum(
        tl.minimum(h + kept - start, room), tl.min(tl.where(bad, slots, NUM_SLOTS))
    )
    n = tl.where(score > 0, n, 0)
    tl.store(draft_row + 1 + kept + slots, look, mask=slots < n)
    pool_row = pool_ptr + tl.load(rows_ptr + b).to(tl.int64) * (POOL_ENTRIES * 3)
    prev = tl.load(row_ptr + h - 2, mask=h >= 2, other=-1).to(tl.int64)
    prev = tl.where(
        kept > 0, tl.load(draft_row + kept - 1, mask=kept > 0, other=0), prev
    )
    cur = tl.load(draft_row + kept)
    live = (
        (score == 0) & (tl.load(grafted_ptr + b) == 0) & (tl.load(granted_ptr + b) == 0)
    )
    for s in tl.static_range(NUM_SLOTS):
        live = live & (s < room)
        entry = pool_row + _pool_entry(prev, cur, POOL_ENTRIES) * 3
        held_prev = tl.load(entry, mask=live, other=-1)
        held_cur = tl.load(entry + 1, mask=live, other=-1)
        value = tl.load(entry + 2, mask=live, other=-1).to(tl.int64)
        live = live & (held_prev == prev) & (held_cur == cur)
        tl.store(draft_row + 1 + kept + s, value, mask=live)
        n += live.to(n.dtype)
        prev = cur
        cur = value
    last = tl.where(n > 0, kept + n, 0)
    last = tl.where(tl.load(grafted_ptr + b) != 0, NUM_SLOTS, last)
    tl.store(filled_through_ptr + b, last.to(tl.int32))


def prompt_lookup_fill(
    table: torch.Tensor,
    rows: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    scratch: torch.Tensor,
    *,
    path_scores: torch.Tensor,
    grafted: torch.Tensor,
    granted: torch.Tensor,
    filled_through: torch.Tensor,
    pool: torch.Tensor,
    vocab_size: int,
) -> None:
    """Fill the drafter's unsure slots of draft_tokens[:, 1:] in place from the
    request's own text, else from its pool; overwrites scratch. path_scores is
    contiguous fp32 (bs, block_size - 1). Writes filled_through (bs,) int32:
    block_size - 1 if grafted, K + fill length if filled, else 0."""
    bs, block_size = draft_tokens.shape
    n_blocks = scratch.shape[1]
    common = dict(
        table_ptr=table,
        table_stride=table.stride(0),
        rows_ptr=rows,
        seq_lens_ptr=seq_lens,
        draft_tokens_ptr=draft_tokens,
        draft_stride=draft_tokens.stride(0),
        path_scores_ptr=path_scores,
        scratch_ptr=scratch,
        scratch_stride=scratch.stride(0),
        LOG_KEEP=math.log(_FILL_KEEP_PROB),
        NUM_SLOTS=block_size - 1,
        SLOTS_PO2=triton.next_power_of_2(block_size - 1),
    )
    _fill_scan_kernel[(bs, n_blocks)](
        **common,
        grafted_ptr=grafted,
        granted_ptr=granted,
        MIN_AGREEMENT=_FILL_MIN_AGREEMENT,
        MAX_AGREEMENT=_LOOKUP_MAX_AGREEMENT,
        BLOCK=PROMPT_LOOKUP_SCAN_BLOCK,
    )
    _fill_kernel[(bs,)](
        **common,
        grafted_ptr=grafted,
        granted_ptr=granted,
        filled_through_ptr=filled_through,
        pool_ptr=pool,
        n_blocks=n_blocks,
        vocab_size=vocab_size,
        BLOCKS_PO2=triton.next_power_of_2(n_blocks),
        POOL_ENTRIES=pool.shape[1],
    )


@triton.jit
def _pool_insert_kernel(
    pool_ptr,
    rows_ptr,
    draft_tokens_ptr,
    draft_stride,
    target_predict_ptr,
    accept_lens_ptr,
    BLOCK: tl.constexpr,
    BLOCK_PO2: tl.constexpr,
    POOL_ENTRIES: tl.constexpr,
):
    b = tl.program_id(0)
    pool_row = pool_ptr + tl.load(rows_ptr + b).to(tl.int64) * (POOL_ENTRIES * 3)
    draft_row = draft_tokens_ptr + b * draft_stride
    j = tl.arange(0, BLOCK_PO2)
    write = (j < BLOCK) & (j >= tl.load(accept_lens_ptr + b) + 2)
    prev = tl.load(draft_row + j - 1, mask=write, other=0)
    cur = tl.load(draft_row + j, mask=write, other=0)
    value = tl.load(target_predict_ptr + b * BLOCK + j, mask=write, other=0)
    entry = _pool_entry(prev, cur, POOL_ENTRIES)
    later = (entry[:, None] == entry[None, :]) & write[None, :]
    later = later & (j[None, :] > j[:, None])
    write = write & (tl.max(later.to(tl.int32), axis=1) == 0)
    ptr = pool_row + entry * 3
    tl.store(ptr, prev.to(tl.int32), mask=write)
    tl.store(ptr + 1, cur.to(tl.int32), mask=write)
    tl.store(ptr + 2, value.to(tl.int32), mask=write)


def prompt_lookup_pool_insert(
    pool: torch.Tensor,
    rows: torch.Tensor,
    draft_tokens: torch.Tensor,
    target_predict: torch.Tensor,
    accept_lens: torch.Tensor,
) -> None:
    """After a greedy accept, store (x[j - 1], x[j]) -> argmax p[j] in pool[rows[b]]
    for rows j past the accept; pool is (rows, entries, 3) int32, -1 empty."""
    bs, block_size = draft_tokens.shape
    _pool_insert_kernel[(bs,)](
        pool,
        rows,
        draft_tokens,
        draft_tokens.stride(0),
        target_predict,
        accept_lens,
        BLOCK=block_size,
        BLOCK_PO2=triton.next_power_of_2(block_size),
        POOL_ENTRIES=pool.shape[1],
    )
