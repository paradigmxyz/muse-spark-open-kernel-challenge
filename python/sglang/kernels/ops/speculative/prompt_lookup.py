"""Prompt-lookup drafting over a per-request token history (Triton)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_POSITION_BITS = 24
MAX_LOOKUP_HISTORY_WIDTH = 1 << _POSITION_BITS
_MATCH_BLOCK = 1024


@triton.jit
def _record_tokens_kernel(
    history_ptr,
    history_stride,
    history_width,
    rows_ptr,
    starts_ptr,
    tokens_ptr,
    tokens_stride,
    lens_ptr,
    start_offset,
    num_cols,
    HAS_LENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.load(rows_ptr + pid).to(tl.int64)
    start = tl.load(starts_ptr + pid).to(tl.int64) + start_offset
    cols = tl.arange(0, BLOCK)
    mask = (cols < num_cols) & (start + cols < history_width)
    if HAS_LENS:
        mask = mask & (cols < tl.load(lens_ptr + pid))
    tokens = tl.load(tokens_ptr + pid * tokens_stride + cols, mask=mask)
    tl.store(
        history_ptr + row * history_stride + start + cols,
        tokens.to(tl.int32),
        mask=mask,
    )


def record_tokens(
    *,
    history: torch.Tensor,
    rows: torch.Tensor,
    starts: torch.Tensor,
    tokens: torch.Tensor,
    lens: torch.Tensor | None = None,
    start_offset: int = 0,
) -> None:
    num_entries, num_cols = tokens.shape
    if num_entries == 0:
        return
    assert tokens.stride(1) == 1 and history.stride(1) == 1
    _record_tokens_kernel[(num_entries,)](
        history,
        history.stride(0),
        history.shape[1],
        rows,
        starts,
        tokens,
        tokens.stride(0),
        lens if lens is not None else rows,
        start_offset,
        num_cols,
        HAS_LENS=lens is not None,
        BLOCK=triton.next_power_of_2(num_cols),
        num_warps=1,
    )


@triton.jit
def _match_suffix_kernel(
    history_ptr,
    history_stride,
    rows_ptr,
    tails_ptr,
    best_keys_ptr,
    MIN_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    POSITION_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.load(rows_ptr + pid).to(tl.int64)
    tail = tl.load(tails_ptr + pid).to(tl.int64)
    base = history_ptr + row * history_stride
    starts = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = (starts >= MIN_MATCH) & (starts <= tail)
    match_lens = tl.zeros((BLOCK,), dtype=tl.int32)
    for k in tl.static_range(1, MAX_MATCH + 1):
        active = active & (starts >= k) & (tail + 1 >= k)
        candidate = tl.load(base + starts - k, mask=active, other=-1)
        current = tl.load(base + tail + 1 - k, mask=tail + 1 >= k, other=-2)
        active = active & (candidate == current)
        match_lens += active.to(tl.int32)
    keys = tl.where(
        match_lens >= MIN_MATCH,
        (match_lens << POSITION_BITS) | starts.to(tl.int32),
        -1,
    )
    best = tl.max(keys, axis=0)
    if best >= 0:
        tl.atomic_max(best_keys_ptr + pid, best)


@triton.jit
def _apply_lookup_drafts_kernel(
    history_ptr,
    history_stride,
    rows_ptr,
    tails_ptr,
    best_keys_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    num_drafts,
    vocab_size,
    POSITION_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.load(rows_ptr + pid).to(tl.int64)
    tail = tl.load(tails_ptr + pid).to(tl.int64)
    best = tl.load(best_keys_ptr + pid)
    tl.store(best_keys_ptr + pid, -1)
    start = (best & ((1 << POSITION_BITS) - 1)).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_block = cols < num_drafts
    use = in_block & (best >= 0) & (start + cols <= tail)
    lookup = tl.load(
        history_ptr + row * history_stride + start + cols, mask=use, other=-1
    )
    use = use & (lookup >= 0) & (lookup < vocab_size)
    out_ptrs = draft_tokens_ptr + pid * draft_tokens_stride + 1 + cols
    drafts = tl.load(out_ptrs, mask=in_block, other=0)
    tl.store(out_ptrs, tl.where(use, lookup.to(drafts.dtype), drafts), mask=in_block)


def propose_prompt_lookup_drafts(
    *,
    history: torch.Tensor,
    rows: torch.Tensor,
    tails: torch.Tensor,
    best_keys: torch.Tensor,
    draft_tokens: torch.Tensor,
    max_tail: int,
    vocab_size: int,
    min_match: int,
    max_match: int,
) -> None:
    bs, block_size = draft_tokens.shape
    if bs == 0 or block_size < 2:
        return
    assert draft_tokens.stride(1) == 1 and history.stride(1) == 1
    assert history.shape[1] <= MAX_LOOKUP_HISTORY_WIDTH and max_match < 128
    num_tiles = triton.cdiv(min(max_tail, history.shape[1] - 1) + 1, _MATCH_BLOCK)
    _match_suffix_kernel[(bs, num_tiles)](
        history,
        history.stride(0),
        rows,
        tails,
        best_keys,
        MIN_MATCH=min_match,
        MAX_MATCH=max_match,
        POSITION_BITS=_POSITION_BITS,
        BLOCK=_MATCH_BLOCK,
        num_warps=4,
    )
    _apply_lookup_drafts_kernel[(bs,)](
        history,
        history.stride(0),
        rows,
        tails,
        best_keys,
        draft_tokens,
        draft_tokens.stride(0),
        block_size - 1,
        vocab_size,
        POSITION_BITS=_POSITION_BITS,
        BLOCK=triton.next_power_of_2(block_size - 1),
        num_warps=1,
    )
