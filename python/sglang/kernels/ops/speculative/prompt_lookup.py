"""Prompt-lookup drafting kernels.

Each request keeps its token history in a row of ``history`` (``[pool, width]``
int32, indexed by ``req_pool_idx`` and absolute position). For a speculative
block ``[anchor, d_1, ..., d_{n-1}]`` whose anchor sits at position ``seq_len``,
``prompt_lookup_search`` finds the latest earlier position ``j`` whose suffix
matches the suffix ending at the anchor (longest match wins, capped at
``max_match``), and ``prompt_lookup_apply`` proposes ``history[j + 1:]`` in
place of the model drafts when the match is long enough. When the match ends
less than a block before the anchor the context is repeating with that period,
and the proposal continues the repeat. ``apply`` also records
the anchor and the final drafts into ``history``: accepted drafts become the
committed tokens at those positions, and anything past the accepted prefix is
overwritten before it can be read.
"""

import torch
import triton
import triton.language as tl

# best = match_len << _POS_BITS | position, so positions must stay below 2**_POS_BITS.
_POS_BITS = 22
_POS_MASK = (1 << _POS_BITS) - 1
MAX_POSITIONS = 1 << _POS_BITS


@triton.jit
def _prompt_lookup_search_kernel(
    history_ptr,
    history_stride,
    req_pool_indices_ptr,
    seq_lens_ptr,
    anchors_ptr,
    best_ptr,
    MAX_MATCH: tl.constexpr,
    POS_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    end = tl.load(seq_lens_ptr + row).to(tl.int32)
    if start >= end:
        return
    base = history_ptr + tl.load(req_pool_indices_ptr + row).to(tl.int64) * history_stride
    anchor = tl.load(anchors_ptr + row).to(tl.int32)

    pos = start + tl.arange(0, BLOCK)
    alive = pos < end
    alive = alive & (tl.load(base + pos, mask=alive, other=-1) == anchor)
    match_len = alive.to(tl.int32)
    for k in tl.static_range(1, MAX_MATCH):
        want = tl.load(base + end - k, mask=end >= k, other=-1)
        alive = alive & (pos >= k)
        alive = alive & (tl.load(base + pos - k, mask=alive, other=-2) == want)
        match_len += alive.to(tl.int32)

    score = tl.where(match_len > 0, (match_len << POS_BITS) | pos, 0)
    best = tl.max(score, axis=0)
    if best > 0:
        tl.atomic_max(best_ptr + row, best)


@triton.jit
def _prompt_lookup_apply_kernel(
    history_ptr,
    history_stride,
    history_width,
    req_pool_indices_ptr,
    seq_lens_ptr,
    tokens_ptr,
    tokens_stride,
    best_ptr,
    min_match,
    min_match_agree,
    num_tokens,
    ENABLE: tl.constexpr,
    POS_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    end = tl.load(seq_lens_ptr + row).to(tl.int32)
    base = history_ptr + tl.load(req_pool_indices_ptr + row).to(tl.int64) * history_stride
    cols = tl.arange(0, BLOCK)
    in_block = cols < num_tokens
    tokens = tl.load(tokens_ptr + row * tokens_stride + cols, mask=in_block, other=0)

    if ENABLE:
        best = tl.load(best_ptr + row)
        tl.store(best_ptr + row, 0)
        match_len = best >> POS_BITS
        pos = best & ((1 << POS_BITS) - 1)
        # A match that ends less than a block before the anchor means the
        # context repeats with that period (a loop near the end), so the
        # continuation wraps around the period instead of running past the
        # anchor. Longer periods read ``history[pos + cols]`` as before.
        period = tl.maximum(end - pos, 1)
        src = pos + 1 + tl.maximum(cols - 1, 0) % period
        drafts = in_block & (cols >= 1)
        anchor = tl.sum(tl.where(cols == 0, tokens, 0), axis=0)
        found = tl.load(base + src, mask=drafts & (src < end), other=0)
        found = tl.where(src == end, anchor, found).to(tokens.dtype)
        agree = tl.sum(tl.where((cols == 1) & (found == tokens), 1, 0), axis=0) > 0
        looping = period < num_tokens - 1
        use = (match_len >= min_match) | (
            (match_len >= min_match_agree) & (agree | looping)
        )
        use = use & (match_len > 0)
        tokens = tl.where(drafts & use, found, tokens)
        tl.store(
            tokens_ptr + row * tokens_stride + cols, tokens, mask=in_block & (cols >= 1)
        )

    dst = end + cols
    tl.store(base + dst, tokens.to(tl.int32), mask=in_block & (dst < history_width))


def prompt_lookup_search(
    history: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    anchors: torch.Tensor,
    best: torch.Tensor,
    max_seq_len: int,
    max_match: int,
    block: int = 1024,
) -> None:
    """Accumulate the best ``(match_len, position)`` per row into ``best``,
    which must be zero on entry; ``max_seq_len`` bounds ``seq_lens`` from above."""
    bs = seq_lens.shape[0]
    if bs == 0 or max_seq_len <= 0:
        return
    assert history.shape[1] <= _POS_MASK
    grid = (bs, triton.cdiv(max_seq_len, block))
    _prompt_lookup_search_kernel[grid](
        history,
        history.stride(0),
        req_pool_indices,
        seq_lens,
        anchors,
        best,
        MAX_MATCH=max_match,
        POS_BITS=_POS_BITS,
        BLOCK=block,
    )


def prompt_lookup_apply(
    history: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    tokens: torch.Tensor,
    best: torch.Tensor,
    min_match: int,
    min_match_agree: int,
    enable: bool,
) -> None:
    """Swap in the lookup proposal for rows whose match qualifies (when
    ``enable``; ``best`` is reset to zero), then record ``tokens`` into
    ``history`` at ``seq_lens``."""
    bs, num_tokens = tokens.shape
    if bs == 0:
        return
    _prompt_lookup_apply_kernel[(bs,)](
        history,
        history.stride(0),
        history.shape[1],
        req_pool_indices,
        seq_lens,
        tokens,
        tokens.stride(0),
        best,
        min_match,
        min_match_agree,
        num_tokens,
        ENABLE=enable,
        POS_BITS=_POS_BITS,
        BLOCK=triton.next_power_of_2(num_tokens),
    )
