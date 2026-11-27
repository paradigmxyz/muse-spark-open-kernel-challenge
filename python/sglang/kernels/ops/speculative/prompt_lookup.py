"""Request-local prompt lookup for block drafters (n-grams of a request's own tokens).

``history`` is ``[req_pool_size, max_context_len]`` int32 indexed like
``req_to_token``: row ``req_pool_idx`` holds the request's token ids by position.
Only positions up to the current bonus token are ever read, so stale tokens of
rejected drafts beyond it are harmless.
"""

import torch
import triton
import triton.language as tl

# Longest suffix compared; a match this long overrides the drafter outright.
PROMPT_LOOKUP_MAX_MATCH = 16
_MATCH_BLOCK = 1024


@triton.jit
def _prompt_lookup_match_kernel(
    hist_ptr,
    req_pool_ptr,
    lens_ptr,
    best_ptr,
    hist_stride,
    max_len,
    MAX_MATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """best[r] = max over p < L of (match_len(p) << 32 | p), where match_len(p)
    counts how many tokens ending at p equal the suffix ending at L (the bonus)."""
    r = tl.program_id(0)
    blk = tl.program_id(1)
    slot = tl.load(req_pool_ptr + r).to(tl.int64)
    last = tl.load(lens_ptr + r).to(tl.int64)
    base = hist_ptr + slot * hist_stride
    offs = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    alive = (offs < last) & (last < max_len)
    match = tl.zeros([BLOCK], dtype=tl.int64)
    for k in tl.static_range(MAX_MATCH):
        prev = offs - k
        live = alive & (prev >= 0)
        x = tl.load(base + prev, mask=live, other=-1)
        y = tl.load(
            base + last - k, mask=((last - k) >= 0) & (last < max_len), other=-2
        )
        alive = live & (x == y)
        match += alive.to(tl.int64)
    key = tl.where(match > 0, (match << 32) | offs, 0)
    tl.atomic_max(best_ptr + r, tl.max(key, axis=0))


@triton.jit
def _prompt_lookup_apply_kernel(
    hist_ptr,
    req_pool_ptr,
    lens_ptr,
    best_ptr,
    draft_ptr,
    hist_stride,
    draft_stride,
    block_size,
    min_match,
    MAX_MATCH: tl.constexpr,
    BS: tl.constexpr,
):
    """Overwrite draft[r, 1:] with the continuation after the best match when it
    is long enough and agrees with the drafter's first token (or is maximal).
    Continuations past the bonus repeat with the match period ``L - p``."""
    r = tl.program_id(0)
    key = tl.load(best_ptr + r)
    match = key >> 32
    pos = key & 0xFFFFFFFF
    slot = tl.load(req_pool_ptr + r).to(tl.int64)
    last = tl.load(lens_ptr + r).to(tl.int64)
    base = hist_ptr + slot * hist_stride
    period = tl.maximum(last - pos, 1)
    j = tl.arange(0, BS).to(tl.int64)
    cols = (j >= 1) & (j < block_size) & (match > 0)
    idx = pos + 1 + (tl.maximum(j - 1, 0) % period)
    cont = tl.load(base + idx, mask=cols, other=0).to(tl.int64)
    first = tl.load(base + pos + 1, mask=match > 0, other=-1).to(tl.int64)
    drafted = tl.load(draft_ptr + r * draft_stride + 1).to(tl.int64)
    use = (match >= min_match) & ((first == drafted) | (match >= MAX_MATCH))
    tl.store(
        draft_ptr + r * draft_stride + j,
        cont.to(draft_ptr.dtype.element_ty),
        mask=cols & use,
    )


def apply_prompt_lookup(
    history: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    min_match: int,
    replace: bool = True,
) -> None:
    """Record the bonus, replace drafts in place with history continuations where
    the lookup is confident, then record the block for the next step.

    ``draft_tokens`` is ``[bs, block]`` with the bonus token in column 0, at
    position ``prefix_lens`` (the committed length). ``replace=False`` only keeps
    the history current, for steps whose drafts must not change.
    """
    bs, block = draft_tokens.shape
    if bs == 0:
        return
    max_len = history.shape[1]
    rows = req_pool_indices.long()
    lens = prefix_lens.long()
    history[rows, lens.clamp(max=max_len - 1)] = draft_tokens[:, 0].to(torch.int32)
    if replace:
        _match_and_apply(history, rows, lens, draft_tokens, min_match)
    cols = torch.arange(block, device=lens.device)
    positions = (lens[:, None] + cols).clamp(max=max_len - 1)
    history[rows[:, None], positions] = draft_tokens.to(torch.int32)


def _match_and_apply(history, rows, lens, draft_tokens, min_match) -> None:
    bs, block = draft_tokens.shape
    max_len = history.shape[1]
    best = torch.zeros(bs, dtype=torch.int64, device=draft_tokens.device)
    _prompt_lookup_match_kernel[(bs, triton.cdiv(max_len, _MATCH_BLOCK))](
        history,
        rows,
        lens,
        best,
        history.stride(0),
        max_len,
        MAX_MATCH=PROMPT_LOOKUP_MAX_MATCH,
        BLOCK=_MATCH_BLOCK,
        num_warps=4,
    )
    _prompt_lookup_apply_kernel[(bs,)](
        history,
        rows,
        lens,
        best,
        draft_tokens,
        history.stride(0),
        draft_tokens.stride(0),
        block,
        min_match,
        MAX_MATCH=PROMPT_LOOKUP_MAX_MATCH,
        BS=triton.next_power_of_2(block),
        num_warps=1,
    )
