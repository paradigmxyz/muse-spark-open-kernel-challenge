# Changes: new file (2026-11-13), prompt-lookup drafts for DFLASH; 2026-11-15 the
# kernels clamp seq_len to [0, width] and skip rows outside the buffer.
"""Prompt-lookup drafting on the GPU for linear-chain speculative decoding.

Each request keeps its own token ids (prompt plus committed output) in one row
of a ``[rows, width]`` int32 buffer indexed by ``req_pool_idx``. Per decode step
the lookup finds, inside that row only, the most recent earlier position whose
preceding tokens match the longest suffix of the request's context (ending in
the pending bonus token), and proposes the tokens that followed it. Everything
stays on the device: no host sync and a fixed launch grid.
"""

import torch
import triton
import triton.language as tl

# The match key packs (match_len << POS_BITS) | position into one int32.
POS_BITS = 25
MAX_MATCH_CAP = 63


@triton.jit
def _prompt_lookup_match_kernel(
    tokens_ptr,  # [rows, width] int32
    keys_ptr,  # [cap_bs] int32, zero on entry (the select kernel resets it)
    draft_ptr,  # [bs, block] int64; column 0 is the bonus token
    draft_row_stride,
    seq_lens_ptr,  # [bs]
    req_pool_indices_ptr,  # [bs]
    width,
    rows,
    MIN_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    POS_BITS_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    # Every access stays inside this request's row, even for a length or slot
    # outside the buffer (such a request just gets no lookup draft).
    seq_len = tl.minimum(tl.maximum(tl.load(seq_lens_ptr + b).to(tl.int64), 0), width)
    start = blk.to(tl.int64) * BLOCK
    row = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    if (start >= seq_len) | (row < 0) | (row >= rows):
        return
    row_ptr = tokens_ptr + row * width
    bonus = tl.load(draft_ptr + b * draft_row_stride).to(tl.int32)

    # Candidate j: tokens[j - k] == context[seq_len - k] for k < match_len,
    # where context[seq_len] is the bonus token (not yet in the buffer).
    j = start + tl.arange(0, BLOCK)
    valid = j < seq_len
    tok = tl.load(row_ptr + j, mask=valid, other=-1)
    alive = valid & (tok == bonus)
    mlen = alive.to(tl.int32)
    for k in tl.static_range(1, MAX_MATCH):
        suf_ok = seq_len - k >= 0
        suf = tl.load(row_ptr + (seq_len - k), mask=suf_ok, other=-1)
        m = alive & (j - k >= 0) & suf_ok
        t = tl.load(row_ptr + (j - k), mask=m, other=-2)
        alive = m & (t == suf)
        mlen += alive.to(tl.int32)
    key = tl.where(mlen >= MIN_MATCH, (mlen << POS_BITS_C) | j.to(tl.int32), 0)
    best = tl.max(key, axis=0)
    tl.atomic_max(keys_ptr + b, best, mask=best > 0)


@triton.jit
def _prompt_lookup_select_kernel(
    tokens_ptr,  # [rows, width] int32
    keys_ptr,  # [cap_bs] int32, reset to zero here
    draft_ptr,  # [bs, block] int64; column 0 is the bonus token
    draft_row_stride,
    seq_lens_ptr,
    req_pool_indices_ptr,
    width,
    rows,
    block_size,
    MIN_MATCH: tl.constexpr,
    OVERRIDE_MATCH: tl.constexpr,
    POS_BITS_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    key = tl.load(keys_ptr + b)
    tl.store(keys_ptr + b, 0)
    mlen = key >> POS_BITS_C
    j = (key & ((1 << POS_BITS_C) - 1)).to(tl.int64)
    seq_len = tl.minimum(tl.maximum(tl.load(seq_lens_ptr + b).to(tl.int64), 0), width)
    row = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    row_ok = (row >= 0) & (row < rows)
    row = tl.where(row_ok, row, 0)
    row_ptr = tokens_ptr + row * width

    cols = tl.arange(0, BLOCK_K)
    in_block = cols < block_size
    draft_row = draft_ptr + b * draft_row_stride
    dflash = tl.load(draft_row + cols, mask=in_block, other=0)

    has_match = (mlen >= MIN_MATCH) & row_ok
    # The continuation of a match at j is tokens[j + 1 ...]; past the end of the
    # known context it repeats with period seq_len - j (seq_len - j >= 1).
    period = tl.maximum(seq_len - j, 1)
    k = tl.maximum(cols - 1, 0).to(tl.int64)
    idx = j + 1 + (k % period)
    ng_mask = has_match & in_block & (cols >= 1)
    ngram = tl.load(row_ptr + idx, mask=ng_mask & (idx < seq_len), other=0).to(tl.int64)
    # context[seq_len] is the bonus token, not yet recorded in the row.
    bonus = tl.sum(tl.where(cols == 0, dflash, 0), axis=0)
    ngram = tl.where(idx == seq_len, bonus, ngram)

    # Take the lookup chain when it agrees with the drafter's first token, or
    # when the match is long enough to override it.
    agree = tl.sum(tl.where((cols == 1) & ng_mask & (ngram == dflash), 1, 0), axis=0)
    use = has_match & ((agree > 0) | (mlen >= OVERRIDE_MATCH))
    out = tl.where(use & (cols >= 1), ngram, dflash)
    tl.store(draft_row + cols, out, mask=in_block & use)

    # Record the verify chain at its positions; committed positions are then
    # correct and the rest is overwritten by later steps before being read.
    pos = seq_len + cols
    tl.store(row_ptr + pos, out.to(tl.int32), mask=in_block & (pos < width) & row_ok)


def prompt_lookup_draft(
    *,
    tokens: torch.Tensor,
    keys: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    min_match: int,
    override_match: int,
    max_match: int,
    block: int = 1024,
) -> None:
    """In place: replace ``draft_tokens[:, 1:]`` with the prompt-lookup chain
    where it qualifies, and record the final chain in ``tokens``."""
    bs, block_size = draft_tokens.shape
    if bs == 0:
        return
    rows, width = tokens.shape
    assert width < (1 << POS_BITS) and 1 <= min_match <= max_match <= MAX_MATCH_CAP
    assert draft_tokens.stride(1) == 1
    _prompt_lookup_match_kernel[(bs, triton.cdiv(width, block))](
        tokens,
        keys,
        draft_tokens,
        draft_tokens.stride(0),
        seq_lens,
        req_pool_indices,
        width,
        rows,
        MIN_MATCH=min_match,
        MAX_MATCH=max_match,
        POS_BITS_C=POS_BITS,
        BLOCK=block,
    )
    _prompt_lookup_select_kernel[(bs,)](
        tokens,
        keys,
        draft_tokens,
        draft_tokens.stride(0),
        seq_lens,
        req_pool_indices,
        width,
        rows,
        block_size,
        MIN_MATCH=min_match,
        OVERRIDE_MATCH=override_match,
        POS_BITS_C=POS_BITS,
        BLOCK_K=triton.next_power_of_2(block_size),
    )
