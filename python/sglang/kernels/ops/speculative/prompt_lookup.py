"""Triton kernels for per-request prompt-lookup ("conversation copy") drafts.

Each request keeps its token history ``hist[row, :]`` (int32, indexed by
``req_pool_idx`` like ``req_to_token``). For a verify chain ``[anchor, d1 .. dK]``
(anchor = the token at position ``seq_len``), with ``H[seq_len] = anchor``:

- suffix token i (0 <= i < max_match) is ``H[seq_len - i]``; the match length at
  an end position j in [0, seq_len) is the number of leading i with
  ``hist[row, j - i] == suffix[i]``; the best j has the longest match, then the
  largest j.
- its continuation is ``H[j + 1 + (i mod (seq_len - j))]``, i = 0 .. K-1 (a match
  that overlaps the suffix repeats its period).
- it replaces d1 .. dK when the match is at least ``min_match`` long, every id is
  valid, the row is valid, and the source is beyond the drafter's attention
  window (``seq_len - j > draft_window``, 0 = unbounded) or the drafter's d1
  equals the continuation's first token.

Shapes depend only on the batch size and chain length and nothing is read back
to the host, so both kernels can sit between captured CUDA graphs.
"""

import torch
import triton
import triton.language as tl

# Grid width of the search: each request's candidate range is split into this
# many contiguous chunks (rounded up to whole tiles), one program per chunk.
PROMPT_LOOKUP_NUM_SPLITS = 128
_SEARCH_TILE = 1024


@triton.jit
def _prompt_lookup_search_kernel(
    hist_ptr,
    hist_row_stride,
    req_pool_indices_ptr,
    seq_lens_ptr,
    chain_ptr,
    chain_row_stride,
    partial_ptr,
    max_match,
    NUM_SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    SUFFIX_BLOCK: tl.constexpr,
):
    """Best (match_len << 32 | end_pos) over one chunk of one request's history."""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    row = tl.load(req_pool_indices_ptr + pid_b).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int32)
    anchor = tl.load(chain_ptr + pid_b.to(tl.int64) * chain_row_stride).to(tl.int32)
    row_ptr = hist_ptr + row * hist_row_stride

    chunk = tl.cdiv(tl.cdiv(seq_len, NUM_SPLITS), TILE) * TILE
    lo = pid_s * chunk
    hi = tl.minimum(lo + chunk, seq_len)
    if lo >= hi:
        tl.store(partial_ptr + pid_b * NUM_SPLITS + pid_s, -1)
        return
    # suffix[i] = hist[seq_len - i] for 1 <= i < max_match (slot 0, the anchor,
    # is compared separately); positions before the row start never match.
    sfx = tl.arange(0, SUFFIX_BLOCK)
    suffix = tl.load(
        row_ptr + (seq_len - sfx),
        mask=(sfx >= 1) & (sfx < max_match) & (sfx <= seq_len),
        other=-3,
    )
    lanes = tl.arange(0, TILE)
    best = tl.full((), -1, tl.int64)
    for tile_start in range(lo, hi, TILE):
        offs = tile_start + lanes
        live = offs < hi
        tok = tl.load(row_ptr + offs, mask=live, other=-2)
        run = live & (tok == anchor)
        match_len = run.to(tl.int32)
        alive = tl.max(match_len, axis=0)
        i = tl.full((), 1, tl.int32)
        # Extend the matches backwards; stops once no lane in the tile still
        # matches, which in practice is after a handful of tokens.
        while (alive > 0) & (i < max_match):
            suffix_tok = tl.sum(tl.where(sfx == i, suffix, 0), axis=0)
            prev_pos = offs - i
            prev_tok = tl.load(row_ptr + prev_pos, mask=run & (prev_pos >= 0), other=-2)
            run = run & (prev_tok == suffix_tok)
            step = run.to(tl.int32)
            match_len += step
            alive = tl.max(step, axis=0)
            i += 1
        key = tl.where(
            match_len > 0, (match_len.to(tl.int64) << 32) | offs.to(tl.int64), -1
        )
        best = tl.maximum(best, tl.max(key, axis=0))
    tl.store(partial_ptr + pid_b * NUM_SPLITS + pid_s, best)


@triton.jit
def _prompt_lookup_select_kernel(
    hist_ptr,
    hist_row_stride,
    hist_width,
    row_valid_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    chain_ptr,
    chain_row_stride,
    chain_len,
    partial_ptr,
    used_ptr,
    min_match,
    vocab_size,
    draft_window,
    NUM_SPLITS: tl.constexpr,
    CHAIN_BLOCK: tl.constexpr,
    SELECT: tl.constexpr,
):
    """Swap in the copy continuation where it qualifies, then append the final
    verify chain to the history at [seq_len, seq_len + chain_len)."""
    pid_b = tl.program_id(0)
    row = tl.load(req_pool_indices_ptr + pid_b).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int32)
    row_ptr = hist_ptr + row * hist_row_stride
    chain_row = chain_ptr + pid_b.to(tl.int64) * chain_row_stride
    cols = tl.arange(0, CHAIN_BLOCK)
    in_chain = cols < chain_len
    chain = tl.load(chain_row + cols, mask=in_chain, other=0)
    if SELECT:
        anchor = tl.load(chain_row)
        keys = tl.load(partial_ptr + pid_b * NUM_SPLITS + tl.arange(0, NUM_SPLITS))
        best = tl.max(keys, axis=0)
        found = best >= 0
        match_len = tl.where(found, best >> 32, 0)
        src_end = tl.where(found, best & 0xFFFFFFFF, 0).to(tl.int32)
        period = tl.maximum(seq_len - src_end, 1)
        is_draft = in_chain & (cols >= 1)
        src = src_end + 1 + (tl.maximum(cols - 1, 0) % period)
        cont = tl.load(row_ptr + src, mask=is_draft & (src < seq_len), other=-1)
        cont = tl.where(src == seq_len, anchor, cont.to(tl.int64))
        bad = is_draft & ((cont < 0) | (cont >= vocab_size))
        # Where the copied text is inside the drafter's attention window, the
        # drafter saw it too: override it only if its first draft agrees.
        drafter_first = tl.load(chain_row + 1, mask=chain_len > 1, other=-1)
        copy_first = tl.sum(tl.where(cols == 1, cont, 0), axis=0)
        beyond_window = (draft_window <= 0) | (seq_len - src_end > draft_window)
        use = found & (match_len >= min_match)
        use = use & (beyond_window | (copy_first == drafter_first))
        use = use & (tl.max(bad.to(tl.int32), axis=0) == 0)
        use = use & (tl.load(row_valid_ptr + row) != 0)
        chain = tl.where(is_draft & use, cont, chain)
        tl.store(chain_row + cols, chain, mask=is_draft & use)
        tl.store(used_ptr + pid_b, use.to(tl.int32))
    else:
        tl.store(used_ptr + pid_b, 0)
    pos = seq_len + cols
    tl.store(row_ptr + pos, chain.to(tl.int32), mask=in_chain & (pos < hist_width))


def prompt_lookup_propose_triton(
    *,
    hist: torch.Tensor,
    row_valid: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    chain: torch.Tensor,
    partial: torch.Tensor,
    used: torch.Tensor,
    min_match: int,
    max_match: int,
    vocab_size: int,
    select: bool,
    draft_window: int = 0,
) -> None:
    """In place on ``chain`` ([bs, chain_len] int64, column 0 = anchor) and ``hist``.

    ``partial`` is int64 scratch with at least ``bs * PROMPT_LOOKUP_NUM_SPLITS``
    elements; ``used`` ([>= bs] int32) receives 1 where the copy chain was taken.
    ``draft_window`` (tokens, 0 = unbounded) is how far back the drafter attends:
    a copy whose source lies within it replaces the drafter's chain only when the
    drafter's first draft token agrees with it. With ``select=False`` only the
    history append runs.
    """
    bs, chain_len = chain.shape
    if bs == 0:
        return
    assert hist.dtype == torch.int32 and hist.stride(1) == 1
    assert chain.dtype == torch.int64 and chain.stride(1) == 1
    if select:
        _prompt_lookup_search_kernel[(bs, PROMPT_LOOKUP_NUM_SPLITS)](
            hist,
            hist.stride(0),
            req_pool_indices,
            seq_lens,
            chain,
            chain.stride(0),
            partial,
            max_match,
            NUM_SPLITS=PROMPT_LOOKUP_NUM_SPLITS,
            TILE=_SEARCH_TILE,
            SUFFIX_BLOCK=triton.next_power_of_2(max_match),
            num_warps=4,
        )
    _prompt_lookup_select_kernel[(bs,)](
        hist,
        hist.stride(0),
        hist.shape[1],
        row_valid,
        req_pool_indices,
        seq_lens,
        chain,
        chain.stride(0),
        chain_len,
        partial,
        used,
        min_match,
        vocab_size,
        draft_window,
        NUM_SPLITS=PROMPT_LOOKUP_NUM_SPLITS,
        CHAIN_BLOCK=triton.next_power_of_2(chain_len),
        SELECT=select,
        num_warps=1,
    )
