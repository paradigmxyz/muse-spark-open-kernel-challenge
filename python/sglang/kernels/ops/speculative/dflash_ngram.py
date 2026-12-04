"""Prompt-lookup (n-gram) drafts from a request's own tokens, for DFlash blocks.

A per-request token history ``token_hist[req_pool_idx, pos]`` (int32) mirrors the
sequence the target has committed. For a request whose newest token sits at
position ``cur`` (the bonus token at ``prefix_len``), the scan finds the earlier
end position ``e < cur`` whose trailing tokens match the suffix ending at ``cur``
for the most positions (capped at ``MAX_MATCH``), preferring the most recent ``e``
on ties. The splice then overwrites the drafted tokens with the continuation
``token_hist[e + 1 + ((j - 1) % (cur - e))]`` for draft column ``j >= 1``; the
modulo extends a self-overlapping match periodically so it never reads past
``cur``.

Everything stays on the device with fixed launch shapes and no host sync.
"""

import torch
import triton
import triton.language as tl

# Packed scan result: (match_len << _POS_BITS) | end_pos; 0 means no match.
_POS_BITS = 20
_POS_MASK = (1 << _POS_BITS) - 1
_SCAN_CHUNK = 1024


@triton.jit
def _dflash_ngram_scan_kernel(
    hist_ptr,
    req_pool_indices_ptr,
    cur_pos_ptr,
    best_out_ptr,
    hist_row_stride,
    hist_width,
    min_match,
    CHUNK: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    POS_BITS: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    cur = tl.load(cur_pos_ptr + row).to(tl.int64)
    start = chunk.to(tl.int64) * CHUNK
    if (start < cur) & (cur < hist_width):
        req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
        base = hist_ptr + req_idx * hist_row_stride
        ends = start + tl.arange(0, CHUNK)
        alive = ends < cur
        match_len = tl.zeros((CHUNK,), dtype=tl.int32)
        for i in tl.static_range(MAX_MATCH):
            query_pos = cur - i
            query_ok = query_pos >= 0
            query = tl.load(base + query_pos, mask=query_ok, other=-1)
            pos = ends - i
            load_ok = alive & (pos >= 0)
            token = tl.load(base + pos, mask=load_ok, other=-2)
            hit = load_ok & query_ok & (token == query)
            match_len += hit.to(tl.int32)
            alive = hit
        score = (match_len << POS_BITS) | ends.to(tl.int32)
        score = tl.where(match_len >= min_match, score, 0)
        best = tl.max(score, axis=0)
        if best > 0:
            tl.atomic_max(best_out_ptr + row, best)


@triton.jit
def _dflash_ngram_splice_kernel(
    hist_ptr,
    req_pool_indices_ptr,
    cur_pos_ptr,
    best_ptr,
    draft_tokens_ptr,
    row_enable_ptr,
    stats_ptr,
    hist_row_stride,
    draft_row_stride,
    block_size,
    min_match,
    min_match_agree,
    BLOCK: tl.constexpr,
    POS_BITS: tl.constexpr,
    HAS_ROW_ENABLE: tl.constexpr,
):
    row = tl.program_id(0)
    best = tl.load(best_ptr + row)
    match_len = best >> POS_BITS
    end_pos = (best & ((1 << POS_BITS) - 1)).to(tl.int64)
    enabled = best > 0
    if HAS_ROW_ENABLE:
        enabled = enabled & (tl.load(row_enable_ptr + row) != 0)
    if enabled:
        cur = tl.load(cur_pos_ptr + row).to(tl.int64)
        req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
        base = hist_ptr + req_idx * hist_row_stride
        draft_row = draft_tokens_ptr + row * draft_row_stride
        # A match shorter than min_match is only trusted when its first
        # continuation token agrees with the draft model's first draft.
        first = tl.load(base + end_pos + 1)
        agree = tl.load(draft_row + 1) == first.to(tl.int64)
        take = (match_len >= min_match) | (agree & (match_len >= min_match_agree))
        if take:
            period = cur - end_pos
            cols = tl.arange(0, BLOCK)
            valid = (cols >= 1) & (cols < block_size)
            offs = tl.where(valid, cols - 1, 0).to(tl.int64)
            src = end_pos + 1 + offs % period
            tokens = tl.load(base + src, mask=valid, other=0)
            tl.store(draft_row + cols, tokens.to(tl.int64), mask=valid)
            tl.atomic_add(stats_ptr, tl.full((), 1, tl.int64))
            tl.atomic_add(stats_ptr + 1, match_len.to(tl.int64))


@triton.jit
def _dflash_ngram_append_kernel(
    hist_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    hist_row_stride,
    out_tokens_row_stride,
    hist_width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    prefix_len = tl.load(prefix_lens_ptr + row).to(tl.int64)
    commit_len = tl.load(commit_lens_ptr + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    pos = prefix_len + 1 + cols
    valid = (cols < commit_len) & (pos < hist_width)
    tokens = tl.load(out_tokens_ptr + row * out_tokens_row_stride + cols, mask=valid)
    tl.store(
        hist_ptr + req_idx * hist_row_stride + pos, tokens.to(tl.int32), mask=valid
    )


def dflash_ngram_scan(
    *,
    token_hist: torch.Tensor,
    req_pool_indices: torch.Tensor,
    cur_pos: torch.Tensor,
    best_out: torch.Tensor,
    min_match: int,
    max_match: int,
) -> None:
    """best_out[r] = packed (match_len, end_pos) of the best earlier match, or 0."""
    bs = int(cur_pos.shape[0])
    best_out.zero_()
    if bs == 0:
        return
    hist_width = int(token_hist.shape[1])
    if token_hist.stride(1) != 1 or token_hist.dtype != torch.int32:
        raise ValueError("token_hist must be row-major int32.")
    if hist_width > _POS_MASK or not (1 <= max_match < 2048):
        raise ValueError("token_hist too wide or max_match out of range.")
    num_chunks = triton.cdiv(hist_width, _SCAN_CHUNK)
    _dflash_ngram_scan_kernel[(bs, num_chunks)](
        token_hist,
        req_pool_indices,
        cur_pos,
        best_out,
        token_hist.stride(0),
        hist_width,
        max(int(min_match), 1),
        CHUNK=_SCAN_CHUNK,
        MAX_MATCH=int(max_match),
        POS_BITS=_POS_BITS,
        num_warps=4,
    )


def dflash_ngram_splice(
    *,
    token_hist: torch.Tensor,
    req_pool_indices: torch.Tensor,
    cur_pos: torch.Tensor,
    best: torch.Tensor,
    draft_tokens: torch.Tensor,
    row_enable: "torch.Tensor | None",
    stats: torch.Tensor,
    min_match: int,
    min_match_agree: int,
) -> None:
    """Overwrite draft_tokens[r, 1:] with the n-gram continuation where taken."""
    bs, block_size = draft_tokens.shape
    if bs == 0:
        return
    if draft_tokens.stride(1) != 1 or draft_tokens.dtype != torch.int64:
        raise ValueError("draft_tokens must be row-major int64.")
    _dflash_ngram_splice_kernel[(bs,)](
        token_hist,
        req_pool_indices,
        cur_pos,
        best,
        draft_tokens,
        row_enable if row_enable is not None else best,
        stats,
        token_hist.stride(0),
        draft_tokens.stride(0),
        block_size,
        int(min_match),
        int(min_match_agree),
        BLOCK=triton.next_power_of_2(block_size),
        POS_BITS=_POS_BITS,
        HAS_ROW_ENABLE=row_enable is not None,
        num_warps=1,
    )


def dflash_ngram_append(
    *,
    token_hist: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
) -> None:
    """token_hist[req, prefix_len + 1 + j] = out_tokens[r, j] for j < commit_len."""
    bs, block_size = out_tokens.shape
    if bs == 0:
        return
    if out_tokens.stride(1) != 1:
        raise ValueError("out_tokens must be row-major.")
    _dflash_ngram_append_kernel[(bs,)](
        token_hist,
        req_pool_indices,
        prefix_lens,
        out_tokens,
        commit_lens,
        token_hist.stride(0),
        out_tokens.stride(0),
        int(token_hist.shape[1]),
        BLOCK=triton.next_power_of_2(block_size),
        num_warps=1,
    )


# Torch fallbacks: same results as the kernels, with more launches. The scan
# materializes [bs, width] temporaries, so it is a fallback, not a hot path.


def dflash_ngram_scan_torch(
    *,
    token_hist: torch.Tensor,
    req_pool_indices: torch.Tensor,
    cur_pos: torch.Tensor,
    best_out: torch.Tensor,
    min_match: int,
    max_match: int,
) -> None:
    bs = int(cur_pos.shape[0])
    if bs == 0:
        best_out.zero_()
        return
    width = int(token_hist.shape[1])
    device = token_hist.device
    rows = token_hist[req_pool_indices.long()]
    cur = cur_pos.long().view(bs, 1)
    in_range = cur < width
    cur_c = cur.clamp(max=width - 1)
    ends = torch.arange(width, device=device, dtype=torch.long).view(1, width)
    alive = ends < cur_c
    match_len = torch.zeros((bs, width), dtype=torch.int32, device=device)
    for i in range(int(max_match)):
        query_pos = cur_c - i
        query = torch.gather(rows, 1, query_pos.clamp(min=0))
        pos = ends - i
        tokens = torch.gather(rows, 1, pos.clamp(min=0).expand(bs, width))
        hit = alive & (pos >= 0) & (query_pos >= 0) & (tokens == query)
        match_len += hit.to(torch.int32)
        alive = hit
    score = (match_len << _POS_BITS) | ends.to(torch.int32)
    score = torch.where(match_len >= max(int(min_match), 1), score, 0)
    score = torch.where(in_range, score, 0)
    best_out.copy_(score.max(dim=1).values.to(best_out.dtype))


def dflash_ngram_splice_torch(
    *,
    token_hist: torch.Tensor,
    req_pool_indices: torch.Tensor,
    cur_pos: torch.Tensor,
    best: torch.Tensor,
    draft_tokens: torch.Tensor,
    row_enable: "torch.Tensor | None",
    stats: torch.Tensor,
    min_match: int,
    min_match_agree: int,
) -> None:
    bs, block_size = draft_tokens.shape
    if bs == 0:
        return
    best = best.long()
    match_len = best >> _POS_BITS
    end_pos = best & _POS_MASK
    rows = token_hist[req_pool_indices.long()].long()
    cur = cur_pos.long()
    period = (cur - end_pos).clamp(min=1)
    first = torch.gather(rows, 1, (end_pos + 1).view(bs, 1)).view(bs)
    agree = draft_tokens[:, 1] == first
    take = (best > 0) & (
        (match_len >= min_match) | (agree & (match_len >= min_match_agree))
    )
    if row_enable is not None:
        take = take & (row_enable != 0)
    offs = torch.arange(block_size - 1, device=draft_tokens.device).view(1, -1)
    src = end_pos.view(bs, 1) + 1 + offs % period.view(bs, 1)
    cont = torch.gather(rows, 1, src)
    draft_tokens[:, 1:] = torch.where(take.view(bs, 1), cont, draft_tokens[:, 1:])
    stats[0] += take.sum()
    stats[1] += torch.where(take, match_len, 0).sum()


def dflash_ngram_append_torch(
    *,
    token_hist: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
) -> None:
    bs, block_size = out_tokens.shape
    if bs == 0:
        return
    width = int(token_hist.shape[1])
    cols = torch.arange(block_size, device=out_tokens.device).view(1, -1)
    pos = prefix_lens.long().view(bs, 1) + 1 + cols
    valid = (cols < commit_lens.long().view(bs, 1)) & (pos < width)
    req = req_pool_indices.long().view(bs, 1)
    # Masked-out lanes are redirected to column 0's slot with the value column 0
    # writes there, so duplicate indices always agree and no boolean indexing
    # (host sync) is needed.
    first_pos = pos[:, :1].clamp(max=width - 1)
    first_valid = valid[:, :1]
    first_val = torch.where(
        first_valid, out_tokens[:, :1].to(torch.int32), token_hist[req, first_pos]
    )
    target = torch.where(valid, pos, first_pos)
    values = torch.where(valid, out_tokens.to(torch.int32), first_val)
    token_hist[req.expand(bs, block_size), target] = values
