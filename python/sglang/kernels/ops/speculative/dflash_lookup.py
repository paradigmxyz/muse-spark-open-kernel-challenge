"""Prompt lookup for DFlash: drafts copied from the request's own earlier tokens.

Each request keeps a history row, ``history[req_pool_idx, pos]`` = the token at
KV position ``pos``, which mirrors ``req_to_token``. Before a verify, the scan
finds the earlier end position ``e`` whose suffix matches the request's suffix
(history up to the committed length P, then the bonus token at P) longest,
the latest on ties, and the tokens after ``e`` replace the block's drafts.
Every program reads only token ids, so all TP ranks pick the same drafts.
"""

import torch
import triton
import triton.language as tl

# Arbitrary: the longest suffix a match compares; nothing measured it.
LOOKUP_MAX_MATCH = 32
# Candidate end positions per scan program.
_SCAN_BLOCK = 1024
# A match key is (match_len << _END_BITS) | end, so max() prefers length, then recency.
_END_BITS = 40
_WRITE_BLOCK = 1024


def lookup_num_scan_chunks(history_width: int) -> int:
    return triton.cdiv(history_width, _SCAN_BLOCK)


@triton.jit
def _write_history_segments_kernel(
    history_ptr,
    history_stride,
    tokens_ptr,
    segments_ptr,
    num_segments,
    BLOCK: tl.constexpr,
):
    seg = tl.program_id(0)
    row = tl.load(segments_ptr + seg)
    start = tl.load(segments_ptr + num_segments + seg)
    length = tl.load(segments_ptr + 2 * num_segments + seg)
    src = tl.load(segments_ptr + 3 * num_segments + seg)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < length
    tokens = tl.load(tokens_ptr + src + offs, mask=mask)
    dst = history_ptr + row * history_stride + start + offs
    tl.store(dst, tokens.to(tl.int32), mask=mask)


def write_lookup_history(
    *,
    history: torch.Tensor,
    tokens: torch.Tensor,
    segments: torch.Tensor,
    max_length: int,
) -> None:
    """``segments`` is int64 ``[4, n]``: rows, start positions, lengths and offsets
    into ``tokens``; segment i copies its tokens to ``history[row, start:]``."""
    num_segments = segments.shape[1]
    grid = (num_segments, triton.cdiv(max_length, _WRITE_BLOCK))
    _write_history_segments_kernel[grid](
        history,
        history.stride(0),
        tokens,
        segments,
        num_segments,
        BLOCK=_WRITE_BLOCK,
    )


@triton.jit
def _lookup_scan_kernel(
    history_ptr,
    history_stride,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    draft_tokens_ptr,
    draft_stride,
    match_keys_ptr,
    match_keys_stride,
    MAX_MATCH: tl.constexpr,
    END_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    chunk = tl.program_id(1)
    prefix_len = tl.load(prefix_lens_ptr + req).to(tl.int64)
    row_ptr = (
        history_ptr + tl.load(req_pool_indices_ptr + req).to(tl.int64) * history_stride
    )
    ends = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    alive = ends < prefix_len
    bonus_token = tl.load(draft_tokens_ptr + req * draft_stride)
    tokens = tl.load(row_ptr + ends, mask=alive, other=-1)
    alive = alive & (tokens == bonus_token)
    match_lens = alive.to(tl.int64)
    k = 1
    while (k < MAX_MATCH) & (tl.max(alive.to(tl.int32), axis=0) > 0):
        want = tl.load(row_ptr + prefix_len - k, mask=prefix_len >= k, other=-1)
        alive = alive & (ends >= k)
        tokens = tl.load(row_ptr + ends - k, mask=alive, other=-1)
        alive = alive & (tokens == want)
        match_lens += alive.to(tl.int64)
        k += 1
    keys = tl.where(match_lens > 0, (match_lens << END_BITS) | ends, 0)
    tl.store(match_keys_ptr + req * match_keys_stride + chunk, tl.max(keys, axis=0))


@triton.jit
def _lookup_merge_record_kernel(
    history_ptr,
    history_stride,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    draft_tokens_ptr,
    draft_stride,
    match_keys_ptr,
    match_keys_stride,
    num_chunks,
    min_match,
    num_draft_tokens,
    APPLY_LOOKUP: tl.constexpr,
    END_BITS: tl.constexpr,
    CHUNKS: tl.constexpr,
    DRAFT_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    prefix_len = tl.load(prefix_lens_ptr + req).to(tl.int64)
    row_ptr = (
        history_ptr + tl.load(req_pool_indices_ptr + req).to(tl.int64) * history_stride
    )
    cols = tl.arange(0, DRAFT_BLOCK)
    col_mask = cols < num_draft_tokens
    draft_ptrs = draft_tokens_ptr + req * draft_stride + cols
    drafts = tl.load(draft_ptrs, mask=col_mask, other=0)
    if APPLY_LOOKUP:
        chunk_ids = tl.arange(0, CHUNKS)
        keys = tl.load(
            match_keys_ptr + req * match_keys_stride + chunk_ids,
            mask=chunk_ids < num_chunks,
            other=0,
        )
        key = tl.max(keys, axis=0)
        match_len = key >> END_BITS
        end = key & ((1 << END_BITS) - 1)
        # Past P the copy repeats with period P - end, as the match implies.
        period = tl.maximum(prefix_len - end, 1)
        src = end + (tl.maximum(cols, 1) - 1) % period + 1
        use = col_mask & (cols > 0) & (match_len >= min_match)
        copied = tl.load(row_ptr + src, mask=use & (src < prefix_len), other=0)
        bonus_token = tl.load(draft_tokens_ptr + req * draft_stride)
        copied = tl.where(src == prefix_len, bonus_token, copied)
        drafts = tl.where(use, copied, drafts)
        tl.store(draft_ptrs, drafts, mask=col_mask)
    # Rows past the commit are overwritten by the next block before any scan reads them.
    tl.store(row_ptr + prefix_len + cols, drafts.to(tl.int32), mask=col_mask)


def dflash_lookup_and_record(
    *,
    history: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    match_keys: torch.Tensor,
    min_match: int,
    apply_lookup: bool,
) -> None:
    """With ``apply_lookup``, replace ``draft_tokens[b, 1:]`` of every request whose
    match is at least ``min_match`` tokens long (the bonus token included). Then
    record the verify block ``draft_tokens[b]`` at positions ``P..P+n-1``.
    ``draft_tokens`` is ``[bs, n]`` with the bonus token in column 0."""
    bs, num_draft_tokens = draft_tokens.shape
    num_chunks = match_keys.shape[1]
    if apply_lookup:
        _lookup_scan_kernel[(bs, num_chunks)](
            history,
            history.stride(0),
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            draft_tokens.stride(0),
            match_keys,
            match_keys.stride(0),
            MAX_MATCH=LOOKUP_MAX_MATCH,
            END_BITS=_END_BITS,
            BLOCK=_SCAN_BLOCK,
            num_warps=4,
        )
    _lookup_merge_record_kernel[(bs,)](
        history,
        history.stride(0),
        req_pool_indices,
        prefix_lens,
        draft_tokens,
        draft_tokens.stride(0),
        match_keys,
        match_keys.stride(0),
        num_chunks,
        min_match,
        num_draft_tokens,
        APPLY_LOOKUP=apply_lookup,
        END_BITS=_END_BITS,
        CHUNKS=triton.next_power_of_2(num_chunks),
        DRAFT_BLOCK=triton.next_power_of_2(num_draft_tokens),
        num_warps=1,
    )
