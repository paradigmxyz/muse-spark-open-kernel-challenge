"""Triton kernels for prompt lookup next to a draft model (see
``sglang.srt.speculative.dflash_prompt_lookup``).

Every running request owns one row of a token history table ``hist``
([pool rows, width] int32, indexed like ``req_to_token``) and a length
``hist_len`` [pool rows] int32. ``hist[row, :hist_len[row]]`` holds the
request's committed tokens; ``hist_len[row] == -1`` marks a row that must not
be read. A decode step whose committed length is ``L`` may use the row only
while ``hist_len[row] == L``.

All kernels run on the current stream, take no host values that depend on
device state, and never synchronize.
"""

import torch
import triton
import triton.language as tl

# Tokens one program scans in the match kernel.
_MATCH_CHUNK = 4096
# Tokens one program copies in the fill kernel.
_FILL_BLOCK = 1024
# Fields per segment in the fill metadata: row, start, source offset, count, new length.
FILL_META_FIELDS = 5


@triton.jit
def _prompt_lookup_fill_kernel(
    hist_ptr,
    hist_len_ptr,
    meta_ptr,
    tokens_ptr,
    hist_row_stride,
    META_FIELDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    seg = tl.program_id(0)
    blk = tl.program_id(1)
    meta = meta_ptr + seg * META_FIELDS
    row = tl.load(meta + 0).to(tl.int64)
    start = tl.load(meta + 1).to(tl.int64)
    src = tl.load(meta + 2).to(tl.int64)
    count = tl.load(meta + 3)
    new_len = tl.load(meta + 4)

    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < count
    vals = tl.load(tokens_ptr + src + offs, mask=mask, other=0)
    tl.store(hist_ptr + row * hist_row_stride + start + offs, vals, mask=mask)
    tl.store(hist_len_ptr + row, new_len, mask=blk == 0)


def prompt_lookup_fill(
    hist: torch.Tensor,
    hist_len: torch.Tensor,
    meta: torch.Tensor,
    tokens: torch.Tensor,
    max_count: int,
) -> None:
    """Write token segments into history rows and set their lengths.

    ``meta`` is [n, FILL_META_FIELDS] int32: (row, start, source offset into
    ``tokens``, count, new hist_len). ``max_count`` is the largest count, known
    on the host.
    """
    num_segments = int(meta.shape[0])
    if num_segments == 0:
        return
    grid = (num_segments, max(1, triton.cdiv(int(max_count), _FILL_BLOCK)))
    _prompt_lookup_fill_kernel[grid](
        hist,
        hist_len,
        meta,
        tokens,
        hist.stride(0),
        META_FIELDS=FILL_META_FIELDS,
        BLOCK=_FILL_BLOCK,
        num_warps=4,
    )


@triton.jit
def _prompt_lookup_propose_kernel(
    hist_ptr,
    hist_len_ptr,
    best_ptr,
    ticket_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    draft_tokens_ptr,
    hist_row_stride,
    draft_row_stride,
    block_size,
    vocab_size,
    MIN_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_DRAFT: tl.constexpr,
):
    """Grid (batch, chunks). Program (b, c) scans end positions
    [c * CHUNK, (c + 1) * CHUNK) of request b's history for the longest earlier
    occurrence of the request's suffix; the last program of the request to
    finish turns the best match into a proposal.

    The suffix ends at the anchor ``draft_tokens[b, 0]`` (the token at position
    L, committed this step but not yet in ``hist``). For an end position e < L,
    the match length m(e) is the number of k >= 0 with S[e - k] == S[L - k]
    for every k' <= k, capped at MAX_MATCH, where S is the history followed by
    the anchor. The best match maximizes (m, e): the longest, then the most
    recent. With m* >= MIN_MATCH the request's proposal row becomes
    S[e* + 1 + (j mod P)] for j = 0 .. block_size - 2, with P = L - e*: a plain
    copy of what followed the earlier occurrence, continued periodically when
    it runs into the anchor. A copy holding any id outside [0, vocab_size) is
    dropped and the row keeps the draft model's tokens.
    """
    b = tl.program_id(0)
    chunk = tl.program_id(1)
    num_chunks = tl.num_programs(1)

    row = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    seq_len = tl.load(prefix_lens_ptr + b).to(tl.int64)
    valid = tl.load(hist_len_ptr + row).to(tl.int64) == seq_len
    anchor = tl.load(draft_tokens_ptr + b * draft_row_stride).to(tl.int32)
    hist_row = hist_ptr + row * hist_row_stride

    # Candidates must repeat the last two tokens (anchor and S[L - 1]).
    offs = chunk.to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
    alive = valid & (offs >= 1) & (offs < seq_len)
    prev_tok = tl.load(hist_row + seq_len - 1, mask=valid & (seq_len >= 1), other=0)
    tok0 = tl.load(hist_row + offs, mask=alive, other=0)
    alive = alive & (tok0 == anchor)
    tok1 = tl.load(hist_row + offs - 1, mask=alive, other=0)
    alive = alive & (tok1 == prev_tok)
    match_len = alive.to(tl.int64) * 2
    # Extend the few survivors backwards; stop as soon as none is left.
    k = 2
    num_alive = tl.sum(alive.to(tl.int32), axis=0)
    while (k < MAX_MATCH) & (num_alive > 0):
        alive = alive & (offs >= k)
        ref = tl.load(hist_row + seq_len - k, mask=valid & (seq_len >= k), other=0)
        tok = tl.load(hist_row + offs - k, mask=alive, other=0)
        alive = alive & (tok == ref)
        match_len += alive.to(tl.int64)
        num_alive = tl.sum(alive.to(tl.int32), axis=0)
        k += 1

    key = tl.where(match_len > 0, (match_len << 32) | offs, 0)
    chunk_best = tl.max(key, axis=0)
    tl.atomic_max(best_ptr + b, chunk_best, mask=chunk_best > 0)

    # Acquire-release ticket: the program that takes the last ticket sees every
    # other program's atomic_max and owns the row's decision and reset.
    ticket = tl.atomic_add(ticket_ptr + b, 1)
    is_last = ticket == num_chunks - 1
    best = tl.atomic_xchg(best_ptr + b, 0, mask=is_last)
    best = tl.where(is_last, best, 0)
    tl.atomic_xchg(ticket_ptr + b, 0, mask=is_last)

    best_len = best >> 32
    best_end = best & 0xFFFFFFFF
    use = is_last & valid & (best_len >= MIN_MATCH)
    period = tl.maximum(seq_len - best_end, 1)
    cols = tl.arange(0, BLOCK_DRAFT)
    write = use & (cols >= 1) & (cols < block_size)
    src = best_end + 1 + (cols - 1) % period
    copied = tl.load(hist_row + src, mask=write & (src < seq_len), other=0)
    copied = tl.where(src == seq_len, anchor, copied)
    out_of_vocab = write & ((copied < 0) | (copied >= vocab_size))
    write = write & (tl.sum(out_of_vocab.to(tl.int32), axis=0) == 0)
    tl.store(
        draft_tokens_ptr + b * draft_row_stride + cols,
        copied.to(draft_tokens_ptr.dtype.element_ty),
        mask=write,
    )


def prompt_lookup_propose(
    hist: torch.Tensor,
    hist_len: torch.Tensor,
    best: torch.Tensor,
    ticket: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    min_match: int,
    max_match: int,
    vocab_size: int = (1 << 31) - 1,
) -> None:
    """Replace whole proposal rows of ``draft_tokens`` [bs, block_size] (column
    0 is the anchor and is never written) with prompt-lookup continuations
    where a match of at least ``min_match`` tokens exists and every copied id
    is in [0, vocab_size). Other rows are left untouched. ``best`` and
    ``ticket`` are zero-initialized scratch of at least ``bs`` entries; the
    kernel leaves them zero again.
    """
    bs, block_size = draft_tokens.shape
    if bs == 0 or block_size < 2:
        return
    if draft_tokens.stride(1) != 1 or hist.stride(1) != 1:
        raise ValueError("prompt lookup requires row-major draft_tokens and hist.")
    if best.numel() < bs or ticket.numel() < bs:
        raise ValueError("prompt lookup scratch is smaller than the batch.")
    num_chunks = triton.cdiv(int(hist.shape[1]), _MATCH_CHUNK)
    _prompt_lookup_propose_kernel[(bs, num_chunks)](
        hist,
        hist_len,
        best,
        ticket,
        req_pool_indices,
        prefix_lens,
        draft_tokens,
        hist.stride(0),
        draft_tokens.stride(0),
        block_size,
        int(vocab_size),
        MIN_MATCH=int(min_match),
        MAX_MATCH=int(max_match),
        CHUNK=_MATCH_CHUNK,
        BLOCK_DRAFT=triton.next_power_of_2(block_size),
        num_warps=8,
    )


@triton.jit
def _prompt_lookup_commit_kernel(
    hist_ptr,
    hist_len_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    draft_tokens_ptr,
    commit_lens_ptr,
    hist_row_stride,
    hist_width,
    draft_row_stride,
    BLOCK_DRAFT: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    seq_len = tl.load(prefix_lens_ptr + b).to(tl.int64)
    commit_len = tl.load(commit_lens_ptr + b).to(tl.int64)
    valid = tl.load(hist_len_ptr + row).to(tl.int64) == seq_len
    new_len = seq_len + commit_len
    valid = valid & (new_len <= hist_width)

    cols = tl.arange(0, BLOCK_DRAFT)
    mask = valid & (cols < commit_len)
    vals = tl.load(draft_tokens_ptr + b * draft_row_stride + cols, mask=mask, other=0)
    tl.store(
        hist_ptr + row * hist_row_stride + seq_len + cols, vals.to(tl.int32), mask=mask
    )
    tl.store(hist_len_ptr + row, tl.where(valid, new_len, -1).to(tl.int32))


def prompt_lookup_commit(
    hist: torch.Tensor,
    hist_len: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
) -> None:
    """Append each request's committed tokens ``draft_tokens[b, :commit_lens[b]]``
    at position ``prefix_lens[b]`` of its history row. A row that was not
    exactly ``prefix_lens[b]`` long is marked unreadable instead.
    """
    bs, block_size = draft_tokens.shape
    if bs == 0:
        return
    _prompt_lookup_commit_kernel[(bs,)](
        hist,
        hist_len,
        req_pool_indices,
        prefix_lens,
        draft_tokens,
        commit_lens,
        hist.stride(0),
        int(hist.shape[1]),
        draft_tokens.stride(0),
        BLOCK_DRAFT=triton.next_power_of_2(block_size),
        num_warps=1,
    )
