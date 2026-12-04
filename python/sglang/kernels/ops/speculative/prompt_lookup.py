import torch
import triton
import triton.language as tl

# Positions scanned per program; the history row width is a few hundred chunks.
_MATCH_BLOCK = 1024
# Longest suffix compared. Matches rank by length, then recency, so a cap above the gate's
# min_match sends ties to the occurrence sharing the longest context. Selection idea after
# brunborg.com/n-gram-hinted-lm and KellerJordan/modded-nanogpt#367 (MIT), reimplemented, no copied code.
_MAX_NGRAM = 32
# Kill switch: False restores the full 32-step compare in every chunk. True stops a chunk once none of its lanes
# still matches; later steps would only add zeros, so the keys are bitwise the same.
_MATCH_EARLY_EXIT = True


@triton.jit
def _prompt_lookup_match_kernel(
    history_ptr,
    history_stride,
    rows_ptr,
    prefix_lens_ptr,
    anchors_ptr,
    anchors_stride,
    keys_ptr,
    num_chunks,
    MAX_NGRAM: tl.constexpr,
    BLOCK: tl.constexpr,
    EARLY_EXIT: tl.constexpr,
):
    """keys[b, chunk] = 2 * (max over match ends e in the chunk of (len << 32) + e) + impure,
    where len is how many tokens ending at e equal the row's suffix ending at the anchor and
    impure says the chunk's ends at that max len disagree on the next token (-1: no match)."""
    b = tl.program_id(0)
    chunk = tl.program_id(1)
    row_ptr = history_ptr + tl.load(rows_ptr + b).to(tl.int64) * history_stride
    # The anchor (this step's bonus token) sits at prefix_len; [0, prefix_len) is known.
    last = tl.load(prefix_lens_ptr + b).to(tl.int64)
    anchor = tl.load(anchors_ptr + b * anchors_stride).to(tl.int32)
    if chunk == 0:
        tl.store(row_ptr + last, anchor)

    ends = chunk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    # A match must end before the anchor so at least one continuation token exists.
    alive = ends < last
    match_len = tl.zeros([BLOCK], dtype=tl.int64)
    if EARLY_EXIT:
        tok = tl.load(row_ptr + ends, mask=alive, other=-2)
        alive = alive & (tok == anchor)
        match_len += alive.to(tl.int64)
        k = tl.full((), 1, tl.int64)
        while (k < MAX_NGRAM) & (tl.max(alive.to(tl.int32), axis=0) > 0):
            want = tl.load(row_ptr + last - k, mask=last >= k, other=-1)
            pos = ends - k
            tok = tl.load(row_ptr + pos, mask=alive & (pos >= 0), other=-2)
            alive = alive & (pos >= 0) & (tok == want) & (last >= k)
            match_len += alive.to(tl.int64)
            k += 1
    else:
        for k in tl.static_range(MAX_NGRAM):
            if k == 0:
                want = anchor
            else:
                want = tl.load(row_ptr + last - k, mask=last >= k, other=-1)
            pos = ends - k
            tok = tl.load(row_ptr + pos, mask=alive & (pos >= 0), other=-2)
            alive = alive & (pos >= 0) & (tok == want) & (last >= k)
            match_len += alive.to(tl.int64)
    key = tl.where(match_len > 0, (match_len << 32) + ends, -1)
    best = tl.max(key, axis=0)
    # end + 1 == last is the anchor: only chunk 0 writes it to history, so take it from the register.
    nxt = tl.load(row_ptr + ends + 1, mask=ends + 1 < last, other=0)
    nxt = tl.where(ends + 1 == last, anchor, nxt)
    at = (match_len > 0) & (match_len == best >> 32)
    impure = tl.min(tl.where(at, nxt, 0x7FFFFFFF), axis=0) != tl.max(tl.where(at, nxt, -1), axis=0)
    tl.store(keys_ptr + b * num_chunks + chunk, tl.where(best >= 0, 2 * best + impure.to(tl.int64), -1))


@triton.jit
def _prompt_lookup_merge_kernel(
    history_ptr,
    history_stride,
    rows_ptr,
    prefix_lens_ptr,
    keys_ptr,
    num_chunks,
    draft_ptr,
    draft_stride,
    num_drafts,
    min_match,
    vocab_size,
    CHUNKS_P2: tl.constexpr,
    DRAFTS_P2: tl.constexpr,
):
    """Replace a row's drafts (draft[:, 1:]) with the continuation of its best match
    when the match length plus the drafter's agreement with it reaches min_match, and,
    if the occurrences at the best length disagree on the next token, the drafter
    agrees with at least its first token. Ids >= vocab_size are never proposed."""
    b = tl.program_id(0)
    offs = tl.arange(0, CHUNKS_P2)
    keys = tl.load(keys_ptr + b * num_chunks + offs, mask=offs < num_chunks, other=-1)
    best = tl.max(keys, axis=0)
    found = best >= 0
    match_len = best >> 33
    end = (best >> 1) & 0xFFFFFFFF

    row_ptr = history_ptr + tl.load(rows_ptr + b).to(tl.int64) * history_stride
    last = tl.load(prefix_lens_ptr + b).to(tl.int64)
    # Impure: a chunk at the best length is impure itself, or its best end's next token differs.
    at = (keys >= 0) & ((keys >> 33) == match_len)
    chunk_next = tl.load(row_ptr + ((keys >> 1) & 0xFFFFFFFF) + 1, mask=at, other=0)
    chosen_next = tl.load(row_ptr + end + 1, mask=found, other=0)
    impure = tl.max((at & (((keys & 1) == 1) | (chunk_next != chosen_next))).to(tl.int32), axis=0) > 0
    cols = tl.arange(0, DRAFTS_P2)
    in_block = cols < num_drafts
    src = end + 1 + cols
    valid = found & in_block & (src <= last)
    lookup = tl.load(row_ptr + src, mask=valid, other=0).to(tl.int64)
    # The history also holds multimodal pad values, which are not token ids.
    valid = valid & (lookup < vocab_size)
    draft_row_ptr = draft_ptr + b * draft_stride + 1
    draft = tl.load(draft_row_ptr + cols, mask=in_block, other=0)
    agree = valid & (lookup == draft)
    num_agree = tl.min(tl.where(agree | ~in_block, DRAFTS_P2, cols), axis=0)
    # Below min_match the first clause already needs num_agree >= 1.
    use = found & (match_len + num_agree >= min_match) & (~impure | (num_agree > 0))
    out = tl.where(use & valid, lookup, draft)
    tl.store(draft_row_ptr + cols, out, mask=in_block)


@triton.jit
def _prompt_lookup_commit_kernel(
    history_ptr,
    history_stride,
    rows_ptr,
    prefix_lens_ptr,
    anchors_ptr,
    anchors_stride,
    tokens_ptr,
    tokens_stride,
    num_tokens_ptr,
    BLOCK_P2: tl.constexpr,
):
    """history[row, prefix_len] = anchor[b]; history[row, prefix_len + 1 + j] = tokens[b, j]
    for j < num_tokens[b]. The anchor write covers steps that skipped the lookup (sampled)."""
    b = tl.program_id(0)
    cols = tl.arange(0, BLOCK_P2)
    mask = cols < tl.load(num_tokens_ptr + b)
    tok = tl.load(tokens_ptr + b * tokens_stride + cols, mask=mask, other=0)
    row_ptr = history_ptr + tl.load(rows_ptr + b).to(tl.int64) * history_stride
    last = tl.load(prefix_lens_ptr + b).to(tl.int64)
    tl.store(row_ptr + last, tl.load(anchors_ptr + b * anchors_stride).to(tl.int32))
    tl.store(row_ptr + last + 1 + cols, tok.to(tl.int32), mask=mask)


def prompt_lookup_num_chunks(history_width: int) -> int:
    return triton.cdiv(history_width, _MATCH_BLOCK)


def prompt_lookup_propose_(
    *,
    history: torch.Tensor,
    keys: torch.Tensor,
    rows: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    min_match: int,
    vocab_size: int,
) -> None:
    """In place on draft_tokens [bs, block] (column 0 = anchor). Also writes each
    anchor into history at prefix_len. keys is [>= bs, num_chunks] int64 scratch."""
    bs, block = draft_tokens.shape
    if bs == 0:
        return
    num_chunks = keys.shape[1]
    _prompt_lookup_match_kernel[(bs, num_chunks)](
        history,
        history.stride(0),
        rows,
        prefix_lens,
        draft_tokens,
        draft_tokens.stride(0),
        keys,
        num_chunks,
        MAX_NGRAM=_MAX_NGRAM,
        BLOCK=_MATCH_BLOCK,
        EARLY_EXIT=_MATCH_EARLY_EXIT,
    )
    _prompt_lookup_merge_kernel[(bs,)](
        history,
        history.stride(0),
        rows,
        prefix_lens,
        keys,
        num_chunks,
        draft_tokens,
        draft_tokens.stride(0),
        block - 1,
        min_match,
        vocab_size,
        CHUNKS_P2=triton.next_power_of_2(num_chunks),
        DRAFTS_P2=triton.next_power_of_2(block),
    )


def prompt_lookup_commit_(
    *,
    history: torch.Tensor,
    rows: torch.Tensor,
    prefix_lens: torch.Tensor,
    anchors: torch.Tensor,
    accept_tokens: torch.Tensor,
    num_accept_tokens: torch.Tensor,
) -> None:
    """anchors: [bs, >=1] (column 0 used, e.g. the verified block)."""
    bs, block = accept_tokens.shape
    if bs == 0:
        return
    _prompt_lookup_commit_kernel[(bs,)](
        history,
        history.stride(0),
        rows,
        prefix_lens,
        anchors,
        anchors.stride(0),
        accept_tokens,
        accept_tokens.stride(0),
        num_accept_tokens,
        BLOCK_P2=triton.next_power_of_2(block),
    )
