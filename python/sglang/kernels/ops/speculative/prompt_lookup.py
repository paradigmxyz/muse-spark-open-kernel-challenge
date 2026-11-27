"""Prompt lookup on the GPU: draft a request's next tokens by copying what followed
the most recent earlier occurrence of its last ``min_match`` tokens.

Token ids are kept per KV slot (``slot_tokens[kv_id]``), so a request's history is
``slot_tokens[req_to_token[req, :seq_len]]`` plus its pending (bonus) token, and prefixes shared
through the radix cache need no copy.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _record_slot_tokens_kernel(
    slot_tokens_ptr, kv_ids_ptr, token_ids_ptr, n, num_slots, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    ids = tl.load(kv_ids_ptr + offs, mask=mask, other=-1).to(tl.int64)
    toks = tl.load(token_ids_ptr + offs, mask=mask, other=0)
    ok = mask & (ids >= 0) & (ids < num_slots)
    tl.store(slot_tokens_ptr + ids, toks.to(tl.int32), mask=ok)


def record_slot_tokens(
    slot_tokens: torch.Tensor, kv_ids: torch.Tensor, token_ids: torch.Tensor
) -> None:
    """``slot_tokens[kv_ids] = token_ids``, skipping ids outside the table."""
    n = kv_ids.numel()
    if n == 0:
        return
    assert (
        token_ids.numel() == n and kv_ids.is_contiguous() and token_ids.is_contiguous()
    )
    BLOCK = 1024
    _record_slot_tokens_kernel[(triton.cdiv(n, BLOCK),)](
        slot_tokens, kv_ids, token_ids, n, slot_tokens.numel(), BLOCK=BLOCK
    )


@triton.jit
def _load_history(row_ptr, pos, slot_tokens_ptr, num_slots, mask):
    kv = tl.load(row_ptr + pos, mask=mask, other=-1).to(tl.int64)
    ok = mask & (kv >= 0) & (kv < num_slots)
    return tl.load(slot_tokens_ptr + kv, mask=ok, other=-1)


@triton.jit
def _prompt_lookup_match_kernel(
    req_to_token_ptr,
    req_to_token_stride,
    req_pool_indices_ptr,
    seq_lens_ptr,
    pending_ptr,
    slot_tokens_ptr,
    num_slots,
    match_end_ptr,
    MIN_MATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Candidate e: the history's tokens e-MIN_MATCH .. e-1 equal its last MIN_MATCH
    # tokens (positions L-MIN_MATCH+1 .. L, position L being the pending token).
    b = tl.program_id(0)
    L = tl.load(seq_lens_ptr + b).to(tl.int64)
    first = tl.program_id(1).to(tl.int64) * BLOCK + MIN_MATCH
    if first <= L:
        row_ptr = (
            req_to_token_ptr
            + tl.load(req_pool_indices_ptr + b).to(tl.int64) * req_to_token_stride
        )
        e = first + tl.arange(0, BLOCK)
        ok = e <= L
        last = tl.load(pending_ptr + b).to(tl.int32)
        for j in tl.static_range(MIN_MATCH):
            if j > 0:
                ref = _load_history(row_ptr, L - j, slot_tokens_ptr, num_slots, True)
            else:
                ref = last
            tok = _load_history(row_ptr, e - 1 - j, slot_tokens_ptr, num_slots, ok)
            ok = ok & (tok == ref) & (tok >= 0)
        best = tl.max(tl.where(ok, e, -1))
        if best >= 0:
            tl.atomic_max(match_end_ptr + b, best.to(tl.int32))


@triton.jit
def _prompt_lookup_fill_kernel(
    req_to_token_ptr,
    req_to_token_stride,
    req_pool_indices_ptr,
    seq_lens_ptr,
    pending_ptr,
    slot_tokens_ptr,
    num_slots,
    match_end_ptr,
    out_ptr,
    out_stride,
    hit_ptr,
    cand_ptr,
    q_ptr,
    num_draft,
    BLOCK: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_Q: tl.constexpr,
):
    b = tl.program_id(0)
    # Read by every thread of the block, so no thread may reset it here.
    e = tl.load(match_end_ptr + b).to(tl.int64)
    hit = e >= 0
    if hit:
        L = tl.load(seq_lens_ptr + b).to(tl.int64)
        row_ptr = (
            req_to_token_ptr
            + tl.load(req_pool_indices_ptr + b).to(tl.int64) * req_to_token_stride
        )
        # Row k of a [BLOCK, TOP_K] tile is draft token k, so the tokens and the
        # one-hot proposal come from one layout.
        k = tl.arange(0, BLOCK)[:, None] + tl.zeros((1, TOP_K), tl.int32)
        mask = k < num_draft
        # Token L+1+k is predicted by token e+k; past the history the match
        # repeats with period L+1-e.
        pos = e + k % (L + 1 - e)
        tok = _load_history(row_ptr, pos, slot_tokens_ptr, num_slots, mask & (pos < L))
        tok = tl.where(pos == L, tl.load(pending_ptr + b).to(tl.int32), tok)
        tok = tl.where(mask, tok, 0)
        hit = tl.min(tl.min(tok, axis=1), axis=0) >= 0  # a slot never recorded
        if hit:
            first = mask & (tl.arange(0, TOP_K)[None, :] == 0)
            tl.store(
                out_ptr + b * out_stride + k,
                tok.to(out_ptr.dtype.element_ty),
                mask=first,
            )
            if HAS_Q:
                # One-hot q: every candidate slot names the copied token with q = 1.
                offs = (b * num_draft + k) * TOP_K + tl.arange(0, TOP_K)[None, :]
                tl.store(cand_ptr + offs, tok.to(cand_ptr.dtype.element_ty), mask=mask)
                one = tl.full((BLOCK, TOP_K), 1.0, tl.float32)
                tl.store(q_ptr + offs, one.to(q_ptr.dtype.element_ty), mask=mask)
    tl.store(hit_ptr + b, hit.to(tl.int32))


def prompt_lookup_draft(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    pending_tokens: torch.Tensor,
    slot_tokens: torch.Tensor,
    match_end: torch.Tensor,
    out: torch.Tensor,
    hit: torch.Tensor,
    min_match: int,
    max_seq_len: int,
    candidate_ids: Optional[torch.Tensor] = None,
    q_rows: Optional[torch.Tensor] = None,
) -> None:
    """For each request b (history ``slot_tokens[req_to_token[req_pool_indices[b], :seq_lens[b]]]
    + [pending_tokens[b]]``), copy the ``out.shape[1]`` tokens after the latest earlier occurrence
    of its last ``min_match`` tokens into ``out[b]``; ``hit[b]`` says whether there was one
    (``out[b]`` is untouched otherwise). ``match_end`` is int32 scratch. A sampled draft's sparse
    proposal (``candidate_ids``, ``q_rows``: contiguous [bs, num_draft, top_k]) is made one-hot at
    the copied tokens of a hit row."""
    bs, num_draft = out.shape
    if bs == 0:
        return
    BLOCK = 1024
    grid = (bs, triton.cdiv(max(max_seq_len + 1 - min_match, 1), BLOCK))
    common = (
        req_to_token,
        req_to_token.stride(0),
        req_pool_indices,
        seq_lens,
        pending_tokens,
        slot_tokens,
        slot_tokens.numel(),
        match_end,
    )
    match_end.fill_(-1)
    _prompt_lookup_match_kernel[grid](*common, MIN_MATCH=min_match, BLOCK=BLOCK)
    top_k = 0
    if candidate_ids is not None:
        assert candidate_ids.is_contiguous() and q_rows.is_contiguous()
        assert candidate_ids.shape == q_rows.shape == (bs, num_draft, q_rows.shape[-1])
        top_k = q_rows.shape[-1]
        assert top_k == triton.next_power_of_2(top_k)
    _prompt_lookup_fill_kernel[(bs,)](
        *common,
        out,
        out.stride(0),
        hit,
        candidate_ids if top_k else out,
        q_rows if top_k else out,
        num_draft,
        BLOCK=triton.next_power_of_2(num_draft),
        TOP_K=max(top_k, 1),
        HAS_Q=top_k > 0,
    )
