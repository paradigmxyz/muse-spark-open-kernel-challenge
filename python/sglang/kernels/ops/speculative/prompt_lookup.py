"""Prompt lookup over int32 ``[rows, width]`` token histories (row = ``req_pool_idx``): propose
what followed the latest longest match of the suffix of ``history[r, :seq_len] + [bonus_token]``.
Lengths are read on device (no host sync).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MATCH_BLOCK = 512
_WRITE_BLOCK = 1024
# Upper bound on programs sharing one request's scan.
_MAX_SPLITS = 64
# Matching more than this many suffix tokens is unrolled in the scan kernel.
PROMPT_LOOKUP_MAX_MATCH_LIMIT = 64

# lookup_states: 0 not eligible, 1 draft kept, 2 lookup chain used.
_STATE_DRAFT_KEPT = tl.constexpr(1)
_STATE_LOOKUP_USED = tl.constexpr(2)


@triton.jit
def _select_and_override(
    best,
    history_row_ptr,
    seq_len,
    draft_row_ptr,
    policy_score_ptr,
    proposal_row_ptr,
    draft_chain_row_ptr,
    lookup_state_ptr,
    num_drafts,
    min_match,
    DRAFTS_POW2: tl.constexpr,
):
    has_match = best >= 0
    match_len = tl.where(has_match, best >> 32, 0)
    match_end = tl.where(has_match, best - (match_len << 32), 0)
    bonus_token = tl.load(draft_row_ptr)

    # Continue past match end, repeating with period seq_len - match_end.
    cols = tl.arange(0, DRAFTS_POW2)
    col_mask = cols < num_drafts
    period = tl.maximum(seq_len - match_end, 1)
    src = match_end + 1 + cols % period
    from_history = col_mask & (src < seq_len)
    proposal = tl.load(history_row_ptr + src, mask=from_history, other=0).to(tl.int64)
    proposal = tl.where(from_history, proposal, bonus_token)

    tl.store(proposal_row_ptr + cols, proposal, mask=col_mask)
    draft_chain = tl.load(draft_row_ptr + 1 + cols, mask=col_mask, other=0)
    diverges = tl.max(((proposal != draft_chain) & col_mask).to(tl.int32), axis=0) > 0
    eligible = has_match & (match_len >= min_match) & diverges
    # Use lookup chain only once request's own steps scored it ahead.
    use_proposal = eligible & (tl.load(policy_score_ptr) > 0)
    tl.store(draft_chain_row_ptr + cols, draft_chain, mask=col_mask)
    tl.store(lookup_state_ptr, eligible.to(tl.int32) + use_proposal.to(tl.int32))
    tl.store(draft_row_ptr + 1 + cols, proposal, mask=col_mask & use_proposal)


@triton.jit
def _prompt_lookup_propose_kernel(
    history_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    policy_scores_ptr,
    best_keys_ptr,
    arrivals_ptr,
    proposals_ptr,
    draft_chains_ptr,
    lookup_states_ptr,
    history_row_stride,
    history_width,
    draft_tokens_row_stride,
    proposals_row_stride,
    draft_chains_row_stride,
    num_splits,
    num_drafts,
    min_match,
    MAX_MATCH: tl.constexpr,
    BLOCK: tl.constexpr,
    DRAFTS_POW2: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    seq_len = tl.minimum(tl.load(seq_lens_ptr + row).to(tl.int64), history_width)
    draft_row_ptr = draft_tokens_ptr + row * draft_tokens_row_stride
    bonus_token = tl.load(draft_row_ptr).to(tl.int32)
    history_row_ptr = history_ptr + req_idx * history_row_stride

    offs = tl.arange(0, BLOCK).to(tl.int64)
    best = tl.full((BLOCK,), -1, tl.int64)
    # Candidates end in [0, seq_len); the query suffix ends at S[seq_len] (bonus).
    for start in range(split * BLOCK, seq_len, num_splits * BLOCK):
        ends = start + offs
        alive = ends < seq_len
        match_len = tl.zeros((BLOCK,), tl.int64)
        for t in tl.static_range(MAX_MATCH):
            if t == 0:
                query = bonus_token
            else:
                query = tl.load(
                    history_row_ptr + (seq_len - t), mask=seq_len >= t, other=-1
                )
            # Masked by range, not `alive`: loads issue ahead of the compares.
            pos = ends - t
            in_range = (ends < seq_len) & (pos >= 0)
            token = tl.load(history_row_ptr + pos, mask=in_range, other=-1)
            alive = alive & in_range & (token == query)
            match_len += alive.to(tl.int64)
        key = (match_len << 32) + ends
        best = tl.maximum(best, tl.where(ends < seq_len, key, -1))

    # Last arriver chooses and resets the scratch to (-1, 0).
    tl.atomic_max(best_keys_ptr + row, tl.max(best, axis=0))
    arrival = tl.atomic_add(arrivals_ptr + row, 1)
    if arrival == num_splits - 1:
        row_best = tl.atomic_xchg(best_keys_ptr + row, -1)
        tl.atomic_xchg(arrivals_ptr + row, 0)
        _select_and_override(
            row_best,
            history_row_ptr,
            seq_len,
            draft_row_ptr,
            policy_scores_ptr + req_idx,
            proposals_ptr + row * proposals_row_stride,
            draft_chains_ptr + row * draft_chains_row_stride,
            lookup_states_ptr + row,
            num_drafts,
            min_match,
            DRAFTS_POW2,
        )


@triton.jit
def _prompt_lookup_commit_kernel(
    history_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    policy_scores_ptr,
    proposals_ptr,
    draft_chains_ptr,
    lookup_states_ptr,
    history_row_stride,
    history_width,
    draft_tokens_row_stride,
    out_tokens_row_stride,
    proposals_row_stride,
    draft_chains_row_stride,
    num_drafts,
    score_limit,
    BLOCK: tl.constexpr,
    UPDATE_POLICY: tl.constexpr,
):
    row = tl.program_id(0)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    commit_len = tl.load(commit_lens_ptr + row).to(tl.int64)
    history_row_ptr = history_ptr + req_idx * history_row_stride
    out_row_ptr = out_tokens_ptr + row * out_tokens_row_stride

    # Committed: the verify input, then out_tokens[:commit_len - 1] (not the bonus).
    cols = tl.arange(0, BLOCK).to(tl.int64)
    current_token = tl.load(draft_tokens_ptr + row * draft_tokens_row_stride)
    prev_out = tl.load(
        out_row_ptr + cols - 1, mask=(cols >= 1) & (cols < commit_len), other=0
    )
    committed = tl.where(cols == 0, current_token, prev_out)
    pos = seq_len + cols
    tl.store(
        history_row_ptr + pos,
        committed.to(tl.int32),
        mask=(cols < commit_len) & (pos < history_width),
    )

    if UPDATE_POLICY:
        lookup_state = tl.load(lookup_states_ptr + row)
        if (lookup_state == _STATE_DRAFT_KEPT) | (lookup_state == _STATE_LOOKUP_USED):
            # Unverified chain's match length (exact up to commit_len).
            num_correct = commit_len - 1
            draft_mask = cols < num_drafts
            truth = tl.load(out_row_ptr + cols, mask=cols < commit_len, other=0)
            proposal = tl.load(
                proposals_ptr + row * proposals_row_stride + cols,
                mask=draft_mask,
                other=0,
            )
            draft_chain = tl.load(
                draft_chains_ptr + row * draft_chains_row_stride + cols,
                mask=draft_mask,
                other=0,
            )
            used_proposal = lookup_state == _STATE_LOOKUP_USED
            other = tl.where(used_proposal, draft_chain, proposal)
            limit = tl.minimum(commit_len, num_drafts)
            mismatch = (cols < limit) & (other != truth)
            other_len = tl.min(tl.where(mismatch, cols, limit), axis=0)
            other_better = (other_len > num_correct).to(tl.int32)
            chosen_better = (other_len < num_correct).to(tl.int32)
            delta = tl.where(
                used_proposal,
                chosen_better - other_better,
                other_better - chosen_better,
            )
            score = tl.load(policy_scores_ptr + req_idx) + delta
            score = tl.minimum(tl.maximum(score, -score_limit), score_limit)
            tl.store(policy_scores_ptr + req_idx, score)


@triton.jit
def _prompt_lookup_write_history_kernel(
    history_ptr,
    policy_scores_ptr,
    tokens_ptr,
    segments_ptr,
    history_row_stride,
    history_width,
    num_segments,
    BLOCK: tl.constexpr,
):
    seg = tl.program_id(0)
    block = tl.program_id(1)
    # segments: int64 [5, num_segments] = (row, start, length, src_offset, reset)
    req_idx = tl.load(segments_ptr + seg)
    start = tl.load(segments_ptr + num_segments + seg)
    length = tl.load(segments_ptr + 2 * num_segments + seg)
    src_offset = tl.load(segments_ptr + 3 * num_segments + seg)
    offs = block * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    pos = start + offs
    mask = (offs < length) & (pos < history_width)
    tokens = tl.load(tokens_ptr + src_offset + offs, mask=mask, other=0)
    tl.store(
        history_ptr + req_idx * history_row_stride + pos,
        tokens.to(tl.int32),
        mask=mask,
    )
    if block == 0:
        reset = tl.load(segments_ptr + 4 * num_segments + seg)
        if reset != 0:
            tl.store(policy_scores_ptr + req_idx, 0)


def pick_prompt_lookup_num_splits(*, batch_size: int, num_sms: int) -> int:
    """Programs per request for the scan: about four waves over the SMs."""
    return max(1, min(_MAX_SPLITS, (4 * num_sms) // max(batch_size, 1)))


def prompt_lookup_propose(
    *,
    history: torch.Tensor,
    policy_scores: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    best_keys: torch.Tensor,
    arrivals: torch.Tensor,
    proposals: torch.Tensor,
    draft_chains: torch.Tensor,
    lookup_states: torch.Tensor,
    num_splits: int,
    min_match: int,
    max_match: int,
) -> None:
    """Override ``draft_tokens[:, 1:]`` (row-major int64 ``[bs, block_size]``, column 0 the bonus)
    in place where the policy picks the lookup chain; ``proposals`` / ``draft_chains`` get both
    chains, ``lookup_states`` the state; ``best_keys`` / ``arrivals`` scratch holds -1 / 0 on entry
    and exit. ``num_splits`` in [1, 64]."""
    batch_size, block_size = draft_tokens.shape
    if batch_size == 0 or block_size <= 1:
        return
    if not 1 <= max_match <= PROMPT_LOOKUP_MAX_MATCH_LIMIT:
        raise ValueError(f"max_match must be in [1, {PROMPT_LOOKUP_MAX_MATCH_LIMIT}].")

    num_drafts = block_size - 1
    _prompt_lookup_propose_kernel[(batch_size, num_splits)](
        history,
        req_pool_indices,
        seq_lens,
        draft_tokens,
        policy_scores,
        best_keys,
        arrivals,
        proposals,
        draft_chains,
        lookup_states,
        history.stride(0),
        history.shape[1],
        draft_tokens.stride(0),
        proposals.stride(0),
        draft_chains.stride(0),
        num_splits,
        num_drafts,
        min_match,
        MAX_MATCH=max_match,
        BLOCK=_MATCH_BLOCK,
        DRAFTS_POW2=triton.next_power_of_2(num_drafts),
        num_warps=4,
    )


def prompt_lookup_commit(
    *,
    history: torch.Tensor,
    policy_scores: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    out_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
    proposals: torch.Tensor,
    draft_chains: torch.Tensor,
    lookup_states: torch.Tensor,
    score_limit: int,
    update_policy: bool,
) -> None:
    """Append committed tokens to history; with ``update_policy`` (propose ran) score lookup vs
    draft chain. ``seq_lens``: pre-verify; ``out_tokens[i, :commit_lens[i]]`` ends with bonus."""
    batch_size, block_size = draft_tokens.shape
    if batch_size == 0:
        return

    _prompt_lookup_commit_kernel[(batch_size,)](
        history,
        req_pool_indices,
        seq_lens,
        draft_tokens,
        out_tokens,
        commit_lens,
        policy_scores,
        proposals,
        draft_chains,
        lookup_states,
        history.stride(0),
        history.shape[1],
        draft_tokens.stride(0),
        out_tokens.stride(0),
        proposals.stride(0),
        draft_chains.stride(0),
        block_size - 1,
        score_limit,
        BLOCK=triton.next_power_of_2(block_size),
        UPDATE_POLICY=update_policy,
        num_warps=1,
    )


def prompt_lookup_write_history(
    *,
    history: torch.Tensor,
    policy_scores: torch.Tensor,
    tokens: torch.Tensor,
    segments: torch.Tensor,
    max_segment_len: int,
) -> None:
    """``history[row, start:start+length] = tokens[src_offset:src_offset+length]`` per column of
    int64 ``segments`` [5, n]; nonzero ``reset`` zeroes the row's score; ``max_segment_len``
    bounds ``length`` (host)."""
    num_segments = segments.shape[1]
    if num_segments == 0:
        return
    num_blocks = max(1, triton.cdiv(max_segment_len, _WRITE_BLOCK))
    _prompt_lookup_write_history_kernel[(num_segments, num_blocks)](
        history,
        policy_scores,
        tokens,
        segments,
        history.stride(0),
        history.shape[1],
        num_segments,
        BLOCK=_WRITE_BLOCK,
        num_warps=4,
    )
