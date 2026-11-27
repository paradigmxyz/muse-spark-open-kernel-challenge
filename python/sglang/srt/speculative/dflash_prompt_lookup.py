"""Prompt-lookup drafting that can stand in for the DFLASH block, per request.

Each request's committed tokens (prompt and output) live in a device history
table. Every decode step looks for the longest earlier occurrence of the
current suffix; where one exists, its continuation competes with the DFLASH
proposal for the same verify slots. Greedy verification keeps outputs exact,
and the DFLASH drafter still runs every step, so its state is unchanged.

The choice is per request: both proposals are scored after every verify by how
many leading tokens agree with what the target committed, and the n-gram
proposal is used while its running score is at least DFLASH's.

All work is stream-ordered device kernels, so the overlap scheduler keeps its
host-sync budget. Only the request's own tokens are read.
"""

from __future__ import annotations

from array import array
from typing import List

import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import is_pin_memory_available

# best = (match_len << _POS_BITS) | pos. Positions need _POS_BITS bits and the
# match length the rest of an int32, so the context is capped below 2**_POS_BITS.
_POS_BITS = 20
_MAX_MATCH = 31
_CHUNK = 4096
_BLOCK = 1024
# Arbitrary; a few steps of history without reacting to a single miss.
_SCORE_DECAY = 0.25


@triton.jit
def _match_kernel(
    history,
    history_stride,
    rows_ptr,
    prefix_lens_ptr,
    best_ptr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    POS_BITS: tl.constexpr,
):
    # history[row, prefix] is the bonus token; the suffix ends there.
    b = tl.program_id(0)
    lo = tl.program_id(1) * CHUNK
    prefix = tl.load(prefix_lens_ptr + b).to(tl.int64)
    if lo >= prefix:
        return
    base = history + tl.load(rows_ptr + b).to(tl.int64) * history_stride
    best = tl.zeros((), dtype=tl.int32)
    for off in range(0, CHUNK, BLOCK):
        # p is the end of an earlier occurrence; its continuation starts at p + 1.
        p = lo + off + tl.arange(0, BLOCK)
        alive = p < prefix
        match_len = tl.zeros((BLOCK,), dtype=tl.int32)
        for j in tl.static_range(MAX_MATCH):
            # p < prefix, so p >= j also keeps prefix - j in range.
            ok = alive & (p >= j)
            earlier = tl.load(base + p - j, mask=ok, other=-1)
            current = tl.load(base + prefix - j)
            alive = ok & (earlier == current)
            match_len += alive.to(tl.int32)
        # Longest match first, then the most recent; integer max is order-free,
        # so every TP rank picks the same occurrence.
        score = tl.where(match_len > 0, (match_len << POS_BITS) | p.to(tl.int32), 0)
        best = tl.maximum(best, tl.max(score, axis=0))
    tl.atomic_max(best_ptr + b, best)


@triton.jit
def _select_kernel(
    history,
    history_stride,
    rows_ptr,
    prefix_lens_ptr,
    best_ptr,
    draft_tokens_ptr,
    dflash_drafts_ptr,
    lookup_drafts_ptr,
    score_lookup_ptr,
    score_dflash_ptr,
    min_match,
    substitute,
    NUM_DRAFTS: tl.constexpr,
    NUM_DRAFTS_P2: tl.constexpr,
    POS_BITS: tl.constexpr,
):
    # draft_tokens: [bs, NUM_DRAFTS + 1], column 0 is the bonus token. Both
    # proposals are recorded even when `substitute` is 0, so scoring continues.
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    prefix = tl.load(prefix_lens_ptr + b).to(tl.int64)
    best = tl.load(best_ptr + b)
    match_len = best >> POS_BITS
    pos = (best & ((1 << POS_BITS) - 1)).to(tl.int64)
    k = tl.arange(0, NUM_DRAFTS_P2)
    kmask = k < NUM_DRAFTS
    has_lookup = match_len >= min_match
    # A self-overlapping match repeats with period prefix - pos.
    period = tl.maximum(prefix - pos, 1)
    lookup = tl.load(
        history + row * history_stride + pos + 1 + (k % period), mask=kmask, other=-1
    ).to(tl.int64)
    lookup = tl.where(has_lookup, lookup, -1)
    chain = draft_tokens_ptr + b * (NUM_DRAFTS + 1) + 1 + k
    dflash = tl.load(chain, mask=kmask, other=0)
    tl.store(dflash_drafts_ptr + b * NUM_DRAFTS + k, dflash, mask=kmask)
    tl.store(lookup_drafts_ptr + b * NUM_DRAFTS + k, lookup, mask=kmask)
    if substitute != 0:
        use_lookup = has_lookup & (
            tl.load(score_lookup_ptr + row) >= tl.load(score_dflash_ptr + row)
        )
        if use_lookup:
            tl.store(chain, lookup, mask=kmask)


@triton.jit
def _leading_agreement(drafts, accept_tokens, valid):
    agree = tl.where(valid, (drafts == accept_tokens).to(tl.int32), 1)
    return tl.sum(tl.cumprod(agree, axis=0) * valid.to(tl.int32), axis=0)


@triton.jit
def _commit_kernel(
    history,
    history_stride,
    history_width,
    rows_ptr,
    prefix_lens_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    dflash_drafts_ptr,
    lookup_drafts_ptr,
    score_lookup_ptr,
    score_dflash_ptr,
    decay,
    NUM_DRAFTS: tl.constexpr,
    NUM_DRAFTS_P2: tl.constexpr,
):
    # out_tokens[b, :commit_len] are the accepted drafts and the new bonus token.
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    prefix = tl.load(prefix_lens_ptr + b).to(tl.int64)
    commit_len = tl.load(commit_lens_ptr + b)
    k = tl.arange(0, NUM_DRAFTS_P2)
    valid = k < commit_len
    accept_tokens = tl.load(
        out_tokens_ptr + b * (NUM_DRAFTS + 1) + k, mask=k < NUM_DRAFTS + 1, other=-3
    )
    dst = prefix + 1 + k
    tl.store(
        history + row * history_stride + dst,
        accept_tokens.to(tl.int32),
        mask=valid & (dst < history_width),
    )
    # Agreement with the committed tokens is exact for the proposal that was
    # verified, and a lower bound for the other one when it agrees throughout.
    lookup = tl.load(lookup_drafts_ptr + b * NUM_DRAFTS + k, mask=k < NUM_DRAFTS, other=-4)
    dflash = tl.load(dflash_drafts_ptr + b * NUM_DRAFTS + k, mask=k < NUM_DRAFTS, other=-4)
    if tl.load(lookup_drafts_ptr + b * NUM_DRAFTS) >= 0:
        lookup_score = _leading_agreement(lookup, accept_tokens, valid).to(tl.float32)
        dflash_score = _leading_agreement(dflash, accept_tokens, valid).to(tl.float32)
        old_lookup = tl.load(score_lookup_ptr + row)
        old_dflash = tl.load(score_dflash_ptr + row)
        tl.store(score_lookup_ptr + row, old_lookup + decay * (lookup_score - old_lookup))
        tl.store(score_dflash_ptr + row, old_dflash + decay * (dflash_score - old_dflash))


def _host_tokens(tokens, count: int) -> torch.Tensor:
    # Request token ids are int64 arrays; read them without a Python-level copy.
    if isinstance(tokens, array) and tokens.itemsize == 8:
        return torch.frombuffer(tokens, dtype=torch.int64, count=count)
    return torch.tensor(tokens[:count], dtype=torch.int64)


class DFlashPromptLookup:
    """Per-request token history and the lookup proposer over it."""

    def __init__(
        self,
        *,
        num_rows: int,
        context_len: int,
        block_size: int,
        min_match: int,
        device: torch.device,
    ) -> None:
        if not 1 <= min_match <= _MAX_MATCH:
            raise ValueError(
                f"prompt-lookup min match must be in [1, {_MAX_MATCH}], got {min_match}."
            )
        # +2 blocks: the bonus token and one verify block past the context.
        self.width = context_len + 2 * block_size
        if self.width >= 1 << _POS_BITS:
            raise ValueError(
                f"prompt lookup supports contexts below {1 << _POS_BITS} tokens, "
                f"got {context_len}."
            )
        self.num_drafts = block_size - 1
        self.min_match = min_match
        self.device = device
        self.history = torch.zeros(
            (num_rows, self.width), dtype=torch.int32, device=device
        )
        self.score_lookup = torch.zeros(num_rows, dtype=torch.float32, device=device)
        self.score_dflash = torch.zeros(num_rows, dtype=torch.float32, device=device)
        self._best = torch.zeros(num_rows, dtype=torch.int32, device=device)
        self._dflash_drafts = torch.empty(
            (num_rows, self.num_drafts), dtype=torch.int64, device=device
        )
        self._lookup_drafts = torch.empty_like(self._dflash_drafts)
        self._num_chunks = triton.cdiv(self.width, _CHUNK)
        self._pin = is_pin_memory_available(device)

    def load_requests(
        self,
        *,
        rows: List[int],
        token_arrays: List,
        bonus_tokens: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> None:
        """Copy each request's committed tokens and first bonus token in.

        ``token_arrays`` are int64 ``array``s of the committed tokens, so row
        ``rows[i]`` holds ``token_arrays[i]`` followed by ``bonus_tokens[i]``.
        """
        lens = [min(len(tokens), self.width - 1) for tokens in token_arrays]
        staging = torch.empty(sum(lens), dtype=torch.int32, pin_memory=self._pin)
        offset = 0
        for tokens, n in zip(token_arrays, lens):
            if n:
                staging[offset : offset + n].copy_(_host_tokens(tokens, n))
            offset += n
        device_tokens = staging.to(self.device, non_blocking=self._pin)
        offset = 0
        for row, n in zip(rows, lens):
            self.history[row, :n].copy_(device_tokens[offset : offset + n])
            offset += n
        row_index = torch.tensor(rows, dtype=torch.int64, pin_memory=self._pin).to(
            self.device, non_blocking=self._pin
        )
        bonus_pos = seq_lens.to(torch.int64).clamp(max=self.width - 1)
        self.history[row_index, bonus_pos] = bonus_tokens.to(torch.int32)
        self.score_lookup[row_index] = 0.0
        self.score_dflash[row_index] = 0.0

    def propose(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        substitute: bool,
    ) -> None:
        """Overwrite ``draft_tokens[:, 1:]`` in rows where the lookup wins.

        ``substitute=False`` only records the proposals; a sampled verify scores
        drafts against the draft model's own distribution, so it must keep them.
        """
        bs = draft_tokens.shape[0]
        best = self._best[:bs]
        best.zero_()
        _match_kernel[(bs, self._num_chunks)](
            self.history,
            self.history.stride(0),
            req_pool_indices,
            prefix_lens,
            best,
            CHUNK=_CHUNK,
            BLOCK=_BLOCK,
            MAX_MATCH=_MAX_MATCH,
            POS_BITS=_POS_BITS,
        )
        _select_kernel[(bs,)](
            self.history,
            self.history.stride(0),
            req_pool_indices,
            prefix_lens,
            best,
            draft_tokens,
            self._dflash_drafts,
            self._lookup_drafts,
            self.score_lookup,
            self.score_dflash,
            self.min_match,
            int(substitute),
            NUM_DRAFTS=self.num_drafts,
            NUM_DRAFTS_P2=triton.next_power_of_2(self.num_drafts),
            POS_BITS=_POS_BITS,
        )

    def commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Append the committed tokens and score both proposals."""
        bs = out_tokens.shape[0]
        _commit_kernel[(bs,)](
            self.history,
            self.history.stride(0),
            self.width,
            req_pool_indices,
            prefix_lens,
            out_tokens,
            commit_lens,
            self._dflash_drafts,
            self._lookup_drafts,
            self.score_lookup,
            self.score_dflash,
            _SCORE_DECAY,
            NUM_DRAFTS=self.num_drafts,
            NUM_DRAFTS_P2=triton.next_power_of_2(self.num_drafts + 1),
        )
