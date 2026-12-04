"""Prompt lookup next to DFLASH: a request whose last tokens repeat an earlier span of its own history (prompt or
output) gets that span's continuation as its draft, when the match is at least SGLANG_DFLASH_PROMPT_LOOKUP_MIN_MATCH
tokens long (default 8; 0 = off).

Drafts come from the requests themselves and run next to DFlash. Verification treats DFLASH drafts as fixed
proposals (greedy: argmax match; sampling: target-only rejection), so a lookup proposal changes how many tokens a
step accepts, never what is committed. Steps whose verify uses the drafter's own distribution (selector / LiLiCorr
sampling) or a grammar keep DFlash's draft. The history lives on the device: prompt tokens are copied at prefill,
committed tokens at every verify, so nothing waits on the host inside the overlap loop. A history row belongs to one
request object and one pool allocation of that row (the Req itself, by weak reference, and the row's generation), so a
recycled row, a reused rid or a pool flush (which resets generations) starts from an empty copy. TP rank 0's
draft is broadcast to the group every eligible step (as SpecTpSync does for stock's decisions), so a rank whose
history broke (it stops proposing) can never desynchronize the ranks.
"""

from __future__ import annotations

import logging
import weakref
from array import array
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

logger = logging.getLogger(__name__)

NGRAM = 4  # tokens matched before extending the match backwards
MAX_EXTEND = 28  # backward extension cap (a match is at most NGRAM + MAX_EXTEND long)
MAX_HISTORY_BYTES = 256 << 20  # device memory bound of the history; a larger pool leaves the feature off


@triton.jit
def _lookup_kernel(
    HIST,  # int32 [rows, hist_len]; -1 where unknown
    SLOT,  # int64 [B] history row of each request
    PREFIX,  # [B] each request's prefix_len: tokens 0..prefix_len are known, the last is the step's bonus token
    OUT,  # [B, DRAFT] proposals (row stride out_stride), overwritten only where the match is long enough
    MATCH,  # int32 [B] match length (0: none)
    hist_len,
    out_stride,
    min_len,
    NGRAM: tl.constexpr,
    DRAFT: tl.constexpr,
    DRAFT_P2: tl.constexpr,
    MAX_EXTEND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    row = HIST + tl.load(SLOT + b) * hist_len
    end = tl.load(PREFIX + b).to(tl.int32) + 1
    if end < NGRAM + 1:
        tl.store(MATCH + b, 0)
        return
    # Latest start p < end - NGRAM whose NGRAM tokens equal the last NGRAM known tokens: blocks from the end
    # backwards, stopping at the first block with a match.
    last = end - NGRAM  # exclusive bound on p
    best = -1
    blk = ((last - 1) // BLOCK) * BLOCK
    while (blk >= 0) & (best < 0):
        p = blk + tl.arange(0, BLOCK)
        ok = p < last
        for j in tl.static_range(NGRAM):
            q = tl.load(row + last + j)
            ok = ok & (tl.load(row + p + j, mask=ok, other=-2) == q)
        best = tl.max(tl.where(ok, p, -1), axis=0)
        blk -= BLOCK
    if best < 0:
        tl.store(MATCH + b, 0)
        return
    # Extend backwards: a longer agreement before the n-gram is stronger evidence of a copy.
    ext = 0
    for k in tl.static_range(1, MAX_EXTEND + 1):
        a = best - k
        c = last - k
        same = (a >= 0) & (tl.load(row + tl.maximum(a, 0)) == tl.load(row + tl.maximum(c, 0)))
        ext = tl.where(same & (ext == k - 1), k, ext)
    length = NGRAM + ext
    tl.store(MATCH + b, length)
    # Continuation of the match; past the known tokens it repeats with the match's period.
    period = last - best
    d = tl.arange(0, DRAFT_P2)
    src = best + NGRAM + d % period
    use = (d < DRAFT) & (length >= min_len)
    tok = tl.load(row + src, mask=use, other=-1)
    use = use & (tok >= 0)
    prev = tl.load(OUT + b * out_stride + d, mask=d < DRAFT)
    tl.store(OUT + b * out_stride + d, tl.where(use, tok.to(prev.dtype), prev), mask=d < DRAFT)


@triton.jit
def _commit_kernel(HIST, SLOT, PREFIX, TOKENS, COUNT, hist_len, BLOCK_P2: tl.constexpr, BLOCK: tl.constexpr):
    """HIST[SLOT[b], PREFIX[b] + 1 + i] = TOKENS[b, i] for i < COUNT[b]."""
    b = tl.program_id(0)
    i = tl.arange(0, BLOCK_P2)
    pos = tl.load(PREFIX + b).to(tl.int32) + 1 + i
    keep = (i < BLOCK) & (i < tl.load(COUNT + b)) & (pos < hist_len)
    tok = tl.load(TOKENS + b * BLOCK + i, mask=keep, other=0)
    tl.store(HIST + tl.load(SLOT + b) * hist_len + pos, tok.to(tl.int32), mask=keep)


def lookup(history: torch.Tensor, slots: torch.Tensor, prefix_lens: torch.Tensor, proposals: torch.Tensor, *,
           min_len: int, block: int = 2048) -> torch.Tensor:
    """Overwrites the rows of ``proposals`` [B, draft] (unit column stride; the tokens after position prefix_len)
    whose match is at least ``min_len`` tokens long; returns the match lengths [B] (0 = none)."""
    batch, draft = proposals.shape
    assert proposals.stride(1) == 1
    match = torch.empty(batch, dtype=torch.int32, device=history.device)
    _lookup_kernel[(batch,)](history, slots, prefix_lens, proposals, match, history.shape[1], proposals.stride(0),
                             min_len, NGRAM=NGRAM, DRAFT=draft, DRAFT_P2=triton.next_power_of_2(draft),
                             MAX_EXTEND=MAX_EXTEND, BLOCK=block, num_warps=8)
    return match


def commit(history: torch.Tensor, slots: torch.Tensor, prefix_lens: torch.Tensor, tokens: torch.Tensor,
           counts: torch.Tensor) -> None:
    """Writes the first counts[b] tokens of tokens[b] at positions prefix_len + 1 onwards."""
    bs, block = tokens.shape
    _commit_kernel[(bs,)](history, slots, prefix_lens, tokens.contiguous(), counts, history.shape[1],
                          BLOCK_P2=triton.next_power_of_2(block), BLOCK=block)


class _State:
    """Exists on every rank while the feature is on (the broadcast depends on that); `healthy` is rank-local."""

    def __init__(self, worker, min_match: int):
        self.min_match = min_match
        self.healthy = True
        self.owner = {}  # history row -> (weakref to its Req, pool row generation, tokens copied from the host)
        self.history = self.generation = None
        self.vocab_size = 0
        try:
            runner = worker.model_runner
            pool = runner.req_to_token_pool
            self.generation = pool.req_generation  # CPU, bumped by every row allocation
            self.vocab_size = int(runner.model_config.vocab_size)
            width = runner.model_config.context_len + int(worker.block_size) + 1
            rows = pool.req_to_token.shape[0]
            if 4 * rows * width > MAX_HISTORY_BYTES:
                raise MemoryError(f"history {rows} x {width} int32 exceeds {MAX_HISTORY_BYTES >> 20} MiB")
            self.history = torch.full((rows, width), -1, dtype=torch.int32, device=pool.req_to_token.device)
            logger.info("DFLASH prompt lookup on: min match %d, history %s", min_match, tuple(self.history.shape))
        except Exception as exc:
            self.fail(exc)

    def fail(self, exc: Exception) -> None:
        if self.healthy:
            self.healthy = False
            logger.warning("DFLASH prompt lookup stops proposing on this rank (rank 0's drafts still apply): %r", exc)


_ATTR = "_muse_prompt_lookup"  # the worker's state (None: off), set at its first prefill


def state_of(worker) -> Optional[_State]:
    return getattr(worker, _ATTR, None)


def _state(worker) -> Optional[_State]:
    if not hasattr(worker, _ATTR):
        min_match = envs.SGLANG_DFLASH_PROMPT_LOOKUP_MIN_MATCH.get()
        setattr(worker, _ATTR, _State(worker, min_match) if min_match > 0 else None)
    return getattr(worker, _ATTR)


def on_prefill(worker, batch, next_token_ids: torch.Tensor, seq_lens: torch.Tensor) -> None:
    """Copies the fill tokens each request's row allocation has not yet received (all of them for a new allocation:
    cached prefixes included), then the sampled token at seq_len (an unfinished chunk's is overwritten later)."""
    state = _state(worker)
    if state is None or not state.healthy:
        return
    try:
        width = state.history.shape[1]
        for i, req in enumerate(batch.reqs):
            row = req.kv.req_pool_idx
            generation = int(state.generation[row])
            end = min(batch.prefix_lens[i] + batch.extend_lens[i], width - 1)
            owner, owner_generation, filled = state.owner.get(row, (None, None, 0))
            start = filled if owner is not None and owner() is req and owner_generation == generation else 0
            fill = req.full_untruncated_fill_ids
            if len(fill) < end:
                fill = req.origin_input_ids
            ids = fill[start:end]
            if len(ids) == end - start > 0:
                ids = torch.frombuffer(ids, dtype=torch.int64) if isinstance(ids, array) else torch.tensor(ids)
                # Placeholder ids (multimodal pads) are not vocabulary tokens: they must never become drafts.
                host = ids.masked_fill((ids < 0) | (ids >= state.vocab_size), -1).to(torch.int32)
                if state.history.is_cuda:
                    host = host.pin_memory()
                state.history[row, start:end].copy_(host, non_blocking=True)
            state.owner[row] = (weakref.ref(req), generation, max(end, start))
        rows = batch.req_pool_indices.to(torch.int64)
        state.history[rows, seq_lens.to(torch.int64).clamp(max=width - 1)] = next_token_ids.to(torch.int32)
    except Exception as exc:  # never fail a prefill over drafting
        state.fail(exc)


def propose(worker, batch, prefix_lens: torch.Tensor, draft_tokens: torch.Tensor) -> None:
    """Overwrites draft_tokens[:, 1:] (the drafts after the bonus at prefix_len) where the lookup matches, then
    makes every TP rank use rank 0's block."""
    state = state_of(worker)
    if state is None or batch.has_grammar or getattr(worker, "_selector_sample", None) is not None:
        return
    if state.healthy:
        try:
            lookup(state.history, batch.req_pool_indices.to(torch.int64), prefix_lens, draft_tokens[:, 1:],
                   min_len=state.min_match)
        except Exception as exc:
            state.fail(exc)
    worker._tp_sync.sync(SpecTpSyncSite.DFLASH_PROMPT_LOOKUP, draft_tokens)


def on_commit(worker, batch, prefix_lens: torch.Tensor, out_tokens: torch.Tensor, commit_lens: torch.Tensor) -> None:
    """Committed tokens of a verify step sit at prefix_len + 1 + i (prefix_len holds the step's bonus)."""
    state = state_of(worker)
    if state is None or not state.healthy:
        return
    try:
        commit(state.history, batch.req_pool_indices.to(torch.int64), prefix_lens, out_tokens, commit_lens)
    except Exception as exc:
        state.fail(exc)


__all__ = ["commit", "lookup", "on_commit", "on_prefill", "propose", "state_of"]
