"""Request-local suffix-match drafts merged into greedy DFlash verify blocks.

Agentic and coding turns often repeat text the request has already seen: code
from the prompt, a diff of it, an earlier answer. Retrieval drafters (prompt
lookup, SuffixDecoding, SAM-Decoding) exploit this by matching the end of the
text against its own history. Here drafts come only from the request's own
tokens, so each request-pool slot keeps one GPU row with its prompt and its
verified output, and nothing is shared across requests.

Each verify step adds two launches for the whole batch: a scan for the
longest, most recent match of the text ending at the block's first token, and
a merge into the DFlash drafts. Where the two drafts agree nothing changes; at
their first disagreement the lookup continuation replaces the rest of the
block only when the matched context (match length plus the agreeing draft
tokens) is long. Verification is unchanged, so the committed tokens are the
target's greedy tokens either way; only how many are accepted per step moves.
"""

import logging
import weakref
from array import array
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Longest match the scan measures; longer matches tie and the newest wins.
_MAX_MATCH = 32
# History positions per scan program.
_SCAN_BLOCK = 1024
# Matched tokens plus agreeing draft tokens needed before the lookup may
# overrule a DFlash draft token. DFlash is usually right where the two differ
# and short matches are common in long code contexts; n-gram lookup in front
# of MTP drafting measured minimum matches of 12 ahead of 5 on copy and
# code-editing workloads.
_MIN_SWITCH_CONTEXT = 12
# A match is packed as (length << _POS_BITS) | end so one integer max picks
# the longest match and, among equals, the newest one.
_POS_BITS = 18
# The table is skipped (lookup off) above this size.
_MAX_TABLE_BYTES = 1 << 30


@triton.jit
def _scan_kernel(
    hist_ptr,
    row_len,
    count_ptr,
    slot_ptr,
    prefix_ptr,
    draft_ptr,
    draft_stride,
    best_ptr,
    num_slots,
    MAX_MATCH: tl.constexpr,
    BLOCK: tl.constexpr,
    POS_BITS: tl.constexpr,
    MIN_MATCH: tl.constexpr,
):
    # Program (b, c) tries every history end q in its block: how many tokens
    # ending at q equal the tokens ending at the anchor (position prefix).
    b = tl.program_id(0)
    prefix = tl.load(prefix_ptr + b).to(tl.int32)
    if tl.program_id(1) * BLOCK >= prefix:
        return
    slot = tl.load(slot_ptr + b)
    slot_ok = (slot >= 0) & (slot < num_slots)
    slot = tl.where(slot_ok, slot, 0).to(tl.int64)
    anchor = tl.load(draft_ptr + b * draft_stride).to(tl.int32)
    count = tl.load(count_ptr + slot)
    row = hist_ptr + slot * row_len
    # The anchor is either not recorded yet (count == prefix) or recorded and
    # equal to the block's first token; anything else is a stale row.
    recorded = tl.load(
        row + prefix,
        mask=slot_ok & (count == prefix + 1) & (prefix >= 0) & (prefix < row_len),
        other=-1,
    )
    valid = (
        slot_ok
        & (prefix >= 1)
        & (prefix < row_len)
        & ((count == prefix) | ((count == prefix + 1) & (recorded == anchor)))
    )

    if not valid:
        return

    q = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = q < prefix
    tok = tl.load(row + q, mask=live, other=-1)
    match = live & (tok == anchor)
    length = match.to(tl.int32)
    # A shorter match cannot reach MIN_CONTEXT even if every remaining
    # draft token agrees. Reject those candidates before extending to the
    # full match limit; retain the original longest/newest ordering for all
    # candidates capable of changing a draft.
    for j in tl.static_range(1, MIN_MATCH):
        key = tl.load(row + (prefix - j), mask=prefix >= j, other=-2)
        cand = tl.load(row + (q - j), mask=match & (q >= j), other=-1)
        match = match & (q >= j) & (cand == key)
        length += match.to(tl.int32)
    if tl.sum(match.to(tl.int32), axis=0) == 0:
        return
    # All positions carry the same two loop states. Keep the tail rolled
    # instead of replicating the load/compare chain across instruction cache.
    for j in tl.range(MIN_MATCH, MAX_MATCH, loop_unroll_factor=1):
        key = tl.load(row + (prefix - j), mask=prefix >= j, other=-2)
        cand = tl.load(row + (q - j), mask=match & (q >= j), other=-1)
        match = match & (q >= j) & (cand == key)
        length += match.to(tl.int32)
    score = tl.where(length >= MIN_MATCH, (length << POS_BITS) | q, 0)
    best = tl.max(score, axis=0)
    tl.atomic_max(best_ptr + b, best, mask=best > 0)


@triton.jit
def _merge_kernel(
    hist_ptr,
    row_len,
    slot_ptr,
    prefix_ptr,
    draft_ptr,
    draft_stride,
    best_ptr,
    BLOCK_SIZE: tl.constexpr,
    MIN_CONTEXT: tl.constexpr,
    POS_BITS: tl.constexpr,
):
    b = tl.program_id(0)
    best = tl.load(best_ptr + b)
    tl.store(best_ptr + b, 0)
    found = best > 0
    length = best >> POS_BITS
    end = best & ((1 << POS_BITS) - 1)
    slot = tl.where(found, tl.load(slot_ptr + b), 0).to(tl.int64)
    prefix = tl.load(prefix_ptr + b).to(tl.int32)
    row = hist_ptr + slot * row_len

    # Lane j >= 1 holds draft token j; the lookup proposes the token after
    # its match, history[end + j], where position prefix is the anchor.
    j = tl.arange(0, BLOCK_SIZE)
    draft = tl.load(draft_ptr + b * draft_stride + j)
    pos = end + j
    has = (j >= 1) & (pos <= tl.where(found, prefix, -1))
    cont = tl.load(row + pos, mask=has & (pos < prefix), other=-1).to(draft.dtype)
    anchor = tl.load(draft_ptr + b * draft_stride)
    cont = tl.where(has & (pos == prefix), anchor, cont)

    # First lane where the drafts disagree or the continuation runs out.
    stop = (j >= 1) & ((~has) | (cont != draft))
    first = tl.min(tl.where(stop, j, BLOCK_SIZE), axis=0)
    proposes = tl.max(tl.where(j == first, has.to(tl.int32), 0), axis=0) > 0
    switch = found & proposes & (length + first - 1 >= MIN_CONTEXT)
    out = tl.where(has & (j >= tl.where(switch, first, BLOCK_SIZE)), cont, draft)
    tl.store(draft_ptr + b * draft_stride + j, out, mask=j >= 1)


@triton.jit
def _commit_kernel(
    hist_ptr,
    row_len,
    count_ptr,
    slot_ptr,
    prefix_ptr,
    draft_ptr,
    draft_stride,
    out_ptr,
    out_stride,
    commit_ptr,
    num_slots,
    BLOCK_SIZE: tl.constexpr,
    LANES: tl.constexpr,
):
    # Record the anchor and the committed tokens (accepted drafts and the
    # bonus) at positions prefix .. prefix + commit.
    b = tl.program_id(0)
    slot = tl.load(slot_ptr + b)
    slot_ok = (slot >= 0) & (slot < num_slots)
    slot = tl.where(slot_ok, slot, 0).to(tl.int64)
    prefix = tl.load(prefix_ptr + b).to(tl.int32)
    commit = tl.load(commit_ptr + b).to(tl.int32)
    count = tl.load(count_ptr + slot, mask=slot_ok, other=-1)
    anchor = tl.load(draft_ptr + b * draft_stride).to(tl.int32)
    row = hist_ptr + slot * row_len
    recorded = tl.load(
        row + prefix,
        mask=slot_ok & (count == prefix + 1) & (prefix >= 0) & (prefix < row_len),
        other=-1,
    )
    ok = (
        slot_ok
        & (prefix >= 0)
        & ((count == prefix) | ((count == prefix + 1) & (recorded == anchor)))
        & (commit >= 1)
        & (commit <= BLOCK_SIZE)
        & (prefix + commit < row_len)
    )
    lane = tl.arange(0, LANES)
    last = tl.where(ok, commit, -1)
    vals = tl.load(
        out_ptr + b * out_stride + (lane - 1),
        mask=(lane >= 1) & (lane <= last),
        other=0,
    ).to(tl.int32)
    vals = tl.where(lane == 0, anchor, vals)
    tl.store(row + prefix + lane, vals, mask=lane <= last)
    tl.store(count_ptr + slot, tl.where(ok, prefix + commit + 1, -1), mask=slot_ok)


class RequestLookup:
    """One history row per request-pool slot, on the GPU."""

    def __init__(
        self, num_slots: int, max_len: int, block_size: int, device: torch.device
    ):
        if not 1 <= block_size <= 16 or block_size & (block_size - 1):
            raise ValueError(f"block size {block_size} is not a power of two <= 16")
        if max_len >= 1 << _POS_BITS:
            raise ValueError(
                f"history length {max_len} needs more than {_POS_BITS} bits"
            )
        self.num_slots = num_slots
        self.max_len = max_len
        self.block_size = block_size
        self.hist = torch.zeros((num_slots, max_len), dtype=torch.int32, device=device)
        # Tokens recorded per slot; -1 marks a row nothing may be read from.
        self.count = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
        self.best = torch.zeros((num_slots,), dtype=torch.int32, device=device)
        # slot -> (weak reference to the request, tokens copied from the host),
        # to copy only new tokens. The request object, not its rid, owns the
        # row: a client may reuse an rid once its earlier request has finished.
        self._copied = {}

    @classmethod
    def create(cls, model_runner, block_size: int, device) -> Optional["RequestLookup"]:
        pool = model_runner.req_to_token_pool
        table = getattr(pool, "req_to_token", None)
        num_slots = int(table.shape[0]) if table is not None else int(pool.size) + 1
        max_len = int(model_runner.model_config.context_len) + 2 * block_size
        if num_slots * max_len * 4 > _MAX_TABLE_BYTES:
            logger.info("Request lookup off: %d x %d history table", num_slots, max_len)
            return None
        return cls(num_slots, max_len, block_size, device)

    def warmup(self) -> None:
        """Compile the kernels against a row nothing may read (count -1)."""
        device = self.hist.device
        slot = torch.zeros(1, dtype=torch.int64, device=device)
        prefix = torch.ones(1, dtype=torch.int64, device=device)
        draft = torch.zeros((1, self.block_size), dtype=torch.int64, device=device)
        self.count[0] = -1
        self.propose(slot, prefix, draft)
        commit = torch.ones(1, dtype=torch.int32, device=device)
        self.commit(slot, prefix, draft, draft.clone(), commit)

    def note_extend(
        self, reqs: Sequence, prefix_lens: Sequence[int], extend_lens: Sequence[int]
    ) -> None:
        """Copy each request's tokens up to the end of this extend."""
        # The stream already holds this prefill, and the driver may wait for
        # it before staging a pageable source. Pinned sources never wait, and
        # PyTorch keeps each buffer until its copy has run.
        pin = self.hist.is_cuda
        slots, ends = [], []
        for req, prefix, extend in zip(reqs, prefix_lens, extend_lens):
            slot = req.kv.req_pool_idx
            if slot is None or not 0 <= slot < self.num_slots:
                continue
            end = int(prefix) + int(extend)
            owner, copied = self._copied.get(slot, (None, 0))
            # Tokens before the prefix are this request's cached tokens.
            mine = owner is not None and owner() is req
            start = min(copied, int(prefix)) if mine else 0
            ids = req.full_untruncated_fill_ids
            if end > self.max_len or len(ids) < end:
                self._copied.pop(slot, None)
                slots.append(slot)
                ends.append(-1)
                continue
            if end > start:
                staged = torch.empty((end - start,), dtype=torch.int32, pin_memory=pin)
                if isinstance(ids, array) and ids.itemsize == 8:
                    staged.copy_(
                        torch.frombuffer(
                            ids, dtype=torch.int64, count=end - start, offset=8 * start
                        )
                    )
                else:
                    staged.copy_(torch.tensor(ids[start:end], dtype=torch.int64))
                self.hist[slot, start:end].copy_(staged, non_blocking=True)
            self._copied[slot] = (weakref.ref(req), end)
            slots.append(slot)
            ends.append(end)
        if slots:
            update = torch.tensor([slots, ends], dtype=torch.int64, pin_memory=pin)
            update = update.to(self.count.device, non_blocking=True)
            self.count.index_copy_(0, update[0], update[1].to(torch.int32))

    def propose(
        self,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Merge lookup continuations into ``draft_tokens[:, 1:]`` in place."""
        bs = draft_tokens.shape[0]
        if self.block_size == 1 or bs == 0 or bs > self.best.numel():
            return
        if draft_tokens.shape[1] != self.block_size or draft_tokens.stride(1) != 1:
            raise ValueError("draft tokens must be a row-major [bs, block] tensor")
        # Programs past a request's prefix return at once, so the grid covers
        # the longest possible history without reading the lengths back.
        _scan_kernel[(bs, triton.cdiv(self.max_len, _SCAN_BLOCK))](
            self.hist,
            self.max_len,
            self.count,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            draft_tokens.stride(0),
            self.best,
            self.num_slots,
            MAX_MATCH=_MAX_MATCH,
            MIN_MATCH=max(1, _MIN_SWITCH_CONTEXT - (self.block_size - 2)),
            BLOCK=_SCAN_BLOCK,
            POS_BITS=_POS_BITS,
        )
        _merge_kernel[(bs,)](
            self.hist,
            self.max_len,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            draft_tokens.stride(0),
            self.best,
            BLOCK_SIZE=self.block_size,
            MIN_CONTEXT=_MIN_SWITCH_CONTEXT,
            POS_BITS=_POS_BITS,
            # One warp: a lane block this small never needs more, and every
            # load of `best` then precedes its reset.
            num_warps=1,
        )

    def commit(
        self,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Append the anchor and the committed tokens of one verify step."""
        bs = draft_tokens.shape[0]
        if bs == 0:
            return
        _commit_kernel[(bs,)](
            self.hist,
            self.max_len,
            self.count,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            draft_tokens.stride(0),
            out_tokens,
            out_tokens.stride(0),
            commit_lens,
            self.num_slots,
            BLOCK_SIZE=self.block_size,
            LANES=2 * self.block_size,
            num_warps=1,
        )


__all__ = ["RequestLookup"]
