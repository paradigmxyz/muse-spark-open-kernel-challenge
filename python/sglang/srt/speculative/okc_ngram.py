"""Prompt lookup merged into DFlash verify blocks, on the GPU.

Each request-pool slot keeps its conversation's token ids in ``history[slot, pos]``. At a decode
step the block's first token (the anchor, ``block[r, 0]``) sits at position ``prefix_lens[r]`` and
``history[slot, :prefix_lens[r]]`` holds every committed token before it. The match kernel finds
the longest suffix ending at the anchor that also ends at an earlier position (the latest such
position wins a tie); when it is at least ``min_match`` tokens, the merge kernel overwrites
``block[r, 1:]`` with what followed that earlier occurrence. Greedy verify still commits the
target's own argmax, so a proposal changes how many tokens commit per step, never which ones.

Only torch and triton are imported, so the kernels can be tested on their own.
"""

from __future__ import annotations

from array import array
from typing import Dict, Sequence, Tuple

import torch
import triton
import triton.language as tl

# Longest suffix compared; a match key packs (match_len << POS_BITS) | position into an int32.
MAX_MATCH = 16
POS_BITS = 18
MAX_CAPACITY = 1 << POS_BITS
# Arbitrary; caps the history when the request pool has thousands of slots.
MAX_HISTORY_BYTES = 256 << 20
# Arbitrary; sized so a 128k-token history is 128 chunks over 64 programs per row.
_MATCH_CHUNK = 1024
_MATCH_PROGRAMS = 64


@triton.jit
def _match_kernel(
    history_ptr,
    history_stride,
    capacity,
    slots_ptr,
    prefix_lens_ptr,
    block_ptr,
    block_stride,
    best_ptr,
    MAX_MATCH_C: tl.constexpr,
    POS_BITS_C: tl.constexpr,
    CHUNK: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    r = tl.program_id(0)
    pid = tl.program_id(1)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    anchor = tl.load(prefix_lens_ptr + r).to(tl.int64)
    anchor_token = tl.load(block_ptr + r * block_stride).to(tl.int32)
    base = history_ptr + slot * history_stride
    best = tl.full((CHUNK,), -1, tl.int32)
    # Candidate end positions j < anchor, so the continuation history[j + 1] exists.
    num_chunks = tl.where(anchor < capacity, tl.cdiv(anchor, CHUNK), 0)
    for c in range(pid, num_chunks, NUM_PROGRAMS):
        j = c * CHUNK + tl.arange(0, CHUNK).to(tl.int64)
        alive = j < anchor
        match_len = tl.zeros((CHUNK,), tl.int32)
        for i in tl.static_range(MAX_MATCH_C):
            ok = alive & (j - i >= 0)
            token = tl.load(base + j - i, mask=ok, other=-1)
            if i == 0:
                suffix_token = anchor_token
            else:
                suffix_token = tl.load(
                    base + anchor - i, mask=anchor - i >= 0, other=-2
                )
            eq = ok & (token == suffix_token)
            match_len += eq.to(tl.int32)
            alive = eq
        key = tl.where(match_len > 0, (match_len << POS_BITS_C) | j.to(tl.int32), -1)
        best = tl.maximum(best, key)
    tl.atomic_max(best_ptr + r, tl.max(best, axis=0))


@triton.jit
def _merge_kernel(
    history_ptr,
    history_stride,
    capacity,
    slots_ptr,
    prefix_lens_ptr,
    best_ptr,
    block_ptr,
    block_stride,
    hit_flags_ptr,
    min_match,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    POS_BITS_C: tl.constexpr,
):
    r = tl.program_id(0)
    key = tl.load(best_ptr + r)
    # Reset for the next step, so the buffer needs no separate fill.
    tl.store(best_ptr + r, -1)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    anchor = tl.load(prefix_lens_ptr + r).to(tl.int64)
    base = history_ptr + slot * history_stride
    match_len = tl.where(key >= 0, key >> POS_BITS_C, 0)
    j = (key & ((1 << POS_BITS_C) - 1)).to(tl.int64)
    hit = (key >= 0) & (match_len >= min_match) & (anchor < capacity)
    tl.store(hit_flags_ptr + r, hit.to(tl.int32))

    k = tl.arange(0, BLOCK_POW2).to(tl.int64)
    in_block = k < BLOCK_SIZE
    row = block_ptr + r * block_stride
    old = tl.load(row + k, mask=in_block, other=0)
    anchor_token = tl.load(row)
    write = (k >= 1) & (k < tl.where(hit, BLOCK_SIZE, 1))
    # Past the anchor the continuation is unknown; repeat the matched period instead.
    period = tl.maximum(anchor - j, 1)
    pos = tl.where(j + k <= anchor, j + k, j + 1 + (k - 1) % period)
    from_history = tl.load(base + pos, mask=write & (pos < anchor), other=0).to(
        old.dtype
    )
    proposal = tl.where(pos == anchor, anchor_token, from_history)
    new = tl.where(write, proposal, old)
    tl.store(row + k, new, mask=write)
    # Record the whole block; positions past what verify commits are rewritten next step.
    tl.store(
        base + anchor + k, new.to(tl.int32), mask=in_block & (anchor + k < capacity)
    )


class NgramDraftMerger:
    """Per-slot GPU token history plus the lookup that rewrites DFlash's draft block."""

    def __init__(
        self,
        *,
        num_slots: int,
        capacity: int,
        block_size: int,
        min_match: int,
        device,
    ) -> None:
        # The request pool's req_to_token shape this merger was built for.
        self.pool_shape = (int(num_slots), int(capacity))
        self.capacity = min(
            int(capacity), MAX_CAPACITY, MAX_HISTORY_BYTES // (4 * num_slots)
        )
        self.block_size = int(block_size)
        self.min_match = int(min_match)
        # [num_slots, capacity] int32 token ids, indexed by req_pool_idx and position.
        self.history = torch.zeros(
            (num_slots, self.capacity), dtype=torch.int32, device=device
        )
        self._best = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
        # [num_slots] int32, 1 where the last step's row took a proposal.
        self.hit_flags = torch.zeros((num_slots,), dtype=torch.int32, device=device)
        # slot -> (rid, tokens of fill_ids already in the row), kept on the host.
        self._loaded: Dict[int, Tuple[str, int]] = {}

    def load_prefill(
        self,
        *,
        slots: Sequence[int],
        rids: Sequence[str],
        fill_ids: Sequence[Sequence[int]],
        extend_ends: Sequence[int],
    ) -> None:
        """Upload the part of each request's ``fill_ids[:extend_end]`` not already in its row."""
        for slot, rid, ids, extend_end in zip(slots, rids, fill_ids, extend_ends):
            prev = self._loaded.get(slot)
            start = prev[1] if prev is not None and prev[0] == rid else 0
            loaded = self._upload(slot=slot, start=start, end=extend_end, token_ids=ids)
            self._loaded[slot] = (rid, loaded)

    def _upload(
        self, *, slot: int, start: int, end: int, token_ids: Sequence[int]
    ) -> int:
        """Copy ``token_ids[start:end]`` into the slot's row; returns the row's loaded end."""
        end = min(end, len(token_ids), self.capacity)
        if end <= start:
            return start
        if isinstance(token_ids, array) and token_ids.typecode == "q":
            src = torch.frombuffer(
                token_ids,
                dtype=torch.int64,
                count=end - start,
                offset=start * token_ids.itemsize,
            )
        else:
            src = torch.tensor(token_ids[start:end], dtype=torch.int64)
        staging = torch.empty(
            end - start, dtype=torch.int32, pin_memory=self.history.is_cuda
        )
        staging.copy_(src)
        self.history[slot, start:end].copy_(staging, non_blocking=True)
        return end

    def warm_up(self) -> None:
        """Compile both kernels before serving; the one-row step only writes slot 0's history."""
        block = torch.zeros(
            (1, self.block_size), dtype=torch.int64, device=self.history.device
        )
        zeros = torch.zeros((1,), dtype=torch.int64, device=self.history.device)
        self.step(block=block, req_pool_indices=zeros, prefix_lens=zeros)

    def step(
        self,
        *,
        block: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> None:
        """Rewrite matched rows' ``block[:, 1:]`` in place, then record ``block`` in the history."""
        bs = block.shape[0]
        if bs == 0:
            return
        _match_kernel[(bs, _MATCH_PROGRAMS)](
            self.history,
            self.history.stride(0),
            self.capacity,
            req_pool_indices,
            prefix_lens,
            block,
            block.stride(0),
            self._best,
            MAX_MATCH_C=MAX_MATCH,
            POS_BITS_C=POS_BITS,
            CHUNK=_MATCH_CHUNK,
            NUM_PROGRAMS=_MATCH_PROGRAMS,
        )
        _merge_kernel[(bs,)](
            self.history,
            self.history.stride(0),
            self.capacity,
            req_pool_indices,
            prefix_lens,
            self._best,
            block,
            block.stride(0),
            self.hit_flags,
            self.min_match,
            BLOCK_SIZE=self.block_size,
            BLOCK_POW2=triton.next_power_of_2(self.block_size),
            POS_BITS_C=POS_BITS,
        )
