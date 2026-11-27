"""DFLASH prompt-lookup drafts from each request's own token history.

Greedy target verification is unchanged. Prompts use pinned H2D; verified commits use the
forward stream. Longest earlier suffix wins, latest on ties, with MIN_MATCH required.
The continuation replaces a draft block or becomes a verified tree branch."""

from __future__ import annotations

import weakref
from typing import Optional, Sequence

import numpy as np
import torch
import triton
import triton.language as tl

MIN_SEED = 2
# Longest suffix compared; longer matches tie and fall back to recency.
MAX_MATCH = 32
MIN_MATCH = 5
_CHUNK = 2048
_BLOCK = 1024


@triton.jit(do_not_specialize_on_alignment=["req_pool_indices_ptr", "out_ptr"])
def _ngram_propose_kernel(
    hist_ptr,
    hist_stride,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    draft_ptr,
    draft_stride,
    out_ptr,
    out_stride,
    best_ptr,
    done_ptr,
    match_lens_ptr,
    num_splits,
    min_match,
    gamma,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    GAMMA: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    hist = hist_ptr + tl.load(req_pool_indices_ptr + row).to(tl.int64) * hist_stride
    last = tl.load(prefix_lens_ptr + row).to(tl.int64)
    anchor = tl.load(draft_ptr + row * draft_stride)
    if split == 0:
        tl.store(hist + last, anchor.to(tl.int32))
    prev = tl.load(hist + last - 1, mask=last >= 1, other=-1)

    best = tl.full((), -1, tl.int64)
    lo = split.to(tl.int64) * CHUNK
    hi = tl.minimum(lo + CHUNK, last)  # occurrences end strictly before the anchor
    for start in range(lo, hi, BLOCK):
        end = start + tl.arange(0, BLOCK).to(tl.int64)
        ok = (end < hi) & (end >= 1)
        seed = ok & (tl.load(hist + end, mask=ok, other=-1) == anchor.to(tl.int32))
        seed &= tl.load(hist + end - 1, mask=seed, other=-1) == prev
        length = tl.where(seed, 2, 0)
        live = seed
        k = 2
        while (k < MAX_MATCH) & (tl.max(live.to(tl.int32), axis=0) > 0):
            want = tl.load(hist + last - k, mask=last >= k, other=-1)
            got = tl.load(hist + end - k, mask=live & (end >= k), other=-2)
            live &= got == want
            length = tl.where(live, k + 1, length)
            k += 1
        key = tl.where(seed, (length.to(tl.int64) << 32) | end, -1)
        best = tl.maximum(best, tl.max(key, axis=0))

    tl.atomic_max(best_ptr + row, best)
    if tl.atomic_add(done_ptr + row, 1) == num_splits - 1:
        key = tl.atomic_xchg(best_ptr + row, -1)
        tl.store(done_ptr + row, 0)
        length = tl.where(key >= 0, key >> 32, 0)
        end = key & 0xFFFFFFFF
        cols = tl.arange(0, GAMMA)
        pos = end + 1 + cols % tl.maximum(last - end, 1)
        override = (key >= 0) & (length >= min_match)
        mask = cols < tl.where(override, gamma, 0)
        tokens = tl.load(hist + pos, mask=mask & (pos < last), other=0).to(tl.int64)
        tokens = tl.where(pos == last, anchor, tokens)
        tl.store(out_ptr + row * out_stride + cols, tokens, mask=mask)
        tl.store(match_lens_ptr + row, length.to(tl.int32))


@triton.jit(do_not_specialize_on_alignment=["req_pool_indices_ptr"])
def _ngram_commit_kernel(
    hist_ptr,
    hist_stride,
    hist_len,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    block_ptr,
    block_stride,
    out_tokens_ptr,
    out_tokens_stride,
    commit_lens_ptr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    hist = hist_ptr + tl.load(req_pool_indices_ptr + row).to(tl.int64) * hist_stride
    base = tl.load(prefix_lens_ptr + row).to(tl.int64)
    commit_len = tl.load(commit_lens_ptr + row)
    anchor = tl.load(block_ptr + row * block_stride)
    tl.store(hist + base, anchor.to(tl.int32), mask=base < hist_len)
    cols = tl.arange(0, BLOCK)
    tokens = tl.load(
        out_tokens_ptr + row * out_tokens_stride + cols, mask=cols < commit_len, other=0
    )
    pos = base + 1 + cols
    tl.store(
        hist + pos, tokens.to(tl.int32), mask=(cols < commit_len) & (pos < hist_len)
    )


class DFlashNgramDrafter:

    def __init__(self, *, num_slots: int, max_len: int, block_size: int, device):
        # Zeros, not empty: every id the propose kernel can read is a valid token.
        self.history = torch.zeros(
            (num_slots, max_len), dtype=torch.int32, device=device
        )
        self.block_size = int(block_size)
        self.num_splits = triton.cdiv(max_len, _CHUNK)
        # Per-row match slots; the kernel leaves them reset (-1 / 0) after each call.
        self._best = torch.empty((0,), dtype=torch.int64, device=device)
        self._done = torch.empty((0,), dtype=torch.int32, device=device)
        self._match_lens = torch.empty((0,), dtype=torch.int32, device=device)
        # Pool slot -> the request whose prompt the slot holds (prompts are copied once).
        self._slot_req = {}

    def write_prompts(self, reqs: Sequence) -> None:
        for req in reqs:
            slot = int(req.kv.req_pool_idx)
            holder = self._slot_req.get(slot)
            if holder is not None and holder() is req:
                continue
            self._slot_req[slot] = weakref.ref(req)
            # origin_input_ids / output_ids are array('q'): numpy reads the buffer.
            ids = np.concatenate(
                [np.asarray(req.origin_input_ids), np.asarray(req.output_ids)]
            )[: self.history.shape[1]].astype(np.int32)
            host = torch.from_numpy(ids)
            if self.history.is_cuda:
                host = host.pin_memory()
            self.history[slot, : len(ids)].copy_(host, non_blocking=True)

    def propose(
        self,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        continuation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs = draft_tokens.shape[0]
        if bs == 0:
            return self._match_lens[:0]
        if self._best.shape[0] < bs:
            cap = max(bs, 2 * self._best.shape[0])
            self._best = self._best.new_full((cap,), -1)
            self._done = self._done.new_zeros((cap,))
            self._match_lens = self._match_lens.new_zeros((cap,))
        out = draft_tokens[:, 1:] if continuation is None else continuation
        _ngram_propose_kernel[(bs, self.num_splits)](
            self.history,
            self.history.stride(0),
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            draft_tokens.stride(0),
            out,
            out.stride(0),
            self._best,
            self._done,
            self._match_lens[:bs],
            self.num_splits,
            MIN_MATCH if continuation is None else MIN_SEED,
            self.block_size - 1,
            CHUNK=_CHUNK,
            BLOCK=_BLOCK,
            MAX_MATCH=MAX_MATCH,
            GAMMA=triton.next_power_of_2(self.block_size),
            num_warps=4,
        )
        return self._match_lens[:bs]

    def commit(
        self,
        draft_tokens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> None:
        bs = draft_tokens.shape[0]
        if bs == 0:
            return
        _ngram_commit_kernel[(bs,)](
            self.history,
            self.history.stride(0),
            self.history.shape[1],
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            draft_tokens.stride(0),
            out_tokens,
            out_tokens.stride(0),
            commit_lens,
            BLOCK=triton.next_power_of_2(self.block_size),
            num_warps=1,
        )
