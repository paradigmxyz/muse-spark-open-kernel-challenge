"""Prompt-lookup drafts for DFLASH: copy a continuation from the request's own context.

Agentic and coding turns re-emit code and tool output that already sit in the
context. When the tail of a sequence recurs earlier in it, the tokens that
followed the earlier occurrence replace the DFlash block for that request.
Target verify still decides every committed token, so a wrong lookup costs
acceptance, never output.

Tokens live in a per-``req_to_token``-row ring on the device: prompts are
written once at prefill from the host copy, and every verify block is written
with device ops, so lookup adds no host sync to the overlap schedule.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np
import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

# Ring length per req_to_token row; power of two. 2^17 int32 = 512 KiB per row.
HISTORY_WINDOW = 1 << 17
# Tail length that must recur before a continuation is considered.
_NGRAM = 4
# Arbitrary; matches at least this long override DFlash even when they disagree
# on the first draft. Shorter matches override only when they agree.
_STRONG_MATCH = 16
_MAX_MATCH = 64
_SCAN_BLOCK = 1024


@triton.jit
def _prompt_lookup_kernel(
    history_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    draft_tokens_ptr,
    WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_P2: tl.constexpr,
    NGRAM: tl.constexpr,
    STRONG_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
):
    # history: [rows, WINDOW] int32 ring, token at position p lives at p & (WINDOW - 1).
    # draft_tokens: [bs, BLOCK_SIZE] int64; column 0 is the bonus token at prefix_len.
    pid = tl.program_id(0)
    row = tl.load(req_pool_indices_ptr + pid).to(tl.int64)
    seq_len = tl.load(prefix_lens_ptr + pid).to(tl.int64)
    hist = history_ptr + row * WINDOW
    drafts = draft_tokens_ptr + pid * BLOCK_SIZE
    bonus = tl.load(drafts).to(tl.int32)
    ring = WINDOW - 1

    # A match ends at j: tokens (j - NGRAM, j] equal the tail ending at the bonus,
    # and the continuation (j, j + BLOCK_SIZE) is committed, i.e. below seq_len.
    # Block writes run BLOCK_SIZE past seq_len, so keep 2 * BLOCK_SIZE of slack.
    lo = tl.maximum(seq_len - (WINDOW - 2 * BLOCK_SIZE), 0) + (NGRAM - 1)
    hi = seq_len - BLOCK_SIZE
    best = tl.full((), -1, tl.int64)
    if hi >= lo:
        offs = tl.arange(0, SCAN_BLOCK).to(tl.int64)
        num_iters = (hi - lo + SCAN_BLOCK) // SCAN_BLOCK
        for it in range(num_iters):
            j = lo + it * SCAN_BLOCK + offs
            valid = j <= hi
            match = valid & (tl.load(hist + (j & ring), mask=valid, other=-1) == bonus)
            for i in tl.static_range(1, NGRAM):
                tail_tok = tl.load(hist + ((seq_len - i) & ring))
                prev = tl.load(hist + ((j - i) & ring), mask=valid, other=-1)
                match = match & (prev == tail_tok)
            best = tl.maximum(best, tl.max(tl.where(match, j, -1), axis=0))

    if best >= 0:
        # Match length counted back from the bonus; offset 0 is the bonus itself.
        moffs = tl.arange(0, MAX_MATCH).to(tl.int64)
        src = best - moffs
        in_window = (moffs > 0) & (src >= lo - (NGRAM - 1))
        src_tok = tl.load(hist + (src & ring), mask=in_window, other=0)
        dst_tok = tl.load(hist + ((seq_len - moffs) & ring), mask=in_window, other=1)
        same = (src_tok == dst_tok) | (moffs == 0)
        match_len = tl.min(tl.where(same, MAX_MATCH, moffs), axis=0)

        lookup_first = tl.load(hist + ((best + 1) & ring)).to(tl.int64)
        dflash_first = tl.load(drafts + 1)
        if (match_len >= STRONG_MATCH) | (lookup_first == dflash_first):
            cols = tl.arange(0, BLOCK_SIZE_P2).to(tl.int64)
            cont_mask = (cols >= 1) & (cols < BLOCK_SIZE)
            cont = tl.load(hist + ((best + cols) & ring), mask=cont_mask, other=0)
            tl.store(drafts + cols, cont.to(tl.int64), mask=cont_mask)


class DFlashPromptLookup:
    """Per-row token ring plus the lookup that may overwrite DFlash draft blocks."""

    def __init__(self, *, block_size: int, device: torch.device):
        if block_size < 2 or 2 * block_size + _NGRAM >= HISTORY_WINDOW:
            raise ValueError(f"Unsupported DFLASH block size {block_size}")
        self._block_size = block_size
        self._device = device
        self._block_offsets = torch.arange(block_size, dtype=torch.int64, device=device)
        # Allocated on first use, after the KV pools have taken their share.
        self._history: torch.Tensor | None = None

    def _ensure_history(self, num_rows: int) -> torch.Tensor:
        if self._history is None or self._history.shape[0] < num_rows:
            self._history = torch.full(
                (num_rows, HISTORY_WINDOW), -1, dtype=torch.int32, device=self._device
            )
        return self._history

    def record_prompts(self, *, reqs: List[Req], num_rows: int) -> None:
        """Write the committed tokens [0, extend_end) of each extended request."""
        history = self._ensure_history(num_rows)
        flat_indices, flat_tokens = [], []
        for req in reqs:
            row = req.kv.req_pool_idx
            if row is None:
                continue
            fill_ids = np.frombuffer(req.full_untruncated_fill_ids, dtype=np.int64)
            end = (
                len(fill_ids)
                if req.extend_end is None
                else min(req.extend_end, len(fill_ids))
            )
            start = max(0, end - HISTORY_WINDOW)
            positions = np.arange(start, end, dtype=np.int64) & (HISTORY_WINDOW - 1)
            flat_indices.append(positions + row * HISTORY_WINDOW)
            flat_tokens.append(fill_ids[start:end].astype(np.int32))
        if not flat_indices:
            return
        indices = torch.from_numpy(np.concatenate(flat_indices)).to(self._device)
        tokens = torch.from_numpy(np.concatenate(flat_tokens)).to(self._device)
        history.view(-1).index_copy_(0, indices, tokens)

    def propose(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Overwrite draft_tokens[:, 1:] in place where the context predicts the block."""
        if self._history is None:
            return
        bs = draft_tokens.shape[0]
        if bs == 0:
            return
        _prompt_lookup_kernel[(bs,)](
            self._history,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            WINDOW=HISTORY_WINDOW,
            BLOCK_SIZE=self._block_size,
            BLOCK_SIZE_P2=triton.next_power_of_2(self._block_size),
            NGRAM=_NGRAM,
            STRONG_MATCH=_STRONG_MATCH,
            MAX_MATCH=_MAX_MATCH,
            SCAN_BLOCK=_SCAN_BLOCK,
        )

    def record_block(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        block_tokens: torch.Tensor,
    ) -> None:
        """Write a verify block at [prefix_len, prefix_len + block_size).

        Only the first commit_len tokens are committed; the rest are rewritten by
        the next block before any lookup reads them, since reads stay below seq_len.
        """
        if self._history is None:
            return
        positions = (prefix_lens.to(torch.int64)[:, None] + self._block_offsets) & (
            HISTORY_WINDOW - 1
        )
        rows = req_pool_indices.to(torch.int64)[:, None].expand_as(positions)
        self._history.index_put_((rows, positions), block_tokens.to(torch.int32))
