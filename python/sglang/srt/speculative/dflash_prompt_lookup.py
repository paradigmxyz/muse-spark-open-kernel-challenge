"""Prompt-lookup drafts for DFLASH: copy the continuation of an earlier n-gram.

DFlash drafts a block from the target's hidden states and its own attention
window. When the target is reproducing text from its context -- code it read
earlier, a tool output it quotes -- the continuation is already in the request:
find the most recent earlier occurrence of the tokens that end at the anchor
(the longest of 16, 8 or 4 tokens that matches) and propose what followed it.

Each request keeps its token history on the GPU (prompt at prefill, committed
tokens after every verify), indexed by the request's req_to_token slot, so the
lookup runs on the device between drafting and verification without a host
round trip. A request takes the continuation of a long match outright, and of a
shorter one only when its first token agrees with DFlash's first draft token;
otherwise DFlash's block is verified as before. Verification is unchanged, so
under greedy decoding the output is the same either way; only how many drafted
tokens get accepted can change.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.utils import async_h2d

# Matched context lengths, longest preferred: on SWE-agent trajectories the
# latest 16-, else 8-, else 4-token match proposed all 7 tokens right for 40% of
# assistant tokens (29% with 4-token matches alone). A 16-token match held at 45%
# of assistant tokens with the next token right 95% of the time, so it replaces
# DFlash's block outright; 8- and 4-token matches (next token right 81% and 71%)
# do only where DFlash drafted the same next token.
LONG_MATCH, MID_MATCH, SHORT_MATCH = 16, 8, 4
SEARCH_BLOCK = 2048  # history positions compared per step of the backward scan
SEARCH_WINDOW = 16 * SEARCH_BLOCK  # how far back the scan looks


def prompt_lookup_enabled() -> bool:
    return os.environ.get("SGLANG_DFLASH_PROMPT_LOOKUP", "1") != "0"


def _require_agreement() -> bool:
    # "always" (testing): take every lookup match, even against DFlash's first token.
    return os.environ.get("SGLANG_DFLASH_PROMPT_LOOKUP", "1") != "always"


@triton.jit
def _record_commit_kernel(
    hist_ptr,
    hist_stride,
    rows_ptr,
    prefix_ptr,
    tokens_ptr,
    tokens_stride,
    lens_ptr,
    max_len,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    row = tl.load(rows_ptr + i).to(tl.int64)
    # Committed tokens follow the verify anchor, which sits at position prefix.
    start = tl.load(prefix_ptr + i).to(tl.int64) + 1
    n = tl.load(lens_ptr + i)
    offs = tl.arange(0, BLOCK)
    pos = start + offs
    mask = (offs < n) & (pos < max_len)
    tok = tl.load(tokens_ptr + i * tokens_stride + offs, mask=mask, other=0)
    tl.store(hist_ptr + row * hist_stride + pos, tok.to(tl.int32), mask=mask)


@triton.jit
def _propose_kernel(
    hist_ptr,
    hist_stride,
    rows_ptr,
    prefix_ptr,
    draft_ptr,
    draft_stride,
    LONG: tl.constexpr,
    MID: tl.constexpr,
    SHORT: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW_BLOCKS: tl.constexpr,
    REQUIRE_AGREEMENT: tl.constexpr,
):
    i = tl.program_id(0)
    row_base = hist_ptr + tl.load(rows_ptr + i).to(tl.int64) * hist_stride
    # History holds positions [0, hist_len); the last one is the verify anchor.
    anchor = tl.load(prefix_ptr + i).to(tl.int64)
    # A candidate e is an earlier position holding the anchor token, with the
    # tokens before it matching those before the anchor; it must leave K known
    # tokens after it to propose.
    hi = anchor - K
    if hi >= SHORT - 1:
        lane = tl.arange(0, BLOCK)
        best_long = tl.full((), -1, tl.int64)
        best_mid = tl.full((), -1, tl.int64)
        best_short = tl.full((), -1, tl.int64)
        b = tl.full((), 0, tl.int64)
        # Scan back block by block; the latest LONG-token match ends the scan,
        # otherwise the latest MID- (else SHORT-) token match in the window wins.
        while (best_long < 0) & (b < WINDOW_BLOCKS):
            e = hi - b * BLOCK - lane
            run = e >= 0
            for d in tl.static_range(SHORT):
                key = tl.load(row_base + anchor - d, mask=anchor - d >= 0, other=-2)
                run &= tl.load(row_base + e - d, mask=e - d >= 0, other=-1) == key
            block_short = tl.max(tl.where(run, e, -1), axis=0)
            best_short = tl.maximum(best_short, block_short)
            # Longer runs only where a SHORT match exists: most blocks have none.
            if block_short >= 0:
                for d in tl.static_range(SHORT, LONG):
                    key = tl.load(row_base + anchor - d, mask=anchor - d >= 0, other=-2)
                    run &= tl.load(row_base + e - d, mask=e - d >= 0, other=-1) == key
                    if d == MID - 1:
                        best_mid = tl.maximum(best_mid, tl.max(tl.where(run, e, -1), axis=0))
                best_long = tl.max(tl.where(run, e, -1), axis=0)
            b += 1
        best = tl.where(best_long >= 0, best_long, tl.where(best_mid >= 0, best_mid, best_short))
        if best >= 0:
            koffs = tl.arange(0, K_PAD)
            kmask = koffs < K
            cont = tl.load(row_base + best + 1 + koffs, mask=kmask, other=0)
            row_draft = draft_ptr + i * draft_stride
            first_draft = tl.load(row_draft)
            first_cont = tl.sum(tl.where(koffs == 0, cont, 0), axis=0)
            # A LONG match is trusted on its own; a shorter one only when DFlash
            # drafted the same next token.
            if (best_long >= 0) | (first_cont == first_draft) | (not REQUIRE_AGREEMENT):
                tl.store(row_draft + koffs, cont.to(first_draft.dtype), mask=kmask)


class DFlashPromptLookup:
    """Per-request token history on the device and the lookup over it."""

    def __init__(self, num_slots: int, max_len: int, device: torch.device):
        self.max_len = int(max_len)
        self.history = torch.zeros((int(num_slots), self.max_len), dtype=torch.int32, device=device)

    def record_prefill(
        self,
        rows: Sequence[int],
        prompts: Sequence[Optional[Sequence[int]]],
        outputs: Sequence[Sequence[int]],
        lengths: Sequence[int],
        next_token_ids: torch.Tensor,
    ) -> None:
        """Prefilled requests: their tokens so far, then the token prefill produced.

        ``prompts[i]`` is None when row ``rows[i]`` already holds the request's
        tokens (a later chunk of the same prefill). The produced token goes to
        position ``lengths[i]``; for a chunk that does not end the prompt it lands
        past the prompt and is overwritten once the request starts decoding.
        """
        for row, prompt, output in zip(rows, prompts, outputs):
            if prompt is None:
                continue
            tokens = np.asarray(prompt, dtype=np.int64)
            if len(output):
                tokens = np.concatenate([tokens, np.asarray(output, dtype=np.int64)])
            n = min(len(tokens), self.max_len - 1)
            if n:
                # Staged in pinned memory, so the copy is enqueued on the stream
                # instead of synchronizing it like a pageable copy would.
                staged = torch.empty((n,), dtype=torch.int32, pin_memory=True)
                staged.copy_(torch.from_numpy(tokens[:n].astype(np.int32)))
                self.history[row, :n].copy_(staged, non_blocking=True)
        if rows:
            device = self.history.device
            row_t = async_h2d(list(rows), dtype=torch.int64, device=device)
            col_t = async_h2d(
                [min(n, self.max_len - 1) for n in lengths], dtype=torch.int64, device=device
            )
            self.history[row_t, col_t] = next_token_ids[: len(rows)].to(torch.int32)

    def record_commit(
        self,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Append each request's committed verify tokens after its anchor."""
        bs = out_tokens.shape[0]
        if bs == 0:
            return
        _record_commit_kernel[(bs,)](
            self.history,
            self.history.stride(0),
            req_pool_indices,
            prefix_lens,
            out_tokens,
            out_tokens.stride(0),
            commit_lens,
            self.max_len,
            BLOCK=triton.next_power_of_2(out_tokens.shape[1]),
        )

    def propose(
        self,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_next: torch.Tensor,
    ) -> None:
        """Replace a request's drafts with the lookup continuation where it applies.

        ``draft_next`` is ``[bs, K]``, the tokens drafted after each anchor.
        """
        bs, k = draft_next.shape
        if bs == 0:
            return
        _propose_kernel[(bs,)](
            self.history,
            self.history.stride(0),
            req_pool_indices,
            prefix_lens,
            draft_next,
            draft_next.stride(0),
            LONG=LONG_MATCH,
            MID=MID_MATCH,
            SHORT=SHORT_MATCH,
            K=k,
            K_PAD=triton.next_power_of_2(k),
            BLOCK=SEARCH_BLOCK,
            WINDOW_BLOCKS=SEARCH_WINDOW // SEARCH_BLOCK,
            REQUIRE_AGREEMENT=_require_agreement(),
            num_warps=8,
        )
