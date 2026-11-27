# SPDX-License-Identifier: Apache-2.0
# 2026 Tyler Corbett
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Per-request prompt-lookup (n-gram) drafting for a linear verify block.

Each request keeps a ring of its own committed token ids (prompt plus outputs),
indexed by its ``req_to_token`` row. Before the target verify, one program per
request looks for the most recent earlier occurrence of the tokens that end at
the bonus token and, on a long enough match, writes the tokens that followed it
straight into the draft slots of the verify block. Verify decides what commits,
so a wrong continuation costs a step, never a token (greedy accept).

Nothing is shared across requests and nothing is read from the host: both
kernels take GPU tensors the DFlash step already holds, run eagerly between the
draft and verify graph replays, and never sync.
"""

from typing import Sequence

import torch
import triton
import triton.language as tl

# Longest match the lookup measures and the first comparisons every block pays
# for before the rest run only on blocks with a 3-gram hit.
MAX_MATCH = 32
PREFILTER = 3


@triton.jit
def _ngram_lookup_kernel(
    hist_ptr,  # int32 [rows, window]
    req_pool_indices_ptr,  # [bs]
    prefix_lens_ptr,  # [bs], committed length L; the bonus sits at position L
    draft_tokens_ptr,  # int64 [bs, block_size]; col 0 = bonus, cols 1.. rewritten on a hit
    match_len_out_ptr,  # int32 [bs], 0 when the slots were left alone
    draft_row_stride,
    window,  # power of two
    block_size,
    min_match,
    MAX_MATCH: tl.constexpr,
    PREFILTER: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_SIZE_P2: tl.constexpr,
):
    row = tl.program_id(0)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    seq_len = tl.load(prefix_lens_ptr + row).to(tl.int64)
    wmask = (window - 1).to(tl.int64)
    hist_row = hist_ptr + req_idx * window
    bonus = tl.load(draft_tokens_ptr + row * draft_row_stride).to(tl.int32)
    # Oldest position still in the ring. The slot of position L itself may hold
    # the token L - window tokens back, so stop one short of it.
    lo = tl.maximum(seq_len - window + 1, 0)

    # key[i] is the token at position L - i; i = 0 is the bonus (not in the ring yet).
    ki = tl.arange(0, MAX_MATCH)
    kpos = seq_len - ki
    key = tl.load(hist_row + (kpos & wmask), mask=(ki > 0) & (kpos >= lo), other=-1)
    key = tl.where(ki == 0, bonus, key)

    best_m = tl.full((), 0, tl.int32)
    best_j = tl.full((), -1, tl.int64)
    offs = tl.arange(0, BLOCK)
    # Candidate end positions j in [lo, L - 1], most recent block first, so a
    # strictly-greater update breaks ties toward recency.
    num_blocks = (seq_len - lo + BLOCK - 1) // BLOCK
    for b in range(num_blocks):
        if best_m < MAX_MATCH:
            j = seq_len - 1 - b * BLOCK - offs
            alive = j >= lo
            m = tl.zeros((BLOCK,), dtype=tl.int32)
            # Loads are masked on the ring bound only, so they do not wait on
            # each other's comparison.
            for i in tl.static_range(PREFILTER):
                p = j - i
                tok = tl.load(hist_row + (p & wmask), mask=p >= lo, other=-1)
                k_i = tl.sum(tl.where(ki == i, key, 0), 0)
                alive = alive & (p >= lo) & (tok == k_i)
                m += alive.to(tl.int32)
            if tl.max(m, 0) >= PREFILTER:
                for i in tl.static_range(PREFILTER, MAX_MATCH):
                    p = j - i
                    tok = tl.load(hist_row + (p & wmask), mask=p >= lo, other=-1)
                    k_i = tl.sum(tl.where(ki == i, key, 0), 0)
                    alive = alive & (p >= lo) & (tok == k_i)
                    m += alive.to(tl.int32)
            bm = tl.max(m, 0)
            if bm > best_m:
                best_m = bm
                best_j = tl.max(tl.where(m == bm, j, -1), 0)

    # Continuation: the tokens after j, as many as exist below L (a splice keeps
    # the drafter's tokens in the slots past the end of the history).
    n_avail = tl.minimum(seq_len - 1 - best_j, (block_size - 1).to(tl.int64))
    use = (best_m >= min_match) & (best_j >= 0) & (n_avail > 0)
    cols = tl.arange(0, BLOCK_SIZE_P2)
    pos = best_j + 1 + cols
    col_mask = use & (cols < n_avail) & (cols < block_size - 1)
    toks = tl.load(hist_row + (pos & wmask), mask=col_mask, other=0)
    tl.store(
        draft_tokens_ptr + row * draft_row_stride + 1 + cols,
        toks.to(tl.int64),
        mask=col_mask,
    )
    tl.store(match_len_out_ptr + row, tl.where(use, best_m, 0))


@triton.jit
def _ngram_append_kernel(
    hist_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    candidates_ptr,  # [bs, block_size]; col 0 is the bonus that just committed
    out_tokens_ptr,  # [bs, block_size]; the committed block, bonus' at commit_len - 1
    commit_lens_ptr,  # [bs]
    cand_row_stride,
    out_row_stride,
    window,
    block_size,
    BLOCK_SIZE_P2: tl.constexpr,
):
    row = tl.program_id(0)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    seq_len = tl.load(prefix_lens_ptr + row).to(tl.int64)
    wmask = (window - 1).to(tl.int64)
    hist_row = hist_ptr + req_idx * window
    bonus = tl.load(candidates_ptr + row * cand_row_stride)
    tl.store(hist_row + (seq_len & wmask), bonus.to(tl.int32))
    commit = tl.load(commit_lens_ptr + row)
    cols = tl.arange(0, BLOCK_SIZE_P2)
    mask = (cols < commit) & (cols < block_size)
    toks = tl.load(out_tokens_ptr + row * out_row_stride + cols, mask=mask, other=0)
    tl.store(hist_row + ((seq_len + 1 + cols) & wmask), toks.to(tl.int32), mask=mask)


def _pow2_at_most(n: int) -> int:
    p = 1
    while p * 2 <= n:
        p *= 2
    return p


class NgramDrafter:
    """History rings plus the two launches. One instance per worker."""

    def __init__(
        self,
        *,
        num_rows: int,
        context_len: int,
        block_size: int,
        device: torch.device,
        min_match: int = 8,
        history_budget_bytes: int = 64 << 20,
        pin_memory: bool = True,
    ):
        window = 1
        while window < context_len:
            window *= 2
        # Shrink the ring, not the KV pool, when the request pool is large.
        budget_window = _pow2_at_most(max(history_budget_bytes // max(num_rows * 4, 1), 1))
        self.window = max(min(window, budget_window), 1024)
        self.block_size = int(block_size)
        self.min_match = int(min_match)
        self.device = device
        self.pin_memory = bool(pin_memory)
        self.hist = torch.zeros((num_rows, self.window), dtype=torch.int32, device=device)
        self.match_len = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        self.steps = 0
        self._block_p2 = triton.next_power_of_2(self.block_size)

    def write_prompt(self, req_pool_index: int, token_ids: Sequence[int]) -> None:
        """Copy the last ``window`` tokens of a request's prompt-so-far into its ring."""
        end = len(token_ids)
        start = max(0, end - self.window)
        n = end - start
        if n <= 0:
            return
        seg = token_ids[start:end]
        try:
            # array('q') from Req.get_fill_ids(): a zero-copy view.
            src = torch.frombuffer(seg, dtype=torch.int64)
        except (TypeError, ValueError, AttributeError):
            src = torch.tensor(seg, dtype=torch.int64)
        # Stage in pinned memory so the copy is enqueued on the stream instead
        # of syncing it (a pageable copy would wait for the prefill in flight).
        cpu = torch.empty((n,), dtype=torch.int32, pin_memory=self.pin_memory)
        cpu.copy_(src)
        row = self.hist[req_pool_index]
        s0 = start & (self.window - 1)
        first = min(n, self.window - s0)
        row[s0 : s0 + first].copy_(cpu[:first], non_blocking=self.pin_memory)
        if first < n:
            row[: n - first].copy_(cpu[first:], non_blocking=self.pin_memory)

    def propose(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Rewrite the draft slots of matched rows in place; returns match lengths."""
        bs = int(draft_tokens.shape[0])
        match_len = self.match_len[:bs]
        if bs == 0:
            return match_len
        _ngram_lookup_kernel[(bs,)](
            self.hist,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            match_len,
            draft_tokens.stride(0),
            self.window,
            self.block_size,
            self.min_match,
            MAX_MATCH=MAX_MATCH,
            PREFILTER=PREFILTER,
            BLOCK=1024,
            BLOCK_SIZE_P2=self._block_p2,
            num_warps=4,
        )
        self.steps += 1
        return match_len

    def append(
        self,
        *,
        candidates: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> None:
        """Record the step's committed block: the old bonus at L, then out_tokens."""
        bs = int(candidates.shape[0])
        if bs == 0:
            return
        _ngram_append_kernel[(bs,)](
            self.hist,
            req_pool_indices,
            prefix_lens,
            candidates,
            out_tokens,
            commit_lens,
            candidates.stride(0),
            out_tokens.stride(0),
            self.window,
            self.block_size,
            BLOCK_SIZE_P2=self._block_p2,
            num_warps=1,
        )
