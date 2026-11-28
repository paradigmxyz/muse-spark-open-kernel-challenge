"""Prompt-lookup drafts for DFLASH: copy the continuation of a match in the request's own tokens.

Only draft tokens change; greedy verification keeps the output the target's greedy continuation.
"""

import logging
import time
from array import array
from typing import List, Optional, Sequence

import numpy as np
import torch
import triton

from sglang.kernels.ops.attention.muse_spark_attn_x1 import TREE_CHAIN
from sglang.kernels.ops.speculative.prompt_lookup import (
    prompt_lookup_commit_kernel,
    prompt_lookup_scan_kernel,
    prompt_lookup_select_kernel,
)

logger = logging.getLogger(__name__)

SCAN_SPLITS = 64
SCAN_BLOCK = 1024
MAX_HISTORY_MB = 256


def history_bytes(num_rows: int, max_context_len: int) -> int:
    return num_rows * max_context_len * 4


def _row(req) -> Optional[int]:
    return req.kv.req_pool_idx


def _as_int64(ids) -> np.ndarray:
    if isinstance(ids, array) and ids.typecode == "q":
        return np.frombuffer(ids, dtype=np.int64)
    return np.asarray(ids, dtype=np.int64)


class DFlashPromptLookup:
    """Per-request token history on the GPU and the per-step draft hooks."""

    def __init__(
        self, *, num_rows: int, max_context_len: int, block_size: int, drafter_window: Optional[int], device, log_stats: bool
    ):
        self.device = device
        self.width = int(max_context_len)
        self.block_size = int(block_size)
        self.min_match, self.far_min_match, self.max_match = self.block_size, 2 * self.block_size, 4 * self.block_size
        self.far_distance = int(drafter_window or 0)
        self.hist = torch.zeros((num_rows, self.width), dtype=torch.int32, device=device)
        self.best = torch.full((num_rows, 2), -1, dtype=torch.int64, device=device)
        self.proposal_counts = torch.zeros(5, dtype=torch.int64, device=device)
        # The rid each row holds; a row is scanned only for its owner.
        self._row_owner: List[Optional[str]] = [None] * num_rows
        self._log_init = log_stats
        if log_stats:
            logger.info(
                "DFLASH prompt lookup: enabled, %.1f MiB history, min match %d, drafter window %d",
                self.hist.nbytes / 2**20, self.min_match, self.far_distance,
            )

    def warmup(self) -> None:
        """Compile the kernels at init."""
        t0 = time.monotonic()
        dev = self.device
        zeros = torch.zeros((1,), dtype=torch.int64, device=dev)
        draft = torch.zeros((1, self.block_size), dtype=torch.int64, device=dev)
        self.propose(draft, zeros, zeros, zeros)
        self.propose(draft, zeros, zeros, zeros, tree_words=zeros)
        self.proposal_counts.zero_()
        prefix = torch.full((1,), self.width, dtype=torch.int64, device=dev)
        commit = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.commit(draft, draft, commit, prefix, zeros)
        if self._log_init:
            logger.info("DFLASH prompt lookup: kernels compiled at init in %.2f s", time.monotonic() - t0)

    def reset(self) -> None:
        self._row_owner = [None] * len(self._row_owner)

    def load_prompts(self, reqs: Sequence) -> None:
        """Write each newly placed request's known tokens into its row."""
        todo = [r for r in reqs if _row(r) is not None and self._row_owner[_row(r)] != r.rid]
        if not todo:
            return
        lens = []
        for r in todo:
            n_in, n_out = len(r.origin_input_ids), len(r.output_ids)
            lens.append((min(n_in, self.width), min(n_out, max(0, self.width - n_in))))
        host = torch.empty((sum(a + b for a, b in lens),), dtype=torch.int64, pin_memory=True)
        buf = host.numpy()
        off = 0
        for r, (a, b) in zip(todo, lens):
            buf[off : off + a] = _as_int64(r.origin_input_ids)[:a]
            buf[off + a : off + a + b] = _as_int64(r.output_ids)[:b]
            off += a + b
        dev = host.to(self.device, non_blocking=True)
        off = 0
        for r, (a, b) in zip(todo, lens):
            self.hist[_row(r), : a + b].copy_(dev[off : off + a + b])
            off += a + b
            self._row_owner[_row(r)] = r.rid

    def rows_ready(self, reqs: Sequence) -> bool:
        return all(_row(r) is not None and self._row_owner[_row(r)] == r.rid for r in reqs)

    def propose(self, draft_tokens, anchor, seq_lens, rows, tree_words=None) -> None:
        """Rank suffix matches; keep a two-token corroborated alternative."""
        bs, block_size = draft_tokens.shape
        if bs == 0 or block_size < 2:
            return
        hist = self.hist
        assert hist.stride(1) == 1 and draft_tokens.stride(1) == 1
        head = (hist, hist.stride(0), rows, seq_lens, anchor, self.best)
        prompt_lookup_scan_kernel[(bs, SCAN_SPLITS)](
            *head, draft_tokens, draft_tokens.stride(0),
            NUM_DRAFT=block_size - 1, MAX_MATCH=self.max_match, BLOCK=SCAN_BLOCK, num_warps=4,
        )
        prompt_lookup_select_kernel[(bs,)](
            *head, self.proposal_counts, tree_words, draft_tokens, draft_tokens.stride(0),
            self.min_match, self.far_min_match, self.far_distance,
            NUM_DRAFT=block_size - 1, BLOCK_D=triton.next_power_of_2(block_size), CHAIN_WORD=TREE_CHAIN, num_warps=1,
        )

    def commit(self, candidates, out_tokens, commit_lens, prefix_lens, rows) -> None:
        """Write the anchor at hist[row, prefix] and the committed tokens after it."""
        bs, block_size = candidates.shape
        if bs == 0:
            return
        hist = self.hist
        assert hist.stride(1) == 1 and candidates.stride(1) == 1 and out_tokens.stride(1) == 1
        prompt_lookup_commit_kernel[(bs,)](
            hist, hist.stride(0), hist.shape[1], rows, prefix_lens,
            candidates, candidates.stride(0), out_tokens, out_tokens.stride(0), commit_lens,
            BLOCK_N=triton.next_power_of_2(block_size), num_warps=1,
        )
