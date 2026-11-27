"""Prompt-lookup drafts for DFLASH, taken only from each request's own tokens.

A GPU history row per req_to_token row holds the request's prompt and committed
tokens. Each greedy verify step matches the row's suffix (ending at the anchor)
against the rest of the row and, when the match is long enough, verifies its
continuation instead of the DFlash drafts. Greedy verify keeps outputs unchanged.
Ids >= vocab_size in the history (multimodal pad values) are never proposed. The
history is int32 [req_to_token rows, row width + block_size + 1], allocated with
the KV pools.
"""

from typing import List, Optional

import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    prompt_lookup_commit_,
    prompt_lookup_num_chunks,
    prompt_lookup_propose_,
)
from sglang.srt.utils.common import is_pin_memory_available


class DFlashPromptLookup:
    def __init__(
        self,
        *,
        num_rows: int,
        row_width: int,
        block_size: int,
        min_match: int,
        vocab_size: int,
        device: torch.device,
    ):
        # +block_size+1: commits write up to block_size tokens past the last slot.
        self._history = torch.zeros(
            (num_rows, row_width + block_size + 1), dtype=torch.int32, device=device
        )
        self._keys = torch.empty(
            (num_rows, prompt_lookup_num_chunks(self._history.shape[1])),
            dtype=torch.int64,
            device=device,
        )
        self._min_match = int(min_match)
        self._vocab_size = int(vocab_size)
        self._pin = is_pin_memory_available(device)
        # Host-side record of which request last filled a row and how far.
        self._row_owner: List[Optional[str]] = [None] * num_rows
        self._row_written: List[int] = [0] * num_rows

    def write_prompts(self, reqs) -> None:
        """Copy each extended request's not-yet-written tokens into its row."""
        for req in reqs:
            row = req.kv.req_pool_idx
            fill_ids = req.get_fill_ids()
            end = len(fill_ids)
            new_owner = self._row_owner[row] != req.rid
            start = 0 if new_owner else self._row_written[row]
            if end > start:
                staged = torch.empty(end - start, dtype=torch.int32, pin_memory=self._pin)
                staged.copy_(torch.frombuffer(fill_ids, dtype=torch.int64)[start:end])
                self._history[row, start:end].copy_(staged, non_blocking=True)
            if new_owner:
                # Drafts come only from this request: drop what an earlier occupant left.
                self._history[row, end:].zero_()
            self._row_owner[row] = req.rid
            self._row_written[row] = end

    def write_extend(
        self,
        *,
        req_pool_indices: torch.Tensor,
        extend_lens: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> None:
        """history[row, position] = id for every token the target just extended. This
        covers the plain-decode tails of mixed steps, whose host ids lag under overlap."""
        n = positions.numel()
        rows = torch.repeat_interleave(
            req_pool_indices.long(), extend_lens.long(), output_size=n
        )
        self._history[rows, positions.long()] = input_ids[:n].to(torch.int32)

    def propose_(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> None:
        prompt_lookup_propose_(
            history=self._history,
            keys=self._keys,
            rows=req_pool_indices,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            min_match=self._min_match,
            vocab_size=self._vocab_size,
        )

    def commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        anchors: torch.Tensor,
        accept_tokens: torch.Tensor,
        num_accept_tokens: torch.Tensor,
    ) -> None:
        prompt_lookup_commit_(
            history=self._history,
            rows=req_pool_indices,
            prefix_lens=prefix_lens,
            anchors=anchors,
            accept_tokens=accept_tokens,
            num_accept_tokens=num_accept_tokens,
        )
