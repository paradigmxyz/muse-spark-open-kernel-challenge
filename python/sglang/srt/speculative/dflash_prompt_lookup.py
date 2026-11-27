"""Conversation-local prompt-lookup drafts for DFLASH."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    propose_prompt_lookup_drafts,
    record_tokens,
)
from sglang.srt.utils.common import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

_MIN_MATCH = 8
_MAX_MATCH = 16
MAX_HISTORY_BYTES = 256 << 20


class DFlashPromptLookup:
    def __init__(
        self,
        *,
        req_generation: torch.Tensor,
        width: int,
        vocab_size: int,
        device: torch.device,
    ):
        num_rows = int(req_generation.shape[0])
        self._history = torch.zeros((num_rows, width), dtype=torch.int32, device=device)
        self._best_keys = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
        self._pool_generation = req_generation
        self._row_generation = [-1] * num_rows
        self._vocab_size = vocab_size
        self._pin_memory = is_pin_memory_available(device)

    def record_extend(
        self,
        *,
        reqs: List[Req],
        prefix_lens: List[int],
        req_pool_indices: torch.Tensor,
        extend_lens: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> None:
        for req, prefix_len in zip(reqs, prefix_lens):
            row = req.kv.req_pool_idx
            generation = int(self._pool_generation[row])
            if self._row_generation[row] == generation:
                continue
            self._row_generation[row] = generation
            self._history[row].zero_()
            if prefix_len > 0:
                self._copy_host_tokens(
                    row=row, tokens=req.full_untruncated_fill_ids[:prefix_len]
                )

        num_tokens = int(input_ids.shape[0])
        token_rows = torch.repeat_interleave(
            req_pool_indices.to(torch.int64), extend_lens, output_size=num_tokens
        )
        self._history.index_put_((token_rows, positions), input_ids.to(torch.int32))
        record_tokens(
            history=self._history,
            rows=req_pool_indices,
            starts=seq_lens,
            tokens=next_token_ids.view(-1, 1),
        )

    def record_commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        record_tokens(
            history=self._history,
            rows=req_pool_indices,
            starts=prefix_lens,
            tokens=out_tokens,
            lens=commit_lens,
            start_offset=1,
        )

    def propose(
        self,
        *,
        reqs: List[Req],
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        max_prefix_len: Optional[int],
    ) -> None:
        if len(reqs) != draft_tokens.shape[0]:
            return
        for req in reqs:
            row = req.kv.req_pool_idx
            if self._row_generation[row] != int(self._pool_generation[row]):
                return
        propose_prompt_lookup_drafts(
            history=self._history,
            rows=req_pool_indices,
            tails=prefix_lens,
            best_keys=self._best_keys,
            draft_tokens=draft_tokens,
            max_tail=(
                max_prefix_len
                if max_prefix_len is not None
                else self._history.shape[1] - 1
            ),
            vocab_size=self._vocab_size,
            min_match=_MIN_MATCH,
            max_match=_MAX_MATCH,
        )

    def _copy_host_tokens(self, *, row: int, tokens: array) -> None:
        staged = torch.empty(
            len(tokens), dtype=torch.int32, pin_memory=self._pin_memory
        )
        staged.copy_(torch.frombuffer(tokens, dtype=torch.int64))
        self._history[row, : len(tokens)].copy_(staged, non_blocking=self._pin_memory)
