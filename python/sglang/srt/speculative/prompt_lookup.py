"""Prompt lookup for chain drafts: a per-request saturating score picks the lookup chain or the
draft chain; the target verifies either (lossless). On device, overlap and CUDA graph safe.
"""

from __future__ import annotations

from array import array
from typing import List, Sequence

import numpy as np
import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    pick_prompt_lookup_num_splits,
    prompt_lookup_commit,
    prompt_lookup_propose,
    prompt_lookup_write_history,
)
from sglang.srt.utils.common import (
    flatten_arrays_to_pinned_cpu,
    is_pin_memory_available,
)

# 2-bit-counter-style hysteresis; 1, 2, 4 score within 0.5% of each other.
_POLICY_SCORE_LIMIT = 2


class PromptLookupProposer:
    def __init__(
        self,
        *,
        num_rows: int,
        max_context_len: int,
        req_generation: torch.Tensor,
        num_draft_tokens: int,
        min_match: int,
        max_match: int,
        num_sms: int,
        device: torch.device,
    ):
        self._device = device
        self._num_drafts = int(num_draft_tokens) - 1
        self._min_match = int(min_match)
        self._max_match = int(max_match)
        self._num_sms = max(int(num_sms), 1)
        self._pin_memory = is_pin_memory_available(device)
        # Host-side, bumped by ReqToTokenPool on every row allocation.
        self._req_generation = req_generation

        # [rows, max_context_len] int32: committed tokens of each request.
        self._history = torch.zeros(
            (num_rows, max_context_len), dtype=torch.int32, device=device
        )
        self._policy_scores = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        # Scratch the propose kernel expects at (-1, 0) and leaves that way.
        self._best_keys = torch.full((num_rows,), -1, dtype=torch.int64, device=device)
        self._arrivals = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        num_drafts = max(self._num_drafts, 1)
        self._proposals, self._draft_chains = torch.empty(
            (2, num_rows, num_drafts), dtype=torch.int64, device=device
        )
        self._lookup_states = torch.zeros((num_rows,), dtype=torch.int32, device=device)

        # Per row: generation whose prefill last wrote it, and how far.
        self._row_generation = np.full((num_rows,), -1, dtype=np.int64)
        self._row_written_len = np.zeros((num_rows,), dtype=np.int64)

    def reset(self) -> None:
        self._row_generation.fill(-1)
        self._row_written_len.fill(0)

    def write_prefill_history(
        self,
        *,
        req_pool_indices: Sequence[int],
        fill_ids: Sequence[array],
        prefix_lens: Sequence[int],
        extend_lens: Sequence[int],
    ) -> None:
        """Write tokens up to the new prefill end (a new generation's row from 0, else the tail)."""
        segments: List[List[int]] = [[], [], [], [], []]
        parts: List[array] = []
        src_offset = 0
        max_len = 0
        for row, ids, prefix_len, extend_len in zip(
            req_pool_indices, fill_ids, prefix_lens, extend_lens
        ):
            end = int(prefix_len) + int(extend_len)
            generation = int(self._req_generation[row])
            reset = generation != self._row_generation[row]
            if reset:
                self._row_generation[row] = generation
                start = 0
            else:
                start = min(int(self._row_written_len[row]), int(prefix_len))
            self._row_written_len[row] = end
            length = max(end - start, 0)
            if length == 0 and not reset:
                continue
            for column, value in enumerate((row, start, length, src_offset, reset)):
                segments[column].append(int(value))
            parts.append(ids[start:end])
            src_offset += length
            max_len = max(max_len, length)
        if not parts:
            return

        tokens = flatten_arrays_to_pinned_cpu(parts, self._pin_memory)
        segments_cpu = torch.tensor(
            segments, dtype=torch.int64, pin_memory=self._pin_memory
        )
        prompt_lookup_write_history(
            history=self._history,
            policy_scores=self._policy_scores,
            tokens=tokens.to(self._device, non_blocking=self._pin_memory),
            segments=segments_cpu.to(self._device, non_blocking=self._pin_memory),
            max_segment_len=max_len,
        )

    def propose(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Override ``draft_tokens[:, 1:]`` in place on rows picking the lookup chain."""
        bs = draft_tokens.shape[0]
        prompt_lookup_propose(
            history=self._history,
            policy_scores=self._policy_scores,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            draft_tokens=draft_tokens,
            best_keys=self._best_keys[:bs],
            arrivals=self._arrivals[:bs],
            proposals=self._proposals[:bs],
            draft_chains=self._draft_chains[:bs],
            lookup_states=self._lookup_states[:bs],
            num_splits=pick_prompt_lookup_num_splits(
                batch_size=bs, num_sms=self._num_sms
            ),
            min_match=self._min_match,
            max_match=self._max_match,
        )

    def commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        update_policy: bool,
    ) -> None:
        """Record a verify step; set ``update_policy`` exactly when ``propose`` ran."""
        bs = draft_tokens.shape[0]
        prompt_lookup_commit(
            history=self._history,
            policy_scores=self._policy_scores,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            draft_tokens=draft_tokens,
            out_tokens=out_tokens,
            commit_lens=commit_lens,
            proposals=self._proposals[:bs],
            draft_chains=self._draft_chains[:bs],
            lookup_states=self._lookup_states[:bs],
            score_limit=_POLICY_SCORE_LIMIT,
            update_policy=update_policy,
        )
