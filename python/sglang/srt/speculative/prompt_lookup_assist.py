"""Prompt-lookup assist for block drafters.

A block drafter proposes its drafts after the bonus token. When a request is
copying from its own context, the continuation of the earlier occurrence of
the current suffix with the longest matching context is often a better guess for the tail of the block. The
assist keeps each request's tokens on the device, looks that continuation up
without a host round trip, and splices it into the block for the match lengths
where it has been beating the drafter.

Verification is unchanged, so the output is still the target model's; only the
number of drafts that survive a verify step changes.
"""

from __future__ import annotations

from array import array
from typing import Optional

import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    MATCH_END_BITS,
    MAX_MATCH_LEN,
    MIN_MATCH_LEN,
    lookup_observe,
    lookup_splice,
)

NUM_BUCKETS = MAX_MATCH_LEN - MIN_MATCH_LEN + 1
# Arbitrary; drafter wins assumed per win cell before any evidence.
DRAFTER_PRIOR_WINS = 4
# Arbitrary; the win counts are halved this often to track the recent workload.
OBSERVES_PER_DECAY = 4096
# Arbitrary; a larger token history is not worth its memory and the assist stays off.
MAX_HISTORY_BYTES = 512 << 20
_MAX_EPOCH = (1 << 31) - 1


def history_fits(*, num_slots: int, max_len: int) -> bool:
    return (
        num_slots * max_len * 4 <= MAX_HISTORY_BYTES
        and max_len < (1 << MATCH_END_BITS) - 1
    )


class PromptLookupAssist:
    """Device-side token history and win statistics shared by a worker's requests."""

    def __init__(
        self, *, num_slots: int, max_len: int, num_drafts: int, device: torch.device
    ) -> None:
        # [num_slots, max_len] int32, indexed by req_pool_idx then token position.
        self._history = torch.zeros(
            (num_slots, max_len), dtype=torch.int32, device=device
        )
        # [NUM_BUCKETS * num_drafts, 2] int32 wins at a block's first disagreement:
        # lookup, drafter; one cell per (match length, draft position).
        self._wins = torch.zeros(
            (NUM_BUCKETS * num_drafts, 2), dtype=torch.int32, device=device
        )
        self._wins[:, 1] = DRAFTER_PRIOR_WINS
        self._num_drafts = num_drafts
        self._epoch = 0
        self._observe_ct = 0
        self._capacity = 0
        self._match_keys: Optional[torch.Tensor] = None
        self._cells: Optional[torch.Tensor] = None
        self._first_differs: Optional[torch.Tensor] = None
        self._lookup_at: Optional[torch.Tensor] = None
        self._draft_at: Optional[torch.Tensor] = None
        self._spliced_block_tokens: Optional[torch.Tensor] = None

    def _ensure_capacity(self, bs: int) -> None:
        if bs <= self._capacity:
            return
        device = self._history.device
        self._match_keys = torch.zeros(bs, dtype=torch.int64, device=device)
        self._cells = torch.zeros(bs, dtype=torch.int32, device=device)
        self._first_differs = torch.zeros(bs, dtype=torch.int32, device=device)
        self._lookup_at = torch.zeros(bs, dtype=torch.int64, device=device)
        self._draft_at = torch.zeros(bs, dtype=torch.int64, device=device)
        self._capacity = bs

    def warm_up(self) -> None:
        """Compile the kernels on a one-request block that matches nothing."""
        device = self._history.device
        block_tokens = torch.zeros(
            (1, self._num_drafts + 1), dtype=torch.int64, device=device
        )
        self.splice(
            slots=torch.zeros(1, dtype=torch.int64, device=device),
            prefix_lens=torch.zeros(1, dtype=torch.int64, device=device),
            drafts=block_tokens[:, 1:].clone(),
            block_tokens=block_tokens,
        )
        self.observe(
            num_correct_drafts=torch.zeros(1, dtype=torch.int32, device=device),
            bonus_tokens=torch.zeros(1, dtype=torch.int64, device=device),
        )

    def load_prompt(self, *, slot: int, token_ids: array) -> None:
        """Copy a request's prompt tokens into its history row."""
        num_tokens = min(len(token_ids), self._history.shape[1])
        if num_tokens == 0:
            return
        # Pinned and non-blocking: a pageable copy would wait for the prefill on this stream.
        pin = self._history.is_cuda
        tokens = torch.empty(num_tokens, dtype=torch.int32, pin_memory=pin)
        tokens.copy_(torch.frombuffer(token_ids, dtype=torch.int64, count=num_tokens))
        self._history[slot, :num_tokens].copy_(tokens, non_blocking=pin)

    def splice(
        self,
        *,
        slots: torch.Tensor,
        prefix_lens: torch.Tensor,
        drafts: torch.Tensor,
        block_tokens: torch.Tensor,
    ) -> None:
        """Fill ``block_tokens[:, 1:]`` from ``drafts`` with lookups spliced in.

        ``block_tokens[:, 0]`` already holds the bonus tokens.
        """
        bs = drafts.shape[0]
        self._ensure_capacity(bs)
        if self._epoch == _MAX_EPOCH:
            self._match_keys.zero_()
            self._epoch = 0
        self._epoch += 1
        lookup_splice(
            history=self._history,
            slots=slots,
            prefix_lens=prefix_lens,
            bonus_tokens=block_tokens[:, 0],
            drafts=drafts,
            match_keys=self._match_keys,
            wins=self._wins,
            block_tokens=block_tokens,
            cells_out=self._cells,
            first_differs_out=self._first_differs,
            lookup_at_out=self._lookup_at,
            draft_at_out=self._draft_at,
            epoch=self._epoch,
        )
        self._spliced_block_tokens = block_tokens

    def observe(
        self, *, num_correct_drafts: torch.Tensor, bonus_tokens: torch.Tensor
    ) -> None:
        """Score the last spliced block's first disagreement against the target."""
        block_tokens = self._spliced_block_tokens
        if block_tokens is None:
            return
        self._spliced_block_tokens = None
        lookup_observe(
            block_tokens=block_tokens,
            num_correct_drafts=num_correct_drafts,
            bonus_tokens=bonus_tokens,
            cells=self._cells,
            first_differs=self._first_differs,
            lookup_at=self._lookup_at,
            draft_at=self._draft_at,
            wins=self._wins,
        )
        self._observe_ct += 1
        if self._observe_ct % OBSERVES_PER_DECAY == 0:
            self._wins >>= 1
            self._wins[:, 1].clamp_(min=DRAFTER_PRIOR_WINS)

    def record(
        self,
        *,
        slots: torch.Tensor,
        prefix_lens: torch.Tensor,
        block_tokens: torch.Tensor,
    ) -> None:
        """Keep the history current for a block that was not spliced."""
        offsets = torch.arange(block_tokens.shape[1], device=block_tokens.device)
        positions = prefix_lens.to(torch.int64).unsqueeze(1) + offsets
        positions.clamp_(max=self._history.shape[1] - 1)
        self._history[slots.to(torch.int64).unsqueeze(1), positions] = block_tokens.to(
            torch.int32
        )
