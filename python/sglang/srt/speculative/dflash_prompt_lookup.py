"""Prompt lookup for DFLASH: propose drafts copied from the request's own context.

Agentic and coding traffic often re-emits spans that already appear in the
conversation (file contents, identifiers, tool output). When the tokens ending
at the block anchor also occur earlier in the request, the tokens that followed
them there are a strong draft. The DFLASH verify step accepts any chain of
drafts, so for greedy batches the lookup only changes which tokens are
proposed, never which tokens are committed.
"""

import logging
from typing import List

import numpy as np
import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    MAX_POSITIONS,
    prompt_lookup_apply,
    prompt_lookup_search,
)
from sglang.srt.environ import envs
from sglang.srt.utils.common import is_pin_memory_available

logger = logging.getLogger(__name__)


# The history is allocated after KV sizing, so it has to stay small.
_MAX_HISTORY_BYTES = 1 << 30


class DFlashPromptLookup:
    """Keeps a GPU token history per ``req_pool_idx`` and swaps lookup drafts into
    the DFLASH block for rows with a long enough context match."""

    @staticmethod
    def fits(pool_size: int, width: int) -> bool:
        """Whether a ``[pool_size, width]`` history is small enough to keep, and
        its positions fit the search kernel's packed result."""
        if width >= MAX_POSITIONS or pool_size * width * 4 > _MAX_HISTORY_BYTES:
            logger.warning(
                "DFLASH prompt lookup off: history [%d, %d] is too large.",
                pool_size,
                width,
            )
            return False
        return True

    def __init__(self, *, pool_size: int, width: int, device: torch.device):
        self.max_match = envs.SGLANG_DFLASH_PROMPT_LOOKUP_MAX_MATCH.get()
        self.min_match = envs.SGLANG_DFLASH_PROMPT_LOOKUP_MIN_MATCH.get()
        self.min_match_agree = envs.SGLANG_DFLASH_PROMPT_LOOKUP_MIN_MATCH_AGREE.get()
        if not 1 <= self.max_match <= 255:
            raise ValueError(
                "SGLANG_DFLASH_PROMPT_LOOKUP_MAX_MATCH must be in [1, 255], "
                f"got {self.max_match}."
            )
        self.history = torch.zeros((pool_size, width), dtype=torch.int32, device=device)
        self.best = torch.zeros((pool_size,), dtype=torch.int32, device=device)
        self.device = device
        logger.info(
            "DFLASH prompt lookup on: history %s, max_match=%d, min_match=%d, "
            "min_match_agree=%d.",
            tuple(self.history.shape),
            self.max_match,
            self.min_match,
            self.min_match_agree,
        )

    def record_prefill(self, reqs: List, extend_ends: List[int]) -> None:
        """Copy each request's tokens ``[0, extend_end)`` into its history row.

        The whole prefix is written, not only the extended chunk, because a
        radix-cache hit skips the cached part of the prompt."""
        rows, lens, chunks = [], [], []
        width = self.history.shape[1]
        for req, end in zip(reqs, extend_ends):
            # Mixed extend batches can report one position past the fill ids.
            end = min(int(end), width, len(req.full_untruncated_fill_ids))
            row = req.kv.req_pool_idx
            if end <= 0 or row is None:
                continue
            rows.append(int(row))
            lens.append(end)
            chunks.append(np.asarray(req.full_untruncated_fill_ids[:end], dtype=np.int32))
        if not rows:
            return
        staged = torch.from_numpy(np.concatenate(chunks))
        pin = is_pin_memory_available(self.device)
        tokens = (staged.pin_memory() if pin else staged).to(
            self.device, non_blocking=pin
        )
        offset = 0
        for row, n in zip(rows, lens):
            self.history[row, :n].copy_(tokens[offset : offset + n])
            offset += n

    def propose(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        anchors: torch.Tensor,
        max_seq_len: int,
    ) -> None:
        """Launch the context search for the block anchored at ``seq_lens``.
        Must run before :meth:`apply` in the same step."""
        prompt_lookup_search(
            self.history,
            req_pool_indices,
            seq_lens,
            anchors,
            self.best,
            max_seq_len=max_seq_len,
            max_match=self.max_match,
        )

    def apply(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        enable: bool,
    ) -> None:
        """Swap lookup drafts into ``draft_tokens`` (``[bs, block]``, anchor
        first) when ``enable``, and record the block into the history. Runs on
        every decode step so the history stays complete."""
        prompt_lookup_apply(
            self.history,
            req_pool_indices,
            seq_lens,
            draft_tokens,
            self.best,
            min_match=self.min_match,
            min_match_agree=self.min_match_agree,
            enable=enable,
        )
