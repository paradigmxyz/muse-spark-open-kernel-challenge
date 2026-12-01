# Changes: new file (2026-11-13), host side of the DFLASH prompt-lookup drafts.
"""Prompt-lookup drafts alongside DFlash (--speculative-dflash-prompt-lookup-min-match).

Per request and step, the drafter's block is replaced by a continuation copied
from the request's own earlier tokens (prompt plus committed output) when the
context's suffix recurs there. The verify shape (one linear chain of
``block_size`` tokens) is unchanged, so CUDA graphs and accept logic are
untouched; verification keeps outputs identical to the target's own decoding.

Token ids live on the GPU, one row per ``req_pool_idx``. Prefill copies the
request's new token ids into its row (once per row for the cached prefix);
decode records each verify chain in-kernel, so steady state needs no host work.
"""

import logging
from array import array
from typing import Optional

import numpy as np
import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    MAX_MATCH_CAP,
    prompt_lookup_draft,
)
from sglang.srt.utils import is_pin_memory_available

logger = logging.getLogger(__name__)

# Longest suffix the lookup measures; longer matches tie and the latest wins.
_MAX_MATCH = 32


def check_prompt_lookup_min_match(min_match) -> None:
    """Fail at startup, not on the first prefill (the lookup is built lazily)."""
    if min_match and not 1 <= int(min_match) <= _MAX_MATCH:
        raise ValueError(
            f"--speculative-dflash-prompt-lookup-min-match must be in [1, {_MAX_MATCH}] "
            f"(or 0 to disable), got {min_match}."
        )


def _as_int64_numpy(ids) -> np.ndarray:
    if isinstance(ids, array) and ids.typecode == "q":
        return np.frombuffer(ids, dtype=np.int64)
    return np.asarray(ids, dtype=np.int64)


class DFlashPromptLookup:
    def __init__(
        self,
        *,
        req_to_token_pool,
        max_bs: int,
        min_match: int,
        device: torch.device,
    ):
        check_prompt_lookup_min_match(min_match)
        self.min_match = int(min_match)
        # Without agreement on the drafter's first token, require twice the match.
        self.override_match = min(2 * self.min_match, MAX_MATCH_CAP)
        self.max_match = max(_MAX_MATCH, self.override_match)
        self.pool = req_to_token_pool
        rows, width = req_to_token_pool.req_to_token.shape
        self.width = int(width)
        self.device = device
        self.tokens = torch.zeros((rows, width), dtype=torch.int32, device=device)
        self.keys = torch.zeros((max(int(max_bs), 1),), dtype=torch.int32, device=device)
        self._pin = is_pin_memory_available(device)
        # row -> ((rid, row generation), tokens recorded from the host so far)
        self._row_state = {}

    def _ensure_keys(self, bs: int) -> None:
        if self.keys.numel() < bs:
            self.keys = torch.zeros((bs,), dtype=torch.int32, device=self.device)

    def record_extend(self, batch) -> None:
        """Copy each request's newly prefilled token ids into its row. The
        cached prefix is copied the first time a request is seen on a row."""
        for i, req in enumerate(batch.reqs):
            row = req.kv.req_pool_idx
            if row is None:
                continue
            end = min(int(batch.prefix_lens[i]) + int(batch.extend_lens[i]), self.width)
            # A row is reallocated with a new generation: rewrite from 0 then.
            gen = getattr(self.pool, "req_generation", None)
            owner = (req.rid, int(gen[row]) if gen is not None else 0)
            state = self._row_state.get(row)
            start = state[1] if state is not None and state[0] == owner else 0
            start = min(start, int(batch.prefix_lens[i]))
            self._row_state[row] = (owner, end)
            if end <= start:
                continue
            ids = _as_int64_numpy(req.full_untruncated_fill_ids)[start:end]
            host = torch.from_numpy(ids.astype(np.int32))
            if self._pin:
                host = host.pin_memory()
            self.tokens[row, start : start + host.numel()].copy_(
                host, non_blocking=self._pin
            )

    def apply(
        self,
        *,
        draft_tokens: torch.Tensor,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> None:
        """In place on ``draft_tokens`` ([bs, block], column 0 the bonus)."""
        bs = draft_tokens.shape[0]
        self._ensure_keys(bs)
        prompt_lookup_draft(
            tokens=self.tokens,
            keys=self.keys,
            draft_tokens=draft_tokens,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            min_match=self.min_match,
            override_match=self.override_match,
            max_match=self.max_match,
        )


def maybe_create_prompt_lookup(
    *,
    min_match: Optional[int],
    req_to_token_pool,
    max_bs: int,
    unsupported_reason: Optional[str],
    device,
    log: bool,
) -> Optional[DFlashPromptLookup]:
    if not min_match:
        return None
    if unsupported_reason is not None:
        if log:
            logger.warning(
                "DFLASH prompt lookup disabled: %s.", unsupported_reason
            )
        return None
    pl = DFlashPromptLookup(
        req_to_token_pool=req_to_token_pool,
        max_bs=max_bs,
        min_match=int(min_match),
        device=device,
    )
    if log:
        logger.info(
            "DFLASH prompt lookup enabled: min_match=%d, override_match=%d, %.1f MiB of token ids.",
            pl.min_match,
            pl.override_match,
            pl.tokens.numel() * 4 / 2**20,
        )
    return pl
