"""Prompt-lookup ("conversation copy") drafts for DFLASH.

A model-free proposer that reads only the request's own tokens (prompt plus
output so far): where the end of that history occurred earlier in it, the
tokens that followed replace the request's DFlash chain (the match rule is
documented in ``sglang.kernels.ops.speculative.prompt_lookup``). It reaches
text that the drafter's attention window no longer holds, such as file contents
or tool output quoted far back in a long conversation.

Outputs do not change: chains are replaced only in batches whose verify commits
the target's greedy argmax at every position (``verify_is_exact_for_any_draft``),
so the draft only decides how many tokens a step commits.
"""

from __future__ import annotations

import logging
from array import array
from typing import List, Optional, Sequence

import torch

from sglang.srt.utils.common import is_pin_memory_available

logger = logging.getLogger(__name__)

# Longest suffix compared. Longer matches tie at this length and then go to the
# most recent occurrence; it also bounds the per-position work of the search.
PROMPT_LOOKUP_MAX_MATCH = 32


def verify_is_exact_for_any_draft(sampling_info) -> bool:
    """Whether a DFLASH greedy verify of this batch commits the same tokens for
    any proposed chain.

    True when every row is greedy (top_k <= 1) and nothing is applied to the
    verify logits per step rather than per chain position: penalties
    (frequency / presence / repetition / min-new-tokens) and custom logit
    processors are evaluated once per step and broadcast over the whole chain,
    so their result depends on where step boundaries fall. Constant logit bias,
    grammar masks (built along the chain) and logprob requests (read at
    committed positions) are exact for any chain. Batches with sampled rows keep
    DFlash's chain, so their sampled verify (rejection sampling against the
    draft's own distribution, and its random draws) stays the existing one.
    """
    if sampling_info is None:
        return True
    if not sampling_info.is_all_greedy or sampling_info.has_custom_logit_processor:
        return False
    if getattr(sampling_info, "acc_linear_penalties", None) is not None:
        return False
    penalizer = getattr(sampling_info, "penalizer_orchestrator", None)
    return penalizer is None or not penalizer.is_required


class DFlashPromptLookup:
    """Per-request token history plus the propose step for DFLASH copy drafts.

    ``hist`` has the shape of ``req_to_token`` and is indexed the same way
    (``req_pool_idx``, position). Invariant before a decode step of a request
    with committed length L: ``hist[row, :L]`` holds its tokens at positions
    0 .. L-1 (position L is the bonus token, passed as the chain anchor).

    - Extend: the uncached part comes from ``batch.input_ids`` (already on the
      device); a cached prefix the row does not hold yet (radix / HiCache hits,
      a re-prefilled retracted request) is copied from the host request through
      pinned memory.
    - Decode: the select kernel appends the verify chain at [L, L + chain_len).
      The accepted part of it is exactly the committed tokens, and positions past
      the next step's L are rewritten before they are ever read, so no
      post-accept scatter is needed.
    All device work is on the current (forward) stream, so overlap scheduling
    keeps the order without extra synchronization.
    """

    def __init__(
        self,
        *,
        req_to_token: torch.Tensor,
        chain_len: int,
        min_match: int,
        vocab_size: int,
        draft_window: int = 0,
    ):
        self.device = req_to_token.device
        self.chain_len = int(chain_len)
        self.min_match = int(min_match)
        # How far back the drafter attends (0 = unbounded); see the select rule.
        self.draft_window = int(draft_window)
        self.max_match = max(PROMPT_LOOKUP_MAX_MATCH, self.min_match)
        self.vocab_size = int(vocab_size)
        num_rows, width = req_to_token.shape
        self.hist = torch.full(
            (num_rows, width), -1, dtype=torch.int32, device=self.device
        )
        # 1 once a row holds its request's prefix; the copy chain is never taken
        # from a row that is not valid.
        self.row_valid = torch.zeros(num_rows, dtype=torch.int32, device=self.device)
        # Host view of which request each row was last recorded for.
        self._row_owner: List[Optional[str]] = [None] * num_rows
        self._pin = is_pin_memory_available(self.device)
        self._partial: Optional[torch.Tensor] = None
        self._used: Optional[torch.Tensor] = None

    @property
    def nbytes(self) -> int:
        return self.hist.numel() * self.hist.element_size()

    # ------------------------------------------------------------------ extend
    def record_extend(
        self,
        *,
        reqs: Sequence,
        prefix_lens: Sequence[int],
        extend_lens: Sequence[int],
        input_ids: Optional[torch.Tensor],
    ) -> None:
        """Make ``hist[row, :prefix_len + extend_len]`` hold each request's tokens."""
        extend_total = int(sum(extend_lens))
        if input_ids is None or input_ids.numel() != extend_total:
            # Unknown layout: keep the requests on DFlash drafts.
            for req in reqs:
                self._invalidate(req.kv.req_pool_idx)
            return
        extend_ids = None
        offset = 0
        for req, prefix_len, extend_len in zip(reqs, prefix_lens, extend_lens):
            row = req.kv.req_pool_idx
            prefix_len, extend_len = int(prefix_len), int(extend_len)
            if row is None:
                offset += extend_len
                continue
            row = int(row)
            if self._row_owner[row] != req.rid:
                self._row_owner[row] = req.rid
                if not self._copy_prefix_from_host(row, req, prefix_len):
                    self._invalidate(row)
                    offset += extend_len
                    continue
                self.row_valid[row] = 1
            if extend_len > 0:
                if extend_ids is None:
                    extend_ids = self._sanitize(input_ids)
                self.hist[row, prefix_len : prefix_len + extend_len].copy_(
                    extend_ids[offset : offset + extend_len]
                )
            offset += extend_len

    def _copy_prefix_from_host(self, row: int, req, prefix_len: int) -> bool:
        if prefix_len <= 0:
            return True
        ids = req.full_untruncated_fill_ids
        if len(ids) < prefix_len:
            return False
        if isinstance(ids, array) and ids.typecode in ("q", "l") and ids.itemsize == 8:
            # One memcpy into (pinned) staging; the zero-copy view of the array
            # is dropped right away, so the array stays resizable.
            view = torch.frombuffer(ids, dtype=torch.int64, count=prefix_len)
            host = view.pin_memory() if self._pin else view.clone()
            del view
        else:
            host = torch.tensor(ids[:prefix_len], dtype=torch.int64)
            if self._pin:
                host = host.pin_memory()
        device_ids = host.to(self.device, non_blocking=self._pin)
        self.hist[row, :prefix_len].copy_(self._sanitize(device_ids))
        return True

    def _sanitize(self, ids: torch.Tensor) -> torch.Tensor:
        # Ids outside the vocabulary (e.g. multimodal pad values) are stored as -1:
        # they match nothing a real token matches and are never proposed.
        ids = ids.view(-1)
        valid = (ids >= 0) & (ids < self.vocab_size)
        return torch.where(valid, ids, torch.full_like(ids, -1)).to(torch.int32)

    def _invalidate(self, row) -> None:
        if row is None:
            return
        self._row_owner[int(row)] = None
        self.row_valid[int(row)] = 0

    # ------------------------------------------------------------------ decode
    def warmup(self) -> None:
        """Compile the kernels before serving rather than on the first request.
        Uses row 0, the pool's padding row, as scratch and resets it."""
        index = torch.zeros(1, dtype=torch.int64, device=self.device)
        lens = torch.ones(1, dtype=torch.int64, device=self.device)
        chain = torch.zeros((1, self.chain_len), dtype=torch.int64, device=self.device)
        for select in (True, False):
            self.propose(
                chain=chain, req_pool_indices=index, seq_lens=lens, select=select
            )
        self.hist[0].fill_(-1)

    def _ensure_buffers(self, bs: int) -> None:
        if self._used is not None and self._used.shape[0] >= bs:
            return
        from sglang.kernels.ops.speculative.prompt_lookup import (
            PROMPT_LOOKUP_NUM_SPLITS,
        )

        cap = max(bs, 2 * (0 if self._used is None else self._used.shape[0]))
        self._partial = torch.empty(
            (cap * PROMPT_LOOKUP_NUM_SPLITS,), dtype=torch.int64, device=self.device
        )
        self._used = torch.zeros((cap,), dtype=torch.int32, device=self.device)

    def propose(
        self,
        *,
        chain: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        select: bool,
    ) -> None:
        """Rewrite qualifying rows of ``chain[:, 1:]`` in place and append every
        row's final chain to its history.

        ``chain`` is the [bs, chain_len] int64 verify input with the bonus token
        in column 0; ``seq_lens`` the committed lengths (the bonus's position).
        ``select=False`` keeps DFlash's chain for every row (history only).
        """
        bs = chain.shape[0]
        if bs == 0:
            return
        from sglang.kernels.ops.speculative.prompt_lookup import (
            prompt_lookup_propose_triton,
        )

        self._ensure_buffers(bs)
        prompt_lookup_propose_triton(
            hist=self.hist,
            row_valid=self.row_valid,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            chain=chain,
            partial=self._partial,
            used=self._used[:bs],
            min_match=self.min_match,
            max_match=self.max_match,
            vocab_size=self.vocab_size,
            select=select,
            draft_window=self.draft_window,
        )
