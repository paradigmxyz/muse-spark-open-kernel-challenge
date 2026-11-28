"""DFLASH prompt lookup from the request's own conversation; DFlash itself sees
only its last 2,048 tokens. Verification is unchanged."""

from __future__ import annotations

from array import array
from typing import Dict, Optional, Sequence

import torch

from sglang.kernels.ops.speculative.dflash_prompt_lookup import dflash_prompt_lookup

def _as_device_ids(ids, device) -> torch.Tensor:
    if isinstance(ids, array) and ids.itemsize in (4, 8):
        host = torch.frombuffer(ids, dtype=torch.int32 if ids.itemsize == 4 else torch.int64)
        host = host.to(torch.int32)
    else:
        host = torch.tensor(ids, dtype=torch.int32)
    if torch.device(device).type != "cuda":
        return host.to(device)
    # A pageable copy would synchronize the forward stream right after the draft replay.
    return host.pin_memory().to(device=device, non_blocking=True)


class DFlashPromptLookup:
    """Per-slot token history and lookup state, indexed by req_to_token row."""

    def __init__(
        self,
        *,
        num_slots: int,
        capacity: int,
        block_size: int,
        min_match: int,
        device: torch.device,
    ) -> None:
        self.block_size = block_size
        self.min_match = min_match
        # [slots, capacity + block] int32: prompt, committed tokens, last block.
        self.history = torch.zeros(
            (num_slots, capacity + block_size), dtype=torch.int32, device=device
        )
        self._slot_owner: Dict[int, str] = {}

    def _admit(self, reqs: Sequence) -> None:
        for req in reqs:
            # The host's slot id: reading req_pool_indices would synchronise.
            slot = req.kv.req_pool_idx
            if self._slot_owner.get(slot) == req.rid:
                continue
            self._slot_owner[slot] = req.rid
            # output_ids lags the device under overlap; a gap only costs matches.
            for start, ids in (
                (0, req.origin_input_ids),
                (len(req.origin_input_ids), req.output_ids),
            ):
                n = min(len(ids), self.history.shape[1] - start)
                if n > 0:
                    self.history[slot, start : start + n] = _as_device_ids(
                        ids[:n], self.history.device
                    )
            # Clear the slot's previous request: lookups read only this request's tokens.
            end = len(req.origin_input_ids) + len(req.output_ids)
            self.history[slot, min(end, self.history.shape[1]) :].zero_()

    def propose(
        self,
        *,
        reqs: Sequence,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        candidate_ids: Optional[torch.Tensor],
        q_rows: Optional[torch.Tensor],
    ) -> None:
        # draft_tokens [bs, block], anchor at prefix_lens; candidate_ids / q_rows
        self._admit(reqs)
        dflash_prompt_lookup(
            history=self.history,
            slots=req_pool_indices,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            min_match=self.min_match,
            enable=True,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
        )
