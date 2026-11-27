# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Baseten
# This product includes software developed by Baseten.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Modified: request lifecycle adapted to DFlash; matcher and kernels rewritten.
"""Draft continuations from each request's committed token history.

The add/prepare/extend lifecycle follows basetenlabs/sa_spec (Apache-2.0).
"""

from contextlib import nullcontext
import logging
import sys
from typing import TYPE_CHECKING, ContextManager, Sequence

import msgspec
import numpy as np
import torch
from sglang.kernels.ops.speculative.lookup_match import (
    LOOKUP_WIDTHS,
    PREFIX_BLOCK,
    append_lookup,
    build_prompt_hashes,
    select_lookup,
)
from sglang.srt.utils import async_h2d, is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)
_disabled_reason: str | None = None
_warning_reasons: set[str] = set()


class LookupDraftFailure(RuntimeError):
    """Fatal lookup error that requires stopping all TP ranks."""


def warn_disabled(reason: str) -> None:
    if reason not in _warning_reasons:
        _warning_reasons.add(reason)
        logger.warning(
            "lookup draft disabled: %s", reason, exc_info=sys.exc_info()[0] is not None
        )


def note_skipped(reason: str) -> None:
    """Log a recoverable lookup skip once per reason."""
    if reason not in _warning_reasons:
        _warning_reasons.add(reason)
        logger.info("lookup draft skipped: %s", reason)


def initialize_lookup_pool(
    *, tp_size: int, supported: bool, width: int = LOOKUP_WIDTHS[0], **kwargs
) -> "LookupDraftPool | None":
    pool = None
    healthy = False
    try:
        if supported:
            pool = LookupDraftPool(tp_size=tp_size, **kwargs)
            pool.warmup(width=width)
            if pool.device.type == "cuda":
                torch.cuda.synchronize(pool.device)
            healthy = not pool.disabled
    except Exception:
        warn_disabled("startup warmup error")
    if tp_size > 1:
        try:
            import torch.distributed as dist
            from sglang.srt.distributed.startup_vote import uniform_adoption

            if not dist.is_initialized():
                raise RuntimeError("lookup startup vote missing TP process group")
            healthy = uniform_adoption(healthy)
        except Exception:
            warn_disabled("startup vote")
            healthy = False
    if not healthy:
        warn_disabled(
            "startup vote" if supported else "startup unsupported configuration"
        )
        if pool is not None:
            pool.disable("startup vote", startup=True)
        return None
    logger.info("lookup draft enabled: k=%d tp=%d", pool.k, tp_size)
    return pool


def lookup_supported(
    *, greedy: bool, has_grammar: bool, has_proposal_probs: bool, width: int
) -> bool:
    return (
        greedy and not has_grammar and not has_proposal_probs and width in LOOKUP_WIDTHS
    )


class LookupDraftState(msgspec.Struct):
    pool: "LookupDraftPool"
    slot: int
    req_index: int | None = None

    def release(self) -> None:
        if self.slot >= 0:
            self.pool.release(slot=self.slot)
            self.slot = -1


class LookupDraftPool:
    def __init__(
        self,
        *,
        capacity: int,
        max_tokens: int,
        k: int,
        device: str | torch.device,
        req_capacity: int | None = None,
        tp_size: int = 1,
    ) -> None:
        if not 4 <= k <= max_tokens:
            raise ValueError(
                "speculative-lookup-min-match must be 0 (off) or >=4 and <=context length"
            )
        self.tp_size = tp_size
        self.k = k
        self.device = torch.device(device)
        self.max_tokens = max_tokens
        self.tape = torch.zeros(
            (capacity, max_tokens), dtype=torch.int32, device=device
        )
        self.hashes = torch.zeros(
            (capacity, max_tokens), dtype=torch.int64, device=device
        )
        self.lengths = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.slot_map = (
            None
            if req_capacity is None
            else torch.full((req_capacity,), -1, dtype=torch.int32, device=device)
        )
        self.prefix = torch.empty(max_tokens, dtype=torch.int64, device=device)
        tiles = (max_tokens + PREFIX_BLOCK - 1) // PREFIX_BLOCK
        self.totals = torch.empty(tiles, dtype=torch.int64, device=device)
        self.carries = torch.empty(tiles + 1, dtype=torch.int64, device=device)
        self.free_slots = list(reversed(range(capacity)))
        self._active: dict[int, LookupDraftState] = {}
        self._owners: dict[int, LookupDraftState] = {}
        self.disabled = _disabled_reason is not None
        self._allocation_stream = (
            torch.cuda.current_stream(device) if self.device.type == "cuda" else None
        )
        self._stream = None

    def _stream_context(self) -> ContextManager:
        return (
            torch.cuda.stream(self._stream)
            if self._stream is not None
            else nullcontext()
        )

    def disable(self, reason: str = "hook error", *, startup: bool = False) -> None:
        global _disabled_reason
        if self.tp_size > 1 and not startup:
            warn_disabled(reason)
            raise LookupDraftFailure(f"lookup draft rank-local failure: {reason}")
        warn_disabled(reason)
        if self.disabled:
            return
        self.disabled = True
        if _disabled_reason is None:
            _disabled_reason = reason
        try:
            with self._stream_context():
                self.tape.zero_()
                self.hashes.zero_()
                self.lengths.zero_()
                if self.slot_map is not None:
                    self.slot_map.fill_(-1)
        except Exception:
            warn_disabled("clear error")
            if self.tp_size > 1:
                raise LookupDraftFailure("lookup draft rank-local failure: clear error")
        for state in self._active.values():
            state.slot = -1
        self._active.clear()
        self._owners.clear()
        self.free_slots = list(reversed(range(self.tape.shape[0])))

    def _bind_stream(self) -> bool:
        if self.disabled:
            return False
        if _disabled_reason is not None:
            self.disable(_disabled_reason)
            return False
        if self.device.type == "cuda":
            current = torch.cuda.current_stream(self.device)
            if self._stream is None:
                current.wait_stream(self._allocation_stream)
                self._stream = current
            elif current != self._stream:
                self.disable("stream changed")
                return False
        return True

    def _to_device(
        self, values: Sequence[int] | np.ndarray, *, dtype: torch.dtype
    ) -> torch.Tensor:
        if self.device.type != "cuda":
            return torch.tensor(values, dtype=dtype, device=self.device)
        if not isinstance(values, np.ndarray):
            return async_h2d(values, dtype=dtype, device=self.device)
        # torch.tensor cannot pin NumPy inputs.
        host = torch.empty(
            values.shape, dtype=dtype, pin_memory=is_pin_memory_available(self.device)
        )
        host.copy_(torch.from_numpy(np.ascontiguousarray(values)))
        return host.to(self.device, non_blocking=True)

    def start(
        self, *, tokens: Sequence[int], req_index: int | None = None
    ) -> LookupDraftState | None:
        if not self._bind_stream():
            return None
        if self.slot_map is not None:
            if req_index is None or not 0 <= req_index < self.slot_map.numel():
                raise ValueError("lookup request index outside request pool")
            self._retire_index(req_index)
        if not self.free_slots:
            note_skipped("slot capacity")
            return None
        if len(tokens) >= self.max_tokens:
            note_skipped("prompt capacity")
            return None
        values = np.asarray(tokens)
        if values.size and (values.min() < -(1 << 31) or values.max() >= 1 << 31):
            note_skipped("token range")
            return None
        ids = self._to_device(values, dtype=torch.int32)
        slot = self.free_slots[-1]
        self.tape[slot, : len(tokens)].copy_(ids)
        build_prompt_hashes(
            self.tape,
            self.hashes,
            self.prefix,
            self.totals,
            self.carries,
            n=len(tokens),
            slot=slot,
            k=self.k,
        )
        self.lengths[slot].fill_(len(tokens))
        if self.slot_map is not None:
            self.slot_map[req_index].fill_(slot)
        state = LookupDraftState(pool=self, slot=slot, req_index=req_index)
        self.free_slots.pop()
        self._active[slot] = state
        if req_index is not None:
            self._owners[req_index] = state
        return state

    def release(self, *, slot: int) -> None:
        state = self._active.pop(slot, None)
        if state is None:
            return
        try:
            # Clear on the lookup stream to order retirement with slot reuse.
            with self._stream_context():
                self.tape[slot].zero_()
                self.hashes[slot].zero_()
                self.lengths[slot].zero_()
                if (
                    self.slot_map is not None
                    and self._owners.get(state.req_index) is state
                ):
                    self.slot_map[state.req_index].fill_(-1)
                    del self._owners[state.req_index]
            state.slot = -1
            self.free_slots.append(slot)
        except Exception:
            state.slot = -1
            self.disable("release error")

    def _retire_index(self, req_index: int) -> None:
        previous = self._owners.get(req_index)
        if previous is not None:
            previous.release()
        if self.slot_map is not None:
            with self._stream_context():
                self.slot_map[req_index].fill_(-1)

    def slots(
        self, *, reqs: Sequence["Req"], req_indices: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        if not self._bind_stream():
            return None
        if self.slot_map is not None:
            for req in reqs:
                index = req.kv.req_pool_idx
                state = req.lookup_draft_state
                owner = self._owners.get(index)
                if owner is not None and (
                    owner is not state
                    or owner.pool is not self
                    or self._active.get(owner.slot) is not owner
                ):
                    self._retire_index(index)
            return req_indices
        return self._to_device(
            [
                state.slot
                if state is not None
                and state.pool is self
                and self._active.get(state.slot) is state
                else -1
                for state in (req.lookup_draft_state for req in reqs)
            ],
            dtype=torch.int32,
        )

    def select(self, *, slots: torch.Tensor | None, drafts: torch.Tensor) -> bool:
        if not self._bind_stream() or slots is None:
            return False
        select_lookup(
            self.tape,
            self.hashes,
            self.lengths,
            slots,
            drafts,
            k=self.k,
            slot_map=self.slot_map,
        )
        return True

    def append(
        self, *, slots: torch.Tensor | None, tokens: torch.Tensor, counts: torch.Tensor
    ) -> None:
        try:
            if self._bind_stream() and slots is not None:
                append_lookup(
                    self.tape,
                    self.hashes,
                    self.lengths,
                    slots,
                    tokens,
                    counts,
                    k=self.k,
                    slot_map=self.slot_map,
                )
        except LookupDraftFailure:
            raise
        except Exception:
            self.disable("append error")

    def prefill(
        self,
        *,
        reqs: Sequence["Req"],
        prefill_lens: Sequence[int],
        bonus_tokens: torch.Tensor,
        supported: bool,
        req_indices: torch.Tensor | None = None,
    ) -> None:
        try:
            if not self._bind_stream():
                return
            for req, num_prefill in zip(reqs, prefill_lens):
                # A reused KV row may still map to the previous owner's lookup slot.
                if self.slot_map is not None:
                    self._retire_index(req.kv.req_pool_idx)
                if req.lookup_draft_state is not None:
                    req.lookup_draft_state.release()
                    req.lookup_draft_state = None
                # Only the final prefill chunk produces a committed bonus token.
                if (
                    supported
                    and req.input_embeds is None
                    and req.multimodal_inputs is None
                    and num_prefill == len(req.full_untruncated_fill_ids)
                ):
                    req.lookup_draft_state = self.start(
                        tokens=req.full_untruncated_fill_ids,
                        req_index=req.kv.req_pool_idx
                        if self.slot_map is not None
                        else None,
                    )
                else:
                    note_skipped("unsupported prefill")
            self.append(
                slots=self.slots(reqs=reqs, req_indices=req_indices),
                tokens=bonus_tokens.view(-1, 1),
                counts=torch.ones(len(reqs), dtype=torch.int32, device=self.device),
            )
        except LookupDraftFailure:
            raise
        except Exception:
            self.disable("prefill error")

    def warmup_decode_width(self, width: int) -> None:
        """Compile lookup kernels for this decode width."""
        if self.disabled:
            return
        slots = torch.full((1,), -1, dtype=torch.int64, device=self.device)
        tokens = torch.zeros((1, width), dtype=torch.int64, device=self.device)
        counts = torch.zeros(1, dtype=torch.int32, device=self.device)
        select_lookup(
            self.tape,
            self.hashes,
            self.lengths,
            slots,
            tokens,
            k=self.k,
            slot_map=self.slot_map,
        )
        for append_width in (1, width):
            append_lookup(
                self.tape,
                self.hashes,
                self.lengths,
                slots,
                tokens[:, :append_width],
                counts,
                k=self.k,
                slot_map=self.slot_map,
            )

    def warmup(self, *, width: int = LOOKUP_WIDTHS[0]) -> None:
        if self.disabled:
            return
        self.warmup_decode_width(width)
        build_prompt_hashes(
            self.tape,
            self.hashes,
            self.prefix,
            self.totals,
            self.carries,
            n=0,
            slot=0,
            k=self.k,
        )
