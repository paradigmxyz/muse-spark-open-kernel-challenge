"""Aux hidden states captured for Eagle3/DFlash draft models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, Optional, Union

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Two representations coexist: models migrated to AuxHiddenStatePacker pass one
# packed [tokens, K * hidden] tensor, the rest still pass a list of K tensors.
AuxHiddenStates = Union[torch.Tensor, List[torch.Tensor]]


class AuxHiddenStateList(list):
    """Retain aux snapshots independently of storage reused by later layers."""

    def capture(self, hidden: torch.Tensor, *, owned: bool = False) -> None:
        """Copy borrowed storage, or adopt a value whose ownership is transferred.

        Views and reusable communication buffers are borrowed even when they
        are different tensor objects from the source.
        """
        self.append(hidden if owned else hidden.clone())


class AuxHiddenStatePacker:
    """Drop-in for the ``[]`` a model collects Eagle3/DFlash captures into.

    Each ``.append()`` writes into one preallocated ``[tokens, K * hidden]``
    buffer, avoiding the list path's transient ~2x HBM at ``torch.cat``.
    Assumes all captures share leading shape and feature size.

    ``for_batch`` writes into a decode graph runner's buffer when the batch
    carries one, so every graph size aliases it instead of pinning its own.
    """

    def __init__(self, num_captures: int, out: Optional[torch.Tensor] = None) -> None:
        self._num_captures = int(num_captures)
        self._buffer = out
        self._feature_size: Optional[int] = None
        self._idx = 0

    @classmethod
    def for_batch(
        cls, forward_batch: ForwardBatch, num_captures: int
    ) -> AuxHiddenStatePacker:
        return cls(num_captures, out=forward_batch.aux_hidden_states_buffer)

    def slot(self, like: torch.Tensor) -> torch.Tensor:
        """Take the next capture's view of the packed buffer, shaped like ``like``,
        for a producer that writes it in place."""
        feature_size = int(like.shape[-1])
        if self._feature_size is None:
            self._feature_size = feature_size
            shape = (*like.shape[:-1], feature_size * self._num_captures)
            if self._buffer is None:
                self._buffer = like.new_empty(shape)
            elif self._buffer.shape != shape or self._buffer.dtype != like.dtype:
                raise ValueError(
                    f"aux hidden output buffer is {tuple(self._buffer.shape)} "
                    f"{self._buffer.dtype}, captures need {shape} {like.dtype}"
                )
        start = self._idx * self._feature_size
        self._idx += 1
        return self._buffer[..., start : start + self._feature_size]

    def append(self, hidden: torch.Tensor) -> None:
        self.slot(hidden).copy_(hidden)

    def extend(self, hiddens: Iterable[torch.Tensor]) -> None:
        for hidden in hiddens:
            self.append(hidden)

    def capture(self, hidden: torch.Tensor, *, owned: bool = False) -> None:
        """Write directly to the final packed buffer, without an intermediate copy."""
        self.append(hidden)

    def __len__(self) -> int:
        return self._idx

    def finalize(self) -> torch.Tensor:
        """Return the packed buffer; callers guard the empty case on ``len()``."""
        if self._feature_size is None or self._idx != self._num_captures:
            raise RuntimeError(
                f"captured {self._idx} of {self._num_captures} aux hidden states"
            )
        return self._buffer


# Both collectors accept borrowed values through capture; storage belongs to aux.
AuxHiddenStateAccumulator = Union[AuxHiddenStateList, AuxHiddenStatePacker]


def pack_aux_hidden_states(aux_hidden_states: AuxHiddenStates) -> torch.Tensor:
    if isinstance(aux_hidden_states, torch.Tensor):
        return aux_hidden_states
    if len(aux_hidden_states) == 1:
        return aux_hidden_states[0]
    return torch.cat(aux_hidden_states, dim=-1)


class AuxHiddenStatePackBuffer:
    """Packs eager forwards of up to ``max_rows`` tokens into one persistent buffer.

    A fresh ``torch.cat`` output larger than every free cached block takes a new
    allocator segment, and the cache keeps it, so forwards of increasing size
    reserve one packed-size segment each until the cache is emptied. Packing
    into a view of one buffer sized for the largest forward reserves a single
    block. The result is overwritten by the next pack: callers consume it first.
    """

    def __init__(self, max_rows: int) -> None:
        self._max_rows = int(max_rows)
        self._buffer: Optional[torch.Tensor] = None

    def pack(self, aux_hidden_states: AuxHiddenStates) -> torch.Tensor:
        if isinstance(aux_hidden_states, torch.Tensor) or len(aux_hidden_states) == 1:
            return pack_aux_hidden_states(aux_hidden_states)
        first = aux_hidden_states[0]
        rows = first.shape[0]
        width = sum(hidden.shape[-1] for hidden in aux_hidden_states)
        if first.ndim != 2 or rows > self._max_rows:
            return torch.cat(aux_hidden_states, dim=-1)
        buffer = self._buffer
        if (
            buffer is None
            or buffer.shape[1] != width
            or buffer.dtype != first.dtype
            or buffer.device != first.device
        ):
            buffer = self._buffer = first.new_empty((self._max_rows, width))
        return torch.cat(aux_hidden_states, dim=-1, out=buffer[:rows])
