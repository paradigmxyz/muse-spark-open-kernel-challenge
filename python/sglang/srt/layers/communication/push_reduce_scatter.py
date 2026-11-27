"""A TP group's all-reduce of a BF16 tensor, reduce-scattered over symmetric
memory: every rank pushes each owner's row range into that owner's staging slot,
and each owner sums the slots in rank order in FP32, rounding once to BF16 (at
least as precise as the all-reduce's per-hop rounding; the bits can differ).

Construction fails closed: allocation and compile are agreed across ranks before
the rendezvous, so one rank's failure turns it off on every rank.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from sglang.kernels.ops.communication.push_reduce_scatter import (
    jit_module,
    push_reduce_scatter_fold,
    push_reduce_scatter_push,
)

logger = logging.getLogger(__name__)

# One NVLink node; the kernels are instantiated per world size.
_MAX_WORLD = 8


def supports_world(world: int) -> bool:
    return 2 <= world <= _MAX_WORLD


class PushReduceScatter:
    """Reduce-scatter of the TP group's all-reduce for BF16 [tokens, width] messages
    of up to ``max_tokens`` x ``max_width`` (``enabled`` is False if any rank failed
    to set it up)."""

    def __init__(
        self,
        group,
        max_tokens: int,
        max_width: int,
        *,
        name: str = "SP reduce-scatter",
        fallback: str = "kept all-reduces stay all-reduce + slice",
        announce: bool = True,
    ) -> None:
        """``name`` and ``fallback`` (what runs instead) label the setup log lines; the
        "on" line is printed only with ``announce``."""
        self.group = group
        self.name, self.fallback = name, fallback
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.stage = self.handle = self._buf = None
        self.flags_off = 0  # bytes from each staging base to its presence flags
        self.flag_rows = 0  # rows per source the presence flags hold
        self._half_ptrs = None
        self._failed = False
        if not supports_world(self.world) or max_tokens <= 0 or max_width <= 0:
            return
        # Whole-row owner ranges round the token count up to a multiple of world.
        stage_numel = (max_tokens + self.world) * max_width
        flag_rows = max_tokens // self.world + 1
        # Every local resource first, agreed before the rendezvous (a collective).
        if not self._all_ranks(
            self._local(lambda: self._allocate(stage_numel, flag_rows))
        ):
            self._off(
                "allocating the staging or building the kernels failed on some rank"
            )
            return
        if not self._all_ranks(self._local(self._rendezvous)):
            self._off("the symmetric-memory rendezvous failed on some rank")
            return
        if self.rank == 0 and announce:
            logger.info(
                "%s: on (push over symmetric memory, FP32 sum in rank order; "
                "prefills up to %d tokens, %d MiB staging per GPU)",
                self.name,
                max_tokens,
                self.stage.numel() * 2 >> 20,
            )

    @property
    def enabled(self) -> bool:
        return self.handle is not None

    def covers(self, numel: int, per_rank: int) -> bool:
        return (
            self.handle is not None
            and numel % 8 == 0
            and per_rank % 8 == 0
            and per_rank * self.world <= self.stage.numel()
        )

    def owner_range(self, numel: int, per_rank: int):
        lo = min(numel, self.rank * per_rank)
        return lo, min(numel, lo + per_rank)

    def reduce_scatter(
        self, x: torch.Tensor, per_rank: int, out: torch.Tensor
    ) -> torch.Tensor:
        """This rank's owner range ``[min(n, rank * per_rank), min(n, (rank + 1) *
        per_rank))`` of the group's all-reduce of ``x`` (contiguous BF16, ``covers``
        holds), written into ``out``. Collective."""
        return self.reduce_scatter_with(
            lambda ptrs: push_reduce_scatter_push(
                x, ptrs, per_rank, self.rank, self.world
            ),
            x.numel(),
            per_rank,
            out,
        )

    def reduce_scatter_with(
        self,
        write: Callable[[int], None],
        numel: int,
        per_rank: int,
        out: torch.Tensor,
        width: int = 0,
    ) -> torch.Tensor:
        """``reduce_scatter`` of a partial that ``write(stage_ptrs_dev)`` stores
        straight into the owners' staging, laid out as ``push_reduce_scatter_push``
        stores it (owner d's rows in slot ``rank`` of d's staging). ``write``'s
        stores must be complete when its kernels finish on the current stream: the
        barrier after it releases the owners' fold. With ``width`` (row width; only
        where ``flags_cover`` holds), the writer stores the rows with at least one
        live expert slot (the others are all +0.0) and one presence byte per row at
        ``flags_off + rank * rows + row`` of the owner's staging, and the fold skips
        absent rows (same sum). Collective."""
        assert self.covers(numel, per_rank)
        assert not width or self.flags_cover(per_rank // width)
        write(self.handle.buffer_ptrs_dev)
        self.handle.barrier(channel=0)
        flags = self.stage.data_ptr() + self.flags_off if width else 0
        push_reduce_scatter_fold(
            out, self.stage, per_rank, self.world, flags=flags, width=width
        )
        # No rank may store the next message into a slot its owner is still summing.
        self.handle.barrier(channel=0)
        return out

    def prepare_halves(self) -> bool:
        """Make ``all_to_all_rows`` usable: the staging's second half for every rank, as a
        device pointer table (once, outside graph capture). Collective; False and off on
        every rank if any rank failed."""
        if self._all_ranks(self._local(self._build_halves)):
            return True
        self._off("building the all-to-all halves failed on some rank")
        return False

    def _build_halves(self) -> None:
        offset = self.stage.numel() // 2 * self.stage.element_size()
        self._second_half = torch.tensor(
            [p + offset for p in self.handle.buffer_ptrs],
            dtype=torch.int64,
            device=self.device,
        )
        self._half_ptrs = (self.handle.buffer_ptrs_dev, self._second_half.data_ptr())

    def all_to_all_rows(self, x: torch.Tensor, rows: int, half: int) -> torch.Tensor:
        """Row block d (``rows`` rows) of ``x`` ([M <= world * rows, K], contiguous BF16) to
        rank d; returns this rank's ``[world, rows, K]`` in staging half ``half``, block r
        from rank r (rows past M are not pushed: stale by design). Collective. Contract: the
        caller alternates the halves and enqueues its read of a half on the same stream
        before its next call, since a peer rewrites half k two calls later, after a barrier
        this rank enters only once that read is queued."""
        width = x.shape[1]
        per_rank = rows * width
        assert half in (0, 1) and x.is_contiguous()
        assert self.world * per_rank <= self.stage.numel() // 2
        assert self.covers(x.numel(), per_rank)
        push_reduce_scatter_push(
            x, self._half_ptrs[half], per_rank, self.rank, self.world
        )
        self.handle.barrier(channel=0)
        start = half * (self.stage.numel() // 2)
        return self.stage[start : start + self.world * per_rank].view(
            self.world, rows, width
        )

    def flags_cover(self, rows: int) -> bool:
        """Whether the presence flags hold ``rows`` rows per source (``covers`` alone
        does not bound it: the staging is sized for the widest message)."""
        return rows <= self.flag_rows

    def _allocate(self, numel: int, flag_rows: int) -> None:
        flag_bytes = self.world * flag_rows
        # The presence flags follow the slots in the same symmetric buffer.
        self._buf = symm_mem.empty(
            numel + -(-flag_bytes // 16) * 8, device=self.device, dtype=torch.bfloat16
        )
        self.stage, self.flags_off = self._buf[:numel], numel * 2
        self.flag_rows = flag_rows
        jit_module(self.world)  # compile now, not inside the first collective call

    def _rendezvous(self) -> None:
        self.handle = symm_mem.rendezvous(self._buf, self.group.device_group.group_name)

    def _off(self, reason: str) -> None:
        self.stage = self.handle = self._buf = None
        torch.cuda.empty_cache()
        if self.rank == 0:
            logger.warning("%s: off (%s; %s)", self.name, reason, self.fallback)

    def _local(self, fn: Callable[[], None]) -> bool:
        """Run a setup step; True if it completed on this rank."""
        try:
            fn()
            return True
        except Exception as e:  # noqa: BLE001 - any local failure: off on every rank
            logger.warning("%s: setup failed on this rank: %s", self.name, e)
            self._failed = True
            return False

    def _all_ranks(self, ok: bool) -> bool:
        """MIN over the group of ``ok`` and of this rank having had no local failure."""
        t = torch.tensor([1 if ok and not self._failed else 0], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        return bool(t.item())
