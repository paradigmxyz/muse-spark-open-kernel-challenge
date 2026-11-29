"""A TP group's all-gather along dim 0 by multicast: each rank stores its shard once
to a symmetric buffer's multicast address and, after one barrier, reads the whole
result in place from its own copy. A byte copy: the bits equal any all-gather's.

Results are views of a slot of the buffer. Between two gathers into one slot,
every rank must pass a cross-rank barrier enqueued after its reads of the first
result, or a peer's stores can overwrite data still being read; alternating two
slots provides it (the other slot's gather ends in a barrier).

Construction is collective and fails closed: off on every rank when any rank
cannot allocate, build, rendezvous, or map multicast.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Sequence

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from sglang.kernels.ops.communication.multicast_all_gather import (
    jit_module,
    multicast_all_gather_store,
)

logger = logging.getLogger(__name__)

# Store grid: few blocks leave the SMs to the side-stream router the gather overlaps;
# measured, grids of 32-128 blocks are within 1%.
_STORE_BLOCKS = 64


class MulticastAllGather:
    """All-gathers into byte slots of ``slot_bytes`` each (``enabled`` is False if
    any rank failed to set it up)."""

    def __init__(
        self, group, slot_bytes: Sequence[int], name: str = "SP multicast all-gather"
    ) -> None:
        self.group, self.name = group, name
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.buffer = self.handle = None
        self.mc_ptr = 0
        self._failed = False
        self._slots = []  # (start, end) bytes, 16-byte aligned
        for nbytes in slot_bytes:
            start = self._slots[-1][1] if self._slots else 0
            self._slots.append((start, start + -(-nbytes // 16) * 16))
        if self.world < 2 or not self._slots:
            return
        if not self._all_ranks(lambda: self._allocate(self._slots[-1][1])):
            return self._off("allocating the buffer or building the kernel failed")
        if not self._all_ranks(self._rendezvous):
            return self._off("the rendezvous or the multicast mapping failed")
        if self.rank == 0:
            logger.info(
                "%s: on (%d slots, %d MiB per GPU)",
                self.name,
                len(self._slots),
                self._slots[-1][1] >> 20,
            )

    @property
    def enabled(self) -> bool:
        return self.handle is not None

    def gather(
        self, shards: Sequence[torch.Tensor], slot: int
    ) -> Optional[List[torch.Tensor]]:
        """Every rank's ``shards`` concatenated along dim 0 (``[world * rows, ...]``
        each), back to back in ``slot``; None when they do not fit or are not
        16-byte multiples (the caller gathers them otherwise). Shapes alone decide,
        so the ranks agree. Collective."""
        if self.handle is None:
            return None
        offset, end = self._slots[slot]
        placed = []
        for shard in shards:
            nbytes = shard.numel() * shard.element_size()
            if not nbytes or nbytes % 16 or not shard.is_contiguous():
                return None
            placed.append((shard, offset, nbytes))
            offset += nbytes * self.world
            if offset > end:
                return None
        for shard, start, nbytes in placed:
            dst = self.mc_ptr + start + self.rank * nbytes
            multicast_all_gather_store(shard, dst, _STORE_BLOCKS)
        self.handle.barrier(channel=0)
        return [
            self.buffer[start : start + nbytes * self.world]
            .view(shard.dtype)
            .view(-1, *shard.shape[1:])
            for shard, start, nbytes in placed
        ]

    def _allocate(self, nbytes: int) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        self.buffer = symm_mem.empty(nbytes, device=device, dtype=torch.uint8)
        jit_module()  # compile now, not inside the first collective call

    def _rendezvous(self) -> None:
        handle = symm_mem.rendezvous(self.buffer, self.group.device_group.group_name)
        if not handle.multicast_ptr:
            raise RuntimeError("no multicast mapping on this node")
        self.mc_ptr = int(handle.multicast_ptr)
        self.handle = handle

    def _off(self, reason: str) -> None:
        self.buffer = self.handle = None
        self.mc_ptr = 0
        torch.cuda.empty_cache()
        if self.rank == 0:
            logger.warning(
                "%s: off (%s on some rank; SP gathers use NCCL)",
                self.name,
                reason,
            )

    def _all_ranks(self, step: Callable[[], None]) -> bool:
        """Run a local setup step; True if it completed on every rank (MIN over
        the CPU group, entered by every rank whatever happened locally)."""
        try:
            step()
        except Exception as e:  # noqa: BLE001 - any local failure: off on every rank
            logger.warning("%s: setup failed: %s", self.name, e)
            self._failed = True
        t = torch.tensor([0 if self._failed else 1], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        return bool(t.item())
