"""All-reduce of small CPU integer tensors through shared memory.

The scheduler syncs a handful of counters across TP ranks every iteration (for
example the HiCache ready-ack counts). On a gloo group that is a TCP ring of
2 * (world - 1) hops, about 1-2 ms at 8 ranks, paid on the scheduler's critical
path. When every rank of the group shares the host's memory, the same reduction
is one store and ``world - 1`` polled loads per rank.

Collective, like the gloo call it replaces: every rank of the group must call
``all_reduce`` in the same order. Results are exact (integer MIN / MAX / SUM).
"""

from __future__ import annotations

import platform
import time
from multiprocessing import shared_memory
from typing import Optional
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from sglang.srt.utils.stale_shm_cleanup import make_shm_name

# int64 words per (phase, rank) slot: [sequence, numel, values...]; 128 bytes, so
# ranks never share a cache line.
_SLOT_WORDS = 16
MAX_NUMEL = _SLOT_WORDS - 2
_TIMEOUT_S = 1800.0
_INT_DTYPES = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)


class ShmSmallAllReduce:
    def __init__(self, shm: shared_memory.SharedMemory, rank: int, world_size: int):
        self._shm = shm
        self._rank = rank
        self._world_size = world_size
        # Two phases (sequence parity): a rank rewrites a phase only after every
        # peer has published the next sequence, i.e. finished reading this one.
        self._buf = np.ndarray(
            (2, world_size, _SLOT_WORDS), dtype=np.int64, buffer=shm.buf
        )
        self._seq = 0

    @classmethod
    def create(cls, group: Optional[ProcessGroup]) -> Optional["ShmSmallAllReduce"]:
        """Collective over ``group``; ``None`` (on every rank) where unsupported."""
        if group is None or dist.get_backend(group) == dist.Backend.NCCL:
            return None
        world_size = dist.get_world_size(group=group)
        if world_size <= 1:
            return None
        # Polling relies on x86's ordering of plain stores and of plain loads.
        local_ok = platform.machine() in ("x86_64", "AMD64")
        from sglang.srt.distributed.parallel_state import in_the_same_node_as

        same_node = all(in_the_same_node_as(group, source_rank=0))
        ok = torch.tensor([int(local_ok and same_node)], dtype=torch.int64)
        dist.all_reduce(ok, op=ReduceOp.MIN, group=group)
        if not ok.item():
            return None

        rank = dist.get_rank(group=group)
        ranks = dist.get_process_group_ranks(group)
        size = 2 * world_size * _SLOT_WORDS * 8
        name = [None]
        shm = None
        if rank == 0:
            shm = shared_memory.SharedMemory(
                create=True, size=size, name=make_shm_name("smallar")
            )
            np.ndarray((size // 8,), dtype=np.int64, buffer=shm.buf).fill(0)
            name = [shm.name]
        dist.broadcast_object_list(name, src=ranks[0], group=group)
        if rank != 0:
            # Python tracks segments it did not create (stackoverflow.com/q/62748654).
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                shm = shared_memory.SharedMemory(name=name[0])
        dist.barrier(group=group)
        if rank == 0:
            # Every rank has it mapped; drop the name so nothing outlives the server.
            shm.unlink()
        return cls(shm, rank, world_size)

    @staticmethod
    def supports(tensor: torch.Tensor, op) -> bool:
        return (
            tensor.device.type == "cpu"
            and tensor.dtype in _INT_DTYPES
            and 0 < tensor.numel() <= MAX_NUMEL
            and op in (ReduceOp.MIN, ReduceOp.MAX, ReduceOp.SUM)
        )

    def all_reduce(self, tensor: torch.Tensor, op) -> None:
        """In-place reduction of ``tensor`` (see ``supports``) across the group."""
        values = tensor.reshape(-1).tolist()
        n = len(values)
        self._seq += 1
        seq = self._seq
        phase = seq & 1
        mine = self._buf[phase, self._rank]
        mine[2 : 2 + n] = values
        mine[1] = n
        mine[0] = seq  # published last
        if op == ReduceOp.MIN:
            combine = np.minimum
        elif op == ReduceOp.MAX:
            combine = np.maximum
        else:
            combine = np.add
        acc = np.array(values, dtype=np.int64)
        deadline = None
        for peer in range(self._world_size):
            if peer == self._rank:
                continue
            slot = self._buf[phase, peer]
            spins = 0
            while slot[0] != seq:
                spins += 1
                if spins % 256 == 0:
                    now = time.monotonic()
                    if deadline is None:
                        deadline = now + _TIMEOUT_S
                    elif now > deadline:
                        raise RuntimeError(
                            f"shm all_reduce: rank {peer} did not reach sequence {seq}"
                        )
                    time.sleep(0)
            if slot[1] != n:
                raise RuntimeError(
                    f"shm all_reduce: rank {peer} reduced {int(slot[1])} values, "
                    f"this rank {n} (diverged call order)"
                )
            acc = combine(acc, slot[2 : 2 + n])
        tensor.copy_(torch.from_numpy(acc).view(tensor.shape).to(tensor.dtype))

    def __del__(self):
        buf = getattr(self, "_buf", None)
        if buf is not None:
            del self._buf
            try:
                self._shm.close()
            except BufferError:
                pass
