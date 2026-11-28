"""All-reduce of small CPU tensors through POSIX shared memory.

Over gloo each tiny scheduler collective costs several TCP round trips (milliseconds with 8
ranks). Two buffers alternate by sequence parity: a rank writes its payload, then its sequence
number, then waits until every slot of that buffer shows it. A rank reuses a buffer only after
every peer has posted the next sequence, i.e. read the previous one.
"""

from __future__ import annotations

import logging
import threading
import time
from multiprocessing import shared_memory
from typing import Dict, Optional
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from sglang.srt.distributed.device_communicators.shm_broadcast import SpinThenSleep
from sglang.srt.utils.stale_shm_cleanup import make_shm_name

logger = logging.getLogger(__name__)

# One cache line per slot header keeps ranks from sharing lines.
_SLOT_ALIGN = 64
# Payload capacity per rank; larger tensors fall back to the process group.
_MAX_PAYLOAD_BYTES = 512
_WAIT_WARNING_INTERVAL_S = 60.0

_fence_lock = threading.Lock()


def _memory_fence():
    # A mutex acquire/release is a full barrier everywhere; x86 store order alone would not cover aarch64.
    with _fence_lock:
        pass


_NP_REDUCE = {
    ReduceOp.MIN: np.min,
    ReduceOp.MAX: np.max,
    ReduceOp.SUM: np.sum,
}


class ShmCpuAllReduce:
    """All-reduce among the ranks of a CPU process group that share one host."""

    def __init__(self, group: ProcessGroup):
        self.world_size = dist.get_world_size(group=group)
        self.rank = dist.get_rank(group=group)
        self.stride = -(-(8 + _MAX_PAYLOAD_BYTES) // _SLOT_ALIGN) * _SLOT_ALIGN
        size = 2 * self.world_size * self.stride
        src = dist.get_process_group_ranks(group)[0]
        if self.rank == 0:
            self.shm = shared_memory.SharedMemory(
                create=True, size=size, name=make_shm_name("cpu_allreduce")
            )
            self.shm.buf[:size] = bytes(size)
            name = [self.shm.name]
            dist.broadcast_object_list(name, src=src, group=group)
        else:
            name = [None]
            dist.broadcast_object_list(name, src=src, group=group)
            # Only the creator may unlink; keep the resource tracker out of it.
            with patch(
                "multiprocessing.resource_tracker.register",
                lambda *args, **kwargs: None,
            ):
                self.shm = shared_memory.SharedMemory(name=name[0])
        dist.barrier(group=group)
        if self.rank == 0:
            # Every rank holds a mapping now; the name is no longer needed.
            self.shm.unlink()
        raw = np.ndarray(
            (2, self.world_size, self.stride), dtype=np.uint8, buffer=self.shm.buf
        )
        self.seqs = [raw[b, :, :8].view(np.int64).reshape(-1) for b in range(2)]
        self.payloads = [raw[b, :, 8 : 8 + _MAX_PAYLOAD_BYTES] for b in range(2)]
        self.seq = 0

    @staticmethod
    def supports(tensor: torch.Tensor, op) -> bool:
        return (
            tensor.device.type == "cpu"
            and tensor.is_contiguous()
            and tensor.numel() * tensor.element_size() <= _MAX_PAYLOAD_BYTES
            and op in _NP_REDUCE
        )

    def all_reduce(self, tensor: torch.Tensor, op) -> None:
        """In-place all-reduce; every rank must call it with the same shape, dtype and op."""
        data = tensor.view(-1).numpy()
        nbytes = data.nbytes
        self.seq += 1
        parity = self.seq & 1
        seqs, payloads = self.seqs[parity], self.payloads[parity]
        payloads[self.rank, :nbytes] = data.view(np.uint8)
        _memory_fence()
        seqs[self.rank] = self.seq
        self._wait_for_peers(seqs)
        _memory_fence()
        gathered = payloads[:, :nbytes].copy().view(data.dtype)
        data[:] = _NP_REDUCE[op](gathered, axis=0)

    def _wait_for_peers(self, seqs: np.ndarray) -> None:
        start = time.monotonic()
        next_warning = start + _WAIT_WARNING_INTERVAL_S
        backoff = SpinThenSleep()
        while True:
            if int(seqs.min()) == self.seq:
                return
            if int(seqs.max()) > self.seq:
                raise RuntimeError(
                    f"shm CPU all-reduce out of step: rank {self.rank} at exchange "
                    f"{self.seq}, slots at {seqs.tolist()}"
                )
            backoff.pause()
            if time.monotonic() > next_warning:
                logger.warning(
                    "shm CPU all-reduce: rank %d waited %.0f s for peers at exchange %d",
                    self.rank,
                    time.monotonic() - start,
                    self.seq,
                )
                next_warning += _WAIT_WARNING_INTERVAL_S


# Keyed by process group; None marks a group that spans hosts.
_communicators: Dict[ProcessGroup, Optional[ShmCpuAllReduce]] = {}


def _get_communicator(group: ProcessGroup) -> Optional[ShmCpuAllReduce]:
    if group not in _communicators:
        from sglang.srt.distributed.parallel_state import in_the_same_node_as

        # Collective like the call it replaces, so all ranks create it together.
        same_node = all(in_the_same_node_as(group, source_rank=0))
        _communicators[group] = ShmCpuAllReduce(group) if same_node else None
    return _communicators[group]


def cpu_all_reduce(tensor: torch.Tensor, op, group: ProcessGroup) -> None:
    """dist.all_reduce for small CPU tensors, through shared memory when the group is on one host."""
    if dist.get_world_size(group=group) > 1 and ShmCpuAllReduce.supports(tensor, op):
        communicator = _get_communicator(group)
        if communicator is not None:
            communicator.all_reduce(tensor, op)
            return
    dist.all_reduce(tensor, op=op, group=group)
