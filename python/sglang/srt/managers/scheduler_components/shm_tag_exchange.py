"""Shared-memory all-gather of a few small integers among the ranks of one host.

The scheduler loop runs two tiny CPU collectives on every pass (the request
broadcast size and the HiCache ready counts). Over the gloo backend each one
costs a few hundred microseconds even when every rank is ready. When all ranks
of the group share a host, this exchange replaces them with a shared-memory
table.

Every stored element carries the call's sequence tag in its high bits, and
readers check each element on its own. So the protocol needs no ordering
between stores of different elements, only single-copy atomic aligned 64-bit
loads and stores. The table is double-buffered by sequence parity: a rank can
reuse a slot only after every rank has published the next call, which a rank
does only after it has finished reading the previous call.

Enabled by SGLANG_OPT_SCHEDULER_SHM_SYNC=1. Groups that span hosts keep the
stock gloo path.
"""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import time
from multiprocessing import shared_memory
from typing import Dict, List, Optional, Sequence
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_device

logger = logging.getLogger(__name__)

_TAG_BITS = 23
_VAL_BITS = 40
_TAG_MASK = (1 << _TAG_BITS) - 1
_VAL_MASK = (1 << _VAL_BITS) - 1


class ShmTagExchange:
    def __init__(self, group: dist.ProcessGroup, kind: str, width: int = 8):
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.width = width
        self.rows = self.world
        self.seq = 0
        self.timeout_s = float(
            os.environ.get("TORCH_DISTRIBUTED_DEFAULT_TIMEOUT", "1800")
        )
        nbytes = 2 * self.rows * width * 8
        ranks = dist.get_process_group_ranks(group)
        self._creator = self.rank == 0
        self.shm = None
        error: Optional[BaseException] = None
        if self._creator:
            try:
                _check_shm_space(nbytes)
                self.shm = shared_memory.SharedMemory(
                    create=True, size=nbytes, name=make_shm_name(f"edgex{kind}")
                )
                self.shm.buf[:nbytes] = bytes(nbytes)
            except OSError as e:
                error = e
            name = None if self.shm is None else self.shm.name
            dist.broadcast_object_list([name], src=ranks[0], group=group)
        else:
            recv = [None]
            dist.broadcast_object_list(recv, src=ranks[0], group=group)
            if recv[0] is not None:
                try:
                    # The creator owns unlinking; do not let this process's tracker unlink it.
                    with patch(
                        "multiprocessing.resource_tracker.register",
                        lambda *a, **k: None,
                    ):
                        self.shm = shared_memory.SharedMemory(name=recv[0])
                except OSError as e:
                    error = e
        # Every rank takes the same path: the table only if every rank mapped it.
        ok = torch.tensor([0 if self.shm is None else 1], dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if not ok.item():
            self._release()
            raise ShmExchangeUnavailable(
                f"rank {self.rank}: {error}" if error else "a peer could not map it"
            )
        self.table = (ctypes.c_int64 * (2 * self.rows * width)).from_buffer(
            self.shm.buf
        )
        dist.barrier(group=group)

    def allgather(self, values: Sequence[int]) -> List[List[int]]:
        """Every rank passes the same number of values, each in [0, 2**40)."""
        n = len(values)
        assert n <= self.width
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        self._store(base + self.rank * self.width, values, tag)
        return self._wait_rows(base, n, tag)

    def _store(self, start: int, values: Sequence[int], tag: int) -> None:
        tagged = tag << _VAL_BITS
        for i, v in enumerate(values):
            if not 0 <= v <= _VAL_MASK:
                raise ValueError(f"shm exchange value out of range: {v}")
            self.table[start + i] = tagged | v

    def _wait_rows(self, base: int, n: int, tag: int) -> List[List[int]]:
        t = self.table
        out: List[List[int]] = []
        deadline = None
        for r in range(self.rows):
            row = base + r * self.width
            vals = []
            for i in range(n):
                x = t[row + i]
                while (x >> _VAL_BITS) != tag:
                    if deadline is None:
                        deadline = time.monotonic() + self.timeout_s
                    elif time.monotonic() > deadline:
                        raise RuntimeError(
                            f"shm exchange timed out after {self.timeout_s:.0f}s waiting "
                            f"for rank {r} (seq {self.seq}); a peer scheduler is stuck or dead"
                        )
                    os.sched_yield()
                    x = t[row + i]
                vals.append(x & _VAL_MASK)
            out.append(vals)
        return out

    def close(self):
        try:
            del self.table
        except AttributeError:
            pass
        self._release()

    def _release(self):
        if self.shm is None:
            return
        try:
            self.shm.close()
            if self._creator:
                self.shm.unlink()
        except Exception:
            pass
        self.shm = None


class ShmExchangeUnavailable(RuntimeError):
    """The shared-memory table could not be set up on every rank of the group."""


def _check_shm_space(nbytes: int) -> None:
    # On Linux the segment is a file in /dev/shm; a full tmpfs maps it but faults
    # (SIGBUS) on the first write, so fail here, as an OSError, instead.
    if os.path.isdir("/dev/shm"):
        st = os.statvfs("/dev/shm")
        if st.f_bavail * st.f_frsize < nbytes:
            raise OSError(errno.ENOSPC, "no space left in /dev/shm")


_EXCHANGES: Dict[tuple, Optional[ShmTagExchange]] = {}


def get_shm_exchange(
    group: Optional[dist.ProcessGroup], kind: str
) -> Optional[ShmTagExchange]:
    """Collective on first call per (group, kind): every rank of the group must call it
    at the same point. Returns None (stock path) when disabled, under --sleep-on-idle,
    or when the group spans hosts."""
    if group is None:
        return None
    key = (id(group), kind)
    if key not in _EXCHANGES:
        if (
            not envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get()
            # an idle rank 0 sleeps in its poller; the waiting ranks would spin meanwhile
            or get_device().sleep_on_idle
            or dist.get_world_size(group) <= 1
        ):
            _EXCHANGES[key] = None
        else:
            from sglang.srt.distributed.parallel_state import in_the_same_node_as

            same = in_the_same_node_as(group, source_rank=0)
            if all(same):
                try:
                    _EXCHANGES[key] = ShmTagExchange(group, kind)
                except ShmExchangeUnavailable as e:
                    _EXCHANGES[key] = None
                    logger.warning(
                        "Shared-memory exchange '%s' unavailable (%s); "
                        "keeping the gloo collective",
                        kind,
                        e,
                    )
                else:
                    logger.info(
                        "Shared-memory exchange '%s' enabled for a %d-rank group",
                        kind,
                        dist.get_world_size(group),
                    )
            else:
                _EXCHANGES[key] = None
    return _EXCHANGES[key]


def fold_u64(x: int) -> List[int]:
    """Split an arbitrary int into two 32-bit halves of its low 64 bits."""
    x &= (1 << 64) - 1
    return [x & 0xFFFFFFFF, x >> 32]
