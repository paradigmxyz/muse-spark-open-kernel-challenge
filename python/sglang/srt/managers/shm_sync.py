"""Shared-memory replacements for the per-iteration gloo CPU collectives of the scheduler (single node only).

Every scheduler event-loop iteration issues gloo collectives on the TP CPU group: the HiCache ready-count MIN
all-reduce (unified_radix_cache._all_reduce_attn_groups) and the request broadcast (broadcast_pyobj: a size broadcast,
then the pickled bytes), which are among the scheduler's top Python costs. With SGLANG_SCHEDULER_SHM_SYNC (default on)
they run through one shared-memory segment per process group:

  all_reduce(t, op): every rank publishes its int vector in its slot under a monotonically increasing sequence
    number, spins until every rank published that sequence, then reduces all slots in rank order. Same result,
    same "everyone has arrived" point as gloo. Two slot banks alternate by sequence parity: a rank can only
    publish s+2 into bank s % 2 after every rank published s+1, which each does only after reading s.
  broadcast_pyobj: the source writes the pickle into a double-buffered byte area and publishes the sequence;
    readers copy it, then post an ack; the source waits for the ack of s-2 before reusing that buffer. Payloads
    above the buffer size go through gloo, flagged in the same shm header, so all ranks pick the same path.

x86-64 total store order keeps "payload before sequence" visible in program order; numpy element loads and stores
of aligned int64 are single 8-byte accesses. The segment is created lazily at the first call on a group (every
rank reaches it at the same call: the collectives' order is identical on all ranks) and only when gloo confirms
that all ranks of the group share one host. A wait longer than _TIMEOUT raises, as a gloo timeout would.
"""

from __future__ import annotations

import os
import pickle
import socket
import time
from multiprocessing import shared_memory
from typing import Any, List, Optional

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.environ import envs

_SLOT = 64  # int64 per rank slot: [seq, n, payload...]
_MAXN = _SLOT - 2
_BUF = 16 << 20  # per broadcast buffer (2 per group)
_TIMEOUT = 1800.0  # seconds
_GROUPS = {}
_OPS = None


def enabled() -> bool:
    return envs.SGLANG_SCHEDULER_SHM_SYNC.get()


def _ops():
    global _OPS
    if _OPS is None:
        R = dist.ReduceOp
        _OPS = {R.MIN: np.min, R.MAX: np.max, R.SUM: np.sum}
    return _OPS


class _ShmGroup:
    """One process group's segment: 2 banks x world slots of int64, a broadcast header and two byte buffers."""

    def __init__(self, group):
        self.world = dist.get_world_size(group=group)
        self.rank = dist.get_rank(group=group)
        hosts: List[Optional[str]] = [None] * self.world
        dist.all_gather_object(hosts, socket.gethostname(), group=group)
        self.ok = len(set(hosts)) == 1
        name = [None]
        if self.ok and self.rank == 0:
            name[0] = f"sglang_sched_sync_{os.getpid()}_{time.time_ns() & 0xffffffff:x}"
        dist.broadcast_object_list(name, src=dist.get_global_rank(group, 0), group=group)
        if not self.ok:
            return
        words = 2 * self.world * _SLOT + 16 + self.world  # banks + bcast header + per-rank acks
        nbytes = words * 8 + 2 * _BUF
        if self.rank == 0:
            self.shm = shared_memory.SharedMemory(name=name[0], create=True, size=nbytes)
            np.ndarray((nbytes,), np.uint8, self.shm.buf)[: words * 8] = 0
        dist.barrier(group=group)
        if self.rank != 0:
            self.shm = shared_memory.SharedMemory(name=name[0], create=False)
        else:
            import atexit

            atexit.register(self._unlink)
        dist.barrier(group=group)
        w = np.ndarray((words,), np.int64, self.shm.buf)
        self.banks = w[: 2 * self.world * _SLOT].reshape(2, self.world, _SLOT)
        # per sequence parity: [seq, size or -1 (= gloo fallback)]; reused by s + 2 only after every ack >= s
        self.hdr = w[2 * self.world * _SLOT: 2 * self.world * _SLOT + 16].reshape(8, 2)
        self.acks = w[2 * self.world * _SLOT + 16:]
        self.bufs = np.ndarray((2, _BUF), np.uint8, self.shm.buf, offset=words * 8)
        self.seq = 0  # all-reduce sequence (per group, identical on all ranks)
        self.bseq = 0  # broadcast sequence

    def _unlink(self):
        try:
            self.shm.unlink()
        except Exception:
            pass

    def _spin(self, cond, what):
        n = 0
        t0 = None
        while not cond():
            n += 1
            if n & 255 == 0:
                os.sched_yield()
                if n & 0xffff == 0:
                    t0 = t0 or time.monotonic()
                    if time.monotonic() - t0 > _TIMEOUT:
                        raise RuntimeError(f"shm_sync: {what} timed out after {_TIMEOUT:.0f} s")

    def all_reduce(self, t: torch.Tensor, op) -> None:
        v = t.reshape(-1).numpy()
        n = v.shape[0]
        self.seq += 1
        s = self.seq
        bank = self.banks[s & 1]
        mine = bank[self.rank]
        mine[1] = n
        mine[2:2 + n] = v
        mine[0] = s  # publish last
        seqs = bank[:, 0]
        self._spin(lambda: bool((seqs >= s).all()), "all_reduce")
        vals = bank[:, 2:2 + n].copy()
        assert (bank[:, 1] == n).all(), "shm_sync: ranks disagree on the reduced length"
        v[:] = _ops()[op](vals, axis=0).astype(v.dtype, copy=False)

    def broadcast_pyobj(self, data: List[Any], is_src: bool, gloo_fallback) -> List[Any]:
        self.bseq += 1
        s = self.bseq
        buf = self.bufs[s & 1]
        hdr = self.hdr[s & 1]
        if is_src:
            payload = pickle.dumps(data) if len(data) else b""
            # buffer and header s % 2 were last used by s - 2: every reader must have copied them out
            others = [r for r in range(self.world) if r != self.rank]
            self._spin(lambda: all(self.acks[r] >= s - 2 for r in others), "broadcast ack")
            if len(payload) > _BUF:
                hdr[1] = -1
                hdr[0] = s
                return gloo_fallback(data)
            if payload:
                buf[: len(payload)] = np.frombuffer(payload, np.uint8)
            hdr[1] = len(payload)
            hdr[0] = s  # publish last
            return data
        self._spin(lambda: hdr[0] >= s, "broadcast")
        size = int(hdr[1])
        if size < 0:
            self.acks[self.rank] = s
            return gloo_fallback(None)
        out = bytes(buf[:size]) if size else b""
        self.acks[self.rank] = s
        return pickle.loads(out) if size else []


def _group(group) -> Optional[_ShmGroup]:
    key = id(group)
    g = _GROUPS.get(key)
    if g is None:
        g = _GROUPS[key] = _ShmGroup(group)
    return g if g.ok else None


def try_all_reduce(t: torch.Tensor, op, group) -> bool:
    """In-place shm all-reduce of a small CPU int tensor; False (nothing done) when it does not apply.
    The decision depends only on (tensor shape/dtype, op, group), which are identical on every rank at the call."""
    if not enabled() or group is None or t.device.type != "cpu" or t.dtype not in (torch.int32, torch.int64):
        return False
    if t.numel() > _MAXN or not t.is_contiguous() or op not in _ops():
        return False
    g = _group(group)
    if g is None:
        return False
    g.all_reduce(t, op)
    return True


def broadcast_pyobj(data, rank: int, dist_group, src: int, gloo_fn):
    """broadcast_pyobj over shm; gloo_fn(data) runs the stock gloo broadcast (used for the fallback)."""
    g = _group(dist_group)
    if g is None:
        return gloo_fn(data)
    return g.broadcast_pyobj(data if rank == src else None, rank == src, gloo_fn)


__all__ = ["broadcast_pyobj", "enabled", "try_all_reduce"]
