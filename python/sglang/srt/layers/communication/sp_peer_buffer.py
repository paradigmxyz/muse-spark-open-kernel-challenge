"""Per-rank buffers that the other ranks of a group read in place.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.distributed as dist

SYMM_MEM = "symm_mem"
IPC = "ipc"

# The Blackwell collectives never set it and keep symmetric memory.
_transport = SYMM_MEM
# One manager for the process keeps every mapping open (and opens a peer's
# allocation once however many buffers live in it).
_ipc_manager = None
# Whether the cudaIpc buffers created from now on synchronize with counters in
# the peers' memory instead of an NCCL call.
_counter_barrier = False


def set_peer_buffer_transport(transport: str) -> None:
    if transport not in (SYMM_MEM, IPC):
        raise ValueError(f"Unknown peer buffer transport: {transport}")
    global _transport
    _transport = transport


def peer_buffer_transport() -> str:
    return _transport


def peer_buffer_counter_barrier() -> bool:
    return _counter_barrier


def set_peer_buffer_counter_barrier(enabled: bool) -> None:
    """Choose the barrier of the cudaIpc buffers allocated after this call;
    every rank must make the same choice."""
    global _counter_barrier
    _counter_barrier = bool(enabled)


class _SymmetricPeerBuffer:
    transport = SYMM_MEM

    def __init__(self, shape, dtype, device, group):
        import torch.distributed._symmetric_memory as symm_mem

        self.storage = symm_mem.empty(shape, dtype=dtype, device=device)
        self._handle = symm_mem.rendezvous(self.storage, group)
        self.buffer_ptrs: List[int] = list(self._handle.buffer_ptrs)

    def barrier(self, channel: int = 0) -> None:
        self._handle.barrier(channel=channel)


class _IpcPeerBuffer:
    transport = IPC

    def __init__(self, shape, dtype, device, group):
        global _ipc_manager
        from sglang.kernels.ops.communication.all_reduce import IPCManager
        from sglang.srt.runtime_context import get_parallel

        try:
            tp_group = get_parallel().tp_group
        except RuntimeError:  # no TP group published: a bare torch group
            tp_group = None
        serves = getattr(tp_group, "device_group", None) is group
        self._group = group
        self._pynccl = getattr(tp_group, "pynccl_comm", None) if serves else None
        cpu_group = getattr(tp_group, "cpu_group", None) if serves else None

        self.storage = torch.empty(shape, dtype=dtype, device=device)
        self._token = torch.zeros(1, dtype=torch.float32, device=device)
        if _ipc_manager is None:
            _ipc_manager = IPCManager()
        world, rank = dist.get_world_size(group), dist.get_rank(group)
        self._rank = rank
        self._counters = (
            torch.zeros(world + 1, dtype=torch.int32, device=device)
            if _counter_barrier
            else None
        )
        local = [self.storage.data_ptr()]
        if self._counters is not None:
            local.append(self._counters.data_ptr())
        handles: List[Optional[list]] = [None] * world
        dist.all_gather_object(
            handles,
            [
                (list(handle), int(offset))
                for handle, offset in _ipc_manager.batch_get_handles(local)
            ],
            group=cpu_group or group,
        )
        if any(len(remote) != len(local) for remote in handles):
            raise RuntimeError("The ranks disagree on the peer buffers' barrier")
        mapped = [
            local
            if peer == rank
            else [int(ptr) for ptr in _ipc_manager.batch_open_handles(remote)]
            for peer, remote in enumerate(handles)
        ]
        self.buffer_ptrs = [ptrs[0] for ptrs in mapped]
        self._counter_arrays = (
            torch.tensor(
                [ptrs[1] for ptrs in mapped], dtype=torch.int64, device=device
            )
            if self._counters is not None
            else None
        )

    def barrier(self, channel: int = 0) -> None:
        if self._counters is not None:
            from sglang.kernels.ops.communication.peer_barrier import peer_barrier

            peer_barrier(self._counters, self._counter_arrays, self._rank)
        elif self._pynccl is not None:
            with self._pynccl.change_state(enable=True):
                self._pynccl.all_reduce(self._token)
        else:
            dist.all_reduce(self._token, group=self._group)


def allocate_peer_buffer(shape, dtype, device, group):
    """A buffer of this rank mapped by every rank of ``group``."""
    cls = _IpcPeerBuffer if _transport == IPC else _SymmetricPeerBuffer
    return cls(shape, dtype, device, group)
