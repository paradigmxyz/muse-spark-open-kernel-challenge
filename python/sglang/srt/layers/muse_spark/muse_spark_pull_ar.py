"""NVLS 2shot all-reduce (the K3 pull kernel) for Muse decode/verify graphs on SM90.

The input is copied into a slot of one persistent multicast-bound buffer and
reduced in place there; the returned tensor is that slot, valid until the slot
comes round again (_NUM_SLOTS calls later).
"""

from __future__ import annotations

import torch

_NUM_SLOTS = 8
_SLOT_BYTES = 4 << 20
# Measured on 8xH200 (modal/logs/pull_ar_dispatch1.log): the copy-in cancels the gain at 1 MB and below.
_MIN_BYTES = 1 << 20


def _tuning(nbytes: int) -> tuple[int, int]:
    # Measured on 8xH200 (modal/logs/comm_tonight1.log), bitwise equal to the default pull.
    return (8, 8) if nbytes <= (1 << 20) else (4, 4)


class PullAllReduce:
    def __init__(self, *, comm, group_name: str):
        from torch._C._distributed_c10d import _SymmetricMemory

        from sglang.kernels.ops.communication import all_reduce_residual as mod

        mod.register_comm(comm.obj)
        mod._jit_module(comm.world_size)
        # Outside inference mode: an inference tensor rejects the in-place write under graph capture.
        with torch.inference_mode(False):
            region = _SymmetricMemory.empty_strided_p2p(
                (_NUM_SLOTS * _SLOT_BYTES // 2,),
                [1],
                torch.bfloat16,
                torch.device("cuda", torch.cuda.current_device()),
                group_name,
            )
        handle = _SymmetricMemory.rendezvous(region)
        assert handle is not None and handle.multicast_ptr != 0
        self._mod = mod
        self._region = region
        self._mc_base = int(handle.multicast_ptr)
        self._world_size = comm.world_size
        self._next_slot = 0

    def try_all_reduce(self, inp: torch.Tensor, nbytes: int):
        if (
            inp.dtype != torch.bfloat16
            or not inp.is_contiguous()
            or nbytes % 16
            or not _MIN_BYTES < nbytes <= _SLOT_BYTES
        ):
            return None
        slot = self._next_slot
        self._next_slot = (slot + 1) % _NUM_SLOTS
        start = slot * (_SLOT_BYTES // 2)
        x = self._region[start : start + inp.numel()].view(inp.shape)
        x.copy_(inp)
        num_blocks, unroll = _tuning(nbytes)
        return self._mod.all_reduce_pull_res(
            self._world_size,
            x,
            None,
            input_mc_ptr=self._mc_base + slot * _SLOT_BYTES,
            num_blocks=num_blocks,
            unroll=unroll,
        )


def install(tp_group) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    comm = tp_group.ca_comm
    usable = not (
        torch.cuda.get_device_capability()[0] != 9
        or not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
    )
    # Every rank must take the same path: one rank losing multicast at init would otherwise desync the collectives.
    flag = torch.tensor([int(usable)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group)
    if not int(flag.item()):
        return False
    comm.pull_ar = PullAllReduce(comm=comm, group_name=tp_group.cpu_group.group_name)
    return True
