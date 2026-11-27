from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

_MAX_WORLD = 32
_PEER_ACCESS: dict[int, bool] = {}


def peer_access(*, cpu_group: ProcessGroup, device: torch.device, user: str) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        can_use_custom_all_reduce_with_nvlink,
    )

    key = id(cpu_group)
    if key not in _PEER_ACCESS:
        nvlink = can_use_custom_all_reduce_with_nvlink(cpu_group, device, list(range(2, _MAX_WORLD + 1)), user)
        agreed = torch.tensor([1 if nvlink is True else 0], dtype=torch.int32)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=cpu_group)
        _PEER_ACCESS[key] = bool(agreed.item())
    return _PEER_ACCESS[key]


_MANAGER = None
_USERS = 0


def release_peer_maps() -> None:
    global _MANAGER, _USERS
    if _MANAGER is None:
        return
    _USERS -= 1
    if _USERS == 0:
        _MANAGER.destroy()
        _MANAGER = None


def close_peer_maps(owner: object) -> None:
    if owner._mapped:
        owner._mapped = False
        release_peer_maps()


def map_peer_tensors(
    tensors: Sequence[torch.Tensor], *, cpu_group: ProcessGroup, problem: Optional[str]
) -> tuple[Optional[list[list[int]]], Optional[str]]:
    global _MANAGER, _USERS
    from sglang.kernels.ops.communication.all_reduce import IPCManager
    from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

    world, rank = cpu_group.size(), cpu_group.rank()
    ptrs = [t.data_ptr() for t in tensors]
    handles = problem
    try:
        if handles is None and any(is_vmm_pointer(p) for p in ptrs):
            handles = "the tensors have no cudaIpc handle (VMM memory)"
        if _MANAGER is None:
            _MANAGER = IPCManager()
        if handles is None:
            handles = [(list(h), int(o)) for h, o in _MANAGER.batch_get_handles(ptrs)]
    except Exception as e:
        handles = f"a local IPC step failed: {e!r}"
    if _MANAGER is not None:
        _USERS += 1
    manager = _MANAGER
    gathered: list = [None] * world
    dist.all_gather_object(gathered, handles, group=cpu_group)
    problems = [h for h in gathered if isinstance(h, str)]
    if problems:
        release_peer_maps()
        return None, f"a rank cannot take part: {problems[0]}"
    try:
        peer = [ptrs if r == rank else list(manager.batch_open_handles(remote)) for r, remote in enumerate(gathered)]
    except Exception:
        peer = None
    mapped: list = [None] * world
    dist.all_gather_object(mapped, peer is not None, group=cpu_group)
    if not all(mapped):
        release_peer_maps()
        return None, "a rank could not map its peers' tensors"
    return peer, None
