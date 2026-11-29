"""Load-time mapping of peers' expert weights for ``muse_spark_expert_pull``.

Each rank exports CUDA IPC handles of its NVFP4 expert weights and maps its
peers'. The ranks decide together, so a failure anywhere (export, mapping, peer
access, a probe checksum) leaves every rank without replicas, with a warning.
A pull only reads peer memory: no handshake, so a dead peer adds no hang.
"""

from __future__ import annotations

import ctypes
import logging
import os
import socket
from typing import List, Optional, Sequence

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_WEIGHTS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
# Words of each peer tensor read back by the probe (int32 words).
_PROBE_WORDS = 1 << 16
# Mapped bases per (peer rank, handle), kept for the process lifetime.
_OPENED: dict = {}


def _allocation_base(ptr: int) -> tuple[int, int]:
    from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver

    drv = _get_cuda_driver()
    err, base, size = drv.cuMemGetAddressRange(ptr)
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemGetAddressRange: {err}")
    return int(base), int(size)


def _probe_sum(t: torch.Tensor, words: int) -> int:
    data = t.detach().reshape(-1).view(torch.uint8)
    data = data[: (data.numel() // 4) * 4].view(torch.int32)[:words]
    return int(data.to(torch.int64).sum().item())


def _export_tensor(lib, t) -> tuple:
    assert t.is_cuda and t.is_contiguous()
    base, size = _allocation_base(t.data_ptr())
    handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base))
    words = min(t.numel() * t.element_size() // 4, _PROBE_WORDS)
    return (bytes(handle), base, t.data_ptr() - base, _probe_sum(t, words), words)


def _export(layers) -> list:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    lib = CudaRTLibrary()
    out = []
    for experts in layers:
        row = []
        for name in _WEIGHTS:
            row.append(_export_tensor(lib, getattr(experts, name)))
        gs = [experts.w13_weight_scale_2, experts.w2_weight_scale_2]
        # The plan kernel reads them as flat vectors.
        assert all(g.dtype == torch.bfloat16 and g.numel() == experts.num_local_experts and g.is_contiguous()
                   for g in gs)
        row.append([g.detach().reshape(-1).view(torch.int16).tolist() for g in gs])
        out.append(row)
    return out


def _open(peer: int, handle: bytes, base: int) -> int:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
        cudaIpcMemHandle_t,
    )

    key = (peer, handle)
    if key not in _OPENED:
        h = cudaIpcMemHandle_t()
        ctypes.memmove(ctypes.addressof(h), handle, ctypes.sizeof(h))
        _OPENED[key] = CudaRTLibrary().cudaIpcOpenMemHandle(h).value
    return _OPENED[key]


def bind_expert_pull(
    layers: Sequence, *, able: bool, enabled: Optional[torch.Tensor], group, rank: int, world: int,
    replicas: int, slots_per_rank: int,
) -> bool:
    """Map peers' weights and give each layer an ``ExpertPullPlan`` (collective;
    whatever can fail runs before the last gather). A rebind updates the plans
    in place; on failure they stay, ``enabled`` at 0. Returns whether it is on."""
    from sglang.kernels.ops.moe.muse_spark_expert_pull import ExpertPullPlan, peer_checksum

    mine, error, physical = None, None, None
    device = torch.device("cuda", torch.cuda.current_device())
    if not (able and layers and enabled is not None):
        error = "layout or buffers not available on this rank"
    else:
        try:
            device = layers[0].w13_weight.device
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            physical = int(visible.split(",")[device.index]) if visible else device.index
            mine = _export(layers)
        except Exception as exc:  # noqa: BLE001 - never fail a boot
            error = f"export: {type(exc).__name__}: {exc}"
    gathered: List[Optional[tuple]] = [None] * world
    dist.all_gather_object(
        gathered, (mine, error, device.index, socket.gethostname(), physical), group=group
    )
    ok = all(g is not None and g[0] is not None and g[1] is None for g in gathered)
    ok = ok and len({len(g[0]) for g in gathered}) == 1
    if ok and len({g[3] for g in gathered}) != 1:
        # Ranks on several hosts: declined before any IPC handle is opened.
        ok, gathered[0] = False, (None, "ranks on more than one host", None, None, None)
    built, local_error = [], None
    if ok:
        try:
            from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
                is_full_nvlink,
            )

            # One NVLink hop between every pair (over PCIe a pull costs more).
            if not is_full_nvlink([g[4] for g in gathered], world):
                raise RuntimeError("the group's GPUs are not fully connected by NVLink")
            for r in range(world):
                if r != rank and not torch.cuda.can_device_access_peer(device.index, gathered[r][2]):
                    raise RuntimeError(f"no peer access to rank {r}'s GPU {gathered[r][2]}")
            local = layers[0].num_local_experts
            for li, experts in enumerate(layers):
                tab = torch.zeros((world, 4), dtype=torch.int64)
                for r in range(world):
                    for k, name in enumerate(_WEIGHTS):
                        handle, base, offset, checksum, words = gathered[r][0][li][k]
                        t = getattr(experts, name)
                        addr = t.data_ptr() if r == rank else _open(r, handle, base) + offset
                        if r != rank and li in (0, len(layers) - 1):
                            got = peer_checksum(addr, words, device)
                            if got != checksum:
                                raise RuntimeError(f"probe of rank {r} layer {li} tensor {k}: "
                                                   f"{got} != {checksum}")
                        tab[r, k] = addr
                gs = [
                    torch.tensor(sum((gathered[r][0][li][4][m] for r in range(world)), []),
                                 dtype=torch.int16).view(torch.bfloat16).to(device)
                    for m in (0, 1)
                ]
                plan = experts._pull
                if plan is None:
                    plan = ExpertPullPlan(
                        num_experts=local * world, ep_size=world, rank=rank,
                        replicas=replicas, slots_per_rank=slots_per_rank,
                        src_table=tab.to(device), gs13_all=gs[0], gs2_all=gs[1], enabled=enabled,
                    )
                else:
                    plan.rebind(tab.to(device), gs[0], gs[1])
                built.append(plan)
            torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            local_error = f"map: {type(exc).__name__}: {exc}"
    results: List[Optional[str]] = [None] * world
    dist.all_gather_object(results, local_error if ok else "export failed", group=group)
    if not ok or any(r is not None for r in results):
        if enabled is not None:
            enabled.zero_()
        reasons = [g[1] for g in gathered if g is not None and g[1]] + [r for r in results if r]
        logger.warning(
            "Per-forward expert replicas off (rank %d): %s",
            rank, reasons[0] if reasons else "unknown",
        )
        return False
    for experts, plan in zip(layers, built):
        experts._pull = plan
    enabled.fill_(1)
    logger.info(
        "Per-forward expert replicas on (rank %d): up to %d per layer, %d slot(s) per "
        "rank, %d layers, %d peer allocations mapped",
        rank, replicas, slots_per_rank, len(layers), len(_OPENED),
    )
    return True

