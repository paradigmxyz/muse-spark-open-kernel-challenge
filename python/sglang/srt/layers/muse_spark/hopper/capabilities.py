from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional, Union

import torch


@dataclass(frozen=True)
class HopperKernelCapability:
    device_index: Optional[int]
    compute_capability: tuple[int, int]
    supported: bool


def current_hopper_capability(
    device: Optional[Union[int, torch.device]] = None,
) -> HopperKernelCapability:
    try:
        if not torch.cuda.is_available() or torch.version.cuda is None:
            raise RuntimeError("CUDA is unavailable")
        if device is None:
            index = torch.cuda.current_device()
        elif isinstance(device, torch.device):
            if device.type != "cuda":
                raise RuntimeError("device is not CUDA")
            index = (
                torch.cuda.current_device() if device.index is None else device.index
            )
        else:
            index = int(device)
        capability = tuple(torch.cuda.get_device_capability(index))
        device_index = index
    except Exception:
        return HopperKernelCapability(None, (0, 0), False)
    major, minor = capability
    return HopperKernelCapability(
        device_index=device_index,
        compute_capability=(major, minor),
        supported=(major, minor) == (9, 0),
    )


def require_hopper_kernels(name: str) -> None:
    capability = current_hopper_capability()
    if not capability.supported:
        raise RuntimeError(
            f"{name} requires CUDA SM90; got {capability.compute_capability}"
        )


@functools.cache
def _on_hopper() -> bool:
    return current_hopper_capability().supported
