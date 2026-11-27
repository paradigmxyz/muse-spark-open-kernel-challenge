"""When Marlin's expert-parallel path takes moe_route_align."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from sglang.kernels.ops.moe.moe_route_align import (
    Routing,
    build_route_align_kernels,
    can_route_align,
    route_align,
)
from sglang.srt.environ import envs
from sglang.srt.utils.common import get_device_capability, is_cuda


def use_route_align() -> bool:
    """On by default on SM9x, the only architecture it has been measured on."""
    return (
        envs.SGLANG_OPT_USE_MOE_ROUTE_ALIGN.get()
        and is_cuda()
        and (9, 0) <= get_device_capability() < (10, 0)
    )


def prepare_route_align(expert_map: Optional[torch.Tensor]) -> bool:
    """Whether Marlin's expert-parallel path takes moe_route_align; if so, builds its
    kernels now, before KV sizing and capture, so no request pays a build."""
    if expert_map is None or not use_route_align():
        return False
    build_route_align_kernels()
    return True


def route_align_or_fallback(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    *,
    num_global_experts: int,
    num_local_experts: int,
    block_size: int,
    fallback: Callable[[], Routing],
) -> Routing:
    """route_align where it can serve the call, else ``fallback``."""
    if not can_route_align(
        topk_ids,
        expert_map,
        num_local_experts=num_local_experts,
        block_size=block_size,
    ):
        return fallback()
    return route_align(
        topk_ids,
        expert_map,
        num_global_experts=num_global_experts,
        num_local_experts=num_local_experts,
        block_size=block_size,
    )
