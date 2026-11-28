"""SM90 NVFP4 W4A16 expert GEMM (CUDA JIT)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
    parallel_compile,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SOURCE = "moe/nvfp4_w4a16_moe_sm90.cuh"

BLOCK_TOKENS = 128
WIDE_BLOCK_TOKENS = 176
SLAB_ROWS = 256
STAGE_K = 64
_UNIT_GROUP = 1


@cache_once
def _gemm_module(
    route_layout: bool, swiglu: bool, variable_width: bool, tile: int = BLOCK_TOKENS
) -> Module:
    args = make_cpp_args(
        route_layout,
        swiglu,
        variable_width,
        is_arch_support_pdl(),
        *(() if tile == BLOCK_TOKENS else (tile,)),
    )
    return load_jit(
        "nvfp4_w4a16_moe_gemm_sm90",
        *args,
        cuda_files=[_SOURCE],
        cuda_wrappers=[("run", f"Nvfp4MoeGemmSm90<{args}>::run")],
    )


@cache_once
def _gather_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "nvfp4_w4a16_moe_gather_sm90",
        *args,
        cuda_files=[_SOURCE],
        cuda_wrappers=[("run", f"Nvfp4MoeGather<{args}>::run")],
    )


@cache_once
def prebuild_nvfp4_moe_modules() -> None:
    parallel_compile(
        [_gather_module]
        + [
            functools.partial(_gemm_module, route_layout, swiglu, width, tile)
            for route_layout, swiglu in ((False, True), (True, False))
            for width, tile in (
                (False, BLOCK_TOKENS),
                (True, BLOCK_TOKENS),
                (False, WIDE_BLOCK_TOKENS),
            )
        ]
    )


@cache_once
def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _new_split_k_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    sm_count = _sm_count(device)
    partials = torch.empty(sm_count * 256 * 128, dtype=torch.float32, device=device)
    counters = torch.zeros(sm_count, dtype=torch.int32, device=device)
    return partials, counters


_STREAM_WORKSPACES: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def split_k_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.cuda.is_current_stream_capturing():
        return _new_split_k_workspace(device)
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    workspace = _STREAM_WORKSPACES.get(key)
    if workspace is None:
        workspace = _STREAM_WORKSPACES[key] = _new_split_k_workspace(device)
    return workspace


def nvfp4_moe_gather(
    x: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
) -> None:
    _gather_module().run(x, sorted_ids, num_tokens_post_padded, out, top_k)


def nvfp4_moe_gemm(
    x_sorted: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    out: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    *,
    route_layout: bool,
    swiglu: bool,
    variable_width: bool,
    num_routes: int,
    tile: int = BLOCK_TOKENS,
) -> None:
    _gemm_module(route_layout, swiglu, variable_width, tile).run(
        x_sorted,
        weight,
        weight_scale,
        global_scale,
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        out,
        partials,
        counters,
        num_routes,
        _UNIT_GROUP,
    )
