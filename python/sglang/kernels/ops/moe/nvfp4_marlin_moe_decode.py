"""SM90 gated NVFP4 MoE below the wgmma threshold on r1 Marlin codes: decode and mid kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# nvfp4_moe_decode:: constants of the .cuh.
_WARPS = 8
_MAX_LOCAL_EXPERTS = 256
_MAX_CHUNKS = 511
_CHUNK_ROWS = 16
# The mid kernel's chunks: each weight is decoded once for up to this many routes.
_MID_CHUNK_ROWS = 32
_TILE_N = 64
# Unit indices are 16 bits (kNoUnit = 0xFFFF).
_MAX_UNITS = 0xFFFF
# H200: 3 stages of 4 k16 steps beat 4x4 and 5-6x2.
_STEPS = 4
_MAX_STAGES = 3


# One build for every SM90 device: two CTAs' rings fit its 228 KB of smem per SM.
@cache_once
def _jit_module(hidden_size: int, intermediate_size: int) -> Module:
    args = make_cpp_args(hidden_size, intermediate_size, _MAX_STAGES, _STEPS)
    return load_jit(
        "nvfp4_marlin_moe_decode",
        *args,
        cuda_files=["moe/nvfp4_marlin_moe_decode.cuh"],
        cuda_wrappers=[
            (n, f"Nvfp4MarlinMoeDecode<{args}>::{n}")
            for n in ("plan", "run", "workspace_size")
        ],
    )


def build_nvfp4_marlin_moe_decode(*, hidden_size: int, intermediate_size: int) -> None:
    """Compile the kernels ahead of CUDA graph capture."""
    _jit_module(hidden_size, intermediate_size)


def nvfp4_marlin_moe_decode_supported(
    *, hidden_size: int, intermediate_size: int, num_local_experts: int
) -> bool:
    """Whether a gated NVFP4 Marlin layer of this shape can run here (SM90 only)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    # Whole stage pairs per warp, and units of at least _MAX_STAGES + 2 stages.
    gate_up_stages = hidden_size // (16 * _WARPS // 2 * _STEPS)
    down_stages = intermediate_size // (16 * _WARPS * _STEPS)
    tiles = (hidden_size + intermediate_size) // _TILE_N
    return (
        hidden_size % (16 * _WARPS // 2 * _STEPS * 2) == 0
        and intermediate_size % (16 * _WARPS * _STEPS * 2) == 0
        and min(gate_up_stages, down_stages) >= _MAX_STAGES + 2
        and _MAX_CHUNKS * tiles < _MAX_UNITS
        and 0 < num_local_experts <= _MAX_LOCAL_EXPERTS
    )


def nvfp4_marlin_moe_decode_max_routes(
    num_local_experts: int, *, mid: bool = False
) -> int:
    """Largest ``num_tokens * top_k`` the plan supports."""
    return (_MAX_CHUNKS - 1 - num_local_experts) * (
        _MID_CHUNK_ROWS if mid else _CHUNK_ROWS
    )


def nvfp4_marlin_moe_decode_plan(
    local_topk_ids: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    mid: bool = False,
    load: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Workspace for one run over local routes (-1: other rank); ``load`` counts routes."""
    module = _jit_module(hidden_size, intermediate_size)
    size = module.workspace_size(local_topk_ids.numel(), num_local_experts, mid)
    workspace = torch.empty(size, dtype=torch.int32, device=local_topk_ids.device)
    module.plan(local_topk_ids, workspace, num_local_experts, mid, load)
    return workspace


def nvfp4_marlin_moe_decode(
    hidden_states: torch.Tensor,
    plan: torch.Tensor,
    top_k: int,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    mid: bool = False,
) -> torch.Tensor:
    """Expert outputs ``[T, top_k, hidden]`` BF16; other ranks' slots stay unwritten."""
    num_tokens, hidden_size = hidden_states.shape
    num_routes = num_tokens * top_k
    intermediate_size = w2.shape[1] * 16
    intermediate = hidden_states.new_empty((num_routes, intermediate_size))
    out = hidden_states.new_empty((num_routes, hidden_size))
    _jit_module(hidden_size, intermediate_size).run(
        hidden_states, plan, w13, w13_scale.view(torch.uint8), w13_global_scale,
        w2, w2_scale.view(torch.uint8), w2_global_scale, intermediate, out, top_k, mid,
    )  # fmt: skip
    return out.view(num_tokens, top_k, hidden_size)
