# Modified by EdDiboi, 2026-11-05: new file. Hopper wgmma grouped W4A16 MoE over
# Marlin's NVFP4 expert layout.
"""Prefill-size routed experts on SM90 that read Marlin's NVFP4 weights in place.

``moe_wna16_marlin_gemm`` + ``silu_and_mul`` + ``moe_wna16_marlin_gemm`` with the same
operand values and BF16 rounding points (only the FP32 summation order differs), as two
persistent warp-specialized wgmma kernels. The caller supplies the
``moe_align_block_size`` outputs at :func:`block_size_for`'s block size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_BLOCK_SIZES = (32, 64)
# Align blocks per token tile; must match kMaxBlocksPerTile in the .cuh.
_MAX_BLOCKS_PER_TILE = 4
# Routes per expert from which 64-row blocks (tiles up to 256 routes) pay off; an
# estimate from the instruction count per weight stage, to be tuned on hardware.
_U64_MIN_ROUTES_PER_EXPERT = 128


@cache_once
def _jit_nvfp4_marlin_wgmma_moe_module(block_size: int) -> Module:
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"unsupported block size {block_size}")
    args = make_cpp_args(block_size)
    return load_jit(
        "nvfp4_marlin_wgmma_moe",
        *args,
        cuda_files=["moe/nvfp4_marlin_wgmma_moe.cuh"],
        cuda_wrappers=[("run", f"NvFp4MarlinWgmmaMoe<{args}>::run")],
    )


def build_modules() -> None:
    """Compile every block-size module now (call before CUDA graph capture)."""
    for block_size in SUPPORTED_BLOCK_SIZES:
        _jit_nvfp4_marlin_wgmma_moe_module(block_size)


def block_size_for(routes_per_expert: float) -> int:
    """The align block size (token rows per block) the engine wants for this load."""
    return 64 if routes_per_expert >= _U64_MIN_ROUTES_PER_EXPERT else 32


def is_supported(
    *,
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
) -> bool:
    """Shape and device gate: SM90 (sm_90a wgmma), BF16, H % 128 == 0, I % 64 == 0."""
    if device.type != "cuda" or dtype != torch.bfloat16 or torch.version.hip:
        return False
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return hidden_size % 128 == 0 and intermediate_size % 64 == 0


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def scratch_rows(num_routes: int, num_local_experts: int, block_size: int) -> int:
    """Bound on the compact rows of local align blocks (all routes local, all experts padded)."""
    rows = num_routes + num_local_experts * (block_size - 1)
    return (rows + block_size - 1) // block_size * block_size


@debug_kernel_api
def nvfp4_marlin_wgmma_moe(
    hidden_states: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    top_k: int,
    block_size: int,
) -> torch.Tensor:
    """Gated-SiLU expert outputs ``[tokens * top_k, hidden]`` BF16 for the local routes.

    Weights are the Marlin NVFP4 tensors after ``prepare_moe_nvfp4_layer_for_marlin``:
    ``w13`` int32 ``[E, H/16, 4I]`` (gate rows first), ``w13_scale`` ``[E, H/16, 2I]``,
    ``w2`` int32 ``[E, I/16, 2H]``, ``w2_scale`` ``[E, I/16, H]``, global scales BF16
    ``[E]`` (the processed ``gs * 2^119``; one per expert, applied to both GEMM1 halves
    as Marlin does).
    Rows of non-local or padding routes are left unwritten. No host synchronization.
    """
    num_tokens, hidden = hidden_states.shape
    num_experts = w13.shape[0]
    inter = w13_scale.shape[2] // 2
    routes = num_tokens * top_k
    cap_rows = scratch_rows(routes, num_experts, block_size)
    max_blocks = expert_ids.shape[0]
    device = hidden_states.device

    # X_t (act) is dead once GEMM1 has run, so the output reuses its memory. The kernels
    # need only 16 B alignment of these buffers (the caching allocator gives 512 B).
    act = torch.empty(cap_rows * hidden * 2, dtype=torch.uint8, device=device)
    inter_t = torch.empty(cap_rows * inter * 2, dtype=torch.uint8, device=device)
    out = act[: routes * hidden * 2].view(torch.bfloat16).view(routes, hidden)
    tiles = torch.empty((max_blocks, 4), dtype=torch.int32, device=device)
    ntiles = torch.empty((1,), dtype=torch.int32, device=device)
    blk_lrow = torch.empty((max_blocks,), dtype=torch.int32, device=device)

    module = _jit_nvfp4_marlin_wgmma_moe_module(block_size)
    module.run(
        hidden_states,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        w13,
        w13_scale.view(torch.uint8),
        w13_global_scale,
        w2,
        w2_scale.view(torch.uint8),
        w2_global_scale,
        tiles,
        ntiles,
        blk_lrow,
        act,
        inter_t,
        out,
        top_k,
        cap_rows,
        _num_sms(
            device.index if device.index is not None else torch.cuda.current_device()
        ),
    )
    return out


__all__ = [
    "SUPPORTED_BLOCK_SIZES",
    "block_size_for",
    "build_modules",
    "is_supported",
    "nvfp4_marlin_wgmma_moe",
    "scratch_rows",
]
