"""Fused NVFP4 W4A16 MoE expert GEMMs (GEMM1, SwiGLU, GEMM2 in one launch) for small batches, SM90.

Reads job-major experts (``nvfp4_moe_job_major``: Marlin's tensors re-packed in place, no extra weight memory) at
the Marlin path's rounding points (see ``csrc/moe/nvfp4_marlin_moe_fused.cuh``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Largest batch (tokens) the fused kernel takes.
MAX_TOKENS = 256
_NUM_COUNTERS = 1024


_CONFIG = (16, 32, 3)  # tokens per tile, 16-k rows per ring stage, ring slots
_BOX_TOKENS = 16  # the kernel's kBoxTokens: above it x is first gathered into tile order (the xs workspace)


@cache_once
def _module(tile_m: int, stage_rows: int, slots: int) -> Module:
    return load_jit(
        "nvfp4_marlin_moe_fused",
        str(tile_m),
        str(stage_rows),
        str(slots),
        cuda_files=["moe/nvfp4_marlin_moe_fused.cuh"],
        cuda_wrappers=[("run", f"nvfp4_marlin_moe_fused<{tile_m}, {stage_rows}, {slots}>")],
    )


_COUNTERS: dict[int, torch.Tensor] = {}


def _counters(device: torch.device) -> torch.Tensor:
    """Per-device scratch counters (the kernel's job queue); the kernel leaves them zeroed after every launch.

    One buffer per device assumes that device's fused launches run one at a time, as the MoE layers of one model do
    on the forward stream. Two launches at once (a second stream or model instance) would share the queue, and a
    launch that is aborted leaves it dirty.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _COUNTERS.get(index)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("nvfp4_marlin_moe_fused: call prepare() before CUDA graph capture")
        buf = torch.zeros(_NUM_COUNTERS, dtype=torch.int32, device=device)
        _COUNTERS[index] = buf
    return buf


def supported(num_tokens: int, top_k: int, hidden: int, inter: int, num_local_experts: int) -> bool:
    """Shape conditions of the fused path (the caller checks for an SM90 device and job-major NVFP4 weights)."""
    return (
        0 <= num_tokens <= MAX_TOKENS
        and num_tokens * top_k <= 4096
        and num_local_experts <= 64
        and hidden % (16 * _CONFIG[1]) == 0
        and inter % (32 * _CONFIG[1]) == 0
    )


def prepare(device: torch.device) -> None:
    """Allocate the per-device counters (outside CUDA graph capture)."""
    _counters(device)


def nvfp4_marlin_moe_fused(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Expert outputs y [M, top_k, H] bf16 of this rank's routes for a small batch, in one launch.

    x: [M, H] bf16 (after the pre-expert norm). topk_ids: [M, top_k] local expert slots (the layer's global ->
    local table applied; -1 = another rank's expert: its row of y is left undefined, as in the Marlin path).
    w13/... and w2/...: the job-major NVFP4 tensors of the E local slots (gate|up global scale collapsed to the
    gate column, as on the Marlin path). y[t, k] = bf16(bf16(silu_and_mul(bf16(bf16(x[t] @ W13^T) * gs13)) @ W2^T) * gs2).
    """
    num_tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    num_routes = num_tokens * top_k
    y = torch.empty((num_routes, hidden), dtype=x.dtype, device=x.device)
    if num_tokens:
        h = torch.empty((num_routes + 8, w2.shape[1] * 16), dtype=x.dtype, device=x.device)  # + 8: whole 8-row boxes
        xs = torch.empty((num_routes + 8, hidden), dtype=x.dtype, device=x.device) if num_tokens > _BOX_TOKENS else x
        _module(*_CONFIG).run(
            x.contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            w13,
            w13_scale.view(torch.uint8),
            w13_global_scale,
            w2,
            w2_scale.view(torch.uint8),
            w2_global_scale,
            xs,
            h,
            y,
            _counters(x.device),
        )
    return y.view(num_tokens, top_k, hidden)


__all__ = ["MAX_TOKENS", "nvfp4_marlin_moe_fused", "prepare", "supported"]
