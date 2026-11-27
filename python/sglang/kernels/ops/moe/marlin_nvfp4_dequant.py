"""Expand Marlin-packed NVFP4 expert weights into dense BF16 matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The dense expert path of large prefill batches (layers/muse_spark/muse_spark_fp4_moe.py)
# works in one BF16 workspace per device: the expanded gate/up and down weights of a
# group of experts, then the inputs, GEMM results and activations of a block of rows.
# Reserving it while the model loads lets the KV pool be sized around it, so prefill
# batches never grow the CUDA caching allocator and the memory peak stays put.
DENSE_EXPERTS_PER_EXPANSION = 4
DENSE_BLOCK_ROWS = 8192
_DENSE_WORKSPACES: Dict[torch.device, torch.Tensor] = {}


def dense_prefill_workspace_numel(size_k: int, size_n: int) -> int:
    """Elements for experts of hidden size ``size_k`` and intermediate size ``size_n``:
    [G, 2N, K] and [G, K, N] weights, then rows x ([K] inputs, max(2N, K) GEMM results
    (the gate/up results, later the down results) and [N] activations)."""
    weights = DENSE_EXPERTS_PER_EXPANSION * 3 * size_n * size_k
    rows = DENSE_BLOCK_ROWS * (size_k + max(2 * size_n, size_k) + size_n)
    return weights + rows


def dense_prefill_workspace(device: torch.device, size_k: int, size_n: int) -> torch.Tensor:
    """The device's flat BF16 workspace, allocated on first use (call this while the
    model loads to reserve it before the KV pool is sized)."""
    numel = dense_prefill_workspace_numel(size_k, size_n)
    workspace = _DENSE_WORKSPACES.get(device)
    if workspace is None or workspace.numel() < numel:
        workspace = torch.empty(numel, dtype=torch.bfloat16, device=device)
        _DENSE_WORKSPACES[device] = workspace
    return workspace


@cache_once
def _jit_marlin_nvfp4_dequant_module(rot_layout: bool, fast_scales: bool) -> Module:
    args = make_cpp_args(rot_layout, fast_scales)
    return load_jit(
        "marlin_nvfp4_dequant",
        *args,
        cuda_files=["moe/marlin_nvfp4_dequant.cuh"],
        cuda_wrappers=[("run", f"MarlinNvfp4DequantKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_dense_epilogue_module() -> Module:
    # The SiLU must round like the activation kernel's, so same build flags.
    return load_jit(
        "marlin_nvfp4_dense_epilogue",
        cuda_files=["moe/marlin_nvfp4_dense_epilogue.cuh"],
        cuda_wrappers=[
            ("scaled_silu_and_mul", "DenseEpilogueKernel::scaled_silu_and_mul"),
            ("scaled_scatter", "DenseEpilogueKernel::scaled_scatter"),
        ],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def warm_up_dense_expert_kernels(*, rot_layout: bool, fast_scales: bool) -> None:
    """Build (or load) the dense expert path's kernels ahead of their first use."""
    _jit_marlin_nvfp4_dequant_module(rot_layout, fast_scales)
    _jit_dense_epilogue_module()


def dense_scaled_silu_and_mul(
    gate_up: torch.Tensor,
    out: torch.Tensor,
    global_scales: torch.Tensor,
    row_experts: torch.Tensor,
) -> torch.Tensor:
    """Marlin's GEMM1 epilogue (BF16 result times the expert's BF16 global
    scale) fused with SiLU-and-mul as ``silu_and_mul`` computes it."""
    _jit_dense_epilogue_module().scaled_silu_and_mul(
        gate_up, out, global_scales, row_experts
    )
    return out


def dense_scaled_scatter(
    down: torch.Tensor,
    out: torch.Tensor,
    global_scales: torch.Tensor,
    row_experts: torch.Tensor,
    out_rows: torch.Tensor,
) -> torch.Tensor:
    """Marlin's GEMM2 epilogue, writing row ``r`` to ``out[out_rows[r]]``."""
    _jit_dense_epilogue_module().scaled_scatter(
        down, out, global_scales, row_experts, out_rows
    )
    return out


def marlin_nvfp4_dequant(
    weight: torch.Tensor,
    scales: torch.Tensor,
    experts: torch.Tensor,
    out: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    rot_layout: bool = False,
    fast_scales: bool = False,
) -> torch.Tensor:
    """Write the BF16 weights Marlin multiplies for each expert in ``experts``.

    ``weight`` is the Marlin-packed E2M1 tensor ``[E, K/16, 2N]`` (int32) and
    ``scales`` the processed FP8 group scales ``[E, K/16, N]`` of a layer;
    ``rot_layout`` and ``fast_scales`` say how they were rearranged at load.
    ``out[i]`` (``[N, K]``, row-major BF16) receives expert ``experts[i]``
    without its global scale, i.e. exactly the values Marlin feeds its MMAs,
    so ``bf16(x @ out[i].T) * global_scale`` reproduces Marlin's output up to
    the order of the FP32 additions.
    """
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("marlin_nvfp4_dequant writes a contiguous bfloat16 tensor")
    _jit_marlin_nvfp4_dequant_module(rot_layout, fast_scales).run(
        weight,
        scales.view(torch.int32),
        experts,
        out.view(torch.int32),
        size_k,
        size_n,
    )
    return out
