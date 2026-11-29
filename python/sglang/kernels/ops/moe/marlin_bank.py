"""Kernels of the dense grouped-GEMM path over a Marlin NVFP4 weight bank: the gather of
routed rows, the first GEMM's epilogue with the gated SiLU, and the second GEMM's epilogue
with the scatter back to route slots. The bank's expansion to BF16 is a format conversion,
in kernels/ops/quantization/marlin_bank_dequant.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit
from sglang.kernels.ops.quantization.marlin_bank_dequant import (
    build_marlin_bank_dequant,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Rows per program of the gather and the scatter, and their warps.
# Tuned on H200; re-tune when the kernels change.
_MOVE_ROWS = 8
_MOVE_WARPS = 4


@cache_once
def _scale_silu_module() -> Module:
    # The activation kernel's flags, so the arithmetic matches silu_and_mul.
    return load_jit(
        "marlin_bank_scale_silu",
        cuda_files=["moe/marlin_bank_scale_silu.cuh"],
        extra_cuda_cflags=get_activation_cuda_cflags(),
        cuda_wrappers=[("scale_silu", "MarlinBankScaleSilu::run")],
    )


def build_marlin_bank_kernels() -> None:
    """Build the JIT modules, so a long forward does not."""
    build_marlin_bank_dequant()
    _scale_silu_module()


def marlin_bank_scale_silu(
    h_gate: torch.Tensor,
    h_up: torch.Tensor,
    a2: torch.Tensor,
    expert_ids: torch.Tensor,
    scales: torch.Tensor,
    offs: torch.Tensor,
) -> None:
    """a2 = SiLU(bf16(h_gate x s)) x bf16(h_up x s), s = scales[expert_ids], on the rows
    before offs[-1]."""
    _scale_silu_module().scale_silu(h_gate, h_up, a2, expert_ids, scales, offs)


@triton.jit
def _gather_kernel(
    x_ptr,
    order_ptr,
    offs_ptr,
    out_ptr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
):
    # out[row] = x[order[row] // TOPK] for the first offs[E - 1] rows (the local routes, in
    # expert order); the rest untouched.
    n = tl.load(offs_ptr + E - 1)
    cols = tl.arange(0, K)
    for i in range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + i
        if row < n:
            src = tl.load(order_ptr + row) // TOPK
            tl.store(out_ptr + row * K + cols, tl.load(x_ptr + src * K + cols))


def marlin_bank_gather(
    x: torch.Tensor, order: torch.Tensor, offs: torch.Tensor, out: torch.Tensor
) -> None:
    """out[row] = x[order[row] // top_k] on the rows before offs[-1]."""
    _gather_kernel[(triton.cdiv(order.numel(), _MOVE_ROWS),)](
        x,
        order,
        offs,
        out,
        E=offs.numel(),
        TOPK=order.numel() // x.shape[0],
        K=x.shape[1],
        ROWS=_MOVE_ROWS,
        num_warps=_MOVE_WARPS,
    )


@triton.jit
def _scale_scatter_kernel(
    src_ptr,
    order_ptr,
    offs_ptr,
    ids_ptr,
    g_ptr,
    dst_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
):
    # dst[order[row]] = bf16(src[row] x g[ids[row]]) for the first offs[E - 1] rows: the
    # epilogue and the move to the route's slot in one pass.
    n = tl.load(offs_ptr + E - 1)
    cols = tl.arange(0, K)
    for i in range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + i
        if row < n:
            s = tl.load(g_ptr + tl.load(ids_ptr + row))
            dst = tl.load(order_ptr + row)
            x = tl.load(src_ptr + row * K + cols).to(tl.float32)
            tl.store(dst_ptr + dst * K + cols, (x * s).to(tl.bfloat16))


def marlin_bank_scale_scatter(
    src: torch.Tensor,
    order: torch.Tensor,
    offs: torch.Tensor,
    expert_ids: torch.Tensor,
    scales: torch.Tensor,
    dst: torch.Tensor,
) -> None:
    """dst[order[row]] = bf16(src[row] x scales[expert_ids[row]]) on the rows before offs[-1]."""
    _scale_scatter_kernel[(triton.cdiv(order.numel(), _MOVE_ROWS),)](
        src,
        order,
        offs,
        expert_ids,
        scales,
        dst,
        E=offs.numel(),
        K=src.shape[1],
        ROWS=_MOVE_ROWS,
        num_warps=_MOVE_WARPS,
    )
