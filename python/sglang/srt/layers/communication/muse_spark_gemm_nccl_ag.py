"""Column-parallel bf16 GEMM + NCCL all-gather for a replicated projection at prefill M.

``out = x @ weight.T`` where ``x`` is identical on every TP rank and every rank
needs the full result. Each rank runs the bf16 GEMM dispatcher on its contiguous
``N / world`` row block of the weight, then the TP group's all-gather assembles
the column blocks. Needs no workspace, so it carries the rows the multicast
gather in ``muse_spark_gemm_ag`` cannot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# Measured on 4xH200 TP4 for the 8192->4096 pooler (eager, slowest rank): slice GEMM,
# all-gather and re-layout take 0.27 ms vs 0.37 ms for the full GEMM at 4,096 rows
# and 0.90 vs 1.44 ms at 16,384; they save 0.02 ms at 2,048 rows and lose at 512.
MIN_TOKENS = 4096


def gemm_nccl_ag_supported(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    return (
        group.world_size >= 2
        and x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and x.shape[0] >= MIN_TOKENS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.shape[0] % group.world_size == 0
    )


def gemm_nccl_ag(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T``; ``weight`` is the FULL replicated [N, K].

    Every output element is still one dispatcher GEMM over the full K, so the
    result equals the replicated GEMM when the slice picks the same kernel
    (bitwise on 4xH200 at 512-16,384 rows).
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // group.world_size
    start = group.rank_in_group * n_local
    local = bf16_gemm_dispatch(x, weight[start : start + n_local], None)
    # NCCL gathers rank-major [world * M, N / world]; dim=-1 re-lays it as
    # [M, N] with rank r's block in columns r * N / world, in one copy.
    return group.all_gather(local, dim=-1)
