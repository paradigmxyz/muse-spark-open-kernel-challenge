"""CUDA JIT 8-warp parallel-slot post-expert RMSNorm + weighted sum."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(hidden: int, topk: int, weight_first: bool) -> Module:
    args = make_cpp_args(hidden, topk, weight_first, is_arch_support_pdl())
    return load_jit(
        "muse_spark_post_expert_finalize",
        *args,
        cuda_files=["muse_spark/post_expert_finalize.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"fused_muse_spark_post_expert_finalize<{args}>",
            )
        ],
        extra_cuda_cflags=["-O3"],
    )


def post_expert_finalize_jit_eligible(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    apply_norm: bool,
    round_product: bool,
    slot_expert_ids: Optional[torch.Tensor],
) -> bool:
    if (
        not expert_output.is_cuda
        or expert_output.dtype != torch.bfloat16
        or not apply_norm
        or round_product
        or norm_weight is None
        or norm_weight.dtype != torch.bfloat16
    ):
        return False
    if expert_output.dim() != 3 or norm_weight.dim() != 1:
        return False
    _, topk, hidden = expert_output.shape
    if topk != 8 or hidden not in (2048, 4096) or norm_weight.shape[0] != hidden:
        return False
    dev = expert_output.device
    if norm_weight.device != dev or topk_scores.device != dev:
        return False
    if topk_scores.shape != (expert_output.shape[0], topk):
        return False
    if slot_expert_ids is not None and (
        slot_expert_ids.device != dev
        or slot_expert_ids.shape != (expert_output.shape[0], topk)
    ):
        return False
    if expert_output.data_ptr() % 16 != 0 or norm_weight.data_ptr() % 16 != 0:
        return False
    return True


def fused_post_expert_norm_weighted_sum_jit(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-8,
    weight_first: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    scores_f32 = (
        topk_scores.contiguous()
        if topk_scores.dtype == torch.float32
        else topk_scores.float().contiguous()
    )
    ids_i32 = None
    if slot_expert_ids is not None:
        ids_i32 = (
            slot_expert_ids.contiguous()
            if slot_expert_ids.dtype == torch.int32
            else slot_expert_ids.to(torch.int32).contiguous()
        )
    _jit_module(hidden, topk, weight_first).run(
        x,
        norm_weight.contiguous(),
        scores_f32,
        ids_i32,
        out,
        float(eps),
    )
    return out
