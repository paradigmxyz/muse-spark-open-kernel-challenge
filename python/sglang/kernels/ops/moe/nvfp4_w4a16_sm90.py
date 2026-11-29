# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SGLang contributors.
# Adapted from SGLang PR #50801, revision bafb3d0b946aaccbf67cd7e39277652013cd2b60.
"""Grouped NVFP4 W4A16 routed-expert GEMMs for Hopper (sm_90a).

Weights come from ``sglang.kernels.ops.quantization.nvfp4_sm90_repack``; the kernels are in
``jit/csrc/moe/nvfp4_w4a16_sm90.cuh``. The route plan is computed on the device, so a call captures in a CUDA graph
and replays with any routing. The decode multiplies one E2M1 code pair with a single IMAD, a trick from onnxruntime's
FP4 MoE GEMV (moe_gemv_fp4.cu, Copyright (c) Microsoft Corporation, MIT License).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.wgmma_rs_hazard import (
    CHECK_VERSION,
    require_no_rs_wgmma_hazard,
)
from sglang.kernels.ops.quantization.nvfp4_sm90_repack import Nvfp4Sm90Experts

if TYPE_CHECKING:
    from tvm_ffi.module import Module

@cache_once
def _module() -> Module:
    return load_jit(
        "nvfp4_w4a16_sm90_masked_routes",
        f"rs-check-{CHECK_VERSION}",
        cuda_files=["moe/nvfp4_w4a16_sm90.cuh"],
        cuda_wrappers=[("run", "nvfp4_w4a16_sm90::run")],
        post_build=require_no_rs_wgmma_hazard,
    )


@cache_once
def nvfp4_w4a16_sm90_unavailable_reason(
    hidden_size: int, intermediate_size: int, num_experts: int
) -> str:
    """Why this process cannot run these experts on the Hopper kernel; empty when it can.

    Callers ask before they allocate weights in the packed layout. The kernel is compiled on first use, so a
    toolchain that cannot build it, or whose build fails the wgmma register check, is found here and the caller
    selects another runner instead of failing in its first forward.
    """
    if (
        hidden_size < 256
        or hidden_size % 256
        or intermediate_size < 128
        or intermediate_size % 128
    ):
        return (
            f"hidden size {hidden_size} is not a multiple of 256 or intermediate size "
            f"{intermediate_size} is not a multiple of 128"
        )
    if not 1 <= num_experts <= 1024:
        return f"{num_experts} local experts is outside 1 to 1024"
    try:
        _module()
    except Exception as e:  # a compile error, a failed post-build check, a missing tool
        return f"the kernel did not build ({type(e).__name__}: {str(e).strip()[-300:]})"
    return ""


def nvfp4_w4a16_sm90_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts: Nvfp4Sm90Experts,
) -> torch.Tensor:
    """Return BF16 expert rows in [tokens × top_k, hidden] order, with zero rows for nonlocal experts."""
    return _project_routes(x, topk_ids, experts, clear_nonlocal=True)


def nvfp4_w4a16_sm90_norm_weighted_sum(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts: Nvfp4Sm90Experts,
    topk_scores: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    weight_first: bool,
) -> torch.Tensor:
    """Normalize and combine the selected local experts without writing zero rows for remote routes."""
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    rows = _project_routes(x, topk_ids, experts, clear_nonlocal=False)
    return fused_post_expert_norm_weighted_sum(
        rows.view(*topk_ids.shape, x.shape[1]),
        topk_scores,
        norm_weight=norm_weight,
        eps=eps,
        weight_first=weight_first,
        slot_expert_ids=topk_ids,
        num_local_experts=experts.gs13.numel(),
    )


def _project_routes(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    experts: Nvfp4Sm90Experts,
    *,
    clear_nonlocal: bool,
) -> torch.Tensor:
    T, H = x.shape
    R = T * topk_ids.shape[1]
    E, I = experts.gs13.shape[0], experts.intermediate
    dev = x.device
    meta = torch.empty(9 * E + 68 + R // 128, dtype=torch.int32, device=dev)
    order = torch.empty(R, dtype=torch.int64, device=dev)
    gathered = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    _module().run(
        x,
        topk_ids,
        experts.w13,
        experts.w2,
        experts.gs13,
        experts.gs2,
        meta,
        order,
        gathered,
        inter,
        y,
        clear_nonlocal,
    )
    return y
