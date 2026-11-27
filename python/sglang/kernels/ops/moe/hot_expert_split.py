"""Hot-expert load balancing for EP MoE over resident replicas; see ``hot_expert_split.cuh``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.nvfp4_moe_decode import RATED_MIN_TOKENS, DecodeReplicas

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "hot_expert_split",
        cuda_files=["moe/hot_expert_split.cuh"],
        cuda_wrappers=[("split", "HotExpertSplit::split")],
    )


def hot_expert_split(
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    num_ranks: int,
    block_m: int,
    replicas: DecodeReplicas,
) -> torch.Tensor:
    """The ids with jobs of ``block_m`` routes of each replicated expert moved to its spare slot."""
    out_ids = torch.empty_like(topk_ids)
    _jit_module().split(
        topk_ids,
        out_ids,
        num_experts,
        num_ranks,
        block_m,
        replicas.replica_pairs,
        replicas.spares_per_rank,
        replicas.rank_times if topk_ids.shape[0] >= RATED_MIN_TOKENS else None,
    )
    return out_ids
