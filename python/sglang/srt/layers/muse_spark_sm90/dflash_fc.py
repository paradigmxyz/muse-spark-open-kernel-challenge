"""TP-sharded DFlash context projection on SM90.

Every verify step projects the target's aux hidden states (5 x 8192 = 40960 features per token) through the draft
model's `fc` (40960 -> 8192, a 671 MB BF16 weight) before the per-layer K/V projections. Stock runs that GEMM
replicated on every rank in eager mode, bound by the weight read. Here it runs TP-sharded through the bitwise slice
GEMM + multicast gather of the expert projections (shard_proj: each rank reads 1/world of the weight), falling
back to the stock call when the sharded path is unavailable. The result is bitwise the replicated GEMM's.
"""

from __future__ import annotations

import torch

from sglang.srt.layers.muse_spark_sm90 import dense_enabled


def project_target_hidden(draft_model, target_hidden: torch.Tensor) -> torch.Tensor:
    """draft_model.project_target_hidden with the fc GEMM TP-sharded."""
    if not dense_enabled():
        return draft_model.project_target_hidden(target_hidden)
    fc = getattr(draft_model, "fc", None)
    weight = getattr(fc, "weight", None)
    if (weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16 or target_hidden.dim() != 2
            or target_hidden.dtype != torch.bfloat16 or target_hidden.shape[-1] != weight.shape[1]
            or getattr(fc, "bias", None) is not None):
        return draft_model.project_target_hidden(target_hidden)
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.muse_spark_sm90 import shard_proj

    tp = get_tp_group()
    out = shard_proj.project(tp.ca_comm if tp.world_size > 1 else None, target_hidden.contiguous(), weight)
    if out is None:
        return draft_model.project_target_hidden(target_hidden)
    return draft_model.hidden_norm(out)


__all__ = ["project_target_hidden"]
