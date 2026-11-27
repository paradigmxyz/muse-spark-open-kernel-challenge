"""Sequence-parallel prefill for Muse Spark on the Marlin MoE path.

``layernorm_sp`` shards the residual stream over the TP group during prefill, but its expert path needs the
FlashInfer all-to-all (SM100 only). Here the experts run on a sequence shard through all-gather -> local experts on
all tokens -> reduce-scatter: the same bytes as the two all-reduces it replaces, while the pooler, unpooler, router
and residual boundaries run on 1/TP of the tokens. Attention's qkv/o projections use ``layernorm_sp``'s participant
GEMMs, which overlap their all-gather / reduce-scatter with the GEMM through torch symmetric memory where available.
``runs(num_tokens)`` is the predicate ``layernorm_sp.runs_sp`` consults; it depends only on the forward mode and
token count, so a breakable prefill graph and its eager tail agree.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SP_MIN_TOKENS = 4096  # smaller prefill chunks do not repay the extra collectives

_min_tokens: Optional[int] = None  # None: not armed


def runs(num_tokens: Optional[int]) -> bool:
    """Whether an EXTEND forward of ``num_tokens`` tokens runs sequence-parallel."""
    return (
        _min_tokens is not None and num_tokens is not None and num_tokens >= _min_tokens
    )


def armed() -> bool:
    return _min_tokens is not None


def unmet(layers) -> Optional[str]:
    """Why SP cannot run on this model/config, or None when every precondition holds."""
    from sglang.srt.runtime_context import get_exec, get_parallel

    par = get_parallel()
    if par.tp_size < 2 or par.moe_ep_size != par.tp_size or par.moe_tp_size != 1:
        return "needs TP>1 with EP==TP and no expert TP"
    if (
        par.attn_dp_size != 1
        or par.attn_cp_size != 1
        or par.attn_tp_size != par.tp_size
        or par.pp_size != 1
    ):
        return "needs attention TP over the whole TP group, no DP attention / CP / PP"
    backend = str(get_exec().graph.cuda_graph_config.prefill.backend)
    if backend not in ("breakable", "disabled"):
        return f"prefill graph backend {backend!r} (body and eager tail must see one token count)"
    n_moe = 0
    for layer in layers:
        if not getattr(layer, "is_moe_layer", False):
            continue
        n_moe += 1
        mlp, ex = layer.mlp, layer.mlp.experts
        if mlp.moe_tp_size != 1 or getattr(mlp, "use_megamoe", False):
            return "expert TP / megamoe layer"
        if mlp.nvfp4_checkpoint:
            if not getattr(ex, "use_marlin", False):
                return "NVFP4 experts are not on the Marlin backend"
        elif getattr(ex, "use_trtllm", False):
            return "BF16 experts on the TRT-LLM runner"
    return None if n_moe else "no MoE layers"


def init(layers) -> None:
    """Called once from ``MuseSpark1xModel.__init__``: arm SP prefill, or log why it stays off."""
    global _min_tokens
    from sglang.srt.layers import layernorm_sp

    if (
        layernorm_sp.layernorm_sp_enabled()
    ):  # --enable-layernorm-sp: stock SP owns the region
        return
    try:
        why = unmet(layers)
    except Exception as e:  # noqa: BLE001 - an optional optimization must not break model construction
        why = f"precondition check failed ({type(e).__name__}: {e})"
    if why:
        logger.warning("Muse Spark sequence-parallel prefill stays off: %s", why)
        return
    _min_tokens = SP_MIN_TOKENS
    logger.info(
        "Muse Spark sequence-parallel prefill: EXTEND batches of >= %d tokens",
        _min_tokens,
    )


def _all_gather(x: torch.Tensor) -> torch.Tensor:
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    out = x.new_empty((x.shape[0] * group.world_size, *x.shape[1:]))
    group.all_gather_into_tensor(out, x.contiguous())
    return out


def _reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    out = x.new_empty((x.shape[0] // group.world_size, *x.shape[1:]))
    group.reduce_scatter_tensor(out, x.contiguous())
    return out


def experts(
    moe, expert_input: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor
) -> torch.Tensor:
    """``MuseSpark1xMoE._forward_sp_experts`` on a sequence shard: [T_pad/W, H_e] in and out.

    The local experts see the same rows, scores and ids as the non-SP path and return the same partial sums, which the
    reduce-scatter sums and splits (the all-reduce that ``_reduce_and_unpool`` skips under SP).
    """
    # NVFP4 experts apply the pre-expert norm themselves, as in the non-SP path (okc's prefill kernel fuses it and only
    # takes its fast path when it is handed the norm), so they gather the raw rows; other experts get rows normalized
    # on the shard before the gather.
    norm_in_experts = moe.nvfp4_checkpoint and moe.pre_expert_norm is not None
    if moe.pre_expert_norm is not None and not norm_in_experts:
        expert_input = moe.pre_expert_norm(expert_input)
    k = topk_ids.shape[1]
    x = _all_gather(expert_input)
    # One gather for the routes: fp32 scores bit-cast to int32, next to the int32 ids.
    packed = torch.cat(
        (topk_scores.float().contiguous().view(torch.int32), topk_ids.to(torch.int32)),
        dim=1,
    )
    routes = _all_gather(packed)
    scores, ids = (
        routes[:, :k].contiguous().view(torch.float32),
        routes[:, k:].contiguous(),
    )
    norm = moe.experts.post_expert_norm
    if moe.nvfp4_checkpoint:
        partial = moe.experts(x, scores, ids, norm, pre_expert_norm=moe.pre_expert_norm)
    else:
        partial = moe.experts(x, scores, ids, norm)
    return _reduce_scatter(partial)
