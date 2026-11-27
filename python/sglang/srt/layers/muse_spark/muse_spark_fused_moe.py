"""Binds Muse Spark's NVFP4 routed experts to ``muse_spark_moe_x1``; a refused layer keeps Marlin (logged per path at load)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Iterable, Optional, Tuple

import torch
from torch import nn

from sglang.kernels.ops.moe.muse_spark_moe_x1 import (
    EXPERTS,
    HIDDEN,
    MAX_TOKENS,
    MoeXBank,
    build_bank,
    moe_x_forward,
    moe_x_path,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.muse_spark.muse_spark_kernel_paths import FUSED, note_path

if TYPE_CHECKING:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

logger = logging.getLogger(__name__)

SITE = "fused MoE"
PULL_NEEDS = "SGLANG_MUSE_SPARK_EXPERT_PULL needs the fused MoE kernel's large-T schedule and pre-norm on every rank"
_RELOAD_REFUSED = (
    "Online weight updates are not supported with the Muse Spark fused MoE kernel; "
    "restart with SGLANG_ENABLE_MUSE_SPARK_FUSED_MOE=0 to use them."
)
_EXPERT_PARAMS = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)


def _stock_reason(
    experts: MuseSpark1xFp4Experts, pre_expert_norm: Optional[nn.Module]
) -> Optional[str]:
    if not envs.SGLANG_ENABLE_MUSE_SPARK_FUSED_MOE.get():
        return "disabled"
    if not experts.use_marlin:
        return "backend"
    if experts.fused_moe_bank is not None:
        return "already bound"
    if any(name not in experts._parameters for name in _EXPERT_PARAMS):
        return "weights"
    device = experts.gate_up_proj.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return "device"
    if (
        experts.quant_config.group_size != 16
        or experts.top_k != 8
        or experts.params_dtype != torch.bfloat16
    ):
        return "config"
    if (
        experts.num_local_experts != EXPERTS
        or experts.hidden_size != HIDDEN
        or experts.intermediate_size_per_partition != HIDDEN
        or not 0 <= experts.local_expert_offset <= experts.global_num_experts - EXPERTS
    ):
        return "shape"
    if (
        experts._post_expert_norm_weight is None
        or not experts._post_expert_norm_weight_first
    ):
        return "post_norm"
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    # The kernel's gather applies exactly MuseSpark1xRMSNorm's form.
    if type(pre_expert_norm) is not MuseSpark1xRMSNorm:
        return "pre_norm"
    pre_weight = pre_expert_norm._get_effective_weight()
    if (
        pre_weight is None
        or pre_weight.dtype != torch.bfloat16
        or tuple(pre_weight.shape) != (HIDDEN,)
    ):
        return "pre_norm"
    return None


@torch.no_grad()
def bind_fused_moe(
    experts: MuseSpark1xFp4Experts,
    *,
    pre_expert_norm: Optional[nn.Module],
    post_expert_norm: Optional[nn.Module],
) -> Optional[str]:
    experts.set_post_expert_norm(post_expert_norm)
    reason = _stock_reason(experts, pre_expert_norm)
    if reason is not None:
        return reason
    experts._derived_weight_cache_error = _RELOAD_REFUSED
    scale_2 = experts.gate_up_proj_weight_scale_2
    torch.cuda.empty_cache()
    bank = build_bank(
        experts.gate_up_proj,
        experts.gate_up_proj_weight_scale,
        experts.down_proj,
        experts.down_proj_weight_scale,
        # Marlin's single W13 global scale is the gate's, as in stock's repack.
        scale_2[:, 0] if scale_2.dim() == 2 else scale_2,
        experts.down_proj_weight_scale_2,
        experts._post_expert_norm_weight,
        experts._post_expert_norm_eps,
        experts.local_expert_offset,
        envs.SGLANG_MUSE_SPARK_EXPERT_REPLICAS.get()
        and envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_PLACEMENT.get()
        and 1 < get_parallel().tp_size <= 8,
    )
    if bank is None:
        return "checkpoint"
    bank.pre_norm = pre_expert_norm
    bank.pre_weight = pre_expert_norm._get_effective_weight().float().contiguous()
    bank.pre_eps = float(pre_expert_norm.eps)
    for name in _EXPERT_PARAMS:
        param = experts._parameters.pop(name)
        param.data = param.data.new_empty(0)
    experts.fused_moe_bank = bank
    return None


def bind_fused_moe_layers(
    layers: Iterable[Tuple[MuseSpark1xFp4Experts, Optional[nn.Module]]],
) -> None:
    reasons: dict[str, int] = {}
    bank_bytes = 0
    for experts, pre_expert_norm in layers:
        reason = bind_fused_moe(
            experts,
            pre_expert_norm=pre_expert_norm,
            post_expert_norm=experts.post_expert_norm,
        )
        reasons[reason or FUSED] = reasons.get(reason or FUSED, 0) + 1
        if reason is None:
            bank_bytes += sum(t.numel() * t.element_size() for t in experts.fused_moe_bank.tensors())
    if not reasons:
        return
    fused = reasons.get(FUSED, 0)
    log = logger.warning if 0 < fused < sum(reasons.values()) else logger.info
    log(
        "Muse Spark %s: %d of %d NVFP4 layers bound (%.2f GiB of banks); layers per path: %s",
        SITE,
        fused,
        sum(reasons.values()),
        bank_bytes / (1 << 30),
        reasons,
    )


def fused_moe_forward(
    bank: MoeXBank,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    pre_expert_norm: Optional[nn.Module],
    out: Optional[torch.Tensor] = None,
    peer_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A bound layer's routed-expert sum, every token count; no Marlin fallback."""
    fused_pre_norm = (
        pre_expert_norm is bank.pre_norm and hidden_states.dtype == torch.bfloat16
    )
    if pre_expert_norm is not None and not fused_pre_norm:
        hidden_states = pre_expert_norm(hidden_states)
    num_tokens = topk_ids.shape[0]
    path = FUSED if fused_pre_norm else "fused, unfused pre-norm"
    schedule = moe_x_path(num_tokens, hidden_states.device.index)
    if schedule != "512-token launches":
        path = f"{path}, {schedule}"
    if peer_table is not None:
        if not (fused_pre_norm and schedule.startswith("large-T")):
            raise RuntimeError(PULL_NEEDS)
        path += ", rows from their ranks"
    note_path(SITE, path, num_tokens)
    if bank.rep is not None and num_tokens > MAX_TOKENS and torch.cuda.is_current_stream_capturing():
        note_path("expert replicas", "split per forward" if peer_table is not None else "off (no pull)", num_tokens)
    if num_tokens > MAX_TOKENS:
        out = None
    return moe_x_forward(bank, hidden_states, topk_ids, topk_scores, fused_pre_norm, out, peer_table)
