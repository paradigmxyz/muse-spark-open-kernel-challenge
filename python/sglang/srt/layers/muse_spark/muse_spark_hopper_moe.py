"""Muse W4A16 experts on Hopper, stored once in a lossless packed layout.

A persistent WGMMA kernel runs on the packed weights; large prefill batches
convert them to exact BF16 (``muse_spark_dense_prefill_moe``).
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.moe.muse_spark_hopper_experts import (
    MAX_TOKENS,
    HopperExpertLargeScratch,
    HopperExpertScratch,
    run_hopper_experts,
    run_hopper_experts_large,
)
from sglang.kernels.ops.moe.muse_spark_hopper_layout import (
    pack_native,
    packed_bytes,
    scale_bases,
)

logger = logging.getLogger(__name__)


class HopperExperts(nn.Module):
    def __init__(
        self,
        layer,
        bases_a,
        bases_b,
        scratch: HopperExpertScratch,
        large_scratch: HopperExpertLargeScratch,
    ):
        super().__init__()
        self.scratch = scratch
        self.large_scratch = large_scratch
        # The kernels read expert ids: this rank's experts are the contiguous
        # block of ids that MuseSpark1xFp4Experts maps (EP).
        self.first_expert = layer.local_expert_offset
        experts = layer.num_local_experts
        n_a, n_b = layer.gate_up_proj.shape[1], layer.down_proj.shape[1]
        size_a, size_b = experts * packed_bytes(n_a), experts * packed_bytes(n_b)
        # One allocation, so neither projection splits a segment freed by an
        # earlier layer's native weights.
        storage = torch.empty(
            size_a + size_b, dtype=torch.uint8, device=layer.gate_up_proj.device
        )
        self.register_buffer("bases_a", bases_a)
        self.register_buffer("bases_b", bases_b)
        self.register_buffer(
            "w_a",
            pack_native(
                layer.gate_up_proj,
                layer.gate_up_proj_weight_scale,
                bases_a,
                True,
                out=storage[:size_a].view(experts, -1),
            ),
        )
        self.register_buffer(
            "w_b",
            pack_native(
                layer.down_proj,
                layer.down_proj_weight_scale,
                bases_b,
                False,
                out=storage[size_a:].view(experts, -1),
            ),
        )
        # Stock Marlin uses the gate column for both gate/up, rounded to BF16.
        a = layer.gate_up_proj_weight_scale_2
        if a.ndim == 2:
            a = a[:, 0]
        a = a.to(torch.bfloat16).contiguous()
        b = layer.down_proj_weight_scale_2.to(torch.bfloat16).contiguous()
        self.register_buffer("global_scale_a", a)
        self.register_buffer("global_scale_b", b)
        self.register_buffer(
            "gs_a", (a.float() * torch.exp2((bases_a // 8 - 8).float())).contiguous()
        )
        self.register_buffer(
            "gs_b", (b.float() * torch.exp2((bases_b // 8 - 8).float())).contiguous()
        )

    def forward(
        self, x, local_ids, scores, norm_weight, eps, first_expert=0, pre_norm=None, out=None
    ):
        """``local_ids``, ``pre_norm``: as in :func:`run_hopper_experts`."""
        if pre_norm is not None and x.shape[0] > MAX_TOKENS:
            # The large instance has no in-gather norm (a separate one is faster).
            x = F.rms_norm(x, (x.shape[-1],), pre_norm[0], pre_norm[1])
            pre_norm = None
        x = x.contiguous()
        local_ids = local_ids.contiguous()
        scores = scores.float().contiguous()
        # Tokens are independent, so the batch may be split.
        if x.shape[0] > MAX_TOKENS:
            # Prefill: each call streams each local expert's weights once per job.
            out = torch.empty_like(x)
            step = self.large_scratch.max_tokens
            for start in range(0, x.shape[0], step):
                end = min(start + step, x.shape[0])
                run_hopper_experts_large(
                    self.w_a,
                    self.w_b,
                    self.gs_a,
                    self.gs_b,
                    norm_weight,
                    x[start:end],
                    local_ids[start:end],
                    scores[start:end],
                    self.large_scratch,
                    out[start:end],
                    eps,
                    first_expert,
                )
            return out
        return run_hopper_experts(
            self.w_a,
            self.w_b,
            self.gs_a,
            self.gs_b,
            norm_weight,
            x,
            local_ids,
            scores,
            self.scratch,
            eps,
            first_expert,
            pre_norm,
            out,
        )


def prepare_hopper_experts(layer):
    """Use the packed layout only when both hardware and representation fit."""
    from sglang.srt.layers.moe import is_tbo_enabled

    if is_tbo_enabled():
        return False
    w = layer.gate_up_proj
    if not (
        w.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(w.device) == (9, 0)
        and layer.params_dtype == torch.bfloat16
        and layer.hidden_size == layer.intermediate_size_per_partition == 4096
        and 0 < layer.num_local_experts <= 32
        and layer.top_k == 8
        and layer.quant_config.group_size == 16
        and layer.moe_runner_config.is_gated
        and not getattr(layer, "inference_moe_w13_interleaved", False)
    ):
        return False
    bases_a = scale_bases(layer.gate_up_proj_weight_scale)
    bases_b = scale_bases(layer.down_proj_weight_scale)
    if bases_a is None or bases_b is None:
        return False
    # Quantization config belongs to this model; no process-global tensor cache.
    owner = layer.quant_config
    if not hasattr(owner, "_muse_hopper_scratch"):
        owner._muse_hopper_scratch = {}
    key = w.device
    if key not in owner._muse_hopper_scratch:
        owner._muse_hopper_scratch[key] = (
            HopperExpertScratch(w.device),
            HopperExpertLargeScratch(w.device),
        )
    layer._hopper_experts = HopperExperts(
        layer, bases_a, bases_b, *owner._muse_hopper_scratch[key]
    )
    from sglang.srt.layers.muse_spark.muse_spark_dense_prefill_moe import (
        reserve_dense_prefill_weights,
    )

    reserve_dense_prefill_weights(layer, w.device)
    for name in (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
    ):
        delattr(layer, name)
    # The freed native blocks do not fit the next layer's packed buffer: release
    # them now instead of accumulating every layer's copy until loading ends.
    torch.cuda.empty_cache()
    logger.info(
        "Muse Hopper W4A16 experts: %d local experts; lossless packed weights",
        layer.num_local_experts,
    )
    return True
