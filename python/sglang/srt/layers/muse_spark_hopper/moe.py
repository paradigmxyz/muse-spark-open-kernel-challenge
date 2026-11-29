# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Routed NVFP4 experts of Muse Spark on Hopper, replacing the Marlin path.

At load time each MoE layer's local experts are repacked once into one resident
layout that two kernel families read:

* ``kernels/moe_w4a16.py``: persistent kernels for decode and verify batches
  (a few tokens up to a few hundred), picked per batch size;
* ``kernels/moe_prefill.py``: grouped GEMM kernels for prefill chunks, which
  also fuse the pre-expert norm into their gather.

Both keep BF16 activations and stock's rounding points (BF16 expert outputs,
post-expert norm, weighted sum), so they produce the tokens stock produces.
The layer stays on Marlin when it does not match what the kernels implement
(see ``supported``); nothing is deleted in that case.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch import nn

from sglang.srt.layers import muse_spark_hopper as hopper
from sglang.srt.layers.muse_spark_hopper import placement as hopper_placement

logger = logging.getLogger(__name__)

# The checkpoint's expert parameters; the engine layout replaces them.
_NATIVE = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)
STATE_ATTR = "_hopper_moe_state"

# What the kernels are written for: 32 local experts (256 experts over EP8),
# hidden and intermediate size 4096, top-8 routing, NVFP4 with a scale per 16
# weights, and the weight-first post-expert RMSNorm with eps 1e-8.
LOCAL_EXPERTS = 32
HIDDEN = 4096
TOP_K = 8
NVFP4_GROUP = 16
KERNEL_NORM_EPS = 1e-8

# Prefill chunks of at least this many tokens take the prefill kernels; smaller
# batches take the decode/verify kernels. It is one more than the largest batch
# the decode/verify kernels handle in one launch (moe_w4a16.MMAX).
PREFILL_MIN_TOKENS = 321

_UNSUPPORTED_LOGGED = False


def prepared(layer: nn.Module) -> bool:
    return getattr(layer, STATE_ATTR, None) is not None


def _unsupported_reason(layer: nn.Module) -> Optional[str]:
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if getattr(layer, "num_local_experts", None) != LOCAL_EXPERTS:
        return f"{getattr(layer, 'num_local_experts', None)} local experts (needs {LOCAL_EXPERTS})"
    if getattr(layer, "hidden_size", None) != HIDDEN:
        return f"hidden size {getattr(layer, 'hidden_size', None)} (needs {HIDDEN})"
    if getattr(layer, "intermediate_size_per_partition", None) != HIDDEN:
        return "expert intermediate size is not 4096 (expert TP is not supported)"
    if getattr(layer, "top_k", None) != TOP_K:
        return f"top-{getattr(layer, 'top_k', None)} routing (needs top-{TOP_K})"
    if getattr(layer, "local_expert_offset", -1) % LOCAL_EXPERTS != 0:
        return "local experts are not a 32-aligned block"
    w13 = getattr(layer, "gate_up_proj", None)
    w2 = getattr(layer, "down_proj", None)
    sf = getattr(layer, "gate_up_proj_weight_scale", None)
    if w13 is None or w2 is None or sf is None:
        return "no NVFP4 expert weights"
    if tuple(w13.shape) != (LOCAL_EXPERTS, 2 * HIDDEN, HIDDEN // 2) or tuple(w2.shape) != (
        LOCAL_EXPERTS,
        HIDDEN,
        HIDDEN // 2,
    ):
        return f"expert weight shapes {tuple(w13.shape)} / {tuple(w2.shape)}"
    if sf.shape[-1] * NVFP4_GROUP != HIDDEN:
        return f"scale group {HIDDEN // max(1, sf.shape[-1])} (needs {NVFP4_GROUP})"
    gs13, gs2 = getattr(layer, "gate_up_proj_weight_scale_2", None), getattr(layer, "down_proj_weight_scale_2", None)
    if getattr(layer, "down_proj_weight_scale", None) is None or gs13 is None or gs2 is None:
        return "missing NVFP4 scale tensors"
    norm = getattr(layer, "post_expert_norm", None)
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale):
        return "the post-expert norm is not the weight-first RMSNorm"
    if abs(float(getattr(norm, "eps", 0.0)) - KERNEL_NORM_EPS) > 1e-12:
        return f"post-expert norm eps {getattr(norm, 'eps', None)} (needs {KERNEL_NORM_EPS})"
    return None


def supported(layer: nn.Module) -> bool:
    """Whether the engine implements this MoE layer; logs the first mismatch."""
    global _UNSUPPORTED_LOGGED
    reason = _unsupported_reason(layer)
    if reason is not None and not _UNSUPPORTED_LOGGED:
        _UNSUPPORTED_LOGGED = True
        logger.info("Muse Spark Hopper MoE: using Marlin (%s)", reason)
    return reason is None


def _post_norm_weight(layer: nn.Module) -> torch.Tensor:
    """The post-expert norm's effective weight, as stock's finalize binds it."""
    weight = layer.post_expert_norm._get_effective_weight()
    if weight is None:
        weight = torch.ones(layer.hidden_size, device=layer.gate_up_proj.device)
    return weight.detach().to(torch.bfloat16)


@torch.no_grad()
def prepare_in_place(layer: nn.Module) -> None:
    """Repack one layer's local experts into the engine layout and free the originals.

    Call only after ``supported(layer)`` returned True.
    """
    eng = hopper.engine("moe")
    w13_gs = layer.gate_up_proj_weight_scale_2.data
    state = eng.prepare(
        w13=layer.gate_up_proj.data,
        w13_sf=layer.gate_up_proj_weight_scale.data,
        w13_gs=(w13_gs[:, 0] if w13_gs.dim() == 2 else w13_gs).float().contiguous(),
        w2=layer.down_proj.data,
        w2_sf=layer.down_proj_weight_scale.data,
        w2_gs=layer.down_proj_weight_scale_2.data.float().contiguous(),
        norm_weight=_post_norm_weight(layer),
    )
    for name in _NATIVE:
        if name in layer._parameters:
            del layer._parameters[name]
    hopper_placement.register(layer, state)
    object.__setattr__(layer, STATE_ATTR, state)
    torch.cuda.empty_cache()


def forward(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    pre_expert_norm: Optional[nn.Module],
) -> torch.Tensor:
    """This rank's routed-expert output [T, 4096] BF16 (before the TP all-reduce)."""
    state = getattr(layer, STATE_ATTR)
    pl = state.get("placement")
    ids = topk_ids.to(torch.int32).contiguous()
    if pl is not None:
        ids = hopper_placement.remap(pl, ids)
    return hopper.engine("moe").run(
        state,
        hidden_states.contiguous(),
        ids,
        topk_scores.to(torch.float32).contiguous(),
        layer.local_expert_offset,
        pre_expert_norm,
    )


def _norm_args(norm: nn.Module):
    """(BF16 effective weight [H], eps) of a MuseSpark1xRMSNorm, as its forward uses them (cached on the module)."""
    cached = getattr(norm, "_hopper_norm_args", None)
    weight = norm._get_effective_weight()
    if cached is None or cached[0] is not weight:
        w = weight if weight is not None else torch.ones(norm.hidden_size, device="cuda")
        cached = (weight, (w.detach().to(torch.bfloat16).contiguous(), float(norm.eps)))
        object.__setattr__(norm, "_hopper_norm_args", cached)
    return cached[1]


class HopperMoEEngine:
    """One resident weight layout, two kernel families on it (decode/verify and prefill)."""

    name = "nvfp4_w4a16"
    _k = None
    _p = None

    def _kernels(self):
        if self._k is None:
            from sglang.srt.layers.muse_spark_hopper.kernels import moe_prefill, moe_w4a16

            self._k = moe_w4a16
            self._p = moe_prefill
        return self._k

    def precompile(self, device) -> None:
        self._kernels().builds()
        self._p.build()

    def norm_fused(self, num_tokens: int) -> bool:
        """Whether run() takes the prefill kernels (and the pre-expert norm in their gather) at this token
        count; they pack route rows in 16 bits, so at most 65,535 tokens (more: the decode/verify kernels)."""
        return PREFILL_MIN_TOKENS <= num_tokens <= 0xFFFF

    def prepare(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, norm_weight):
        k = self._kernels()
        state = {"m8": k.prepare_layer(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, norm_weight)}
        state["pf"] = self._p.prepare_layer(state["m8"])
        return state

    def run(self, state, x, topk_ids, topk_weights, local_start, pre_norm=None):
        if pre_norm is not None and self.norm_fused(x.shape[0]):
            return self._p.run(state["pf"], x, topk_ids, topk_weights, local_start, _norm_args(pre_norm))
        if pre_norm is not None:
            x = pre_norm(x)
        return self._k.run(state["m8"], x, topk_ids, topk_weights, local_start)


hopper.register("moe", HopperMoEEngine())
