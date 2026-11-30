# SPDX-License-Identifier: Apache-2.0
# 2026 Tyler Corbett

"""Persistent fused NVFP4 expert path for decode and verify sizes (1 <= M <= 256).

Same contract as stock `_marlin_expert_outputs`: returns per-route expert
outputs [M, top_k, H] (rows of nonlocal routes unspecified) and the local ids
used by stock's `fused_post_expert_norm_weighted_sum`. Reads the weights that
stock `prepare_moe_nvfp4_layer_for_marlin` leaves on the layer, unchanged.
One kernel launch per call; see okc_moe_decode.cuh for the design.
"""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import Optional

import torch

_MAX_ROUTES = 2048
_PART_BYTES = 40 << 20


@lru_cache(None)
def _module():
    from sglang.kernels.jit.utils import load_jit

    import os

    exp = int(os.environ.get("OKC_DEC_EXP", "0"))  # experiment builds only
    rp = _rp()
    bal = int(os.environ.get("OKC_DEC_BAL", "30"))  # cost-weighted stage ranges, slope in 1/100
    fence = int(os.environ.get("OKC_DEC_FENCE", "1"))  # single-thread release / acquire at cut-unit hand-offs
    name = "okc_moe_decode" + (f"_exp{exp}" if exp else "") + ("_rp" if rp else "") + (f"_bal{bal}" if bal else "")
    name += "_fence" if fence else ""
    evf = int(os.environ.get("OKC_DEC_EVF", "1"))  # L2 evict-first hint on stage-block weight copies
    name += "_evf" if evf else ""
    tbl = int(os.environ.get("OKC_DEC_TBL", "1"))  # warp-scan chunk table instead of a serial loop
    name += "_tbl" if tbl else ""
    return load_jit(
        name,
        cuda_files=["gemm/okc_moe_decode/okc_moe_decode.cuh"],
        cuda_wrappers=[("run", "OkcMoeDecode::run"), ("control_ints", "OkcMoeDecode::control_ints")],
        extra_cuda_cflags=["-O3", "-lineinfo", f"-DOKC_DEC_EXP={exp}", f"-DOKC_DEC_RP={int(rp)}", f"-DOKC_DEC_BAL={bal}", f"-DOKC_DEC_FENCE={fence}", f"-DOKC_DEC_EVF={evf}", f"-DOKC_DEC_TBL={tbl}"],
    )


def _rp() -> bool:
    """Read the stage-block layout of okc_moe_repack.py (serving default; 0 is the old Marlin-layout build)."""
    import os

    return os.environ.get("OKC_DEC_RP", "1") == "1"


def _weights(layer):
    if getattr(layer, "_okc_rp", False):  # okc_moe_rp.okc_rp_prepare repacked the layer in place
        return layer.w13_weight, layer.w2_weight
    if not _rp():
        return layer.w13_weight, layer.w2_weight
    cached = getattr(layer, "_okc_rp_weights", None)
    if cached is None:
        from sglang.kernels.ops.moe.okc_moe_repack import okc_repack_layer

        cached = okc_repack_layer(layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale)
        layer._okc_rp_weights = cached
    return cached


_WORKSPACE: dict = {}


def _workspace(device: torch.device) -> SimpleNamespace:
    key = (device.type, device.index)
    ws = _WORKSPACE.get(key)
    if ws is None:
        ctl_ints = int(_module().control_ints())
        ws = SimpleNamespace(
            ctl=torch.zeros((ctl_ints,), dtype=torch.int32, device=device),
            z=torch.empty((_MAX_ROUTES, 4096), dtype=torch.bfloat16, device=device),
            part=torch.empty((_PART_BYTES // 4,), dtype=torch.float32, device=device),
            sms=torch.cuda.get_device_properties(device).multi_processor_count,
        )
        _WORKSPACE[key] = ws
    return ws


def okc_decode_applies(layer, hidden_states: torch.Tensor, topk: int) -> bool:
    if not hidden_states.is_cuda or torch.cuda.get_device_capability(hidden_states.device) != (9, 0):
        return False
    return (
        hidden_states.dim() == 2
        and 1 <= hidden_states.shape[0] <= _MAX_ROUTES // 8
        and hidden_states.shape[1] == 4096
        and hidden_states.dtype == torch.bfloat16
        and layer.num_local_experts == 32
        and layer.intermediate_size_per_partition == 4096
        and layer.w13_weight_scale.dtype == torch.float8_e4m3fn
        and layer.w2_weight_scale.dtype == torch.float8_e4m3fn
        and layer.w13_weight_scale_2.dtype == torch.bfloat16
        and getattr(layer, "w13_bias", None) is None
        and getattr(layer, "w2_bias", None) is None
        and topk == 8
    )


def okc_decode_expert_outputs(
    layer,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    split: Optional[int] = None,
    mode: int = 0,
    grid: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same contract as stock `_marlin_expert_outputs` (scores are applied by the finalize).

    `split` is accepted for older callers and ignored: work is split by equal
    stage ranges per CTA.
    """
    del topk_scores, split
    x = hidden_states.contiguous()
    num_tokens = x.shape[0]
    topk = topk_ids.shape[1]
    ids = topk_ids.to(torch.int32)
    id_base = getattr(layer, "_okc_first_expert", None)
    if id_base is None:
        # Not a contiguous expert block (or not checked at load): map on the host side as stock does.
        id_base = 0
        if layer._expert_map is not None:
            from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts

            ids = _map_topk_ids_to_local_experts(ids, layer._expert_map)
    ids = ids.contiguous()
    local_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=x.device)
    ws = _workspace(x.device)
    out = torch.empty((num_tokens * topk, 4096), dtype=x.dtype, device=x.device)
    w13, w2 = _weights(layer)
    _module().run(
        w13, layer.w13_weight_scale, layer.w13_weight_scale_2,
        w2, layer.w2_weight_scale, layer.w2_weight_scale_2,
        x, ids.view(-1), local_ids.view(-1), id_base, out, ws.z, ws.part, ws.ctl,
        grid or ws.sms, mode,
    )
    return out.view(num_tokens, topk, 4096), local_ids
