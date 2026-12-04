"""Muse Spark's NVFP4 routed experts for up to 256 tokens on SM90, fused (see the .cuh files for the design).

Reads the Marlin tensors of a MuseSpark1xFp4Experts layer as prepare_moe_nvfp4_layer_for_marlin leaves them
(pre-scattered or not, matching SGLANG_ENABLE_MARLIN_NVFP4_MOE_PRESCATTER) and returns what
``fused_post_expert_norm_weighted_sum(expert_outputs, topk_weights, weight_first=True, ...)`` returns for the
Marlin path, before the expert all-reduce. Two kernels with that contract: up to MMA_MAX_TOKENS tokens
muse_spark_nvfp4_moe_small.cuh (mma.sync, 16-token jobs), above it muse_spark_nvfp4_moe_wgmma.cuh
(register-sourced wgmma, 64-token jobs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 256  # verify steps up to 32 requests x 8 draft tokens; larger batches stay on Marlin
MMA_MAX_TOKENS = 32  # up to here the mma.sync kernel, above it the wgmma kernel
HIDDEN = 4096
LOCAL_EXPERTS = 32
_MAX_ENTRIES = MAX_TOKENS * 8
_MAX_JOBS = LOCAL_EXPERTS + _MAX_ENTRIES // 8
_UNITS_B = 32
_WGMMA_MAX_JOBS = LOCAL_EXPERTS + _MAX_ENTRIES // 64  # jobs of up to 64 tokens
_WGMMA_UNITS_B = 16


@cache_once
def _jit_module(prescatter: bool) -> Module:
    args = make_cpp_args(prescatter)
    return load_jit(
        "muse_spark_nvfp4_moe_small",
        *args,
        cuda_files=["moe/muse_spark_nvfp4_moe_small.cuh"],
        cuda_wrappers=[
            ("muse_spark_nvfp4_moe_small", f"muse_spark_nvfp4_moe_small<{args}>")
        ],
    )


@cache_once
def _jit_wgmma_module(prescatter: bool, fast_scales: bool) -> Module:
    args = make_cpp_args(prescatter, fast_scales)
    return load_jit(
        "muse_spark_nvfp4_moe_wgmma",
        *args,
        cuda_files=["moe/muse_spark_nvfp4_moe_wgmma.cuh"],
        cuda_wrappers=[
            ("muse_spark_nvfp4_moe_wgmma", f"muse_spark_nvfp4_moe_wgmma<{args}>")
        ],
        # as stock's SiLU (SGLang builds its activation kernels with fast math on SM90); it changes only the fp32
        # epilogue (the SiLU division, rsqrt, denormals), not the weight decode or the GEMMs
        extra_cuda_cflags=["--use_fast_math"],
    )


# One workspace per device, shared by every layer: the launches of a forward pass run one after another on one
# stream. The phase counters and the grid-barrier counters must persist (and start at zero), so the workspace is
# made outside CUDA graph capture, on the first eager call (SGLang's warm-up runs precede capture). Each kernel has
# its own counters (the mma.sync kernel passes one grid barrier per launch, the wgmma kernel two); the
# intermediate rows are shared (every launch writes the rows it reads).
_WORKSPACES: dict[torch.device, dict[str, torch.Tensor]] = {}


def workspace_ready(device: torch.device) -> bool:
    return device in _WORKSPACES


def _workspace(device: torch.device) -> dict[str, torch.Tensor]:
    ws = _WORKSPACES.get(device)
    if ws is None:
        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "make the workspace before graph capture"
        ws = {
            "inter": torch.empty((_MAX_ENTRIES, HIDDEN), dtype=torch.bfloat16, device=device),
            "ybuf": torch.empty((_MAX_ENTRIES, HIDDEN), dtype=torch.bfloat16, device=device),
            "ssp": torch.empty((_MAX_ENTRIES, _UNITS_B), dtype=torch.float32, device=device),
            "done": torch.zeros(2 * _MAX_JOBS, dtype=torch.int32, device=device),
            "ctr": torch.zeros(1, dtype=torch.int32, device=device),
            # wgmma kernel: x gathered into route order, entry -> route position, its norm partials and counters
            "xg": torch.empty((_MAX_ENTRIES, HIDDEN), dtype=torch.bfloat16, device=device),
            "rposg": torch.empty(_MAX_ENTRIES, dtype=torch.int16, device=device),
            "ssp_wgmma": torch.empty((_MAX_ENTRIES, _WGMMA_UNITS_B), dtype=torch.float32, device=device),
            "done_wgmma": torch.zeros(2 * _WGMMA_MAX_JOBS, dtype=torch.int32, device=device),
            "ctr_wgmma": torch.zeros(1, dtype=torch.int32, device=device),
        }
        _WORKSPACES[device] = ws
    return ws


def scales_allow_fast_decode(w13_weight_scale: torch.Tensor, w2_weight_scale: torch.Tensor) -> bool:
    """Whether every Marlin-processed NVFP4 scale byte of a layer has its top bit set (every block scale >= 2^-6):
    then a 2-operation scale decode gives exactly Marlin's values. One reduction and host sync: call once per
    layer, outside graph capture."""
    return bool(
        (w13_weight_scale.view(torch.uint8) >= 0x80).all()
        and (w2_weight_scale.view(torch.uint8) >= 0x80).all()
    )


def muse_spark_nvfp4_moe_small(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    prescattered: bool,
    out: Optional[torch.Tensor] = None,
    fast_scales: bool = False,
) -> torch.Tensor:
    """hidden_states [M, 4096] bf16 (after the pre-expert norm, M <= MAX_TOKENS), local_topk_ids [M, 8] int32 (-1 off
    this GPU), topk_weights [M, 8] fp32; the Marlin weights and scales of the layer's 32 local experts; norm_weight
    [4096] bf16, the post-expert norm's effective weight (weight-first form). Returns [M, 4096] bf16. Up to
    MMA_MAX_TOKENS tokens run the mma.sync kernel, more the wgmma kernel. fast_scales (see scales_allow_fast_decode)
    lets the wgmma kernel decode the scale bytes with two operations instead of four."""
    ws = _workspace(hidden_states.device)
    if out is None:
        out = torch.empty_like(hidden_states)
    if hidden_states.shape[0] <= MMA_MAX_TOKENS:
        _jit_module(prescattered).muse_spark_nvfp4_moe_small(
            hidden_states,
            local_topk_ids,
            topk_weights,
            w13_weight,
            w2_weight,
            w13_weight_scale.view(torch.uint8),
            w2_weight_scale.view(torch.uint8),
            w13_weight_scale_2,
            w2_weight_scale_2,
            norm_weight,
            ws["inter"],
            ws["ybuf"],
            ws["ssp"],
            ws["done"],
            ws["ctr"],
            out,
            eps,
        )
    else:
        # fast_scales (a 2-op scale decode) is exact only if every Marlin scale byte of the layer has bit 7 set
        # (every block scale >= 2^-6); nothing checks that per layer yet, so the general decode runs.
        _jit_wgmma_module(prescattered, fast_scales).muse_spark_nvfp4_moe_wgmma(
            hidden_states,
            local_topk_ids,
            topk_weights,
            w13_weight,
            w2_weight,
            w13_weight_scale.view(torch.uint8),
            w2_weight_scale.view(torch.uint8),
            w13_weight_scale_2,
            w2_weight_scale_2,
            norm_weight,
            ws["xg"],
            ws["inter"],
            ws["ybuf"],
            ws["ssp_wgmma"],
            ws["rposg"],
            ws["done_wgmma"],
            ws["ctr_wgmma"],
            out,
            eps,
        )
    return out
