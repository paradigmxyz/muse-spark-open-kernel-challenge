"""MuseSpark router logits and top-k routing from the split-BF16 gate on Hopper (csrc/muse_spark/router_topk.cuh):
replaces the split router's two GEMMs, split-K reduces, add and routing kernel, routing as
``FusedMuseSparkRouting.forward_jit`` does for the same logits."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 256
_NORMALIZATION_MODES = {"sigmoid": 0, "softmax": 1}


def gemm_config(
    num_tokens: int, num_experts: int = 256
) -> Tuple[int, int, int, int, int, int, int]:
    """``(BM, BN, KSLICE, WM, WN, WK, STAGES)`` for ``num_tokens`` rows; STAGES 0 is the warp-private kernel.
    Picked on one H200 for K = 8192, E = 256 among a few tiles each."""
    if num_tokens <= 16:
        return (16, 16, 512, 1, 1, 8, 0)
    if num_tokens <= 32:
        return (32, 32, 512, 1, 1, 8, 0)
    if num_tokens <= 64:
        return (64, 32, 256, 1, 1, 4, 0)
    if num_experts % 64 or num_tokens <= 128:
        return (128, 32, 512, 4, 1, 2, 8)
    return (128, 64, 512, 4, 2, 1, 4)


def _experts_per_lane(num_experts: int) -> int:
    per_lane = max(4, -(-num_experts // 32))
    return -(-per_lane // 4) * 4


@cache_once
def _jit_module(cfg: tuple, splits: int, topk: int, experts_per_lane: int, norm_mode: int) -> Module:
    bm, bn, kslice, wm, wn, wk, stages = cfg
    args = make_cpp_args(
        bm, bn, kslice, splits, wm, wn, wk, stages, topk, experts_per_lane, norm_mode,
        is_arch_support_pdl(),
    )
    return load_jit(
        "muse_spark_router_topk",
        *args,
        cuda_files=["muse_spark/router_topk.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterTopk<{args}>::run")],
    )


def router_topk_supported(
    x: torch.Tensor, num_experts: int, topk: int, normalization: str
) -> bool:
    """Whether :func:`muse_spark_router_topk` takes this input on this device (Hopper only)."""
    if x.dim() != 2 or not (1 <= x.shape[0] <= MAX_TOKENS):
        return False
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape[1] % 1024 == 0
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and num_experts % 32 == 0
        and num_experts <= 256
        and 1 <= topk <= 32
        and normalization in _NORMALIZATION_MODES
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def muse_spark_router_topk(
    x: torch.Tensor,  # [T, K] bf16
    weight: torch.Tensor,  # [E, K] fp32, contiguous
    bias: torch.Tensor,  # [E] fp32
    topk: int,
    route_scale: float,
    router_output_multiplier: Optional[float] = None,
    router_score_normalization: str = "sigmoid",
    router_score_division_eps: Optional[float] = None,
    topk_ids: Optional[torch.Tensor] = None,
    local_expert_mapping: Optional[torch.Tensor] = None,
    num_valid_tokens: Optional[torch.Tensor] = None,
    want_packed: bool = False,
    config: Optional[tuple] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``(logits [T, E] fp32, topk_weights, topk_ids, packed_topk_ids or None)``. ``topk_ids`` may be a larger
    caller buffer; its first T rows are written. ``config`` overrides :func:`gemm_config` (benchmarks only)."""
    num_tokens = x.shape[0]
    num_experts, hidden = weight.shape
    cfg = config or gemm_config(num_tokens, num_experts)
    splits = hidden // cfg[2]
    module = _jit_module(
        cfg,
        splits,
        topk,
        _experts_per_lane(num_experts),
        _NORMALIZATION_MODES[router_score_normalization],
    )
    dev = x.device
    partials = torch.empty(
        (splits, num_tokens, num_experts), dtype=torch.float32, device=dev
    )
    logits = torch.empty((num_tokens, num_experts), dtype=torch.float32, device=dev)
    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=dev)
    if topk_ids is None:
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=dev)
    topk_ids = topk_ids[:num_tokens, :topk]
    packed = (
        torch.empty((num_tokens, topk), dtype=torch.int32, device=dev)
        if want_packed
        else None
    )
    bias_f32 = bias if bias.dtype == torch.float32 else bias.float()
    module.run(
        x,
        weight,
        partials,
        logits,
        bias_f32,
        topk_weights,
        topk_ids,
        packed,
        local_expert_mapping,
        num_valid_tokens,
        float(router_output_multiplier if router_output_multiplier is not None else 1.0),
        float(route_scale),
        float(router_score_division_eps if router_score_division_eps is not None else 0.0),
    )
    return logits, topk_weights, topk_ids, packed
