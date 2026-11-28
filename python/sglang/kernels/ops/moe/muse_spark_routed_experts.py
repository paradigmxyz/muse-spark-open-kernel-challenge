"""Muse Spark's routed experts on SM90 for small token counts (CUDA JIT)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.ops.moe.nvfp4_w4a16_moe import RepackedNvFp4ExpertWeights

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SOURCE = "muse_spark/routed_experts_sm90.cuh"

HIDDEN_SIZE = 4096
NUM_LOCAL_EXPERTS = 32
TOP_K = 8
_ROW_TILES = HIDDEN_SIZE // 16
_RANGE_MAX_TOKENS = (8, 16, 32)
_HOT_MIN_PAIRS = 32
_HOT_MIN_TOKENS = 128
_HOT_MAX_TOKENS = 1024


def _token_range(num_tokens: int) -> int:
    for r, limit in enumerate(_RANGE_MAX_TOKENS):
        if num_tokens <= limit:
            return r
    return len(_RANGE_MAX_TOKENS)


@cache_once
def _forward_module(token_range: int) -> Module:
    args = make_cpp_args(token_range)
    return load_jit(
        "muse_spark_routed_experts_sm90",
        *args,
        cuda_files=[_SOURCE],
        cuda_wrappers=[("run", f"MuseSparkRoutedExpertsSm90<{args}>::run")],
    )


@cache_once
def _repack_module() -> Module:
    return load_jit(
        "muse_spark_routed_experts_repack",
        cuda_files=[_SOURCE],
        cuda_wrappers=[("run", "MuseSparkRoutedExpertsRepack::run")],
    )


@cache_once
def prebuild_routed_experts_modules() -> None:
    parallel_compile(
        [_repack_module]
        + [
            functools.partial(_forward_module, r)
            for r in range(len(_RANGE_MAX_TOKENS) + 1)
        ]
    )


def count_block_scales_unlike_marlin(scales: torch.Tensor) -> dict[str, int]:
    raw = scales.view(torch.uint8)
    magnitude = raw & 0x7F
    counts = torch.stack(
        (
            (magnitude == 0x7F).sum(),
            ((magnitude != 0) & (magnitude < 8)).sum(),
            ((raw > 0x80) & (magnitude != 0x7F)).sum(),
        )
    ).tolist()
    return dict(zip(("nan", "subnormal", "negative"), counts))


@torch.no_grad()
def repack_routed_expert_weights_(
    codes: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    num_experts, n, k_half = codes.shape
    k = 2 * k_half
    out_codes = codes.view(num_experts, -1)
    out_scales = scales.view(torch.uint8).view(num_experts, -1)
    module = _repack_module()
    for e in range(num_experts):
        module.run(codes[e].clone(), scales[e].clone(), out_codes[e], out_scales[e])
    return (
        codes.view(num_experts, n // 16, k // 64, 32, 16),
        scales.view(torch.uint8).view(num_experts, n // 16, k // 128, 8, 16),
    )


def muse_spark_routed_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: RepackedNvFp4ExpertWeights,
    norm_weight: torch.Tensor,
    eps: float,
    local_expert_offset: int,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = hidden_states.shape[0]
    device = hidden_states.device
    out = torch.empty_like(hidden_states) if out is None else out
    num_pairs = num_tokens * TOP_K
    y = torch.empty((num_pairs, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    if num_tokens == 0:
        return out, y.view(num_tokens, TOP_K, HIDDEN_SIZE)
    scratch = torch.empty(
        (NUM_LOCAL_EXPERTS * (num_tokens + 3) + 2,), dtype=torch.int32, device=device
    )
    inter = torch.empty((num_pairs, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    sum_squares = torch.empty(
        (num_pairs * _ROW_TILES,), dtype=torch.float32, device=device
    )
    token_range = _token_range(num_tokens)
    hot_experts = _HOT_MIN_TOKENS < num_tokens <= _HOT_MAX_TOKENS
    module = _forward_module(token_range)
    module.run(
        hidden_states,
        topk_ids,
        topk_weights,
        weights.w13,
        weights.w13_scale,
        weights.w13_global_scale,
        weights.w2,
        weights.w2_scale,
        weights.w2_global_scale,
        norm_weight,
        scratch,
        inter,
        y,
        sum_squares,
        out,
        local_expert_offset,
        eps,
        _HOT_MIN_PAIRS if hot_experts else 0,
    )
    return out, y.view(num_tokens, TOP_K, HIDDEN_SIZE)
