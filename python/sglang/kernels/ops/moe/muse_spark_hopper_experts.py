"""Hopper persistent W4A16 experts (csrc/moe/muse_spark_hopper_experts.cuh).

The kernel retains BF16 GEMM boundaries, every local route, FP32 reductions,
and Muse's per-expert normalization before the weighted sum.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

# Tokens per call of the decode / verify instance and of the prefill instance;
# 2048 is the largest batch whose plan fits in shared memory.
MAX_TOKENS = 256
LARGE_MAX_TOKENS = 2048


@cache_once
def _module():
    module = load_jit(
        "muse_spark_hopper_experts",
        cuda_files=["moe/muse_spark_hopper_experts.cuh"],
        cuda_wrappers=[
            ("initialize", "muse_hopper_experts_init"),
            ("run", "muse_hopper_experts"),
        ],
    )
    return module


@cache_once
def _large_module(max_tokens: int):
    return load_jit(
        "muse_spark_hopper_experts_large",
        max_tokens,
        cuda_files=["moe/muse_spark_hopper_experts.cuh"],
        cuda_wrappers=[
            ("initialize", "muse_hopper_experts_large_init"),
            ("run", "muse_hopper_experts_large"),
        ],
        extra_cuda_cflags=[f"-DVX_MMAX={max_tokens}"],
    )


class HopperExpertScratch:
    """Scratch for sequential expert calls on one model execution stream."""

    def __init__(self, device: torch.device):
        self.gathered = torch.empty((2688, 4096), dtype=torch.bfloat16, device=device)
        self.intermediate = torch.empty_like(self.gathered)
        self.partial = torch.empty((2048, 4096), dtype=torch.float32, device=device)
        self.counters = torch.zeros(673, dtype=torch.int32, device=device)
        self.grid = torch.cuda.get_device_properties(device).multi_processor_count
        with torch.cuda.device(device):
            self.module = _module()
            self.module.initialize()


class HopperExpertLargeScratch:
    """Scratch of the large-batch instance, sized for every route being local."""

    def __init__(self, device: torch.device, max_tokens: int = LARGE_MAX_TOKENS):
        routes = 8 * max_tokens
        jobs = 32 + routes // 64 + 16
        self.max_tokens = max_tokens
        self.gathered = torch.empty(
            (routes + 32 * 8, 4096), dtype=torch.bfloat16, device=device
        )
        self.intermediate = torch.empty(
            (routes + 8 * jobs, 4096), dtype=torch.bfloat16, device=device
        )
        self.partial = torch.empty((routes, 4096), dtype=torch.bfloat16, device=device)
        self.route_slots = torch.empty(routes, dtype=torch.int32, device=device)
        self.counters = torch.zeros(
            2 * (16 + 4 * jobs) + 1, dtype=torch.int32, device=device
        )
        self.grid = torch.cuda.get_device_properties(device).multi_processor_count
        with torch.cuda.device(device):
            self.module = _large_module(max_tokens)
            self.module.initialize()


def _pre_norm_args(pre_norm: Optional[tuple]) -> tuple:
    if pre_norm is None:
        return None, 0.0
    weight, eps = pre_norm
    assert weight.dtype == torch.bfloat16 and weight.shape == (4096,) and weight.is_contiguous()
    return weight, float(eps)


def _check_inputs(w_a, w_b, gs_a, gs_b, norm_weight, x, local_ids, scores, max_tokens):
    tokens, hidden = x.shape
    assert hidden == 4096 and 0 < tokens <= max_tokens
    assert x.dtype == norm_weight.dtype == torch.bfloat16
    assert local_ids.dtype == torch.int32 and scores.dtype == torch.float32
    assert local_ids.shape == scores.shape == (tokens, 8)
    assert norm_weight.shape == (hidden,)
    assert gs_a.dtype == gs_b.dtype == torch.float32
    assert 0 < gs_a.numel() == gs_b.numel() <= 32
    assert all(
        t.is_contiguous() and t.device == x.device
        for t in (w_a, w_b, gs_a, gs_b, norm_weight, x, local_ids, scores)
    )


def run_hopper_experts(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    gs_a: torch.Tensor,
    gs_b: torch.Tensor,
    norm_weight: torch.Tensor,
    x: torch.Tensor,
    local_ids: torch.Tensor,
    scores: torch.Tensor,
    scratch: HopperExpertScratch,
    eps: float = 1e-8,
    first_expert: int = 0,
    pre_norm: Optional[tuple] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``local_ids``: expert ids, this rank's experts being ``first_expert`` ..
    ``first_expert + gs_a.numel() - 1`` (any other id, e.g. -1, is not local).
    ``pre_norm``: optional ``(weight, eps)`` RMS norm of ``x`` applied as the
    kernel gathers its rows (torch.nn.functional.rms_norm's arithmetic)."""
    _check_inputs(w_a, w_b, gs_a, gs_b, norm_weight, x, local_ids, scores, MAX_TOKENS)
    out = torch.empty_like(x) if out is None else out
    scratch.module.run(
        w_a,
        w_b,
        gs_a,
        gs_b,
        norm_weight,
        x,
        local_ids,
        scores,
        scratch.gathered,
        scratch.intermediate,
        scratch.partial,
        scratch.counters,
        out,
        *_pre_norm_args(pre_norm),
        gs_a.numel(),
        first_expert,
        scratch.grid,
        eps,
    )
    return out


def run_hopper_experts_large(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    gs_a: torch.Tensor,
    gs_b: torch.Tensor,
    norm_weight: torch.Tensor,
    x: torch.Tensor,
    local_ids: torch.Tensor,
    scores: torch.Tensor,
    scratch: HopperExpertLargeScratch,
    out: torch.Tensor,
    eps: float = 1e-8,
    first_expert: int = 0,
) -> torch.Tensor:
    """:func:`run_hopper_experts` for up to ``scratch.max_tokens`` tokens."""
    _check_inputs(
        w_a, w_b, gs_a, gs_b, norm_weight, x, local_ids, scores, scratch.max_tokens
    )
    assert out.shape == x.shape and out.dtype == x.dtype and out.is_contiguous()
    scratch.module.run(
        w_a,
        w_b,
        gs_a,
        gs_b,
        norm_weight,
        x,
        local_ids,
        scores,
        scratch.gathered,
        scratch.intermediate,
        scratch.partial,
        scratch.counters,
        out,
        scratch.route_slots,
        *_pre_norm_args(None),
        gs_a.numel(),
        first_expert,
        scratch.grid,
        eps,
    )
    return out
