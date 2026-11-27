"""NVFP4 expert GEMMs for Hopper (SM90): wgmma over the Marlin-packed weights.

Numerics: the dequantized weights, the FP32 accumulation and the two rounding
steps of the epilogue are Marlin's; the activation is ``silu_and_mul`` itself.
Only the order of the FP32 additions over K differs, so outputs match Marlin
up to that and are run-to-run deterministic.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

ROW_ALIGN = 8
MAX_LOCAL_EXPERTS = 64
_PLAN_INTS = 2 * MAX_LOCAL_EXPERTS + 2
_STAGE_K = 256
_ITEM_TOKENS = 128
_QUAD_K = 64

MIN_ROUTES_PER_EXPERT = 12

_build_failed = False


@cache_once
def _jit_module() -> Module:
    module = load_jit(
        "muse_spark_fp4_wgmma",
        cuda_files=["gemm/muse_spark_fp4_wgmma.cuh"],
        cuda_wrappers=[
            ("gather", "muse_spark_fp4_wgmma_gather"),
            ("gate_up", "muse_spark_fp4_wgmma_gemm<false>"),
            ("down", "muse_spark_fp4_wgmma_gemm<true>"),
        ],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )
    logger.info(
        "NVFP4 experts use the wgmma kernel from a mean of %d routes per expert",
        MIN_ROUTES_PER_EXPERT,
    )
    return module


def fp4_wgmma_supported(
    capability: Optional[Tuple[int, int]],
    dtype: torch.dtype,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> bool:
    """Whether the kernel covers this device and these expert shapes."""
    return (
        capability == (9, 0)
        and dtype == torch.bfloat16
        and 1 <= num_local_experts <= MAX_LOCAL_EXPERTS
        and hidden_size % _STAGE_K == 0
        and intermediate_size % _STAGE_K == 0
        and min(hidden_size, intermediate_size) >= 2 * _STAGE_K
    )


def fp4_wgmma_available(
    capability: Optional[Tuple[int, int]],
    dtype: torch.dtype,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> bool:
    """``fp4_wgmma_supported`` and the module builds here; never raises."""
    global _build_failed
    if _build_failed or not fp4_wgmma_supported(
        capability, dtype, num_local_experts, hidden_size, intermediate_size
    ):
        return False
    try:
        _jit_module()
    except Exception as error:  # noqa: BLE001
        _build_failed = True
        logger.warning(
            "NVFP4 wgmma expert kernel is unavailable, keeping Marlin: %s", error
        )
        return False
    return True


def fp4_wgmma_pays_off(num_tokens: int, top_k: int, num_routed_experts: int) -> bool:
    """Whether a batch is large enough for the wgmma path."""
    num_routes = num_tokens * top_k
    return num_routes >= max(
        MIN_ROUTES_PER_EXPERT * num_routed_experts, _ITEM_TOKENS
    )


def quad_order(size: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """The column held at each position of a quad-ordered row of ``size`` columns."""
    assert size % _QUAD_K == 0
    p = torch.arange(_QUAD_K, device=device)
    s, h, t, i = p >> 4, (p >> 3) & 1, (p >> 1) & 3, p & 1
    column = 16 * t + 8 * h + 2 * s + i
    base = torch.arange(0, size, _QUAD_K, device=device)
    return (base[:, None] + column[None, :]).reshape(-1)


def sorted_rows(sorted_token_ids: torch.Tensor, expert_ids: torch.Tensor) -> int:
    """Rows the sorted-row buffers need: every row the alignment may have used."""
    return (
        min(sorted_token_ids.numel(), expert_ids.numel() * ROW_ALIGN)
        // ROW_ALIGN
        * ROW_ALIGN
    )


def fp4_wgmma_gather(
    x: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    x_sorted: torch.Tensor,
) -> torch.Tensor:
    """Write ``x`` in sorted-row, quad-ordered form and return the GEMM plan."""
    plan = torch.empty(_PLAN_INTS, dtype=torch.int32, device=x.device)
    _jit_module().gather(
        x, sorted_token_ids, expert_ids, num_tokens_post_padded, x_sorted, plan, top_k
    )
    return plan


def _at_8_bytes(ids: torch.Tensor) -> torch.Tensor:
    if ids.data_ptr() % 8 == 0:
        return ids
    aligned = torch.empty(ids.numel() + 1, dtype=ids.dtype, device=ids.device)
    aligned = aligned[aligned.data_ptr() % 8 // 4 :][: ids.numel()]
    return aligned.copy_(ids)


def fp4_wgmma_gemm(
    x_sorted: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    plan: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    out: torch.Tensor,
    num_routes: int,
    *,
    down: bool,
) -> torch.Tensor:
    """One expert GEMM over the sorted rows."""
    module = _jit_module()
    fn = module.down if down else module.gate_up
    fn(
        x_sorted,
        b_q_weight,
        b_scales,
        global_scale,
        plan,
        _at_8_bytes(sorted_token_ids),
        out,
        num_routes,
    )
    return out


def fp4_wgmma_expert_outputs(
    hidden_states: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Gate-up GEMM, SiLU and down GEMM of the local routes."""
    from sglang.kernels.ops.activation.activation import silu_and_mul

    num_tokens, size_k = hidden_states.shape
    num_routes = num_tokens * top_k
    size_n = w13_weight_scale.shape[2] // 2
    rows = sorted_rows(sorted_token_ids, expert_ids)

    buffer_a = torch.empty(
        (rows * max(size_k, size_n),),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    buffer_b = torch.empty(
        (rows * max(2 * size_n, size_k),),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    x_sorted = buffer_a[: rows * size_k].view(rows, size_k)
    plan = fp4_wgmma_gather(
        hidden_states,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        x_sorted,
    )
    gate_up = fp4_wgmma_gemm(
        x_sorted,
        w13_weight,
        w13_weight_scale,
        w13_weight_scale_2,
        plan,
        sorted_token_ids,
        buffer_b[: rows * 2 * size_n].view(rows, 2 * size_n),
        num_routes,
        down=False,
    )
    act = silu_and_mul(
        gate_up,
        buffer_a[: rows * size_n].view(rows, size_n),
        expert_ids=expert_ids,
        expert_step=ROW_ALIGN,
        sorted_token_ids=sorted_token_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        num_valid_tokens=num_routes,
    )
    return fp4_wgmma_gemm(
        act,
        w2_weight,
        w2_weight_scale,
        w2_weight_scale_2,
        plan,
        sorted_token_ids,
        buffer_b[: num_routes * size_k].view(num_routes, size_k),
        num_routes,
        down=True,
    )
