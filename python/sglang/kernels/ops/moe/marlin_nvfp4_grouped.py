"""Grouped route GEMM over Marlin-packed NVFP4 MoE weights (SM90, BF16 activations).

``nvfp4_grouped.cuh`` gives one CTA an expert and a strip of 128 output columns,
streams the strip's packed weights through K once and multiplies each decoded
fragment (register-A wgmma) with up to 128 of the expert's routed rows.

Numerics: each BF16 weight operand is Marlin's bit for bit (the bit operations of
``dequant.h`` and ``__hmul2``); accumulation is tensor-core FP32, as Marlin's; the
epilogue keeps Marlin's two rounding points (FP32 -> BF16, then the BF16 global
scale). Only the summation order over K differs.

The caller's aligner output is read as is (any block size, ascending
``expert_ids``, padding rows skipped). At most 256 experts per call.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# Shape constraints of the kernel: N is split into 128-column strips, K is
# streamed 64 at a time.
GROUPED_STRIP_N = 128
GROUPED_STAGE_K = 64
# Pipeline depth: four stages of 21 KiB each, so that two CTAs fit one SM.
GROUPED_STAGES = 4
# Experts per call: a CTA ranks every expert by its route blocks in shared memory.
GROUPED_MAX_EXPERTS = 256


@cache_once
def _jit_module(stages: int) -> Module:
    return load_jit(
        "marlin_nvfp4_grouped",
        str(stages),
        cuda_files=["gemm/marlin_moe/nvfp4_grouped.cuh"],
        cuda_wrappers=[("run", f"sglang::nvfp4_grouped::Grouped<{stages}>::run")],
    )


_READY: dict = {}


def grouped_moe_kernel_ready(device: torch.device) -> bool:
    """Compile and load the kernel once per process; False keeps Marlin.

    Building is host-only (no stream work), so this is safe under graph capture.
    A failure warns once and sticks for the process; ranks may then disagree,
    which is safe: both paths compute the same values and run no collective.
    """
    key = device.index
    ready = _READY.get(key)
    if ready is not None:
        return ready
    try:
        _jit_module(GROUPED_STAGES)
        ready = True
    except Exception as exc:  # noqa: BLE001 - any failure keeps Marlin
        logger.warning(
            "Grouped NVFP4 MoE kernel unavailable (%s: %s); using Marlin for "
            "all route GEMMs in this process.",
            type(exc).__name__,
            exc,
        )
        ready = False
    _READY[key] = ready
    return ready


def grouped_shape_supported(
    size_n: int, size_k: int, num_experts: Optional[int] = None
) -> bool:
    return (
        size_n % GROUPED_STRIP_N == 0
        and size_k % GROUPED_STAGE_K == 0
        and (num_experts is None or num_experts <= GROUPED_MAX_EXPERTS)
    )


@debug_kernel_api
def nvfp4_marlin_grouped_moe_gemm(
    a: torch.Tensor,
    c_or_none: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias_or_none: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    b_zeros_or_none: Optional[torch.Tensor],
    g_idx_or_none: Optional[torch.Tensor],
    perm_or_none: Optional[torch.Tensor],
    workspace: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    moe_block_size: int,
    top_k: int,
    mul_topk_weights: bool,
    is_ep: bool,
    b_q_type=None,
    size_m: int = 0,
    size_n: int = 0,
    size_k: int = 0,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = True,
    is_zp_float: bool = False,
    expert_ids_are_sorted: bool = False,
    zero_inactive_output: bool = False,
    has_inactive_prefix_count: bool = False,
) -> torch.Tensor:
    """Drop-in for ``moe_wna16_marlin_gemm`` on BF16 NVFP4 (group 16) weights.

    Supports the configuration Marlin's NVFP4 MoE callers use without bias,
    zero points, act-order or top-k weighting, with local expert ids
    (``is_ep=False``) whose blocks ascend. Rows of other experts and padding
    rows are left untouched, like Marlin.
    """
    del workspace, topk_weights, b_q_type, use_fp32_reduce, expert_ids_are_sorted
    if (
        b_bias_or_none is not None
        or b_zeros_or_none is not None
        or (g_idx_or_none is not None and g_idx_or_none.numel() > 0)
        or (perm_or_none is not None and perm_or_none.numel() > 0)
        or mul_topk_weights
        or is_ep
        or use_atomic_add
        or is_zp_float
        or zero_inactive_output
        or has_inactive_prefix_count
        or not is_k_full
    ):
        raise ValueError("Grouped NVFP4 MoE GEMM supports the plain NVFP4 path only")
    if a.dtype != torch.bfloat16 or b_scales.size(1) * 16 != size_k:
        raise ValueError("Grouped NVFP4 MoE GEMM needs BF16 activations and group 16")
    if not grouped_shape_supported(size_n, size_k, b_q_weight.size(0)):
        raise ValueError(f"unsupported shape N={size_n}, K={size_k}")
    c = c_or_none
    if c is None:
        c = torch.zeros((size_m * top_k, size_n), dtype=a.dtype, device=a.device)
    if size_m == 0:
        return c
    assert a.is_contiguous() and c.is_contiguous() and global_scale.is_contiguous()
    assert b_q_weight.is_contiguous() and b_scales.is_contiguous()
    assert global_scale.dtype == torch.bfloat16
    _jit_module(GROUPED_STAGES).run(
        a,
        b_q_weight,
        b_scales.view(torch.uint8),
        global_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        c,
        size_n,
        size_k,
        size_m * top_k,
        top_k,
        moe_block_size,
    )
    return c
