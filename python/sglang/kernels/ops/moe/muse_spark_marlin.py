"""Routing metadata for Muse Spark's locally executed Marlin experts."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)



_ADAPTIVE_MIN_ROUTES = 1024
_ADAPTIVE_MAX_ROUTES = 16 * 256


@cache_once
def _jit_local_align_module(dtype: torch.dtype, single_token: bool):
    if single_token:
        args = make_cpp_args(dtype, is_arch_support_pdl())
        return load_jit(
            "muse_spark_align_local_single_token",
            *args,
            cuda_files=["moe/align_single_token.cuh"],
            cuda_wrappers=[("run", f"AlignLocalSingleTokenKernel<{args}>::run")],
            extra_cuda_cflags=["-O3"],
        )
    args = make_cpp_args(dtype)
    return load_jit(
        "muse_spark_align_local_experts",
        *args,
        cuda_files=["moe/moe_align_kernel.cu"],
        cuda_wrappers=[("run", f"MoeAlignLocalExpertsKernel<{args}>::run")],
    )


def localize_and_align_expert_ids(
    topk_ids: torch.Tensor, local_start: int, local_count: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Produce local IDs and block alignment in one launch when supported.

    The first result is a contiguous int32 tensor with the original route
    shape. The other results match the one-token or small-batch aligner,
    including the padded route count and inactive-block prefix length.
    """
    num_tokens, topk = topk_ids.shape
    numel = topk_ids.numel()
    if (
        not topk_ids.is_cuda
        or torch.version.cuda is None
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or numel == 0
        or numel >= 1024
        or block_size <= 0
        or local_count <= 0
        or local_start < 0
        or local_start + local_count > 0x7FFFFFFF
    ):
        return None

    single_token = num_tokens == 1 and topk <= 32
    num_buckets = local_count + 1
    if single_token:
        max_padded = topk * block_size
    elif num_buckets <= 64:
        max_padded = (
            numel * block_size
            if numel < num_buckets
            else numel + num_buckets * (block_size - 1)
        )
        max_padded = triton.cdiv(max_padded, 4) * 4
    else:
        return None

    if max_padded > 0x7FFFFFFF:
        return None

    device = topk_ids.device
    local_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=device)
    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
    expert_ids = torch.empty(
        triton.cdiv(max_padded, block_size), dtype=torch.int32, device=device
    )
    num_post = torch.empty(2, dtype=torch.int32, device=device)
    _jit_local_align_module(topk_ids.dtype, single_token).run(
        topk_ids,
        local_ids,
        sorted_ids,
        expert_ids,
        num_post,
        block_size,
        local_start,
        local_count,
    )
    return local_ids, sorted_ids, expert_ids, num_post


@cache_once
def _jit_adaptive_local_align_module(dtype: torch.dtype):
    args = make_cpp_args(dtype)
    return load_jit(
        "muse_spark_align_local_experts_adaptive",
        *args,
        cuda_files=["moe/moe_align_kernel.cu"],
        cuda_wrappers=[("run", f"MoeAlignLocalExpertsAdaptiveKernel<{args}>::run")],
    )


def localize_and_align_expert_ids_adaptive(
    topk_ids: torch.Tensor,
    local_start: int,
    local_count: int,
    fallback_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Align one local route table with a device-selected Marlin block size.

    Returns local IDs, sorted IDs, block experts, the aligned int32 count pair,
    and an int32[1] selected block size. The choice is refreshed on each call,
    including graph replay. Tile 32 requires at most 1.5 local routes per input
    token and at most 32 routes on every local expert.
    """
    numel = topk_ids.numel()
    if (
        topk_ids.ndim != 2
        or not topk_ids.is_cuda
        or torch.version.cuda is None
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not _ADAPTIVE_MIN_ROUTES <= numel <= _ADAPTIVE_MAX_ROUTES
        or topk_ids.shape[1] != 8
        or local_count != 32
        or fallback_block_size not in (48, 64)
        or local_start < 0
        or local_start + local_count > 0x7FFFFFFF
    ):
        return None

    num_buckets = local_count + 1
    padded_sizes = [
        triton.cdiv(numel + num_buckets * (block - 1), 4) * 4
        for block in (32, fallback_block_size)
    ]
    max_blocks = max(
        triton.cdiv(padded, block)
        for padded, block in zip(padded_sizes, (32, fallback_block_size))
    )
    device = topk_ids.device
    local_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=device)
    sorted_ids = torch.empty(max(padded_sizes), dtype=torch.int32, device=device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
    num_post = torch.empty(2, dtype=torch.int32, device=device)
    selected_block_size = torch.empty(1, dtype=torch.int32, device=device)
    _jit_adaptive_local_align_module(topk_ids.dtype).run(
        topk_ids,
        local_ids,
        sorted_ids,
        expert_ids,
        num_post,
        selected_block_size,
        fallback_block_size,
        local_start,
        local_count,
    )
    return local_ids, sorted_ids, expert_ids, num_post, selected_block_size


@triton.jit
def _localize_expert_ids_kernel(
    ids_ptr,
    local_ids_ptr,
    TOPK: tl.constexpr,
    STRIDE_TOKEN: tl.constexpr,
    STRIDE_SLOT: tl.constexpr,
    LOCAL_START: tl.constexpr,
    LOCAL_COUNT: tl.constexpr,
    num_ids,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_ids
    ids = tl.load(
        ids_ptr + offsets // TOPK * STRIDE_TOKEN + offsets % TOPK * STRIDE_SLOT,
        mask=mask,
        other=-1,
    )
    local = (ids >= LOCAL_START) & (ids < LOCAL_START + LOCAL_COUNT)
    tl.store(local_ids_ptr + offsets, tl.where(local, ids - LOCAL_START, -1), mask)


def localize_expert_ids(
    topk_ids: torch.Tensor, local_start: int, local_count: int
) -> torch.Tensor:
    """Map a contiguous expert partition to int32 local IDs in one launch.

    Nonlocal experts and negative padding IDs become -1. Strided routing
    tensors are read directly, and the caller's global IDs remain available
    for routed-expert capture. The partition is determined by the model's EP
    placement, independently of token count and routing distribution.
    """
    local_ids = torch.empty(topk_ids.shape, device=topk_ids.device, dtype=torch.int32)
    if topk_ids.numel() == 0:
        return local_ids
    _localize_expert_ids_kernel[(triton.cdiv(topk_ids.numel(), 256),)](
        topk_ids,
        local_ids,
        TOPK=topk_ids.shape[1],
        STRIDE_TOKEN=topk_ids.stride(0),
        STRIDE_SLOT=topk_ids.stride(1),
        LOCAL_START=local_start,
        LOCAL_COUNT=local_count,
        num_ids=topk_ids.numel(),
        BLOCK=256,
    )
    return local_ids
