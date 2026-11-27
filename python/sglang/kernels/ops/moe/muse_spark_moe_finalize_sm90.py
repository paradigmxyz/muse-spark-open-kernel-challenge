"""Standalone SM90 C++20 MoE Post-Expert Norm Finalize + Dual-Slot Static Marlin Scratch Pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_STATIC_CACHE_MAX_M = 512
_STATIC_ALIGN_MAX_M = 32768
_SIDE_CACHE_MAX_M = 64


@dataclass
class MarlinScratchSlot:
    sorted_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_post: torch.Tensor
    cumsum: torch.Tensor
    cache13: torch.Tensor
    cache2: torch.Tensor
    cache_max_m: int
    align_max_m: int
    top_k: int
    size_n: int
    size_k: int
    num_local_experts: int
    dtype: torch.dtype


_MARLIN_SCRATCH_CACHE: dict[tuple[int, bool], MarlinScratchSlot] = {}
_MARLIN_SIDE_STREAMS: set[tuple[int, int]] = set()


def register_marlin_side_stream(
    stream: torch.cuda.Stream, dev_idx: Optional[int] = None
) -> None:
    idx = dev_idx if dev_idx is not None else torch.cuda.current_device()
    _MARLIN_SIDE_STREAMS.add((idx, int(stream.cuda_stream)))


def _is_side_stream(dev_idx: int) -> bool:
    return (dev_idx, int(torch.cuda.current_stream(dev_idx).cuda_stream)) in _MARLIN_SIDE_STREAMS


def _alloc_marlin_scratch_slot(
    device: torch.device,
    *,
    cache_max_m: int,
    align_max_m: int,
    top_k: int,
    size_n: int,
    size_k: int,
    num_local_experts: int,
    dtype: torch.dtype,
) -> MarlinScratchSlot:
    _align_max_bm = 128
    max_padded = align_max_m * top_k + (num_local_experts + 1) * (_align_max_bm - 1)
    max_padded = ((max_padded + _align_max_bm - 1) // _align_max_bm) * _align_max_bm
    sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=device)
    # Worst-case m-block count occurs at block_size_m=8.
    max_m_blocks = (align_max_m * top_k + (num_local_experts + 1) * 7 + 7) // 8 + 4
    expert_ids = torch.empty((max_m_blocks,), dtype=torch.int32, device=device)
    num_post = torch.empty((2,), dtype=torch.int32, device=device)
    cumsum = torch.empty((num_local_experts + 2,), dtype=torch.int32, device=device)
    gemm1_n = 2 * size_n
    cache13 = torch.empty(
        (cache_max_m * top_k * max(gemm1_n, size_k),), dtype=dtype, device=device
    )
    cache2 = torch.empty((cache_max_m * top_k, size_n), dtype=dtype, device=device)
    return MarlinScratchSlot(
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_post=num_post,
        cumsum=cumsum,
        cache13=cache13,
        cache2=cache2,
        cache_max_m=cache_max_m,
        align_max_m=align_max_m,
        top_k=top_k,
        size_n=size_n,
        size_k=size_k,
        num_local_experts=num_local_experts,
        dtype=dtype,
    )


def preallocate_marlin_scratch(
    *,
    device: Optional[torch.device] = None,
    top_k: int = 8,
    size_n: int = 4096,
    size_k: int = 4096,
    num_local_experts: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    side_stream: Optional[torch.cuda.Stream] = None,
) -> None:
    if torch.version.cuda is None or not torch.cuda.is_available():
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if side_stream is not None:
        register_marlin_side_stream(side_stream, dev_idx)
    # Marlin never runs on side_stream (muse_spark joins side_stream before self.experts),
    # so pre-allocate only the main/capture slot (129.3 MiB exact); side_stream allocates lazily if ever called.
    for is_side, cm, am in (
        (False, _STATIC_CACHE_MAX_M, _STATIC_ALIGN_MAX_M),
    ):
        key = (dev_idx, is_side)
        slot = _MARLIN_SCRATCH_CACHE.get(key)
        if (
            slot is None
            or slot.top_k < top_k
            or slot.size_n < size_n
            or slot.size_k < size_k
            or slot.num_local_experts < num_local_experts
            or slot.dtype != dtype
        ):
            _MARLIN_SCRATCH_CACHE[key] = _alloc_marlin_scratch_slot(
                device,
                cache_max_m=cm,
                align_max_m=am,
                top_k=top_k,
                size_n=size_n,
                size_k=size_k,
                num_local_experts=num_local_experts,
                dtype=dtype,
            )


def get_marlin_scratch(
    device: torch.device,
    *,
    num_tokens: int,
    top_k: int,
    size_n: int,
    size_k: int,
    num_local_experts: int,
    dtype: torch.dtype,
    use_main_slot: bool = False,
) -> Optional[MarlinScratchSlot]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    is_side = False if use_main_slot else _is_side_stream(dev_idx)
    key = (dev_idx, is_side)
    slot = _MARLIN_SCRATCH_CACHE.get(key)
    if (
        slot is not None
        and slot.top_k == top_k
        and slot.size_n == size_n
        and slot.size_k == size_k
        and slot.num_local_experts >= num_local_experts
        and slot.dtype == dtype
    ):
        return slot
    if torch.cuda.is_current_stream_capturing():
        return None
    cm = _SIDE_CACHE_MAX_M if is_side else _STATIC_CACHE_MAX_M
    am = max(_STATIC_ALIGN_MAX_M if not is_side else _STATIC_CACHE_MAX_M, num_tokens)
    slot = _alloc_marlin_scratch_slot(
        device,
        cache_max_m=cm,
        align_max_m=am,
        top_k=top_k,
        size_n=size_n,
        size_k=size_k,
        num_local_experts=num_local_experts,
        dtype=dtype,
    )
    _MARLIN_SCRATCH_CACHE[key] = slot
    return slot


@cache_once
def _jit_sm90_moe_finalize_module(hidden_size: int) -> Module:
    args = make_cpp_args(int(hidden_size), is_arch_support_pdl())
    return load_jit(
        "muse_spark_moe_finalize_sm90",
        *args,
        cuda_files=["muse_spark/moe_finalize_sm90.cuh"],
        cuda_wrappers=[
            ("finalize", f"sglang::MuseSparkMoeFinalizeSm90<{args}>::finalize"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def precompile_sm90_moe_finalize(hidden_size: int = 4096) -> None:
    if hidden_size % 2048 == 0:
        _jit_sm90_moe_finalize_module(hidden_size)


def run_sm90_moe_finalize(
    expert_out: torch.Tensor,
    topk_scores: torch.Tensor,
    local_topk_ids: torch.Tensor,
    post_norm_weight: torch.Tensor,
    *,
    eps: float = 1e-8,
    weight_first: bool = True,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_tokens = local_topk_ids.shape[0]
    hidden_size = expert_out.shape[-1]
    if output is None:
        output = torch.empty(
            (num_tokens, hidden_size),
            dtype=torch.bfloat16,
            device=expert_out.device,
        )
    if num_tokens == 0:
        return output
    scores_f32 = (
        topk_scores
        if topk_scores.dtype == torch.float32 and topk_scores.is_contiguous()
        else topk_scores.to(torch.float32).contiguous()
    )
    ids_i32 = (
        local_topk_ids
        if local_topk_ids.dtype == torch.int32 and local_topk_ids.is_contiguous()
        else local_topk_ids.to(torch.int32).contiguous()
    )
    w_bf16 = (
        post_norm_weight
        if post_norm_weight.dtype == torch.bfloat16 and post_norm_weight.is_contiguous()
        else post_norm_weight.to(torch.bfloat16).contiguous()
    )
    exp_2d = expert_out.contiguous().view(-1, hidden_size)
    _jit_sm90_moe_finalize_module(hidden_size).finalize(
        exp_2d, scores_f32, ids_i32, w_bf16, output, float(eps), bool(weight_first)
    )
    return output


@cache_once
def _jit_sm90_moe_finalize_ar_module(hidden_size: int, world_size: int) -> Module:
    args = make_cpp_args(int(hidden_size), int(world_size), is_arch_support_pdl())
    return load_jit(
        "muse_spark_moe_finalize_sm90_ar",
        *args,
        cuda_files=["muse_spark/moe_finalize_sm90.cuh"],
        cuda_wrappers=[
            ("finalize_2shot_ar", f"sglang::MuseSparkMoeFinalizeSm90Ar<{args}>::finalize_2shot_ar"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def precompile_sm90_moe_finalize_ar(hidden_size: int = 4096, world_size: int = 8) -> None:
    if hidden_size == 4096 and world_size in (4, 8):
        _jit_sm90_moe_finalize_ar_module(hidden_size, world_size)


def sm90_moe_finalize_2shot_ar_supported(
    group, num_tokens: int, hidden_size: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if torch.compiler.is_compiling() or not (32 < num_tokens <= 512) or hidden_size != 4096:
        return False
    comm = getattr(group, "ca_comm", None)
    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.override_algo is not None
        or comm.world_size not in (4, 8)
        or comm.config.num_push_blocks < 2
    ):
        return False
    if getattr(group, "_fi_workspace_hint", None) is not None:
        return False
    mscclpp = getattr(group, "pymscclpp_comm", None)
    if mscclpp is not None and not getattr(mscclpp, "disabled", True):
        return False
    req_bytes = 2 * num_tokens * (hidden_size // comm.world_size) * 2
    if req_bytes > comm.max_push_size:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(comm.device)[0] >= 9


def run_sm90_moe_finalize_2shot_ar(
    comm,
    expert_out: torch.Tensor,
    topk_scores: torch.Tensor,
    local_topk_ids: torch.Tensor,
    post_norm_weight: torch.Tensor,
    *,
    eps: float = 1e-8,
    weight_first: bool = True,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_tokens = local_topk_ids.shape[0]
    hidden_size = expert_out.shape[-1]
    if output is None:
        output = torch.empty(
            (num_tokens, hidden_size),
            dtype=torch.bfloat16,
            device=expert_out.device,
        )
    if num_tokens == 0:
        return output
    scores_f32 = (
        topk_scores
        if topk_scores.dtype == torch.float32 and topk_scores.is_contiguous()
        else topk_scores.to(torch.float32).contiguous()
    )
    ids_i32 = (
        local_topk_ids
        if local_topk_ids.dtype == torch.int32 and local_topk_ids.is_contiguous()
        else local_topk_ids.to(torch.int32).contiguous()
    )
    w_bf16 = (
        post_norm_weight
        if post_norm_weight.dtype == torch.bfloat16 and post_norm_weight.is_contiguous()
        else post_norm_weight.to(torch.bfloat16).contiguous()
    )
    exp_2d = expert_out.contiguous().view(-1, hidden_size)
    _jit_sm90_moe_finalize_ar_module(hidden_size, comm.world_size).finalize_2shot_ar(
        comm.obj, exp_2d, scores_f32, ids_i32, w_bf16, output, float(eps), bool(weight_first)
    )
    return output
