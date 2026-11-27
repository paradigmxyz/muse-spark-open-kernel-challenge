"""Fused post-expert RMSNorm + weighted sum + multicast push AR for SM90 MoE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

_max_fused_tokens: int = 0
_off_reason: Optional[str] = None


def set_marlin_finalize_ar_max_tokens(max_tokens: int) -> None:
    global _max_fused_tokens
    _max_fused_tokens = int(max_tokens)


def disable_marlin_finalize_ar(reason: str) -> None:
    global _max_fused_tokens, _off_reason
    _max_fused_tokens = 0
    _off_reason = reason


def marlin_finalize_ar_off_reason() -> Optional[str]:
    return _off_reason


@cache_once
def _jit_module(hidden_size: int, top_k: int, world_size: int) -> Module:
    args = make_cpp_args(hidden_size, top_k, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_marlin_finalize_push_ar",
        *args,
        cuda_files=["muse_spark/marlin_finalize_push_ar.cuh"],
        cuda_wrappers=[("run", f"MuseSparkMarlinFinalizePushAR<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def marlin_finalize_ar_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    return (
        _off_reason is None
        and 0 < num_tokens <= _max_fused_tokens
        and hidden_size == 4096
        and isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and num_tokens * hidden_size * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 1
    )


def marlin_finalize_push_ar(
    comm: CustomAllReduceV2,
    expert_outputs: torch.Tensor,
    topk_scores: torch.Tensor,
    local_topk_ids: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    weight_first: bool,
) -> torch.Tensor:
    num_tokens, top_k, hidden_size = expert_outputs.shape
    out = torch.empty(
        (num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device=expert_outputs.device,
    )
    scores_f32 = (
        topk_scores.contiguous()
        if topk_scores.dtype == torch.float32
        else topk_scores.to(torch.float32).contiguous()
    )
    ids_i32 = (
        local_topk_ids.contiguous()
        if local_topk_ids.dtype == torch.int32
        else local_topk_ids.to(torch.int32).contiguous()
    )
    _jit_module(hidden_size, top_k, comm.world_size).run(
        comm.obj,
        expert_outputs.contiguous(),
        scores_f32,
        ids_i32,
        norm_weight.contiguous(),
        out,
        float(eps),
        bool(weight_first),
    )
    return out
