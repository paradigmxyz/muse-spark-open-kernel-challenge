"""MuseSpark post-expert finalize fused into the MoE all-reduce, for small batches (see
``muse_spark/finalize_all_reduce.cuh``).

``finalize_all_reduce(comm, y, scores, ids, weight, eps)`` equals
``all_reduce(fused_post_expert_norm_weighted_sum(y, scores, weight, eps, weight_first=True,
slot_expert_ids=ids))`` with the one-shot push all-reduce: the same FP32 arithmetic and BF16 rounding
points; only the summation order of each slot's sum of squares differs from the Triton finalize.
"""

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

_HIDDEN = 4096
_TOP_K = 8


@cache_once
def _jit_module(hidden: int, top_k: int, world_size: int) -> Module:
    args = make_cpp_args(hidden, top_k, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_finalize_all_reduce",
        *args,
        cuda_files=["muse_spark/finalize_all_reduce.cuh"],
        cuda_wrappers=[("run", f"MuseSparkFinalizeAllReduce<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def finalize_all_reduce_supported(
    comm: Optional["CustomAllReduceV2"], num_tokens: int, hidden: int, top_k: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size >= 2
        and hidden == _HIDDEN
        and top_k == _TOP_K
        and 1 <= num_tokens <= comm.config.num_push_blocks
        and num_tokens * hidden * 2 <= comm.max_push_size
    )


def finalize_all_reduce(
    comm: "CustomAllReduceV2",
    expert_outputs: torch.Tensor,
    topk_scores: torch.Tensor,
    slot_expert_ids: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    num_tokens, top_k, hidden = expert_outputs.shape
    out = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=expert_outputs.device)
    _jit_module(hidden, top_k, comm.world_size).run(
        comm.obj,
        expert_outputs.contiguous(),
        topk_scores.to(torch.float32).contiguous(),
        slot_expert_ids.to(torch.int32).contiguous(),
        norm_weight.to(torch.bfloat16).contiguous(),
        out,
        eps,
    )
    return out
