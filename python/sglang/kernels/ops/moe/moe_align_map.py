from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    is_musa_runtime,
    load_jit,
    make_cpp_args,
)

_MAX_PAIRS = 2048
_MAX_BUCKETS = 2048
_MAX_SMEM_BYTES = 47 * 1024


def _shape(numel: int) -> tuple:
    threads = 256 if numel <= 256 else 512 if numel <= 512 else 1024
    return threads, -(-numel // threads)


def _smem_bytes(threads: int, rounds: int, num_buckets: int) -> int:
    return (threads // 32 * rounds * num_buckets + 1) // 2 * 4 + num_buckets * 4


def moe_align_map_supported(numel: int, num_buckets: int) -> bool:
    if is_hip_runtime() or is_musa_runtime():
        return False
    return (
        0 < numel <= _MAX_PAIRS
        and num_buckets <= _MAX_BUCKETS
        and _smem_bytes(*_shape(numel), num_buckets) <= _MAX_SMEM_BYTES
    )


@cache_once
def _jit_moe_align_map_module(threads: int, rounds: int):
    args = make_cpp_args(threads, rounds, is_arch_support_pdl())
    return load_jit(
        "moe_align_map",
        *args,
        cuda_files=["moe/moe_align_map.cuh"],
        cuda_wrappers=[("run", f"AlignMapKernel<{args}>::run")],
    )


def moe_align_map_build() -> None:
    if is_hip_runtime() or is_musa_runtime():
        return
    for numel in (256, 512, 1024, _MAX_PAIRS):
        _jit_moe_align_map_module(*_shape(numel))


def moe_align_map(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    mapped_topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    replica: torch.Tensor,
    hist: Optional[torch.Tensor] = None,
) -> None:
    ids = topk_ids.view(-1)
    if ids.numel() == 0:
        raise ValueError(
            "moe_align_map: no pairs (moe_align_map_supported needs numel > 0)"
        )
    _jit_moe_align_map_module(*_shape(ids.numel())).run(
        ids,
        expert_map,
        mapped_topk_ids.view(-1),
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        num_experts + 1,
        block_size,
        replica,
        hist,
    )
