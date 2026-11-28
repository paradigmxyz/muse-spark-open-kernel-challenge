"""Multicast all-gather of bf16 column slices fused with the row RMS norm (form 1)."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


def _threads(hidden: int) -> Optional[int]:
    # The row norm's choice (_row_norm_module): the sum order depends on it.
    return next(
        (t for t in (256, 512, 1024, 128, 64, 32) if hidden // 16 % t == 0), None
    )


@cache_once
def _jit_module(hidden: int, world_size: int, threads: int):
    args = make_cpp_args(hidden, world_size, threads, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather_rms_norm",
        *args,
        cuda_files=["muse_spark/all_gather_rms_norm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherRmsNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def all_gather_rms_norm_supported(comm, num_tokens: int, hidden: int, weight) -> bool:
    """Shape and configuration only, so every rank decides alike."""
    return (
        1 <= num_tokens <= 2048
        and torch.cuda.get_device_capability(comm.device) == (9, 0)
        and hidden % 512 == 0
        and _threads(hidden) is not None
        and (
            weight is None
            or (weight.dtype == torch.bfloat16 and tuple(weight.shape) == (hidden,))
        )
    )


def all_gather_rms_norm(comm, local: torch.Tensor, weight, eps: float) -> torch.Tensor:
    hidden = local.shape[1] * comm.world_size
    out = torch.empty(local.shape[0], hidden, dtype=torch.bfloat16, device=local.device)
    w = None if weight is None else weight.detach()
    _jit_module(hidden, comm.world_size, _threads(hidden)).run(
        comm.obj, local.contiguous(), w, out, float(eps)
    )
    return out
