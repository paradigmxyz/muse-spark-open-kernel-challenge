"""Multicast pooler all-gather fused with RMSNorm before FP4 quantization."""

from __future__ import annotations

import os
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

_HIDDEN_SIZE = 4096
_NUM_THREADS = 256
_MAX_TOKENS = 256  # Include load-32's 8-wide verify batch.


def all_gather_rms_norm_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and 0 < num_tokens <= _MAX_TOKENS
        and hidden_size == _HIDDEN_SIZE
        and hidden_size % (comm.world_size * 16) == 0
        and num_tokens * hidden_size * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 2
        and torch.cuda.get_device_capability() == (9, 0)
        and os.environ.get("SGLANG_OKC_POOLER_AG_NORM", "1") != "0"
    )


@cache_once
def _jit_module(hidden_size: int, world_size: int) -> Module:
    args = make_cpp_args(
        hidden_size, world_size, _NUM_THREADS, is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_all_gather_rms_norm",
        *args,
        cuda_files=["muse_spark/all_gather_rms_norm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherRmsNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def all_gather_rms_norm(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    num_tokens = local.shape[0]
    hidden_size = local.shape[1] * comm.world_size
    normed = torch.empty(
        num_tokens, hidden_size, dtype=local.dtype, device=local.device
    )
    _jit_module(hidden_size, comm.world_size).run(
        comm.obj,
        local.contiguous(),
        weight.contiguous(),
        normed,
        float(eps),
    )
    return normed
