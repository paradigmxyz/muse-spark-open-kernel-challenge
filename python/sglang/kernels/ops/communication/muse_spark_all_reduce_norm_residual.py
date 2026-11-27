"""Hopper TP8 all-reduce with Muse's unchanged row-norm epilogue."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import _launch_config
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _device_capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability()


def all_reduce_norm_residual_feasible(
    comm: CustomAllReduceV2, num_tokens: int, hidden_size: int
) -> bool:
    """Physical capacity only. Startup admission is a separate requirement."""
    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.world_size == 8
        and _device_capability() == (9, 0)
        and hidden_size in (4096, 8192)
        and 0 < num_tokens <= 256
        and comm.config.num_push_blocks >= 2
        and num_tokens * (hidden_size // 8) * 20 <= comm.max_push_size
    )


def all_reduce_norm_residual_supported(
    comm: CustomAllReduceV2, num_tokens: int, hidden_size: int
) -> bool:
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_AR_NORM_FUSION.get()
        and (hidden_size, num_tokens) in getattr(comm, "_muse_ar_norm_shapes", ())
        and all_reduce_norm_residual_feasible(comm, num_tokens, hidden_size)
    )


@cache_once
def _jit_module(
    hidden_size: int, world_size: int, num_threads: int, prefetch_weights: bool
) -> Module:
    args = make_cpp_args(
        hidden_size,
        world_size,
        num_threads,
        is_arch_support_pdl(),
        prefetch_weights,
    )
    return load_jit(
        "muse_spark_all_reduce_norm_residual",
        *args,
        cuda_files=["muse_spark/all_reduce_norm_residual.cuh"],
        cuda_wrappers=[
            ("run_std", f"MuseSparkAllReduceNormResidual<{args}, false, false>::run"),
            (
                "run_std_router",
                f"MuseSparkAllReduceNormResidual<{args}, false, true>::run",
            ),
            ("run_scale", f"MuseSparkAllReduceNormResidual<{args}, true, false>::run"),
            (
                "run_scale_router",
                f"MuseSparkAllReduceNormResidual<{args}, true, true>::run",
            ),
        ],
    )


def preflight_all_reduce_norm_residual(
    comm: CustomAllReduceV2, num_tokens: int, hidden_size: int
) -> None:
    threads, prefetch = _launch_config(hidden_size, num_tokens)
    _jit_module(hidden_size, comm.world_size, threads, prefetch)


def all_reduce_norm_residual(
    comm: CustomAllReduceV2,
    branch: torch.Tensor,
    stream: torch.Tensor,
    *,
    post_eps: float,
    pre_eps: float,
    post_norm_is_input_scale: bool = False,
    post_weight: torch.Tensor | None = None,
    pre_weight: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    want_router: bool = False,
    output: torch.Tensor | None = None,
    new_stream_out: torch.Tensor | None = None,
    router_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Use only after admission, except while executing the startup trials."""
    if (
        branch.ndim != 2
        or branch.dtype != torch.bfloat16
        or stream.dtype != torch.float32
        or stream.shape != branch.shape
        or stream.device != branch.device
        or not branch.is_cuda
        or not branch.is_contiguous()
        or not stream.is_contiguous()
    ):
        raise ValueError("Muse AR/norm requires contiguous CUDA BF16/FP32 matrices")
    m, hidden = branch.shape
    if not all_reduce_norm_residual_feasible(comm, m, hidden):
        raise ValueError(f"Muse AR/norm has no TP8 push capacity for {(m, hidden)}")
    if output is None:
        output = torch.empty_like(branch)
    if new_stream_out is None:
        new_stream_out = torch.empty_like(stream)
    if want_router and router_out is None:
        router_out = torch.empty_like(stream)
    if not want_router:
        router_out = None
    threads, prefetch = _launch_config(hidden, m)
    module = _jit_module(hidden, comm.world_size, threads, prefetch)
    fn = getattr(
        module,
        ("run_scale" if post_norm_is_input_scale else "run_std")
        + ("_router" if want_router else ""),
    )
    fn(
        comm.obj,
        branch,
        stream,
        output,
        new_stream_out,
        router_out,
        post_weight,
        pre_weight,
        alpha,
        beta,
        float(post_eps),
        float(pre_eps),
        comm.uses_one_shot_push(branch.numel() * branch.element_size()),
    )
    return output, new_stream_out, router_out
