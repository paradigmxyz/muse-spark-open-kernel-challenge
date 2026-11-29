"""Multicast one-shot all-reduce fused with the attention norm-residual boundary (Hopper).

Replaces the attention output's TP all-reduce and the boundary kernel after it at decode and
verify sizes. It runs only where the separate all-reduce sums the peers' partials in rank
order in fp32 -- the one-shot push, or a unicast pull (on Hopper with 8 ranks, in graphs: the
two-shot pull between 128 and 512 KB, i.e. verify blocks of two or three users) -- whose sums
it reproduces bit for bit (an all-zero element can come out as -0.0 where a pull gives +0.0,
which leaves the boundary's outputs unchanged); the norm arithmetic is the boundary's
single-CTA kernel's, with the same threads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import _launch_config

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

_VEC = 8
# Rows the push plane is grown for (512 KB at hidden 8192); larger batches keep the stock path.
MAX_TOKENS = 32


@cache_once
def _is_hopper() -> bool:
    return torch.cuda.get_device_capability()[0] == 9


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    num_threads: int,
    prefetch_weights: bool,
    post_norm_is_input_scale: bool,
    has_router: bool,
    has_post_weight: bool,
    has_gate: bool,
) -> Module:
    args = make_cpp_args(
        hidden_size,
        world_size,
        num_threads,
        is_arch_support_pdl(),
        prefetch_weights,
        post_norm_is_input_scale,
        has_router,
        has_post_weight,
        has_gate,
    )
    return load_jit(
        "muse_spark_all_reduce_norm_residual",
        *args,
        cuda_files=["muse_spark/all_reduce_norm_residual.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllReduceNormResidual<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def reserve_all_reduce_norm_capacity(
    comm: Optional[CustomAllReduceV2], hidden_size: int
) -> None:
    """Grow the push slots to MAX_TOKENS rows before graph capture (a collective on the group)."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        _is_hopper()
        and isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
    ):
        comm.reserve_push_capacity(MAX_TOKENS * hidden_size * 2)


def _sums_in_rank_order(comm: CustomAllReduceV2, nbytes: int) -> bool:
    """Whether the separate all-reduce of ``nbytes`` adds the peers in rank order in fp32.

    True for the one-shot push and for the unicast pulls (one- or two-shot), which reduce
    through ``LoadStoreImpl::load_reduce``; the multicast two-shot pull sums in the switch.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        AllReduceAlgo,
    )

    ordered = (
        AllReduceAlgo.ONE_SHOT_PUSH,
        AllReduceAlgo.ONE_SHOT_PULL,
        AllReduceAlgo.TWO_SHOT_PULL,
    )
    if nbytes > comm.max_push_size or nbytes % 16:
        return False
    if comm.override_algo is not None:
        return comm.override_algo in ordered
    # Inside a graph-capture context the eager warmups that precede each capture take the
    # graph table too: they then run (and JIT-build) the kernel the capture will record. The
    # capture itself and every eager batch outside capture decide exactly as the all-reduce.
    graph = comm._can_use_graph() or (
        comm._graph_mode_allowed and not torch.cuda.is_current_stream_capturing()
    )
    config = comm._pick_config(nbytes, graph)
    return config is not None and config.algo in ordered and not config.use_multicast


def all_reduce_norm_residual_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    nbytes = num_tokens * hidden_size * 2
    if (
        not _is_hopper()
        or not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size < 2
        or num_tokens <= 0
        or num_tokens > MAX_TOKENS
        or hidden_size % _VEC
        or comm.config.num_push_blocks < 2
        or not _sums_in_rank_order(comm, nbytes)
    ):
        return False
    try:
        _launch_config(hidden_size, num_tokens)
    except RuntimeError:
        return False
    return True


def all_reduce_norm_residual(
    comm: CustomAllReduceV2,
    partial: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    want_router: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``(output, new_stream, router_out)`` of the boundary applied to the TP sum of ``partial``."""
    num_tokens, hidden_size = stream.shape
    num_threads, prefetch_weights = _launch_config(hidden_size, num_tokens)
    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device
    )
    new_stream = torch.empty_like(stream)
    router_out = torch.empty_like(stream) if want_router else None
    module = _jit_module(
        hidden_size,
        comm.world_size,
        num_threads,
        prefetch_weights,
        post_norm_is_input_scale,
        want_router,
        post_weight is not None,
        alpha is not None,
    )
    module.run(
        comm.obj,
        partial.contiguous(),
        stream,
        output,
        new_stream,
        router_out,
        post_weight,
        pre_weight,
        alpha,
        beta,
        post_eps,
        pre_eps,
    )
    return output, new_stream, router_out
