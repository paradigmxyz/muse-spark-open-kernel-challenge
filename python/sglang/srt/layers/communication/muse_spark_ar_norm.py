"""All-rank startup admission for direct Muse AR/residual/norm boundaries."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.communication.all_reduce import get_all_reduce_module
from sglang.kernels.ops.communication.muse_spark_all_reduce_norm_residual import (
    all_reduce_norm_residual,
    all_reduce_norm_residual_feasible,
    all_reduce_norm_residual_supported,
    preflight_all_reduce_norm_residual,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    PreparationError,
    agree_all_ranks_flags,
    agree_preparation_config,
    preparation_step,
)
from sglang.srt.layers.muse_spark.muse_spark_prepare import (
    HOPPER_VERIFY_TOKEN_COUNTS,
    hopper_gate_trials,
)

logger = logging.getLogger(__name__)


def _hopper_supported(comm) -> bool:
    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size == 8
        and torch.cuda.get_device_capability(comm.device) == (9, 0)
    )


def reserve_ar_norm_workspace(comm, hidden_size: int) -> None:
    if (
        envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_AR_NORM_FUSION.get()
        and _hopper_supported(comm)
        and hidden_size in (4096, 8192)
    ):
        comm.reserve_push_capacity(256 * (hidden_size // 8) * 20)


def can_defer_ar_norm(
    group, boundary, stream, forward_batch, operator_dtype, *, distributed_layout=False
) -> bool:
    """Never suppress the stock AR before both shape and boundary admission."""
    mode = forward_batch.forward_mode
    return (
        not distributed_layout
        and boundary is not None
        and operator_dtype == torch.bfloat16
        and stream.is_cuda
        and stream.dtype == torch.float32
        and stream.ndim == 2
        and stream.is_contiguous()
        and (mode.is_decode() or mode.is_target_verify())
        and stream.shape[0] in getattr(boundary, "_muse_ar_norm_m", ())
        and all_reduce_norm_residual_supported(
            group.ca_comm, stream.shape[0], stream.shape[1]
        )
    )


def _outputs_equal(expected, actual) -> bool:
    return len(expected) == len(actual) and all(
        (a is None and b is None)
        or (
            a is not None
            and b is not None
            and a.shape == b.shape
            and a.dtype == b.dtype
            and a.device == b.device
            and torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )
        for a, b in zip(expected, actual)
    )


def _trial_inputs(m, hidden_size, rank, trial, device):
    gen = torch.Generator().manual_seed(0x41524E + m * 7919 + rank + 104729 * trial)
    partial = torch.randn((m, hidden_size), generator=gen).to(torch.bfloat16)
    stream = torch.randn((m, hidden_size), generator=gen)
    partial[:, :8] = 0.0
    partial[:, 8:16] = -0.0
    partial[:, 16:24] = 1.0 if rank % 2 else -1.0
    stream[:, :24] = 0.0
    if trial:
        partial[:, 24:32] = 64.0 if rank % 2 else -64.0
        partial[:, 32:40] = 2**-10 if rank == 7 else 0.0
    return partial.to(device), stream.to(device)


def _boundary_signature(boundary, want_router):
    kwargs = boundary.jit_kernel_kwargs()
    return (
        bool(want_router),
        tuple(
            (
                name,
                (tuple(value.shape), str(value.dtype), value.is_contiguous())
                if isinstance(value, torch.Tensor)
                else value,
            )
            for name, value in sorted(kwargs.items())
        ),
    )


@torch.no_grad()
def _ar_norm_trial(group, boundary, *, m, hidden_size, want_router, trial) -> bool:
    comm = group.ca_comm
    control = group.cpu_group
    try:
        with preparation_step(control, "AR norm local preflight"):
            partial, stream = _trial_inputs(
                m, hidden_size, comm.rank, trial, comm.device
            )
            kwargs = boundary.jit_kernel_kwargs()
            preflight_all_reduce_norm_residual(comm, m, hidden_size)
            get_all_reduce_module(partial.dtype, comm.world_size)
            # Warm the exact stock epilogue locally, before any device collective.
            boundary(
                stream,
                partial,
                branch_dtype=torch.bfloat16,
                router_dtype=torch.float32 if want_router else None,
            )
            candidate_out = torch.empty_like(partial)
            candidate_stream = torch.empty_like(stream)
            candidate_router = torch.empty_like(stream) if want_router else None
            graph = torch.cuda.CUDAGraph()
            gate_stream = torch.cuda.Stream(device=comm.device)
            torch.cuda.synchronize(comm.device)
            stock_is_ca = (
                not group._can_use_flashinfer_allreduce(partial)
                and group._resolve_outplace_all_reduce_method(input_=partial) == "ca"
            )
    except PreparationError as error:
        logger.warning("Muse Hopper AR norm preflight rejected M=%d: %s", m, error)
        return False
    if not agree_all_ranks_flags([stock_is_ca], control)[0]:
        return False

    def candidate():
        return all_reduce_norm_residual(
            comm,
            partial,
            stream,
            **kwargs,
            want_router=want_router,
            output=candidate_out,
            new_stream_out=candidate_stream,
            router_out=candidate_router,
        )

    def reference():
        return boundary(
            stream,
            group.all_reduce(partial),
            branch_dtype=torch.bfloat16,
            router_dtype=torch.float32 if want_router else None,
        )

    # Neither GPU collectives nor graph capture may be enclosed in a local
    # failure-vote context: another rank may already be polling device flags.
    expected, actual = reference(), candidate()
    with preparation_step(control, "AR norm eager comparison"):
        eager_ok = _outputs_equal(expected, actual)
        torch.cuda.synchronize(comm.device)
    with group.graph_capture(stream=gate_stream):
        with torch.cuda.graph(graph, stream=gate_stream):
            expected, actual = reference(), candidate()
    graph_ok = True
    for _ in range(2):
        graph.replay()
        with preparation_step(control, "AR norm graph replay comparison"):
            graph_ok &= _outputs_equal(expected, actual)
            torch.cuda.synchronize(comm.device)
    return eager_ok and graph_ok


@torch.no_grad()
def prepare_hopper_ar_norm(group, boundaries, hidden_size: int) -> list[int]:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare Muse AR norm before CUDA graph capture")
    comm = group.ca_comm
    control = getattr(group, "cpu_group", getattr(comm, "group", None))
    with preparation_step(control, "AR norm configuration"):
        if comm is not None:
            comm._muse_ar_norm_shapes = frozenset()
        for boundary, _ in boundaries:
            boundary._muse_ar_norm_m = frozenset()
        enabled = envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_AR_NORM_FUSION.get()
        supported = _hopper_supported(comm) and hidden_size in (4096, 8192)
        selected = [
            (boundary, want_router)
            for boundary, want_router in boundaries
            if boundary.jit_selected()
        ]
        signature = (
            enabled,
            supported,
            hidden_size,
            len(boundaries),
            tuple(_boundary_signature(b, r) for b, r in selected),
        )
    agree_preparation_config(control, "AR norm configuration", signature)
    if not enabled or not supported or not selected:
        return []
    with preparation_step(control, "AR norm capacity"):
        feasible = [
            all_reduce_norm_residual_feasible(comm, m, hidden_size)
            for m in HOPPER_VERIFY_TOKEN_COUNTS
        ]
    feasible = agree_all_ranks_flags(feasible, control)
    passed = []
    for m, fits in zip(HOPPER_VERIFY_TOKEN_COUNTS, feasible):
        valid = fits
        if fits:
            for boundary, want_router in selected:
                for trial in range(hopper_gate_trials(m)):
                    # Do not short-circuit: every rank runs the same collectives.
                    valid &= _ar_norm_trial(
                        group,
                        boundary,
                        m=m,
                        hidden_size=hidden_size,
                        want_router=want_router,
                        trial=trial,
                    )
        passed.append(bool(valid))
    accepted = [
        m
        for m, ok in zip(
            HOPPER_VERIFY_TOKEN_COUNTS, agree_all_ranks_flags(passed, control)
        )
        if ok
    ]
    comm._muse_ar_norm_shapes = frozenset((hidden_size, m) for m in accepted)
    for boundary, _ in selected:
        boundary._muse_ar_norm_m = frozenset(accepted)
    if comm.rank == 0 and len(accepted) != len(HOPPER_VERIFY_TOKEN_COUNTS):
        logger.warning(
            "Muse Hopper AR norm retained stock AR/norm for M=%s",
            [m for m in HOPPER_VERIFY_TOKEN_COUNTS if m not in accepted],
        )
    return accepted
