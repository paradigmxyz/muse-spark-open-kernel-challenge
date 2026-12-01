"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then gathers the unchanged payload
using the CustomAllReduceV2 push workspace and separate readiness flags.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    _jit_module,
    all_gather,
    gather_slot_bytes,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

logger = logging.getLogger(__name__)


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], n: int, *, max_tokens: int = MAX_TOKENS
) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and n in (4096, 8192)
    ):
        comm.reserve_push_capacity(gather_slot_bytes(max_tokens, n, comm.world_size))


def agree_all_ranks(ok: bool, group) -> bool:
    flag = torch.tensor(int(ok), dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def agree_all_ranks_flags(values: list[bool], group) -> list[bool]:
    flags = torch.tensor(values, dtype=torch.int32, device="cpu")
    dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group)
    return [bool(value) for value in flags.tolist()]


def _gate_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


class PreparationError(RuntimeError):
    """Local preparation failed after every rank completed its failure vote."""


@contextmanager
def preparation_step(group, phase: str):
    """Vote after local-only work; never wrap a device collective or its capture."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
        logger.exception("Muse preparation %s failed locally", phase)
    if not agree_all_ranks(error is None, group):
        detail = _gate_error(error) if error is not None else "failure on another rank"
        logger.error("Muse preparation %s aborted: %s", phase, detail)
        raise PreparationError(f"Muse preparation {phase} failed: {detail}") from error


def agree_preparation_config(group, phase: str, config: tuple) -> None:
    with preparation_step(group, f"{phase} configuration preflight"):
        configs = [None] * dist.get_world_size(group)
    dist.all_gather_object(configs, config, group=group)
    if any(peer != config for peer in configs):
        logger.error("Muse preparation %s configuration differs: %s", phase, configs)
        raise RuntimeError(
            f"Muse preparation {phase} configuration differs across ranks"
        )


@torch.no_grad()
def prepare_hopper_projection(
    comm: CustomAllReduceV2,
    weight: torch.Tensor,
    token_counts: tuple[int, ...],
) -> None:
    from sglang.srt.layers.muse_spark.muse_spark_prepare import hopper_gate_trials
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Validate Hopper projections before CUDA graph capture")
    with preparation_step(comm.group, "projection preflight"):
        n, k = weight.shape
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("Hopper projection requires contiguous BF16 weights")
        accepted = getattr(comm, "_muse_projection_shapes", None)
        if accepted is None:
            accepted = comm._muse_projection_shapes = set()
        accepted.difference_update((weight.data_ptr(), m) for m in token_counts)
        generator = torch.Generator(device=weight.device).manual_seed(1729)
        config = (n, k, weight.dtype, comm.world_size, comm.max_push_size, token_counts)
    agree_preparation_config(comm.group, "projection", config)
    with preparation_step(comm.group, "projection local/JIT"):
        counts = tuple(
            m
            for m in token_counts
            if gather_slot_bytes(m, n, comm.world_size) <= comm.max_push_size
        )
        trials = []
        if counts:
            _jit_module(n, comm.world_size)
        for m in counts:
            for _ in range(hopper_gate_trials(m)):
                x = torch.randn(
                    (m, k),
                    generator=generator,
                    device=weight.device,
                    dtype=weight.dtype,
                )
                reference = bf16_gemm_dispatch(x, weight, None)
                local = gemm_local(comm, x, weight).contiguous()
                out = torch.empty((m, n), dtype=x.dtype, device=x.device)
                trials.append((m, reference, local, out))
        if weight.is_cuda:
            torch.cuda.synchronize(weight.device)
    # All local work must pass the readiness vote before the first device gather.
    for _, _, local, out in trials:
        all_gather(comm, local, out)
    with preparation_step(comm.group, "projection comparison"):
        results = dict.fromkeys(counts, True)
        for m, reference, _, out in trials:
            equal = torch.equal(reference.view(torch.int16), out.view(torch.int16))
            results[m] = equal and results[m]
    enabled = []
    for m, valid in zip(
        counts, agree_all_ranks_flags(list(results.values()), comm.group)
    ):
        if valid:
            accepted.add((weight.data_ptr(), m))
            enabled.append(m)
        else:
            logger.warning(
                "Hopper projection bitwise parity failed for M=%d N=%d K=%d "
                "(rank %d); keeping the stock replicated projection",
                m,
                n,
                k,
                comm.rank,
            )
    if comm.rank == 0:
        logged = getattr(comm, "_muse_logged_proj_summaries", None)
        if logged is None:
            logged = comm._muse_logged_proj_summaries = set()
        key = (n, k, tuple(enabled))
        if key not in logged:
            logged.add(key)
            logger.info("Hopper projection N=%d K=%d validated M=%s", n, k, enabled)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]."""
    local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)
