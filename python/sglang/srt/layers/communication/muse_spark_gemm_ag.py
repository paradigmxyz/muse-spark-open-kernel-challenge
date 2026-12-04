"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    all_gather_split,
    all_gather_split_supported,
    gather_rows_per_launch,
    gemm_ag_supported,
    prepare_all_gather,
    prepare_all_gather_split,
    sm90_projection_slice,
)
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import sm90_fast_paths as fast_paths

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


def reserve_projection_workspace(comm: Optional[CustomAllReduceV2], n: int) -> None:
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
        nbytes = MAX_TOKENS * n * 2
        if sm90_projection_slice() and nbytes > comm.max_push_size:
            # The allocation is collective: a rank that fails inside it hangs the others. So every rank checks for
            # room (new slots plus the old ones, twice over) and they agree first; no room anywhere is no slicing.
            try:
                if torch.cuda.mem_get_info()[0] < 4 * comm.world_size * nbytes:
                    raise RuntimeError("no room for the push slots of the sliced projections")
            except Exception as error:
                fast_paths.fail_open(fast_paths.PROJECTION_SLICE, error)
            fast_paths.sync()
            if not fast_paths.enabled(fast_paths.PROJECTION_SLICE):
                return
        comm.reserve_push_capacity(nbytes)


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
    m, n = x.shape[0], weight.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    rows = gather_rows_per_launch(comm, n)
    if m <= rows:
        return all_gather(comm, local, out, b, c)
    # One GEMM on the slice, then as many gathers as the push slot needs: every rank launches the same sequence.
    for lo in range(0, m, rows):
        hi = min(lo + rows, m)
        all_gather(
            comm,
            local[lo:hi],
            out[lo:hi],
            None if b is None else b[lo:hi],
            None if c is None else c[lo:hi],
        )
    return out


def gemm_ag_or_replicated(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``gemm_ag``; on SM90, where slicing is a fast path, an error falls back to the replicated GEMM for good."""
    if not sm90_projection_slice():
        return gemm_ag(comm, x, weight)
    try:
        return gemm_ag(comm, x, weight)
    except Exception as error:
        from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

        fast_paths.fail_open(fast_paths.PROJECTION_SLICE, error)
        return bf16_gemm_dispatch(x, weight, None)


def _probe_words(rank: int, rows: int, cols: int, modulus: int, dtype, device) -> torch.Tensor:
    """Non-zero integer words that differ by rank, row and column."""
    row = torch.arange(rows, dtype=torch.int64, device=device)[:, None]
    col = torch.arange(cols, dtype=torch.int64, device=device)[None, :]
    return ((rank * 7919 + row * 131 + col * 17) % modulus + 1).to(dtype)


# Token counts the gathers are probed at: one row, a decode batch, the largest launch.
_PROBE_TOKENS = (1, 32, MAX_TOKENS)


def _probe_gathers(comm: CustomAllReduceV2, widths: tuple, num_experts: int) -> None:
    """Gather known per-rank words through the plain gather (each of ``widths``) and the split gather and compare
    every word. A collective: every rank runs the same launches, and a mismatch is reported only after all of them."""
    world, rank, device = comm.world_size, comm.rank, comm.device
    wrong_plain = wrong_split = False
    for m in _PROBE_TOKENS:
        for n in widths:
            if m * n * 2 > comm.max_push_size:
                continue
            words = [_probe_words(r, m, n // world, 32749, torch.int16, device) for r in range(world)]
            out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
            all_gather(comm, words[rank].view(torch.bfloat16), out)
            wrong_plain |= not torch.equal(out.view(torch.int16), torch.cat(words, dim=1))
        n = widths[0]
        if not (
            fast_paths.enabled(fast_paths.ROUTER_SLICE)
            and all_gather_split_supported(comm, m, n, num_experts)
        ):
            continue
        a = [_probe_words(r, m, n // world, 32749, torch.int16, device) for r in range(world)]
        b = [_probe_words(r, m, num_experts // world, 2147483629, torch.int32, device) for r in range(world)]
        out_a, out_b = all_gather_split(comm, a[rank].view(torch.bfloat16), b[rank].view(torch.float32))
        wrong_split |= not (
            torch.equal(out_a.view(torch.int16), torch.cat(a, dim=1))
            and torch.equal(out_b.view(torch.int32), torch.cat(b, dim=1))
        )
    if wrong_plain:
        fast_paths.disable(fast_paths.PROJECTION_SLICE, "the gather probe read back wrong words")
    if wrong_split:
        fast_paths.disable(fast_paths.ROUTER_SLICE, "the split gather probe read back wrong words")


def prepare_sm90_projection_slice(
    comm: Optional[CustomAllReduceV2], widths: tuple, num_experts: int
) -> None:
    """Load-time half of the SM90 pooler / unpooler / router slicing: compile the gathers on every rank, agree,
    probe them once, agree again. A collective; ``widths`` is (pooler columns, unpooler columns).

    Only the build is rank-local. A probe launch that raises does so from host checks on shapes every rank shares.
    """
    usable = fast_paths.enabled(fast_paths.PROJECTION_SLICE)
    if usable:
        try:
            for n in widths:
                prepare_all_gather(n, comm.world_size)
        except Exception as error:
            fast_paths.fail_open(fast_paths.PROJECTION_SLICE, error)
    if usable and fast_paths.enabled(fast_paths.ROUTER_SLICE):
        try:
            prepare_all_gather_split(widths[0], num_experts, comm.world_size)
        except Exception as error:
            fast_paths.fail_open(fast_paths.ROUTER_SLICE, error)
    fast_paths.sync()
    if not (
        fast_paths.enabled(fast_paths.PROJECTION_SLICE)
        and envs.SGLANG_MUSE_SPARK_GATHER_PROBE.get()
    ):
        return
    try:
        _probe_gathers(comm, widths, num_experts)
    except Exception as error:
        fast_paths.fail_open(fast_paths.PROJECTION_SLICE, error)
    fast_paths.sync()


def pooler_router_ag_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    num_experts: int,
) -> bool:
    """Whether ``pooler_router_ag`` can gather the pooler slice and this rank's router logits in one launch."""
    return gemm_ag_supported(comm, x, weight) and all_gather_split_supported(
        comm, x.shape[0], weight.shape[0], num_experts
    )


def pooler_router_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    local_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x @ weight.T, logits)``: this rank's ``[M, N / world]`` column slice of a replicated BF16
    projection and its ``[M, E / world]`` FP32 router logits (experts ``rank * E / world`` on),
    gathered from every rank in one launch into ``[M, N]`` BF16 and ``[M, E]`` FP32."""
    return all_gather_split(comm, gemm_local(comm, x, weight), local_logits)
