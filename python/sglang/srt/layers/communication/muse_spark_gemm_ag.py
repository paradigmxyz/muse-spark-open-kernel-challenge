"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    gemm_ag_supported,
)
from sglang.kernels.ops.gemm.cublaslt_bf16_gemm import (
    block_gemm_tactics,
    cublaslt_bf16_gemm,
)
from sglang.kernels.ops.gemm.hopper_bf16_small_gemm import (
    hopper_bf16_small_gemm,
    use_hopper_bf16_small_gemm,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], n: int, any_shape: bool = False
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
        and (any_shape or (comm.world_size in (4, 8) and n in (4096, 8192)))
    ):
        rows = _BLOCK_MAX_TOKENS if any_shape else MAX_TOKENS
        comm.reserve_push_capacity(rows * n * 2)


# How a rank multiplies by its row block so that the columns have the whole GEMM's bits:
# a cuBLASLt algorithm, or b"" = the small-batch kernel in the whole weight's K ranges.
_block_tactics: dict = {}
# Largest batch a tactic is looked for: blocks + gathers beat the whole GEMM at every size up
# to it, and the gather's push workspace grows with it.
_BLOCK_MAX_TOKENS = 1024


def _all_ranks(comm: CustomAllReduceV2, found: bool) -> bool:
    """Whether every rank found a way: the gather behind it is a collective."""
    vote = torch.tensor([int(found)])
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=comm.group)
    return bool(vote.item())


def _block_gemm(x, w_block, tactic: bytes, whole_rows: int) -> Optional[torch.Tensor]:
    if not tactic:
        return hopper_bf16_small_gemm(x, w_block, whole_rows)
    return cublaslt_bf16_gemm(x, w_block, tactic)


def gemm_local(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    tactic: Optional[bytes] = None,
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``; with ``tactic``
    (see ``whole_gemm_block_tactic``) in the whole GEMM's bits."""
    from sglang.srt.layers.quantization.unquant import (
        bf16_weight_stream_gemm_dispatch,
    )

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    if tactic is not None:
        return _block_gemm(x.contiguous(), w_slice, tactic, weight.shape[0])
    return bf16_weight_stream_gemm_dispatch(x.contiguous(), w_slice)


def whole_gemm_block_tactic(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_stream: bool = False,
) -> Optional[bytes]:
    """For a projection every rank computes whole (``bf16_gemm_dispatch``, or with
    ``weight_stream`` ``bf16_weight_stream_gemm_dispatch``): a way to multiply by a rank's
    row block that returns the whole GEMM's bits, for ``gemm_ag(..., tactic=)``; None
    where the gather does not fit or no way is found. Found once per shape by comparing
    each candidate with the whole GEMM on three random draws, first and last block, and
    kept only if every rank found one; not while a CUDA graph is captured (None until an
    eager call has run the search)."""
    from sglang.srt.layers.quantization.unquant import (
        bf16_gemm_dispatch,
        bf16_weight_stream_gemm_dispatch,
    )

    m, (n, k) = x.shape[0], weight.shape
    # The gather's own conditions, beyond the small projection's size.
    if (
        x.dim() != 2
        or not gemm_ag_supported(comm, x[:1], weight)
        or m > _BLOCK_MAX_TOKENS
        or m * n * 2 > comm.max_push_size
    ):
        return None
    blocks = comm.world_size
    key = (weight_stream, weight.device.index, m, n, k, blocks)
    if key in _block_tactics:
        return _block_tactics[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    step = n // blocks
    generator = torch.Generator(device=weight.device).manual_seed(m)
    draws = [
        torch.randn(m, k, generator=generator, device=weight.device).to(weight.dtype)
        for _ in range(3)
    ]
    if weight_stream:
        expected = [bf16_weight_stream_gemm_dispatch(d, weight) for d in draws]
    else:
        expected = [bf16_gemm_dispatch(d, weight, None) for d in draws]
    candidates = block_gemm_tactics(weight, m, blocks)
    if weight_stream and use_hopper_bf16_small_gemm(m, n, k):
        candidates.insert(0, b"")
    tactic = next(
        (
            candidate
            for candidate in candidates
            if all(
                (out := _block_gemm(d, weight[at : at + step], candidate, n)) is not None
                and torch.equal(out, whole[:, at : at + step])
                for d, whole in zip(draws, expected)
                for at in (0, n - step)
            )
        ),
        None,
    )
    if not _all_ranks(comm, tactic is not None):
        tactic = None
    _block_tactics[key] = tactic
    found = tactic if tactic is None else "small-batch kernel" if not tactic else "cuBLASLt"
    logger.info("Column-parallel [%d, %d] GEMM of %d tokens: %s", n, k, m, found)
    return tactic


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    tactic: Optional[bytes] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]."""
    local = gemm_local(comm, x, weight, tactic)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)
