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
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], n: int, nbytes: Optional[int] = None
) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    Without ``nbytes``, reserve ``MAX_TOKENS`` rows of width ``n`` (TP4/TP8).
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
    ):
        return
    if nbytes is not None:
        comm.reserve_push_capacity(nbytes)
    elif comm.world_size in (4, 8) and n in (4096, 8192):
        comm.reserve_push_capacity(MAX_TOKENS * n * 2)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    from sglang.kernels.ops.gemm.muse_spark_skinny_gemm import (
        skinny_gemm,
        skinny_gemm_eligible,
    )

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    if skinny_gemm_eligible(x, w_slice):
        return skinny_gemm(x, w_slice)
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


def gemm_token_slice_supported(group, x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether to split a large replicated projection by tokens across ``group``.

    Each rank computes ``ceil(M / world)`` full output rows and an all-gather
    (NCCL at these sizes) assembles them. That pays where the GEMM is compute
    bound and each gathered element carries enough work: M and K at least the
    thresholds below (defaults from 8xH200: the gather runs at ~200 GB/s bus
    bandwidth against ~800 TFLOP/s for the GEMM, so K must be about 4000 just
    to break even).
    """
    from sglang.srt.environ import envs

    if group is None or group.world_size < 2:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    return (
        m >= max(group.world_size, envs.SGLANG_MUSE_SPARK_TOKEN_SLICE_MIN_TOKENS.get())
        and k >= envs.SGLANG_MUSE_SPARK_TOKEN_SLICE_MIN_K.get()
        and weight.shape[1] == k
        and x.is_contiguous()
    )


def gemm_token_slice(group, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` with this rank's block of rows computed here; ``x`` and
    ``weight`` must be identical on every rank of ``group``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    world, rank = group.world_size, group.rank_in_group
    m = x.shape[0]
    rows = -(-m // world)
    lo, hi = min(rank * rows, m), min((rank + 1) * rows, m)
    local = bf16_gemm_dispatch(x[lo:hi], weight, None)
    if hi - lo != rows:
        # The last ranks may hold fewer rows; NCCL gathers equal blocks.
        padded = local.new_zeros(rows, weight.shape[0])
        padded[: hi - lo].copy_(local)
        local = padded
    out = x.new_empty(rows * world, weight.shape[0])
    group.all_gather_into_tensor(out, local)
    return out[:m]
