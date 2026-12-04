# Modified by EdDiboi, 2026-11-13: per-width workspace from sgl-project/sglang#45015,
# and a startup note of the row limits and the sizes split.
"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, Optional, Set, Tuple

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    all_gather,
    projection_max_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

# For startup_note(): the reserved row limit per output width, the push slot sizes
# in bytes, and every (width, rows) split so far.
_reserved_rows: Dict[int, int] = {}
_push_slot_bytes: Set[int] = set()
_split_sizes: Set[Tuple[int, int]] = set()


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], *, widths: Iterable[int]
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
    ):
        rows = {
            n: projection_max_tokens(
                world_size=comm.world_size, n=n, device=comm.device
            )
            for n in widths
            if n in (4096, 8192)
        }
        if rows:
            comm.reserve_push_capacity(max(m * n * 2 for n, m in rows.items()))
            _reserved_rows.update(rows)
            _push_slot_bytes.add(comm.max_push_size)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    _split_sizes.add((weight.shape[0], x.shape[0]))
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


def startup_note() -> str:
    """Row limits reserved for and the sizes split so far (capture runs before it)."""
    if not (_reserved_rows or _split_sizes):
        return ""
    if _reserved_rows:
        limits = "up to %s rows, push slot %d KiB" % (
            " and ".join(
                "%d (N %d)" % (rows, n) for n, rows in sorted(_reserved_rows.items())
            ),
            max(_push_slot_bytes) >> 10,
        )
    else:
        limits = "small batches only, no push workspace reserved"
    split = "; ".join(
        "N %d at %s"
        % (n, " ".join(str(m) for m in sorted(m for w, m in _split_sizes if w == n)))
        for n in sorted({n for n, _ in _split_sizes})
    )
    return "Projection column split %s; split so far: %s" % (limits, split or "none")
