"""One-launch Marlin route preparation for Muse Spark decode.

Between the router and Marlin, decode used to run the EPLB logical -> physical
remap, the EPLB recorder count, the global -> local expert-id map (four eager
kernels) and the fp32 cast of the top-k weights as separate launches on the
router stream. They form a chain of tiny dependent kernels that ends after the
expert-input projection, so Marlin waits on them every layer. This kernel does
all of it in one pass over the routed slots; every output is an exact integer or
dtype-cast copy of what the eager chain produces.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

_BLOCK = 1024


class PreparedRoutes(NamedTuple):
    physical_topk_ids: torch.Tensor
    local_topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    expanded_idx: torch.Tensor


@triton.jit
def _prepare_routes_kernel(
    ids_ptr,
    table_ptr,
    table_stride,
    counts_ptr,
    num_counts,
    expert_map_ptr,
    scores_ptr,
    physical_ptr,
    local_ptr,
    weights_ptr,
    expanded_ptr,
    n,
    HAS_TABLE: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    HAS_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < n
    ids = tl.load(ids_ptr + offs, mask=in_range, other=0)
    if HAS_TABLE:
        physical = tl.load(
            table_ptr + ids.to(tl.int64) * table_stride, mask=in_range, other=0
        ).to(ids.dtype)
        tl.store(physical_ptr + offs, physical, mask=in_range)
    else:
        physical = ids
    if HAS_COUNTS:
        counted = in_range & (physical >= 0) & (physical < num_counts)
        tl.atomic_add(
            counts_ptr + tl.where(counted, physical, 0), 1, mask=counted, sem="relaxed"
        )
    physical32 = physical.to(tl.int32)
    if HAS_MAP:
        mapped = tl.load(
            expert_map_ptr + tl.maximum(physical32, 0), mask=in_range, other=-1
        )
        local = tl.where(physical32 < 0, -1, mapped)
    else:
        local = physical32
    tl.store(local_ptr + offs, local, mask=in_range)
    tl.store(
        expanded_ptr + offs,
        tl.where(local >= 0, offs, -1).to(tl.int32),
        mask=in_range,
    )
    scores = tl.load(scores_ptr + offs, mask=in_range, other=0.0)
    tl.store(weights_ptr + offs, scores.to(tl.float32), mask=in_range)


def prepare_marlin_routes(
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    logical_to_physical: torch.Tensor | None,
    counts: torch.Tensor | None,
    expert_map: torch.Tensor | None,
) -> PreparedRoutes:
    """Physical ids, int32 local ids, fp32 weights and the finalize's flat
    expanded -> permuted map (identity for local routes, ``-1`` for remote) for
    ``topk_ids``, in one launch.

    ``logical_to_physical`` is a 1-D (possibly strided) single-replica EPLB table
    or ``None`` when ids are already physical. ``counts`` gets one per physical id
    in ``[0, len(counts))``. ``expert_map`` maps global to local ids (``-1`` for
    remote experts); ``-1`` input ids stay ``-1``.
    """
    ids = topk_ids.contiguous()
    scores = topk_scores.contiguous()
    physical = torch.empty_like(ids) if logical_to_physical is not None else ids
    local = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    weights = torch.empty(scores.shape, dtype=torch.float32, device=scores.device)
    expanded = torch.empty(n := ids.numel(), dtype=torch.int32, device=ids.device)
    if n > 0:
        _prepare_routes_kernel[(triton.cdiv(n, _BLOCK),)](
            ids,
            logical_to_physical if logical_to_physical is not None else ids,
            logical_to_physical.stride(0) if logical_to_physical is not None else 0,
            counts if counts is not None else ids,
            counts.numel() if counts is not None else 0,
            expert_map if expert_map is not None else ids,
            scores,
            physical,
            local,
            weights,
            expanded,
            n,
            HAS_TABLE=logical_to_physical is not None,
            HAS_COUNTS=counts is not None,
            HAS_MAP=expert_map is not None,
            BLOCK=_BLOCK,
        )
    return PreparedRoutes(physical, local, weights, expanded)
