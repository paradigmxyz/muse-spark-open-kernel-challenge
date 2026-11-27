"""Split local MoE routes into a hot and a cold routing table in two small launches.

A route belongs to the hot table when its expert receives at least ``hot_min_routes``
routes in the batch, and to the cold table otherwise, unless the cold routes in total
number fewer than ``min_cold_routes``: then every local route goes to the hot table and
the cold table is empty. Both tables keep the shape of the input and mark the routes they
do not own with -1, the id that the MoE block aligners and the Marlin kernel already treat
as "expert not on this rank".
"""

import torch
import triton
import triton.language as tl

_MAX_CHUNK = 1024


@triton.jit
def _count_routes_kernel(
    ids_ptr,
    counts_ptr,
    num_routes,
    CHUNK: tl.constexpr,
):
    e = tl.program_id(0)
    offs = tl.arange(0, CHUNK)
    counts = tl.zeros([CHUNK], dtype=tl.int32)
    for start in range(0, num_routes, CHUNK):
        ids = tl.load(ids_ptr + start + offs, mask=start + offs < num_routes, other=-1)
        counts += (ids == e).to(tl.int32)
    tl.store(counts_ptr + e, tl.sum(counts, axis=0))


@triton.jit
def _write_tables_kernel(
    ids_ptr,
    counts_ptr,
    hot_ptr,
    cold_ptr,
    num_routes,
    num_experts,
    hot_min_routes,
    min_cold_routes,
    CHUNK: tl.constexpr,
    NUM_EXPERTS_POW2: tl.constexpr,
):
    # Program e owns every route of expert e; the last program owns all routes outside
    # [0, num_experts). Each output element is therefore stored by exactly one program.
    e = tl.program_id(0)
    is_tail = e == num_experts
    expert_offs = tl.arange(0, NUM_EXPERTS_POW2)
    counts = tl.load(counts_ptr + expert_offs, mask=expert_offs < num_experts, other=0)
    cold_total = tl.sum(tl.where(counts < hot_min_routes, counts, 0), axis=0)
    my_count = tl.sum(tl.where(expert_offs == e, counts, 0), axis=0)
    is_hot = ((my_count >= hot_min_routes) | (cold_total < min_cold_routes)) & ~is_tail

    offs = tl.arange(0, CHUNK)
    for start in range(0, num_routes, CHUNK):
        mask = start + offs < num_routes
        ids = tl.load(ids_ptr + start + offs, mask=mask, other=-1)
        mine = mask & tl.where(is_tail, (ids < 0) | (ids >= num_experts), ids == e)
        tl.store(hot_ptr + start + offs, tl.where(is_hot, ids, -1), mask=mine)
        tl.store(cold_ptr + start + offs, tl.where(is_hot | is_tail, -1, ids), mask=mine)


def moe_split_hot_cold(
    local_topk_ids: torch.Tensor,
    num_local_experts: int,
    hot_min_routes: int,
    min_cold_routes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(hot_ids, cold_ids)`` for int32 ``local_topk_ids`` (-1 = not on this rank).

    Ids outside [0, num_local_experts) count as not on this rank. Both decisions (hot
    experts, folding a small cold set into the hot table) are made on the GPU, so the op
    has static shapes and can be captured in a CUDA graph.
    """
    assert local_topk_ids.dtype == torch.int32 and local_topk_ids.is_contiguous()
    hot_ids = torch.empty_like(local_topk_ids)
    cold_ids = torch.empty_like(local_topk_ids)
    num_routes = local_topk_ids.numel()
    if num_routes == 0:
        return hot_ids, cold_ids
    counts = torch.empty(num_local_experts, dtype=torch.int32, device=local_topk_ids.device)
    chunk = min(_MAX_CHUNK, max(32, triton.next_power_of_2(num_routes)))
    _count_routes_kernel[(num_local_experts,)](
        local_topk_ids, counts, num_routes, CHUNK=chunk, num_warps=4
    )
    _write_tables_kernel[(num_local_experts + 1,)](
        local_topk_ids,
        counts,
        hot_ids,
        cold_ids,
        num_routes,
        num_local_experts,
        hot_min_routes,
        min_cold_routes,
        CHUNK=chunk,
        NUM_EXPERTS_POW2=triton.next_power_of_2(num_local_experts),
        num_warps=4,
    )
    return hot_ids, cold_ids
