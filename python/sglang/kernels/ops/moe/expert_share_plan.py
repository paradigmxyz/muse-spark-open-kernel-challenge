"""Expert-sharing plan for expert-parallel prefill (CUDA JIT).

A layer's MoE stage ends when the rank with the most routed (token, expert)
pairs finishes. Every rank computes the same plan from the same global
topk_ids, without communication or host reads, and lends whole experts of the
busiest rank to idle slots of other ranks for this forward only. Rule:
cnt[e] = pairs of expert e, load[g] = sum of cnt over rank g's experts, free
slots of g = its experts with cnt 0. Up to max_moves times: gmax = busiest
rank, h = least loaded other rank with an unused free slot (ties: lowest
rank), gap = load[gmax] - load[h] - move_cost_rows; among gmax's unlent
experts with 0 < cnt < gap take the largest gain = min(cnt, gap - cnt) (ties:
lowest id); stop if none or gain < min_gain_rows; else move it into h's
lowest unused free slot: load[gmax] -= cnt, load[h] += cnt + move_cost_rows.
Needs ep <= 8, E / ep <= 32 and max_moves <= 8.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _module(ep: int, per_rank: int):
    args = make_cpp_args(ep, per_rank)
    return load_jit(
        "expert_share_plan",
        *args,
        cuda_files=["moe/expert_share_plan.cuh"],
        cuda_wrappers=[("run", f"ExpertSharePlanKernel<{args}>::run")],
    )


def expert_share_plan(
    topk_ids, addr_table, rank, ep, max_moves, min_gain_rows, move_cost_rows=0, out=None, pull=None
):
    """topk_ids [T, K] int32 global ids, addr_table [R <= 8, E] int64. Returns
    (local_ids [T, K]: slot of `rank` or -1, slot_addr [R, E / ep]: table column
    per slot, moves [max_moves + 1, 4]: (expert, owner, helper, slot) rows, -1
    padded, then (num_moves, 0, 0, 0)); `out` reuses them. One stream only.
    `pull` = (buf [R, C] int64 addresses, nbytes [R] int64): copy the experts
    this rank borrows into buffer columns 0.. and point their slots there."""
    num_experts, dev = addr_table.shape[1], topk_ids.device
    if out is None:
        out = (
            torch.empty_like(topk_ids),
            addr_table.new_empty(addr_table.shape[0], num_experts // ep),
            torch.empty(max_moves + 1, 4, dtype=torch.int32, device=dev),
        )
    ws = _workspace(dev, num_experts)
    _module(ep, num_experts // ep).run(
        topk_ids, addr_table, *out, ws, rank, min_gain_rows, move_cost_rows, *(pull or (None, None))
    )
    return out


@cache_once
def _workspace(dev, num_experts):
    return torch.zeros(num_experts + 1, dtype=torch.int32, device=dev)
