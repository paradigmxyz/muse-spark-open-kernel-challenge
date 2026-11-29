"""Replicas of other ranks' most routed experts, for calls of a few tokens.

A few bank rows after a rank's experts, filled at the layer's first lending pass, copy
other ranks' experts for the kernel to run instead of their owners. Each route is still
computed once, by the same kernel and weights; only the summing rank changes.
"""

from __future__ import annotations

import msgspec
import numpy as np
import torch

from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as experts_kernel
from sglang.srt.runtime_context import get_parallel, get_spec

_LOCAL_EXPERTS = experts_kernel.NUM_LOCAL_EXPERTS
# Divisible by every tie size up to 8 ranks, so a tie's shares stay integers.
_TIE_SHARES = 840
# Fixed-point scale of the per-batch-size step weights.
_WEIGHT_SCALE = 1 << 20
# The pass's last rows build the table (a prompt's opening routes unlike decode).
# Arbitrary.
SOURCE_ROWS = 8192


class ExpertReplicas(msgspec.Struct):
    # The rank's packed experts, then replica rows; the layer's tables view the first.
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    # The kernel's replica table: empty until the rows are filled.
    table: torch.Tensor
    filled: bool = False


def allocate(
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> ExpertReplicas:
    rows = w13.shape[0] - _LOCAL_EXPERTS
    return ExpertReplicas(
        w13=w13,
        w2=w2,
        w13_scale=torch.cat([w13_scale, w13_scale.new_ones(rows)]),
        w2_scale=torch.cat([w2_scale, w2_scale.new_ones(rows)]),
        table=torch.zeros(
            experts_kernel.REPLICA_TABLE_INTS, dtype=torch.int32, device=w13.device
        ),
    )


def _decode_steps(
    ids: np.ndarray, *, num_experts: int, step_rows: int
) -> list[np.ndarray]:
    """Per batch size (powers of two whose steps fit a call that moves experts), the
    experts each simulated decode step of the pass routes to, ``[num_experts, steps]``."""
    requests = ids.shape[0] // step_rows
    blocks = ids[: requests * step_rows].reshape(requests, -1)
    routed = np.zeros((requests, num_experts), dtype=bool)
    routed[np.arange(requests)[:, None], blocks] = True
    steps = []
    per_step = 1
    while per_step * step_rows <= experts_kernel.MAX_REPLICA_TOKENS:
        num_steps = requests // per_step
        if num_steps:
            step = routed[: num_steps * per_step].reshape(per_step, num_steps, -1)
            steps.append(step.any(axis=0).T)
        per_step *= 2
    return steps


def _apply_moves(
    routed: np.ndarray, counts: np.ndarray, table: list[tuple[int, int]]
) -> np.ndarray:
    """The kernel's rule (see `muse_spark_nvfp4_experts`) on many steps, in table order:
    per-rank expert counts ``[ranks, steps]`` after the moves."""
    counts = counts.copy()
    for expert, host in table:
        owner = expert // _LOCAL_EXPERTS
        move = routed[expert] & (counts[host] + 1 < counts[owner])
        counts[owner] -= move
        counts[host] += move
    return counts


def plan_replicas(
    ids: np.ndarray, *, num_ranks: int, rows: int, step_rows: int
) -> list[tuple[int, int, int]]:
    """``(expert, host rank, bank row)`` of every replica, most routed first, from a
    pass's ``[tokens, top_k]`` physical expert ids; greedy, in integers: the same table on
    every rank. Each round replicates the expert that, under the kernel's rule on
    decode-shaped steps of the pass, most often keeps its owner the busiest rank."""
    num_experts = num_ranks * _LOCAL_EXPERTS
    routes = np.bincount(ids.reshape(-1), minlength=num_experts)[:num_experts]
    # Rule order: most routed first, ties by id.
    position = np.empty(num_experts, dtype=np.int64)
    position[np.lexsort((np.arange(num_experts), -routes))] = np.arange(num_experts)
    steps = _decode_steps(ids, num_experts=num_experts, step_rows=step_rows)
    weight = []
    for step in steps:
        busiest = step.reshape(num_ranks, _LOCAL_EXPERTS, -1).sum(axis=1).max(axis=0)
        weight.append(
            np.full(step.shape[1], _WEIGHT_SCALE * step.shape[1] // int(busiest.sum()))
        )
    weight = np.concatenate(weight)
    # [experts, steps], and per rank [ranks, steps]
    routed = np.concatenate(steps, axis=1)
    base = routed.reshape(num_ranks, _LOCAL_EXPERTS, -1).sum(axis=1, dtype=np.int64)
    # Exact in float64: every credit sum stays far below 2^53.
    routed_by_rank = routed.reshape(num_ranks, _LOCAL_EXPERTS, -1).astype(np.float64)

    def credit(counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Each step's weight, shared by its busiest ranks: ``[ranks, steps]``."""
        busiest = counts == counts.max(axis=0)
        return busiest * (weights * (_TIE_SHARES // busiest.sum(axis=0)))

    per_rank = credit(counts=base, weights=weight)
    # Per expert: the credit of the steps routing to it where its owner is busiest.
    value = (routed_by_rank @ per_rank[:, :, None].astype(np.float64)).reshape(-1)
    value = value.astype(np.int64)
    owner = np.arange(num_experts) // _LOCAL_EXPERTS
    chosen = np.zeros(num_experts, dtype=bool)
    free = [rows] * num_ranks
    picks: list[tuple[int, int]] = []
    turn = 0
    for _ in range(num_ranks * rows):
        # Ranks with a free row other than each rank itself (an expert's owner).
        open_hosts = sum(slots > 0 for slots in free) - (np.array(free) > 0)
        candidate = ~chosen & (open_hosts[owner] > 0)
        if not candidate.any():
            break
        ranked = np.lexsort((np.arange(num_experts), -routes, -value))
        expert = int(ranked[candidate[ranked]][0])
        for _ in range(num_ranks):
            host = turn % num_ranks
            turn += 1
            if free[host] and host != owner[expert]:
                break
        picks.append((expert, host))
        chosen[expert] = True
        free[host] -= 1
        # Only the steps routing to the new replica can change.
        changed = np.flatnonzero(routed[expert])
        table = sorted(picks, key=lambda pick: position[pick[0]])
        counts = _apply_moves(
            routed=routed[:, changed], counts=base[:, changed], table=table
        )
        per_rank_now = credit(counts=counts, weights=weight[changed])
        delta = (per_rank_now - per_rank[:, changed]).astype(np.float64)
        value += (
            (routed_by_rank[:, :, changed] @ delta[:, :, None])
            .reshape(-1)
            .astype(np.int64)
        )
        per_rank[:, changed] = per_rank_now
    plan: list[tuple[int, int, int]] = []
    taken = [0] * num_ranks
    for expert, host in sorted(picks, key=lambda pick: position[pick[0]]):
        plan.append((expert, host, _LOCAL_EXPERTS + taken[host]))
        taken[host] += 1
    return plan


@torch.no_grad()
def fill(*, experts, ids: np.ndarray) -> None:
    """Fill this rank's replica rows from the owners' tables and publish the layer's
    table, from a pass's top-k physical ids (the same on every rank)."""
    replicas = experts.replicas
    tp_group = get_parallel().tp_group
    spec = get_spec()
    plan = plan_replicas(
        ids,
        num_ranks=tp_group.world_size,
        rows=replicas.w13.shape[0] - _LOCAL_EXPERTS,
        # Rows a request adds to a decode step: the draft block the target verifies.
        step_rows=(
            (spec.speculative_num_draft_tokens or 1)
            if spec.speculative_algorithm
            else 1
        ),
    )
    for expert, host, row in plan:
        if host == tp_group.rank_in_group:
            owner, local = divmod(expert, _LOCAL_EXPERTS)
            replicas.w13[row].copy_(experts.experts_w13_peers[owner][local])
            replicas.w2[row].copy_(experts.experts_w2_peers[owner][local])
            replicas.w13_scale[row] = experts.experts_w13_scale_all[expert]
            replicas.w2_scale[row] = experts.experts_w2_scale_all[expert]
    entries = [len(plan)]
    entries += [expert | host << 8 | row << 16 for expert, host, row in plan]
    # Behind the copies in stream order: a call reads the table and the rows together.
    replicas.table[: len(entries)] = torch.tensor(entries, dtype=torch.int32)
    replicas.filled = True
