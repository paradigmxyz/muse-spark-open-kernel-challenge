"""Expert placement for expert-parallel Muse Spark.

With expert parallelism every rank holds a block of consecutive experts, and a layer's all-reduce waits for the rank
that has the most expert work. Experts whose router rows are alike fire for the same tokens, so the checkpoint's order
leaves some ranks with more work than others. The placement here is a permutation of the expert index, chosen from the
router weight when the weights load: experts with alike rows go to different ranks. The router keeps the checkpoint's
rows and score bias, so its top-k is the checkpoint's, exact score ties included (lowest checkpoint id), and the
routing op renames the ids it emits to placed positions (its expert mapping): the EP map and every kernel see
ordinary expert ids, and each output equals the checkpoint order's up to the order in which a token's expert
outputs are summed.
"""

from __future__ import annotations

import torch


def expert_order_from_router(
    router_weight: torch.Tensor, ep_size: int, sweeps: int = 2
) -> torch.Tensor:
    """``order`` [E] int64: position ``p`` of the placed index holds checkpoint expert ``order[p]``; rank ``r`` hosts
    positions ``[r * E / ep_size, (r + 1) * E / ep_size)``.

    Greedy assignment in the order of each expert's strongest similarity, to the rank with room whose members it is
    least alike, then ``sweeps`` passes of pairwise swaps that lower the within-rank similarity. Deterministic, but
    not bit-stable across BLAS builds: one rank computes it and the others receive it.
    """
    num_experts = router_weight.shape[0]
    per_rank = num_experts // ep_size
    w = router_weight.detach().to(device="cpu", dtype=torch.float64)
    w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-30)
    sim = w @ w.T
    sim.fill_diagonal_(0.0)
    place = torch.full((num_experts,), -1, dtype=torch.int64)
    # affinity[x, r]: summed similarity of expert x to the members of rank r
    affinity = torch.zeros((num_experts, ep_size), dtype=torch.float64)
    room = torch.full((ep_size,), per_rank, dtype=torch.int64)
    inf = torch.tensor(float("inf"), dtype=torch.float64)
    for x in torch.argsort(-sim.max(dim=1).values, stable=True).tolist():
        r = int(torch.where(room > 0, affinity[x], inf).argmin())
        place[x] = r
        room[r] -= 1
        affinity[:, r] += sim[:, x]
    index = torch.arange(num_experts)
    for _ in range(sweeps):
        for a in range(num_experts):
            ra = int(place[a])
            # Change of the within-rank similarity when a swaps with each expert b of another rank.
            delta = (
                affinity[:, ra]
                - affinity[a, ra]
                + affinity[a, place]
                - affinity[index, place]
                - 2 * sim[a]
            )
            delta[place == ra] = inf
            b = int(delta.argmin())
            if float(delta[b]) < -1e-9:
                rb = int(place[b])
                place[a], place[b] = rb, ra
                affinity[:, ra] += sim[:, b] - sim[:, a]
                affinity[:, rb] += sim[:, a] - sim[:, b]
    return torch.cat([torch.nonzero(place == r).flatten() for r in range(ep_size)])


def select_experts(stack: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
    """``stack[expert_ids]`` along dim 0, also for the one-byte float dtypes ``index_select`` does not take."""
    expert_ids = expert_ids.to(stack.device)
    if stack.dtype.itemsize == 1 and stack.dtype != torch.uint8:
        return stack.view(torch.uint8).index_select(0, expert_ids).view(stack.dtype)
    return stack.index_select(0, expert_ids)
