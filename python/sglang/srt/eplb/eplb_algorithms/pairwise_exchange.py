import torch


def rebalance_experts(
    tokens_per_expert: torch.Tensor,
    current_layout: torch.Tensor,
    num_local_experts: int,
):
    """Balance each layer by exchanging slots between its busiest and least busy rank.

    Starting from the deployed placement leaves the other experts in their current
    slots. Each layer makes at most as many exchanges as there are ranks in one
    update. Later windows continue from that placement.
    """
    load = tokens_per_expert.sum(dim=0).to(device="cpu", dtype=torch.int64)
    layers, experts = load.shape
    ranks, remainder = divmod(experts, num_local_experts)
    identity = torch.arange(experts).expand(layers, -1)
    layout = current_layout.to(device="cpu", dtype=torch.int64).clone()
    if (
        remainder
        or layout.shape != load.shape
        or not torch.equal(layout.sort(dim=1).values, identity)
    ):
        raise ValueError("Pairwise exchange requires one slot per expert and equal capacity on every rank")

    slots = layout.view(layers, ranks, num_local_experts)
    layer = torch.arange(layers)
    for _ in range(ranks):
        by_slot = load[layer[:, None, None], slots]
        by_rank = by_slot.sum(dim=2)
        high = by_rank.argmax(dim=1)
        low = by_rank.argmin(dim=1)
        gap = (by_rank[layer, high] - by_rank[layer, low])[:, None, None]
        transfer = by_slot[layer, high][:, :, None] - by_slot[layer, low][:, None, :]
        # A transfer of half the gap equalizes this pair. Exclude swaps that
        # merely reverse the imbalance or move weights for no reduction.
        improves = (transfer > 0) & (transfer < gap)
        active = layer[improves.flatten(1).any(dim=1)]
        if not len(active):
            break
        residual = (gap - 2 * transfer).abs().masked_fill(~improves, torch.iinfo(torch.int64).max)
        choice = residual.flatten(1).argmin(dim=1)
        source = (active, high[active], choice[active] // num_local_experts)
        dest = (active, low[active], choice[active] % num_local_experts)
        old = slots[source]
        slots[source] = slots[dest]
        slots[dest] = old

    inverse = layout.argsort(dim=1).unsqueeze(-1)
    return layout, inverse, torch.ones_like(layout)
