from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _swap_search_kernel(
    counts_ptr,  # [L, E, P] int64
    loads_ptr,  # [L, P, G] int64, updated in place
    owner_ptr,  # [L, E] int64, updated in place
    best_ptr,  # [L] int64, updated in place
    a_ptr,  # [R, L, K] int64
    b_ptr,  # [R, L, K] int64
    num_layers,
    num_experts,
    num_passes,
    num_rounds,
    K: tl.constexpr,
    G: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    layer = tl.program_id(0).to(tl.int64)
    counts = counts_ptr + layer * num_experts * num_passes
    loads = loads_ptr + layer * num_passes * G
    owner = owner_ptr + layer * num_experts
    ks = tl.arange(0, K)
    gpus = tl.arange(0, G)
    big = tl.full((K,), 0x7FFFFFFFFFFFFFFF, tl.int64)
    best = tl.load(best_ptr + layer)
    for r in range(num_rounds):
        offset = (r * num_layers + layer) * K + ks
        a = tl.load(a_ptr + offset)
        b = tl.load(b_ptr + offset)
        ga = tl.load(owner + a)
        gb = tl.load(owner + b)
        value = tl.zeros((K,), tl.int64)
        for p0 in range(0, num_passes, BLOCK_P):
            p = p0 + tl.arange(0, BLOCK_P)
            mask = p < num_passes
            delta = tl.load(
                counts + b[:, None] * num_passes + p[None, :],
                mask=mask[None, :],
                other=0,
            ) - tl.load(
                counts + a[:, None] * num_passes + p[None, :],
                mask=mask[None, :],
                other=0,
            )  # [K, BLOCK_P]
            tile = tl.load(
                loads + p[:, None] * G + gpus[None, :], mask=mask[:, None], other=0
            )  # [BLOCK_P, G]
            trial = (
                tile[None, :, :]
                + tl.where(
                    gpus[None, None, :] == ga[:, None, None], delta[:, :, None], 0
                )
                - tl.where(
                    gpus[None, None, :] == gb[:, None, None], delta[:, :, None], 0
                )
            )
            value += tl.sum(tl.max(trial, axis=2), axis=1)
        value = tl.where(ga == gb, big, value)
        pick_value = tl.min(value, axis=0)
        pick = tl.min(tl.where(value == pick_value, ks, K), axis=0)
        if pick_value < best:
            chosen = ks == pick
            pa = tl.sum(tl.where(chosen, a, 0), axis=0)
            pb = tl.sum(tl.where(chosen, b, 0), axis=0)
            pga = tl.sum(tl.where(chosen, ga, 0), axis=0)
            pgb = tl.sum(tl.where(chosen, gb, 0), axis=0)
            for p0 in range(0, num_passes, BLOCK_P):
                p = p0 + tl.arange(0, BLOCK_P)
                mask = p < num_passes
                d = tl.load(counts + pb * num_passes + p, mask=mask, other=0) - tl.load(
                    counts + pa * num_passes + p, mask=mask, other=0
                )
                la = tl.load(loads + p * G + pga, mask=mask, other=0)
                lb = tl.load(loads + p * G + pgb, mask=mask, other=0)
                tl.store(loads + p * G + pga, la + d, mask=mask)
                tl.store(loads + p * G + pgb, lb - d, mask=mask)
            tl.store(owner + pa, pgb)
            tl.store(owner + pb, pga)
            best = pick_value
        tl.debug_barrier()
    tl.store(best_ptr + layer, best)


def _swap_search(
    counts: torch.Tensor,
    loads: torch.Tensor,
    owner: torch.Tensor,
    best: torch.Tensor,
    a_all: torch.Tensor,
    b_all: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each round, every layer keeps its best of K pairwise swaps if it lowers the objective.

    counts [L, passes, E]; loads [L, passes, G]; owner [L, E]; best [L]; a_all, b_all [R, L, K].
    On CUDA one program per layer runs all rounds; integer math, so it matches the loop exactly.
    """
    num_layers, num_passes, num_experts = counts.shape
    num_rounds, _, proposals = a_all.shape
    if counts.is_cuda:
        loads, owner, best = loads.contiguous(), owner.contiguous(), best.contiguous()
        _swap_search_kernel[(num_layers,)](
            counts.transpose(1, 2).contiguous(),
            loads,
            owner,
            best,
            a_all.contiguous(),
            b_all.contiguous(),
            num_layers,
            num_experts,
            num_passes,
            num_rounds,
            K=proposals,
            G=loads.shape[2],
            BLOCK_P=256,
            num_warps=16,
        )
        return loads, owner, best
    layers = torch.arange(num_layers, device=counts.device)
    for a, b in zip(a_all, b_all):
        ga, gb = owner.gather(1, a), owner.gather(1, b)
        delta = (
            counts.gather(2, b[:, None, :].expand(-1, num_passes, -1))
            - counts.gather(2, a[:, None, :].expand(-1, num_passes, -1))
        ).transpose(1, 2)  # [L, K, passes]
        trial = loads[:, None].expand(-1, proposals, -1, -1).clone()
        index = (-1, -1, num_passes, 1)
        trial.scatter_add_(3, ga[..., None, None].expand(index), delta[..., None])
        trial.scatter_add_(3, gb[..., None, None].expand(index), -delta[..., None])
        value = trial.amax(3).sum(2).masked_fill(ga == gb, torch.iinfo(torch.int64).max)
        pick = value.argmin(1)
        keep = value[layers, pick] < best
        loads = torch.where(keep[:, None, None], trial[layers, pick], loads)
        best = torch.where(keep, value[layers, pick], best)
        a, b = a[layers, pick], b[layers, pick]
        ga, gb = ga[layers, pick], gb[layers, pick]
        owner[layers, a] = torch.where(keep, gb, ga)
        owner[layers, b] = torch.where(keep, ga, gb)
    return loads, owner, best


def warmup(device: torch.device, num_gpus: int, proposals_per_round: int = 8) -> None:
    """Compile the swap-search kernel (both pass-count alignments) before serving."""
    if device.type != "cuda":
        return
    for num_passes in (16, 17):
        counts = torch.ones(2, num_passes, 16, dtype=torch.int64, device=device)
        owner = (torch.arange(16, device=device) % num_gpus).expand(2, -1).contiguous()
        loads = _loads(counts, owner, num_gpus)
        rounds = torch.zeros(
            3, 2, proposals_per_round, dtype=torch.int64, device=device
        )
        _swap_search(counts, loads, owner, loads.amax(2).sum(1), rounds, rounds)


def _greedy_owner(total: torch.Tensor, num_gpus: int) -> torch.Tensor:
    """Most-loaded experts first, each to the least-loaded GPU with a free slot."""
    num_layers, num_experts = total.shape
    per_gpu = num_experts // num_gpus
    total = total.cpu()
    order = torch.stack(
        [total[layer].argsort(descending=True) for layer in range(num_layers)]
    )
    owner = torch.empty(num_layers, num_experts, dtype=torch.int64)
    load = torch.zeros(num_layers, num_gpus, dtype=torch.int64)
    filled = torch.zeros(num_layers, num_gpus, dtype=torch.int64)
    layers = torch.arange(num_layers)
    full = torch.iinfo(torch.int64).max
    # All layers at once; argmin takes the first least-loaded GPU, as min() did per layer.
    for rank in range(num_experts):
        expert = order[:, rank]
        gpu = load.masked_fill(filled >= per_gpu, full).argmin(1)
        owner[layers, expert] = gpu
        load[layers, gpu] += total[layers, expert]
        filled[layers, gpu] += 1
    return owner


def _loads(counts: torch.Tensor, owner: torch.Tensor, num_gpus: int) -> torch.Tensor:
    num_layers, num_passes, _ = counts.shape
    loads = torch.zeros(
        num_layers, num_passes, num_gpus, dtype=torch.int64, device=counts.device
    )
    return loads.scatter_add_(2, owner[:, None, :].expand(-1, num_passes, -1), counts)


def rebalance_experts(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_gpus: int,
    current_phy2log: Optional[torch.Tensor] = None,
    num_rounds: int = 500,
    proposals_per_round: int = 8,
    seed: int = 0,
    min_gain_divisor: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Placement without replicas that minimizes the busiest GPU's rows in every pass.

    Balancing summed load lets GPUs trade turns being the bottleneck from pass to pass;
    a forward waits for its busiest GPU, so this sums that GPU's rows over the recorded
    passes instead. The search starts from the better of a greedy packing and the
    current placement, then each round tries random pairwise swaps in every layer and
    keeps the best one that lowers the objective.

    Moving experts pauses serving, so a layer keeps its current placement unless the
    search lowers that layer's objective by at least 1 / min_gain_divisor.

    tokens_per_expert: [num_passes, num_layers, num_logical_experts]
    current_phy2log: [num_layers, num_physical_experts], the placement being served
    Returns phy2log [L, P], log2phy [L, E, 1], logcnt [L, E] like the other algorithms.
    """
    num_passes, num_layers, num_experts = tokens_per_expert.shape
    if num_physical_experts != num_experts:
        raise NotImplementedError("per-pass EPLB does not place redundant experts")
    device = tokens_per_expert.device
    per_gpu = num_experts // num_gpus
    # Integer counts keep every rank's search exact, so all ranks pick the same placement.
    counts = tokens_per_expert.long().permute(1, 0, 2).contiguous()  # [L, passes, E]

    owner = _greedy_owner(counts.sum(1), num_gpus).to(device)
    loads = _loads(counts, owner, num_gpus)
    best = loads.amax(2).sum(1)
    if current_phy2log is not None:
        current = torch.empty_like(owner)
        current.scatter_(
            1,
            current_phy2log.to(device).long(),
            (torch.arange(num_experts, device=device) // per_gpu).expand(
                num_layers, -1
            ),
        )
        current_loads = _loads(counts, current, num_gpus)
        current_best = current_loads.amax(2).sum(1)
        use_current = current_best <= best
        owner = torch.where(use_current[:, None], current, owner)
        loads = torch.where(use_current[:, None, None], current_loads, loads)
        best = torch.where(use_current, current_best, best)

    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (num_rounds, num_layers, proposals_per_round)
    a_all = torch.randint(num_experts, shape, device=device, generator=generator)
    b_all = torch.randint(num_experts, shape, device=device, generator=generator)
    loads, owner, best = _swap_search(counts, loads, owner, best, a_all, b_all)

    # Within a GPU keep logical order, so an unchanged layer maps to identity.
    phy2log = (owner * num_experts + torch.arange(num_experts, device=device)).argsort(
        1
    )
    if current_phy2log is not None:
        small_gain = (current_best - best) * min_gain_divisor < current_best
        current_phy2log = current_phy2log.to(device=device, dtype=phy2log.dtype)
        phy2log = torch.where(small_gain[:, None], current_phy2log, phy2log)
    log2phy = torch.empty_like(phy2log)
    log2phy.scatter_(
        1, phy2log, torch.arange(num_experts, device=device).expand(num_layers, -1)
    )
    logcnt = torch.ones_like(phy2log)
    return phy2log, log2phy[:, :, None], logcnt
