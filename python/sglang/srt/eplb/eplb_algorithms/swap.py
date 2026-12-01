"""Rebalance by swapping experts away from the current placement: repeatedly swap
one expert of the most loaded GPU with one of another GPU (the pair that lowers the
larger load most) until max / mean load reaches ``target_imbalance``, no swap helps,
or ``max_swaps_per_layer``. Load profiles (e.g. prefill, decode) are balanced at once,
each normalized to its total; Muse Spark moves ~14-20 experts per layer, not 255."""

from typing import Sequence, Tuple

import torch


def rebalance_experts(
    weight: torch.Tensor,
    current_physical_to_logical_map: torch.Tensor,
    num_gpus: int,
    target_imbalance: float = 1.02,
    max_swaps_per_layer: int = 64,
    extra_weights: Sequence[torch.Tensor] = (),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``weight`` and each of ``extra_weights``: [layers, logical experts] loads;
    ``current_physical_to_logical_map``: [layers, physical experts], one slot per
    logical expert, split evenly and contiguously over ``num_gpus``. Returns the
    ``deepseek.rebalance_experts`` triple (one replica per expert)."""
    num_layers, num_logical_experts = weight.shape
    phy2log = current_physical_to_logical_map.to(torch.int64).cpu().clone()
    if phy2log.shape != (num_layers, num_logical_experts):
        raise ValueError(
            f"swap EPLB needs one physical slot per logical expert; got placement "
            f"{tuple(phy2log.shape)} for {num_logical_experts} logical experts"
        )
    assert num_logical_experts % num_gpus == 0
    slots_per_gpu = num_logical_experts // num_gpus
    # [profiles, layers, experts], each profile a share of its layer total (or zero).
    profiles = torch.stack([w.float().cpu() for w in (weight, *extra_weights)])
    profiles = profiles / profiles.sum(-1, keepdim=True).clamp(min=1e-12)
    num_profiles = profiles.shape[0]
    layers = torch.arange(num_layers)
    active = torch.ones(num_layers, dtype=torch.bool)

    for _ in range(max_swaps_per_layer):
        slot_weight = profiles.gather(
            2, phy2log.expand(num_profiles, -1, -1)
        ).view(num_profiles, num_layers, num_gpus, slots_per_gpu)
        # Relative load (1 = mean) per profile and GPU, then the worst profile.
        load = slot_weight.sum(-1) * num_gpus
        gpu_load = load.amax(0)
        high = gpu_load.argmax(-1)
        high_load = gpu_load[layers, high]
        active &= high_load > target_imbalance
        if not active.any():
            break
        # moved[p, l, i, g, j]: profile-p load moved from the high GPU to GPU g by
        # swapping the high GPU's slot i with GPU g's slot j.
        moved = (
            slot_weight[:, layers, high][:, :, :, None, None]
            - slot_weight[:, :, None, :, :]
        ) * num_gpus
        new_high = load[:, layers, high][:, :, None, None, None] - moved
        new_other = load[:, :, None, :, None] + moved
        new_max = torch.maximum(new_high.amax(0), new_other.amax(0))
        new_max[layers, :, high, :] = float("inf")
        best = new_max.view(num_layers, -1).min(-1)
        active &= best.values < high_load
        if not active.any():
            break
        swap_layers = layers[active]
        slot_i = best.indices // (num_gpus * slots_per_gpu)
        other_gpu = best.indices // slots_per_gpu % num_gpus
        slot_j = best.indices % slots_per_gpu
        src = (high * slots_per_gpu + slot_i)[active]
        dst = (other_gpu * slots_per_gpu + slot_j)[active]
        src_expert = phy2log[swap_layers, src].clone()
        phy2log[swap_layers, src] = phy2log[swap_layers, dst]
        phy2log[swap_layers, dst] = src_expert

    log2phy = torch.empty_like(phy2log)
    log2phy.scatter_(
        1, phy2log, torch.arange(num_logical_experts).expand(num_layers, -1)
    )
    expert_count = torch.ones(num_layers, num_logical_experts, dtype=torch.int64)
    return phy2log, log2phy.unsqueeze(-1), expert_count


__all__ = ["rebalance_experts"]
