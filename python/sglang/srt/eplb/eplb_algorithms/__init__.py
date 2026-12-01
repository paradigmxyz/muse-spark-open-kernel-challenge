from enum import Enum, auto
from typing import Optional

import torch

from sglang.srt.eplb.eplb_algorithms import (
    deepseek,
    deepseek_vec,
    elasticity_aware,
    swap,
)


class EplbAlgorithm(Enum):
    deepseek = auto()
    deepseek_hierarchical = auto()
    deepseek_vec = auto()
    deepseek_vec_hierarchical = auto()
    elasticity_aware = auto()
    elasticity_aware_hierarchical = auto()
    # Few moves from the current placement; no redundant experts.
    swap = auto()
    # TODO may have more algorithm later


def rebalance_experts(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_local_physical_experts: int,
    num_groups: Optional[int],
    num_nodes: int,
    algorithm: EplbAlgorithm,
    current_physical_to_logical_map: Optional[torch.Tensor] = None,
    extra_tokens_per_expert: Optional[torch.Tensor] = None,
):
    """``extra_tokens_per_expert`` ([layers, logical experts]): a second load profile
    (e.g. decode) that only ``swap`` balances, jointly with ``tokens_per_expert``."""
    if algorithm == EplbAlgorithm.swap:
        num_layers, num_logical_experts = tokens_per_expert.shape[-2:]
        if current_physical_to_logical_map is None:
            current_physical_to_logical_map = torch.arange(
                num_logical_experts
            ).expand(num_layers, -1)
        return swap.rebalance_experts(
            weight=tokens_per_expert.sum(dim=0),
            current_physical_to_logical_map=current_physical_to_logical_map,
            num_gpus=num_physical_experts // num_local_physical_experts,
            extra_weights=(
                [extra_tokens_per_expert] if extra_tokens_per_expert is not None else []
            ),
        )

    if algorithm in [EplbAlgorithm.deepseek, EplbAlgorithm.deepseek_hierarchical]:
        return deepseek.rebalance_experts(
            weight=tokens_per_expert.sum(dim=0),
            num_replicas=num_physical_experts,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=num_physical_experts // num_local_physical_experts,
            enable_hierarchical=algorithm == EplbAlgorithm.deepseek_hierarchical,
        )

    if algorithm in [
        EplbAlgorithm.deepseek_vec,
        EplbAlgorithm.deepseek_vec_hierarchical,
    ]:
        return deepseek_vec.rebalance_experts(
            tokens_per_expert=tokens_per_expert,
            num_physical_experts=num_physical_experts,
            num_local_physical_experts=num_local_physical_experts,
            num_groups=num_groups,
            num_nodes=num_nodes,
            enable_hierarchical=algorithm == EplbAlgorithm.deepseek_vec_hierarchical,
        )

    if algorithm in [
        EplbAlgorithm.elasticity_aware,
        EplbAlgorithm.elasticity_aware_hierarchical,
    ]:
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        return elasticity_aware.rebalance_experts(
            weight=tokens_per_expert.sum(dim=0),
            num_replicas=num_physical_experts,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=num_physical_experts // num_local_physical_experts,
            enable_hierarchical=(
                algorithm == EplbAlgorithm.elasticity_aware_hierarchical
            ),
            active_ranks=(
                ElasticEPStateManager.instance().active_ranks
                if ElasticEPStateManager.instance() is not None
                else ElasticEPStateManager.healthy_rank_state()
            ),
        )

    raise NotImplementedError


def compute_algorithm(
    raw_algorithm: str,
    num_groups: Optional[int],
    num_nodes: int,
) -> EplbAlgorithm:
    if raw_algorithm != "auto":
        return EplbAlgorithm[raw_algorithm]

    # TODO test on real scenarios and know which ones perform better
    if (num_groups is not None) and (num_groups % num_nodes == 0):
        return EplbAlgorithm.deepseek_hierarchical
    else:
        return EplbAlgorithm.deepseek
