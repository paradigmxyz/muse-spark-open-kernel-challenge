"""Expert placement search for expert load balancing (CUDA, JIT-compiled)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_expert_placement_module() -> Module:
    return load_jit(
        "expert_placement_search",
        cuda_files=["moe/expert_placement_search.cuh"],
        cuda_wrappers=[("expert_placement_search", "expert_placement_search")],
    )


def preload_expert_placement_search() -> None:
    _jit_expert_placement_module()


def expert_placement_search(
    load: torch.Tensor, rank_of: torch.Tensor, num_ranks: int, max_sweeps: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Swap experts between ranks while the busiest rank's summed load falls.

    ``load``: ``[layers, passes, experts]`` int32, non-negative; ``rank_of``:
    ``[layers, experts]`` int32. Returns the new ``rank_of`` and ``cost``
    ``[layers, 2]`` int64, the summed busiest-rank load before and after. A
    pass's totals must stay below 2**22 (their squares fit 64 bits).
    """
    new_rank_of = rank_of.contiguous().clone()
    cost = torch.empty((load.shape[0], 2), dtype=torch.int64, device=load.device)
    with torch.cuda.device(load.device):
        _jit_expert_placement_module().expert_placement_search(
            load.contiguous(), new_rank_of, cost, num_ranks, max_sweeps
        )
    return new_rank_of, cost
