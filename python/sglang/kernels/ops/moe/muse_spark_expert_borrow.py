from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.muse_spark_nvfp4_experts import (
    _NUM_EXPERTS,
    _TILE_KCYC_ONE_CHAIN,
    _num_sms,
    _split_table_on,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module
_ROUTE_CHUNK = 2048
_BORROW_MIN_ROUTES = 24576


@cache_once
def _jit_expert_borrow_module() -> Module:
    return load_jit(
        "muse_spark_expert_borrow",
        cuda_files=["muse_spark/expert_borrow.cuh"],
        cuda_wrappers=[
            ("count", "expert_borrow::count"),
            ("plan", "expert_borrow::plan"),
            ("remap", "expert_borrow::remap"),
            ("pull", "expert_borrow::pull"),
        ],
        extra_cuda_cflags=["-DNVFP4_EXPERTS_ONE_CHAIN=1"],
        extra_dependencies=["cutlass"],
    )


@cache_once
def _unit_costs_on(device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [[round(100 * c) for c in units] for units in _TILE_KCYC_ONE_CHAIN.values()],
        dtype=torch.int32,
        device=device,
    )


def borrow_count(topk_ids_flat: torch.Tensor) -> torch.Tensor:
    """int32 [R] global ids -> int32 [ceil(R / 2048), 256]: routes per expert in each 2,048-route chunk."""
    counts_rows = topk_ids_flat.new_empty(
        (-(-topk_ids_flat.shape[0] // _ROUTE_CHUNK), _NUM_EXPERTS)
    )
    _jit_expert_borrow_module().count(topk_ids_flat, counts_rows)
    return counts_rows


def borrow_plan(counts_rows: torch.Tensor, k: int, moves_out: torch.Tensor) -> None:
    """Writes moves_out int32 [8 k, 5] (expert, donor, receiver, tiles, slot; -1 unused); none below the floor."""
    device = counts_rows.device
    _jit_expert_borrow_module().plan(
        counts_rows,
        k,
        _split_table_on(True, device),
        _unit_costs_on(device),
        _num_sms(device),
        _BORROW_MIN_ROUTES,
        moves_out,
    )


def borrow_remap(
    topk_ids_flat: torch.Tensor,
    counts_rows: torch.Tensor,
    moves: torch.Tensor,
    rank: int,
    home_ids_out: torch.Tensor,
    borrowed_ids_out: torch.Tensor,
) -> None:
    """Writes rank's home ids (donated routes -1) and borrowed ids (received routes' scratch slot, else -1)."""
    _jit_expert_borrow_module().remap(
        topk_ids_flat, counts_rows, moves, rank, home_ids_out, borrowed_ids_out
    )


def borrow_pull(
    moves: torch.Tensor,
    rank: int,
    peer_w13: torch.Tensor,
    peer_w2: torch.Tensor,
    peer_s13: torch.Tensor,
    peer_s2: torch.Tensor,
    scratch_w13: torch.Tensor,
    scratch_w2: torch.Tensor,
    scratch_s13: torch.Tensor,
    scratch_s2: torch.Tensor,
    pulls: torch.Tensor,
    num_ctas: int,
) -> None:
    """Copies each expert this rank receives from its donor's banks into its scratch slot; pulls[0] counts copies."""
    _jit_expert_borrow_module().pull(
        moves,
        rank,
        peer_w13,
        peer_w2,
        peer_s13,
        peer_s2,
        scratch_w13,
        scratch_w2,
        scratch_s13,
        scratch_s2,
        pulls,
        num_ctas,
    )
