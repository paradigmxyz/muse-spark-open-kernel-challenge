"""Per-chunk EP rebalancing of the SP prefill MoE (EP = TP), planned identically per rank."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

MAX_SLOTS, MAX_MOVES, MAX_BLOCKS, TABLE_CTAS = 8, 32, 32, 128  # table capacities, not tuned


@cache_once
def _module(num_experts: int, num_ranks: int):
    args = make_cpp_args(num_experts, num_ranks)
    return load_jit(
        "muse_spark_ep_rebalance",
        *args,
        cuda_files=["moe/muse_spark_ep_rebalance.cuh"],
        cuda_wrappers=[(n, f"ep_rebalance_{n}<{args}>") for n in ("plan", "map", "tables", "copy")],
    )


def block_tokens(num_tokens: int) -> int:
    return max(512, -(-num_tokens // MAX_BLOCKS))


def plan(ids, real, *, num_experts, num_ranks, slots, min_move, first_cost, slot_cost, cap, max_lend):
    """``ids`` [T, top_k], first ``real`` tokens counted -> assign [E, blocks] int8 (rank),
    slot [R, E] int8, borrowed [R, MAX_SLOTS] int32 (-1: free), info [R, 4] int32."""
    bt = block_tokens(ids.shape[0])
    nb, new = -(-ids.shape[0] // bt), ids.new_empty
    out = (new((num_experts, nb), dtype=torch.int8), new((num_ranks, num_experts), dtype=torch.int8),
           new((num_ranks, MAX_SLOTS)), new((num_ranks, 4)))  # fmt: skip
    _module(num_experts, num_ranks).plan(
        ids, real, new((nb, num_experts)), *out, bt, slots, min_move, first_cost, slot_cost, MAX_MOVES, cap, max_lend
    )
    return out


def map_routes(ids, real, assign, slot, *, rank):
    """(own local id, borrowed slot, either) [T, top_k] int32 per route, -1 where this rank does not compute it."""
    out = [torch.empty_like(ids) for _ in range(3)]
    _module(*assign.shape[:1], slot.shape[0]).map(ids, real, assign, slot, *out, block_tokens(ids.shape[0]), rank)
    return out


def route_tables(own, bor, *, num_experts, num_ranks, slots, rows, block_m):
    """One wgmma block table (own experts' blocks, then borrowed slots'): sorted route ids,
    expert ids, [3, 2] (padded rows, first block) of all/own/borrowed. ``rows`` >= routes +
    (own experts + slots) * (block_m - 1)."""
    bins = num_experts // num_ranks + MAX_SLOTS
    out = own.new_empty(rows), own.new_empty(-(-rows // block_m)), own.new_empty((3, 2))
    _module(num_experts, num_ranks).tables(own, bor, own.new_empty((bins, TABLE_CTAS)), *out, slots, block_m)
    return out


def pull(borrowed_row, peers, scratch, gs_all, gs, *, num_ctas):
    """Copy this rank's borrowed experts from their owners (``peers`` [4, R] int64 bases) into ``scratch``."""
    _module(gs_all[0].shape[0], peers.shape[1]).copy(borrowed_row, peers, *scratch, *gs_all, *gs, num_ctas)
