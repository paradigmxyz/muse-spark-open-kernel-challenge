"""Hopper expert-parallel Marlin tile for small batches.

Stock sizes the tile from ``tokens * top_k / local_experts``, as if every
route landed on this rank. Under expert parallelism most routes are remote,
so that tile is wider than the rows this GEMM multiplies. One call on the
smaller of the stock tile and the route-density tile keeps the global expert
alignment the kernel already uses.

``local`` is the same tile with this rank's expert count as the histogram.
``split`` is two calls. Neither is the default. Prefill, SM100, and every
non-Marlin backend keep the stock call.
"""

from __future__ import annotations

from dataclasses import dataclass

# Above this the stock occupancy tile is already the narrower one, and prefill
# stays on that call.
_SMALL_BATCH_TOKENS = 256
_CANDIDATES = (8, 16, 32, 48, 64)


@dataclass(frozen=True)
class MarlinSlice:
    start: int
    stop: int
    block_size_m: int
    align_experts: int


def stock_block_size_m(num_tokens: int, topk: int, local_experts: int) -> int:
    block = _CANDIDATES[-1]
    for block in _CANDIDATES:
        if num_tokens * topk / local_experts / block < 0.9:
            return block
    return block


# Mean routes per expert (tokens * top_k / global_experts) where tile 16
# first beats tile 8. That is 72 tokens at top-k 8 and 256 experts: the
# cost model and the H200 timings both leave 64 on tile 8 and put 80 on
# tile 16. Tile 32 is not used inside the 256-token cap.
_TILE_16_MEAN = 2.25


def route_tile(num_tokens: int, topk: int, global_experts: int) -> int:
    """Tile 8 below the measured mean, tile 16 from there on.

    The mean is ``tokens * top_k / global_experts``. Callers only consult
    this inside the 256-token cap, so the result is 8 or 16.
    """
    mean = num_tokens * topk / global_experts
    if mean < _TILE_16_MEAN:
        return 8
    return 16


def stock_slice(
    num_tokens: int,
    topk: int,
    local_experts: int,
    global_experts: int,
    *,
    ep: bool,
) -> MarlinSlice:
    align = global_experts if ep else local_experts
    return MarlinSlice(
        0,
        num_tokens,
        stock_block_size_m(num_tokens, topk, local_experts),
        align,
    )


def verify_marlin_slices(
    num_tokens: int,
    topk: int,
    local_experts: int,
    global_experts: int,
    *,
    use_marlin: bool,
    ep: bool,
    sm_major: int,
    strategy: str = "tile",
) -> tuple[MarlinSlice, ...] | None:
    """Planned slices, or ``None`` so the caller keeps the stock call.

    ``tile`` is one call: the smaller of the stock tile and the route-density
    tile, aligned to every expert. ``local`` uses this rank's expert count.
    ``split`` divides the batch only when the route-density tile is 32 rows,
    which this rule never selects inside the cap.
    """
    if (
        not use_marlin
        or not ep
        or sm_major != 9
        or num_tokens <= 0
        or num_tokens > _SMALL_BATCH_TOKENS
        or strategy == "stock"
    ):
        return None
    whole = route_tile(num_tokens, topk, global_experts)
    stock = stock_block_size_m(num_tokens, topk, local_experts)
    if strategy == "local":
        return (
            MarlinSlice(0, num_tokens, min(stock, whole), local_experts),
        )
    if strategy == "split":
        if whole < 32 or num_tokens < 2:
            return (
                MarlinSlice(0, num_tokens, min(stock, whole), global_experts),
            )
        mid = num_tokens // 2
        return (
            MarlinSlice(0, mid, route_tile(mid, topk, global_experts), global_experts),
            MarlinSlice(
                mid,
                num_tokens,
                route_tile(num_tokens - mid, topk, global_experts),
                global_experts,
            ),
        )
    if strategy != "tile":
        raise ValueError(f"unknown Marlin strategy {strategy}")
    return (MarlinSlice(0, num_tokens, min(stock, whole), global_experts),)
