"""SM90 NVFP4 expert kernels for Muse Spark."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
TOP_K = 8
NUM_LOCAL_EXPERTS = 32
# Cap per-launch scratch allocation.
MAX_TOKENS_PER_PASS = 16384
_ROUTE_BLOCK_TOKENS = 128
# Select the remainder tile plan in routing.cuh.
_FINE1_MIN_TOKENS = 2048
MIN_TILE_ROWS = 32
SMALL_MIN_TILE_ROWS = 8
SMALL_TILES_MAX_TOKENS = 16 * NUM_LOCAL_EXPERTS
# Matches kSmallTilesOnly in expert_gemm.cuh.
_SMALL_TILES_FINE = 0


@cache_once
def _jit_module() -> Module:
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("muse_spark_nvfp4_moe_sm90 needs an SM90 (Hopper) GPU")
    return load_jit(
        "muse_spark_nvfp4_moe_sm90",
        cuda_files=["muse_spark/nvfp4_moe_sm90/nvfp4_moe_sm90.cuh"],
        cuda_wrappers=[
            ("route", "muse_spark_moe_sm90_route"),
            ("gather_plan", "muse_spark_moe_sm90_gather_plan"),
            ("gather_plan_small_tiles", "muse_spark_moe_sm90_gather_plan_small_tiles"),
            ("partition_tiles", "muse_spark_moe_sm90_partition_tiles"),
            ("expert_gemms", "muse_spark_moe_sm90_expert_gemms"),
        ],
        # Match silu_and_mul's fast-math settings.
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def load_module() -> None:
    """Load the JIT module before CUDA graph capture."""
    _jit_module()


def scratch_rows(num_tokens: int) -> int:
    """Bound scratch rows by all top-k routes plus 64 padding rows per expert."""
    return TOP_K * num_tokens + 2048


def _max_tiles(num_tokens: int) -> int:
    # 32-row units plus two remainder tiles per local expert.
    return TOP_K * num_tokens // 32 + 64


def muse_spark_nvfp4_moe_sm90(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    num_ctas: int,
    min_tile_rows: int | None = None,
    *,
    sp_gather=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local expert outputs from BF16 activations and repacked NVFP4 weights.

    Supports 1 to MAX_TOKENS_PER_PASS tokens. Only rows indexed by
    nonnegative entries in the returned route map are valid.
    """
    module = _jit_module()
    num_tokens = x.shape[0]
    device = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    num_blocks = -(-num_tokens // _ROUTE_BLOCK_TOKENS)
    max_tiles = _max_tiles(num_tokens)
    fine = 1 if num_tokens >= _FINE1_MIN_TOKENS else 2
    if min_tile_rows not in (None, MIN_TILE_ROWS, SMALL_MIN_TILE_ROWS):
        raise ValueError(
            f"min_tile_rows must be {SMALL_MIN_TILE_ROWS} or {MIN_TILE_ROWS} (or None for the default); got {min_tile_rows!r}"
        )
    small_tiles = (
        min_tile_rows == SMALL_MIN_TILE_ROWS and num_tokens <= SMALL_TILES_MAX_TOKENS
    )
    # Reserve a separate queue head and counters for the small-tile launch.
    num_small_counters = 1 + NUM_LOCAL_EXPERTS if small_tiles else 0
    counter_done = torch.zeros(
        (1 + max_tiles + num_small_counters,), dtype=torch.int32, device=device
    )
    local_ids = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=device)
    ranks = torch.empty_like(local_ids)
    block_counts = torch.empty(
        (num_blocks, NUM_LOCAL_EXPERTS), dtype=torch.int32, device=device
    )
    counts = torch.empty((NUM_LOCAL_EXPERTS,), dtype=torch.int32, device=device)
    module.route(ids, expert_map, local_ids, ranks, block_counts, counts)

    rows = scratch_rows(num_tokens)
    xt = torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    route_rows = torch.empty_like(local_ids)
    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=device)
    num_tiles = torch.empty((1,), dtype=torch.int32, device=device)
    plan_args = (
        x.contiguous(),
        local_ids,
        ranks,
        block_counts,
        counts,
        xt,
        route_rows,
        tiles,
        num_tiles,
        fine,
    )
    inter = torch.empty((rows, INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device)
    # GEMM2 overwrites each input tile after GEMM1 finishes reading it.
    y = xt

    def run_tiles(tile_list, tile_count, counter, tile_fine):
        module.expert_gemms(
            w13,
            w2,
            xt,
            inter,
            y,
            tile_list,
            tile_count,
            w13_global_scale,
            w2_global_scale,
            counter,
            num_ctas,
            tile_fine,
        )

    if sp_gather is not None:
        cut, prefix_first, wait_first, wait_full = sp_gather
        assert not small_tiles and cut % _ROUTE_BLOCK_TOKENS == 0
        early, late = torch.empty_like(tiles), torch.empty_like(tiles)
        wave_counts = torch.empty((2,), dtype=torch.int32, device=device)
        late_counter = torch.zeros_like(counter_done)
        prefix, suffix = (0, cut), (cut, num_tokens)
        first, second = (prefix, suffix) if prefix_first else (suffix, prefix)
        # Run only tiles whose input rows all arrive in the first gather.
        wait_first()
        module.gather_plan(*plan_args, *first, True)
        module.partition_tiles(
            counts,
            block_counts,
            tiles,
            num_tiles,
            early,
            late,
            wave_counts,
            cut // _ROUTE_BLOCK_TOKENS,
            fine,
            prefix_first,
        )
        run_tiles(early, wave_counts[:1], counter_done, fine)
        # Fill the remaining input rows without overwriting completed tiles.
        wait_full()
        module.gather_plan(*plan_args, *second, False)
        run_tiles(late, wave_counts[1:], late_counter, fine)
    elif small_tiles:
        small_tile_list = torch.empty(
            (NUM_LOCAL_EXPERTS, 4), dtype=torch.int32, device=device
        )
        num_small_tiles = torch.empty((1,), dtype=torch.int32, device=device)
        module.gather_plan_small_tiles(*plan_args, small_tile_list, num_small_tiles)
        run_tiles(tiles, num_tiles, counter_done, fine)
        run_tiles(
            small_tile_list,
            num_small_tiles,
            counter_done[1 + max_tiles :],
            _SMALL_TILES_FINE,
        )
    else:
        module.gather_plan(*plan_args, 0, num_tokens, True)
        run_tiles(tiles, num_tiles, counter_done, fine)
    return y, route_rows
