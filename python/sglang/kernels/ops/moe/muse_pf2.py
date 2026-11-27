# SPDX-License-Identifier: Apache-2.0
"""Muse Spark NVFP4 routed experts on the pf2 fused expert kernel (sm_90a, one EP
rank's 32 local experts).

Derived from the Muse Spark kernel-challenge prefill layer (upstream notices in the
header of kernels/jit/csrc/muse_pf2/moe_pf2.cuh); pf2 MoE kernel by Juho Marttila.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TOP_K = 8
LOCAL_EXPERTS = 32
HIDDEN = 4096
# Plan switches by token count, measured on H200 on Muse Spark prefill chunks:
# remainder tiles rounded to 32 rows from 512 tokens, biggest-tiles-first item order
# from 8192.
_FINE_TILES_MIN_TOKENS = 512
_BIG_FIRST_MIN_TOKENS = 8192
# route_map's routes per block when it runs on several blocks (kRouteMapChunk in
# moe_pf2_glue.cuh).
_ROUTE_MAP_CHUNK = 4096


@cache_once
def _experts_module() -> Module:
    # The GEMM1 epilogue reproduces stock silu_and_mul, so it is built with the same
    # fast-math flags.
    return load_jit(
        "muse_pf2_moe_experts",
        cuda_files=["muse_pf2/moe_pf2.cuh"],
        cuda_wrappers=[("experts", "MusePf2Experts::experts")],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


@cache_once
def _glue_module() -> Module:
    # The norms, routing bookkeeping and repack keep IEEE fp32 (no flush to zero), as
    # stock's do.
    return load_jit(
        "muse_pf2_moe_glue",
        cuda_files=["muse_pf2/moe_pf2_glue.cuh"],
        cuda_wrappers=[
            (name, f"MusePf2Glue::{name}")
            for name in ("route_map", "gather", "combine", "repack")
        ],
    )


def load_muse_pf2_modules() -> None:
    """Build (or load from the JIT cache) both kernel modules; raises on failure."""
    _experts_module()
    _glue_module()


@cache_once
def probe_muse_pf2_experts(device: torch.device, num_ctas: int) -> None:
    """Launch both builds of the expert kernel once on an empty plan; raises on failure.

    The first launch of each build sets its 227 KB dynamic shared-memory opt-in, so a
    GPU that cannot run the kernel fails here, at load, instead of at the first
    forward. An empty plan reads no weights and rows, so every tensor but the tile
    count and the work counter can be empty.
    """
    experts = _experts_module().experts

    def empty(*shape: int, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=device)

    no_rows = empty(0, HIDDEN, dtype=torch.bfloat16)
    num_tiles = torch.zeros(1, dtype=torch.int32, device=device)
    counters = torch.zeros(1, dtype=torch.int32, device=device)
    try:
        for fine in (False, True):
            experts(
                empty(0, 2 * HIDDEN, HIDDEN // 2),
                empty(0, 2 * HIDDEN, HIDDEN // 16),
                empty(0, HIDDEN, HIDDEN // 2),
                empty(0, HIDDEN, HIDDEN // 16),
                empty(0, dtype=torch.float32),
                empty(0, dtype=torch.float32),
                no_rows,
                no_rows,
                no_rows,
                empty(0, 4, dtype=torch.int32),
                num_tiles,
                counters,
                num_ctas,
                fine,
            )
    except Exception:
        # A failed CUDA call stays the thread's last CUDA error until it is read, and
        # the next kernel launch check (torch's too) would report it. One launch
        # reads and clears it, so that the caller can fall back to another path.
        try:
            torch.zeros(1, device=device)
        except Exception:
            pass
        raise


def max_tiles(num_tokens: int) -> int:
    # Token tiles hold at least 32 rows; the slack covers each expert's remainder tiles.
    return num_tokens * TOP_K // 32 + 64


def max_rows(num_tokens: int) -> int:
    # Each local expert with routes pads them by at most 63 rows (remainder tiles of 32
    # to 256 rows).
    routes = num_tokens * TOP_K
    return routes + 63 * min(LOCAL_EXPERTS, routes)


def repack_expert_(
    codes: torch.Tensor, scales: torch.Tensor, *, gated: bool, scratch: torch.Tensor
) -> None:
    """Rewrite one expert's [N, 2048] codes and [N, 256] e4m3 scales in place as the
    kernel's weight blocks.

    The [N, 2304] uint8 ``scratch`` receives the blocks; their first N * 2048 bytes go
    back into ``codes`` and the rest into ``scales``. The scales must hold no e4m3 NaN
    byte.
    """
    scales = scales.view(torch.uint8)
    _glue_module().repack(codes, scales, scratch, gated)
    blocks = scratch.view(-1)
    codes.view(-1).copy_(blocks[: codes.numel()])
    scales.view(-1).copy_(blocks[codes.numel() :])


def muse_pf2_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    w2: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    pre_norm: tuple[torch.Tensor, float],
    post_norm: tuple[torch.Tensor, float],
    expert_offset: int,
    num_ctas: int,
) -> torch.Tensor:
    """Pre-expert norm, both expert GEMMs and the post-expert-norm weighted sum of one
    rank's local experts.

    ``hidden_states`` [T, 4096] bf16, ``topk_ids`` [T, 8] int32 global ids,
    ``topk_weights`` [T, 8] fp32. ``w13`` / ``w2``: (repacked codes tensor, repacked
    scales tensor as uint8, fp32 Marlin global scale per expert). ``pre_norm`` /
    ``post_norm``: (bf16 [4096] effective weight, eps). Returns [T, 4096] bf16.
    Every buffer is a fresh allocation (graph-pool safe); counters are zeroed
    in-stream by ``route_map``.
    """
    num_tokens = hidden_states.shape[0]
    device = hidden_states.device
    glue = _glue_module()
    tiles_cap = max_tiles(num_tokens)
    routes = num_tokens * TOP_K
    route_map_blocks = max(1, -(-routes // _ROUTE_MAP_CHUNK))
    # int4 tiles first (16-byte aligned), then counters [work, done per tile], tile
    # count, expert counts, route_map's per-block counts, routes.
    ints = torch.empty(
        4 * tiles_cap
        + (1 + tiles_cap)
        + 1
        + LOCAL_EXPERTS * (1 + route_map_blocks)
        + 3 * routes,
        dtype=torch.int32,
        device=device,
    )
    tiles, counters, num_tiles, counts, block_counts, local_ids, positions, rrow = (
        ints.split(
            [
                4 * tiles_cap,
                1 + tiles_cap,
                1,
                LOCAL_EXPERTS,
                LOCAL_EXPERTS * route_map_blocks,
                routes,
                routes,
                routes,
            ]
        )
    )
    tiles = tiles.view(tiles_cap, 4)
    block_counts = block_counts.view(route_map_blocks, LOCAL_EXPERTS)
    local_ids, positions, rrow = (
        t.view(num_tokens, TOP_K) for t in (local_ids, positions, rrow)
    )
    rows = max_rows(num_tokens)
    work = torch.empty((2 * rows, HIDDEN), dtype=torch.bfloat16, device=device)
    # GEMM2 writes a tile's output rows over its gathered input rows, which its GEMM1
    # has finished reading.
    gathered_then_output, intermediate = work[:rows], work[rows:]
    out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=device)
    # The one flag for both the tile plan (gather) and the expert kernel's build: that
    # build skips 160- and 192-row tiles unless it is the fine one.
    fine = num_tokens >= _FINE_TILES_MIN_TOKENS
    order = 1 if num_tokens >= _BIG_FIRST_MIN_TOKENS else 2

    glue.route_map(
        topk_ids, local_ids, positions, counts, block_counts, counters, expert_offset
    )
    glue.gather(
        hidden_states,
        pre_norm[0],
        local_ids,
        positions,
        counts,
        gathered_then_output,
        rrow,
        tiles,
        num_tiles,
        order,
        fine,
        pre_norm[1],
    )
    _experts_module().experts(
        *w13[:2],
        *w2[:2],
        w13[2],
        w2[2],
        gathered_then_output,
        intermediate,
        gathered_then_output,
        tiles,
        num_tiles,
        counters,
        num_ctas,
        fine,
    )
    glue.combine(
        gathered_then_output, rrow, topk_weights, post_norm[0], out, post_norm[1]
    )
    return out
