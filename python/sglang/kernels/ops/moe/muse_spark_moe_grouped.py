# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vjeux. Licensed under the Apache License, Version 2.0.
# Derived from vjeux/okc-2026 commit f35a41ee1c13, muse_prefill_layer.py. Changed for SGLang (2026): the launch wrapper
# over muse_spark/moe_grouped.cuh.
"""Grouped NVFP4 experts for Muse Spark prefill on SM90, reading the decode kernel's resident bank in place."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
MIN_TILE_ROWS = 32
MOE_TILE_SLACK = 64  # up to two remainder tiles per local expert
MAX_PADDED_ROWS_PER_EXPERT = 256


@cache_once
def moe_grouped_module(
    smem: int, scale_bits: int = 8, lanes: int = LOCAL_EXPERTS, *tune: str
) -> Module:
    """``scale_bits``: 8 or 6; ``smem``: fused kernel dynamic smem bytes; ``lanes``: local experts + replica slots;
    ``tune``: MSP_* tuning defines of moe_grouped.cuh ("L2PF=3"), same output bits."""
    names = ("init", "assign_routes", "gather_plan", "fused", "combine")
    wide = lanes != LOCAL_EXPERTS
    module = load_jit(
        "muse_spark_moe_grouped",
        scale_bits,
        *((lanes,) if wide else ()),
        *(t.replace("=", "") for t in tune),
        cuda_files=["muse_spark/moe_grouped.cuh"],
        cuda_wrappers=[(name, f"msp_moe::{name}") for name in names],
        extra_cuda_cflags=[f"-DMSP_SCALE_BITS={scale_bits}"]
        + ([f"-DMSP_NL={lanes}"] if wide else [])
        + [f"-DMSP_{t}" for t in tune],
    )
    module.init(smem)
    return module


def moe_grouped(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    pre_delta: torch.Tensor,
    post_delta: torch.Tensor,
    *,
    bank: tuple[torch.Tensor, torch.Tensor],
    global_scales: tuple[torch.Tensor, torch.Tensor],
    local_start: int,
    smem: int,
    scale_bits: int = 8,
    out: Optional[torch.Tensor] = None,
    lanes: int = LOCAL_EXPERTS,
    table: Optional[torch.Tensor] = None,
    tune: tuple = (),
) -> torch.Tensor:
    """This rank's routed experts on ``x``, with the pre-expert and per-route RMSNorms (gain 1 + delta) fused.

    In-chunk balancing passes ``lanes`` > 32 and ``table`` (routes this rank runs per expert) for ``local_start``."""
    T = x.shape[0]
    if T == 0:
        return x.new_zeros((0, HIDDEN)) if out is None else out
    # (the stock call keeps its cache key)
    extra = () if lanes == LOCAL_EXPERTS and not tune else (lanes,)
    mod = moe_grouped_module(smem, scale_bits, *extra, *tune)
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    dev = x.device
    i32 = dict(dtype=torch.int32, device=dev)
    cnt = torch.zeros((lanes,), **i32)
    lid = torch.empty((T, TOP_K), **i32)
    pos = torch.empty((T, TOP_K), **i32)
    mod.assign_routes(ids, lid, pos, cnt, local_start if table is None else table)
    maxrows = T * TOP_K + lanes * MAX_PADDED_ROWS_PER_EXPERT
    maxtiles = T * TOP_K // MIN_TILE_ROWS + MOE_TILE_SLACK * lanes // LOCAL_EXPERTS
    offsets = torch.empty((lanes,), **i32)
    rows = torch.empty((lanes,), **i32)
    tiles = torch.empty((maxtiles, 4), **i32)
    ntiles = torch.empty((1,), **i32)
    xt = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((T, TOP_K), **i32)
    mod.gather_plan(x, pre_delta, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows)
    inter = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
    y = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
    zb = torch.zeros((1 + maxtiles,), **i32)  # work counter + per-tile GEMM1 completion
    mod.fused(*bank, xt, inter, y, tiles, ntiles, *global_scales, zb[0:1], zb[1:], smem)
    if out is None:
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    mod.combine(y, rrow, lid, weights, post_delta, out)
    return out
