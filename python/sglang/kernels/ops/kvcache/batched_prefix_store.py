# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Native prefix scatter across layers (principle: upstream SGLang #50084).

This v0.5.23 variant preserves the ordinary prefix writer's slot-zero behavior,
uses uint16 transport for BF16/FP16 bytes, and never changes norm/RoPE arithmetic.
"""
from typing import Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _batched_prefix_store_kernel(
    K, V, K_POOLS, V_POOLS, LOC, COMMIT,
    K_LAYER_STRIDE: tl.constexpr, K_ROW_STRIDE: tl.constexpr,
    V_LAYER_STRIDE: tl.constexpr, V_ROW_STRIDE: tl.constexpr,
    K_POOL_STRIDES: tl.constexpr, V_POOL_STRIDES: tl.constexpr,
    LOC_STRIDE: tl.constexpr, WIDTH: tl.constexpr,
    ROW_DIM: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1).to(tl.int64)
    layer = tl.program_id(2) // TILES
    tile = tl.program_id(2) % TILES
    length = tl.load(COMMIT + request)
    if column >= length:
        return
    # The caller supplies valid physical slots, exactly as the stock writer.
    # Uncommitted columns may contain invalid locations; never read them.
    slot = tl.load(LOC + request * LOC_STRIDE + column).to(tl.int64)
    row = request * WIDTH + column
    offsets = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < ROW_DIM
    for i in tl.static_range(len(K_POOLS)):
        if layer == i:
            k = tl.load(K.to(tl.pointer_type(tl.uint16)) + i * K_LAYER_STRIDE + row * K_ROW_STRIDE + offsets, mask, 0)
            v = tl.load(V.to(tl.pointer_type(tl.uint16)) + i * V_LAYER_STRIDE + row * V_ROW_STRIDE + offsets, mask, 0)
            tl.store(K_POOLS[i].to(tl.pointer_type(tl.uint16)) + slot * K_POOL_STRIDES[i] + offsets, k, mask)
            tl.store(V_POOLS[i].to(tl.pointer_type(tl.uint16)) + slot * V_POOL_STRIDES[i] + offsets, v, mask)


def batched_prefix_store(
    k: torch.Tensor, v: torch.Tensor,
    k_pools: Sequence[torch.Tensor], v_pools: Sequence[torch.Tensor],
    loc: torch.Tensor, commit: torch.Tensor,
) -> None:
    """Write stacked native [L,T,H,D] outputs to disjoint cache layers.

    Active physical locations must be valid and unique per layer. Slot 0 is
    written when active, as in set_kv_buffer_prefix_valid_tiled. No conversion,
    clipping, allocation, host readback or new stream is performed here.
    """
    assert k.ndim == 4 and v.shape == k.shape
    layers, rows, heads, dim = k.shape
    assert len(k_pools) == len(v_pools) == layers
    assert k.dtype in (torch.bfloat16, torch.float16) and v.dtype == k.dtype
    assert k.device == v.device
    assert k.stride(3) == v.stride(3) == 1
    assert k.stride(2) == v.stride(2) == dim
    assert k.stride(1) >= heads * dim and v.stride(1) >= heads * dim
    assert loc.ndim == 2 and loc.numel() == rows and loc.stride(1) == 1
    assert loc.dtype in (torch.int32, torch.int64) and loc.device == k.device
    assert commit.ndim == 1 and commit.numel() == loc.shape[0]
    assert commit.is_contiguous() and commit.device == k.device
    assert commit.dtype in (torch.int32, torch.int64)
    for kp, vp in zip(k_pools, v_pools):
        assert kp.shape == vp.shape and kp.shape[1:] == (heads, dim)
        assert kp.dtype == vp.dtype == k.dtype and kp.device == vp.device == k.device
        assert kp.stride(2) == vp.stride(2) == 1
        assert kp.stride(1) == vp.stride(1) == dim
        assert kp.stride(0) >= heads * dim and vp.stride(0) >= heads * dim
    if rows == 0 or layers == 0:
        return
    block = 256
    tiles = triton.cdiv(heads * dim, block)
    _batched_prefix_store_kernel[(loc.shape[0], loc.shape[1], layers * tiles)](
        k, v, tuple(k_pools), tuple(v_pools), loc, commit,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        tuple(p.stride(0) for p in k_pools), tuple(p.stride(0) for p in v_pools),
        loc.stride(0), loc.shape[1], heads * dim, tiles, block, num_warps=4,
    )
