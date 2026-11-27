"""Greedy token selection over softcapped logits of a vocab shard."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _softcap_row_argmax_kernel(
    logits_ptr,
    out_ptr,
    row_stride,
    valid_width,
    col_offset,
    softcapping_value,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = 0
    for start in range(0, valid_width, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < valid_width
        x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
        x = tl.where(mask, x, -float("inf"))
        block_val, block_idx = tl.max(
            x, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        take = block_val > best_val
        best_idx = tl.where(take, start + block_idx, best_idx)
        best_val = tl.where(take, block_val, best_val)
    tl.store(out_ptr + row * 2, best_val)
    tl.store(out_ptr + row * 2 + 1, (best_idx + col_offset).to(tl.float32))


@triton.jit
def _softcap_argmax_partials_kernel(
    logits_ptr,
    partials_ptr,
    row_stride,
    valid_width,
    col_offset,
    softcapping_value,
    NUM_TILES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < valid_width
    x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
    x = x / softcapping_value
    x = libdevice.tanh(x)
    x = x * softcapping_value
    x = tl.where(mask, x, -float("inf"))
    value, index = tl.max(
        x, axis=0, return_indices=True, return_indices_tie_break_left=True
    )
    dst = (row * NUM_TILES + tile) * 2
    tl.store(partials_ptr + dst, value)
    tl.store(partials_ptr + dst + 1, (tile * BLOCK_SIZE + index + col_offset).to(tl.float32))


@triton.jit
def _softcap_argmax_finish_kernel(
    partials_ptr,
    out_ptr,
    col_offset,
    NUM_TILES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tiles = tl.arange(0, BLOCK_SIZE)
    values = tl.load(
        partials_ptr + (row * NUM_TILES + tiles) * 2,
        mask=tiles < NUM_TILES,
        other=-float("inf"),
    )
    # Match the sequential consumer: NaN-valued blocks never beat best_val.
    values = tl.where(values > -float("inf"), values, -float("inf"))
    value, tile = tl.max(
        values, axis=0, return_indices=True, return_indices_tie_break_left=True
    )
    index = tl.load(partials_ptr + (row * NUM_TILES + tile) * 2 + 1)
    index = tl.where(value > -float("inf"), index, col_offset)
    tl.store(out_ptr + row * 2, value)
    tl.store(out_ptr + row * 2 + 1, index)


@lru_cache(maxsize=None)
def _device_sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def softcap_row_argmax(logits, final_logit_softcapping, valid_width, col_offset):
    """Per row of a vocab shard: ``(max, first argmax + col_offset)`` of the
    softcapped logits over the first ``valid_width`` columns, as fp32 ``[rows, 2]``."""
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    assert col_offset + logits.shape[1] < 2**24
    out = torch.empty(logits.shape[0], 2, dtype=torch.float32, device=logits.device)
    # A row per CTA underfills the device for small batches with wide shards.
    # Split those rows across vocabulary tiles, preserving the exact softcap
    # and first-index tie breaking; keep the one-launch path for larger batches.
    if valid_width > 4096 and 0 < logits.shape[0] < _device_sm_count(logits.device):
        num_tiles = triton.cdiv(valid_width, 4096)
        partials = torch.empty(
            (logits.shape[0], num_tiles, 2), dtype=torch.float32, device=logits.device
        )
        _softcap_argmax_partials_kernel[(logits.shape[0], num_tiles)](
            logits,
            partials,
            logits.stride(0),
            valid_width,
            col_offset,
            final_logit_softcapping,
            NUM_TILES=num_tiles,
            BLOCK_SIZE=4096,
            num_warps=8,
        )
        _softcap_argmax_finish_kernel[(logits.shape[0],)](
            partials,
            out,
            col_offset,
            NUM_TILES=num_tiles,
            BLOCK_SIZE=triton.next_power_of_2(num_tiles),
            num_warps=4,
        )
        return out
    _softcap_row_argmax_kernel[(logits.shape[0],)](
        logits,
        out,
        logits.stride(0),
        valid_width,
        col_offset,
        final_logit_softcapping,
        BLOCK_SIZE=4096,
        num_warps=8,
    )
    return out
