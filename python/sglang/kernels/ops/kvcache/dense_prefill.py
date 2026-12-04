"""Gather suffixes from a page-one FP8 KV cache into dense varlen storage."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_page_one_fp8_kv(
    key_cache,
    value_cache,
    page_table,
    seq_lens,
    packed_offsets,
    key_out,
    value_out,
    PAGE_BATCH_STRIDE: tl.constexpr,
    KEY_ROW_STRIDE: tl.constexpr,
    VALUE_ROW_STRIDE: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    batch = tl.program_id(1)
    start = tl.load(packed_offsets + batch)
    length = tl.load(packed_offsets + batch + 1) - start
    tile_start = tl.program_id(0) * BLOCK_ROWS
    if tile_start < length:
        suffix_start = tl.load(seq_lens + batch) - length
        rows = tile_start + tl.arange(0, BLOCK_ROWS)
        cols = tl.program_id(2) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        slot = tl.load(
            page_table + batch * PAGE_BATCH_STRIDE + suffix_start + rows,
            rows < length,
            other=0,
        ).to(tl.int64)
        mask = (rows[:, None] < length) & (cols[None, :] < ROW_WIDTH)
        key = tl.load(
            key_cache + slot[:, None] * KEY_ROW_STRIDE + cols[None, :],
            mask,
            other=0,
        )
        value = tl.load(
            value_cache + slot[:, None] * VALUE_ROW_STRIDE + cols[None, :],
            mask,
            other=0,
        )
        dest = (start + rows[:, None]) * ROW_WIDTH + cols[None, :]
        tl.store(key_out + dest, key, mask)
        tl.store(value_out + dest, value, mask)


def gather_page_one_fp8_kv(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    packed_offsets: torch.Tensor,
    total_tokens: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy raw FP8 bytes in request order using cumulative packed K lengths.

    Cache tensors have shape [slots, 1, kv_heads, head_dim] with dense rows.
    A packed length may select a suffix of its corresponding sequence.
    """
    num_heads, head_dim = key_cache.shape[2:]
    key = torch.empty(
        (total_tokens, num_heads, head_dim), device=key_cache.device, dtype=torch.uint8
    )
    value = torch.empty_like(key)
    block_rows = 16
    row_width = num_heads * head_dim
    block_cols = min(128, triton.next_power_of_2(row_width))
    grid = (
        triton.cdiv(max_tokens, block_rows),
        seq_lens.numel(),
        triton.cdiv(row_width, block_cols),
    )
    _gather_page_one_fp8_kv[grid](
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        page_table,
        seq_lens,
        packed_offsets,
        key,
        value,
        PAGE_BATCH_STRIDE=page_table.stride(0),
        KEY_ROW_STRIDE=key_cache.stride(0),
        VALUE_ROW_STRIDE=value_cache.stride(0),
        ROW_WIDTH=row_width,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
        num_warps=4,
    )
    return key.view(key_cache.dtype), value.view(value_cache.dtype)
