"""Copy the K and V rows a page table names out of a paged cache (one row per page) into
contiguous tensors, so that an attention kernel can read them as plain tiles. A copy of whole
rows: the attention over it sees the same values as over the pages."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_rows_kernel(
    cache,
    out,
    pages,
    num_words,
    ROW_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_words
    page = tl.load(pages + offsets // ROW_WORDS, mask=mask, other=0).to(tl.int64)
    words = tl.load(cache + page * ROW_WORDS + offsets % ROW_WORDS, mask=mask)
    tl.store(out + offsets, words, mask=mask)


_BLOCK = 512


def _words(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1).view(torch.int64)


def can_gather_kv_rows(k_cache: torch.Tensor, v_cache: torch.Tensor) -> bool:
    """Caches of one row per page whose rows are whole 8-byte words."""
    return all(
        t.dim() == 4
        and t.shape[1] == 1
        and t.is_contiguous()
        and t.shape[2] * t.shape[3] * t.element_size() % 8 == 0
        and t.storage_offset() * t.element_size() % 8 == 0
        for t in (k_cache, v_cache)
    )


def gather_kv_rows(
    k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``k_cache`` / ``v_cache`` ``[pages, 1, heads, dim]`` and ``page_table``
    ``[batch, length]`` -> K and V as ``[batch, length, heads, dim]``: row ``(b, j)``
    is page ``page_table[b, j]``."""
    page_table = page_table.contiguous()
    outs = []
    for cache in (k_cache, v_cache):
        out = cache.new_empty((*page_table.shape, *cache.shape[2:]))
        row_words = cache.shape[2] * cache.shape[3] * cache.element_size() // 8
        num_words = page_table.numel() * row_words
        if num_words > 0:
            _gather_rows_kernel[(triton.cdiv(num_words, _BLOCK),)](
                _words(cache),
                _words(out),
                page_table,
                num_words,
                ROW_WORDS=row_words,
                BLOCK=_BLOCK,
            )
        outs.append(out)
    return outs[0], outs[1]
