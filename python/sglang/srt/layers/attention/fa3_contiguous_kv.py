"""FA3 extends on K / V gathered from a page-size-1 cache into contiguous buffers.

On SM90, FA3 cannot use TMA for K / V in a page-size-1 cache; its varlen kernel can on
contiguous K / V. For FP8 E4M3 with head_dim 64 and grouped-query heads both calls use
the same key tile, and with num_splits 0 and max_seqlen_k equal to the page-table width
FA3 schedules them alike, so the outputs are the same bits.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from sglang.kernels.ops.kvcache.paged_kv_gather import gather_paged_kv
from sglang.srt.utils.common import get_device_capability

# Measured on H200: extends shorter than this gain less than the gather costs.
MIN_EXTEND = 2048
# Bound on one layer's gathered K + V, which the caching allocator keeps for reuse.
_MAX_BYTES = 64 << 20
# FA3 SM90's key tile for FP8 head_dim 64. Window gathers start at a multiple of it, so
# the tiles cover the keys the paged call's tiles cover; each request's rows are padded
# to a multiple of it with zeros, so its last tile never reads a neighbour's keys.
_BLOCK_N = 160


class ContiguousKVPlan(NamedTuple):
    starts: torch.Tensor  # [requests] first gathered key position
    cu_rows: torch.Tensor  # [requests + 1] request offsets in the gather buffer
    lens: torch.Tensor  # [requests] gathered keys per request
    rows: int
    max_rows: int
    num_tokens: int  # query rows of the batch, without graph padding


def supported(kv_cache_dtype, head_dim, num_q_heads, num_kv_heads) -> bool:
    return (
        kv_cache_dtype == torch.float8_e4m3fn
        and head_dim == 64
        and num_q_heads > num_kv_heads
        and get_device_capability()[0] == 9
    )


def build_plan(
    extend_lens, prefix_lens, k_cache, v_cache, window_left
) -> Optional[ContiguousKVPlan]:
    """The gather for one forward and window size, or None to keep the paged call: an
    extend under MIN_EXTEND, another cache layout or too many keys."""
    if not extend_lens or not prefix_lens or min(extend_lens) < MIN_EXTEND:
        return None
    for c in (k_cache, v_cache):
        if c.dtype != torch.float8_e4m3fn or c.shape[-2:] != k_cache.shape[-2:]:
            return None
        if c.shape[-1] != 64 or c.stride()[-2:] != (64, 1) or c.stride(0) % 8:
            return None
    starts = [
        max(0, p - window_left) // _BLOCK_N * _BLOCK_N if window_left >= 0 else 0
        for p in prefix_lens
    ]
    lens = [p + e - s for p, e, s in zip(prefix_lens, extend_lens, starts)]
    cu_rows = [0]
    for n in lens:
        cu_rows.append(cu_rows[-1] + -(-n // _BLOCK_N) * _BLOCK_N)
    if 2 * cu_rows[-1] * k_cache[0].numel() > _MAX_BYTES:
        return None
    host = torch.tensor(starts + cu_rows + lens, dtype=torch.int32, pin_memory=True)
    dev = host.to(k_cache.device, non_blocking=True)
    b = len(starts)
    return ContiguousKVPlan(
        starts=dev[:b],
        cu_rows=dev[b : 2 * b + 1],
        lens=dev[2 * b + 1 :],
        rows=cu_rows[-1],
        max_rows=max(b - a for a, b in zip(cu_rows, cu_rows[1:])),
        num_tokens=sum(extend_lens),
    )


def contiguous_kv_attention(
    flash_attn_varlen_func,
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    plan: ContiguousKVPlan,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window_size: tuple,
    softcap: float,
    num_splits: int,
    out: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """The paged page-1 FA3 call's result; q rows past plan.num_tokens (graph padding)
    are left unset, as the paged call leaves them."""
    k_rows, v_rows = gather_paged_kv(
        k_cache,
        v_cache,
        page_table,
        plan.starts,
        plan.cu_rows,
        plan.lens,
        plan.rows,
        plan.max_rows,
    )
    flash_attn_varlen_func(
        q=q[: plan.num_tokens],
        k=k_rows,
        v=v_rows,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=plan.cu_rows,
        max_seqlen_q=max_seqlen_q,
        # The page-table width, as the paged call passes, so FA3 schedules alike.
        max_seqlen_k=page_table.shape[1],
        seqused_k=plan.lens,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=window_size,
        softcap=softcap,
        num_splits=num_splits,
        out=out[: plan.num_tokens],
        **kwargs,
    )
    return out
