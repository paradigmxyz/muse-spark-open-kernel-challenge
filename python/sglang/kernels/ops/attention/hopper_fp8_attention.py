"""FP8 attention over a page-size-1 KV cache on Hopper (8 query heads of dim 64 per KV head): drop-ins for FA3's
``flash_attn_with_kvcache`` on 8-token verify steps and causal extend batches; designs in the matching .cuh files.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# kGroup and kHeadDim in both kernels.
GROUP = 8
HEAD_DIM = 64


@cache_once
def _num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


# ===== Verify =====
# kQueryLen, kTileTokens and kSmemBytes (two CTAs an SM) in attention/hopper_fp8_verify_attention.cuh.
QUERY_LEN = 8
_TILE_TOKENS = 64
_CTAS_PER_SM = 2


@cache_once
def _jit_fp8_verify_attention_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("hopper_fp8_verify_attention requires an SM90 device")
    return load_jit(
        "hopper_fp8_verify_attention",
        cuda_files=["attention/hopper_fp8_verify_attention.cuh"],
        cuda_wrappers=[("run", "HopperFp8VerifyAttention::run")],
    )


def hopper_fp8_verify_attention_supports(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    query_len: int,
    page_size: int,
) -> bool:
    """Whether the kernel takes this layer and step (on an SM90 device with an FP8 E4M3 cache)."""
    return (
        head_dim == HEAD_DIM
        and v_head_dim == HEAD_DIM
        and query_len == QUERY_LEN
        and page_size == 1
        and num_kv_heads % 2 == 0
        and num_q_heads == GROUP * num_kv_heads
    )


def _verify_num_splits(num_requests: int, num_kv_pairs: int, window_left: int) -> int:
    # Measured on H200 at 16 query / 2 KV heads: a lone pair wants one CTA an SM (full) or one tile a split
    # (window); from 16 pairs, two waves even out unequal lengths (full), windows want one CTA an SM.
    units = num_requests * num_kv_pairs
    sms = _num_sms()
    if window_left >= 0:
        window_tiles = (window_left + QUERY_LEN + 2 * _TILE_TOKENS - 2) // _TILE_TOKENS
        if units == 1:
            return window_tiles
        if units < 16:
            return max(1, min(_CTAS_PER_SM * sms // units, window_tiles // 2))
        return max(1, sms // units)
    if units == 1:
        return sms
    waves = 1 if units < 16 else 2
    return max(1, waves * _CTAS_PER_SM * sms // units)


@debug_kernel_api
def hopper_fp8_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float,
    window_left: int = -1,
    out: torch.Tensor | None = None,
    early_gather: bool = False,
) -> torch.Tensor:
    """Causal attention of each request's 8 draft tokens over its cached keys.

    q: [num_requests * 8, num_q_heads, 64] BF16, rounded to E4M3 inside. k_cache, v_cache: [slots, num_kv_heads, 64]
    float8_e4m3fn, one slot stride. page_table: [num_requests, max_len] int32 slots. cache_seqlens: [num_requests]
    int32 keys, draft tokens included. window_left: FA3's ``window_size[0]``, -1 for all. early_gather: page_table
    and cache_seqlens predate the previous kernel, which writes no cache row older than the draft block, so older
    keys are read before the PDL wait. Returns [num_requests * 8, num_q_heads, 64] BF16 (``out`` when given).
    """
    num_requests = cache_seqlens.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k_cache.shape[1]
    splits = _verify_num_splits(num_requests, num_kv_heads // 2, window_left)
    # Lane groups per output row in the combine: about four partials a group.
    groups = 1
    while groups < 16 and groups * 4 < splits:
        groups *= 2
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    part_shape = (num_requests, splits, QUERY_LEN, num_q_heads)
    part_o = torch.empty(part_shape + (HEAD_DIM,), dtype=torch.float32, device=q.device)
    part_ml = torch.empty(part_shape + (2,), dtype=torch.float32, device=q.device)
    _jit_fp8_verify_attention_module().run(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        out,
        part_o,
        part_ml,
        window_left,
        softmax_scale,
        groups,
        early_gather,
    )
    return out


# ===== Prefill =====
# kTileKeys, kTileBytes and MainShape<3>::kBlockTokens in attention/hopper_fp8_prefill_attention.cuh.
_TILE_KEYS = 128
_TILE_BYTES = 16384
_BLOCK_TOKENS = 24
_MAX_SPLITS = 16


@cache_once
def _jit_fp8_prefill_attention_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("hopper_fp8_prefill_attention requires an SM90 device")
    return load_jit(
        "hopper_fp8_prefill_attention",
        cuda_files=["attention/hopper_fp8_prefill_attention.cuh"],
        cuda_wrappers=[("run", "HopperFp8PrefillAttention::run")],
    )


def hopper_fp8_prefill_attention_supports(
    *, num_q_heads: int, num_kv_heads: int, head_dim: int, v_head_dim: int, page_size: int
) -> bool:
    """Whether the kernel takes this layer (on an SM90 device with an FP8 E4M3 cache)."""
    return (
        head_dim == HEAD_DIM
        and v_head_dim == HEAD_DIM
        and page_size == 1
        and num_kv_heads >= 1
        and num_q_heads == GROUP * num_kv_heads
    )


def tile_capacity(max_seqlen_q: int, max_seqlen_k: int, window_left: int) -> int:
    """Tiles per (request, KV head): the longest request's visible keys."""
    keys = max_seqlen_k
    if window_left >= 0:
        keys = min(keys, max_seqlen_q + window_left)
    return max(1, -(-keys // _TILE_KEYS))


def _prefill_num_splits(
    num_requests: int, num_kv_heads: int, max_seqlen_q: int, cap: int, window_left: int
) -> int:
    # A CTA costs its tiles plus a fixed start (about 20 tiles' time, measured on H200); a split adds
    # a combine pass over its FP32 partials. Waves are counted at one CTA an SM.
    units = -(-max_seqlen_q // _BLOCK_TOKENS) * num_requests * num_kv_heads
    tiles = cap
    if window_left >= 0:
        tiles = min(cap, (window_left + _BLOCK_TOKENS - 1) // _TILE_KEYS + 2)
    rows = num_requests * max_seqlen_q * num_kv_heads * GROUP
    sms = _num_sms()
    best, best_cost = 1, float("inf")
    for s in range(1, _MAX_SPLITS + 1):
        cost = -(-units * s // sms) * (tiles / s + 20.0)
        if s > 1:
            cost += s * rows * 264 * 2 / 3e12 * 1e6 + 3.0
        if cost < best_cost - 1e-9:
            best, best_cost = s, cost
    return best


@debug_kernel_api
def hopper_fp8_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    window_left: int = -1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal attention of each request's new tokens over its cached keys.

    q: [num_tokens, num_q_heads, 64] float8_e4m3fn. k_cache, v_cache: [slots, num_kv_heads, 64] float8_e4m3fn, one
    slot stride. page_table: [num_requests, width] int32 slots. cache_seqlens: [num_requests] int32 keys, new tokens
    included. cu_seqlens_q: [num_requests + 1] int32. max_seqlen_q / max_seqlen_k: upper bounds. window_left: FA3's
    ``window_size[0]``, -1 for all. Returns [num_tokens, num_q_heads, 64] BF16 (``out`` when given).
    """
    num_tokens, num_q_heads = q.shape[0], q.shape[1]
    num_requests = cache_seqlens.shape[0]
    num_kv_heads = k_cache.shape[1]
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if num_tokens == 0 or num_requests == 0:
        return out
    cap = tile_capacity(max_seqlen_q, max_seqlen_k, window_left)
    splits = _prefill_num_splits(num_requests, num_kv_heads, max_seqlen_q, cap, window_left)
    tiles = torch.empty(
        (num_requests * num_kv_heads * cap, _TILE_BYTES), dtype=torch.uint8, device=q.device
    )
    part_rows = num_tokens * num_q_heads if splits > 1 else 1
    part_o = torch.empty((splits, part_rows, HEAD_DIM), dtype=torch.float32, device=q.device)
    part_ml = torch.empty((splits, part_rows, 2), dtype=torch.float32, device=q.device)
    _jit_fp8_prefill_attention_module().run(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        tiles,
        out,
        part_o,
        part_ml,
        max_seqlen_q,
        window_left,
        softmax_scale,
    )
    return out
