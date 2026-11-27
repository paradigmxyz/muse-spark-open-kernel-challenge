"""Muse FP8 prefill attention kernel in place of FA3's paged varlen call at extend (numerics:
kernels/jit/csrc/muse_spark/prefill_attention.cuh); ``None`` keeps the FA3 call."""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

logger = logging.getLogger(__name__)

# Below 1024 query rows the kernel leaves most SMs idle (one CTA per 24 tokens and kv head); FA3 runs.
_MIN_QUERY_TOKENS = 1024
# Same for a mixed batch's prefill rows when decode rows run apart: <= 33 blocks of 24 rows run FA3.
_MIN_HEAD_TOKENS = 33 * 24 + 1
_MIN_SPLIT_TOKENS = 256
_MAX_STAGING_BYTES = 512 << 20
_STAGING_BYTES_PER_SLOT = 8192 + 8192
_KERNEL_CONFIG = dict(hand=8)
_kernel_built = False


@functools.cache
def _supported_device(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 9


@functools.cache
def _log_first_use() -> None:
    logger.info("Muse FP8 prefill attention kernel on")


def prepare_muse_prefill_attention() -> None:
    """Build the kernel at model load; a failed build leaves FA3 in place."""
    global _kernel_built
    if not torch.cuda.is_available():
        return
    if not _supported_device(torch.device("cuda", torch.cuda.current_device())):
        return
    from sglang.kernels.ops.attention.muse_spark_prefill_attention import _module

    try:
        _module(**_KERNEL_CONFIG)
    except Exception as err:
        logger.warning("Muse FP8 prefill attention kernel unavailable, FA3 kept: %s", err)
        return
    _kernel_built = True


def _layout_ok(layer, q: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor) -> bool:
    return (
        layer.tp_q_head_num == 16
        and layer.tp_k_head_num == 2
        and layer.tp_v_head_num == 2
        and layer.head_dim == 64
        and layer.v_head_dim == 64
        and q.dtype == torch.float8_e4m3fn
        and key_cache.dtype == torch.float8_e4m3fn
        and value_cache.dtype == torch.float8_e4m3fn
        and key_cache.dim() == 4
        and key_cache.stride()[2:] == (64, 1)
        and key_cache.stride(0) == key_cache.shape[1] * key_cache.stride(1)
        and value_cache.stride() == key_cache.stride()
        and _supported_device(q.device)
    )


def maybe_muse_prefill_attention(
    *,
    layer,
    forward_batch: ForwardBatch,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    window_size,
    causal: bool,
    softcap: float,
    plain_call: bool,
    out: Optional[torch.Tensor],
    num_reqs: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """bf16 [T, 16, 64] output when the kernel covers this call, else None. ``plain_call``: no
    local / cascade attention, LSE, descales, sinks, masks or other FA3 extras."""
    if not _kernel_built:
        return None
    mode = forward_batch.forward_mode
    if not (plain_call and causal and not softcap and (mode == ForwardMode.EXTEND or mode.is_mixed())):
        return None
    if tuple(window_size) != (-1, -1) and (window_size[0] < 0 or window_size[1] != 0):
        return None
    if not _layout_ok(layer, q, key_cache, value_cache):
        return None
    lens, seq_lens_sum = forward_batch.extend_seq_lens_cpu, forward_batch.seq_lens_sum
    lens = lens[:num_reqs] if num_reqs else lens
    if lens is None or seq_lens_sum is None or len(lens) != cache_seqlens.shape[0]:
        return None
    splits = 1 if window_size[0] >= 0 else _key_splits(lens, min(max_seqlen_k, seq_lens_sum), q.device)
    if q.shape[0] < (_MIN_SPLIT_TOKENS if splits > 1 else _MIN_HEAD_TOKENS if num_reqs else _MIN_QUERY_TOKENS):
        return None
    from sglang.kernels.ops.attention.muse_spark_prefill_attention import (
        muse_spark_prefill_attention,
        staging_slots,
    )

    window = window_size[0] + 1 if window_size[0] >= 0 else 0
    slots = staging_slots(
        num_reqs=len(lens), total_q=q.shape[0], seq_lens_sum=seq_lens_sum, window=window
    )
    if slots * _STAGING_BYTES_PER_SLOT > _MAX_STAGING_BYTES:
        return None
    if out is None:
        out = q.new_empty(q.shape, dtype=torch.bfloat16)
    _log_first_use()
    return muse_spark_prefill_attention(
        q,
        key_cache,
        value_cache,
        page_table,
        cu_seqlens_q,
        cache_seqlens,
        softmax_scale=layer.scaling,
        window=window,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=min(max_seqlen_k, seq_lens_sum),
        seq_lens_sum=seq_lens_sum,
        out=out,
        splits=splits,
        **_KERNEL_CONFIG,
    )


def split_decode_rows(*, layer, forward_batch: ForwardBatch, q, key_cache, value_cache, num_reqs: int, max_keys: int):
    """(prefill requests, their rows) of a mixed batch whose trailing one-token rows can run decode-shaped, else None."""
    lens = forward_batch.extend_seq_lens_cpu
    if not _kernel_built or not forward_batch.forward_mode.is_mixed() or lens is None:
        return None
    if len(lens) != num_reqs or torch.cuda.is_current_stream_capturing() or not _layout_ok(layer, q, key_cache, value_cache):
        return None
    head = num_reqs
    while head and lens[head - 1] == 1:
        head -= 1
    rows = sum(lens[:head])
    if not 0 < head < num_reqs or rows >= _MIN_HEAD_TOKENS and _key_splits(lens[:head], max_keys, q.device) == 1 and (sum(lens) < _MIN_QUERY_TOKENS or _waves(lens[:head], q.device) == _waves(lens, q.device)):
        return None  # the joint call costs no more (FA3 below 1024 rows, or the kernel in as many waves)
    return head, rows


def _waves(lens, device) -> int:
    ctas = 2 * sum(-(-n // 24) for n in lens)  # attn_kernel: one CTA per 24 tokens and kv head
    return -(-ctas // torch.cuda.get_device_properties(device).multi_processor_count)


def _key_splits(lens, max_keys: int, device) -> int:
    """Key splits per query block minimizing waves x (128-key tiles per split + 8); partials stay under 64 MB."""
    tiles = -(-max_keys // 128)
    if tiles < 64:
        return 1
    cost = [_waves(lens * s, device) * (tiles / s + 8) for s in range(1, min(8, 16384 // sum(lens)) + 1)]
    return 1 + cost.index(min(cost)) if cost and min(cost) < 0.9 * cost[0] else 1
