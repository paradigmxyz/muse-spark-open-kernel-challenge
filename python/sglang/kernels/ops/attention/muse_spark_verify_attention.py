# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's attention for a speculative verify block on Hopper, as one kernel: the stock's
QK norm with RoPE, E4M3 cache store, FlashAttention-3 and output norm-gate. The mma.sync kernels
round no coarser than the stock (q and P in f16, O in f32 into the norm); full layers of more
than FULL_MMA_REQUESTS requests run FA3's arithmetic on wgmma. The grid is planned from the page
table's width, so a CUDA graph captured at one width serves every length up to it."""

import functools
import logging
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

MAX_REQUESTS = 32
# Full layers: mma.sync up to FULL_MMA_REQUESTS, wgmma from
# SGLANG_MUSE_VERIFY_ATTN_WG_MIN_REQUESTS, FA3 between.
FULL_MMA_REQUESTS = 3
DRAFT_TOKENS = 8
HEAD_DIM = 64
_CUDA_FILE = "muse_spark/verify_attention.cuh"
_TILE = 64
_PART = HEAD_DIM + 4
_MAX_CLUSTER = 16
# Sliding layers: a block token as its own decode step up to _TOKEN_UNITS requests a KV pair.
_TOKEN_UNITS = 4
_GROUP_UNITS = 8
_HALVES = 24
# CTAs an SM the planner aims at: one token's kernel, eight tokens' (two splits each).
_CTAS = {1: 3, 8: 2}
_BIG_CLUSTER = 8
_WG_TILE = 128
# Workspace: max(32, SMs) partials of 128 rows; counters of 32 units x 4 KV pairs x 16 ranks.
_WS_ROWS = 16 * DRAFT_TOKENS * _PART
_COUNTERS = MAX_REQUESTS * DRAFT_TOKENS * 4 * _MAX_CLUSTER


class _Plan(NamedTuple):
    kind: int
    kps: int
    subs: int
    splits: int
    cluster: int


@cache_once
def _jit_module() -> "Module":
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=[_CUDA_FILE],
        cuda_wrappers=[
            ("run", "sglang::muse_verify_attention"),
            ("clusters", "sglang::muse_verify_attention_clusters"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def verify_attention_supported(
    *,
    device: torch.device,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    page_size: int,
) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and head_dim == HEAD_DIM
        and num_kv_heads % 2 == 0
        and num_q_heads == 8 * num_kv_heads
        and kv_dtype == torch.float8_e4m3fn
        and page_size == 1
        and _built(device.index)
    )


def verify_attention_takes(batch: int, window: int) -> bool:
    """Whether a verify block of `batch` requests on a sliding (window > 0) or full layer is
    faster here than on the stock chain."""
    if window or batch <= FULL_MMA_REQUESTS:
        return 1 <= batch <= MAX_REQUESTS
    return envs.SGLANG_MUSE_VERIFY_ATTN_WG_MIN_REQUESTS.get() <= batch <= MAX_REQUESTS


@functools.lru_cache(maxsize=None)
def _active(kind: int, cluster: int, device_index: int) -> int:
    with torch.cuda.device(device_index):
        return int(_jit_module().clusters(kind, cluster))


@functools.lru_cache(maxsize=None)
def _built(device_index: int) -> bool:
    try:
        _active(1, 1, device_index)
    except Exception as e:
        logger.warning("Muse Spark verify attention kernel is unavailable, the stock attention runs: %s", e)
        return False
    return True


@functools.lru_cache(maxsize=None)
def _plan(batch: int, pairs: int, window: int, width: int, device_index: int) -> _Plan:
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    if window and batch * pairs <= _TOKEN_UNITS:
        # Each block token as its own decode step over at most `window` keys.
        units = batch * DRAFT_TOKENS
        kind = 2 if units * pairs <= _GROUP_UNITS else 1
        tiles = -(-min(window, width) // _TILE)
        want = max(1, min(-(-tiles // 2), _CTAS[1] * sms // (units * pairs)))
        per = -(-tiles // want)
        while True:
            splits = -(-tiles // per)
            cluster = 1 << (min(splits, _MAX_CLUSTER) - 1).bit_length()
            splits = -(-splits // cluster) * cluster
            clusters = units * pairs * splits // cluster
            if per >= tiles or clusters <= _active(kind, cluster, device_index):
                return _Plan(kind, per * _TILE, 0, splits, cluster)
            per += 1
    if not window and batch > FULL_MMA_REQUESTS:
        # wgmma: a CTA an SM, a request's keys over its share of them, merged in the workspace.
        tiles = -(-width // _WG_TILE)
        want = max(1, min(tiles, sms // (batch * pairs)))
        splits = -(-tiles // -(-tiles // want))
        return _Plan(5, 0, splits, splits, 1)
    # Eight tokens a CTA, in two halves up to _HALVES (request, KV head pair)s; each request's
    # keys spread over all its splits.
    keys = min(width, window + DRAFT_TOKENS - 1) if window else width
    tiles = -(-keys // _TILE)
    halves = 2 if batch * pairs <= _HALVES else 1
    kind = 3 if halves == 2 else 4
    want = max(1, min(tiles, _CTAS[8] * sms // (batch * pairs)))
    per = -(-tiles // want)
    while True:
        splits = -(-tiles // (per * halves))
        cluster = splits if splits <= _MAX_CLUSTER else _BIG_CLUSTER
        splits = -(-splits // cluster) * cluster
        clusters = batch * pairs * splits // cluster
        if per >= tiles or clusters <= _active(kind, cluster, device_index):
            return _Plan(kind, 0, halves * splits, splits, cluster)
        per += 1


@functools.lru_cache(maxsize=None)
def _workspace(device_index: int) -> tuple:
    device = torch.device("cuda", device_index)
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    return (
        torch.empty(max(32, sms) * _WS_ROWS, dtype=torch.float32, device=device),
        torch.zeros(_COUNTERS, dtype=torch.int32, device=device),
    )


def muse_spark_verify_attention(
    qkv: torch.Tensor,
    *,
    cache_seqlens: torch.Tensor,
    page_table: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    window: int,
    num_q_heads: int,
    num_kv_heads: int,
    softmax_scale: float,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """qkv [B * 8, (2 hq + 2 hkv) * 64] BF16 (q | k | v | gate); cache_seqlens [B] int32,
    keys including the block's (row j of request b sits at position cache_seqlens[b] - 8 +
    j); page_table [B, W] int32 token slots; cache_loc [B * 8] int64, the block's slots;
    k_cache and v_cache [slots, hkv, 64] E4M3, written at cache_loc (slot 0, the padding
    rows', is skipped); window 0 for every key, else a key k is visible from position p iff
    p - window < k <= p. Returns [B * 8, hq * 64] BF16."""
    rows = qkv.shape[0]
    batch = rows // DRAFT_TOKENS
    if rows != batch * DRAFT_TOKENS or not 1 <= batch <= MAX_REQUESTS:
        raise ValueError(f"verify attention takes 8 rows a request, {rows} rows given")
    device_index = qkv.device.index
    pairs = num_kv_heads // 2
    # Planned for the table's width rounded up to a power of two; any length up to it fits.
    width = 1 << max(_TILE - 1, page_table.shape[1] - 1).bit_length()
    plan = _plan(batch, pairs, window, width, device_index)
    ws, counter = _workspace(device_index)
    if out is None:
        out = qkv.new_empty((rows, num_q_heads * HEAD_DIM))
    _jit_module().run(
        qkv,
        cache_seqlens,
        page_table,
        cache_loc,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        cos_sin_cache,
        ws,
        counter,
        out,
        num_q_heads,
        num_kv_heads,
        window,
        softmax_scale,
        eps,
        plan.kind,
        plan.kps,
        plan.subs,
        plan.splits,
        plan.cluster,
        int(is_arch_support_pdl()),
    )
    return out
