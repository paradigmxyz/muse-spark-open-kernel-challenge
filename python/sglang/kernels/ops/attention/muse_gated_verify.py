# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SGLang Team. All Rights Reserved.
# Credits and sources: see the notes in muse_verify/common.cuh.
"""One fused CUDA kernel per layer for Muse Spark's speculative verify attention on Hopper (TP8 layout
only; ``route`` returns None for anything else and the caller stays on FA3)."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, NamedTuple, Optional


import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
BLOCK_LEN = 8
QKV_WIDTH = 2304
WINDOW = 2047
MAX_FULL_BATCH = 32
MAX_SLIDING_BATCH = 33
RMS_EPS = 1e-5
ROPE_PAIRS = HEAD_DIM // 2
LOG2E = math.log2(math.e)
CACHE_LIMIT_BYTES = 1 << 32  # the full kernel's 32-bit cache offsets

SINGLE_REQUEST = 0
# Largest batch the one-request kernel serves (grid (64, batch), 4 clusters per request), set at
_max_single_batch = 1

logger = logging.getLogger(__name__)
_kernels_available = True


_logged_fallbacks: set[str] = set()


def log_fallback(reason: str) -> None:
    """Say once per reason why a verify layer left the fused kernels: it costs speed, not answers."""
    if reason not in _logged_fallbacks:
        _logged_fallbacks.add(reason)
        logger.warning("Muse verify attention staying on FA3: %s", reason)


class VerifyRoute(NamedTuple):
    full: bool
    sliding_cluster: int


def route(
    *,
    batch: int,
    q_len: int,
    head_dim: int,
    q_size: int,
    kv_size: int,
    sliding_window: int,
    rope_theta: float,
    norm_eps: float,
    device_capability: tuple[int, int],
) -> Optional[VerifyRoute]:
    """The kernel for this shape, or None to stay on FA3."""
    if device_capability != (9, 0):  # the kernels use wgmma on sm_90a tiles
        log_fallback("the kernels are Hopper only")
    if not _kernels_available or device_capability != (9, 0):
        return None
    if q_len != BLOCK_LEN or head_dim != HEAD_DIM:
        log_fallback(f"block {q_len} or head dim {head_dim} is not the kernels' shape")
        return None
    if q_size != NUM_Q_HEADS * HEAD_DIM or kv_size != NUM_KV_HEADS * HEAD_DIM:
        log_fallback(f"head counts {q_size} and {kv_size} are not the kernels' shape")
        return None
    if norm_eps != RMS_EPS or batch < 1:
        log_fallback(f"norm eps {norm_eps} or batch {batch} is out of range")
        return None
    if sliding_window < 0:
        if rope_theta > 0 or batch > MAX_FULL_BATCH:
            log_fallback(f"full attention with RoPE or batch above {MAX_FULL_BATCH}")
            return None
        return VerifyRoute(full=True, sliding_cluster=SINGLE_REQUEST)
    if sliding_window != WINDOW or rope_theta <= 0 or batch > MAX_SLIDING_BATCH:
        log_fallback(f"sliding attention needs window {WINDOW}, RoPE, batch to {MAX_SLIDING_BATCH}")
        return None
    if batch <= _max_single_batch:
        return VerifyRoute(full=False, sliding_cluster=SINGLE_REQUEST)
    return VerifyRoute(full=False, sliding_cluster=3 if batch <= 18 else 2)


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_gated_verify",
        cuda_files=["muse_verify/muse_verify.cuh"],
        cuda_wrappers=[
            ("sliding_verify", "muse_verify::sliding_verify"),
            ("full_verify", "muse_verify::full_verify"),
            ("single_max_active_clusters", "muse_verify::single_max_active_clusters"),
        ],
    )


class _FullWorkspace(NamedTuple):
    acc: torch.Tensor
    row_sums: torch.Tensor
    counters: torch.Tensor


@cache_once
def _full_workspace(device: torch.device) -> _FullWorkspace:
    """Sized for the largest batch, once: captured graphs keep these addresses. The kernel leaves"""
    rows = MAX_FULL_BATCH * BLOCK_LEN * NUM_Q_HEADS
    return _FullWorkspace(
        acc=torch.zeros(rows * HEAD_DIM, dtype=torch.float32, device=device),
        row_sums=torch.zeros(rows, dtype=torch.float32, device=device),
        counters=torch.zeros(3, dtype=torch.int32, device=device),
    )


def _all_ranks_agree(ok: bool) -> bool:
    """Whether every TP rank reports ``ok``. A path choice must match across ranks."""
    import torch.distributed as dist

    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size == 1:
        return ok
    flag = torch.tensor([int(ok)], dtype=torch.int32, device=group.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.device_group)
    return bool(flag.item())


def prepare_gated_verify() -> None:
    """Build the kernels at load time. A failed build leaves the layers on FA3."""
    global _kernels_available, _max_single_batch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return
    built = True
    try:
        _jit_module()
    except Exception:
        built = False
        logger.exception("Muse verify kernels failed to build on this rank")
    if not _all_ranks_agree(built):
        _kernels_available = False
        log_fallback("the kernels failed to build on at least one rank")
        return
    _max_single_batch = max(1, min(4, _jit_module().single_max_active_clusters() // 4))
    logger.info("Muse verify: one-request sliding kernel up to batch %d", _max_single_batch)


def gated_verify(
    chosen: VerifyRoute,
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    scaling: float,
    cos_sin_cache: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Output rows [batch * 8, 1024] BF16, with the new K / V in the cache. None if the buffers do not"""
    checks = {
        "qkv_contiguous": qkv.is_contiguous(),
        "qkv_width": qkv.shape[1] == QKV_WIDTH,
        "qkv_dtype": qkv.dtype == torch.bfloat16,
        "page_table_dtype": page_table.dtype == torch.int32,
        "seqlens_dtype": cache_seqlens.dtype == torch.int32,
        "cache_loc_dtype": cache_loc.dtype == torch.int64,
        "page_table_stride": page_table.stride(1) == 1,
        "cache_dtype": k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn,
        "cache_contiguous": k_cache.is_contiguous() and v_cache.is_contiguous(),
        "cache_size": max(k_cache.numel(), v_cache.numel()) < CACHE_LIMIT_BYTES,
        # Sliding layers read stock's FP32 rotary cache rows, as stock's fused qk-norm rope does.
        "rope_cache": chosen.full
        or (
            cos_sin_cache is not None
            and cos_sin_cache.dtype == torch.float32
            and cos_sin_cache.is_contiguous()
            and cos_sin_cache.shape[-1] == HEAD_DIM
            and cos_sin_cache.device == qkv.device
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        log_fallback(f"buffers do not fit the kernels: {failed}")
        return None
    module = _jit_module()
    out = torch.empty(
        (qkv.shape[0], NUM_Q_HEADS * HEAD_DIM),
        dtype=torch.bfloat16,
        device=qkv.device,
    )
    scale_log2 = scaling * LOG2E
    early_trig = 1
    try:
        if chosen.full:
            workspace = _full_workspace(qkv.device)
            module.full_verify(
                qkv,
                cache_seqlens,
                cache_loc,
                k_cache,
                v_cache,
                page_table,
                out,
                workspace.acc,
                workspace.row_sums,
                workspace.counters,
                scale_log2,
                early_trig,
            )
        else:
            module.sliding_verify(
                qkv,
                cache_seqlens,
                cache_loc,
                k_cache,
                v_cache,
                page_table,
                cos_sin_cache,
                out,
                scale_log2,
                chosen.sliding_cluster,
                early_trig,
            )
    except RuntimeError as error:
        # Per call and per rank, so a quiet fallback here could split the TP group.
        raise RuntimeError(f"Muse verify kernel launch failed: {error}") from error
    return out
