"""Fused target-verify attention for Muse Spark on SM90 (CUDA JIT, ``muse_spark/verify_attn.cuh``).

For a verify step (8 query tokens per request, page size 1, E4M3 KV cache, 16 query / 2 KV heads of 64 per GPU),
replaces FusedQKNorm (+ RoPE) -> KV store -> E4M3 query cast -> FA3 ``flash_attn_with_kvcache`` -> FusedRMSNormGate
with one kernel (plus a small combine kernel for some split layouts).

Numerics are FA3's FP8 forward (FP32 scores, max offset 8, P rounded to E4M3 for the PV product, FP32 accumulation
and split partials); only the split-KV schedule and FP32 summation order differ. The q / k preprocessing and output
norm / gate match SGLang's kernels rounding for rounding.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

Q_LEN = 8  # DFlash verify block
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 2, 64  # per GPU (TP8)
MAX_BATCH = 32
_NUM_SMS = 132  # H200 (split counts tuned for it; correct on any SM90)
K_ATTNV, K_VATTN = 0, 1  # enum Kernel in the .cuh
_TILE = 64  # tokens per KV tile
_ROWS_MAX = 32  # combine_rows up to this many splits, combine2c above
SEEN = [False, False]  # target-verify attention ran fused / took the stock path (tree verify needs fused only)


@cache_once
def _module() -> Module:
    return load_jit(
        "muse_spark_verify_attn",
        cuda_files=["muse_spark/verify_attn.cuh"],
        cuda_wrappers=[("run", "muse_spark_verify_attn_host::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


def plan(batch: int, sliding: bool) -> Tuple[int, int, int]:
    """(kernel, splits, mode) for a verify step of ``batch`` requests. Shapes only, never lengths.

    mode 2 / 3: split partials combined by combine2c / combine_rows (PDL)."""
    if sliding or batch == 1:  # one KV head per CTA
        ctas = batch * NUM_KV_HEADS
        if sliding:
            target = min(2 * _NUM_SMS // ctas, -(-(2048 + Q_LEN - 1) // _TILE))
        else:
            target = min(_NUM_SMS, 4 * _NUM_SMS // ctas)
        kernel = K_VATTN
    else:  # full layers: both KV heads per CTA, even split count
        target = min(_NUM_SMS, 2 * _NUM_SMS // batch)
        target -= target & 1
        kernel = K_ATTNV
    splits = max(1, target)
    return kernel, splits, 3 if splits <= _ROWS_MAX else 2


def _workspace_rows() -> int:
    rows = 0
    for batch in range(1, MAX_BATCH + 1):
        for sliding in (False, True):
            rows = max(rows, batch * plan(batch, sliding)[1] * Q_LEN * 16)
    return rows


@cache_once
def _workspace(device: torch.device) -> Tuple[torch.Tensor, ...]:
    rows = _workspace_rows()
    logger.info("Muse Spark fused verify attention on %s (split workspace %d rows)", device, rows)
    return (
        torch.zeros(rows * HEAD_DIM, dtype=torch.float32, device=device),  # split partials: O rows (FP32)
        torch.zeros(rows, dtype=torch.float32, device=device),  # split partials: log2-sum-exp per row
        torch.ones(1, dtype=torch.float32, device=device),  # unit K / V cache scale
    )


def tree_buffer(device) -> torch.Tensor:
    """[MAX_BATCH, 8] int32 block layout read by every verify step: depth | ancestor bits << 8 per token. Holds the
    chain (token j at depth j, sees tokens 0..j) unless a tree verify (DFlash greedy top-k tree) rewrites it."""
    device = torch.device(device)
    return _tree_buffer(torch.cuda.current_device() if device.index is None else device.index)


@cache_once
def _tree_buffer(index: int) -> torch.Tensor:
    j = torch.arange(Q_LEN, dtype=torch.int32, device=f"cuda:{index}")
    return (j | ((2 << j) - 1) << 8).repeat(MAX_BATCH, 1)


def fa3_scale_log2(softmax_scale: float) -> float:
    """log2(e) x the softmax scale, rounded as FA3's host code does (fp32 scale times the double M_LOG2E -> fp32)."""
    return float(np.float32(float(np.float32(softmax_scale)) * math.log2(math.e)))


def supported(qkv: torch.Tensor, k_cache: torch.Tensor, page_table: torch.Tensor) -> bool:
    return (
        qkv.dtype == torch.bfloat16 and qkv.dim() == 2 and qkv.is_contiguous()
        and qkv.shape[1] == (2 * NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
        and qkv.shape[0] % Q_LEN == 0 and 1 <= qkv.shape[0] // Q_LEN <= MAX_BATCH
        and k_cache.dtype == torch.float8_e4m3fn and k_cache.dim() == 3
        and tuple(k_cache.shape[1:]) == (NUM_KV_HEADS, HEAD_DIM) and k_cache.is_contiguous()
        and page_table.dtype == torch.int32 and page_table.stride(1) == 1
        and torch.cuda.get_device_capability(qkv.device)[0] == 9
    )


def verify_attention(qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor,
                     cache_seqlens: torch.Tensor, cache_loc: torch.Tensor, softmax_scale: float, window: int,
                     cos_sin_cache: Optional[torch.Tensor], out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Gated attention output [B * 8, 1024] bf16 of a verify step; also writes the 8 new K / V rows per request.

    cache_seqlens: [B] int32 cache lengths including the block (FA3's; the block's positions are cache_seqlens - 8 ..
    cache_seqlens - 1). page_table: [B, W] pool rows of positions 0 .. cache_seqlens - 1. cache_loc: [B * 8] int64 pool rows of the new tokens.
    window: the sliding window in tokens (keys p - window + 1 .. p) or 0 for full attention; sliding layers apply
    interleaved RoPE with ``cos_sin_cache`` [max_pos, 64] fp32."""
    batch = qkv.shape[0] // Q_LEN
    kernel, splits, mode = plan(batch, bool(window))
    ws_o, ws_lse, unit = _workspace(qkv.device)
    if out is None:
        out = torch.empty((qkv.shape[0], NUM_Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    _module().run(qkv, cache_loc, cache_seqlens, page_table, k_cache, v_cache, unit, cos_sin_cache if window else unit, out,
                  ws_o, ws_lse, tree_buffer(qkv.device), kernel, window, splits, mode, fa3_scale_log2(softmax_scale))
    return out
