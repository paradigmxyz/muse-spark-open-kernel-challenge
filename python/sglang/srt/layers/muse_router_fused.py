"""Fused hi+lo BF16 router matmul for Muse Spark Open, with a self-checking bake-off.

Stock computes the router as two cuBLAS matmuls, ``x @ hi + x @ lo``. This module computes the
same sum in one Triton kernel so the activation is read once and the two weight halves stream
through a single launch.

Nothing here changes behaviour unless it is both correct and faster: the caller probes the kernel
against stock on the first eager call for a token count, keeps stock on any mismatch, and keeps
stock whenever the kernel is not clearly faster. Inside CUDA graph capture the probe is skipped and
stock is used, because a timing decision made during capture is not meaningful.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_ROUTER_N = 256
_ROUTER_K = 8192


@triton.jit
def _fused_hi_lo_kernel(
    x_ptr,
    hi_ptr,
    lo_ptr,
    out_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    row_mask = offs_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=row_mask[:, None], other=0.0
        )
        hi = tl.load(hi_ptr + offs_k[:, None] * N + offs_n[None, :])
        lo = tl.load(lo_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(x, hi, acc)
        acc = tl.dot(x, lo, acc)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=row_mask[:, None])


def fused_router_mm(x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    """out[M, 256] float32 = x @ hi + x @ lo, one kernel. Shapes are asserted, not guessed."""
    M, K = x.shape
    if K != _ROUTER_K or hi.shape != (_ROUTER_K, _ROUTER_N) or lo.shape != (_ROUTER_K, _ROUTER_N):
        raise ValueError(f"unexpected router shapes {tuple(x.shape)} {tuple(hi.shape)} {tuple(lo.shape)}")
    if M < 1 or M > 256:
        raise ValueError(f"fused router covers 1..256 rows, got {M}")
    out = torch.empty((M, _ROUTER_N), dtype=torch.float32, device=x.device)
    bm = 16 if M <= 16 else 32
    bn = 16
    _fused_hi_lo_kernel[(_ROUTER_N // bn, triton.cdiv(M, bm))](
        x,
        hi,
        lo,
        out,
        M,
        K=_ROUTER_K,
        N=_ROUTER_N,
        BM=bm,
        BN=bn,
        BK=64,
        num_warps=4,
        num_stages=3,
    )
    return out


def stock_split2(x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    acc = torch.mm(x, hi, out_dtype=torch.float32)
    acc += torch.mm(x, lo, out_dtype=torch.float32)
    return acc


def _time(fn, reps: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def probe(x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> bool:
    """True only when the fused kernel is numerically equivalent to stock and clearly faster.

    The serving rules require a lossless patch, so the acceptance bar is a tight relative-L2
    agreement: the two implementations do the same bf16 products with fp32 accumulation, so a
    correct fused kernel differs from stock only by summation order, around 1e-6.
    """
    try:
        ref = stock_split2(x, hi, lo)
        got = fused_router_mm(x, hi, lo)
        rel = ((got - ref).norm() / ref.norm().clamp_min(1e-6)).item()
        if not rel < 1e-4:
            return False
        t_stock = _time(lambda: stock_split2(x, hi, lo), 20)
        t_fused = _time(lambda: fused_router_mm(x, hi, lo), 20)
        logger.info("muse router fuse: rel=%r stock_elapsed_ms=%r fused_elapsed_ms=%r reps=%r",
                    rel, t_stock, t_fused, 20)
        return t_fused < 0.95 * t_stock
    except Exception:
        return False
