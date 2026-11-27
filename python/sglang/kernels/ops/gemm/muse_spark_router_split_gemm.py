"""Small-batch router logits for MuseSpark on SM90.

``x[T, K] (bf16) @ w[N, K].T (fp32)`` in fp32.

Above the fp32 GEMV's row count the router runs on a bf16 ``hi + lo`` split of its
fp32 weight with fp32 accumulation. This kernel computes that product in one
weight-streaming pass: every CTA reads a tile of the fp32 weight once, splits it
into the same ``hi`` and ``lo`` bf16 values in registers, and accumulates both
tensor-core products into one fp32 tile. K is cut into ``_SPLIT_K`` chunks so the
8 MB weight is read by enough CTAs to use the memory bandwidth; the chunks'
partial sums are added in index order by a second, tiny launch (no cross-CTA
signalling).

Against the two general GEMMs it replaces, the logits move by about 1e-6 relative
(the summation order); the result is deterministic.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Rows up to which this beats the two general GEMMs. Measured on an SM90 GPU under CUDA
# graph replay with cold caches (N = 256, K = 8192): 9, 9 and 10 us at 16, 32 and 64 rows
# against 15 us; the two meet near 128 rows.
MAX_TOKENS = 64
_BLOCK_M = 16
_BLOCK_N = 32
_BLOCK_K = 128
_SPLIT_K = 16
_SUM_BLOCK = 1024
_SELF_CHECK_TOL = 1e-4

# None until the first eager call has compiled and checked the kernel, then a bool.
_ready: Optional[bool] = None


@triton.jit(do_not_specialize=["M"])
def _router_split_gemm_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    CHUNK: tl.constexpr = K // SPLIT_K
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, CHUNK, BLOCK_K):
        offs_k = pid_k * CHUNK + k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        hi = w.to(tl.bfloat16)
        lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(hi), acc)
        acc = tl.dot(x, tl.trans(lo), acc)
    out_offs = (pid_k * M + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(part_ptr + out_offs, acc, mask=mask_m[:, None])


@triton.jit(do_not_specialize=["MN"])
def _sum_partials_kernel(
    part_ptr,
    out_ptr,
    MN,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # The chunks in index order: a fixed summation order.
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


def router_split_gemm_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    if not (x.is_cuda and w.is_cuda and x.device == w.device):
        return False
    if x.dtype != torch.bfloat16 or w.dtype != torch.float32:
        return False
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        return False
    return (
        1 <= x.shape[0] <= MAX_TOKENS
        and w.shape[0] % _BLOCK_N == 0
        and w.shape[1] % (_SPLIT_K * _BLOCK_K) == 0
        and x.is_contiguous()
        and w.is_contiguous()
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def router_split_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp32 ``x @ w.T`` for bf16 ``x: [T, K]`` and fp32 ``w: [N, K]``."""
    num_tokens, hidden = x.shape
    num_experts = w.shape[0]
    partials = torch.empty(
        (_SPLIT_K, num_tokens, num_experts), dtype=torch.float32, device=x.device
    )
    grid = (num_experts // _BLOCK_N, _SPLIT_K, triton.cdiv(num_tokens, _BLOCK_M))
    _router_split_gemm_kernel[grid](
        x,
        w,
        partials,
        num_tokens,
        N=num_experts,
        K=hidden,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        SPLIT_K=_SPLIT_K,
        num_warps=4,
        num_stages=3,
    )
    out = torch.empty((num_tokens, num_experts), dtype=torch.float32, device=x.device)
    total = num_tokens * num_experts
    _sum_partials_kernel[(triton.cdiv(total, _SUM_BLOCK),)](
        partials, out, total, SPLIT_K=_SPLIT_K, BLOCK=_SUM_BLOCK, num_warps=4
    )
    return out


def _self_check(w: torch.Tensor) -> bool:
    """Compile, then compare with the two general GEMMs on the split of ``w``."""
    try:
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        for tokens in (MAX_TOKENS, _BLOCK_M + 1):
            # A fixed pattern, not a random draw: the device generator is the server's.
            x = torch.arange(tokens * w.shape[1], dtype=torch.float32, device=w.device)
            x = x.mul_(0.7).sin_().view(tokens, w.shape[1]).to(torch.bfloat16)
            want = torch.mm(x, hi.t(), out_dtype=torch.float32)
            want += torch.mm(x, lo.t(), out_dtype=torch.float32)
            if not bool(torch.isfinite(want).all()):
                return False
            got = router_split_gemm(x, w)
            if not float((got - want).abs().max()) <= _SELF_CHECK_TOL * float(
                want.abs().max()
            ):
                raise RuntimeError("result differs from the general GEMMs")
        return True
    except Exception as e:  # compile or runtime failure: keep the general GEMMs
        logger.warning(
            "MuseSpark router split GEMM disabled (%s); using the general GEMMs", e
        )
        return False


def router_split_gemm_or_none(
    x: torch.Tensor, w: torch.Tensor
) -> Optional[torch.Tensor]:
    """The logits through this kernel where it applies, else None (the caller's GEMMs).

    The first eligible eager call compiles and self-checks the kernel; while a CUDA
    graph is being captured the answer is None until that has happened.
    """
    global _ready
    if _ready is False or not router_split_gemm_supported(x, w):
        return None
    if _ready is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        _ready = _self_check(w)
        if not _ready:
            return None
    return router_split_gemm(x, w)
