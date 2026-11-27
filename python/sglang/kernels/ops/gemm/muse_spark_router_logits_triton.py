"""FP32 router logits x@(hi+lo), using BF16 MMAs and fixed-order K-split sums.

router_logits_split2 covers 9-256 tokens. SM90 pdl=True launches wait for their predecessor."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# One (BLOCK_E experts, K split) partial of ``x @ hi + x @ lo``: BF16 MMAs into one FP32 accumulator.
@triton.jit
def _split2_partial_kernel(
    x_ptr,
    hi_ptr,
    lo_ptr,
    part_ptr,
    T,
    N,
    stride_x,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid_e = tl.program_id(0)
    split = tl.program_id(1)
    offs_t = tl.program_id(2) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    offs_k = tl.arange(0, BLOCK_K)
    t_mask = offs_t < T
    acc = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
    for kk in range(0, K_PER_SPLIT, BLOCK_K):
        k = split * K_PER_SPLIT + kk + offs_k
        x = tl.load(
            x_ptr + offs_t[:, None] * stride_x + k[None, :],
            mask=t_mask[:, None],
            other=0.0,
        )
        w_offs = k[:, None] * N + offs_e[None, :]
        acc = tl.dot(x, tl.load(hi_ptr + w_offs), acc)
        acc = tl.dot(x, tl.load(lo_ptr + w_offs), acc)
    out = part_ptr + (split * T + offs_t[:, None]) * N + offs_e[None, :]
    tl.store(out, acc, mask=t_mask[:, None])


# Adds the K-split partials in split order.
@triton.jit
def _sum_splits_kernel(
    part_ptr,
    out_ptr,
    TN,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TN
    acc = tl.load(part_ptr + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT):
        acc += tl.load(part_ptr + s * TN + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


SPLIT2_MAX_TOKENS = 256
_BLOCK_E, _SPLIT = 64, 16


def _split2_tiles(num_tokens: int) -> tuple[int, int, dict]:
    if num_tokens <= 32:
        return (
            max(16, triton.next_power_of_2(num_tokens)),
            256,
            dict(num_warps=8, num_stages=3),
        )
    return 64, 64, dict(num_warps=4, num_stages=4)


def router_logits_split2_supported(
    x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor
) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and 1 <= x.shape[0] <= SPLIT2_MAX_TOKENS
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and hi.dtype == lo.dtype == torch.bfloat16
        and hi.is_contiguous()
        and lo.is_contiguous()
        and hi.shape == lo.shape
        and hi.shape[0] == x.shape[1]
        and hi.shape[1] % _BLOCK_E == 0
        and hi.shape[0] % (_SPLIT * _split2_tiles(x.shape[0])[1]) == 0
    )


def router_logits_split2(
    x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor, pdl: bool = False
) -> torch.Tensor:
    """``x @ hi + x @ lo`` in FP32 for BF16 ``hi, lo: [K, E]``."""
    T, K = x.shape
    N = hi.shape[1]
    partials = torch.empty((_SPLIT, T, N), dtype=torch.float32, device=x.device)
    block_t, block_k, launch = _split2_tiles(T)
    _split2_partial_kernel[(N // _BLOCK_E, _SPLIT, triton.cdiv(T, block_t))](
        x,
        hi,
        lo,
        partials,
        T,
        N,
        x.stride(0),
        K_PER_SPLIT=K // _SPLIT,
        BLOCK_T=block_t,
        BLOCK_E=_BLOCK_E,
        BLOCK_K=block_k,
        USE_PDL=pdl,
        launch_pdl=pdl,
        **launch,
    )
    out = torch.empty((T, N), dtype=torch.float32, device=x.device)
    _sum_splits_kernel[(triton.cdiv(T * N, 1024),)](
        partials,
        out,
        T * N,
        SPLIT=_SPLIT,
        BLOCK=1024,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out


__all__ = [
    "SPLIT2_MAX_TOKENS",
    "router_logits_split2",
    "router_logits_split2_supported",
]
