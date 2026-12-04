"""Router logits from the bf16 hi/lo split of an fp32 router weight.

``out = x @ w_hi + x @ w_lo`` with ``x: [M, K]`` bf16, ``w_hi, w_lo: [K, N]`` bf16
and an fp32 ``out``: the two products torch would run as separate GEMMs, fused
into one split-K pass that reads each weight tile once per M tile. Partial sums
land in a workspace and a second launch adds them in a fixed order, so the
result does not depend on scheduling.
"""

from typing import Dict

import torch
import triton
import triton.language as tl

_TARGET_CTAS = 128
_BLOCK_N = 64
_BLOCK_K = 128
_MAX_BLOCK_M = 64
# A split shorter than this is mostly launch and reduce cost (narrow routers have few tiles).
_MIN_K_BLOCKS_PER_SPLIT = 2
# splits * M * N <= splits * tiles * BLOCK_M * BLOCK_N <= _TARGET_CTAS * BLOCK_M * BLOCK_N,
# so one fixed-size workspace serves every shape (and is allocated before graph capture).
_WORKSPACE_NUMEL = _TARGET_CTAS * _MAX_BLOCK_M * _BLOCK_N
_workspaces: Dict[torch.device, torch.Tensor] = {}


@triton.jit
def _split2_partial_kernel(
    x_ptr,
    hi_ptr,
    lo_ptr,
    partial_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wk,
    k_per_split,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    split = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    k_lo = split * k_per_split
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_lo, k_lo + k_per_split, BLOCK_K):
        kk = k + rk
        x = tl.load(
            x_ptr + rm[:, None] * stride_xm + kk[None, :],
            mask=(rm[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        )
        w_off = kk[:, None] * stride_wk + rn[None, :]
        w_mask = (kk[:, None] < K) & (rn[None, :] < N)
        acc = tl.dot(x, tl.load(hi_ptr + w_off, mask=w_mask, other=0.0), acc)
        acc = tl.dot(x, tl.load(lo_ptr + w_off, mask=w_mask, other=0.0), acc)
    out = partial_ptr + split * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _split2_reduce_kernel(
    partial_ptr, out_ptr, numel, num_splits, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(num_splits):
        acc += tl.load(partial_ptr + s * numel + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


def _workspace(device: torch.device) -> torch.Tensor:
    ws = _workspaces.get(device)
    if ws is None:
        ws = torch.empty(_WORKSPACE_NUMEL, dtype=torch.float32, device=device)
        _workspaces[device] = ws
    return ws


def router_gemm_split2(
    x: torch.Tensor, w_hi: torch.Tensor, w_lo: torch.Tensor
) -> torch.Tensor:
    """fp32 ``x @ w_hi + x @ w_lo`` for bf16 ``x: [M, K]``, ``w_*: [K, N]``."""
    assert x.dtype == w_hi.dtype == w_lo.dtype == torch.bfloat16
    assert w_hi.shape == w_lo.shape and w_hi.stride() == w_lo.stride()
    x = x.contiguous()
    M, K = x.shape
    N = w_hi.shape[1]
    block_m = 16 if M <= 16 else (32 if M <= 32 else _MAX_BLOCK_M)
    block_n, block_k = _BLOCK_N, _BLOCK_K
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    k_blocks = triton.cdiv(K, block_k)
    num_splits = max(1, min(k_blocks // _MIN_K_BLOCKS_PER_SPLIT, _TARGET_CTAS // tiles))
    k_per_split = triton.cdiv(k_blocks, num_splits) * block_k
    num_splits = triton.cdiv(K, k_per_split)

    out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    partial = _workspace(x.device) if num_splits > 1 else out
    _split2_partial_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, block_n), num_splits)](
        x,
        w_hi,
        w_lo,
        partial,
        M,
        N,
        K,
        x.stride(0),
        w_hi.stride(0),
        k_per_split,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    if num_splits > 1:
        numel = M * N
        _split2_reduce_kernel[(triton.cdiv(numel, 1024),)](
            partial, out, numel, num_splits, BLOCK=1024
        )
    return out
