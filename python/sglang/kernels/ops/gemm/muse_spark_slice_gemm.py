"""Fused split-K slice GEMM (h54)."""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

_CFG_M128 = {
    (512, 8192): (64, 128, 16, 4, 4),  # pooler slice, world 8
    (1024, 4096): (64, 128, 8, 4, 4),  # unpooler slice, world 8
}
_CFG_M256 = {
    (512, 8192): (64, 128, 8, 4, 4),
    (1024, 4096): (64, 128, 4, 4, 4),
}
_MAX_M = 128
_BIG_M = 256

_ARCH: Dict[int, bool] = {}
_cells: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _okc_slice_gemm_enabled() -> bool:
    return os.environ.get("SGLANG_OKC_SLICE_GEMM", "1") != "0"


def _arch_ok(device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _ARCH:
        _ARCH[idx] = torch.cuda.get_device_capability(device) == (9, 0)
    return _ARCH[idx]


def _block_m(m: int) -> int:
    return max(16, min(1 << (m - 1).bit_length(), 128))


def slice_gemm_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether :func:`slice_gemm` should handle ``x @ w.T`` (bf16, sm90)."""
    if not _okc_slice_gemm_enabled():
        return False
    if x.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16:
        return False
    if x.dim() != 2 or w.dim() != 2 or w.shape[1] != x.shape[1]:
        return False
    m, k = x.shape
    n = w.shape[0]
    if (m > _MAX_M and m != _BIG_M) or (n, k) not in _CFG_M128:
        return False
    if not (x.is_contiguous() and w.is_contiguous()):
        return False
    return _arch_ok(x.device)


@triton.jit
def _slice_mmt_kernel(
    XD, WD, Out, SCR, CNT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    NUM_M: tl.constexpr, NUM_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr, MASK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    m_blk = pid % NUM_M
    tmp = pid // NUM_M
    n_blk = tmp % NUM_N
    k_blk = tmp // NUM_N

    offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    k_base = k_blk * (K // SPLIT_K)
    k_iters = (K // SPLIT_K) // BLOCK_K

    acc = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    for k0 in range(0, k_iters * BLOCK_K, BLOCK_K):
        w = WD.load([n_blk * BLOCK_N, k_base + k0])
        a = XD.load([m_blk * BLOCK_M, k_base + k0])
        acc += tl.dot(w, tl.trans(a))

    res = tl.trans(acc)
    sptr = SCR + offs_m[:, None] * N + offs_n[None, :]
    tl.atomic_add(sptr, res, sem="relaxed", scope="gpu")
    tl.debug_barrier()
    cnt = CNT + n_blk * NUM_M + m_blk
    prev = tl.atomic_add(cnt, 1, sem="acq_rel", scope="gpu")
    if prev == SPLIT_K - 1:
        optr = Out + offs_m[:, None] * N + offs_n[None, :]
        v = tl.load(sptr, cache_modifier=".cg")
        if MASK_M:
            tl.store(optr, v.to(tl.bfloat16), mask=(offs_m < M)[:, None])
        else:
            tl.store(optr, v.to(tl.bfloat16))
        tl.store(sptr, tl.zeros((BLOCK_M, BLOCK_N), tl.float32))
        tl.store(cnt, 0)


def slice_gemm(x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None):
    """``out = x @ w.T`` for this rank's contiguous [n, k] slice (native layout)."""
    m, k = x.shape
    n = w.shape[0]
    bn, bk, split, stages, warps = (_CFG_M128 if m <= _MAX_M else _CFG_M256)[(n, k)]
    bm = _block_m(m)
    num_m = (m + bm - 1) // bm
    num_n = n // bn
    mask_m = (m % bm) != 0
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    key = (n, num_m * bm, x.device.index)
    cell = _cells.get(key)
    if cell is None:
        cell = (
            torch.zeros(num_m * bm, n, dtype=torch.float32, device=x.device),
            torch.zeros(num_m * num_n, dtype=torch.int32, device=x.device),
        )
        _cells[key] = cell
    scr, cnt = cell
    grid = (num_m * num_n * split,)
    xd = TensorDescriptor.from_tensor(x, [bm, bk])
    wd = TensorDescriptor.from_tensor(w, [bn, bk])
    _slice_mmt_kernel[grid](
        xd, wd, out, scr, cnt,
        m, n, k, num_m, num_n, bm, bn, bk, split, mask_m,
        num_warps=warps, num_stages=stages,
    )
    return out
