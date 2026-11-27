"""Muse Spark router logits for 9..256 tokens on SM90: the split-BF16 router in one split-K Triton GEMM.

Replaces ``x_bf16 @ hi + x_bf16 @ lo`` (``MuseSpark1xRouter.forward_split2``, ``hi = bf16(w)``, ``lo = bf16(w - hi)``;
two latency-bound cuBLAS GEMMs at verify sizes). Each program multiplies its K slice of x by hi and lo into two FP32
accumulators; a second kernel adds the K-slice partials in a fixed order and returns ``sum(hi) + sum(lo)``, the same
two-term structure. Only the FP32 summation order inside each term differs. Deterministic: no atomics.
"""

from typing import Dict, Tuple

import torch
import triton
import triton.language as tl

MIN_TOKENS = 9  # <= 8 tokens use the FP32 (TF32) router
MAX_TOKENS = 256  # larger batches keep cuBLAS


@triton.jit
def _router_split2_partial_kernel(x_ptr, hi_ptr, lo_ptr, ws_ptr, M, M_PAD, K, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                                  BK: tl.constexpr, KSPLIT: tl.constexpr):
    # x [M, K] bf16; hi / lo [K, N] bf16 (hi.t().contiguous()); ws [KSPLIT, 2, M_PAD, N] fp32; all row-major
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k_len = K // KSPLIT
    k_start = pid_k * k_len
    x_ptrs = x_ptr + rm[:, None] * K + (k_start + rk)[None, :]
    w_off = (k_start + rk)[:, None] * N + rn[None, :]
    acc_hi = tl.zeros([BM, BN], dtype=tl.float32)
    acc_lo = tl.zeros([BM, BN], dtype=tl.float32)
    for _ in range(0, k_len, BK):
        x = tl.load(x_ptrs, mask=rm[:, None] < M, other=0.0)
        acc_hi = tl.dot(x, tl.load(hi_ptr + w_off), acc_hi)
        acc_lo = tl.dot(x, tl.load(lo_ptr + w_off), acc_lo)
        x_ptrs += BK
        w_off += BK * N
    out = ws_ptr + (pid_k * 2 * M_PAD + rm[:, None]) * N + rn[None, :]
    tl.store(out, acc_hi)
    tl.store(out + M_PAD * N, acc_lo)


@triton.jit
def _router_split2_reduce_kernel(ws_ptr, out_ptr, M, M_PAD, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, KSPLIT: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    off = rm[:, None] * N + rn[None, :]
    hi = tl.zeros([BM, BN], dtype=tl.float32)
    lo = tl.zeros([BM, BN], dtype=tl.float32)
    for s in tl.static_range(KSPLIT):
        hi += tl.load(ws_ptr + s * 2 * M_PAD * N + off)
        lo += tl.load(ws_ptr + (s * 2 + 1) * M_PAD * N + off)
    tl.store(out_ptr + off, hi + lo, mask=rm[:, None] < M)


def _config(m: int) -> Tuple[int, int, int, int, int]:
    """(BM, BN, BK, KSPLIT, num_stages) per token count, tuned on H200 where the router runs: on a side stream
    beside the pooler GEMM + gather + norm. Every config gives the same bits (KSPLIT fixes the summation order)."""
    if m <= 32:
        return 16, 32, 256, 8, 4
    if m <= 64:
        return 16, 64, 256, 8, 3
    if m <= 128:
        return 16, 128, 128, 8, 3
    return 64, 64, 128, 8, 3


_workspaces: Dict[torch.device, torch.Tensor] = {}


def _workspace(device: torch.device) -> torch.Tensor:
    # Sized for the largest config; shared by every layer (launches are stream-ordered).
    if device not in _workspaces:
        size = max(ks * 2 * (-(-m // bm) * bm) * 256 for m in (32, 64, 128, 256) for bm, _, _, ks, _ in [_config(m)])
        _workspaces[device] = torch.empty(size, dtype=torch.float32, device=device)
    return _workspaces[device]


def router_split2_supported(num_tokens: int, hidden_states: torch.Tensor, hi: torch.Tensor) -> bool:
    return (
        MIN_TOKENS <= num_tokens <= MAX_TOKENS and hidden_states.is_cuda
        and torch.cuda.get_device_capability(hidden_states.device)[0] == 9
        and hi.dim() == 2 and hi.shape[1] == 256 and hi.shape[0] % (64 * 32) == 0 and hi.is_contiguous()
    )


def router_split2(x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    """x: [M, K] bf16; hi, lo: [K, N] bf16 (K-major). Returns x @ hi + x @ lo as [M, N] fp32."""
    m, k = x.shape
    n = hi.shape[1]
    x = x.contiguous()
    bm, bn, bk, ks, stages = _config(m)
    m_pad = -(-m // bm) * bm
    ws = _workspace(x.device)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _router_split2_partial_kernel[(n // bn, m_pad // bm, ks)](
        x, hi, lo, ws, m, m_pad, k, N=n, BM=bm, BN=bn, BK=bk, KSPLIT=ks, num_warps=4, num_stages=stages
    )
    _router_split2_reduce_kernel[(m_pad // 8, n // 32)](ws, out, m, m_pad, N=n, BM=8, BN=32, KSPLIT=ks, num_warps=4)
    return out
