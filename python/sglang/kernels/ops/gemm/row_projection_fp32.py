"""Replicated BF16 weights, token-local rows, one FP32 K reduction.

No split-K scratch or process-wide precision switch. Each output is rounded
to BF16 only after the complete dot product. The tile also runs on SM80.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _row_projection(X, W, Y, M, N: tl.constexpr, K: tl.constexpr,
                    FULL_ROWS: tl.constexpr, BM: tl.constexpr = 64,
                    BN: tl.constexpr = 128, BK: tl.constexpr = 32):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    valid_rows = tl.full((BM,), True, tl.int1) if FULL_ROWS else rows < M
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(tl.cdiv(K, BK)):
        a = tl.load(
            X + rows[:, None] * K + kk[None, :],
            valid_rows[:, None] & (kk[None, :] < K),
            other=0,
        )
        b = tl.load(
            W + cols[None, :] * K + kk[:, None],
            (cols[None, :] < N) & (kk[:, None] < K),
            other=0,
        )
        acc = tl.dot(a, b, acc)
        kk += BK
    tl.store(Y + rows[:, None] * N + cols[None, :], acc,
             valid_rows[:, None] & (cols[None, :] < N))


def row_projection_fp32(x_local: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if x_local.ndim != 2 or weight.ndim != 2 or x_local.shape[1] != weight.shape[1]:
        raise ValueError("row_projection_fp32 expects [M,K] and [N,K]")
    if x_local.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("row_projection_fp32 requires BF16 operands")
    if not (x_local.is_cuda and x_local.device == weight.device
            and x_local.is_contiguous() and weight.is_contiguous()):
        raise ValueError("row_projection_fp32 requires contiguous colocated CUDA tensors")
    m, k = x_local.shape
    n = weight.shape[0]
    output = x_local.new_empty((m, n))
    if m:
        # Short token shards need more independent M tiles. Keep the same
        # complete FP32 K reduction; no online tuning or graph-time host sync.
        small = m <= 128 and (m <= 96 or k >= n)
        bm, bk = (32, 64) if small else (64, 32)
        _row_projection[(triton.cdiv(m, bm), triton.cdiv(n, 128))](
            x_local, weight, output, m, n, k, m % bm == 0, bm, 128, bk,
            num_warps=4, num_stages=4
        )
    return output
