"""gemm_ag for the MoE pooler on Hopper at T <= 8, with a slice that matches the full GEMM.

cuBLAS splits the full [T, 8192] x [8192, 4096] pooler along K in three ranges, but
one rank's 512-row slice of it in six, so stock gemm_local rounds apart from the full
GEMM. _exact_w splits K as the full GEMM does: three ranges of 43, 43 and 42 64-wide
tiles, FP32 partials summed first to last by _reduce_seq and rounded once. On H200 at
T = 1..8 that reproduced the full GEMM's columns bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    SMALL_PROJECTION_MAX_TOKENS,
    all_gather,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

# Pooler weight [N, K], TP size and arch the slice was matched against the full GEMM at.
POOLER_N = 4096
POOLER_K = 8192
TP_SIZE = 8
CAPABILITY = (9, 0)
# K split and launch config of the matched kernel; changing any of them needs a new match.
SPLITS = 3
K_TILE = 64
BN = 16
BM = 16
NUM_WARPS = 2
NUM_STAGES = 8
REDUCE_BLOCK = 1024


@triton.jit
def _finish(acc, offs, mask, y_ptr, p_ptr, cnt_ptr, tile, s, S, MN, FUSED: tl.constexpr):
    """Round a whole-K tile once, or store a slice's FP32 partial (and, FUSED, sum the slices in order)."""
    if S == 1:
        tl.store(y_ptr + offs, acc.to(tl.bfloat16), mask=mask)
    else:
        tl.store(p_ptr + s * MN + offs, acc, mask=mask)
        if FUSED:
            tl.debug_barrier()
            prev = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if prev == S - 1:
                tot = tl.load(p_ptr + offs, mask=mask, other=0.0, cache_modifier=".cg")
                for i in range(1, S):
                    tot += tl.load(p_ptr + i * MN + offs, mask=mask, other=0.0, cache_modifier=".cg")
                tl.store(y_ptr + offs, tot.to(tl.bfloat16), mask=mask)
                tl.atomic_xchg(cnt_ptr + tile, 0)


@triton.jit
def _exact_w(x_ptr, w_ptr, y_ptr, p_ptr, cnt_ptr, M, N, K, per, S,
             BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, FUSED: tl.constexpr):
    """Slice s of out^T = W x^T, weight rows as the MMA's M, accumulated along K in order."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    s = tl.program_id(2)
    rn = pid_n * BN + tl.arange(0, BN)
    rm = pid_m * BM + tl.arange(0, BM)
    k_lo = s * per
    k_hi = tl.minimum(k_lo + per, K)
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for k in range(k_lo, k_hi, BK):
        rk = k + tl.arange(0, BK)
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :])
        xt = tl.load(x_ptr + rm[None, :] * K + rk[:, None], mask=rm[None, :] < M, other=0.0)
        acc = tl.dot(w, xt, acc)
    _finish(acc, rm[None, :] * N + rn[:, None], rm[None, :] < M, y_ptr, p_ptr, cnt_ptr,
            pid_m * tl.num_programs(0) + pid_n, s, S, M * N, FUSED)


@triton.jit
def _reduce_seq(p_ptr, y_ptr, MN, S, BLOCK: tl.constexpr):
    """Sum S FP32 partials first to last and round to BF16 once (the two-kernel variants' second launch)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    tot = tl.load(p_ptr + offs, mask=mask, other=0.0)
    for i in range(1, S):
        tot += tl.load(p_ptr + i * MN + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, tot.to(tl.bfloat16), mask=mask)


def pooler_exact_supported(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Call after gemm_ag_supported; True only where the slice was matched."""
    return (
        comm.world_size == TP_SIZE
        and x.dim() == 2
        and 1 <= x.shape[0] <= SMALL_PROJECTION_MAX_TOKENS
        and x.shape[1] == POOLER_K
        and tuple(weight.shape) == (POOLER_N, POOLER_K)
        and torch.cuda.get_device_capability(x.device) == CAPABILITY
    )


def _exact_slice(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    p = torch.empty((SPLITS, m, n), dtype=torch.float32, device=x.device)
    # The fused variant's tile counter; this two-kernel launch never reads it.
    cnt = torch.empty((1,), dtype=torch.int32, device=x.device)
    per = -(-(k // K_TILE) // SPLITS) * K_TILE
    _exact_w[(n // BN, -(-m // BM), SPLITS)](
        x, w, y, p, cnt, m, n, k, per, SPLITS, BN, BM, K_TILE, False,
        num_warps=NUM_WARPS, num_stages=NUM_STAGES,
    )
    _reduce_seq[(-(-(m * n) // REDUCE_BLOCK),)](
        p, y, m * n, SPLITS, REDUCE_BLOCK, num_warps=4
    )
    return y


def pooler_exact_gemm_ag(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` gathered from every rank; ``weight`` is the FULL replicated [N, K]."""
    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    local = _exact_slice(x.contiguous(), w_slice)
    out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out)
