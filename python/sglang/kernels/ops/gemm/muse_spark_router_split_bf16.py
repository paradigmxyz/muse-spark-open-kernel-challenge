"""MuseSpark router logits on Hopper from the BF16 split of its FP32 weight.

``MuseSpark1xRouter`` computes ``x @ hi + x @ lo`` (``hi = bf16(w)``,
``lo = bf16(w - hi)``, both ``[hidden, experts]``) with two GEMMs and an add;
this kernel does the same arithmetic in one launch for verify-sized batches.

Split-K, grid ``(experts / BN, tokens / BM, 1 + SPLIT)``. Split 0 zeroes its
logits tile, then adds ``-SPLIT`` to the tile's lock. Each other CTA waits for
the lock to turn non-zero, atomically adds its FP32 partial sums and adds 1 back,
so the lock is zero again after the launch (CUDA-graph replay safe). The zeroing
CTAs come first in the grid, so no CTA waits for one that cannot be scheduled.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_TOKENS = 256
LOCK_SIZE = 64
# tokens -> (SPLIT, BN, BM, BK, num_warps, num_stages); the first entry with at
# least as many tokens applies.
_CONFIGS = (
    (16, (32, 64, 16, 64, 4, 4)),
    (32, (32, 64, 32, 64, 4, 4)),
    (64, (32, 64, 64, 64, 4, 4)),
    (256, (16, 64, 64, 64, 4, 4)),
)


@triton.jit
def _ld_acquire(ptr):
    return tl.inline_asm_elementwise(
        "ld.acquire.gpu.global.b32 $0, [$1];",
        "=r,l",
        [ptr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _router_split_bf16_kernel(
    x_ptr,
    hi_ptr,
    lo_ptr,
    out_ptr,
    lock_ptr,
    M,
    N,
    K,
    K_PER_SPLIT,
    SPLIT: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # Tiles are [experts, tokens], so the weight is the M side of the wgmma.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)
    rn = pid_n * BN + tl.arange(0, BN)
    rm = pid_m * BM + tl.arange(0, BM)
    n_mask = rn < N
    m_mask = rm < M
    out_tile = out_ptr + rm[None, :] * N + rn[:, None]
    out_mask = n_mask[:, None] & m_mask[None, :]
    lock = lock_ptr + pid_m * tl.num_programs(0) + pid_n
    if pid_s == 0:
        tl.store(out_tile, tl.zeros((BN, BM), tl.float32), mask=out_mask)
        tl.debug_barrier()
        tl.atomic_add(lock, -SPLIT, sem="release")
    else:
        rk = tl.arange(0, BK)
        k_start = (pid_s - 1) * K_PER_SPLIT
        acc_hi = tl.zeros((BN, BM), tl.float32)
        acc_lo = tl.zeros((BN, BM), tl.float32)
        for k in range(0, K_PER_SPLIT, BK):
            kk = k_start + k + rk
            x = tl.load(
                x_ptr + rm[None, :] * K + kk[:, None],
                mask=m_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            # hi / lo are [hidden, experts]: an expert's column is strided by N.
            w = tl.load(
                hi_ptr + kk[None, :] * N + rn[:, None],
                mask=n_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc_hi = tl.dot(w, x, acc_hi)
            w = tl.load(
                lo_ptr + kk[None, :] * N + rn[:, None],
                mask=n_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc_lo = tl.dot(w, x, acc_lo)
        ready = _ld_acquire(lock)
        while ready == 0:
            ready = _ld_acquire(lock)
        tl.atomic_add(out_tile, acc_hi + acc_lo, mask=out_mask, sem="relaxed")
        tl.atomic_add(lock, 1, sem="relaxed")


def _config(num_tokens: int):
    for max_tokens, config in _CONFIGS:
        if num_tokens <= max_tokens:
            return config
    raise ValueError(f"router split-BF16 kernel: {num_tokens} tokens > {MAX_TOKENS}")


def router_split_bf16_supported(x: torch.Tensor, hi_t: torch.Tensor) -> bool:
    """BF16 ``x`` [tokens <= MAX_TOKENS, hidden], ``hi_t`` [hidden, experts], SM90."""
    if not (x.is_cuda and x.dim() == 2 and hi_t.dim() == 2):
        return False
    hidden, experts = hi_t.shape
    return (
        x.dtype == torch.bfloat16
        and hi_t.dtype == torch.bfloat16
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == hidden
        and hidden % 2048 == 0  # SPLIT x BK of every config divides it
        and experts % 64 == 0
        and x.is_contiguous()
        and hi_t.is_contiguous()
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def router_split_bf16(
    x: torch.Tensor, hi_t: torch.Tensor, lo_t: torch.Tensor, lock: torch.Tensor
) -> torch.Tensor:
    """FP32 ``x @ hi_t + x @ lo_t``. ``lock``: int32 [LOCK_SIZE], one counter per
    output tile, zero before the first launch."""
    m, hidden = x.shape
    experts = hi_t.shape[1]
    split, bn, bm, bk, num_warps, num_stages = _config(m)
    out = torch.empty((m, experts), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(experts, bn), triton.cdiv(m, bm), split + 1)
    assert grid[0] * grid[1] <= lock.numel()
    _router_split_bf16_kernel[grid](
        x,
        hi_t,
        lo_t,
        out,
        lock,
        m,
        experts,
        hidden,
        hidden // split,
        SPLIT=split,
        BN=bn,
        BM=bm,
        BK=bk,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
