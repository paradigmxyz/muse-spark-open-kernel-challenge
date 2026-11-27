"""Small-batch BF16 Split-K GEMM implemented in Triton for Hopper (SM90+).

At small token counts (``M <= 32``), standard BF16 GEMMs under-utilize wide
GPUs such as H200 (132 SMs) when output width ``N`` produces fewer CTAs than
available SMs. Splitting along ``K`` increases concurrent CTAs to saturate HBM
bandwidth, and uses a deterministic two-stage FP32 partial reduction.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_splitk_gemm_kernel(
    x_ptr,
    w_ptr,
    partials_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_pk,
    stride_pm,
    stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SWAP_AB: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)

    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
    )

    m_mask = offs_m < M
    n_mask = offs_n < N

    total_k_tiles = tl.cdiv(K, BLOCK_K)
    tiles_per_split = tl.cdiv(total_k_tiles, SPLIT_K)
    first_tile = pid_k * tiles_per_split
    last_tile = tl.minimum(first_tile + tiles_per_split, total_k_tiles)
    num_iters = tl.maximum(last_tile - first_tile, 0)

    k_start = first_tile * BLOCK_K
    x_ptrs = (
        x_ptr
        + offs_m[:, None] * stride_xm
        + (k_start + offs_k[None, :]) * stride_xk
    )
    w_ptrs = (
        w_ptr
        + offs_n[:, None] * stride_wn
        + (k_start + offs_k[None, :]) * stride_wk
    )

    # On SM90, WGMMA requires >=64 rows on the left operand; swapping operands
    # maps the N weight tile to the left and small-M activations to the right
    # while keeping global loads coalesced along contiguous K.
    if SWAP_AB:
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        for _ in range(0, num_iters):
            x_tile = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
            if EVEN_N:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_first")
            else:
                w_tile = tl.load(
                    w_ptrs,
                    mask=n_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            if SWAP_AB:
                acc += tl.dot(w_tile, tl.trans(x_tile))
            else:
                acc += tl.dot(x_tile, tl.trans(w_tile))
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk
    else:
        for k_iter in range(0, num_iters):
            k_rem = K - (first_tile + k_iter) * BLOCK_K
            k_mask = offs_k[None, :] < k_rem
            x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask, other=0.0)
            if EVEN_N:
                w_tile = tl.load(
                    w_ptrs,
                    mask=k_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                )
            else:
                w_tile = tl.load(
                    w_ptrs,
                    mask=n_mask[:, None] & k_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                )
            if SWAP_AB:
                acc += tl.dot(w_tile, tl.trans(x_tile))
            else:
                acc += tl.dot(x_tile, tl.trans(w_tile))
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

    acc_out = tl.trans(acc) if SWAP_AB else acc
    if SPLIT_K == 1:
        acc_out = acc_out.to(tl.bfloat16)

    out_ptrs = (
        partials_ptr
        + pid_k * stride_pk
        + offs_m[:, None] * stride_pm
        + offs_n[None, :] * stride_pn
    )
    tl.store(out_ptrs, acc_out, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _bf16_splitk_reduce_kernel(
    partials_ptr,
    out_ptr,
    num_elems,
    SPLIT_K: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    mask = offs < num_elems
    acc = tl.zeros((BLOCK_ELEMS,), dtype=tl.float32)
    for split_idx in tl.static_range(SPLIT_K):
        acc += tl.load(
            partials_ptr + split_idx * num_elems + offs, mask=mask, other=0.0
        )
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


@lru_cache(maxsize=8)
def _get_device_sm_info(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.multi_processor_count


def _select_tactic(
    m: int, n: int, k: int, major: int, num_sms: int
) -> tuple[int, int, int, int, bool, int, int]:
    """Return ``(block_m, block_n, block_k, split_k, swap_ab, num_warps, num_stages)``."""
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_k = 64 if k >= 256 else 32

    if major == 9 and m <= 32:
        # Use BLOCK_N=64 with SWAP_AB=True so SM90 compiles to native wgmma.m64.
        block_n = 64
        swap_ab = True
    else:
        block_n = 32
        swap_ab = False

    grid_mn = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    total_k_tiles = triton.cdiv(k, block_k)
    target_ctas = max(1, (num_sms * 15) // 8)
    min_tiles_per_split = 8 if total_k_tiles >= 64 else 4

    split_k = 1
    for candidate in (1, 2, 4, 8, 16):
        if candidate > total_k_tiles:
            break
        if candidate > 1 and total_k_tiles // candidate < min_tiles_per_split:
            break
        split_k = candidate
        if grid_mn * split_k >= target_ctas:
            break

    return block_m, block_n, block_k, split_k, swap_ab, 4, 3


def use_triton_bf16_splitk_gemm(m: int, n: int, k: int) -> bool:
    """Whether Triton Split-K GEMM should handle ``[m, k] @ [n, k].T`` on SM90."""
    return (
        1 <= m <= 32
        and 16 <= n <= 4608
        and k >= 2048
        and k >= n
        and k % 8 == 0
    )


def triton_bf16_splitk_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``x[m, k] @ w[n, k].T`` in BF16 with FP32 Split-K reduction."""
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors, got x.shape={tuple(x.shape)}, w.shape={tuple(w.shape)}"
        )
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected bfloat16 inputs, got x.dtype={x.dtype}, w.dtype={w.dtype}"
        )
    if x.shape[1] != w.shape[1]:
        raise ValueError(
            f"Incompatible K dimensions: x.shape={tuple(x.shape)}, w.shape={tuple(w.shape)}"
        )

    m, k = x.shape
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0 or n == 0:
        return out
    if k == 0:
        out.zero_()
        return out

    major, num_sms = _get_device_sm_info(x.device.index)
    block_m, block_n, block_k, split_k, swap_ab, num_warps, num_stages = (
        _select_tactic(m, n, k, major, num_sms)
    )

    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n), split_k)
    even_n = (n % block_n) == 0
    even_k = (k % block_k) == 0

    if split_k == 1:
        _bf16_splitk_gemm_kernel[grid](
            x,
            w,
            out,
            m,
            n,
            k,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            0,
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=1,
            SWAP_AB=swap_ab,
            EVEN_N=even_n,
            EVEN_K=even_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    partials = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    _bf16_splitk_gemm_kernel[grid](
        x,
        w,
        partials,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        m * n,
        n,
        1,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        SWAP_AB=swap_ab,
        EVEN_N=even_n,
        EVEN_K=even_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    num_elems = m * n
    block_elems = (
        1024 if num_elems >= 32768 else (512 if num_elems >= 8192 else 256)
    )
    _bf16_splitk_reduce_kernel[(triton.cdiv(num_elems, block_elems),)](
        partials,
        out,
        num_elems,
        SPLIT_K=split_k,
        BLOCK_ELEMS=block_elems,
        num_warps=4,
    )
    return out
