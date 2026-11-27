"""Skinny bf16 GEMM (weight stream) for decode-sized token counts on Hopper; cuBLAS elsewhere."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 32
_SLOTS_2_PER_SM = 264


def _config(n: int, k: int, m: int = MAX_TOKENS) -> tuple:
    """(rows per CTA, K slice, prefetch chunks, split-K, warps per 16-row group). qkv [2304, 8192]: 96 rows, 24 x 8 CTAs"""
    k_slice = 1024 if k % 1024 == 0 else 512
    splits = k // k_slice
    rows = 96 if n % 96 == 0 and (n // 96) * splits <= _SLOTS_2_PER_SM else 64
    prefetch = 8 if splits > 1 else 12
    if (n // rows) * splits < 128:
        prefetch = min(24, k_slice // 32)
    # H200 sweeps: per-shape picks for 8 rows and for 9-32 rows.
    tuned = {
        (2304, 8192): ((96, 1024, 12, 8, 1), None),  # qkv: 14.6 -> 13.1 us at 8 rows
        (8192, 1024): ((32, 1024, 4, 1, 4), (64, 1024, 8, 1, 2)),  # o: 6.7 -> 6.2 / 7.0 -> 6.7
        (512, 8192): ((64, 1024, 8, 8, 2), (64, 1024, 8, 8, 2)),  # pooler slice: 6.3 -> 5.1 / 8.1 -> 7.3
        (1024, 4096): ((32, 512, 6, 8, 2), (64, 1024, 8, 4, 2)),
    }.get((n, k))
    pick = tuned and tuned[0 if m <= 8 else 1]
    return pick or (rows, k_slice, prefetch, splits, 1)


@cache_once
def _jit_module(rows: int, k_slice: int, prefetch: int, splits: int, f32_out: bool = False, wk: int = 1,
                split2: bool = False, tf32: bool = False) -> Module:
    args = make_cpp_args(rows, k_slice, prefetch, splits, is_arch_support_pdl(), f32_out, wk, split2, tf32)
    return load_jit(
        "muse_skinny_bf16_gemm",
        *args,
        cuda_files=["gemm/muse_skinny_bf16_gemm.cuh"],
        cuda_wrappers=[("run", f"MuseSkinnyBf16Gemm<{args}>::run")],
    )


def skinny_gemm_supported(x: torch.Tensor, w: torch.Tensor, allow_tail: bool = False) -> bool:
    """``allow_tail``: N need only be a multiple of 8 (the last column tile is masked)."""
    if not (x.dim() == 2 and w.dim() == 2 and x.shape[1] == w.shape[1]):
        return False
    n, k = w.shape
    rows, k_slice, _, splits, _ = _config(n, k)
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and 1 <= x.shape[0] <= MAX_TOKENS
        and k % k_slice == 0
        and splits <= 8  # one portable cluster per column tile
        and (n % 8 == 0 if allow_tail else n % rows == 0)
        and x.is_contiguous()
        and w.is_contiguous()
        # 16-byte vector loads of x and w
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    )


def prepare_skinny_gemm(w: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> None:
    """JIT build for ``w`` now; the forward allocates only its output."""
    for m in (1, MAX_TOKENS):  # both token-count configs
        x = torch.zeros(m, w.shape[1], dtype=torch.bfloat16, device=w.device)
        skinny_gemm(x, w, out_dtype=out_dtype)


def skinny_gemm(
    x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16, out=None
) -> torch.Tensor:
    """``x @ w.T`` for bf16 ``x: [M, K]`` (M <= MAX_TOKENS) and ``w: [N, K]``, fp32 accumulation;"""
    f32 = out_dtype == torch.float32
    assert skinny_gemm_supported(x, w, allow_tail=f32) and out_dtype in (torch.bfloat16, torch.float32)
    n, k = w.shape
    y = out if out is not None else torch.empty(x.shape[0], n, dtype=out_dtype, device=x.device)
    rows, k_slice, prefetch, splits, wk = _config(n, k, x.shape[0])

    _jit_module(rows, k_slice, prefetch, splits, f32, wk).run(x, w, y, 1)
    return y


# Stock's BF16 split router (logits = x @ bf16(w)^T + x @ bf16(w - bf16(w))^T, FP32 accumulation) from the FP32
SPLIT2_CONFIG = (16, 1024, 4, 8, 4)
SPLIT2_CONFIG_WIDE = (32, 1024, 6, 8, 2)


def split2_config(m: int) -> tuple:
    return SPLIT2_CONFIG if m <= 24 else SPLIT2_CONFIG_WIDE


def skinny_split2_supported(x: torch.Tensor, w: torch.Tensor, config: tuple = SPLIT2_CONFIG, tf32: bool = False) -> bool:
    rows, k_slice, _, splits, _ = config
    return (
        x.is_cuda
        and x.dim() == 2
        and w.dim() == 2
        and x.dtype == (torch.float32 if tf32 else torch.bfloat16)
        and w.dtype == torch.float32
        and 1 <= x.shape[0] <= (8 if tf32 else MAX_TOKENS)
        and x.shape[1] == w.shape[1] == k_slice * splits
        and w.shape[0] % rows == 0
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    )


def skinny_split2_gemm(x: torch.Tensor, w: torch.Tensor, out=None, config: tuple = None) -> torch.Tensor:
    """FP32 ``[M, N]`` = BF16 ``x [M, K]`` times the hi + lo BF16 split of FP32 ``w [N, K]``."""
    config = config or split2_config(x.shape[0])
    assert skinny_split2_supported(x, w, config)

    y = out if out is not None else torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    rows, k_slice, prefetch, splits, wk = config
    _jit_module(rows, k_slice, prefetch, splits, True, wk, True).run(x, w, y, 1)
    return y


# Stock's TF32 router at 2-8 tokens (FP32 x and w, both rounded to TF32 nearest-even, FP32 accumulation) on tensor cores.
TF32_CONFIG = (16, 1024, 4, 8, 4)


def skinny_tf32_gemm(x: torch.Tensor, w: torch.Tensor, out=None, config: tuple = TF32_CONFIG) -> torch.Tensor:
    """FP32 ``[M, N]`` = TF32(``x [M, K]``) times TF32(``w [N, K]``)^T, M <= 8."""
    assert skinny_split2_supported(x, w, config, tf32=True)

    y = out if out is not None else torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    rows, k_slice, prefetch, splits, wk = config
    _jit_module(rows, k_slice, prefetch, splits, True, wk, False, True).run(x, w, y, 1)
    return y
