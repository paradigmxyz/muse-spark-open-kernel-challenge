from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from sglang.kernels.jit.utils import (
    cache_once,
    get_jit_cuda_arch,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Small-M GEMM for Hopper decode and speculative verify (see
# csrc/gemm/hopper_small_m_gemm.cuh): y = x @ w.T for 2 <= M <= 32, bf16 with fp32
# accumulation, or fp32 on TF32 tensor cores (cuBLAS's fp32 precision when TF32 is
# allowed).

MAX_TOKENS = 32
# BF16 beats cuBLAS only up to 16 rows.
_MAX_M = {torch.bfloat16: 16, torch.float32: MAX_TOKENS}
# Deep-K, narrow-N weights only (K >= 4N), where cuBLAS splits K and adds a
# reduction kernel; wide outputs stay on cuBLAS.
_MIN_K_PER_N = 4
# At most two waves of CTAs; larger weights lose to cuBLAS.
_MAX_WEIGHT_ELEMS = 4 << 20
_TILES = (1, 2, 4)
# _CTA_K = 4 warps x _STEPS x (32 bf16 / 16 fp32).
_STEPS = {torch.bfloat16: 8, torch.float32: 16}
_CTA_K = {torch.bfloat16: 1024, torch.float32: 1024}
_MAX_SPLIT = 8


def _tiles(m: int) -> int:
    return 1 if m <= 8 else 2 if m <= 16 else 4


@cache_once
def _module() -> Module:
    pdl = is_arch_support_pdl()
    wrappers = []
    for tiles in _TILES:
        bf16 = make_cpp_args(torch.bfloat16, tiles, _STEPS[torch.bfloat16], False, pdl)
        tf32 = make_cpp_args(torch.float32, tiles, _STEPS[torch.float32], True, pdl)
        wrappers.append((f"bf16_{tiles}", f"sglang::HopperSmallMGemm<{bf16}>::run"))
        wrappers.append((f"tf32_{tiles}", f"sglang::HopperSmallMGemm<{tf32}>::run"))
    return load_jit(
        "hopper_small_m_gemm",
        *make_cpp_args(pdl),
        cuda_files=["gemm/hopper_small_m_gemm.cuh"],
        cuda_wrappers=wrappers,
        extra_cuda_cflags=["-O3"],
    )


def small_m_gemm_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Hopper, bf16 or fp32, contiguous 16-byte aligned operands, and a bf16 weight
    in _SPLITK, or 2 <= M <= 32 (bf16: 16), N % 16 == 0, K >= 4N, N * K <= 4M,
    K % 1024 == 0, K <= 8192."""
    if not (x.is_cuda and x.dim() == 2 and w.dim() == 2 and x.dtype == w.dtype):
        return False
    cta_k = _CTA_K.get(x.dtype)
    m, k = x.shape
    n = w.shape[0]
    return (
        (
            _splitk_config(m, k, n, x.dtype) is not None
            or cta_k is not None
            and 2 <= m <= _MAX_M[x.dtype]
            and k % cta_k == 0
            and k // cta_k <= _MAX_SPLIT
            and n % 16 == 0
            and k >= _MIN_K_PER_N * n
            and n * k <= _MAX_WEIGHT_ELEMS
        )
        and w.shape[1] == k
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and x.device == w.device
        and _is_sm90()
    )


@cache_once
def _is_sm90() -> bool:
    arch = get_jit_cuda_arch()
    return arch.major == 9


def small_m_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y = x @ w.T for inputs accepted by :func:`small_m_gemm_eligible`."""
    if cfg := _splitk_config(*x.shape, w.shape[0], x.dtype):
        return _splitk_gemm(x, w, *cfg)
    out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    kind = "bf16" if x.dtype == torch.bfloat16 else "tf32"
    getattr(_module(), f"{kind}_{_tiles(x.shape[0])}")(x, w, out)
    return out


# Wider bf16 weights, measured on H200 against cuBLAS (cold weights, CUDA graphs): K
# split over TMA-fed tensor-core tiles (after the swap-AB split-K route of a
# muse_bf16_proj submission). Each split adds its fp32 partial sums into a zeroed
# workspace; the next PDL-launched kernel rounds them to bf16 once and re-zeroes it.
# (N, K): ((min M, max M, splits, BM or 0 to swap A and B, BN, BK, warps, stages), ...)
# Muse Spark TP8 qkv / pooler / unpooler shards, DFlash2 TP8 qkv / gate_up shards.
_SPLITK = {
    (2304, 8192): ((2, 32, 8, 0, 64, 128, 4, 3), (33, 64, 8, 64, 128, 64, 4, 4)),
    (512, 8192): ((9, 64, 16, 0, 64, 128, 4, 3), (65, 128, 16, 64, 64, 64, 4, 4)),
    (1024, 4096): (
        (9, 16, 16, 0, 64, 128, 4, 3),
        (17, 64, 8, 0, 64, 256, 4, 3),
        (65, 128, 8, 128, 64, 64, 4, 4),
    ),
    (1280, 8192): ((2, 32, 16, 0, 64, 128, 4, 3), (33, 64, 16, 64, 64, 64, 4, 4)),
    (7168, 8192): ((2, 16, 4, 0, 128, 128, 4, 3),),
}


def _splitk_config(m: int, k: int, n: int, dtype: torch.dtype):
    for lo, hi, *cfg in _SPLITK.get((n, k), ()) if dtype == torch.bfloat16 else ():
        if lo <= m <= hi:
            return cfg
    return None


@triton.jit
def _splitk_kernel(xd, wd, ws, M, N, KPS, BM: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr, SWAP: tl.constexpr):
    n0 = tl.program_id(0) * BN
    k0 = tl.program_id(1) * KPS
    m0 = tl.program_id(2) * BM
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    if SWAP:  # weight rows fill the MMA's 64-row side
        acc = tl.zeros((BN, BM), tl.float32)
        for k in tl.range(k0, k0 + KPS, BK):
            acc = tl.dot(wd.load([n0, k]), xd.load([m0, k]).T, acc)
        ptr = ws + rm[None, :] * N + rn[:, None]
        tl.atomic_add(ptr, acc, mask=(rm < M)[None, :], sem="relaxed")
    else:
        acc = tl.zeros((BM, BN), tl.float32)
        for k in tl.range(k0, k0 + KPS, BK):
            acc = tl.dot(xd.load([m0, k]), wd.load([n0, k]).T, acc)
        ptr = ws + rm[:, None] * N + rn[None, :]
        tl.atomic_add(ptr, acc, mask=(rm < M)[:, None], sem="relaxed")


@triton.jit
def _round_kernel(ws, y, size, BLOCK: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(ws + offs, mask=offs < size, cache_modifier=".cg")
    tl.store(y + offs, acc.to(tl.bfloat16), mask=offs < size)
    tl.store(ws + offs, tl.zeros_like(acc), mask=offs < size)


@cache_once
def _splitk_workspace(device: torch.device) -> torch.Tensor:
    size = max(row[1] * n for (n, _), rows in _SPLITK.items() for row in rows)
    return torch.zeros(size, dtype=torch.float32, device=device)


def _splitk_gemm(x: torch.Tensor, w: torch.Tensor, splits, bm, bn, bk, warps, stages):
    (m, k), n = x.shape, w.shape[0]
    swap, bm = not bm, bm or max(16, triton.next_power_of_2(m))
    ws = _splitk_workspace(x.device)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    xd = TensorDescriptor.from_tensor(x, [bm, bk])
    wd = TensorDescriptor.from_tensor(w, [bn, bk])
    pdl = is_arch_support_pdl()
    _splitk_kernel[(n // bn, splits, triton.cdiv(m, bm))](
        xd, wd, ws, m, n, k // splits, BM=bm, BN=bn, BK=bk, SWAP=swap,
        num_warps=warps, num_stages=stages, launch_pdl=pdl)
    _round_kernel[(triton.cdiv(m * n, 1024),)](
        ws, out, m * n, BLOCK=1024, num_warps=4, launch_pdl=pdl)
    return out
