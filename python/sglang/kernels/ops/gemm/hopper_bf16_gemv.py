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

# Hopper single-token bf16 GEMV (see csrc/gemm/hopper_bf16_gemv.cuh).
# Decode at bs=1 is a pure weight-streaming workload; cuBLAS leaves 5-15%
# DRAM bandwidth on the table for the mid-sized per-layer weights of dense
# hybrid models (measured on H200: 3.2-3.9 TB/s vs a 4.3 TB/s copy ceiling).
# One warp computes a few consecutive rows, the activation vector lives in
# shared memory, and weights are streamed with evict-first loads.

_MAX_K = 17408  # static smem limit (K * 2 bytes <= 48KB) with margin
_MAX_N = 65536  # very large N (lm_head) is already at the bandwidth ceiling


def _is_sm12x() -> bool:
    from sglang.kernels.jit.utils import get_jit_cuda_arch

    return get_jit_cuda_arch().major >= 12


def _config(n: int) -> tuple[int, int, int]:
    """(rows_per_warp, k_unroll, num_warps) tuned on H200 (SM90) and
    DRAM-cold on RTX PRO 6000 (SM120), where kUnroll must stay 1 so the
    in-loop k < K guard also serves K % 512 != 0 shapes."""
    if _is_sm12x():
        return (1, 1, 8)
    if n >= 8192:
        return (2, 2, 8)
    return (1, 2, 8)


@cache_once
def _jit_hopper_bf16_gemv_module(n: int, k: int) -> Module:
    rows, unroll, warps = _config(n)
    args = make_cpp_args(n, k, rows, unroll, warps, is_arch_support_pdl())
    return load_jit(
        "hopper_bf16_gemv",
        *args,
        cuda_files=["gemm/hopper_bf16_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::HopperBf16GemvKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def use_hopper_bf16_gemv(m: int, n: int, k: int) -> bool:
    if _is_sm12x():
        # SM12x: kUnroll==1 needs only 16B-aligned K (128 for margin);
        # 12288 <= N < 32768 stays on cuBLAS, which already saturates DRAM there.
        if not (
            m == 1
            and k % 128 == 0
            and 512 <= k <= _MAX_K
            and n % 8 == 0
            and 64 <= n <= 140000
        ):
            return False
        return n < 12288 or n >= 32768
    if not (
        m == 1
        and k % 512 == 0
        and 512 <= k <= _MAX_K
        and n % 8 == 0
        and 64 <= n <= _MAX_N
    ):
        return False
    # At K=5120, N=64..512 ran 7-10% slower than cuBLAS on H200;
    # 64x512, 2048x4096 and 2048x17408 ran faster, 1024x4096 tied.
    if k == 5120 and n <= 512:
        return False
    # cuBLAS already runs at ~3.9 TB/s for mid-large N around 16K; the wins
    # concentrate where its tiling underutilizes DRAM (small/odd N) and very
    # wide N. Measured on H200 against cuBLAS 12.x.
    return n < 12288 or n >= 32768


def hopper_bf16_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y[1, N] = x[1, K] @ w[N, K]^T, all bf16, fp32 accumulation.

    x and w must be contiguous with 16-byte-aligned data pointers.
    """
    out = torch.empty((1, w.shape[0]), dtype=x.dtype, device=x.device)
    module = _jit_hopper_bf16_gemv_module(w.shape[0], w.shape[1])
    module.run(x, w, out)
    return out


import functools

from sglang.kernels.jit.utils import parallel_compile
from sglang.srt.utils import get_device_core_count

# Hopper decode-sized bf16 GEMM (see csrc/gemm/hopper_bf16_gemv.cuh), up to 16 rows.
DECODE_GEMM_MAX_M = 16


@cache_once
def _is_sm90(device_index):
    return torch.version.hip is None and torch.cuda.get_device_capability(
        device_index
    ) == (9, 0)


def _decode_gemm_config(
    m, n, k
):
    """(row_tiles, token_tiles, warps, k_slices, depth) for ``[m, k] @ [n, k]^T``
    with m <= 16, or None.

    A CTA owns row_tiles * 16 weight rows and token_tiles 8-token tiles; its warps
    interleave along K in steps of k_slices 32-wide slices. With under 100 CTAs
    (an H200 has 132 SMs) each CTA runs 32 warps (16 for two token tiles,
    whose partial sums take twice the shared memory) to pull an SM's share of DRAM
    bandwidth; otherwise 16 warps for one token tile and 8 for two, which leaves
    room on each SM for kernels running beside the GEMM (the MoE router on its side
    stream). Short K halves the warps (down to 4) until each streams at least two
    steps; up to 8 warps keep two steps in flight (depth 2)."""
    if not 1 <= m <= DECODE_GEMM_MAX_M or n % 16:
        return None
    token_tiles = (m + 7) // 8
    row_tiles = 2 if n >= 2048 and n % 32 == 0 else 1
    k_slices = 2
    ctas = n // (16 * row_tiles)
    # A grid of up to one CTA per SM also takes 32 warps at 3 to 8 rows, where their
    # reads gain more than the kernels beside them lose (measured on H200).
    if ctas < 100 or (3 <= m <= 8 and ctas <= get_device_core_count()):
        warps = 32 // token_tiles
    else:
        warps = 16 // token_tiles
    while warps > 4 and k < 2 * warps * 32 * k_slices:
        warps //= 2
    if k % (warps * 32 * k_slices):
        return None
    depth = 2 if warps <= 8 else 1
    return row_tiles, token_tiles, warps, k_slices, depth


@cache_once
def _jit_hopper_bf16_decode_gemm_module(
    row_tiles, token_tiles, warps, slices, depth
):
    args = make_cpp_args(
        row_tiles, token_tiles, warps, slices, depth, is_arch_support_pdl()
    )
    return load_jit(
        "hopper_bf16_decode_gemm",
        *args,
        cuda_files=["gemm/hopper_bf16_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::HopperBf16DecodeGemmKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_decode_gemm_modules(n, k):
    """Build the module of every row count for ``[n, k]`` weights when the first
    is used: a server's graph captures do not run every row count (a one-token
    prefill runs eagerly, on one row), and a build must not land in a request."""
    configs = {_decode_gemm_config(m, n, k) for m in range(1, DECODE_GEMM_MAX_M + 1)}
    parallel_compile(
        functools.partial(_jit_hopper_bf16_decode_gemm_module, *config)
        for config in configs - {None}
    )


def can_use_hopper_bf16_decode_gemm(x, w):
    """Whether :func:`hopper_bf16_decode_gemm` serves ``x @ w.T`` (2D ``x``, Hopper only)."""
    return (
        x.dim() == 2
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.is_cuda
        and w.dim() == 2
        and x.shape[1] == w.shape[1]
        and w.is_contiguous()
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and not (x.requires_grad or w.requires_grad)
        and not torch.compiler.is_compiling()
        and _is_sm90(
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
        and _decode_gemm_config(x.shape[0], w.shape[0], w.shape[1]) is not None
    )


def hopper_bf16_decode_gemm(x, w):
    """y[M, N] = x[M, K] @ w[N, K]^T for M <= 16, all bf16, fp32 accumulation.

    Call :func:`can_use_hopper_bf16_decode_gemm` first."""
    out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    _jit_decode_gemm_modules(w.shape[0], w.shape[1])
    config = _decode_gemm_config(x.shape[0], w.shape[0], w.shape[1])
    _jit_hopper_bf16_decode_gemm_module(*config).run(x, w, out)
    return out
