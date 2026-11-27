from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_jit_cuda_arch,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Hopper small-batch bf16 GEMM (see csrc/gemm/hopper_bf16_small_gemm.cuh).
# A decode or verify step multiplies a few tokens by a large weight, which is a
# weight-streaming workload: cuBLAS pads the tokens to its tile, reads the weight
# at about 3.2 TB/s on H200 where this kernel reaches about 4.0, and holds every SM
# while it does, so a kernel on another stream waits for it. Measured on H200
# inside a Muse Spark decoder layer: the MoE pooler [4096, 8192] next to its router
# 5-6 us of a 183 us layer at 8 tokens and 2-4 us at 16 and 24 tokens (at 32 tokens
# the fourth MMA per weight fragment makes it slower than cuBLAS); the unpooler's
# per-rank slice [1024, 4096] 2.5 us at 8 tokens.

_TOKENS_PER_SET = 8  # tokens per tensor-core MMA
_MAX_TOKEN_SETS = 3
_UNROLL = 1  # 64-column steps whose loads are issued together
_MIN_WEIGHT_BYTES = 8 << 20  # smaller weights are not a stream worth a kernel of its own
_WARPS_PER_SM = 16  # weight streams in flight per SM, over all CTAs
_MAX_WARPS = 32
_WARPS_MULTI_SET = 8  # most K ranges per CTA with two or three token sets
_BLOCK_UNROLL = 2  # _UNROLL for a row block: its few streams are bound by their round trips


@cache_once
def _warps(n: int, k: int) -> int:
    """K ranges of a CTA, one warp each: a power of two that puts about _WARPS_PER_SM
    streams on every SM (a CTA owns 16 rows), in whole 64-column steps."""
    num_sm = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    warps = 2
    while (
        warps * 2 <= _MAX_WARPS
        and warps * 2 * (n // 16) <= _WARPS_PER_SM * num_sm
        and k % (warps * 2 * 64 * _UNROLL) == 0
    ):
        warps *= 2
    return warps


@cache_once
def _jit_module(n: int, k: int, token_sets: int, warps: int, unroll: int = _UNROLL) -> Module:
    args = make_cpp_args(n, k, token_sets, warps, unroll)
    return load_jit(
        "hopper_bf16_small_gemm",
        *args,
        cuda_files=["gemm/hopper_bf16_small_gemm.cuh"],
        cuda_wrappers=[("run", f"HopperBf16SmallGemmKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _is_sm90() -> bool:
    return (
        torch.cuda.is_available()
        and not is_hip_runtime()
        and get_jit_cuda_arch().major == 9
    )


def use_hopper_bf16_small_gemm(m: int, n: int, k: int) -> bool:
    if not (
        1 <= m <= _MAX_TOKEN_SETS * _TOKENS_PER_SET
        and n % 16 == 0
        and k % (2 * 64 * _UNROLL) == 0
        and n * k * 2 >= _MIN_WEIGHT_BYTES
        and _is_sm90()
    ):
        return False
    return m <= _TOKENS_PER_SET or _warps(n, k) <= _WARPS_MULTI_SET


def hopper_bf16_small_gemm(
    x: torch.Tensor, w: torch.Tensor, whole_rows: Optional[int] = None
) -> Optional[torch.Tensor]:
    """``x[M, K] @ w[N, K]^T`` in bf16 with FP32 accumulation for a small batch against
    a large weight on Hopper, or None where this kernel does not apply (the caller then
    takes its usual GEMM). ``whole_rows``: ``w`` is a row block of a weight of that many
    rows; the sums run over the K ranges of the GEMM against the whole weight, in the
    same order: the bits that GEMM has in the block's columns.
    """
    if not (
        x.dim() == 2
        and x.dtype == w.dtype == torch.bfloat16
        and use_hopper_bf16_small_gemm(x.shape[0], whole_rows or w.shape[0], w.shape[1])
        and w.shape[0] % 16 == 0
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    ):
        return None
    out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    token_sets = -(-x.shape[0] // _TOKENS_PER_SET)
    n, k = w.shape
    if whole_rows is None:
        _jit_module(n, k, token_sets, _warps(n, k)).run(x, w, out)
        return out
    # The same K ranges; loads of more steps issued together do not reorder the sums.
    warps, unroll = _warps(whole_rows, k), _BLOCK_UNROLL
    while k % (warps * 64 * unroll):
        unroll //= 2
    _jit_module(n, k, token_sets, warps, unroll).run(x, w, out)
    return out
