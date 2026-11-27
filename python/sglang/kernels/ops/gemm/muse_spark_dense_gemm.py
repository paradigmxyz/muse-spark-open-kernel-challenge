"""MuseSpark dense BF16 projections at verify token counts on Hopper (csrc/muse_spark/dense_gemm.cuh): cuBLAS's
arithmetic in another summation order; shapes and token counts not in ``_CONFIGS`` stay on ``bf16_gemm_dispatch``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# (N, K) -> [(max tokens, (MT, WN, WK, SPLIT, U)), ...], first match wins. One H200: only the TP8 pooler slice
# (512 x 8192) and unpooler slice (1024 x 4096) beat cuBLAS, at 8 and 16 tokens; qkv, o and full unpooler never.
_CONFIGS = {
    (512, 8192): [(8, (1, 1, 4, 8, 2)), (16, (1, 1, 2, 8, 2))],
    (1024, 4096): [(16, (1, 1, 4, 4, 2))],
}
_TOKEN_TILES = (1, 2, 4, 8, 16, 32)


def token_tiles(num_tokens: int) -> int:
    need = -(-num_tokens // 8)
    for nt in _TOKEN_TILES:
        if nt >= need:
            return nt
    raise ValueError(f"dense gemm takes at most {8 * _TOKEN_TILES[-1]} tokens")


def dense_config(n: int, k: int, num_tokens: int) -> Optional[Tuple[int, int, int, int, int]]:
    for max_tokens, cfg in _CONFIGS.get((n, k), ()):
        if num_tokens <= max_tokens:
            return cfg
    return None


@cache_once
def _jit_module(n: int, k: int, cfg: tuple, nt: int) -> Module:
    mt, wn, wk, split, unroll = cfg
    args = make_cpp_args(n, k, mt, wn, wk, split, nt, unroll, False)
    return load_jit(
        "muse_spark_dense_gemm",
        *args,
        cuda_files=["muse_spark/dense_gemm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkDenseGemm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def dense_gemm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether :func:`muse_spark_dense_gemm` takes ``x @ weight.T`` on this device (Hopper only)."""
    if x.dim() != 2 or weight.dim() != 2 or x.shape[0] == 0:
        return False
    n, k = weight.shape
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.shape[1] == k
        and dense_config(n, k, x.shape[0]) is not None
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and not weight.requires_grad
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def muse_spark_dense_gemm(
    x: torch.Tensor, weight: torch.Tensor, config: Optional[tuple] = None
) -> torch.Tensor:
    """``x [T, K] @ weight [N, K].T`` -> ``[T, N]`` bf16. ``config`` overrides the table (benchmarks)."""
    n, k = weight.shape
    num_tokens = x.shape[0]
    cfg = config or dense_config(n, k, num_tokens)
    out = torch.empty((num_tokens, n), dtype=x.dtype, device=x.device)
    _jit_module(n, k, tuple(cfg), token_tiles(num_tokens)).run(x, weight, out)
    return out


def dense_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` without bias: the JIT kernel where supported, else ``bf16_gemm_dispatch``."""
    if dense_gemm_supported(x, weight):
        return muse_spark_dense_gemm(x, weight)
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    return bf16_gemm_dispatch(x, weight, None)
