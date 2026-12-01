"""Decode-sized BF16 projection GEMM in one launch on SM90, for shapes cuBLAS runs as split-K plus a reduce launch."""
from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import torch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.arch import is_sm90
from sglang.srt.utils import ceil_div
if TYPE_CHECKING:
    from tvm_ffi.module import Module
_max_tokens: dict[tuple[int, int], int] = {}
_WARPS = 4
_SPLITS = 8
_DEPTH = 3
_TILE_TOKENS = 8
_VECTOR_BYTES = 16
@cache_once
def _jit_module(tiles: int) -> Module:
    args = make_cpp_args(_WARPS, _SPLITS, tiles, _DEPTH, is_arch_support_pdl())
    return load_jit(
        "muse_spark_small_gemm",
        *args,
        cuda_files=["muse_spark/small_gemm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkSmallGemm<{args}>::run")],
    )
def register_small_gemm_shapes(max_tokens: dict[tuple[int, int], int]) -> None:
    """Register BF16 ``(N, K)`` shapes and token limits for ``small_gemm``."""
    _max_tokens.update(max_tokens)
def vector_aligned(*tensors: torch.Tensor) -> bool:
    """True when every tensor starts on a 16-byte boundary."""
    return all(t.data_ptr() % _VECTOR_BYTES == 0 for t in tensors)
def small_gemm_eligible(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor]
) -> bool:
    """True when ``F.linear(x, w, bias)`` is a BF16 GEMM of a shape and token count this kernel runs faster."""
    k = x.shape[-1]
    return (
        w.dim() == 2
        and 0 < x.numel() <= _max_tokens.get(tuple(w.shape), 0) * k
        and w.shape[1] == k
        and bias is None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
        and vector_aligned(x, w)
        and not w.requires_grad
        and x.device == w.device
        and not torch.compiler.is_compiling()
        and is_sm90()
    )
def small_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``F.linear(x, w)`` for bf16 ``x: [..., K]`` with at most the registered token count of rows and ``w: [N, K]``."""
    x2 = x.view(-1, x.shape[-1])
    out = torch.empty(x2.shape[0], w.shape[0], dtype=x.dtype, device=x.device)
    tiles = ceil_div(x2.shape[0], _TILE_TOKENS)
    _jit_module(tiles).run(x2, w, out)
    return out.view(*x.shape[:-1], w.shape[0])
