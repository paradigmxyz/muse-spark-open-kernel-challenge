from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_fused_fp8_qkv_kv_cache_module(dtype: torch.dtype, use_pdl: bool) -> Module:
    args = make_cpp_args(dtype, use_pdl)
    return load_jit(
        "fused_fp8_qkv_kv_cache",
        *args,
        cuda_files=["attention/fused_fp8_qkv_kv_cache.cuh"],
        cuda_wrappers=[("fused_fp8_qkv_kv_cache", f"FusedFp8QkvKvCache<{args}>::run")],
    )


_ONE_SCALE_CACHE: dict[torch.device, torch.Tensor] = {}


def _scale_to_f32(scale: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    if scale is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return torch.ones(1, dtype=torch.float32, device=device)
        cached = _ONE_SCALE_CACHE.get(device)
        if cached is None:
            cached = torch.ones(1, dtype=torch.float32, device=device)
            _ONE_SCALE_CACHE[device] = cached
        return cached
    return scale.to(torch.float32).reshape(1)


def _as_2d_row_strided(
    t: torch.Tensor, num_rows: int, row_dim: int
) -> torch.Tensor:
    if t.ndim == 2 and t.shape == (num_rows, row_dim) and t.stride(1) == 1:
        return t
    if (
        t.ndim == 3
        and t.shape[0] == num_rows
        and t.shape[1] * t.shape[2] == row_dim
        and t.stride(2) == 1
        and t.stride(1) == t.shape[2]
    ):
        return t.as_strided((num_rows, row_dim), (t.stride(0), 1), t.storage_offset())
    return t.reshape(num_rows, row_dim)


def fused_fp8_qkv_kv_cache(
    q: torch.Tensor | None,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor | None:
    """Fused FP8 quant of K/V (+ optional Q) + paged KV-cache write."""
    if k.dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {k.dtype}. Supported: bfloat16, float16")

    num_tokens = k.shape[0]
    kv_dim = k.numel() // num_tokens
    k2 = _as_2d_row_strided(k, num_tokens, kv_dim)
    v2 = _as_2d_row_strided(v, num_tokens, kv_dim)

    k_cache2 = _as_2d_row_strided(k_cache, k_cache.shape[0], kv_dim)
    v_cache2 = _as_2d_row_strided(v_cache, v_cache.shape[0], kv_dim)

    ks = _scale_to_f32(k_scale, k.device)
    vs = _scale_to_f32(v_scale, k.device)

    q2 = None
    q_out = None
    if q is not None:
        q_dim = q.numel() // num_tokens
        q2 = _as_2d_row_strided(q, num_tokens, q_dim)
        q_out = torch.empty((num_tokens, q_dim), dtype=torch.float8_e4m3fn, device=q.device)

    module = _jit_fused_fp8_qkv_kv_cache_module(k.dtype, is_arch_support_pdl())
    module.fused_fp8_qkv_kv_cache(
        q2, k2, v2, q_out, k_cache2, v_cache2, cache_loc, ks, vs
    )
    return q_out
