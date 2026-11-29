"""CUDA JIT wrapper for fused QK RMSNorm + Interleaved RoPE + FP8/BF16 KV Store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def precompile_qknorm_rope_fp8_kernels() -> None:
    for has_rope in (True, False):
        _jit_qknorm_module(has_rope, True, True, True)
        _jit_qknorm_module(has_rope, False, False, True)
        _jit_qknorm_module(has_rope, False, False, False)


@cache_once
def _jit_qknorm_module(
    has_rope: bool, has_kv_store: bool, fp8_kv_store: bool, fp8_q_out: bool
) -> Module:
    args = make_cpp_args(
        has_rope, has_kv_store, fp8_kv_store, fp8_q_out, is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_qknorm_rope_fp8kv",
        *args,
        cuda_files=["muse_spark/qknorm_rope_fp8kv.cuh"],
        cuda_wrappers=[("run", f"sglang::MuseSparkQkNormRopeFp8<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def fused_qknorm_rope_kv_jit(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    need_k_out: bool = True,
    fp8_q_out: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run C++20 subwarp QKNorm + RoPE + optional KV store (`head_dim == 64`)."""
    num_tokens = qkv.shape[0]
    has_rope = positions is not None and cos_sin_cache is not None
    has_kv = kv_store is not None
    if has_kv and kv_store[0].dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"Unsupported KV cache dtype: {kv_store[0].dtype}")
    fp8_kv = has_kv and kv_store[0].dtype == torch.float8_e4m3fn
    q_is_fp8 = fp8_kv or bool(fp8_q_out)
    out_dtype = torch.float8_e4m3fn if q_is_fp8 else qkv.dtype

    q_out = torch.empty((num_tokens, num_q_heads * 64), dtype=out_dtype, device=qkv.device)
    k_out = torch.empty((num_tokens, num_kv_heads * 64), dtype=qkv.dtype, device=qkv.device) if need_k_out else None
    if num_tokens == 0:
        return q_out, k_out
    k_cache, v_cache, cache_loc = kv_store if has_kv else (None, None, None)
    mod = _jit_qknorm_module(has_rope, has_kv, fp8_kv, q_is_fp8)
    q_view, k_view = (q_out.view(torch.uint8) if q_is_fp8 else q_out), k_out
    kc_view = None if k_cache is None else (k_cache.view(torch.uint8) if fp8_kv else k_cache)
    vc_view = None if v_cache is None else (v_cache.view(torch.uint8) if fp8_kv else v_cache)
    mod.run(
        qkv,
        q_view,
        k_view,
        positions.reshape(-1).contiguous() if has_rope else None,
        cos_sin_cache.contiguous() if has_rope else None,
        kc_view,
        vc_view,
        cache_loc.reshape(-1).contiguous() if has_kv and cache_loc is not None else None,
        num_q_heads,
        num_kv_heads,
        float(eps),
    )
    return q_out, k_out
