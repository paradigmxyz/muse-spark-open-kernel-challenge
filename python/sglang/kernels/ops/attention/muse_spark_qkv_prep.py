# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

"""Entry points of qkv_prep.cuh (one-launch Q/K RMS norm, RoPE, FP8 Q and FP8 K/V store on SM90, head dim 64) and the
checks that decide when a call can use it; callers keep the Triton store otherwise. The kernel keeps the Triton path's
operands and rounding points and sums the norm's squares in another FP32 order."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "muse_spark_qkv_prep",
        cuda_files=["muse_spark/qkv_prep.cuh"],
        cuda_wrappers=[("run", "sglang::QKVPrep::run")],
    )


def qkv_prep(qkv, num_q_heads, num_kv_heads, eps, positions, cos_sin_cache, kv_store):
    """RMS-norm (+ RoPE) Q and K: FP8 Q out, K out, K/V stored as FP8 at kv_store."""
    tokens = qkv.shape[0]
    q = qkv.new_empty((tokens, num_q_heads * 64), dtype=torch.float8_e4m3fn)
    k = qkv.new_empty((tokens, num_kv_heads * 64))
    _module().run(
        qkv,
        q,
        k,
        qkv,
        positions,
        cos_sin_cache,
        *kv_store,
        num_q_heads,
        num_kv_heads,
        eps,
        True,
    )
    return q, k


def fp8_kv_store(k, v, kv_store) -> bool:
    if not kv_store_supported(k, v, kv_store):
        return False
    heads = k.shape[-2]
    k = k.view(k.shape[0], -1)
    _module().run(
        k, k, k, v.view(v.shape[0], -1), None, None, *kv_store, 1, heads, 0.0, False
    )
    return True


def prefer_qkv_prep_store(
    qkv, kv_store, num_q_heads, num_kv_heads, positions, cos_sin_cache
):
    heads = num_q_heads + 2 * num_kv_heads
    if not qkv.is_cuda or qkv.dim() != 2 or qkv.shape[1] < heads * 64:
        return False
    tokens = qkv.shape[0]
    multiprocessors = torch.cuda.get_device_properties(qkv.device).multi_processor_count
    # At 20 heads on H200, Triton/CUDA took 1.87/1.92 us at 192 tokens and 2.10/1.98 at 256.
    # The stores sum squares in different FP32 orders.
    if tokens * heads < 16 * multiprocessors or not qkv_rows_supported(
        tokens, heads, qkv.stride(0)
    ):
        return False
    if positions is not None and not (
        positions.dtype == torch.int64
        and positions.is_contiguous()
        and positions.shape == qkv.shape[:1]
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[-1] == 64
    ):
        return False
    return kv_store_supported(qkv, qkv, kv_store)


def kv_store_supported(k, v, buffers):
    if buffers is None:
        return False
    kc, vc, loc = buffers
    if k.ndim == 3 and not (
        k.shape[1:] == v.shape[1:] == kc.shape[1:]
        and k.stride()[1:] == v.stride()[1:] == (64, 1)
    ):
        return False
    return (
        k.dtype == v.dtype == torch.bfloat16
        and k.stride(-1) == v.stride(-1) == 1
        and k.stride(0) % 2 == v.stride(0) % 2 == 0
        and k.storage_offset() % 2 == v.storage_offset() % 2 == 0
        and kc.dtype == vc.dtype == torch.float8_e4m3fn
        and kc.ndim == vc.ndim == 3
        and kc.shape == vc.shape
        and kc.shape[-1] == 64
        and kc.stride()[1:] == vc.stride()[1:] == (64, 1)
        and kc.stride(0) % 2 == vc.stride(0) % 2 == 0
        and kc.storage_offset() % 2 == vc.storage_offset() % 2 == 0
        and loc.ndim == 1
        and loc.is_contiguous()
        and loc.dtype in (torch.int32, torch.int64)
    )


def qkv_rows_supported(num_tokens: int, num_heads: int, row_stride: int = 1) -> bool:
    return (
        num_heads > 0
        and row_stride > 0
        and 0
        <= num_tokens
        <= (torch.iinfo(torch.int32).max - 31) // max(num_heads, row_stride)
    )
