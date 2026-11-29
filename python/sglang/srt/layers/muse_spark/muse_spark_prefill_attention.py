"""Prefill attention of Muse Spark's attention layers on Hopper, with FA3's arithmetic.

``FlashAttentionBackend.forward_extend`` passes the causal calls it would make
to FA3 here. The kernel (``kernels/jit/csrc/attention/
muse_spark_prefill_attention.cu``) runs FA3's tiles, block order and operations
on K and V^T blocks gathered from the paged cache, so its output is FA3's.
Anything outside ``applies`` goes to FA3.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

import torch

MIN_TOKENS = 2304
MAX_BATCH = 4

_KERNEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "kernels/jit/csrc/attention/muse_spark_prefill_attention.cu"
)
_CPP_DECL = (
    "void muse_prefill_attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,"
    " torch::Tensor page_table, torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q,"
    " torch::Tensor out, int64_t win, double scale_log2);"
)
_module = None
_module_lock = threading.Lock()


def _load_module():
    global _module
    with _module_lock:
        if _module is None:
            from torch.utils.cpp_extension import load_inline

            _module = load_inline(
                name="sglang_muse_spark_prefill_attention",
                cpp_sources=_CPP_DECL,
                cuda_sources=_KERNEL_PATH.read_text(),
                functions=["muse_prefill_attention"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                verbose=False,
            )
    return _module


def _sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def prepare_layer(m) -> None:
    """Build the kernel at model construction (attention layers of this shape)."""
    if (m.num_heads, m.num_kv_heads, m.head_dim) == (16, 2, 64) and _sm90():
        _load_module()


def applies(backend, layer, q, key_cache, page_table, causal, window_size, kwargs) -> bool:
    """SM90, FP8 E4M3 query and cache without descales, page size 1, 16 query / 2 KV
    heads of dim 64, causal (window (w, 0) or none) without softcap, sinks or LSE, FA3 choosing
    its split count (one at these sizes), >= MIN_TOKENS queries of <= MAX_BATCH requests."""
    return (
        causal
        and (tuple(window_size) == (-1, -1) or (window_size[0] > 0 and window_size[1] == 0))
        and not kwargs
        and not layer.logit_cap
        and backend.num_splits == 0
        and q.dtype == torch.float8_e4m3fn
        and q.shape[0] >= MIN_TOKENS
        and (layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, layer.v_head_dim) == (16, 2, 64, 64)
        and key_cache.dtype == torch.float8_e4m3fn
        and tuple(key_cache.shape[1:]) == (1, 2, 64)
        and key_cache.is_contiguous()
        and page_table.dtype == torch.int32
        and page_table.shape[0] <= MAX_BATCH
        and _sm90()
    )


def run(q, key_cache, value_cache, page_table, cache_seqlens, cu_seqlens_q, softmax_scale, out=None, window=-1):
    """What ``flash_attn_with_kvcache`` (FA3) returns for these arguments and
    ``window_size=(window, 0)``: [tokens, 16, 64] BF16."""
    q = q.contiguous().view(-1, 16, 64)
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    # FA3 drops a window that reaches past the page table width
    win = window if 0 < window < page_table.shape[1] - 1 else 0
    # FA3's softmax_scale_log2: the FP32 scale times log2(e), rounded to FP32 in the kernel
    scale_log2 = torch.tensor(softmax_scale, dtype=torch.float32).item() * math.log2(math.e)
    _load_module().muse_prefill_attention(
        q, key_cache.view(-1, 128), value_cache.view(-1, 128), page_table.contiguous(),
        cache_seqlens, cu_seqlens_q, out, win, scale_log2,
    )
    return out
