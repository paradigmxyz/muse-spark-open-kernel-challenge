# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""Materialize long paged FP8 prefills for FA3's contiguous TMA reader."""
import torch
import triton
import triton.language as tl

from sglang.srt.model_executor.forward_batch_info import ForwardMode


@triton.jit
def _copy_pages(K, V, T, L, DK, DV, CAP: tl.constexpr, TS: tl.constexpr,
                NP: tl.constexpr, BLOCK: tl.constexpr):
    b, page = tl.program_id(0), tl.program_id(1)
    offset = tl.arange(0, BLOCK)
    logical = page * 128 + offset // 128
    physical = tl.load(T + b * TS + page)
    live = tl.load(L + b)
    valid = (physical >= 0) & (physical < NP) & (logical < live)
    source = physical.to(tl.int64) * BLOCK + offset
    target = (b * CAP + page * 128) * 128 + offset
    tl.store(DK + target, tl.load(K + source, valid, other=0))
    tl.store(DV + target, tl.load(V + source, valid, other=0))


def maybe_contiguous(backend, batch, layer, q, k, v, table, lengths, max_q,
                     window, causal, extra):
    """Return unchanged inputs unless a bounded long-prefill copy is useful."""
    original = (k, v, table)
    if (
        torch.is_grad_enabled() or torch.compiler.is_compiling()
        or batch.forward_mode is not ForwardMode.EXTEND
        or not 4096 <= max_q <= q.shape[0] <= 16384
        or window != (-1, -1) or not causal or extra
        or backend.fa_impl_ver != 3 or backend.num_splits != 0
        or backend.use_mla or backend.kv_cache_is_mxfp8
        or backend.kv_cache_dtype_str == "auto"
        or layer.is_cross_attention or layer.logit_cap != 0
        or (layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim,
            layer.v_head_dim) != (16, 2, 64, 64)
        or not q.is_cuda or q.dtype != torch.float8_e4m3fn
        or k.ndim != 4 or k.shape[1:] != (128, 2, 64) or v.shape != k.shape
        or not k.is_contiguous() or not v.is_contiguous()
        or k.dtype != q.dtype or v.dtype != q.dtype
        or k.device != q.device or v.device != q.device
        or table is None or table.ndim != 2 or table.stride(1) != 1
        or table.dtype != torch.int32 or table.device != q.device
        or lengths.shape != (table.shape[0],) or not lengths.is_contiguous()
        or lengths.dtype != torch.int32 or lengths.device != q.device
    ):
        return original
    props = torch.cuda.get_device_properties(q.device)
    if (props.major, props.minor) != (9, 0) or "H200" not in props.name:
        return original
    rows, pages = table.shape
    capacity = pages * 128
    if not rows or not pages or rows * capacity * 256 > 64 * 1024**2:
        return original
    # Allocation belongs to this invocation, not a stream-keyed scratch cache.
    # PyTorch's allocator owns capture lifetimes and same-stream deallocation;
    # independent calls/captures never borrow a persistent staging pair.
    dk = torch.empty((rows, capacity, 2, 64), device=k.device, dtype=k.dtype)
    dv = torch.empty_like(dk)
    # Byte views preserve FP8 payloads; lengths and tables are read on every
    # replay, after the caller's unchanged public cache read/HiCache wait.
    _copy_pages[(rows, pages)](
        k.view(torch.uint8), v.view(torch.uint8), table, lengths,
        dk.view(torch.uint8), dv.view(torch.uint8), capacity, table.stride(0),
        k.shape[0], 16384, num_warps=8,
    )
    return dk, dv, None
