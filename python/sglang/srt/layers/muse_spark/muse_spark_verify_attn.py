# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file. VA2 (Nov 13): passes the cache's row
# count to the kernel; returns None for a q, cache or out pointer the kernel's loads and stores need aligned and is not.
from __future__ import annotations
import logging
import math
from typing import Optional
import torch
_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int va_init();
int64_t va_ws_bytes(int G, int maxb);
int va_run(int64_t q, int64_t k, int64_t v, int64_t pt, int64_t lens, int64_t ws, int64_t out, int64_t pt_stride,
           int B, int G, int charge, int max_len, int maxb, int rows, int window, double scl, int64_t stream_);
"""
_FUNCTIONS = ["va_init", "va_ws_bytes", "va_run"]
MAX_B = 64
CHARGE = 128
def _ctas(B: int, sliding: bool, grid_: int, sms: int) -> int:
    if sliding:
        return max(1, min(grid_, sms // 4 if B == 1 else sms // 2 if B == 2 else sms))
    return max(1, min(grid_, sms if B == 1 else grid_))
_EXT = None
_GRID = {}
_WS = {}
logger = logging.getLogger(__name__)
_LOG2E = 1.0 / math.log(2.0)
_FALLBACK = set()
def _none(reason: str) -> None:
    if reason not in _FALLBACK:
        _FALLBACK.add(reason)
        logger.warning("Muse verify attention: FA3 serves this call: %s", reason)
    return None
def extension():
    global _EXT
    if _EXT is None:
        from sglang.srt.layers.muse_spark.muse_spark_jit import load_cuda
        _EXT = load_cuda("muse_spark_verify_attn", "muse_spark_verify_attn.cu", _CPP, _FUNCTIONS, std="c++17")
    return _EXT
def _device_index(device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()
def grid(device) -> int:
    key = _device_index(device)
    g = _GRID.get(key)
    if g is None:
        with torch.cuda.device(device):
            g = extension().va_init()
        if g <= 0:
            raise RuntimeError("Muse verify attention: no CTA fits on this GPU (%d)" % g)
        _GRID[key] = g
    return g
_SMS = {}
def _sms(device) -> int:
    i = _device_index(device)
    n = _SMS.get(i)
    if n is None:
        n = _SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return n
def prepare(device) -> Optional[torch.Tensor]:
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return None
    key = _device_index(device)
    ws = _WS.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        g = grid(device)
        ws = torch.empty(extension().va_ws_bytes(g, MAX_B), dtype=torch.uint8, device=device)
        _WS[key] = ws
    return ws
def _rows_ok(cache: torch.Tensor) -> bool:
    if cache.dtype not in (torch.float8_e4m3fn, torch.uint8) or cache.dim() not in (3, 4):
        return False
    if tuple(cache.shape[-2:]) != (2, 64) or cache.stride(-1) != 1 or cache.stride(-2) != 64:
        return False
    if cache.dim() == 4 and cache.shape[1] != 1:
        return False
    return cache.stride(0) == 128
def verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
    window_left: int = -1,
) -> Optional[torch.Tensor]:
    if q.dtype != torch.float8_e4m3fn or q.dim() != 3 or tuple(q.shape[1:]) != (16, 64) or not q.is_contiguous():
        return _none('q is not a contiguous E4M3 [rows, 16, 64]')
    rows = q.shape[0]
    if rows % 8:
        return _none('query rows are not a multiple of 8')
    B = rows // 8
    if B < 1 or B > MAX_B:
        return _none('request count out of range')
    if not (_rows_ok(k_cache) and _rows_ok(v_cache)):
        return _none('a KV cache is not E4M3 rows of 128 bytes')
    if q.data_ptr() % 4 or k_cache.data_ptr() % 16 or v_cache.data_ptr() % 16:
        return _none('q, K or V pointer is misaligned')
    if page_table.dtype != torch.int32 or page_table.dim() != 2 or page_table.stride(1) != 1 or page_table.shape[0] < B:
        return _none('page table is not int32 [B, width] with unit stride')
    if page_table.data_ptr() % 4:
        return _none('page table pointer is misaligned')
    if cache_seqlens.dtype != torch.int32 or cache_seqlens.dim() != 1 or cache_seqlens.shape[0] != B:
        return _none('cache_seqlens is not int32 [B]')
    if not cache_seqlens.is_contiguous():
        return _none('cache_seqlens is not contiguous')
    dev = q.device
    if any(t.device != dev for t in (k_cache, v_cache, page_table, cache_seqlens)):
        return _none('tensors are on different devices')
    ws = prepare(dev)
    if ws is None:
        return _none('no workspace (not SM90, or the first call came inside a graph capture)')
    if out is None:
        out = torch.empty(rows, 16, 64, dtype=torch.bfloat16, device=dev)
    elif out.dtype != torch.bfloat16 or tuple(out.shape) != (rows, 16, 64) or not out.is_contiguous() or out.data_ptr() % 8:
        return _none('out is not a contiguous BF16 [rows, 16, 64] at an 8-byte aligned address')
    width = page_table.shape[1]
    window_left = int(window_left)
    sliding = window_left >= 0
    keys = min(width, window_left + 8) if sliding else width
    G = _ctas(B, sliding, grid(dev), _sms(dev))
    if G * B * (keys + CHARGE) >= 1 << 32:
        return _none("the split's products overflow 32 bits")
    rc = extension().va_run(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(), cache_seqlens.data_ptr(),
        ws.data_ptr(), out.data_ptr(), page_table.stride(0), B, G, CHARGE, width, MAX_B, int(k_cache.shape[0]), window_left,
        float(softmax_scale) * _LOG2E, torch.cuda.current_stream(dev).cuda_stream)
    if rc != 0:
        raise RuntimeError("Muse verify attention: launch failed (%d)" % rc)
    return out
