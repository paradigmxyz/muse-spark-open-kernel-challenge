# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# From the NOTICE file of https://github.com/alygg77/okc-muse-spark-kernels:
# Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77
# Copyright 2026 alygg77
# This repository is licensed under the Apache License, Version 2.0 (see LICENSE).
# This product includes work from the following projects. Their notices are kept in the
# headers of the kernel files that use them.
# 1. vjeux/okc-2026 - https://github.com/vjeux/okc-2026 (commit f35a41e)
# Copyright vjeux. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file, the loader of muse_spark_prefill_attn.cu.
"""Causal prefill attention of Muse Spark's full layers on SM90 over an E4M3 paged cache; None when it does not serve a call (FA3 does)."""
from __future__ import annotations
import logging
import math
import torch
logger = logging.getLogger(__name__)
MIN_Q = 64
MIN_CTAS = 128
MAX_STAGE = 256 << 20
_EXT, _OK, _SEEN = [], {}, set()
def _none(why):
    if why not in _SEEN:
        logger.warning("Muse prefill attention: FA3 serves this call: %s", why)
    _SEEN.add(why)
def extension():
    if not _EXT:
        from sglang.srt.layers.muse_spark.muse_spark_jit import load_cuda
        _EXT.append(load_cuda(
            "muse_spark_prefill_attn", "muse_spark_prefill_attn.cu",
            "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint pa_init();\nint pa_run(int64_t, int64_t, int64_t, int64_t, int64_t, int, "
            "int64_t, int64_t, int64_t, int64_t, int64_t, int, int, int, double, int64_t);",
            ["pa_init", "pa_run"], std="c++17"))
    return _EXT[0]
def prepare(device):
    i = torch.device(device).index
    i = torch.cuda.current_device() if i is None else i
    if i not in _OK and not torch.cuda.is_current_stream_capturing():
        rc = "not SM90"
        if torch.cuda.get_device_capability(i) == (9, 0):
            try:
                with torch.cuda.device(i):
                    rc = extension().pa_init()
            except Exception as e:
                rc = repr(e)[-1500:]
        if rc == 0:
            logger.info("Muse prefill attention: kernel ready")
        else:
            logger.warning("Muse prefill attention: FA3 serves every call: %s", rc)
        _OK[i] = rc == 0
    return _OK.get(i, False)
def _rows_ok(c):  # E4M3 [pages, page_size, 2, 64] of back-to-back 128-byte rows
    return (c.dtype in (torch.float8_e4m3fn, torch.uint8) and c.dim() == 4 and tuple(c.shape[2:]) == (2, 64)
            and c.stride() == (128 * c.shape[1], 128, 64, 1) and c.data_ptr() % 16 == 0)
def prefill_attention(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q, softmax_scale, out=None):
    B, T, max_q, dev, page = cache_seqlens.shape[0], q.shape[0], int(max_seqlen_q), q.device, k_cache.shape[1]
    ntk = -(-page_table.shape[1] * page // 128)
    if max_q < MIN_Q or -(-max_q // 24) * 2 * B < MIN_CTAS or B * 2 * ntk * 16384 > MAX_STAGE:
        return _none("sizes out of range")
    if q.dtype != torch.float8_e4m3fn or q.shape[1:] != (16, 64) or not q.is_contiguous() or q.data_ptr() % 16:
        return _none("q layout")
    if not (_rows_ok(k_cache) and _rows_ok(v_cache) and k_cache.shape == v_cache.shape):
        return _none("cache layout")
    if not (cache_seqlens.dtype == cu_seqlens_q.dtype == page_table.dtype == torch.int32 and cache_seqlens.dim() == 1
            and cache_seqlens.is_contiguous() and cu_seqlens_q.shape == (B + 1,) and cu_seqlens_q.is_contiguous()
            and page_table.dim() == 2 and page_table.stride(1) == 1 and page_table.shape[0] >= B):
        return _none("lengths or page table layout")
    if any(t.device != dev for t in (k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q)):
        return _none("devices")
    if out is not None and (out.dtype != torch.bfloat16 or out.shape != q.shape or not out.is_contiguous() or out.data_ptr() % 4):
        return _none("out layout")
    if not prepare(dev):
        return _none("not set up")
    out = torch.empty(T, 16, 64, dtype=torch.bfloat16, device=dev) if out is None else out
    kt, vt = torch.empty(2, B * 2 * ntk * 8192, dtype=torch.uint8, device=dev)
    rc = extension().pa_run(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(), page_table.stride(0), page,
        cu_seqlens_q.data_ptr(), cache_seqlens.data_ptr(), kt.data_ptr(), vt.data_ptr(), out.data_ptr(), B, max_q, ntk,
        softmax_scale / math.log(2.0), torch.cuda.current_stream(dev).cuda_stream)
    if rc:
        return _none("launch failed (%d)" % rc)
    return out
