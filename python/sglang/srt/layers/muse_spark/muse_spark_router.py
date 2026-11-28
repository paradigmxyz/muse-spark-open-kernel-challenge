# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# The CUDA source beside this file (muse_spark_router.cu) is MIT, Copyright (c) 2026 Nathen Fernandes; see its header.
"""Muse Spark's router GEMM on SM90 in one launch (muse_spark_router.cu), for calls of MIN_T to 256 tokens."""
from __future__ import annotations
import torch
E, K = 256, 8192
# From 9 rows, where stock takes the same BF16 hi + lo split (forward_split2); at 2-8 rows stock routes the FP32 router
# copy with F.linear, which this kernel (BF16 input) does not reproduce.
MIN_T = 9
MAX_T = 256
_EXT = None
def _extension():
    global _EXT
    if _EXT is None:
        from sglang.srt.layers.muse_spark.muse_spark_jit import load_cuda
        _EXT = load_cuda(
            "muse_spark_router", "muse_spark_router.cu",
            "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rr_launch(int64_t,int64_t,int64_t,int64_t,int,int64_t);\n",
            ["rr_launch"],
        )
    return _EXT
@torch.no_grad()
def _build(gate) -> None:
    w = gate.weight.data
    hi = w.to(torch.bfloat16)
    lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
    gate._mr_hi, gate._mr_lo = hi.contiguous(), lo.contiguous()
    gate._mr_key = (w.data_ptr(), w.shape, w._version)
def _split_ok(gate) -> bool:
    w = gate.weight.data
    hi, lo = getattr(gate, "_mr_hi", None), getattr(gate, "_mr_lo", None)
    return (
        getattr(gate, "_mr_key", None) == (w.data_ptr(), w.shape, w._version)
        and all(t is not None and t.dtype == torch.bfloat16 and tuple(t.shape) == (E, K) and t.is_contiguous()
                and t.data_ptr() % 16 == 0 and t.device == w.device for t in (hi, lo))
    )
def bind(gate) -> bool:
    gate._mr_bound = False
    w = gate.weight.data
    if (not w.is_cuda or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(w.device) != (9, 0) or w.dtype != torch.float32
            or tuple(w.shape) != (E, K)):
        return False
    _build(gate)
    _extension()
    gate._mr_bound = _split_ok(gate)
    return gate._mr_bound
def eligible(gate, x: torch.Tensor) -> bool:
    m = x.shape[0]
    return (getattr(gate, "_mr_bound", False) and MIN_T <= m <= MAX_T and x.dtype == torch.bfloat16 and x.dim() == 2
            and x.shape[1] == K and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == gate.weight.device
            and _split_ok(gate))
def forward(gate, x: torch.Tensor) -> torch.Tensor:
    m = x.shape[0]
    out = torch.empty((m, E), dtype=torch.float32, device=x.device)
    rc = _extension().rr_launch(gate._mr_hi.data_ptr(), gate._mr_lo.data_ptr(), x.data_ptr(), out.data_ptr(), m,
                                torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"Muse router kernel failed: m {m}, rc {rc}")
    return out
