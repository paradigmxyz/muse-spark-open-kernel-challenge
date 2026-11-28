# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# The CUDA source beside this file (muse_spark_small_gemm.cu) is MIT, Copyright (c) 2026 Nathen Fernandes; see its header.
# Modified by team maxgrev (Nov 16, patch D3yb): the kernel launches as a programmatic dependent.
from __future__ import annotations
from typing import Optional
import torch
CONFIGS = ((8, 16, 4, 1), (8, 8, 4, 1), (16, 16, 4, 1), (16, 8, 4, 1), (32, 16, 4, 1), (32, 8, 4, 1), (32, 4, 4, 1),
           (64, 4, 8, 3), (64, 2, 8, 3))
TUNED = {
    (512, 8192): ((8, 0), (16, 2), (32, 4), (64, None), (128, 7)),
    (1024, 4096): ((16, 3), (32, 5), (64, 7), (128, 6), (256, 8)),
    (2304, 8192): ((8, 1), (16, 3), (32, 5)),
}
_EXT = None
def _extension():
    global _EXT
    if _EXT is None:
        from sglang.srt.layers.muse_spark.muse_spark_jit import load_cuda
        _EXT = load_cuda(
            "muse_spark_small_gemm", "muse_spark_small_gemm.cu",
            "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint sg_launch(int,int64_t,int,int,int,int64_t,int,int64_t,int,int,int64_t);\n",
            ["sg_launch"],
        )
    return _EXT
def _config(m: int, n: int, k: int) -> Optional[int]:
    for top, cfg in TUNED.get((n, k), ()):
        if m <= top:
            return cfg
    return None
def warm() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    ext = _extension()
    stream = torch.cuda.current_stream().cuda_stream
    for cfg, (_, s, _, _) in enumerate(CONFIGS):
        x = torch.zeros((1, 64 * s), dtype=torch.bfloat16, device="cuda")
        w = torch.zeros((64, 64 * s), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((1, 64), dtype=torch.bfloat16, device="cuda")
        rc = ext.sg_launch(cfg, w.data_ptr(), 64, 64 * s, 64 * s, x.data_ptr(), 64 * s, out.data_ptr(), 64, 1, stream)
        if rc:
            raise RuntimeError(f"Muse small GEMM failed to start: config {cfg}, rc {rc}")
    torch.cuda.synchronize()
    return True
def forward(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    if x.dim() != 2 or w.dim() != 2 or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return None
    m, k = x.shape
    n = w.shape[0]
    if m < 1 or w.shape[1] != k:
        return None
    cfg = _config(m, n, k)
    if cfg is None or not x.is_cuda or x.device != w.device or torch.cuda.get_device_capability(x.device) != (9, 0):
        return None
    if (x.stride(1) != 1 or w.stride(1) != 1 or x.stride(0) % 8 or w.stride(0) % 8 or x.data_ptr() % 16
            or w.data_ptr() % 16):
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = _extension().sg_launch(cfg, w.data_ptr(), n, k, w.stride(0), x.data_ptr(), x.stride(0), out.data_ptr(), n, m,
                                torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"Muse small GEMM failed: config {cfg}, m {m}, n {n}, k {k}, rc {rc}")
    return out
