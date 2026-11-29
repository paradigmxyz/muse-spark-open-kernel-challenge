"""Muse Spark router logits at <= 8 tokens on SM90 in exact FP32 (see router.cu)."""

from __future__ import annotations

import os
import threading

import torch

from sglang.srt.layers.muse_spark_sm90 import dense_enabled

_DIR = os.path.dirname(os.path.abspath(__file__))
_EXT = []
_LOCK = threading.Lock()
KP = 16  # K split: 512 CTAs keep the 8.4 MB weight read in flight


def _ext():
    if not _EXT:
        with _LOCK:  # also built in the background while the experts load
            if not _EXT:
                from torch.utils.cpp_extension import load_inline

                with open(os.path.join(_DIR, "router.cu")) as f:
                    src = f.read()
                _EXT.append(load_inline(
                    "muse_router_logits",
                    cpp_sources="", cuda_sources=src,
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    return _EXT[0]


def logits(x: torch.Tensor, weight: torch.Tensor):
    """x [T, K] fp32 (T <= 8), weight [E, K] fp32 -> [T, E] fp32, or None for the stock path."""
    if not dense_enabled() or x.dtype != torch.float32 or weight.dtype != torch.float32 or x.dim() != 2:
        return None
    T, K = x.shape
    if not (1 <= T <= 8) or K % (KP * 4) or not x.is_cuda or torch.compiler.is_compiling():
        return None
    E = weight.shape[0]
    x = x.contiguous()
    part = torch.empty((KP, T, E), dtype=torch.float32, device=x.device)
    out = torch.empty((T, E), dtype=torch.float32, device=x.device)
    _ext().router_fp32(x, weight.contiguous(), part, out, KP)
    return out


__all__ = ["logits"]
