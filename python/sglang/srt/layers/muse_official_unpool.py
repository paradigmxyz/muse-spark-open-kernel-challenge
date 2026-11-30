# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""Hopper row shards with metadata-only plans and call-local output storage.
Unready plans return full-GEMM slices so every rank can still gather.
"""
import ctypes as ct

import torch
import torch.nn.functional as F

from sglang.srt.layers.muse_official_projection import (
    I, P, Z, _LtAlgo, _LtHeuristic, _PrefillOperation, _PREFILL_LOCK,
    _lt_check, _serving_library,
)

_PLANS = {}


def supported(x, weight, world_size):
    if (
        world_size != 8 or x.ndim != 2 or not x.is_cuda
        or x.dtype != torch.bfloat16 or not 9 <= x.shape[0] <= 16384
        or tuple(weight.shape) not in ((8192, 4096), (4096, 8192))
        or x.shape[1] != weight.shape[1]
        or (weight.shape[0] == 4096 and x.shape[0] <= 512)
        or weight.dtype != x.dtype or weight.device != x.device
        or torch.is_grad_enabled() or torch.compiler.is_compiling()
    ):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return (props.major, props.minor) == (9, 0) and "H200" in props.name


def _build(device, m, n, k):
    lib = _serving_library(device)
    if lib is None:
        return None
    getter = lib.lib.cublasLtMatmulAlgoConfigGetAttribute
    getter.argtypes = [ct.POINTER(_LtAlgo), I, P, Z, ct.POINTER(Z)]
    getter.restype = I
    setter = lib.lib.cublasLtMatmulAlgoConfigSetAttribute
    setter.argtypes = [ct.POINTER(_LtAlgo), I, P, Z]
    setter.restype = I
    full = _PrefillOperation(lib, m, n, k, False, False, 32 * 1024**2)
    shard = _PrefillOperation(lib, m, n // 8, k, False, False, 32 * 1024**2)
    if not full.algorithms or not shard.algorithms:
        return None
    selected = _LtHeuristic.from_buffer_copy(shard.algorithms[0])
    # Match the full heuristic's K split and reduction.
    for attr in (2, 3):
        value, written = I(), Z()
        _lt_check(getter(ct.byref(full.algorithms[0].algo), attr, ct.byref(value), 4, ct.byref(written)))
        _lt_check(setter(ct.byref(selected.algo), attr, ct.byref(value), 4))
    checked = _LtHeuristic.from_buffer_copy(selected)
    _lt_check(lib.lib.cublasLtMatmulAlgoCheck(
        lib.handle, shard.desc, *shard.layouts, ct.byref(selected.algo), ct.byref(checked)))
    if checked.state or checked.workspaceSize > 8 * 1024**2:
        return None
    shard.algorithms = [checked]
    return shard


def local_rows(x, weight, rank):
    """Local [M,N/8] rows; fallback preserves participation."""
    if not 0 <= rank < 8:
        raise ValueError("rank must be in [0,8)")
    device = x.device.index
    key = (device, x.shape[0], *weight.shape)
    n_local = weight.shape[0] // 8
    plan = None
    if (torch.cuda.current_device() == device and x.is_contiguous()
            and weight.is_contiguous() and x.data_ptr() % 256 == 0 and weight.data_ptr() % 256 == 0):
        if key not in _PLANS and not torch.cuda.is_current_stream_capturing():
            with _PREFILL_LOCK:
                if key not in _PLANS:
                    if len(_PLANS) >= 256:
                        _PLANS.pop(next(iter(_PLANS)))
                    try:
                        _PLANS[key] = _build(*key)
                    except (OSError, RuntimeError):
                        _PLANS[key] = None
        plan = _PLANS.get(key)
    if plan is not None:
        return plan.run(x, weight.narrow(0, rank * n_local, n_local))
    return F.linear(x, weight).narrow(1, rank * n_local, n_local).contiguous()
