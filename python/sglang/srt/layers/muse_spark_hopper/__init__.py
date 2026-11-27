# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) engines for Muse Spark.

Stock SGLang serves Muse Spark's NVFP4 experts on Hopper (SM90) through Marlin
and its attention through FA3. This package adds engines written for SM90 that
compute the same results faster:

* ``moe``: the routed NVFP4 experts (decode / verify and prefill kernels on
  one resident weight layout, ``moe.py``);
* ``attention``: the gated attention of the target-verify step, fused with the
  QK norm, RoPE, the KV store and the output gate (``attention.py``);
* ``fa3_dense``: FA3 prefill extends over a dense copy of the paged FP8 KV
  cache (``kernels/fa3_dense.py``).

An engine runs only when the Muse Spark model activated the package (see
``activate``), the GPU is SM90, its kill switch
(``SGLANG_MUSE_SPARK_HOPPER_<ENGINE>``) is on, and the engine's own checks
accept the call; otherwise the stock path runs unchanged.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Dict, List

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

COMPONENTS = ("moe", "attention", "fa3_dense")

_FLAGS = {
    "moe": envs.SGLANG_MUSE_SPARK_HOPPER_MOE,
    "attention": envs.SGLANG_MUSE_SPARK_HOPPER_ATTENTION,
    "fa3_dense": envs.SGLANG_MUSE_SPARK_HOPPER_FA3_DENSE,
}

_ENGINES: Dict[str, object] = {}
_COMPILE_SECONDS: Dict[str, float] = {}
_ENABLED: Dict[str, bool] = {}
_ACTIVE = False


def register(component: str, engine: object) -> None:
    if component not in COMPONENTS:
        raise ValueError(f"unknown Muse Spark Hopper component {component!r}")
    _ENGINES[component] = engine
    _ENABLED.clear()


def activate() -> None:
    """Called by the Muse Spark model when it is built; other models never enable an engine."""
    global _ACTIVE
    _ACTIVE = True
    _ENABLED.clear()
    from sglang.srt.layers.attention import flashattention_backend
    from sglang.srt.layers.muse_spark_hopper.attention import dense_kv_extend

    flashattention_backend.register_extend_override(dense_kv_extend)


@functools.lru_cache(maxsize=1)
def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def supported_device() -> bool:
    return _is_sm90()


def enabled(component: str) -> bool:
    """The model activated the package, the flag is on, an engine is registered and the GPU is SM90."""
    on = _ENABLED.get(component)
    if on is None:
        on = _ACTIVE and _FLAGS[component].get() and component in _ENGINES and _is_sm90()
        _ENABLED[component] = on
    return on


def engine(component: str):
    return _ENGINES[component]


def precompile(device: torch.device) -> None:
    """Build every enabled engine's kernels at load time (cached on disk by kernels/nvrtc.py)."""
    for component in COMPONENTS:
        if not enabled(component) or component in _COMPILE_SECONDS:
            continue
        tic = time.perf_counter()
        _ENGINES[component].precompile(device)
        _COMPILE_SECONDS[component] = time.perf_counter() - tic
    if _COMPILE_SECONDS:
        logger.info(
            "Muse Spark Hopper kernels ready: %s",
            ", ".join(f"{k} {v:.1f} s" for k, v in _COMPILE_SECONDS.items()),
        )


def describe() -> str:
    parts = []
    for component in COMPONENTS:
        if enabled(component):
            parts.append(f"{component}={getattr(_ENGINES[component], 'name', component)}")
    return ", ".join(parts) or "none (stock paths)"


_FORK_STREAMS: List[object] = []


def fork_stream(device=None):
    """A CUDA stream for work that must overlap with the current stream.

    torch.cuda.Stream() hands out streams from a pool of 32 round-robin, so a
    fork can receive the very stream it forks from (during CUDA graph capture
    this makes the fork silently serial). On SM90 this returns a dedicated
    non-blocking stream instead; the kernels and their order do not change.
    """
    if not _is_sm90():
        return torch.cuda.Stream() if device is None else torch.cuda.Stream(device=device)
    from cuda.bindings import runtime as cudart

    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(dev):
        err, handle = cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking)
    if int(err) != 0:
        raise RuntimeError(f"cudaStreamCreateWithFlags failed ({err})")
    stream = torch.cuda.ExternalStream(int(handle), device=dev)
    # Keep the handle alive with the stream for the life of the process.
    _FORK_STREAMS.append((handle, stream))
    return stream


__all__: List[str] = [
    "COMPONENTS",
    "activate",
    "describe",
    "enabled",
    "engine",
    "fork_stream",
    "precompile",
    "register",
    "supported_device",
]

# The engines register themselves on import.
from sglang.srt.layers.muse_spark_hopper import attention as _attention  # noqa: E402,F401
from sglang.srt.layers.muse_spark_hopper import moe as _moe  # noqa: E402,F401
