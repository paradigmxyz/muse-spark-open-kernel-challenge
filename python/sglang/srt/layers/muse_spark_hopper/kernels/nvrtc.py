# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""In-process CUDA builds for the Muse Spark Hopper kernels (NVRTC through cuda-python).

The kernels are CUDA C++ sources in the Python modules next to this file. They
are compiled at server start for sm_90a; the cubins are cached on disk under
~/.cache/sglang/muse_spark_hopper (or SGLANG_MUSE_SPARK_HOPPER_CACHE), keyed by
the source, the options and the NVRTC version, so a restart reuses them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from typing import Dict, Iterable, Optional, Sequence, Tuple

from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

logger = logging.getLogger(__name__)

DEFAULT_OPTS = ("-arch=sm_90a", "-std=c++17")
_BUILD_SECONDS = {}


def check(r):
    """Raise on a CUDA driver / NVRTC error; return the call's value(s)."""
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"CUDA driver/NVRTC error {err!r}")
    if isinstance(r, tuple):
        return r[1] if len(r) == 2 else r[1:]
    return None


def cache_dir() -> str:
    d = os.environ.get("SGLANG_MUSE_SPARK_HOPPER_CACHE")
    return d or os.path.join(os.path.expanduser("~"), ".cache", "sglang", "muse_spark_hopper")


def _nvrtc_version() -> str:
    major, minor = check(nvrtc.nvrtcVersion())
    return f"{major}.{minor}"


def _write_atomic(path: str, data: bytes) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        pass


def compile_program(
    src: str, name: str, opts: Optional[Iterable[str]] = None, name_expressions: Sequence[str] = ()
) -> Tuple[bytes, Dict[str, str]]:
    """(cubin, {name expression: lowered name}) of ``src`` (cached), built with ``opts`` (default sm_90a, C++17)."""
    opt_b = [o.encode() for o in (opts or DEFAULT_OPTS)]
    parts = [src.encode(), *opt_b, _nvrtc_version().encode(), *[e.encode() for e in name_expressions]]
    key = hashlib.sha256(b"\0".join(parts)).hexdigest()[:32]
    path = os.path.join(cache_dir(), f"{name}-{key}")
    try:
        with open(path + ".cubin", "rb") as f:
            cubin = f.read()
        names = {}
        if name_expressions:
            with open(path + ".names", "r") as f:
                names = json.load(f)
        return cubin, names
    except (OSError, ValueError):
        pass
    tic = time.perf_counter()
    prog = check(nvrtc.nvrtcCreateProgram(src.encode(), f"{name}.cu".encode(), 0, [], []))
    try:
        for e in name_expressions:
            check(nvrtc.nvrtcAddNameExpression(prog, e.encode()))
        res = nvrtc.nvrtcCompileProgram(prog, len(opt_b), opt_b)
        if int(res[0]) != 0:
            size = check(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC failed for {name}:\n" + log.decode(errors="replace")[-6000:])
        size = check(nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * size
        check(nvrtc.nvrtcGetCUBIN(prog, cubin))
        names = {}
        for e in name_expressions:
            lowered = check(nvrtc.nvrtcGetLoweredName(prog, e.encode()))
            names[e] = lowered.decode() if isinstance(lowered, bytes) else str(lowered)
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    _BUILD_SECONDS[name] = time.perf_counter() - tic
    logger.info("Muse Spark Hopper: compiled %s in %.1f s", name, _BUILD_SECONDS[name])
    if name_expressions:
        _write_atomic(path + ".names", json.dumps(names).encode())
    _write_atomic(path + ".cubin", cubin)
    return cubin, names


def compile_cubin(src: str, name: str, opts: Optional[Iterable[str]] = None) -> bytes:
    """The cubin of ``src`` (cached), compiled with ``opts`` (default: sm_90a, C++17)."""
    return compile_program(src, name, opts)[0]



def ensure_context() -> None:
    """Make torch's device (primary) context current on this thread for the driver API."""
    import torch

    torch.cuda.init()
    ctx = check(cu.cuCtxGetCurrent())
    if ctx is None or int(ctx) == 0:
        dev = check(cu.cuDeviceGet(torch.cuda.current_device()))
        check(cu.cuCtxSetCurrent(check(cu.cuDevicePrimaryCtxRetain(dev))))


def launch(fn, grid, block, stream, args, smem: int = 0, pdl: bool = False) -> None:
    """cuLaunchKernelEx of ``fn``: grid (x or (x, y)), ``block`` threads, ``args`` the kernel's
    parameters in order (driver types or ctypes structs passed by value); ``pdl`` allows
    programmatic dependent launch (the kernel waits before it reads its inputs)."""
    cfg = cu.CUlaunchConfig()
    gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = gx, gy, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = stream
    if pdl:
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs, cfg.numAttrs = [at], 1
    else:
        cfg.attrs, cfg.numAttrs = [], 0
    args = tuple(args)
    check(cu.cuLaunchKernelEx(cfg, fn, (args, tuple(None for _ in args)), 0))


def pointers(values):
    """Integers / data pointers as CUdeviceptr kernel arguments."""
    return tuple(cu.CUdeviceptr(int(v)) for v in values)


def load_module(cubin: bytes):
    ensure_context()
    return check(cu.cuModuleLoadData(cubin))
