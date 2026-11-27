
from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

OPTS = ("-arch=sm_90a", "-std=c++17", "--use_fast_math")
_FUNCS = {}
_CFGS = {}
_LOCK = threading.Lock()
_A = cu.CUlaunchAttributeID


def _ck(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"CUDA driver / NVRTC error: {r[0]}")
    return r[1] if len(r) == 2 else r[1:]


def cache_dir() -> str:
    d = os.environ.get("SGLANG_MUSE_FAST_CACHE")
    return d or os.path.join(os.path.expanduser("~"), ".cache", "sglang", "muse_fast", "nvrtc")


def compile_cubin(src: str, defines=()) -> bytes:
    opts = [o.encode() for o in OPTS] + [("-D" + d).encode() for d in defines]
    ver = repr(nvrtc.nvrtcVersion()).encode()
    key = hashlib.sha1(src.encode() + b"\0" + b"\0".join(opts) + ver).hexdigest()
    path = os.path.join(cache_dir(), key + ".cubin")
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        pass
    prog = _ck(nvrtc.nvrtcCreateProgram(src.encode(), b"k.cu", 0, [], []))
    try:
        res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(res[0]) != 0:
            log = b" " * _ck(nvrtc.nvrtcGetProgramLogSize(prog))
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        cubin = b" " * _ck(nvrtc.nvrtcGetCUBINSize(prog))
        _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "wb") as f:
            f.write(cubin)
        os.replace(tmp, path)
    except OSError:
        pass
    return cubin


def functions(src: str, names: tuple, defines: tuple = (), smem: dict | None = None) -> tuple:
    key = (torch.cuda.current_device(), src, names, defines)
    fns = _FUNCS.get(key)
    if fns is None:
        cubin = compile_cubin(src, defines)
        with _LOCK:
            fns = _FUNCS.get(key)
            if fns is None:
                if not int(_ck(cu.cuCtxGetCurrent())):
                    _ck(cu.cuCtxSetCurrent(_ck(cu.cuDevicePrimaryCtxRetain(_ck(cu.cuDeviceGet(key[0]))))))
                mod = _ck(cu.cuModuleLoadData(cubin))
                fns = tuple(_ck(cu.cuModuleGetFunction(mod, n.encode())) for n in names)
                for n, f in zip(names, fns):
                    b = (smem or {}).get(n, 0)
                    if b > 48 * 1024:
                        _ck(cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, b))
                _FUNCS[key] = fns
    return fns


def precompile(jobs, workers: int = 8) -> None:
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
        list(ex.map(lambda j: compile_cubin(*j), jobs))


def _config(grid, block, smem: int, pdl: bool, coop: bool):
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (tuple(grid) + (1, 1))[:3]
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (tuple(block) + (1, 1))[:3]
    cfg.sharedMemBytes = smem
    attrs = []
    for on, aid, field in ((pdl, _A.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, "programmaticStreamSerializationAllowed"),
                           (coop, _A.CU_LAUNCH_ATTRIBUTE_COOPERATIVE, "cooperative")):
        if on:
            a = cu.CUlaunchAttribute()
            a.id = aid
            setattr(a.value, field, 1)
            attrs.append(a)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    return cfg


def launch(fn, grid, block, smem: int, args, pdl: bool = True, coop: bool = False, stream=None) -> None:
    grid = grid if isinstance(grid, tuple) else (grid,)
    block = block if isinstance(block, tuple) else (block,)
    key = (grid, block, smem, pdl, coop)
    cfg = _CFGS.get(key)
    if cfg is None:
        cfg = _CFGS[key] = _config(grid, block, smem, pdl, coop)
    cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream if stream is None else stream)
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    _ck(cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(ptrs), 0))
