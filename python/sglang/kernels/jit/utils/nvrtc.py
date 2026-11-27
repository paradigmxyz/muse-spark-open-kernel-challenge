"""Runtime NVRTC compilation and CUDA driver launcher for SM90 kernels."""

from __future__ import annotations

import ctypes
from typing import Tuple

import torch

from sglang.kernels.jit.utils import KERNEL_PATH, cache_once

# fmt: off
POINTER, INT32, CFLOAT = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
Defines = Tuple[Tuple[str, int], ...]
def _pack_args(args):
    ps = [(a.data_ptr(), POINTER) if isinstance(a, torch.Tensor) else (0, POINTER) if a is None
        else (int(a), INT32) if isinstance(a, int) else (float(a), CFLOAT) if isinstance(a, float) else (a, None) for a in args]
    return tuple(v for v, _ in ps), tuple(t for _, t in ps)
def _ck(r, w="CUDA"):
    e, *o = r if isinstance(r, tuple) else (r,)
    if int(e): raise RuntimeError(f"{w}: {e}")
    return o[0] if len(o) == 1 else o
@cache_once
def _load_module(src, defs, arch, dev):
    from cuda.bindings import driver, nvrtc
    sp = KERNEL_PATH / "csrc" / src
    op = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", f"--include-path={sp.parent}".encode(), *(f"-D{k}={v}".encode() for k, v in defs)]
    p = _ck(nvrtc.nvrtcCreateProgram(sp.read_text().encode(), src.encode(), 0, [], []))
    try:
        if int(nvrtc.nvrtcCompileProgram(p, len(op), op)[0]):
            nvrtc.nvrtcGetProgramLog(p, lg := bytearray(_ck(nvrtc.nvrtcGetProgramLogSize(p))))
            raise RuntimeError(f"NVRTC {src} {dict(defs)}:\n{lg.decode(errors='replace')}")
        _ck(nvrtc.nvrtcGetCUBIN(p, cb := bytearray(_ck(nvrtc.nvrtcGetCUBINSize(p)))))
    finally: nvrtc.nvrtcDestroyProgram(p)
    _ck(driver.cuInit(0))
    with torch.cuda.device(dev): return _ck(driver.cuModuleLoadData(bytes(cb)))
def _drv():
    from cuda.bindings import driver
    return driver
def _lcfg(g, b, sm):
    c = _drv().CUlaunchConfig()
    c.gridDimX, c.gridDimY, c.gridDimZ, c.blockDimX, c.blockDimY, c.blockDimZ, c.sharedMemBytes = *g, *b, sm
    return c
class NvrtcKernel:
    def __init__(self, fn): self._fn, self._r, self._a = fn, None, {}
    @property
    def num_regs(self):
        d = _drv()
        if self._r is None or self._r[0] is not d: self._r = (d, _ck(d.cuFuncGetAttribute(d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self._fn)))
        return self._r[1]
    def max_active_blocks_per_sm(self, threads, smem): return _ck(_drv().cuOccupancyMaxActiveBlocksPerMultiprocessor(self._fn, threads, smem))
    def max_active_clusters(self, *, grid, threads, smem): return _ck(_drv().cuOccupancyMaxActiveClusters(self._fn, _lcfg((grid, 1, 1), (threads, 1, 1), smem)))
    def launch(self, *, grid, block, args, smem=0, pdl=False, cooperative=False):
        d = _drv()
        st, ka = d.CUstream(torch.cuda.current_stream().cuda_stream), _pack_args(args)
        if not (pdl or cooperative):
            _ck(d.cuLaunchKernel(self._fn, *grid, *block, smem, st, ka, 0))
            return
        cfg, k = _lcfg(grid, block, smem), (d, bool(pdl), bool(cooperative))
        cfg.hStream = st
        if (e := self._a.get(k)) is None:
            at, ids = [], d.CUlaunchAttributeID
            for on, i, f in ((pdl, ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, "programmaticStreamSerializationAllowed"),
                    (cooperative, ids.CU_LAUNCH_ATTRIBUTE_COOPERATIVE, "cooperative")):
                if on:
                    a = d.CUlaunchAttribute()
                    a.id = i
                    setattr(a.value, f, 1)
                    at.append(a)
            self._a[k] = e = (at, len(at))
        cfg.attrs, cfg.numAttrs = e
        _ck(d.cuLaunchKernelEx(cfg, self._fn, ka, 0))
@cache_once
def load_nvrtc_kernel(source_file, kernel_name, *, defines, arch, max_dynamic_smem=0):
    d = _drv()
    fn = _ck(d.cuModuleGetFunction(_load_module(source_file, defines, arch, torch.cuda.current_device()), kernel_name.encode()), kernel_name)
    if max_dynamic_smem: _ck(d.cuFuncSetAttribute(fn, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max_dynamic_smem))
    return NvrtcKernel(fn)
