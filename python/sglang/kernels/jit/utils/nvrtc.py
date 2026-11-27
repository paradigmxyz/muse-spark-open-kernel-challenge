"""Compile sm_90a with torch's NVRTC first; cache modules in its primary context and launch on its stream."""

import ctypes
import glob
import hashlib
import logging
import os
import sys

import torch

from sglang.kernels.jit.utils.arch import get_jit_cuda_arch
from sglang.kernels.jit.utils.common import cache_once, is_hip_runtime, is_musa_runtime

logger = logging.getLogger(__name__)

_LIBS = {}
# CU_FUNC_ATTRIBUTE_* values of cuda.h.
_FUNC_ATTR_NUM_REGS = 4
_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


@cache_once
def is_sm90() -> bool:
    """Query CUDA architecture lazily; never call during import."""
    if is_hip_runtime() or is_musa_runtime():
        return False
    arch = get_jit_cuda_arch()
    return (arch.major, arch.minor) == (9, 0)


@cache_once
def nvrtc_supported() -> bool:
    """SM90 with a loadable NVRTC library."""
    if not is_sm90():
        return False
    try:
        _nvrtc()
    except RuntimeError as error:
        logger.warning("NVRTC kernels are off: %s", error)
        return False
    return True


def _nvrtc():
    if "nvrtc" not in _LIBS:
        cands = []
        for p in sys.path:  # torch's pip dependency first: it matches torch's CUDA
            cands += sorted(glob.glob(os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*")))
        home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        cands += sorted(glob.glob(os.path.join(home, "lib64", "libnvrtc.so*")))
        cands += ["libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"]
        err = None
        for c in cands:
            if "builtins" in c:
                continue
            try:
                lib = ctypes.CDLL(c)
                lib.nvrtcGetErrorString.restype = ctypes.c_char_p
                _LIBS["nvrtc"] = lib
                break
            except OSError as ex:
                err = ex
        else:
            raise RuntimeError(f"libnvrtc not found ({err})")
    return _LIBS["nvrtc"]


def _cuda():
    if "cuda" not in _LIBS:
        lib = ctypes.CDLL("libcuda.so.1")
        vp, i32, ptr_to = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER
        # Setup calls only: launches and tensor-map encodes keep ctypes' default argument conversion.
        for fn, argtypes in {
            "cuGetErrorString": [i32, ptr_to(ctypes.c_char_p)],
            "cuCtxGetCurrent": [ptr_to(vp)],
            "cuCtxSetCurrent": [vp],
            "cuDeviceGet": [ptr_to(i32), i32],
            "cuDevicePrimaryCtxRetain": [ptr_to(vp), i32],
            "cuModuleLoadData": [ptr_to(vp), vp],
            "cuModuleGetFunction": [ptr_to(vp), vp, ctypes.c_char_p],
            "cuFuncGetAttribute": [ptr_to(i32), i32, vp],
            "cuFuncSetAttribute": [vp, i32, i32],
        }.items():
            getattr(lib, fn).argtypes = argtypes
            getattr(lib, fn).restype = i32
        _LIBS["cuda"] = lib
    return _LIBS["cuda"]


def _ck(res, what):
    if res != 0:
        s = ctypes.c_char_p()
        _cuda().cuGetErrorString(res, ctypes.byref(s))
        raise RuntimeError(f"{what}: CUDA error {res} ({s.value.decode() if s.value else '?'})")


def _nck(res, what, prog=None):
    if res != 0:
        msg = _nvrtc().nvrtcGetErrorString(res).decode()
        log = _prog_log(prog) if prog is not None else ""
        raise RuntimeError(f"{what}: NVRTC error {res} ({msg})\n{log}")


def _prog_log(prog):
    n = ctypes.c_size_t()
    _nvrtc().nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    _nvrtc().nvrtcGetProgramLog(prog, buf)
    return buf.value.decode(errors="replace")


def _ensure_context():
    """Initialize torch's primary context once, outside graph capture."""
    if _LIBS.get("ctx_ok"):
        return
    torch.cuda.current_device()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("NVRTC kernels must be built before CUDA graph capture: run the shape once outside it")
    torch.zeros(1, device="cuda")  # the runtime has made the primary context current
    ctx = ctypes.c_void_p()
    _ck(_cuda().cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    if not ctx.value:
        dev = ctypes.c_int()
        _ck(_cuda().cuDeviceGet(ctypes.byref(dev), torch.cuda.current_device()), "cuDeviceGet")
        _ck(_cuda().cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        _ck(_cuda().cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    _LIBS["ctx_ok"] = True


class Function:
    def __init__(self, module, name, handle):
        self.module, self.name, self.handle = module, name, handle

    def attr(self, which):
        """CU_FUNC_ATTRIBUTE_*: 0 threads, 1 static smem, 3 local bytes, 4 registers."""
        v = ctypes.c_int()
        _ck(_cuda().cuFuncGetAttribute(ctypes.byref(v), which, self.handle), "cuFuncGetAttribute")
        return v.value

    @property
    def num_regs(self):
        return self.attr(_FUNC_ATTR_NUM_REGS)


class Module:
    def __init__(self, cubin):
        _ensure_context()
        self.handle = ctypes.c_void_p()
        self._buf = ctypes.create_string_buffer(cubin, len(cubin))
        _ck(_cuda().cuModuleLoadData(ctypes.byref(self.handle), self._buf), "cuModuleLoadData")
        self._funcs = {}

    def function(self, name, smem=0):
        """Cache the kernel and raise its dynamic shared-memory limit above 48 KiB when needed."""
        if name not in self._funcs:
            h = ctypes.c_void_p()
            _ck(_cuda().cuModuleGetFunction(ctypes.byref(h), self.handle, name.encode()), f"cuModuleGetFunction {name}")
            self._funcs[name] = Function(self, name, h)
        f = self._funcs[name]
        if smem > 48 * 1024:
            _ck(_cuda().cuFuncSetAttribute(f.handle, _FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem)),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)")
        return f


_MODULES = {}  # sha1 of (source, options, arch) -> Module


def compile_module(source, name="kernel.cu", options=(), arch="sm_90a"):
    """Compile (once per process per (source, options)) and load."""
    key = hashlib.sha1((source + "\0" + "\0".join(options) + arch).encode()).hexdigest()
    if key not in _MODULES:
        if arch == "sm_90a" and not is_sm90():
            raise RuntimeError(f"{name} targets sm_90a and needs CUDA on an SM90 GPU: gate the caller on nvrtc_supported()")
        lib, prog = _nvrtc(), ctypes.c_void_p()
        _nck(lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), name.encode(), 0, None, None), "nvrtcCreateProgram")
        opts = [f"--gpu-architecture={arch}", "--std=c++17", "-default-device", "--ptxas-options=-v", "-DNVRTC_BUILD=1", *options]
        res = lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts]))
        if res != 0:
            log = _prog_log(prog)
            lib.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile of {name} failed ({lib.nvrtcGetErrorString(res).decode()}):\n{log}")
        n = ctypes.c_size_t()
        _nck(lib.nvrtcGetCUBINSize(prog, ctypes.byref(n)), "nvrtcGetCUBINSize")
        buf = ctypes.create_string_buffer(n.value)
        _nck(lib.nvrtcGetCUBIN(prog, buf), "nvrtcGetCUBIN")
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        _MODULES[key] = Module(buf.raw)
        logger.info("NVRTC compiled %s for %s (%d B cubin)", name, arch, len(buf.raw))
    return _MODULES[key]


class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("val", ctypes.c_ubyte * 64)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
                ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
                ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_LaunchAttr)), ("numAttrs", ctypes.c_uint)]


def ptr(t):
    """A tensor's (or an int's) device address as a kernel argument."""
    return ctypes.c_void_p(t.data_ptr() if isinstance(t, torch.Tensor) else int(t))


def launch(fn, grid, block, smem, args, pdl=False, cluster=None):
    """Launch on torch's stream with ordered ctypes/TMap args; pdl permits dependent launch, cluster sets shape."""
    g = tuple(grid) + (1,) * (3 - len(grid))
    b = tuple(block) + (1,) * (3 - len(block))
    s = torch.cuda.current_stream().cuda_stream
    attrs = []
    if pdl:
        a = _LaunchAttr()
        a.id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        ctypes.c_int.from_buffer(a.val).value = 1
        attrs.append(a)
    if cluster:
        a = _LaunchAttr()
        a.id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        (ctypes.c_uint * 3).from_buffer(a.val)[:] = tuple(cluster) + (1,) * (3 - len(cluster))
        attrs.append(a)
    arr = (_LaunchAttr * max(1, len(attrs)))(*attrs) if attrs else None
    cfg = _LaunchConfig(g[0], g[1], g[2], b[0], b[1], b[2], int(smem), ctypes.c_void_p(s),
                        ctypes.cast(arr, ctypes.POINTER(_LaunchAttr)) if arr is not None else None, len(attrs))
    vals = [a.buf if hasattr(a, "buf") else a for a in args]
    params = (ctypes.c_void_p * max(1, len(vals)))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
    _ck(_cuda().cuLaunchKernelEx(ctypes.byref(cfg), fn.handle, params, None), f"cuLaunchKernelEx {fn.name}")


class TMap:
    """A CUtensorMap (128 bytes) built by cuTensorMapEncodeTiled, passed by value as a kernel parameter."""
    DT = {torch.uint8: 0, torch.int32: 3, torch.float32: 7, torch.bfloat16: 9, torch.float16: 6}

    def __init__(self, t, box, swizzle=3, l2_promo=3, dims=None, strides=None):
        """Tensor dims are elements, strides bytes, box innermost first; swizzle 3=128B, l2_promo 3=256B."""
        _ensure_context()
        if dims is None:
            assert t.dim() == 2 and t.stride(1) == 1
            dims = (t.shape[1], t.shape[0])
            strides = (t.stride(0) * t.element_size(),)
        rank = len(dims)
        raw = ctypes.create_string_buffer(128 + 64)
        off = (-ctypes.addressof(raw)) % 64
        mp = ctypes.c_void_p(ctypes.addressof(raw) + off)
        gd = (ctypes.c_uint64 * rank)(*dims)
        gs = (ctypes.c_uint64 * max(1, rank - 1))(*strides)
        bd = (ctypes.c_uint32 * rank)(*box)
        es = (ctypes.c_uint32 * rank)(*([1] * rank))
        _ck(_cuda().cuTensorMapEncodeTiled(mp, self.DT[t.dtype], rank, ctypes.c_void_p(t.data_ptr()), gd, gs, bd, es,
                                           0, swizzle, l2_promo, 0), "cuTensorMapEncodeTiled")
        self.buf = (ctypes.c_ubyte * 128)()
        ctypes.memmove(self.buf, mp, 128)


class TMapArray:
    """Tensor maps passed as one by-value array parameter (`const __grid_constant__ struct { TMap m[n]; }`)."""

    def __init__(self, maps):
        self.buf = (ctypes.c_ubyte * (128 * len(maps)))()
        for i, m in enumerate(maps):
            ctypes.memmove(ctypes.addressof(self.buf) + 128 * i, m.buf, 128)
