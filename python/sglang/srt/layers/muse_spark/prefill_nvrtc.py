"""Compile header-free CUDA sources with NVRTC and launch on a PyTorch stream."""

import ctypes as C
import ctypes.util
import sys
from functools import cache
from pathlib import Path


def _library(name, filenames):
    candidates = [ctypes.util.find_library(name), *filenames]
    if name == "nvrtc":
        for entry in sys.path:
            for directory in ("nvidia/cuda_nvrtc/lib", "nvidia/cu13/lib", "torch/lib"):
                root = Path(entry) / directory
                candidates.extend(map(str, sorted(root.glob("libnvrtc.so.*"))))
                # Some torch wheels ship the alternate DLL without its builtins.
                dlls = sorted(
                    root.glob("nvrtc64_*.dll"), key=lambda p: (".alt." in p.name, p.name)
                )
                candidates.extend(map(str, dlls))
    for path in candidates:
        if path:
            try:
                return C.CDLL(path)
            except OSError:
                pass
    raise OSError(f"{name} shared library unavailable")


def _api(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = C.c_int
    return fn


def _check(code, operation):
    if code:
        raise RuntimeError(f"{operation} returned {code}")


@cache
def compile_cubin(source_name="prefill_wgmma.cuh", arch="sm_90a", defines=()):
    lib = _library("nvrtc", ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"))
    ptr, chars = C.c_void_p, C.c_char_p
    create = _api(
        lib, "nvrtcCreateProgram", C.POINTER(ptr), chars, chars, C.c_int, ptr, ptr
    )
    compile_ = _api(lib, "nvrtcCompileProgram", ptr, C.c_int, C.POINTER(chars))
    destroy = _api(lib, "nvrtcDestroyProgram", C.POINTER(ptr))
    program = ptr()
    source = Path(__file__).with_name(source_name).read_bytes()
    program_name = b"muse_prefill.cu" if source_name == "prefill_wgmma.cuh" else source_name.encode()
    _check(
        create(C.byref(program), source, program_name, 0, None, None),
        "nvrtcCreateProgram",
    )

    def result(size_fn, data_fn):
        size = C.c_size_t()
        _check(
            _api(lib, size_fn, ptr, C.POINTER(C.c_size_t))(program, C.byref(size)),
            size_fn,
        )
        buf = C.create_string_buffer(size.value)
        _check(_api(lib, data_fn, ptr, ptr)(program, buf), data_fn)
        return buf.raw

    try:
        options = [b"--std=c++17", ("--gpu-architecture=" + arch).encode()]
        options.extend(("--define-macro=" + define).encode() for define in defines)
        flags = (chars * len(options))(*options)
        if compile_(program, len(flags), flags):
            log = result("nvrtcGetProgramLogSize", "nvrtcGetProgramLog")
            raise RuntimeError(log.rstrip(b"\0").decode(errors="replace"))
        return result("nvrtcGetCUBINSize", "nvrtcGetCUBIN")
    finally:
        destroy(C.byref(program))


class Kernel:
    def __init__(
        self,
        blocks,
        *,
        source_name="prefill_wgmma.cuh",
        symbol="muse_prefill",
        threads=512,
        arch="sm_90a",
        defines=(),
    ):
        self.blocks = blocks
        self.threads = threads
        p, u = C.c_void_p, C.c_uint
        self.driver = _library("cuda", ("libcuda.so.1", "nvcuda.dll"))
        load = _api(self.driver, "cuModuleLoadData", C.POINTER(p), p)
        get = _api(self.driver, "cuModuleGetFunction", C.POINTER(p), p, C.c_char_p)
        self.launch = _api(
            self.driver, "cuLaunchKernel", p, u, u, u, u, u, u, u, p, C.POINTER(p), p
        )
        self.module, self.function = p(), p()
        _check(
            load(C.byref(self.module), compile_cubin(source_name, arch, defines)),
            "cuModuleLoadData",
        )
        _check(
            get(C.byref(self.function), self.module, symbol.encode()),
            "cuModuleGetFunction",
        )

    def run(self, tensors, dims, stream):
        args = [C.c_void_p(t.data_ptr()) for t in tensors] + [C.c_int(v) for v in dims]
        addresses = (C.c_void_p * len(args))(*(C.addressof(a) for a in args))
        _check(
            self.launch(
                self.function,
                self.blocks,
                1,
                1,
                self.threads,
                1,
                1,
                0,
                stream,
                addresses,
                None,
            ),
            "cuLaunchKernel",
        )
