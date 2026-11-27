"""NVRTC programs compiled with cuda-python, launched with the CUDA driver API."""

import ctypes

import torch


class NvrtcModule:
    """NVRTC programs [(source, options, {kernel: dynamic shared memory})]; driver-API launches on torch's current
    stream."""

    def __init__(self, programs):
        from cuda.bindings import driver

        self.driver, self.funcs = driver, {}
        for src, opts, kernels in programs:
            module = self._compile(src, opts)
            for name, smem in kernels.items():
                err, f = driver.cuModuleGetFunction(module, name.encode())
                self._check(err, f"cuModuleGetFunction({name})")
                if smem:
                    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                    self._check(
                        driver.cuFuncSetAttribute(f, attr, smem)[0],
                        "cuFuncSetAttribute",
                    )
                self.funcs[name] = f

    def _compile(self, src, extra):
        from cuda.bindings import nvrtc

        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moe.cu", 0, [], [])
        self._check(err, "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"-std=c++17"] + [
            o.encode() for o in extra
        ]
        if (
            nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
            != nvrtc.nvrtcResult.NVRTC_SUCCESS
        ):
            log = b" " * nvrtc.nvrtcGetProgramLogSize(prog)[1]
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        cubin = b" " * nvrtc.nvrtcGetCUBINSize(prog)[1]
        self._check(nvrtc.nvrtcGetCUBIN(prog, cubin)[0], "nvrtcGetCUBIN")
        err, module = self.driver.cuModuleLoadData(cubin)
        self._check(err, "cuModuleLoadData")
        return module

    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError(f"{what} failed: {err}")

    def launch(self, name, grid, block, smem, params):
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        (err,) = self.driver.cuLaunchKernel(
            self.funcs[name],
            grid,
            1,
            1,
            block,
            1,
            1,
            smem,
            stream,
            ctypes.addressof(argv),
            0,
        )
        self._check(err, f"launch {name}")


def nvrtc_supported() -> bool:
    """Whether NvrtcModule can build and launch its sm_90a programs here: SM90 with cuda-python's NVRTC 12+."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401

        # sm_90a targets need NVRTC 12; the library loads at this first call.
        return nvrtc.nvrtcVersion()[1] >= 12
    except (ImportError, OSError, RuntimeError):
        return False
