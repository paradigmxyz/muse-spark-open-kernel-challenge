from __future__ import annotations

import re

from sglang.kernels.kda_kernels.muse_spark_sm90 import ptx_runtime

_INCLUDE = re.compile(r"^\s*#\s*include", re.M)
_PTX: dict[tuple[str, tuple[bytes, ...]], str] = {}


def _flags(
    *, arch: str, std: str, defines: dict | None, options: tuple[str, ...]
) -> tuple[bytes, ...]:
    flags = [f"--gpu-architecture={arch}", f"-std={std}", "-default-device"]
    for name, value in sorted((defines or {}).items()):
        flags.append(f"-D{name}" if value is None else f"-D{name}={value}")
    return tuple(flag.encode() for flag in (*flags, *options))


def _value(result: tuple, what: str):
    status, *values = result
    if int(status):
        raise RuntimeError(f"{what}: NVRTC call failed ({status!r})")
    return values[0] if values else None


def _log(nvrtc, program) -> str:
    log = bytearray(_value(nvrtc.nvrtcGetProgramLogSize(program), "log size"))
    _value(nvrtc.nvrtcGetProgramLog(program, log), "program log")
    return log.decode(errors="replace").strip("\0 \n")


def _compile(source: str, *, name: str, flags: tuple[bytes, ...]) -> str:
    from cuda.bindings import nvrtc

    program = _value(
        nvrtc.nvrtcCreateProgram(source.encode(), name.encode(), 0, [], []), name
    )
    try:
        (status,) = nvrtc.nvrtcCompileProgram(program, len(flags), list(flags))
        if int(status):
            raise RuntimeError(
                f"{name}: NVRTC could not compile it ({status!r})\n"
                f"{_log(nvrtc, program)[:4000]}"
            )
        text = bytearray(_value(nvrtc.nvrtcGetPTXSize(program), name))
        _value(nvrtc.nvrtcGetPTX(program, text), name)
    finally:
        nvrtc.nvrtcDestroyProgram(program)
    return text.decode(errors="replace").rstrip("\0 \n") + "\n"


def compile_ptx(
    source: str,
    *,
    name: str = "kernel.cu",
    defines: dict | None = None,
    options: tuple[str, ...] = (),
    std: str = "c++17",
    arch: str | None = None,
) -> str:
    if _INCLUDE.search(source):
        raise ValueError(f"{name}: #include in a kernel source (no include path)")
    flags = _flags(
        arch=arch or ptx_runtime.target()[1],
        std=std,
        defines=defines,
        options=options,
    )
    key = (source, flags)
    if key not in _PTX:
        _PTX[key] = _compile(source, name=name, flags=flags)
    return _PTX[key]


def build(source: str, tag: str = "cu", **compile_options) -> ptx_runtime.Module:
    ptx = compile_ptx(source, name=f"{tag}.cu", **compile_options)
    return ptx_runtime.load_compiled(ptx, tag)
