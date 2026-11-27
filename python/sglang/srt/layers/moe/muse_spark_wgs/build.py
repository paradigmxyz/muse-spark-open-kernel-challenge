# Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0); see __init__.py for the
# retained NOTICE and the list of changes.
"""Assemble the WGS kernel source from csrc/ and build it in a bounded child process.

The build child runs this file by path, so it imports only the standard library and torch.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

_CSRC = Path(__file__).resolve().parent / "csrc"
# One translation unit: the parts in this order.
_CUDA_PARTS = (
    "wgs_common.cuh",
    "wgs_pipeline.cuh",
    "wgs_kernel.cuh",
    "wgs_launch.cu",
    "wgs_grouped.cu",
)
_CPP_PART = "wgs_api.h"
# Every csrc file starts with a license header that ends at this line; the header is not compiled, and a file
# without exactly one such line is refused (a truncated or foreign file fails the build instead of compiling).
_HEADER_END = "// clang-format off\n"
# Part of the compiled module (TORCH_EXTENSION_NAME and the build directory).
_EXT_PREFIX = "sgl_muse_wgs_moe"
_FUNCTIONS = ("wgs_moe_forward", "wgs_grouped_forward")

# Arbitrary bound on the out-of-process build: a compiler hang, or another process holding torch's build lock.
BUILD_TIMEOUT_S = 1200

# Compiled extensions keyed by their define tuple (code only, never weights or outputs).
_EXTS: dict = {}
_LOADED: dict = {}


class StartupDeadline(RuntimeError):
    """The per-layer startup deadline passed; this layer and every later one keeps stock."""


def _strip_header(text: str, name: str) -> str:
    head, sep, body = text.partition(_HEADER_END)
    if not sep or _HEADER_END in body:
        raise RuntimeError(
            f"{name}: want exactly one '{_HEADER_END.strip()}' header line"
        )
    return body


def cuda_source() -> str:
    """The kernel source exactly as compiled (raises OSError if a part is missing or unreadable)."""
    parts = [
        _strip_header((_CSRC / n).read_text(encoding="ascii"), n) for n in _CUDA_PARTS
    ]
    return "".join(parts)


def cpp_source() -> str:
    return _strip_header((_CSRC / _CPP_PART).read_text(encoding="ascii"), _CPP_PART)


def kernel_defines(*, prmt: bool, sc6: bool) -> tuple:
    """The define tuple of a layer's one build: the weights' scale decode (see wgs_common.cuh)."""
    return (("-DWGS_PRMT_SCALES=1",) if prmt else ()) + (
        ("-DWGS_SC6_SCALES=1",) if sc6 else ()
    )


def extension_name(defines: tuple, cuda_src: str, arch: str) -> str:
    tag = (
        "_".join(d.replace("=", "").replace("-D", "").lower() for d in defines)
        or "main"
    )
    if len(tag) > 100:  # long module names break the PyInit symbol: hash them
        tag = "h" + hashlib.sha1(tag.encode()).hexdigest()[:16]
    return f"{_EXT_PREFIX}_{hashlib.sha1(cuda_src.encode()).hexdigest()[:8]}_{tag}_sm{arch}"


def _cuda_cflags(defines: tuple, arch: str) -> list:
    return [
        "-O3",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        "-lineinfo",
        *defines,
    ]


def _ext(defines):
    """Compile (once per define tuple) and return the extension; run in the build child."""
    defines = tuple(defines)
    if defines not in _EXTS:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        cuda_src = cuda_source()
        _EXTS[defines] = load_inline(
            name=extension_name(defines, cuda_src, arch),
            cpp_sources=cpp_source(),
            cuda_sources=cuda_src,
            functions=list(_FUNCTIONS),
            extra_cuda_cflags=_cuda_cflags(defines, arch),
            verbose=False,
        )
    return _EXTS[defines]


# Run by the build child: compile through _ext (load_inline) and report the library it imported.
_CHILD_SRC = (
    "import importlib.util, json, sys\n"
    "spec = importlib.util.spec_from_file_location('wgs_build_child', sys.argv[1])\n"
    "m = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(m)\n"
    "ext = m._ext(tuple(sys.argv[2:]))\n"
    "print('WGS_BUILT ' + json.dumps({'name': ext.__name__, 'file': ext.__file__}), flush=True)\n"
)


def _child_build(defines: tuple, timeout_s: float) -> tuple:
    """Compile in a child process group under a deadline; return (module name, library path)."""
    if timeout_s <= 0:
        raise StartupDeadline("no time left for the extension build")
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD_SRC, __file__, *defines],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out, _ = child.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        raise StartupDeadline(
            f"extension build exceeded {timeout_s:.0f}s (child process group killed)"
        ) from None
    text = out.decode(errors="replace")
    if child.returncode != 0:
        tail = text.strip().splitlines()[-3:]
        raise RuntimeError(
            f"extension build failed (rc {child.returncode}): {' | '.join(tail)}"
        )
    reports = [
        ln[len("WGS_BUILT ") :]
        for ln in text.splitlines()
        if ln.startswith("WGS_BUILT ")
    ]
    if len(reports) != 1:
        raise RuntimeError(f"extension build child reported {len(reports)} libraries")
    rec = json.loads(reports[0])
    return rec["name"], rec["file"]


def _import_built(name: str, path: str):
    """Import-only load of the child's library: no load_inline, ninja or build lock in this process."""
    src_tag = hashlib.sha1(cuda_source().encode()).hexdigest()[:8]
    if (
        not name.startswith(f"{_EXT_PREFIX}_{src_tag}_")
        or os.path.basename(path).split(".")[0] != name
    ):
        raise RuntimeError(
            f"build child reported {name} at {path}, not this source's library"
        )
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or not isinstance(
        spec.loader, importlib.machinery.ExtensionFileLoader
    ):
        raise RuntimeError(f"{path} is not an extension library")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_kernel(defines: tuple, *, deadline: float):
    """The extension for one define tuple: built once per process by the bounded child, then imported."""
    if defines not in _LOADED:
        name, path = _child_build(
            defines, timeout_s=min(BUILD_TIMEOUT_S, deadline - time.monotonic())
        )
        _LOADED[defines] = _import_built(name, path)
    return _LOADED[defines]
