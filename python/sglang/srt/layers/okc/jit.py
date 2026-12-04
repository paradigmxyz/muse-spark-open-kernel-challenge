# SPDX-License-Identifier: Apache-2.0
"""Build the .cu sources next to this file once per node with torch's load_inline.

The build directory is keyed by the source hash and shared by all TP ranks: torch's cpp_extension serializes builds
of one directory with a file lock, so rank 0 compiles and the others load the result. Never called inside a CUDA graph
capture (callers build in process_weights_after_loading).
"""

import contextlib
import fcntl
import hashlib
import logging
import os
import time

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODS = {}


def _root() -> str:
    base = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "torch_extensions")
    return os.path.join(base, "sglang_okc")


@contextlib.contextmanager
def _locked(path: str):
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build(name: str, cu_files, cpp_decls: str, functions, cuda_flags=(), defines=(), ldflags=()):
    import torch
    from torch.utils.cpp_extension import load_inline

    if isinstance(cu_files, str):
        cu_files = [cu_files]
    key = (name, tuple(cu_files), tuple(cuda_flags), tuple(defines), tuple(ldflags))
    if key in _MODS:
        return _MODS[key]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"okc: {name} must be built before CUDA graph capture")
    def define_line(value):
        name, sep, setting = value.partition("=")
        return f"#define {name} {setting if sep else 1}\n"

    src = "".join(define_line(d) for d in defines)
    for f in cu_files:
        with open(os.path.join(_HERE, f)) as fh:
            src += fh.read() + "\n"
    digest = hashlib.sha256(
        "\0".join([src, cpp_decls, *cuda_flags, *ldflags, torch.__version__]).encode()
    ).hexdigest()[:16]
    build_dir = os.path.join(_root(), f"{name}_{digest}")
    os.makedirs(build_dir, exist_ok=True)
    t0 = time.time()
    default_flags = [
        "-O3",
        "-gencode=arch=compute_90a,code=sm_90a",
        "-std=c++20",
        "--use_fast_math",
    ]
    with _locked(os.path.join(build_dir, "okc.lock")):
        mod = load_inline(
            name=f"okc_{name}_{digest}",
            cpp_sources=[cpp_decls],
            cuda_sources=[src],
            functions=list(functions),
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=list(cuda_flags) or default_flags,
            extra_ldflags=list(ldflags) or None,
            build_directory=build_dir,
            verbose=False,
        )
    logger.info("okc: %s ready in %.1fs (%s)", name, time.time() - t0, build_dir)
    _MODS[key] = mod
    return mod
