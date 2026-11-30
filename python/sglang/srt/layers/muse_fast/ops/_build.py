
from __future__ import annotations

import functools
import hashlib
import os

_CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc")
_CUDA_FLAGS = (
    "-O3",
    "-gencode=arch=compute_90a,code=sm_90a",
    "-std=c++20",
    "--expt-relaxed-constexpr",
    "-DNDEBUG",
)


def csrc_text(name: str) -> str:
    with open(os.path.join(_CSRC, name)) as f:
        return f.read()


@functools.lru_cache(maxsize=None)
def load_ext(group: str, files: tuple, cflags: tuple = (), ldflags: tuple = ()):
    from torch.utils.cpp_extension import load_inline

    src = "\n".join([csrc_text("common.cuh")] + [csrc_text(f) for f in files])
    flags = tuple(_CUDA_FLAGS) + tuple(cflags)
    digest = hashlib.sha1((src + repr(flags) + repr(ldflags)).encode()).hexdigest()[:12]
    return load_inline(
        name=f"muse_fast_{group}_{digest}",
        cpp_sources="",
        cuda_sources=src,
        extra_cuda_cflags=list(flags),
        extra_ldflags=list(ldflags),
        with_cuda=True,
        verbose=bool(os.environ.get("SGLANG_MUSE_FAST_VERBOSE_BUILD")),
    )
