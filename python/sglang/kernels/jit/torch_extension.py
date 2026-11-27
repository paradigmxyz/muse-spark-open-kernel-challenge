# SPDX-License-Identifier: Apache-2.0
"""torch C++/CUDA extensions built from kernels/jit/csrc, for kernels whose host side is a pybind module."""

import hashlib
import pathlib

_CSRC = pathlib.Path(__file__).resolve().parent / "csrc"


def load_torch_extension(name: str, stem: str, cuda_flags: list):
    """csrc/<stem>.cpp + .cu, built once per source and flag hash; ranks share the build under a file lock."""
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    srcs = [_CSRC / f"{stem}.{ext}" for ext in ("cpp", "cu")]
    tag = hashlib.md5(
        ("".join(p.read_text() for p in srcs) + repr(cuda_flags)).encode()
    ).hexdigest()[:16]
    return load_extension_with_recovery(
        f"{name}_{tag}", list(map(str, srcs)), extra_cuda_cflags=cuda_flags
    )
