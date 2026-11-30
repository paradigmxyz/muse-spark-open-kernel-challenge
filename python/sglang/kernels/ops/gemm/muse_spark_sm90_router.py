# SPDX-License-Identifier: Apache-2.0
"""Muse Spark SM90 MoE router GEMM (csrc/muse_spark/sm90_router.cu); integration in srt/layers/muse_spark."""

import functools

from sglang.kernels.jit.torch_extension import load_torch_extension

_RK_QS = 6  # rk pipeline stages (24 KB of shared memory each)


@functools.lru_cache(maxsize=None)
def load():
    flags = [
        "-O3",
        "-std=c++20",
        "-gencode=arch=compute_90a,code=sm_90a",
        f"-DRK_QS={_RK_QS}",
    ]
    return load_torch_extension(
        "muse_spark_sm90_router", "muse_spark/sm90_router", flags
    )


def rr_small(*args) -> int:
    """Up to 32 rows; returns the launch status."""
    return load().rr_small(*args)


def rk(*args) -> None:
    load().rk(*args)
