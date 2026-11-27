# SPDX-License-Identifier: Apache-2.0
"""Muse Spark SM90 NVFP4 W4A16 experts (csrc/muse_spark/sm90_moe.cu); integration in srt/layers/muse_spark."""

import functools

from sglang.kernels.jit.torch_extension import load_torch_extension


@functools.lru_cache(maxsize=None)
def load(b4fin: bool):
    """b4fin: the MOE_B4FIN build (17..32 rows)."""
    flags = [
        "-O3",
        "-gencode=arch=compute_90a,code=sm_90a",
        *(["-DMOE_B4FIN=1"] if b4fin else []),
    ]
    return load_torch_extension("muse_spark_sm90_moe", "muse_spark/sm90_moe", flags)


def run(b4fin: bool, *args) -> None:
    load(b4fin).muse_sm90_moe_run(*args)
