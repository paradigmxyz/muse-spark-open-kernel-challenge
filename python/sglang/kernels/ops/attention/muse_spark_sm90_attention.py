# SPDX-License-Identifier: Apache-2.0
"""Muse Spark SM90 decode/verify attention (csrc/muse_spark/sm90_attention.cu); integration in srt/layers/muse_spark."""

import functools

from sglang.kernels.jit.torch_extension import load_torch_extension


@functools.lru_cache(maxsize=None)
def load():
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"]
    return load_torch_extension(
        "muse_spark_sm90_attention", "muse_spark/sm90_attention", flags
    )


def run(*args) -> None:
    load().run(*args)
