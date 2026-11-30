# SPDX-License-Identifier: Apache-2.0
"""Muse Spark SM90 prefill experts (csrc/muse_spark/sm90_moe_prefill.cu); integration in srt/layers/muse_spark."""

import functools

from sglang.kernels.jit.torch_extension import load_torch_extension

SMEM = 227 * 1024  # dynamic shared memory per CTA


@functools.lru_cache(maxsize=None)
def load():
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]
    mod = load_torch_extension(
        "muse_spark_sm90_moe_prefill", "muse_spark/sm90_moe_prefill", flags
    )
    mod.moe_prefill_init(SMEM)
    return mod


def route(*args) -> None:
    load().moe_prefill_route(*args)


def gather_plan(*args) -> None:
    load().moe_prefill_gather_plan(*args)


def fused(*args) -> None:
    load().moe_prefill_fused(*args)


def combine(*args) -> None:
    load().moe_prefill_combine(*args)
