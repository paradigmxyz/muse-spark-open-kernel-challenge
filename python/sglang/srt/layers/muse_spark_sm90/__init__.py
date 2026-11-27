"""Muse Spark kernels for SM90 (Hopper), compiled at runtime from the CUDA sources in this package.

Switches (sglang.srt.environ): SGLANG_MUSE_SPARK_SM90_{ATTENTION,MOE,DENSE,SP_PREFILL} and
SGLANG_MUSE_SPARK_EPLB_TOKENS. Every path falls back to the stock implementation when off or unsupported.
"""

import functools

import torch

from sglang.srt.environ import envs


@functools.lru_cache(maxsize=None)
def is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@functools.lru_cache(maxsize=None)
def dense_enabled() -> bool:
    """Small-M BF16 GEMMs, router logits, TP-sharded pooler/unpooler and their norm fusions, DFlash fc."""
    return envs.SGLANG_MUSE_SPARK_SM90_DENSE.get() and is_sm90()
