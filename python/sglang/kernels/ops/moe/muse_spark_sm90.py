# SPDX-License-Identifier: Apache-2.0
"""Muse Spark 1x on Hopper (SM90): MoE, block-glue and attention kernels.

The kernels are ``moe.muse_spark_sm90_<fn>`` / ``attention.muse_spark_sm90_<fn>`` (``KernelBackend.KDA``), implemented
in ``sglang.kernels.kda_kernels.muse_spark_sm90``. Callers check ``available()`` and the model's shapes first and keep
the stock path otherwise.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import KernelBackend

_groups: dict = {}


def available(device: torch.device | None = None) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (
        9,
        0,
    )


def kernels(group: str = "moe") -> SimpleNamespace:
    """The entry points of one group ("moe" or "attention"), resolved once."""
    if group not in _groups:
        from sglang.kernels.kda_kernels import muse_spark_sm90 as impl

        fns = impl.MOE_FNS if group == "moe" else impl.ATTENTION_FNS
        _groups[group] = SimpleNamespace(
            **{
                fn: get_kernel(f"{group}.muse_spark_sm90_{fn}", KernelBackend.KDA)
                for fn in fns
            }
        )
    return _groups[group]


def warmup(**_: object) -> None:
    kernels("moe")
    kernels("attention")
