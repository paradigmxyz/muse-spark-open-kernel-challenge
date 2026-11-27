# SPDX-License-Identifier: Apache-2.0
"""Prompt-lookup drafts: ``speculative.prompt_lookup``, ``speculative.prompt_lookup_hist_append`` and
``speculative.prompt_lookup_hist_fill`` (``KernelBackend.KDA``), implemented in
``sglang.kernels.kda_kernels.prompt_lookup``."""

from __future__ import annotations

from types import SimpleNamespace

from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import KernelBackend

_kernels = None


def kernels() -> SimpleNamespace:
    """The entry points, resolved once."""
    global _kernels
    if _kernels is None:
        _kernels = SimpleNamespace(
            prompt_lookup=get_kernel("speculative.prompt_lookup", KernelBackend.KDA),
            hist_append=get_kernel(
                "speculative.prompt_lookup_hist_append", KernelBackend.KDA
            ),
            hist_fill=get_kernel(
                "speculative.prompt_lookup_hist_fill", KernelBackend.KDA
            ),
        )
    return _kernels


def warmup(**_: object) -> None:
    kernels()
