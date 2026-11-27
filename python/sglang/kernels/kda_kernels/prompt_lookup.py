# SPDX-License-Identifier: Apache-2.0
"""Prompt-lookup drafts for block drafters (``csrc/speculative/prompt_lookup.cu``).

Per request the token history lives on the GPU. ``prompt_lookup`` finds the longest suffix of the history (``nmin``
to 8 tokens) that occurred earlier in the same request and writes the tokens that followed it as the draft;
``hist_fill`` and ``hist_append`` keep the history current after prefill and after each verified step. Drafts only
change what is proposed: verification by the target model is unchanged. JIT-compiled with
``torch.utils.cpp_extension`` on first use.
"""

from __future__ import annotations

from sglang.kernels.kda_kernels import _cuda_source

FNS = ("prompt_lookup", "hist_append", "hist_fill")

_ext = None


def load_ext():
    """Build and cache the extension."""
    global _ext
    if _ext is None:
        from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

        _ext = load_extension_with_recovery(
            name="kda_prompt_lookup",
            sources=[_cuda_source("speculative/prompt_lookup.cu")],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        )
    return _ext


def __getattr__(name: str):
    if name in FNS:
        return getattr(load_ext(), name)
    raise AttributeError(name)


__all__ = ["FNS", "load_ext"]
