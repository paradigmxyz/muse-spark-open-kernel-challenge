# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""In-place released DFlash2 score transform, preserving each FP32 rounding."""
from functools import lru_cache
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@lru_cache(maxsize=None)
def is_hopper(device_index):
    # CUDA device metadata only, fixed after runtime initialization.
    return torch.cuda.get_device_capability(device_index)[0] == 9


@tr.jit
def _unary(X, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0)
    x = x * .1767766952966369
    # Torch's scalar FP32 division by 20 multiplies by its FP32 reciprocal.
    x = x * .05
    y = libdevice.tanh(x)
    # The pinned Torch tanh preserves subnormals; linked libdevice flushes them.
    # tanh rounds to its input throughout this range. Preserve signed zero too.
    y = tl.where(tl.abs(x) < 1.1754943508222875e-38, x, y)
    y = y * 20.
    tl.store(X + i, y, i < N)


def transform(logits):
    _unary[tr.cdiv(logits.numel(), 256),](logits, logits.numel(), 256, num_warps=4, enable_fp_fusion=False)
    return logits
