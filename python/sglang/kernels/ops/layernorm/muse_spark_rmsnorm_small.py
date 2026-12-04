"""Weighted RMSNorm for decode-sized bf16 batches on SM90: one row per CTA.

``F.rms_norm`` runs a general layer-norm kernel that takes about 5 us (8 us with
cold caches) for a few rows of a few thousand elements; this one takes under 2 us.
The arithmetic is the same fp32 formula, ``(x * rsqrt(mean(x^2) + eps)) * w``
rounded once to bf16; only the order of the fp32 sum under the mean differs, which
moves about one output element in 1e5 by one bf16 ulp.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Decode and verify batches only: larger batches keep the general kernel.
MAX_TOKENS = 256
_MAX_HIDDEN = 8192
# The self-check allows the sum-order difference (a rare one-ulp change) and no more.
_SELF_CHECK_MAX_REL = 2.0**-6
_SELF_CHECK_MAX_FRACTION = 1e-2

# None until the first eager call has compiled and checked the kernel, then a bool.
_ready: Optional[bool] = None


@triton.jit(do_not_specialize=["eps"])
def _rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x) / H + eps)
    tl.store(out_ptr + row * H + offs, ((x * rstd) * w).to(tl.bfloat16), mask=mask)


def small_rms_norm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (x.is_cuda and weight.is_cuda and x.device == weight.device):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    return (
        x.dim() == 2
        and weight.dim() == 1
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == weight.shape[0]
        and 64 <= x.shape[1] <= _MAX_HIDDEN
        and x.is_contiguous()
        and weight.is_contiguous()
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def small_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """bf16 ``rms_norm(x) * weight`` for ``x: [T, H]``, computed in fp32."""
    hidden = x.shape[1]
    out = torch.empty_like(x)
    block = triton.next_power_of_2(hidden)
    _rmsnorm_kernel[(x.shape[0],)](
        x,
        weight,
        out,
        eps,
        H=hidden,
        BLOCK_H=block,
        num_warps=8 if block >= 2048 else 4,
    )
    return out


def _self_check(x: torch.Tensor, weight: torch.Tensor, eps: float) -> Optional[bool]:
    """Compile, then compare with the general kernel on the caller's own input.

    None when this input cannot decide (non-finite values): a later call checks again.
    """
    try:
        want = torch.nn.functional.rms_norm(x, (x.shape[1],), weight, eps).float()
        if not bool(torch.isfinite(want).all()):
            return None
        diff = (small_rms_norm(x, weight, eps).float() - want).abs()
        bound = _SELF_CHECK_MAX_REL * want.abs().clamp_min(1e-30)
        changed = float((diff > 0).float().mean())
        if bool((diff > bound).any()) or changed > _SELF_CHECK_MAX_FRACTION:
            raise RuntimeError("result differs from the general kernel")
        return True
    except Exception as e:  # compile or runtime failure: keep the general kernel
        logger.warning("MuseSpark small RMSNorm disabled (%s)", e)
        return False


def small_rms_norm_or_none(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> Optional[torch.Tensor]:
    """The norm through this kernel where it applies, else None (the caller's kernel).

    The first eligible eager call compiles and self-checks the kernel; while a CUDA
    graph is being captured the answer is None until that has happened.
    """
    global _ready
    if _ready is False or not small_rms_norm_supported(x, weight):
        return None
    if _ready is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        _ready = _self_check(x, weight, eps)
        if not _ready:
            return None
    return small_rms_norm(x, weight, eps)
