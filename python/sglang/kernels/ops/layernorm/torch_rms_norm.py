"""BF16 RMSNorm on CUDA with the operation order, and so the bits, of ``F.rms_norm``."""

import logging
from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

logger = logging.getLogger(__name__)

_build_failed = False


@cache_once
def _jit_module(iters: int):
    args = make_cpp_args(iters, is_arch_support_pdl())
    return load_jit(
        "torch_rms_norm",
        *args,
        cuda_files=["muse_spark/torch_rms_norm.cuh"],
        cuda_wrappers=[("run", f"TorchRmsNorm<{args}>::run")],
    )


def _fits(t: torch.Tensor) -> bool:
    return t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 8 == 0


def torch_rms_norm(x, weight, eps) -> Optional[torch.Tensor]:
    """``F.rms_norm(x, (x.shape[-1],), weight, eps)``, or None where PyTorch does
    not take its vectorized kernel, the row is longer than 8192 or the kernel
    does not build here."""
    global _build_failed
    hidden = x.shape[-1] if x.dim() else 0
    if _build_failed or not (x.is_cuda and x.numel() and _fits(x)) or torch.version.hip:
        return None
    if hidden % 4 or not 0 < hidden <= 8192:
        return None
    if weight is not None and not (
        weight.shape == (hidden,) and weight.device == x.device and _fits(weight)
    ):
        return None
    out = torch.empty_like(x)
    iters = 1 << max(0, (hidden - 1).bit_length() - 9)
    try:
        run = _jit_module(iters).run
    except Exception as error:  # noqa: BLE001
        # Only an eager call falls back, so a captured graph never holds both kernels.
        if torch.cuda.is_current_stream_capturing():
            raise
        _build_failed = True
        logger.warning("BF16 RMSNorm kernel unavailable, keeping F.rms_norm: %s", error)
        return None
    run(x.view(-1, hidden), out.view(-1, hidden), weight, float(eps))
    return out
