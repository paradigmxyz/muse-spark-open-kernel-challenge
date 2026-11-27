"""bf16 RMSNorm, bitwise ``F.rms_norm`` on CUDA, as one PDL-launched pass (``rms_norm_pdl.cuh``).

The first eager call per width compares it with the module's own forward; a mismatch
(e.g. a torch build that reduces in another order) logs once and keeps torch.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# width -> True (bitwise checked) / False (mismatch: torch serves)
_verified: Dict[int, bool] = {}


@cache_once
def _jit_module(hidden_size: int) -> Module:
    args = make_cpp_args(hidden_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_rms_norm_pdl",
        *args,
        cuda_files=["muse_spark/rms_norm_pdl.cuh"],
        cuda_wrappers=[("run", f"MuseRmsNormPdl<{args}>::run")],
    )


def _eligible(x: torch.Tensor, weight) -> bool:
    n = x.shape[-1]
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.is_contiguous()
        and n % 512 == 0
        and x.data_ptr() % 16 == 0
        and weight is not None
        and weight.dtype == torch.bfloat16
        and weight.shape == (n,)
        and weight.is_contiguous()
    )


def _run(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = torch.empty_like(x)
    _jit_module(x.shape[-1]).run(x, weight, y, float(eps))
    return y


def _verify(norm, x: torch.Tensor, weight: torch.Tensor) -> bool:
    gen = torch.Generator(device=x.device).manual_seed(0)
    probe = torch.randn(
        (256, x.shape[-1]), generator=gen, device=x.device, dtype=torch.float32
    ).to(torch.bfloat16)
    ok = all(torch.equal(_run(t, weight, norm.eps), norm(t)) for t in (x, probe))
    if not ok:
        logger.warning(
            "Muse rms_norm_pdl differs from F.rms_norm at width %d; torch serves",
            x.shape[-1],
        )
    return ok


def rms_norm_pdl(norm, x: torch.Tensor) -> torch.Tensor:
    """``norm(x)`` for a ``MuseSpark1xRMSNorm`` ``norm``, via the PDL kernel once verified."""
    weight = norm._get_effective_weight()
    if x.numel() == 0 or not _eligible(x, weight):
        return norm(x)
    n = x.shape[-1]
    state = _verified.get(n)
    if state is None:
        # Verification syncs; under capture torch serves until an eager call checks.
        if torch.cuda.is_current_stream_capturing():
            return norm(x)
        state = _verified[n] = _verify(norm, x, weight)
    return _run(x, weight, norm.eps) if state else norm(x)
