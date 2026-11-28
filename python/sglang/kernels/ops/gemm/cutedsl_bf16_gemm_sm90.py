"""CuTe DSL low-M BF16 GEMM for SM90 (warp split-K)."""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
    WarpSplitKTactic,
    default_tactic,
    run_warp_splitk_dense,
    validate_inputs,
)
from sglang.srt.utils.common import direct_register_custom_op

logger = logging.getLogger(__name__)

_MAX_TOKENS = 32

_compiled_tactics: Dict[Tuple[int, int, int, int], Optional[WarpSplitKTactic]] = {}
_build_lock = threading.Lock()
_warned_build_failure = False


def use_cutedsl_bf16_gemm_sm90(
    m: int, n: int, k: int, device_index: Optional[int] = None
) -> bool:
    if not 1 <= m <= _MAX_TOKENS:
        return False
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _compiled_tactics.get((device_index, m, n, k)) is not None


def cutedsl_bf16_gemm_sm90_supports(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.dim() == 2
        and weight.dim() == 2
        and x.stride() == (x.shape[1], 1)
        and weight.stride() == (weight.shape[1], 1)
        and x.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
    )


def precompile_cutedsl_bf16_gemm_sm90(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not cutedsl_bf16_gemm_sm90_supports(x, weight):
        return False
    m, k = x.shape
    n = weight.shape[0]
    if not 1 <= m <= _MAX_TOKENS:
        return False
    key = (x.get_device(), m, n, k)
    with _build_lock:
        if key not in _compiled_tactics:
            _compiled_tactics[key] = _build(x, weight)
        return _compiled_tactics[key] is not None


def _build(x: torch.Tensor, weight: torch.Tensor) -> Optional[WarpSplitKTactic]:
    m, k = x.shape
    n = weight.shape[0]
    with torch.cuda.device(x.device):
        try:
            tactic = default_tactic(m, n, k)
        except ValueError:
            return None
        try:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            run_warp_splitk_dense(x, weight.t(), out, True, tactic)
            torch.cuda.current_stream(x.device).synchronize()
        except Exception as e:  # noqa: BLE001 - any build failure falls back to cuBLAS
            _warn_build_failure(m=m, n=n, k=k, error=e)
            return None
    return tactic


def _warn_build_failure(*, m: int, n: int, k: int, error: Exception) -> None:
    global _warned_build_failure
    log = logger.debug if _warned_build_failure else logger.warning
    _warned_build_failure = True
    log(
        "CuTe DSL warp split-K GEMM failed to build for M=%d N=%d K=%d (%s: %s); "
        "this shape uses cuBLAS; further build failures are logged at debug level.",
        m,
        n,
        k,
        type(error).__name__,
        error,
    )


def _operands_supported(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    try:
        validate_inputs(x, weight.t(), out)
    except ValueError:
        return False
    return True


def _sm90_bf16_gemm_out_run(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> None:
    assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
    assert x.ndim == 2 and weight.ndim == 2 and out.dtype == torch.bfloat16
    assert out.shape == (x.shape[0], weight.shape[0])
    if x.shape[0] == 0:
        return None
    key = (x.get_device(), x.shape[0], weight.shape[0], weight.shape[1])
    tactic = _compiled_tactics.get(key)
    if bias is None and tactic is not None and _operands_supported(x, weight, out):
        run_warp_splitk_dense(x, weight.t(), out, True, tactic)
        return None
    if bias is None:
        torch.mm(x, weight.t(), out=out)
    else:
        torch.addmm(bias, x, weight.t(), out=out)
    return None


def _sm90_bf16_gemm_run(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    _sm90_bf16_gemm_out_run(x, weight, out, bias)
    return out


def _sm90_bf16_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _sm90_bf16_gemm_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> None:
    return None


direct_register_custom_op(
    op_name="cutedsl_sm90_bf16_gemm",
    op_func=_sm90_bf16_gemm_run,
    mutates_args=[],
    fake_impl=_sm90_bf16_gemm_fake,
)

direct_register_custom_op(
    op_name="cutedsl_sm90_bf16_gemm_out",
    op_func=_sm90_bf16_gemm_out_run,
    mutates_args=["out"],
    fake_impl=_sm90_bf16_gemm_out_fake,
)


@debug_kernel_api
def cutedsl_bf16_gemm_sm90(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return torch.ops.sglang.cutedsl_sm90_bf16_gemm(x, weight, bias)


@debug_kernel_api
def cutedsl_bf16_gemm_sm90_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    torch.ops.sglang.cutedsl_sm90_bf16_gemm_out(x, weight, out, bias)
    return out
