"""Muse dense projection dispatch and TP row splitting."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.ops.gemm.hopper_bf16_gemv import (
    can_use_hopper_bf16_decode_gemm,
    hopper_bf16_decode_gemm,
)
from sglang.srt.layers.communication.muse_spark_workspace import _row_share
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    bf16_gemm_dispatch,
)
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils import is_cpu

_is_cpu = is_cpu()
logger = logging.getLogger(__name__)

# The merged router's minimum (models/muse_spark.py): row sharding needs that router.
_ROW_PARALLEL_PROJ_MIN_TOKENS = 513


def _use_row_parallel_proj(x, weight):
    if _is_cpu or x.dim() != 2 or x.shape[0] < _ROW_PARALLEL_PROJ_MIN_TOKENS:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if getattr(get_forward(), "sp_active", False):
        return False  # SP already shards the rows
    world_size = get_parallel().tp_group.world_size
    return world_size > 1 and x.shape[0] % world_size == 0


def _row_parallel_proj(x, weight):
    """Project this rank's equal row share, then gather the replicated result."""
    local = bf16_gemm_dispatch(_row_share(x), weight, None)
    output = local.new_empty((x.shape[0], local.shape[1]))
    get_parallel().tp_group.all_gather_into_tensor(output, local.contiguous())
    return output


# Hopper: BF16 operands, FP32 accumulation, one launch at 16..32 rows.
_WARP_SPLITK_MIN_TOKENS = 16
_WARP_SPLITK_MAX_TOKENS = 32
# Above 16 rows, [N, K] maps to (N tile, M tile, K tile, stages, B warps); other cases use
# the kernel's default.
_WARP_SPLITK_TACTICS = {(8192, 1024): (32, 32, 128, 4, 2), (1024, 4096): (16, 16, 256, 8, 2)}
_warp_splitk_unavailable = False  # process-wide build/launch failure latch


def _warp_splitk_gemm(x, weight):
    """Return x @ weight.T, or None to preserve the caller's fallback."""
    global _warp_splitk_unavailable
    if _warp_splitk_unavailable or not (
        x.dim() == 2
        and weight.dim() == 2
        and _WARP_SPLITK_MIN_TOKENS <= x.shape[0] <= _WARP_SPLITK_MAX_TOKENS
        and x.shape[1] == weight.shape[1]
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
        and not (x.requires_grad or weight.requires_grad)
        and not torch.compiler.is_compiling()
        and torch.cuda.get_device_capability(x.device)[0] == 9  # Hopper
    ):
        return None
    try:
        from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
            default_tactic,
            run_warp_splitk_dense,
        )

        tuned = x.shape[0] > 16 and _WARP_SPLITK_TACTICS.get(tuple(weight.shape))
        tactic = (
            WarpSplitKTactic(*tuned)
            if tuned
            else default_tactic(x.shape[0], *weight.shape)
        )
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
        # Validates the operands and the tactic, builds on first use, launches.
        return run_warp_splitk_dense(x, weight.t(), out, True, tactic)
    except ValueError:  # no tiling of this GEMM
        return None
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:  # no CuTe DSL, or the kernel does not build or launch
        _warp_splitk_unavailable = True
        logger.warning("The warp split-K GEMM is unavailable.", exc_info=True)
        return None


class MuseSpark1xDenseLinearMethod(UnquantizedLinearMethod):
    """Hopper projections with stock fallbacks and collectives."""

    def apply(
        self,
        layer,
        x,
        bias=None,
    ):
        if bias is None:
            out = _warp_splitk_gemm(x, layer.weight)
            if out is not None:
                return out
            if can_use_hopper_bf16_decode_gemm(x, layer.weight):
                return hopper_bf16_decode_gemm(x, layer.weight)
        return super().apply(layer, x, bias)
