# SPDX-License-Identifier: Apache-2.0
import logging
from functools import lru_cache
from importlib.metadata import version

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.layernorm import RMSNorm


logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _compiled_cute_norm(device: torch.device):
    from sgl_kernel.elementwise import _has_flashinfer

    if not _has_flashinfer or torch.cuda.get_device_capability(device) != (9, 0):
        return None
    try:
        if version("flashinfer-python") != "0.7.2" or version("nvidia-cutlass-dsl") != "4.8.0":
            return None
        from flashinfer.norm import _use_cuda_norm
        from flashinfer.utils import device_support_pdl

        if _use_cuda_norm(device):
            return None
        from .dflash_rank_major_cute import compile_rank_major

        with torch.cuda.device(device):
            return compile_rank_major(device_support_pdl(device))
    except Exception as error:
        logger.warning("Keeping stock draft RMSNorm on %s after CuTe setup failed: %s", device, error)
        return None


def can_normalize_gathered(local: torch.Tensor, norm: RMSNorm, world: int) -> bool:
    return (
        world == 8
        and not torch.compiler.is_dynamo_compiling()
        and local.ndim == 2
        and local.shape[1] == 1024
        and 128 <= local.shape[0] <= 16384
        and local.is_cuda
        and local.dtype == torch.bfloat16
        and local.is_contiguous()
        and type(norm) is RMSNorm
        and norm._forward_method == norm.forward_cuda
        and not norm.cast_x_before_out_mul
        and norm.variance_size_override is None
        and norm._quant_linear is None
        and norm.weight.shape == (8192,)
        and norm.weight.dtype == local.dtype
        and norm.weight.device == local.device
        and norm.weight.is_contiguous()
        and norm.weight.data_ptr() % 16 == 0
        and not is_batch_invariant_mode_enabled()
        and _compiled_cute_norm(local.device) is not None
    )


def normalize_gathered(gathered: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
    rows = gathered.shape[0] // 8
    out = gathered.new_empty((rows, 8192))
    kernel = _compiled_cute_norm(gathered.device)
    kernel(gathered.view(8, rows, 1024), norm.weight, out, rows, norm.variance_epsilon)
    return out
