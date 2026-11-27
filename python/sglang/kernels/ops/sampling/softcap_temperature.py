"""Fuse only the two FP32 transforms, retaining stock top-k selection."""

import logging

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.language.extra import libdevice
from triton.runtime.errors import OutOfResources

_ADMISSION = {}
logger = logging.getLogger(__name__)


@triton.jit
def _softcap_temperature_kernel(
    logits_ptr,
    temperatures_ptr,
    width,
    tokens_per_request,
    softcapping_value,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(logits_ptr + row * width + cols, mask=cols < width, other=0.0)
    # Keep the existing softcap kernel's operations verbatim. div_rn is a
    # rounding boundary, not a reciprocal or a combined (softcap / temperature).
    x = x / softcapping_value
    x = libdevice.tanh(x)
    x = x * softcapping_value
    temperature = tl.load(temperatures_ptr + row // tokens_per_request)
    x = tl.div_rn(x, temperature)
    tl.store(logits_ptr + row * width + cols, x, mask=cols < width)


def _launch(logits, softcap, temperatures):
    rows, width = logits.shape
    _softcap_temperature_kernel[(rows, triton.cdiv(width, 1024))](
        logits,
        temperatures,
        width,
        rows // temperatures.numel(),
        softcap,
        BLOCK_SIZE=1024,
        enable_fp_fusion=False,
    )


def try_fused_softcap_temperature_(logits, softcap, temperatures, reference_softcap):
    """Admit once per eager stream/shape against the actual stock transforms.

    Unadmitted CUDA graphs and unsupported layouts remain stock. Admission uses
    scratch, compares integer views (including signed zero / NaN payloads), and
    never changes input on rejection. Admitted serving calls run only one pass;
    there is no per-call reference execution or equality synchronization.
    """
    if (
        not logits.is_cuda
        or logits.dtype != torch.float32
        or logits.ndim != 2
        or not logits.is_contiguous()
        or temperatures.device != logits.device
        or temperatures.dtype != torch.float32
        or not temperatures.is_contiguous()
        or temperatures.numel() == 0
        or logits.shape[0] == 0
        or logits.shape[1] == 0
        or logits.shape[0] % temperatures.numel()
        or not softcap
    ):
        return False
    with torch.cuda.device(logits.device):
        stream = torch.cuda.current_stream(logits.device)
        key = (
            logits.device,
            stream,
            tuple(logits.shape),
            temperatures.numel(),
            softcap,
        )
        admitted = _ADMISSION.get(key)
        if admitted is False:
            return False
        if admitted is True:
            _launch(logits, softcap, temperatures)
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            candidate = logits.clone()
            _launch(candidate, softcap, temperatures)
            reference = logits.clone()
            reference_softcap(reference, softcap)
            reference.view(temperatures.numel(), -1, logits.shape[1]).div_(
                temperatures.view(-1, 1, 1)
            )
            admitted = torch.equal(
                candidate.view(torch.int32), reference.view(torch.int32)
            )
            if not admitted:
                logger.warning(
                    "DFLASH softcap/temperature bitwise gate rejected shape %s; "
                    "retaining stock transforms",
                    tuple(logits.shape),
                )
        except (CompilationError, OutOfResources, torch.OutOfMemoryError) as error:
            logger.warning(
                "DFLASH softcap/temperature preparation failed for shape %s: %s; "
                "retaining stock transforms",
                tuple(logits.shape),
                error,
            )
            admitted = False
        _ADMISSION[key] = admitted
        if admitted:
            logits.copy_(candidate)
        return admitted
