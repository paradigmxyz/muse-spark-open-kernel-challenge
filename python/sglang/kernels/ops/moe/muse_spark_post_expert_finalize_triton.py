import logging
import os
import re
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError

from sglang.srt.environ import envs

_MIN_TOKENS_FOR_FUSED = 32
logger = logging.getLogger(__name__)
_pdl_unsupported_devices: set[torch.device] = set()
_pdl_verified_devices: set[torch.device] = set()
_device_capabilities: dict[torch.device, tuple[int, int]] = {}


def _use_triton_pdl(expert_output: torch.Tensor) -> bool:
    if (
        not expert_output.is_cuda
        or torch.version.hip is not None
        or os.environ.get("TRITON_INTERPRET") == "1"
        or not envs.SGLANG_ENABLE_MUSE_SPARK_TRITON_FINALIZE_PDL.get()
        or expert_output.device in _pdl_unsupported_devices
    ):
        return False
    if (
        expert_output.device not in _pdl_verified_devices
        and torch.cuda.is_current_stream_capturing()
    ):
        return False
    cuda = getattr(getattr(tl, "extra", None), "cuda", None)
    if not all(
        callable(getattr(cuda, name, None))
        for name in ("gdc_wait", "gdc_launch_dependents")
    ):
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions
    except ImportError:
        return False
    if "launch_pdl" not in getattr(CUDAOptions, "__dataclass_fields__", {}):
        return False
    capability = _device_capabilities.get(expert_output.device)
    if capability is None:
        capability = torch.cuda.get_device_capability(expert_output.device)
        _device_capabilities[expert_output.device] = capability
    return capability[0] >= 9


def _is_pdl_compatibility_error(error: Exception) -> bool:
    if not isinstance(error, (TypeError, CompilationError, RuntimeError)):
        return False
    # CompilationError.__str__ includes source excerpts, which can mention GDC
    # even when an unrelated instruction failed to compile.
    feature = (
        r"(?:launch_pdl|gdc_wait|gdc_launch_dependents|"
        r"grid_dependency_wait|grid_dependency_launch_dependents|"
        r"griddepcontrol\.(?:wait|launch_dependents)|"
        r"ProgrammaticStreamSerialization)"
    )
    pattern = (
        rf"(?:unexpected keyword argument|has no attribute)\s+['\"]{feature}['\"]"
        rf"|\b{feature}['\"]?\s+(?:is\s+)?(?:unsupported|not supported)\b"
        rf"|(?:unsupported|unknown|unrecogni[sz]ed|invalid)\s+"
        rf"(?:(?:keyword argument|option|operation|function|intrinsic|instruction|"
        rf"launch attribute)\s+)?"
        rf"['\"]?{feature}\b"
    )
    diagnostic = error
    while diagnostic is not None:
        message = (
            diagnostic.error_message or ""
            if isinstance(diagnostic, CompilationError)
            else str(diagnostic)
        )
        if re.search(pattern, message, re.IGNORECASE):
            return True
        if isinstance(diagnostic, RuntimeError) and re.search(
            r"\bCUDA_ERROR_INVALID_VALUE\b", message
        ):
            return True
        diagnostic = diagnostic.__cause__
    return False


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            product = y * s
            if ROUND_PRODUCT:
                product = product.to(x_ptr.dtype.element_ty).to(tl.float32)
            acc += product

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
    round_product: bool = False,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.
    """
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    if tokens < _MIN_TOKENS_FOR_FUSED and slot_expert_ids is None and not round_product:
        y = x
        if apply_norm:
            f = y.float()
            if norm_weight is not None and weight_first:
                f = f * norm_weight.float()
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
            elif norm_weight is not None:
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
                f = f * norm_weight.float()
            else:
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
            y = f
        else:
            y = y.float()
        y = y * topk_scores.float().unsqueeze(-1)
        return y.sum(dim=1).to(x.dtype)

    block_h = triton.next_power_of_2(hidden)
    use_pdl = _use_triton_pdl(x)
    args = (
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores.contiguous(),
        out,
        slot_expert_ids.contiguous() if slot_expert_ids is not None else x,
    )
    kwargs = {
        "TOPK": topk,
        "H": hidden,
        "eps": eps,
        "APPLY_NORM": apply_norm,
        "HAS_WEIGHT": norm_weight is not None,
        "WEIGHT_FIRST": weight_first,
        "HAS_IDS": slot_expert_ids is not None,
        "ROUND_PRODUCT": round_product,
        "BLOCK_H": block_h,
        "num_warps": 8 if block_h >= 4096 else 4,
        "num_stages": 2,
    }
    kernel = _post_expert_norm_weighted_sum_kernel[(tokens,)]
    if x.is_cuda and torch.cuda.is_current_stream_capturing():
        # Capture never probes or retries a launch option.
        kernel(
            *args,
            **kwargs,
            USE_PDL=use_pdl,
            **({"launch_pdl": True} if use_pdl else {}),
        )
        return out
    try:
        kernel(
            *args,
            **kwargs,
            USE_PDL=use_pdl,
            **({"launch_pdl": True} if use_pdl else {}),
        )
    except (TypeError, CompilationError, RuntimeError) as error:
        if not use_pdl or not _is_pdl_compatibility_error(error):
            raise
        _pdl_verified_devices.discard(x.device)
        if x.device not in _pdl_unsupported_devices:
            _pdl_unsupported_devices.add(x.device)
            logger.warning(
                "Disabling Muse Spark Triton finalize PDL on %s: %s",
                x.device,
                error,
            )
        kernel(*args, **kwargs, USE_PDL=False)
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
