from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl

_MIN_TOKENS_FOR_FUSED = 32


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
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    live_bits = tl.full((), 0, tl.int32)
    if HAS_IDS:
        for k in tl.static_range(TOPK):
            is_k = tl.load(ids_ptr + tok * TOPK + k) >= 0
            live_bits = tl.where(is_k, live_bits | (1 << k), live_bits)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    if not HAS_IDS or live_bits != 0:
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        for k in tl.static_range(TOPK):
            base = (tok * TOPK + k) * H
            live = True
            if HAS_IDS:
                live = (live_bits & (1 << k)) != 0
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
    x = expert_output if expert_output.is_contiguous() else expert_output.contiguous()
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

    if norm_weight is not None and not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()
    if not topk_scores.is_contiguous():
        topk_scores = topk_scores.contiguous()
    if slot_expert_ids is not None and not slot_expert_ids.is_contiguous():
        slot_expert_ids = slot_expert_ids.contiguous()

    block_h = triton.next_power_of_2(hidden)
    pdl_kwargs = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight if norm_weight is not None else x,
        topk_scores,
        out,
        slot_expert_ids if slot_expert_ids is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
        **pdl_kwargs,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
