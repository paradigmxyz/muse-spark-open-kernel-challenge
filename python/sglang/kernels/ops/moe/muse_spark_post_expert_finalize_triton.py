from typing import Optional

import torch
import triton
import triton.language as tl

_MIN_TOKENS_FOR_FUSED = 32


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    scale_ids_ptr,
    expert_scales_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    HAS_ROW_MAP: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        slot = tok * TOPK + k
        live = True
        if HAS_ROW_MAP:
            row = tl.load(ids_ptr + slot)
            live = row >= 0
            base = row.to(tl.int64) * H
        else:
            base = slot * H
            if HAS_IDS:
                live = tl.load(ids_ptr + slot) >= 0
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_EXPERT_SCALE:
                expert = tl.load(scale_ids_ptr + slot)
                scale = tl.load(expert_scales_ptr + expert).to(tl.float32)
                # Preserve the input-dtype store of the standalone multiply.
                x = (x * scale).to(x_ptr.dtype.element_ty).to(tl.float32)
                x = tl.where(mask, x, 0.0)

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

            s = tl.load(s_ptr + slot).to(tl.float32)
            product = y * s
            if ROUND_PRODUCT:
                product = product.to(x_ptr.dtype.element_ty).to(tl.float32)
            acc += product

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def fused_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
    round_product: bool = False,
    *,
    slot_row_indices: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    expert_output_scales: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.

    With slot_row_indices, expert_output contains only local routes. The
    [tokens, topk] map supplies an input row index or -1 for each slot.
    out, when supplied, is a caller-owned contiguous [tokens, hidden] tensor.
    With expert_output_scales, slot_expert_ids supplies each mapped row's scale ID.
    """
    x = expert_output.contiguous()
    has_out = out is not None
    if slot_row_indices is None:
        tokens, topk, hidden = x.shape
        if out is None:
            out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
        slot_ids = slot_expert_ids
    else:
        assert out is not None
        assert slot_expert_ids is None or expert_output_scales is not None
        tokens, topk = slot_row_indices.shape
        _, hidden = x.shape
        slot_ids = slot_row_indices
    if expert_output_scales is not None:
        assert slot_row_indices is not None and slot_expert_ids is not None
        assert slot_expert_ids.shape == (tokens, topk)
    if tokens == 0:
        return out
    if (
        tokens < _MIN_TOKENS_FOR_FUSED
        and slot_ids is None
        and not round_product
        and not has_out
    ):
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
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores.contiguous(),
        out,
        slot_ids.contiguous() if slot_ids is not None else x,
        slot_expert_ids.contiguous() if expert_output_scales is not None else x,
        expert_output_scales.contiguous() if expert_output_scales is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        HAS_ROW_MAP=slot_row_indices is not None,
        HAS_EXPERT_SCALE=expert_output_scales is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
