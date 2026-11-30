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
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    rows_ptr=None,
    HAS_ROW_MAP: tl.constexpr = False,
    SCORE_ROW_STRIDE: tl.constexpr = 0,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if live:
            if HAS_ROW_MAP:
                row = tl.maximum(tl.load(rows_ptr + tok * TOPK + k), 0)
                base = row * H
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

            stride = SCORE_ROW_STRIDE if SCORE_ROW_STRIDE else TOPK
            s = tl.load(s_ptr + tok * stride + k).to(tl.float32)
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
    row_map: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor. With row_map,
    expert_output is [rows, hidden] and the contiguous integer map is [tokens,
    topk]. Rows are clamped to zero as in a prior gather; slot_expert_ids
    controls inactive routes. Clamped rows must index valid expert_output rows.
    The optional out must not alias any input storage.
    """
    has_output = out is not None
    x = expert_output.contiguous()
    if row_map is None:
        tokens, topk, hidden = x.shape
    else:
        if (x.ndim != 2 or row_map.ndim != 2
                or row_map.dtype not in (torch.int32, torch.int64)
                or row_map.device != x.device or not row_map.is_contiguous()
                or tuple(row_map.shape) != tuple(topk_scores.shape)):
            raise ValueError("Unsupported expert output row map")
        tokens, topk = row_map.shape
        hidden = x.shape[1]
    if out is None:
        out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    else:
        inputs = (expert_output, topk_scores, norm_weight, slot_expert_ids, row_map)
        if (out.shape != (tokens, hidden) or out.dtype != x.dtype
                or out.device != x.device or not out.is_contiguous()
                or (tokens != 0 and any(t is not None and out.untyped_storage().data_ptr()
                       == t.untyped_storage().data_ptr() for t in inputs))):
            raise ValueError("Unsupported or aliased finalizer output")
    if tokens == 0:
        return out
    if (tokens < _MIN_TOKENS_FOR_FUSED and slot_expert_ids is None
            and not round_product and row_map is None):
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
        result = y.sum(dim=1).to(x.dtype)
        if has_output:
            out.copy_(result)
            return out
        return result

    score_row_stride = topk_scores.stride(0)
    packed_scores = (
        row_map is not None
        and topk_scores.stride(1) == 1
        and score_row_stride in (2 * topk, hidden // 2 + 2 * topk)
    )
    if not packed_scores:
        topk_scores = topk_scores.contiguous()
    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores,
        out,
        slot_expert_ids.contiguous() if slot_expert_ids is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        rows_ptr=row_map if row_map is not None else x,
        HAS_ROW_MAP=row_map is not None,
        SCORE_ROW_STRIDE=score_row_stride if packed_scores else topk,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
