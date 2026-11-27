from typing import Optional

import torch
import triton
import triton.language as tl

_MIN_TOKENS_FOR_FUSED = 32


@triton.jit
def _ld(x_ptr, ids_ptr, tok, k, offs, mask, TOPK: tl.constexpr, H: tl.constexpr, HAS_IDS: tl.constexpr,
        HAS_ROWS: tl.constexpr):
    base = (tok * TOPK + k) * H
    live = True
    if HAS_ROWS:
        row = tl.load(ids_ptr + tok * TOPK + k)
        live = row >= 0
        base = row.to(tl.int64) * H
    elif HAS_IDS:
        live = tl.load(ids_ptr + tok * TOPK + k) >= 0
    return live, tl.load(x_ptr + base + offs, mask=mask & live, other=0.0)


@triton.jit
def _add(acc, live, x, w, s_ptr, i, H: tl.constexpr, eps, APPLY_NORM: tl.constexpr, HAS_WEIGHT: tl.constexpr,
         WEIGHT_FIRST: tl.constexpr, ROUND_PRODUCT: tl.constexpr):
    if live:
        xf = x.to(tl.float32)
        if APPLY_NORM:
            if HAS_WEIGHT and WEIGHT_FIRST:
                y = xf * w
                var = tl.sum(y * y, axis=0) / H
                y = y * tl.rsqrt(var + eps)
            elif HAS_WEIGHT:
                var = tl.sum(xf * xf, axis=0) / H
                y = xf * tl.rsqrt(var + eps) * w
            else:
                var = tl.sum(xf * xf, axis=0) / H
                y = xf * tl.rsqrt(var + eps)
        else:
            y = xf
        product = y * tl.load(s_ptr + i).to(tl.float32)
        if ROUND_PRODUCT:
            product = product.to(x.dtype).to(tl.float32)
        acc += product
    return acc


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
    HAS_ROWS: tl.constexpr = False,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    w = 1.0
    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    if TOPK == 8:
        # All live rows in flight before the first reduction (same math and order).
        l0, x0 = _ld(x_ptr, ids_ptr, tok, 0, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        l1, x1 = _ld(x_ptr, ids_ptr, tok, 1, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        l2, x2 = _ld(x_ptr, ids_ptr, tok, 2, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        l3, x3 = _ld(x_ptr, ids_ptr, tok, 3, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        l4, x4 = _ld(x_ptr, ids_ptr, tok, 4, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        l5, x5 = _ld(x_ptr, ids_ptr, tok, 5, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        l6, x6 = _ld(x_ptr, ids_ptr, tok, 6, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        l7, x7 = _ld(x_ptr, ids_ptr, tok, 7, offs, mask, TOPK, H, HAS_IDS, HAS_ROWS)
        b = tok * TOPK
        acc = _add(acc, l0, x0, w, s_ptr, b, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)
        acc = _add(acc, l1, x1, w, s_ptr, b + 1, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)
        acc = _add(acc, l2, x2, w, s_ptr, b + 2, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)
        acc = _add(acc, l3, x3, w, s_ptr, b + 3, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)
        acc = _add(acc, l4, x4, w, s_ptr, b + 4, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)
        acc = _add(acc, l5, x5, w, s_ptr, b + 5, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)
        acc = _add(acc, l6, x6, w, s_ptr, b + 6, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)
        acc = _add(acc, l7, x7, w, s_ptr, b + 7, H, eps, APPLY_NORM, HAS_WEIGHT, WEIGHT_FIRST, ROUND_PRODUCT)

    for k in tl.static_range(TOPK * (TOPK != 8)):  # TOPK == 8: unrolled above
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


def fused_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
    round_product: bool = False,
    slot_rows: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.
    slot_rows [tokens, topk]: each slot's row in a compact 2-D expert_output, or -1.
    """
    x = expert_output.contiguous()
    if slot_rows is None:
        tokens, topk, hidden = x.shape
    else:  # compact x, read through slot rows (HAS_ROWS); skips the torch path
        tokens, topk = slot_rows.shape
        assert topk == 8, "slot_rows: top-8 kernel path only"
        hidden = x.shape[-1]
        slot_expert_ids = slot_rows
    if out is None:  # else the [tokens, hidden] destination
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
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores.contiguous(),
        out,
        slot_expert_ids.contiguous() if slot_expert_ids is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        HAS_ROWS=slot_rows is not None,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
