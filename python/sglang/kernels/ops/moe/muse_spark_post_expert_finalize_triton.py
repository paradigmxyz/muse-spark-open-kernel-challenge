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
    HAS_ROWS: tl.constexpr,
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
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if HAS_ROWS:
            row = tl.load(ids_ptr + tok * TOPK + k)
            live = row >= 0
            base = row.to(tl.int64) * H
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
    out: Optional[torch.Tensor] = None,
    slot_rows: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor. slot_rows: each
    slot's row of a 2D expert_output (-1: inactive).
    """
    x = expert_output.contiguous()
    if slot_rows is None:
        tokens, topk, hidden = x.shape
    else:
        (tokens, topk), hidden = slot_rows.shape, x.shape[-1]
    if out is None:
        out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    ids = slot_rows if slot_rows is not None else slot_expert_ids
    if tokens < _MIN_TOKENS_FOR_FUSED and ids is None and not round_product:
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
        out.copy_(y.sum(dim=1))
        return out

    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores.contiguous(),
        out,
        ids.contiguous() if ids is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_rows is None and slot_expert_ids is not None,
        HAS_ROWS=slot_rows is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


@triton.jit
def _gather_sorted_rows_kernel(
    x_ptr,
    sorted_ptr,
    num_padded_ptr,
    rows_ptr,
    slot_rows_ptr,
    num_routes,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= tl.load(num_padded_ptr):
        return
    route = tl.load(sorted_ptr + row)
    if route >= num_routes:
        return
    tl.store(slot_rows_ptr + route, row)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    src = tl.load(x_ptr + (route // TOPK).to(tl.int64) * H + offs, mask=mask)
    tl.store(rows_ptr + row.to(tl.int64) * H + offs, src, mask=mask)


def gather_sorted_rows(
    hidden_states: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = hidden_states.contiguous()
    tokens, hidden = x.shape
    rows = x.new_empty((sorted_token_ids.shape[0], hidden))
    slot_rows = torch.full((tokens, top_k), -1, dtype=torch.int32, device=x.device)
    _gather_sorted_rows_kernel[(sorted_token_ids.shape[0],)](
        x, sorted_token_ids, num_tokens_post_padded, rows, slot_rows, tokens * top_k,
        TOPK=top_k, H=hidden, BLOCK_H=triton.next_power_of_2(hidden), num_warps=4,
    )
    return rows, slot_rows


__all__ = ["fused_post_expert_norm_weighted_sum", "gather_sorted_rows"]
