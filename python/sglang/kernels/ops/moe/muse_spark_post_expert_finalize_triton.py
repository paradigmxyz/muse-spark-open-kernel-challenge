from typing import Optional

import torch
import triton
import triton.language as tl

_MIN_TOKENS_FOR_FUSED = 32


@triton.jit
def _finalize_token(
    tok,
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    rows_ptr,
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
            if HAS_ROWS:
                x_off = tl.load(rows_ptr + tok * TOPK + k).to(tl.int64) * H
            else:
                x_off = base
            x = tl.load(x_ptr + x_off + offs, mask=mask, other=0.0).to(tl.float32)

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


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    rows_ptr,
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
    _finalize_token(
        tl.program_id(0),
        x_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        ids_ptr,
        rows_ptr,
        TOPK,
        H,
        eps,
        APPLY_NORM,
        HAS_WEIGHT,
        WEIGHT_FIRST,
        HAS_IDS,
        HAS_ROWS,
        ROUND_PRODUCT,
        BLOCK_H,
    )


@triton.jit
def _finalize_window_kernel(
    edges,
    window,
    programs,
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    rows_ptr,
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
    start = tl.load(edges + window)
    end = tl.load(edges + window + 1)
    for tok in range(start + tl.program_id(0), end, programs):
        _finalize_token(
            tok,
            x_ptr,
            w_ptr,
            s_ptr,
            out_ptr,
            ids_ptr,
            rows_ptr,
            TOPK,
            H,
            eps,
            APPLY_NORM,
            HAS_WEIGHT,
            WEIGHT_FIRST,
            HAS_IDS,
            HAS_ROWS,
            ROUND_PRODUCT,
            BLOCK_H,
        )


def fused_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
    round_product: bool = False,
    route_rows: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.

    With ``route_rows``, ``expert_output`` is ``[rows, hidden]`` and route k of token t
    reads row ``route_rows[t * topk + k]``; ``slot_expert_ids`` must mark the slots to skip.
    """
    x = expert_output.contiguous()
    if route_rows is None:
        tokens, topk, hidden = x.shape
    else:
        if slot_expert_ids is None:
            raise ValueError(
                "route_rows requires slot_expert_ids to skip inactive slots"
            )
        tokens, topk = topk_scores.shape
        hidden = x.shape[-1]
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
        route_rows.contiguous() if route_rows is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        HAS_ROWS=route_rows is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]


def finalize_expert_window(
    projected,
    scores,
    ids,
    rows,
    output,
    edges,
    window,
    *,
    norm_weight,
    eps,
    weight_first,
    apply_norm,
):
    from sglang.kernels.ops.moe.muse_spark_nvfp4_prefill_moe import _num_programs

    hidden = projected.shape[1]
    block_h = triton.next_power_of_2(hidden)
    programs = 4 * _num_programs(projected.device.index)
    _finalize_window_kernel[(programs,)](
        edges,
        window,
        programs,
        projected,
        norm_weight if norm_weight is not None else projected,
        scores,
        output,
        ids,
        rows,
        TOPK=ids.shape[1],
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=True,
        HAS_ROWS=True,
        ROUND_PRODUCT=False,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
