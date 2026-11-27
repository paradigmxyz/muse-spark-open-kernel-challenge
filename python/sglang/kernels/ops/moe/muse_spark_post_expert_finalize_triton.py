from typing import Optional

import torch
import triton
import triton.language as tl

_MIN_TOKENS_FOR_FUSED = 1
_SPLIT_H_2D = 8
_MAX_DECODE_TOKENS_FINALIZE = 288
_PARTIAL_SS_BUFFERS: dict[tuple, torch.Tensor] = {}


def _get_partial_ss(
    device: torch.device, tokens: int, topk: int, split_h: int
) -> torch.Tensor:
    if tokens > _MAX_DECODE_TOKENS_FINALIZE:
        return torch.empty((tokens, topk, split_h), device=device, dtype=torch.float32)
    key = (device, topk, split_h)
    buf = _PARTIAL_SS_BUFFERS.get(key)
    if buf is None:
        buf = torch.empty((_MAX_DECODE_TOKENS_FINALIZE, topk, split_h), device=device, dtype=torch.float32)
        _PARTIAL_SS_BUFFERS[key] = buf
    return buf[:tokens]


@triton.jit
def _post_expert_norm_sum_sq_kernel(
    x_ptr,
    norm_weight_ptr,
    slot_ids_ptr,
    partial_ss_ptr,
    stride_xt,
    stride_xk,
    stride_xh,
    stride_id_t,
    stride_id_k,
    hidden,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    TOPK: tl.constexpr,
    SPLIT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    k = tl.program_id(1)
    sp = tl.program_id(2)
    h_start = sp * BLOCK_H
    offs = h_start + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    if HAS_IDS:
        eid = tl.load(slot_ids_ptr + tok * stride_id_t + k * stride_id_k)
        if eid < 0:
            tl.store(partial_ss_ptr + (tok * TOPK + k) * SPLIT_H + sp, 0.0)
            return
    x = tl.load(
        x_ptr + tok * stride_xt + k * stride_xk + offs * stride_xh,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_WEIGHT and WEIGHT_FIRST:
        w = tl.load(norm_weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = x * w
    ss = tl.sum(x * x, axis=0)
    tl.store(partial_ss_ptr + (tok * TOPK + k) * SPLIT_H + sp, ss)


@triton.jit
def _post_expert_norm_weighted_sum_2d_kernel(
    x_ptr,
    norm_weight_ptr,
    topk_scores_ptr,
    slot_ids_ptr,
    partial_ss_ptr,
    out_ptr,
    stride_xt,
    stride_xk,
    stride_xh,
    stride_st,
    stride_sk,
    stride_id_t,
    stride_id_k,
    stride_ot,
    stride_oh,
    hidden,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    HAS_IDS: tl.constexpr,
    TOPK: tl.constexpr,
    SPLIT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    if HAS_WEIGHT:
        w = tl.load(norm_weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        w = tl.zeros([BLOCK_H], dtype=tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    sp_offs = tl.arange(0, SPLIT_H)
    for k in tl.static_range(TOPK):
        active = True
        if HAS_IDS:
            eid = tl.load(slot_ids_ptr + tok * stride_id_t + k * stride_id_k)
            active = eid >= 0
        if active:
            x = tl.load(
                x_ptr + tok * stride_xt + k * stride_xk + offs * stride_xh,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            if APPLY_NORM:
                ss = tl.load(
                    partial_ss_ptr + (tok * TOPK + k) * SPLIT_H + sp_offs
                )
                inv_rms = tl.rsqrt(tl.sum(ss, axis=0) / hidden + eps)
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w * inv_rms
                elif HAS_WEIGHT:
                    y = x * inv_rms * w
                else:
                    y = x * inv_rms
            else:
                y = x
            score = tl.load(topk_scores_ptr + tok * stride_st + k * stride_sk).to(
                tl.float32
            )
            product = y * score
            if ROUND_PRODUCT:
                product = product.to(x_ptr.dtype.element_ty).to(tl.float32)
            acc += product
    tl.store(
        out_ptr + tok * stride_ot + offs * stride_oh,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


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
    # Measured on H200 SXM (H=4096): 1-stage kernel beats 2-stage split-H for tokens > 16
    # (-12% @ 32, -46% @ 128, -64% @ 256, -75% @ 512; <= 1 BF16 ULP parity).
    if tokens <= 16 or hidden > 8192:
        nw = norm_weight.contiguous() if norm_weight is not None else x
        ts = topk_scores.contiguous()
        sids = slot_expert_ids.contiguous() if slot_expert_ids is not None else x
        if apply_norm:
            block_h_s1 = triton.next_power_of_2(triton.cdiv(hidden, _SPLIT_H_2D))
            partial_ss = _get_partial_ss(x.device, tokens, topk, _SPLIT_H_2D)
            _post_expert_norm_sum_sq_kernel[(tokens, topk, _SPLIT_H_2D)](
                x,
                nw,
                sids,
                partial_ss,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                sids.stride(0) if slot_expert_ids is not None else 0,
                sids.stride(1) if slot_expert_ids is not None else 0,
                hidden,
                HAS_WEIGHT=norm_weight is not None,
                WEIGHT_FIRST=weight_first,
                HAS_IDS=slot_expert_ids is not None,
                TOPK=topk,
                SPLIT_H=_SPLIT_H_2D,
                BLOCK_H=block_h_s1,
                num_warps=4,
            )
        else:
            partial_ss = x
        block_h_s2 = min(512, triton.next_power_of_2(hidden))
        h_tiles = triton.cdiv(hidden, block_h_s2)
        _post_expert_norm_weighted_sum_2d_kernel[(tokens, h_tiles)](
            x,
            nw,
            ts,
            sids,
            partial_ss,
            out,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            ts.stride(0),
            ts.stride(1),
            sids.stride(0) if slot_expert_ids is not None else 0,
            sids.stride(1) if slot_expert_ids is not None else 0,
            out.stride(0),
            out.stride(1),
            hidden,
            eps,
            APPLY_NORM=apply_norm,
            HAS_WEIGHT=norm_weight is not None,
            WEIGHT_FIRST=weight_first,
            ROUND_PRODUCT=round_product,
            HAS_IDS=slot_expert_ids is not None,
            TOPK=topk,
            SPLIT_H=_SPLIT_H_2D,
            BLOCK_H=block_h_s2,
            num_warps=4,
        )
        return out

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
        num_warps=(4 if 256 < tokens <= 768 else 8) if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
