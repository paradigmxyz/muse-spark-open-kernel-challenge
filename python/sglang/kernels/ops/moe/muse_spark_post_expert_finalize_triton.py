from typing import Optional

import torch
import triton
import triton.language as tl

_MIN_TOKENS_FOR_FUSED = 32


@triton.jit
def _mul_bf16_preserve_subnormal(a, b):
    # BF16 x BF16 rounded to nearest, as Marlin applies the global expert scale;
    # unlike an FP32 multiply it keeps subnormal products.
    a_bits = a.to(tl.uint16, bitcast=True).to(tl.uint32)
    b_bits = b.to(tl.uint16, bitcast=True).to(tl.uint32)
    product = tl.inline_asm_elementwise(
        "mul.rn.bf16x2 $0, $1, $2;",
        "=r,r,r",
        [a_bits, b_bits],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return (product & 65535).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    rows_ptr,
    gains_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    HAS_GAINS: tl.constexpr,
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
            if HAS_GAINS:
                expert = tl.load(ids_ptr + tok * TOPK + k)
                live = expert >= 0
            else:
                live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if HAS_ROWS:
            # Packed expert output: route (tok, k) lives at row_indices[tok, k].
            row = tl.load(rows_ptr + tok * TOPK + k)
            base = row * H
            live = live & (row >= 0)
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_GAINS:
                # Apply the expert's global scale in BF16 before normalizing.
                raw = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
                gain = tl.load(gains_ptr + expert)
                x = _mul_bf16_preserve_subnormal(raw, gain).to(tl.float32)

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
    row_indices: Optional[torch.Tensor] = None,
    expert_gains: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor. With row_indices,
    expert_output is a packed [rows, hidden] tensor and route (t, k) reads row
    row_indices[t, k]; expert_gains then scales each route by its local
    expert's BF16 gain (slot_expert_ids) before the norm.
    """
    x = expert_output.contiguous()
    if row_indices is None:
        tokens, topk, hidden = x.shape
    else:
        tokens, topk = row_indices.shape
        hidden = x.shape[-1]
    if expert_gains is not None and slot_expert_ids is None:
        raise ValueError("Expert gains require local expert IDs")
    out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    if (
        tokens < _MIN_TOKENS_FOR_FUSED
        and slot_expert_ids is None
        and not round_product
        and row_indices is None
        and expert_gains is None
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
        slot_expert_ids.contiguous() if slot_expert_ids is not None else x,
        row_indices.contiguous() if row_indices is not None else x,
        expert_gains.contiguous() if expert_gains is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        HAS_ROWS=row_indices is not None,
        HAS_GAINS=expert_gains is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


@triton.jit
def _scaled_silu_and_mul_kernel(
    gate, up, ids, gains, I: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    expert = tl.load(ids + row)
    if expert >= 0:
        cols = tl.arange(0, BLOCK)
        gain = tl.load(gains + expert)
        g = tl.load(gate + row * I + cols, cols < I, other=0)
        u = tl.load(up + row * I + cols, cols < I, other=0)
        g = _mul_bf16_preserve_subnormal(g, gain).to(tl.float32)
        u = _mul_bf16_preserve_subnormal(u, gain).to(tl.float32)
        value = g / (1.0 + tl.exp(-g)) * u
        tl.store(gate + row * I + cols, value.to(tl.bfloat16), cols < I)


def fused_scaled_silu_and_mul(gate, up, expert_ids, expert_gains):
    """In place on every live row: scale gate and up by the expert's BF16 gain,
    then gate <- silu(gate) * up. Rows with expert id -1 are padding and skipped.
    """
    rows, width = gate.shape
    _scaled_silu_and_mul_kernel[(rows,)](
        gate,
        up,
        expert_ids,
        expert_gains,
        width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=8 if width >= 4096 else 4,
        enable_fp_fusion=False,
    )


__all__ = ["fused_post_expert_norm_weighted_sum", "fused_scaled_silu_and_mul"]
