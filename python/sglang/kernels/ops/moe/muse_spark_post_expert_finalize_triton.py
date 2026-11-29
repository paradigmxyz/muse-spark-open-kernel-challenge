from typing import Optional

import torch
import triton
import triton.language as tl

_MIN_TOKENS_FOR_FUSED = 32
# Programmatic launch only for decode-sized grids, as the fused finalize + all-reduce
# caps it (_PDL_MAX_NUM_BLOCKS there); H200: -1.3 us per layer at 8 tokens, 0 at 256.
_PDL_MAX_TOKENS = 1024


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
    USE_GDC: tl.constexpr = False,
    rows=0,
    rank=0,
    num_tokens=0,
    WORLD: tl.constexpr = 0,
    flags_off=0,
    SPARSE: tl.constexpr = False,
):
    tok = tl.program_id(0)
    if WORLD > 0:  # push: owners interleaved as the push reduce-scatter stores them
        owner = (rank + 1 + tok % WORLD) % WORLD
        tok = owner * rows + tok // WORLD
        valid = tok < num_tokens
        tok = tl.minimum(tok, num_tokens - 1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    # Every input, the norm weight included, may come from the preceding kernel.
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    if SPARSE:
        present = tok < 0  # False: OR of the row's live slots
    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
            if SPARSE:
                present = present | live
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

    if WORLD > 0:
        table = out_ptr.to(tl.pointer_type(tl.int64), bitcast=True)
        dst = tl.load(table + owner).to(
            tl.pointer_type(x_ptr.dtype.element_ty), bitcast=True
        )
        row = rank * rows + tok - owner * rows
        if SPARSE:  # a row with no live slot is +0.0: skip it, flag its presence
            flags = dst.to(tl.pointer_type(tl.int8), bitcast=True) + flags_off
            tl.store(flags + row, present.to(tl.int8), mask=valid)
            valid = valid & present
        tl.store(
            dst + row.to(tl.int64) * H + offs,
            acc.to(x_ptr.dtype.element_ty),
            mask=mask & valid,
        )
    else:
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
    launch_pdl: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor. launch_pdl starts
    the kernel as a programmatic dependent of the preceding kernel in the stream
    (up to _PDL_MAX_TOKENS tokens); it waits for that kernel before reading any input.
    ``out`` is contiguous ``[tokens, hidden]`` storage the fused kernel may write into.
    """
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    if out is None:
        out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    else:
        assert out.shape == (tokens, hidden) and out.dtype == x.dtype, (
            out.shape,
            out.dtype,
        )
        assert out.is_contiguous()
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

    launch_pdl = launch_pdl and tokens <= _PDL_MAX_TOKENS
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
        USE_GDC=launch_pdl,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
        launch_pdl=launch_pdl,
    )
    return out


def fused_post_expert_norm_weighted_sum_push(
    expert_output, topk_scores, norm_weight, eps, weight_first, slot_expert_ids,
    stage_ptrs_dev: int, rows: int, rank: int, world: int, flags_off: int = 0,
) -> None:  # fmt: skip
    """The finalize's rows stored as the push reduce-scatter stores them, into the
    stagings whose bases are at ``stage_ptrs_dev``. Always the norm, weight and
    slot-id variant: the SP MoE finalize's only form. No system fence: peers read
    after this kernel completes and the reduce-scatter's system-scope barrier.
    ``flags_off`` > 0: rows without a live slot are not stored; a presence byte per
    row goes ``flags_off`` bytes past each staging's base instead."""
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(rows * world,)](
        x, norm_weight.contiguous(), topk_scores.contiguous(), stage_ptrs_dev,
        slot_expert_ids.contiguous(), TOPK=topk, H=hidden, eps=eps, APPLY_NORM=True,
        HAS_WEIGHT=True, WEIGHT_FIRST=weight_first, HAS_IDS=True, ROUND_PRODUCT=False,
        BLOCK_H=block_h, num_warps=8 if block_h >= 4096 else 4, num_stages=2,
        rows=rows, rank=rank, num_tokens=tokens, WORLD=world, flags_off=flags_off,
        SPARSE=flags_off > 0,
    )  # fmt: skip


__all__ = ["fused_post_expert_norm_weighted_sum"]
