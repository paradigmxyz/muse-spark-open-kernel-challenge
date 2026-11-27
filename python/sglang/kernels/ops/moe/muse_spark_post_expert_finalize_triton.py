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
    PDL: tl.constexpr = False,
):
    if PDL:
        # Programmatic dependent launch: wait for the kernel before this one
        # (it wrote x and the ids) before any memory access.
        tl.extra.cuda.gdc_wait()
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
    pdl: bool = False,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.

    pdl launches the kernel as a programmatic dependent of the kernel just
    before it on the stream, which must be the one that wrote expert_output
    (nvfp4_grouped_moe_routed_pdl says when). Nothing is copied first, so
    every input must already be contiguous. Results are the same.
    """
    if pdl:
        assert slot_expert_ids is not None and norm_weight is not None
        assert all(
            t.is_contiguous()
            for t in (expert_output, topk_scores, norm_weight, slot_expert_ids)
        )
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
        PDL=pdl,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
        # launch_pdl is NVIDIA-only; the HIP backend rejects unknown kwargs.
        **({"launch_pdl": True} if pdl else {}),
    )
    return out


@triton.jit
def _local_expert_ids_kernel(
    ids_ptr, out_ptr, n, offset, num_local, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    ids = tl.load(ids_ptr + offs, mask=mask, other=-1)
    live = (ids >= offset) & (ids < offset + num_local)
    local = tl.where(live, ids - offset, -1)
    tl.store(out_ptr + offs, local.to(tl.int32), mask=mask)


def local_expert_ids(
    topk_ids: torch.Tensor, offset: int, num_local: int
) -> torch.Tensor:
    """Global expert ids -> contiguous int32 local ids, -1 for any id this rank
    does not own (remote experts and -1 routes alike), in one launch."""
    ids = topk_ids.contiguous()
    out = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    n = ids.numel()
    if n:
        block = 1024
        _local_expert_ids_kernel[(triton.cdiv(n, block),)](
            ids, out, n, offset, num_local, BLOCK=block, num_warps=4
        )
    return out


@triton.jit
def _small_norm_square_kernel(
    x_ptr,
    w_ptr,
    sq_ptr,
    H: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    f = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    if WEIGHT_FIRST:
        f = f * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(sq_ptr + row * H + offs, f * f, mask=mask)


@triton.jit
def _small_norm_scale_kernel(
    x_ptr,
    w_ptr,
    r_ptr,
    s_ptr,
    y_ptr,
    H: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    y = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    if APPLY_NORM:
        r = tl.load(r_ptr + row)
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if WEIGHT_FIRST:
                y = y * w
                y = y * r
            else:
                y = y * r
                y = y * w
        else:
            y = y * r
    y = y * tl.load(s_ptr + row).to(tl.float32)
    tl.store(y_ptr + row * H + offs, y, mask=mask)


def small_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
) -> torch.Tensor:
    """The torch branch of ``fused_post_expert_norm_weighted_sum`` (below
    ``_MIN_TOKENS_FOR_FUSED`` tokens, no slot ids), bit for bit, in 4 to 7
    launches instead of 8 to 12.

    Only rounding-exact element-wise work (widening casts and single FP32
    multiplies, in the torch branch's order) moves into the two kernels. The
    reductions (row mean, top-k sum), the ``+ eps``, the ``rsqrt`` and the
    final cast stay the same torch ops on tensors of the same shape, layout
    and values, so they round exactly as before.
    """
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    if tokens == 0:
        return torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    rows = tokens * topk
    block = min(1024, triton.next_power_of_2(hidden))
    grid = (rows, triton.cdiv(hidden, block))
    scores = topk_scores.contiguous()
    has_weight = apply_norm and norm_weight is not None
    w = norm_weight.contiguous() if has_weight else x
    r = x
    if apply_norm:
        sq = torch.empty((tokens, topk, hidden), dtype=torch.float32, device=x.device)
        _small_norm_square_kernel[grid](
            x,
            w,
            sq,
            H=hidden,
            WEIGHT_FIRST=has_weight and weight_first,
            BLOCK=block,
            num_warps=4,
        )
        r = torch.rsqrt(sq.mean(-1, keepdim=True) + eps)
        del sq
    y = torch.empty((tokens, topk, hidden), dtype=torch.float32, device=x.device)
    _small_norm_scale_kernel[grid](
        x,
        w,
        r,
        scores,
        y,
        H=hidden,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=has_weight,
        WEIGHT_FIRST=weight_first,
        BLOCK=block,
        num_warps=4,
    )
    return y.sum(dim=1).to(x.dtype)


__all__ = [
    "fused_post_expert_norm_weighted_sum",
    "local_expert_ids",
    "small_post_expert_norm_weighted_sum",
]
