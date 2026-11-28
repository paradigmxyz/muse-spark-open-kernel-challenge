from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args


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
    PREFETCH: tl.constexpr = False,
    USE_GDC: tl.constexpr = False,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    lives = ()
    xs = ()
    ss = ()
    for k in tl.static_range(TOPK):
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        lives += (live,)
        if PREFETCH:
            xs += (tl.load(x_ptr + (tok * TOPK + k) * H + offs, mask=mask & live, other=0.0),)
            ss += (tl.load(s_ptr + tok * TOPK + k),)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        if lives[k]:
            if PREFETCH:
                x = xs[k].to(tl.float32)
            else:
                x = tl.load(x_ptr + (tok * TOPK + k) * H + offs, mask=mask, other=0.0).to(tl.float32)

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

            s = ss[k] if PREFETCH else tl.load(s_ptr + tok * TOPK + k)
            product = y * s.to(tl.float32)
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
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.
    """
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    if out is None:
        out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    block_h = triton.next_power_of_2(hidden)
    small = tokens <= 512
    pdl = small and is_arch_support_pdl()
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
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
        PREFETCH=small,
        **({"USE_GDC": True, "launch_pdl": True} if pdl else {}),
    )
    return out


def owner_combine_supported(top_k, hidden):
    return hidden in (4096, 8192) and top_k * hidden <= 32768
@cache_once
def build_owner_combine(top_k, hidden, world_size, weight_first):
    args = make_cpp_args(top_k, hidden, world_size, weight_first)
    return load_jit(
        "muse_spark_owner_combine",
        *args,
        cuda_files=["muse_spark/owner_combine.cuh"],
        cuda_wrappers=[("owner_combine", f"muse_spark_owner_combine<{args}>")],
    )
def owner_norm_weighted_sum(routes, route_ranks, topk_scores, *, rank, world_size, norm_weight, eps=1e-8, weight_first=True):
    tokens, topk, hidden = routes.shape
    out = torch.empty((tokens, hidden), dtype=routes.dtype, device=routes.device)
    if tokens == 0:
        return out
    if not (is_arch_support_pdl() and routes.dtype == norm_weight.dtype == torch.bfloat16 and topk_scores.dtype == torch.float32 and route_ranks.dtype == torch.int32 and routes.is_contiguous() and route_ranks.is_contiguous() and (routes.data_ptr() | norm_weight.data_ptr()) % 16 == 0 and owner_combine_supported(topk, hidden)):
        raise ValueError("unsupported owner combine inputs")
    build_owner_combine(topk, hidden, world_size, weight_first).owner_combine(routes, route_ranks, topk_scores.contiguous(), norm_weight, out, rank, eps)
    return out
__all__ = ["fused_post_expert_norm_weighted_sum"]
